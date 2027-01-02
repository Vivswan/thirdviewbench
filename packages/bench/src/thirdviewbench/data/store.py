"""The tier store's Parquet tables, written and read through pyarrow under schemas derived from the contracts: schema_of over a record's fields, write_rows under the writer's fixed rules, read_rows, fetch_row and column_values back through the record.

The writer's rules, the owner's: zstd at level 3 on every column; row groups of about
ROW_GROUP_BYTES of Arrow bytes, cut here by each row's own size, since pyarrow cuts a row group by
a row count alone (ParquetWriter.write_table's row_group_size, "maximum number of rows in each
written row group") and a session's row varies a thousandfold in size; the page index on; every
string a large string; footer statistics and dictionary pages on the top-level scalar columns
alone, never inside a list or a struct, where the texts sit; the Arrow schema stored in the
footer, so the types read back as written; the file written to a part beside it and renamed over
it in one step.

The readers hold no Arrow object: a file opens as a Reader, whose four methods are every pyarrow
call a read makes, each inside the one boundary that turns the library's errors and the faults
CONVERSION_FAULTS names into a refusal by kind, so an error pyarrow raises tomorrow at any read
site is refused the same way. The footer's row counts are read once, and a position is judged against
them before any group is asked for. A table is read row by row through its record, and a row is
named by its number in the file, never by a value it holds.
"""

from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import NoneType, UnionType
from typing import Literal, TypeAliasType, Union, assert_never, get_args, get_origin

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, RootModel, create_model

from thirdviewbench.contracts.location import annotated, split_annotated
from thirdviewbench.contracts.refusal import (
    CONVERSION_FAULTS,
    Contract,
    RefusalError,
    is_model,
    refuse,
)
from thirdviewbench.contracts.store import (
    CONTINUATIONS_FILE,
    EMBEDDINGS_FILE,
    SESSIONS_FILE,
    TASKS_FILE,
    ContinuationRow,
    EmbeddingRow,
    SessionRow,
    Storage,
    TaskRow,
)
from thirdviewbench.readers.strict_yaml import validated

# The most Arrow bytes one row group holds before the next starts; a row larger than that stands in a group of its own.
ROW_GROUP_BYTES = 4 * 1024 * 1024

# zstd's level: a table written once per build and read by every command takes the fast end.
ZSTD_LEVEL = 3

# The Parquet format version written.
VERSION = "2.6"

# What the part file beside a table is called while the rows are written, moved into place once the last is.
PART_SUFFIX = ".part"

# How a file that is no table of the store is refused, by kind alone: pyarrow's own words name the path it was opened under.
NOT_PARQUET = "not a Parquet file the reader takes"
NOT_READABLE = "not a readable Parquet file"

# The Arrow type of each Python scalar a field may hold, bool before int, which it subclasses; a Storage mark narrows one of these.
SCALARS: tuple[tuple[type, pa.DataType], ...] = (
    (bool, pa.bool_()),
    (int, pa.int64()),
    (float, pa.float64()),
    (str, pa.large_string()),
)


class StoreError(ValueError):
    """A file that is no table of the store, a row outside its record or its table's rule, by the row's number, or a position outside the file; each names a place and a kind, never a value."""


def standing(rows: Sequence[BaseModel]) -> None:
    """The rule of a table whose rows stand alone: nothing holds them together."""


@dataclass(frozen=True)
class Table[Row: BaseModel]:
    """One table of the tier store: its file's name under a source, the record of its rows, and the rule over the rows together, which the writer holds the rows to before the file lands and the reader after every row validated.

    Attributes:
        name: the file's name under sources/<source>/.
        model: the record one row is read under, whose fields derive the schema.
        held: the rule over all rows of one file, standing where the rows stand alone.
    """

    name: str
    model: type[Row]
    held: Callable[[Sequence[Row]], None] = standing


@contextmanager
def arrow_read(kind: str) -> Generator[None]:
    """The one boundary every pyarrow call of a read runs inside: the library's own errors and the faults CONVERSION_FAULTS names become the refusal of `kind`; an OSError with an errno passes for the caller's placing.

    The faults a read has met: a lookup, an index, an overflow in the library's index conversion,
    a string that decodes to no UTF-8.

    Raises:
        StoreError: the call failed in the library, by `kind` alone.
        OSError: a read the system refused, with its errno.
    """

    try:
        yield
    except (pa.ArrowException, OSError, *CONVERSION_FAULTS) as error:
        if isinstance(error, OSError) and error.errno:
            raise

        refuse(StoreError(kind))


@dataclass(frozen=True)
class Reader:
    """One table file open for reading: its four methods are every pyarrow call a read makes, each inside arrow_read, and no Arrow object leaves it.

    Attributes:
        parquet: the open file, touched by the methods alone.
    """

    parquet: pq.ParquetFile

    def counts(self) -> list[int]:
        """The rows of every row group in file order, from the footer, so a position is judged against the file's own figures and no index outside them reaches the library.

        Raises:
            StoreError: the footer does not read.
        """

        with arrow_read(NOT_READABLE):
            metadata = self.parquet.metadata

            return [
                metadata.row_group(index).num_rows
                for index in range(metadata.num_row_groups)
            ]

    def columns(self) -> list[str]:
        """The file's top-level column names in schema order.

        Raises:
            StoreError: the schema does not read.
        """

        with arrow_read(NOT_READABLE):
            return list(self.parquet.schema_arrow.names)

    def metadata(self) -> dict[str, str]:
        """The file's own key-value metadata, what the table says of itself, by key; the Arrow schema's own entry left out.

        Raises:
            StoreError: the schema does not read.
        """

        with arrow_read(NOT_READABLE):
            stored = self.parquet.schema_arrow.metadata or {}

        return {
            key.decode("utf-8"): value.decode("utf-8")
            for key, value in stored.items()
            if key != b"ARROW:schema"
        }

    def records(
        self, group: int, offset: int | None, columns: list[str] | None
    ) -> list[dict[str, object]]:
        """The records of one row group, the whole group or the one row at `offset`, every column or `columns` alone, read and converted to Python.

        Raises:
            StoreError: the group's pages do not read as Parquet, a damaged page under a sound footer or a stored string that is no UTF-8 among them.
            OSError: a read the system refused, with its errno.
        """

        with arrow_read(NOT_READABLE):
            read = self.parquet.read_row_group(group, columns=columns)
            if offset is not None:
                read = read.slice(offset, 1)

            return read.to_pylist()


def unwrapped(annotation: object) -> tuple[object, bool, frozenset[Storage]]:
    """A field's annotation with Annotated, a NewType, a type alias and None taken off: the base, whether None was among it, and the Storage marks its metadata carried. A union of several members stays one."""

    optional = False
    marks: set[Storage] = set()
    while True:
        if isinstance(annotation, TypeAliasType):
            annotation = annotation.__value__
            continue

        supertype = getattr(annotation, "__supertype__", None)
        if supertype is not None:
            annotation = supertype
            continue

        base, metadata = split_annotated(annotation)
        if metadata:
            marks.update(item for item in metadata if isinstance(item, Storage))
            annotation = base
            continue

        if get_origin(annotation) not in (Union, UnionType):
            return annotation, optional, frozenset(marks)

        members = [member for member in get_args(annotation) if member is not NoneType]
        optional = optional or len(members) < len(get_args(annotation))
        if len(members) != 1:
            return annotation, optional, frozenset(marks)

        annotation = members[0]


def scalar_type(base: object) -> pa.DataType | None:
    """The Arrow type of a bare annotation that is one scalar, None for any other: a Literal of strings a large string, the Python scalars by SCALARS."""

    if get_origin(base) is Literal:
        if all(isinstance(value, str) for value in get_args(base)):
            return pa.large_string()

        return None

    if not isinstance(base, type):
        return None

    for python, arrow in SCALARS:
        if issubclass(base, python):
            return arrow

    return None


def marked(
    arrow: pa.DataType, marks: frozenset[Storage], where: tuple[str, ...]
) -> pa.DataType:
    """The field's Arrow type narrowed by each Storage mark on the field, every mark of the closed set handled here, a scalar, a list and a struct alike.

    Raises:
        TypeError: a mark on a type it does not narrow, the float32 mark on other than a float, by the field's name.
    """

    for mark in marks:
        match mark:
            case Storage.FLOAT32:
                if arrow != pa.float64():
                    raise TypeError(
                        f"{'.'.join(where)}: the float32 mark on a type it does not narrow"
                    )

                arrow = pa.float32()
            case _:
                assert_never(mark)

    return arrow


def plain_type(base: object, where: tuple[str, ...]) -> pa.DataType:
    """The Arrow type of a bare annotation before its marks: a scalar by scalar_type, a list a list of its item's type, a nested record a struct of its fields.

    Raises:
        TypeError: an annotation outside the rule, by the field's name: a mapping, a tuple, bytes, a union of two members, a Literal of other than strings, so no field is written as an object column unread.
    """

    scalar = scalar_type(base)
    if scalar is not None:
        return scalar

    if get_origin(base) is list:
        (item,) = get_args(base)
        kind, item_nullable = arrow_type(item, where)

        return pa.list_(pa.field("item", kind, nullable=item_nullable))

    if is_model(base) and not issubclass(base, RootModel):
        return pa.struct(arrow_fields(base, where))

    raise TypeError(f"{'.'.join(where)}: no Arrow type for the field's annotation")


def arrow_type(annotation: object, where: tuple[str, ...]) -> tuple[pa.DataType, bool]:
    """The Arrow type of a field's annotation, its marks applied, and whether a value may be null, an optional being nullable.

    Raises:
        TypeError: an annotation outside the rule or a mark on a type it does not narrow, by the field's name.
    """

    base, nullable, marks = unwrapped(annotation)

    return marked(plain_type(base, where), marks, where), nullable


def arrow_fields(model: type[BaseModel], where: tuple[str, ...]) -> list[pa.Field]:
    """The Arrow fields of a record's fields, in order, each nullable as its field is optional.

    Raises:
        TypeError: a field whose annotation the rule does not map, by its name under `where`.
    """

    return [
        pa.field(name, *arrow_type(annotated(field), (*where, name)))
        for name, field in model.model_fields.items()
    ]


def schema_of(model: type[BaseModel]) -> pa.Schema:
    """The Arrow schema of a record's table, derived from its fields in order.

    Raises:
        TypeError: a field whose annotation the rule does not map, by its name.
    """

    return pa.schema(arrow_fields(model, ()))


def scalar_columns(model: type[BaseModel]) -> list[str]:
    """The top-level columns whose footer carries statistics and whose pages take a dictionary: the record's scalar fields; a list and a struct, where the texts sit, carry neither."""

    return [
        name
        for name, field in model.model_fields.items()
        if scalar_type(unwrapped(annotated(field))[0]) is not None
    ]


def batches_of(
    rows: Iterable[BaseModel], schema: pa.Schema
) -> Iterator[pa.RecordBatch]:
    """One Arrow batch per row under the schema, in the rows' order, so each row's size is Arrow's own measure."""

    for row in rows:
        yield pa.RecordBatch.from_pylist([row.model_dump()], schema=schema)


def row_groups(batches: Iterable[pa.RecordBatch]) -> Iterator[pa.Table]:
    """The batches cut into tables of at most ROW_GROUP_BYTES of Arrow bytes each; a row larger than that stands in a group of its own."""

    group: list[pa.RecordBatch] = []
    held = 0
    for batch in batches:
        if group and held + batch.nbytes > ROW_GROUP_BYTES:
            yield pa.Table.from_batches(group)
            group, held = [], 0

        group.append(batch)
        held += batch.nbytes

    if group:
        yield pa.Table.from_batches(group)


def write_rows[Row: BaseModel](
    path: Path,
    table: Table[Row],
    rows: Sequence[Row],
    *,
    metadata: Mapping[str, str] | None = None,
) -> int:
    """Write the rows as the table at `path` under the writer's rules, whole or not at all: the rows are held to the table's rule first, the row groups go to a part file beside the path, and the part is moved over it once the last is written.

    Args:
        path: the file written.
        table: the table, whose record derives the schema and whose rule the rows are held to.
        rows: the records, written in this order.
        metadata: the file's key-value metadata, what the table says of itself beside its rows, none by default.

    Returns:
        The rows written.

    Raises:
        StoreError: the rows outside the table's rule, by their numbers.
        OSError: the part cannot be written or moved into place.
        TypeError: a field of the record the schema rule does not map, by its name.
    """

    table.held(rows)
    schema = schema_of(table.model)
    if metadata:
        schema = schema.with_metadata(dict(metadata))
    columns = scalar_columns(table.model)
    part = path.with_name(path.name + PART_SUFFIX)
    written = 0
    try:
        with pq.ParquetWriter(
            part,
            schema,
            version=VERSION,
            compression="zstd",
            compression_level=ZSTD_LEVEL,
            use_dictionary=columns,
            write_statistics=columns,
            write_page_index=True,
            store_schema=True,
        ) as writer:
            for group in row_groups(batches_of(rows, schema)):
                writer.write_table(group, row_group_size=group.num_rows)
                written += group.num_rows

        part.replace(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise

    return written


@contextmanager
def opened(path: Path) -> Generator[Reader]:
    """The file at `path` open as a Reader for the block, through one handle, so a rename over the file between the footer and the rows cannot pair two versions.

    Raises:
        StoreError: the file is no Parquet file the reader takes.
        OSError: the file cannot be opened or read, with its errno, for the caller's placing.
    """

    with path.open("rb") as handle:
        with arrow_read(NOT_PARQUET):
            parquet = pq.ParquetFile(handle)

        yield Reader(parquet)


def row_of[Row: BaseModel](record: object, model: type[Row], position: str) -> Row:
    """The record under its contract, refused by its position in the file and the contract's place and kind.

    Raises:
        StoreError: the record is outside the contract.
    """

    try:
        return validated(record, model)
    except RefusalError as error:
        refuse(StoreError(f"{position}: {error}"))


def read_rows[Row: BaseModel](path: Path, table: Table[Row]) -> list[Row]:
    """Every row of the table at `path` under its record, in file order, held to the table's rule over them together.

    Raises:
        StoreError: no Parquet file the reader takes, a row outside the record by its number, or the rows outside the table's rule by their numbers.
        OSError: the file cannot be opened or read, with its errno, for the caller's placing.
    """

    rows: list[Row] = []
    with opened(path) as reader:
        for group in range(len(reader.counts())):
            for record in reader.records(group, None, None):
                rows.append(row_of(record, table.model, f"row {len(rows) + 1}"))

    table.held(rows)

    return rows


@cache
def column_record(model: type[BaseModel], column: str) -> type[BaseModel]:
    """A record of the one field `column` of `model`, the field as the record declares it, so a column's values are held to the field's own type through the renderer."""

    field = model.model_fields[column]

    return create_model(
        "Column",
        __base__=Contract,
        __module__=__name__,
        __doc__=f"The {column} field of a row alone, under the row's own declaration of it.",
        **{column: (field.annotation, field)},
    )


def column_values[Row: BaseModel](
    path: Path, table: Table[Row], column: str
) -> Iterator[tuple[object, int, int]]:
    """One column of the table at `path`, each value held to the field's contract, with the position fetch_row takes the row back by, the row group's index and the row's offset in it, in file order and one row group at a time.

    The replay's fetch index over the session column, and a read of one source's sessions with
    no message opened. The column is a field of the table's record, judged before the file opens,
    and a column of the file, judged from its schema, since the library reads a projection of a
    missing column as nothing.

    Raises:
        TypeError: a column that is no field of the table's record, by the name given.
        StoreError: no Parquet file the reader takes, no such column in the file, a group whose pages do not read, or a value outside the field's contract, by its position and kind.
        OSError: the file cannot be opened or read, with its errno, for the caller's placing.
    """

    if column not in table.model.model_fields:
        raise TypeError(f"{column}: no field of the table's record")

    record_type = column_record(table.model, column)
    with opened(path) as reader:
        if column not in reader.columns():
            raise StoreError(f"no {column} column: not a table of the store")

        for group in range(len(reader.counts())):
            for offset, record in enumerate(reader.records(group, None, [column])):
                held = row_of(
                    record, record_type, f"row group {group}, offset {offset}"
                )
                yield getattr(held, column), group, offset


def fetch_row[Row: BaseModel](
    path: Path, table: Table[Row], group: int, offset: int
) -> Row:
    """One row of the table at `path` by its position, the row group's index and the row's offset in it, both from zero, reading that group alone: the replay's lazy path.

    Both figures are judged against the footer's own counts, read once, so no index outside the
    file reaches the library, whose slice past a group's end is empty.

    Raises:
        StoreError: no Parquet file the reader takes, no row group or no row at the position, or the row outside the record, by its position.
        OSError: the file cannot be opened or read, with its errno, for the caller's placing.
    """

    with opened(path) as reader:
        counts = reader.counts()
        if not 0 <= group < len(counts):
            raise StoreError(f"no row group {group}: the file holds {len(counts)}")

        rows = counts[group]
        if not 0 <= offset < rows:
            raise StoreError(
                f"row group {group}: no row at offset {offset}, it holds {rows}"
            )

        (record,) = reader.records(group, offset, None)

    return row_of(record, table.model, f"row group {group}, offset {offset}")


def vectors_one_width(rows: Sequence[EmbeddingRow]) -> None:
    """Every vector under one model is as wide as the first row's under it, so a consumer stacks a model's vectors into one array.

    Raises:
        StoreError: a row whose vector has another width than the first row's of its model, by the two rows' numbers.
    """

    first: dict[str, tuple[int, int]] = {}
    for number, row in enumerate(rows, 1):
        width = len(row.vector)
        held_number, held_width = first.setdefault(row.embed_model, (number, width))
        if width != held_width:
            raise StoreError(
                f"row {number}: a vector of another width than row {held_number}'s under its model"
            )


# The four tables of a source, one declaration the writer, the reader and the check iterate: a table added here is written, read back and held by construction.
SESSIONS_TABLE = Table(SESSIONS_FILE, SessionRow)
CONTINUATIONS_TABLE = Table(CONTINUATIONS_FILE, ContinuationRow)
TASKS_TABLE = Table(TASKS_FILE, TaskRow)
EMBEDDINGS_TABLE = Table(EMBEDDINGS_FILE, EmbeddingRow, vectors_one_width)
TABLES = (SESSIONS_TABLE, CONTINUATIONS_TABLE, TASKS_TABLE, EMBEDDINGS_TABLE)

"""The CSV conversation reader: one message per record, streamed in order and cut into conversations where the key columns change, in blocks one planning read cuts at conversation boundaries, over the hub by range, from a copy under the cache, or on disk.

A record spans lines inside quotes, so no byte count finds a record boundary: the planning read
notes the byte each block's first record starts at, and the block's index is that byte, which is
how a worker finds it. Lines are split on the LF byte alone and decoded one at a time, and the csv
module, fed those physical lines, joins a quoted field across them, so a literal line separator
character inside a field stays in it; a record-ending CRLF is stripped by the csv module and a CRLF
inside a quoted field kept. The parser is strict, so an unterminated quoted field is its own error
at the file's end, refused by the byte of the record that opened the quote, never one field holding
the rest of the file. A record short of the header's width, or past it, is refused by its byte,
never read as empty cells; an empty cell is the empty string, what the format wrote, for the
adapter to read per column. A conversation is the records that share the key in a row, so a file
where a key returns after another key is refused at the record that returns, never read as two
runs. A UTF-8 byte order mark before the header is decoded away, as the set's own reader does, and
the first record's byte counts it; a header naming a column twice is refused by the column's
position. Every refusal is a RowShapeError said by the position the survey is at and the byte,
never by the file.
"""

import codecs
import csv
from collections.abc import Iterator, Sequence
from functools import partial
from typing import Self

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats.hub import Opened
from thirdviewbench.data.survey.sources.formats.jsonl import NEWLINE, lines_from
from thirdviewbench.data.survey.sources.records import (
    Reader,
    Row,
    RowGroup,
    RowShapeError,
    category_of,
)

# The nominal block: a block ends at the first conversation boundary once its records pass this many bytes.
BLOCK_BYTES = 32 * 1024 * 1024

# One read at a time for the header, which every block's read begins with: a fraction of a line chunk.
HEADER_CHUNK = 64 * 1024

# The most characters one field may hold: csv's own 128 KiB stops at a long pasted message, this stops an unclosed quote before it pulls the rest of the file into one field.
FIELD_CHARS = 64 * 1024 * 1024

# Set once at import, so the header's read in a fresh process is under the limit too.
csv.field_size_limit(FIELD_CHARS)

# The byte order mark a UTF-8 file may open with, decoded away before the header's names are read.
BOM = codecs.BOM_UTF8

# The three keys of a row: the key columns' values, the records sharing them with the other asked columns, and the byte the first record starts at.
KEY = "key"
RECORDS = "records"
OFFSET = "offset"

# The columns a conversation is keyed by, in the adapter's order.
type Key = tuple[str, ...]

# One record as read: the byte it starts at, the byte after it, and its fields.
type Record = tuple[int, int, list[str]]

# One conversation as grouped: the byte its first record starts at, the byte after its last, its key values, and its records' other asked columns.
type Conversation = tuple[int, int, dict[str, str], list[dict[str, str]]]


class Lines:
    """The file's lines from a byte on, each decoded as the parser pulls it, and the byte the next line starts at, so a record's start is that byte before its first line was pulled."""

    def __init__(self, boundary: Boundary, file: Opened, start: int) -> None:
        """The lines from `start` in the file, none pulled yet, decoded through the boundary."""

        self.boundary = boundary
        self.lines = lines_from(file, start)
        self.next_start = start

    def __iter__(self) -> Self:
        """Itself: the parser pulls the lines from this object."""

        return self

    def __next__(self) -> str:
        """The next line decoded, `next_start` moved past it."""

        offset, line = next(self.lines)
        self.next_start = offset + len(line)

        return decoded(self.boundary, line, offset)


def decoded(boundary: Boundary, line: bytes, offset: int) -> str:
    """The line as text.

    Raises:
        RowShapeError: the line is no UTF-8, said by the position and the byte, never the bytes.
    """

    try:
        return line.decode("utf-8")
    except UnicodeDecodeError as error:
        refuse(
            RowShapeError(
                boundary.worded(f"the line at byte {offset}: {category_of(error)}")
            )
        )


def first_line(file: Opened) -> bytes:
    """The file's first line, its newline included when it has one, read HEADER_CHUNK bytes at a time."""

    file.seek(0)
    held = b""
    while NEWLINE not in held:
        chunk = file.read(HEADER_CHUNK)
        if chunk == b"":
            return held
        held += chunk

    return held[: held.index(NEWLINE) + 1]


def header_of(boundary: Boundary, file: Opened) -> tuple[list[str], int]:
    """The header's column names and the byte the first record starts at, an empty file's none and zero.

    Raises:
        RowShapeError: the header line is no UTF-8, the parser refuses it, or a name repeats, said by the position, never the text.
    """

    line = first_line(file)
    try:
        names = next(
            csv.reader([decoded(boundary, line.removeprefix(BOM), 0)], strict=True),
            [],
        )
    except csv.Error:
        refuse(RowShapeError(boundary.worded("the header: malformed CSV")))

    seen: set[str] = set()
    for position, name in enumerate(names, 1):
        if name in seen:
            raise RowShapeError(
                boundary.worded(f"the header: column {position} repeats")
            )
        seen.add(name)

    return names, len(line)


def indexes_of(
    boundary: Boundary, names: Sequence[str], columns: Sequence[str], key: Key
) -> dict[str, int]:
    """Each asked column's index among the header's names.

    Raises:
        ValueError: a key column is not among the asked columns, the adapter's own error.
        RowShapeError: the header lacks an asked column, said by the position and the column.
    """

    unasked = [column for column in key if column not in columns]
    if unasked:
        raise ValueError(
            f"a key column is not among the columns asked: {', '.join(unasked)}"
        )

    missing = [column for column in columns if column not in names]
    if missing:
        raise RowShapeError(boundary.worded(f"no column {', '.join(missing)}"))

    return {column: names.index(column) for column in columns}


def records_from(boundary: Boundary, file: Opened, start: int) -> Iterator[Record]:
    """Each record from the byte on, in order, one line pulled at a time; a blank line is no record, as the set's own reader skips one.

    Yields:
        The byte the record starts at, the byte after it, and its fields.

    Raises:
        RowShapeError: a line is no UTF-8, or the parser refuses a record, said by the position and the byte, never the text.
    """

    lines = Lines(boundary, file, start)
    reader = csv.reader(lines, strict=True)
    while True:
        begins = lines.next_start
        try:
            fields = next(reader)
        except StopIteration:
            return
        except csv.Error:
            refuse(
                RowShapeError(
                    boundary.worded(f"the record at byte {begins}: malformed CSV")
                )
            )

        if fields:
            yield begins, lines.next_start, fields


def conversations(
    boundary: Boundary,
    records: Iterator[Record],
    indexes: dict[str, int],
    key: Key,
    width: int,
) -> Iterator[Conversation]:
    """Consecutive records of one key as one conversation, in order.

    Yields:
        The byte the first record starts at, the byte after the last, the key values, and the records' other asked columns as read.

    Raises:
        RowShapeError: a record of another width than the header, a field absent or one too many, or a record that returns to a key an earlier record ended, said by the position and the byte.
    """

    others = [column for column in indexes if column not in key]
    seen: set[tuple[str, ...]] = set()
    current: tuple[str, ...] | None = None
    start = end = 0
    rows: list[dict[str, str]] = []
    for begins, ends, fields in records:
        if len(fields) != width:
            raise RowShapeError(
                boundary.worded(
                    f"the record at byte {begins} has {len(fields)} fields, not {width}"
                )
            )

        values = tuple(fields[indexes[column]] for column in key)
        if values != current:
            if current is not None:
                yield start, end, dict(zip(key, current, strict=True)), rows
                seen.add(current)
            if values in seen:
                raise RowShapeError(
                    boundary.worded(
                        f"the record at byte {begins} resumes a conversation that ended before it"
                    )
                )
            current, start, rows = values, begins, []

        rows.append({column: fields[indexes[column]] for column in others})
        end = ends

    if current is not None:
        yield start, end, dict(zip(key, current, strict=True)), rows


def blocks(
    boundary: Boundary, location: str, columns: Sequence[str], key: Key
) -> list[RowGroup]:
    """Every block of the file holding a conversation, in order, from one read of it: the byte its first record starts at as its index, its conversations as its rows, and the bytes its read fetches, the header's and its records'.

    Args:
        boundary: the boundary the file is opened through.
        location: the file, a declared entry's location.
        columns: the columns a read will ask for, the key columns among them, checked against the header.
        key: the columns a conversation is keyed by.

    Returns:
        One RowGroup per block, the first block first, none for a file of a header alone.

    Raises:
        RowShapeError: the header lacks a column, or a record is outside the shape, said by the position.
        ValueError: a key column is not asked, the adapter's own error.
        OSError: the file cannot be opened or read, as the boundary says it.
    """

    groups = []
    with boundary.opened(location) as file:
        names, first = header_of(boundary, file)
        indexes = indexes_of(boundary, names, columns, key)
        found = conversations(
            boundary, records_from(boundary, file, first), indexes, key, len(names)
        )
        start = None
        count = 0
        end = first
        for begins, end, _, _ in found:
            if start is None:
                start = begins
            count += 1
            if end - start >= BLOCK_BYTES:
                groups.append(RowGroup(location, start, count, first + end - start))
                start, count = None, 0

        if start is not None:
            groups.append(RowGroup(location, start, count, first + end - start))

    return groups


def block_rows(
    boundary: Boundary,
    group: RowGroup,
    columns: Sequence[str],
    limit: int | None,
    key: Key,
) -> Iterator[Row]:
    """The block's conversations as rows, the first `limit` or all under None: the header read first, then from the block's first byte as many conversations as the block holds, so the read ends with the next block's first record.

    Yields:
        One row per conversation: KEY its key values, RECORDS its records' other asked columns in file order, OFFSET the byte it starts at.
    """

    left = group.rows if limit is None else min(group.rows, limit)
    if left <= 0:
        return

    with boundary.opened(group.location) as file:
        names, _ = header_of(boundary, file)
        indexes = indexes_of(boundary, names, columns, key)
        found = conversations(
            boundary,
            records_from(boundary, file, group.index),
            indexes,
            key,
            len(names),
        )
        for begins, _, values, records in found:
            yield {KEY: values, RECORDS: records, OFFSET: begins}
            left -= 1
            if left <= 0:
                return


def reader(key: Key) -> Reader:
    """A reader grouping on the key columns, a module-level function so the pair stays picklable for the workers."""

    return Reader(groups=partial(blocks, key=key), rows=partial(block_rows, key=key))

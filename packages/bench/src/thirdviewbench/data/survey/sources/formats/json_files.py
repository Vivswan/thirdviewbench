"""The JSON readers, in the parquet reader's shape: a set published as JSON files, one row group per file, each file reached through the boundary handed in.

A documents set holds one row per file, an arrays set holds a file's rows as one top-level list.
"""

from collections.abc import Iterator, Sequence
from fnmatch import fnmatchcase
from itertools import chain, islice
from pathlib import Path

import ijson
from pydantic import TypeAdapter, ValidationError

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.survey.declared import GLOB_CHARACTERS
from thirdviewbench.data.survey.sources.declared import Boundary, MissingError
from thirdviewbench.data.survey.sources.records import (
    Reader,
    Row,
    RowGroup,
    category_of,
)
from thirdviewbench.readers.json_text import NESTED, NESTING, JSONTextError, json_value

# The column both readers fill with the file's name: a set split over files keys its ids per file.
FILE_COLUMN = "file"

# The shape a document, and each element of an array, must hold.
OBJECT = TypeAdapter(dict[str, object])

# Bytes read per block when an array is streamed: a reader holds one element and one block, never the array.
STREAM_BLOCK = 8 * 1024 * 1024

# One of the streaming parser's events: the prefix, the event's name and its value.
type Event = tuple[str, str, object]


def listed(boundary: Boundary, location: str) -> list[tuple[str, int]]:
    """The files the location names and the declaration admits, each with its size, in name order: one file by its size probe, or with a glob in its last part, a glob entry's own spelling, the matching files of one listing of its folder.

    None, with no request made, when the declaration leaves the location itself out.

    Raises:
        MissingError: a pattern no file matches, said by the position the survey is at and the kind.
        OSError: a missing or denied file or folder, said by the position the survey is at and the kind.
    """

    literal = GLOB_CHARACTERS.isdisjoint(location)
    if not boundary.admits(location, is_file=literal):
        return []

    if literal:
        return [(location, boundary.size_of(location))]

    folder, _, pattern = location.rpartition("/")
    matched = [
        entry
        for entry in boundary.entries_under(folder)
        if entry.regular and fnmatchcase(entry.location.rpartition("/")[2], pattern)
    ]
    if not matched:
        raise MissingError("no file matches", boundary.where)

    return sorted(
        (entry.location, entry.size)
        for entry in matched
        if boundary.admits(entry.location, is_file=True)
    )


def checked(document: object, columns: Sequence[str], where: str) -> Row:
    """The document as a row holding every column but FILE_COLUMN.

    Raises:
        ValueError: the document is no JSON object, or lacks a column, named by its position among the files listed, never by a listed path.
    """

    # The cause would carry the value's contents into a traceback, so the chain ends here.
    try:
        record = OBJECT.validate_python(document)
    except ValidationError:
        refuse(ValueError(f"{where}: the JSON is no object"))

    for column in columns:
        if column != FILE_COLUMN and column not in record:
            raise ValueError(f"{where}: no column {column} in the JSON")

    return record


def projected(
    document: object, columns: Sequence[str], location: str, where: str
) -> Row:
    """The document's values under the columns, the file's name under FILE_COLUMN, a refusal by its position."""

    record = checked(document, columns, where)
    name = Path(location).name

    return {
        column: name if column == FILE_COLUMN else record[column] for column in columns
    }


def loaded(boundary: Boundary, location: str, where: str) -> object:
    """The file's JSON, read whole through the loader, the file open through the boundary at the position `where`.

    Raises:
        OSError: the system or the hub will not open or read the file, said by position and kind.
        ValueError: the file is no JSON under the loader's bounds or no UTF-8, named by its position among the files listed and the kind, never by a listed path.
    """

    # The cause would carry the file's bytes or its path into a traceback, so the chain ends here.
    with boundary.positioned(where), boundary.opened(location) as file:
        try:
            return json_value(file.read().decode("utf-8"))
        except ValueError as error:
            refuse(ValueError(f"{where}: {category_of(error)}"))


def within_nesting(events: Iterator[Event]) -> Iterator[Event]:
    """The parser's events with the document's nesting held to NESTING, counted off its start and end events.

    yajl keeps its own stack and recurses nowhere, so this count is the stream's one bound; the
    outer array is level one, as it is to the loader reading the file whole.

    Raises:
        JSONTextError: an event opens a container past NESTING levels, by the loader's kind.
    """

    depth = 0
    for event in events:
        name = event[1]
        if name in ("start_map", "start_array"):
            depth += 1
            if depth > NESTING:
                raise JSONTextError(NESTED)
        elif name in ("end_map", "end_array"):
            depth -= 1

        yield event


def elements_of(
    boundary: Boundary, location: str, where: str, block: int = STREAM_BLOCK
) -> Iterator[object]:
    """The elements of the file's top-level list, one at a time, streamed in blocks, so a reader holds one element and one block, never the array; the file open through the boundary at the position `where`.

    Raises:
        OSError: the system or the hub will not open or read the file, said by position and kind.
        ValueError: the JSON is no list, is nested past the loader's bound, is malformed, or ends early, named by the group's position, never by a listed path.
    """

    with boundary.positioned(where), boundary.opened(location) as file:
        events = ijson.parse(file, buf_size=block, use_float=True)
        try:
            first = next(events)
            if first[1] != "start_array":
                raise ValueError(f"{where}: the JSON is no list")

            yield from ijson.items(within_nesting(chain([first], events)), "item")
        # The parser's error carries an excerpt of the file's text, so the refusal is raised outside the handler, with nothing behind it.
        except (ijson.JSONError, JSONTextError, UnicodeDecodeError) as error:
            category = category_of(error)
        else:
            return

    raise ValueError(f"{where}: {category}")


def document_groups(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """One group per file the location names and the declaration admits, one row each, charged the worker's read of it; none when the declaration leaves every file out.

    The sizes come from the listing, and the first file alone is read here, to check the columns
    against it, as a parquet reader reads a footer.
    """

    files = listed(boundary, location)
    if not files:
        return []

    checked(loaded(boundary, files[0][0], "document 1"), columns, "document 1")

    return [RowGroup(path, index, 1, size) for index, (path, size) in enumerate(files)]


def document_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The file's one row: its top-level object under the columns, a refusal naming the document by its position."""

    if limit is not None and limit <= 0:
        return

    where = f"document {group.index + 1}"
    yield projected(
        loaded(boundary, group.location, where), columns, group.location, where
    )


def array_groups(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """One group per file the location names, with as many rows as its list holds.

    A JSON array has no footer: each file is streamed whole here to count its rows and check the
    columns against every one, so the listed bytes are this pass's fetch, and the group is charged
    the worker's read, the file whole or its first rows under a limit.
    """

    groups = []
    for index, (path, size) in enumerate(listed(boundary, location)):
        where = f"group {index + 1}"
        rows = 0
        for element in elements_of(boundary, path, where):
            checked(element, columns, where)
            rows += 1

        groups.append(RowGroup(path, index, rows, size))

    return groups


def array_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The file's rows: each element of its list under the columns, the first `limit` of them and no element parsed past it."""

    where = f"group {group.index + 1}"
    for element in islice(elements_of(boundary, group.location, where), limit):
        yield projected(element, columns, group.location, where)


# The readers a Source names.
DOCUMENTS = Reader(groups=document_groups, rows=document_rows)
ARRAYS = Reader(groups=array_groups, rows=array_rows)

"""The JSON Lines reader: a file cut into blocks at fixed byte boundaries, each line in the block its first byte falls in, one planning read for the blocks' row counts, then one block's rows at a time, by HTTP range over the hub or from disk."""

from collections.abc import Callable, Iterator, Sequence
from functools import partial

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats.hub import Opened
from thirdviewbench.data.survey.sources.records import (
    Reader,
    Row,
    RowGroup,
    category_of,
)
from thirdviewbench.readers.json_text import json_value

# The nominal block. A line belongs to the block its first byte falls in, so the planning pass and a worker agree from the index alone.
BLOCK_BYTES = 32 * 1024 * 1024

# One read at a time, in the planning pass and inside a block.
CHUNK_BYTES = 16 * 1024 * 1024

# One read at a time once a block's end is passed, to finish the line that straddles it.
TAIL_BYTES = 1024 * 1024

# The line end.
NEWLINE = b"\n"

# Whether a row is one the survey reads, for a file that mixes such rows with others. None keeps every line.
type Keep = Callable[[Row], bool] | None

# The kind a row outside the keep form is excluded under, counted at listing, since no block lists it.
OUTSIDE_KEEP = "a row outside the keep form, excluded"


def lines_from(
    file: Opened, position: int, stop: int | None = None
) -> Iterator[tuple[int, bytes]]:
    """Every line starting at or after the position and before the stop: its start offset and its bytes, newline included.

    The read begins one byte early, so a newline just before the position is seen and a line starting at the position
    is kept, and it ends with the line that straddles the stop. The file's last line comes without a newline when it
    has none.

    Yields:
        The offset and the bytes of each line.
    """

    offset = max(position - 1, 0)
    file.seek(offset)
    skipping = position > 0
    tail = b""
    exhausted = False
    while not exhausted and (stop is None or offset < stop):
        size = CHUNK_BYTES
        if stop is not None:
            size = min(CHUNK_BYTES, max(stop - offset, TAIL_BYTES))
        chunk = file.read(size)
        exhausted = chunk == b""
        *lines, tail = (tail + chunk).split(NEWLINE)
        for line in lines:
            start = offset
            offset += len(line) + 1
            if skipping:
                skipping = False
                continue

            if stop is not None and start >= stop:
                return

            yield start, line + NEWLINE

    if exhausted and tail and not skipping:
        yield offset, tail


def parsed(boundary: Boundary, offset: int, line: bytes) -> Row:
    """The line as a JSON object, through the loader.

    Raises:
        ValueError: the line is no UTF-8, no JSON under the loader's bounds or no JSON object, named with the position, the line's byte offset and the kind.
    """

    try:
        row = json_value(line.decode("utf-8"))
    except ValueError as error:
        refuse(
            ValueError(
                boundary.worded(f"the line at byte {offset}: {category_of(error)}")
            )
        )

    if isinstance(row, dict):
        return row

    raise ValueError(boundary.worded(f"the line at byte {offset} is no JSON object"))


def line_blocks(
    boundary: Boundary, location: str, columns: Sequence[str], keep: Keep = None
) -> list[RowGroup]:
    """Every block of the file that holds a row, in order, from one read of it: the rows each holds, the kept ones under `keep`, and the bytes of its lines.

    The first line is parsed for the column check, and every line under `keep`. Any other line is parsed by the
    worker that reads it, which refuses one that is no JSON object naming the file and the byte. A row outside
    `keep` is in no block's count: it is counted into the listing in progress under OUTSIDE_KEEP, so the funnel
    accounts for it.

    Args:
        boundary: the boundary the file is opened through.
        location: the file, a declared entry's location.
        columns: the columns a read will ask for, checked against the first line's keys.
        keep: which rows count, applied to every line, or None for all.

    Returns:
        One RowGroup per block with a row in it, the first block first.

    Raises:
        ValueError: the first line lacks a column, or a parsed line is no JSON object, named with the file.
    """

    rows: dict[int, int] = {}
    sizes: dict[int, int] = {}
    outside = 0
    with boundary.opened(location) as file:
        for start, line in lines_from(file, 0):
            index = start // BLOCK_BYTES
            sizes[index] = sizes.get(index, 0) + len(line)
            row = None
            if start == 0:
                row = parsed(boundary, start, line)
                missing = [column for column in columns if column not in row]
                if missing:
                    raise ValueError(boundary.worded(f"no column {', '.join(missing)}"))

            if keep is not None:
                if row is None:
                    row = parsed(boundary, start, line)

                if not keep(row):
                    outside += 1
                    continue

            rows[index] = rows.get(index, 0) + 1

    boundary.left_out(OUTSIDE_KEEP, outside)

    return [
        RowGroup(location, index, count, sizes[index])
        for index, count in sorted(rows.items())
    ]


def block_rows(
    boundary: Boundary,
    group: RowGroup,
    columns: Sequence[str],
    limit: int | None,
    keep: Keep = None,
) -> Iterator[Row]:
    """The block's rows as dicts of the asked columns, the kept ones under `keep`, the first `limit` or all under None. The read ends with the last row asked for.

    Yields:
        One dict per row, the asked columns the line holds alone: a column it lacks is left out, so the declared filter and an adapter's required() read the absence as such, never as a null the line wrote.
    """

    left = group.rows
    if limit is not None:
        left = min(left, limit)
    if left <= 0:
        return

    start = group.index * BLOCK_BYTES
    with boundary.opened(group.location) as file:
        for offset, line in lines_from(file, start, start + BLOCK_BYTES):
            row = parsed(boundary, offset, line)
            if keep is not None and not keep(row):
                continue

            yield {column: row[column] for column in columns if column in row}
            left -= 1
            if left <= 0:
                return


def reader(keep: Keep) -> Reader:
    """A reader over the rows `keep` accepts, a module-level function so the pair stays picklable for the workers."""

    return Reader(
        groups=partial(line_blocks, keep=keep), rows=partial(block_rows, keep=keep)
    )


READER = Reader(groups=line_blocks, rows=block_rows)

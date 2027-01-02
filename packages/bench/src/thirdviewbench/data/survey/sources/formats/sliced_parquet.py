"""A parquet reader for a file of few, huge row groups: each group cut into slices of at most SLICE_ROWS rows, one unit each, so one group spreads over the workers.

A slice decodes its group from the group's start to the slice's last row, page by page, so a group's slices together
read its earlier pages over again, and the listing charges each slice the whole group's bytes.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import ceil

import pyarrow.parquet as pq

from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import parquet
from thirdviewbench.data.survey.sources.records import Reader, Row, RowGroup

# The most rows one unit holds. A set of one group per file and a gigabyte of text in it reads an hour per worker otherwise.
SLICE_ROWS = 50_000

# A slice decodes its group page by page, never pre-buffered, from reads of this size: four slices of a three-gigabyte
# group in flight would hold twelve gigabytes otherwise, since pre_buffer=False alone still reads a column chunk whole.
PRE_BUFFER = False
BUFFER_BYTES = 64 * 1024


@dataclass(frozen=True)
class Slice:
    """One cut of one row group."""

    # The whole group, as the parquet reader cuts the file.
    group: RowGroup

    # The slice's first row in the group.
    start: int

    # Rows in the slice.
    rows: int


def slices_of(boundary: Boundary, location: str, columns: Sequence[str]) -> list[Slice]:
    """Every slice of the file in order: each group in up to SLICE_ROWS-row cuts of near equal size, an empty group as one empty cut.

    Raises:
        ValueError: a column is not in the file.
    """

    slices = []
    for group in parquet.row_groups(boundary, location, columns):
        if group.rows == 0:
            slices.append(Slice(group, 0, 0))
            continue

        count = ceil(group.rows / SLICE_ROWS)
        width = ceil(group.rows / count)
        slices.extend(
            Slice(group, start, min(width, group.rows - start))
            for start in range(0, group.rows, width)
        )

    return slices


def row_slices(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """Every slice as a unit, indexed in file order, each reporting its whole group's bytes, the most its read fetches.

    Raises:
        ValueError: a column is not in the file.
    """

    return [
        RowGroup(location, index, cut.rows, cut.group.bytes)
        for index, cut in enumerate(slices_of(boundary, location, columns))
    ]


def rows_of(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The slice's rows, the first `limit` of them or all under None: the group decoded from its start, the rows before the slice skipped, no batch pulled past the slice's last row, BATCH_SIZE rows in memory at a time."""

    cut = slices_of(boundary, group.location, columns)[group.index]
    take = cut.rows
    if limit is not None:
        take = min(take, limit)

    if take <= 0:
        return

    skip = cut.start
    with boundary.opened(group.location) as file:
        batches = pq.ParquetFile(
            file, pre_buffer=PRE_BUFFER, buffer_size=BUFFER_BYTES
        ).iter_batches(
            batch_size=parquet.BATCH_SIZE,
            row_groups=[cut.group.index],
            columns=list(columns),
        )
        for batch in batches:
            if skip >= batch.num_rows:
                skip -= batch.num_rows
                continue

            rows = batch.slice(skip, take).to_pylist()
            skip = 0
            take -= len(rows)
            yield from rows

            if take <= 0:
                return


READER = Reader(groups=row_slices, rows=rows_of)

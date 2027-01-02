"""The parquet reader: a file's row groups from its footer alone, then one row group's rows at a time, the file open through the boundary handed in, by HTTP range over the hub, from a whole copy under the cache, or from disk."""

from collections.abc import Iterator, Sequence

import pyarrow.parquet as pq

from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.records import Reader, Row, RowGroup

# A group's column chunks are fetched up front in a few coalesced ranges, then decoded from memory: without it pyarrow reads the six chunks page by page in turn, one range request per page.
PRE_BUFFER = True

# Rows per batch inside a row group: the whole group's rows at once would hold a gigabyte of text.
BATCH_SIZE = 32


def row_groups(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """Every row group of the file, in file order, from one read of its footer.

    Args:
        boundary: the boundary the file is opened through.
        location: the file, a declared entry's location.
        columns: the columns a read will ask for, whose compressed bytes each group reports.

    Returns:
        One RowGroup per group, the first group first.

    Raises:
        ValueError: a column is not in the file. pyarrow would read on without it.
        OSError: the file cannot be opened or read.
    """

    with boundary.opened(location) as file:
        parquet = pq.ParquetFile(file)
        missing = [
            column for column in columns if column not in parquet.schema_arrow.names
        ]
        if missing:
            raise ValueError(boundary.worded(f"no column {', '.join(missing)}"))

        metadata = parquet.metadata
        wanted = set(columns)
        groups = []
        for index in range(metadata.num_row_groups):
            group = metadata.row_group(index)
            chunks = (group.column(column) for column in range(group.num_columns))
            compressed = sum(
                chunk.total_compressed_size
                for chunk in chunks
                if chunk.path_in_schema.split(".")[0] in wanted
            )
            groups.append(RowGroup(location, index, group.num_rows, compressed))

    return groups


def rows_of(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The group's rows as dicts, in order, BATCH_SIZE rows in memory at a time. The group's column chunks are fetched whole whatever the limit.

    Args:
        boundary: the boundary the file is opened through.
        group: the row group to read.
        columns: the columns to read.
        limit: how many rows of the group to yield, None for all.

    Yields:
        One dict per row, the asked columns alone, nested values as lists and dicts.
    """

    left = group.rows
    if limit is not None:
        left = min(left, limit)

    with boundary.opened(group.location) as file:
        batches = pq.ParquetFile(file, pre_buffer=PRE_BUFFER).iter_batches(
            batch_size=BATCH_SIZE, row_groups=[group.index], columns=list(columns)
        )
        for batch in batches:
            if left <= 0:
                return

            yield from batch.slice(0, left).to_pylist()
            left -= batch.num_rows


READER = Reader(groups=row_groups, rows=rows_of)

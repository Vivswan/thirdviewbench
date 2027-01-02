"""The store's tables of every source folder read once through the store's reader, in the registry's order: the session rows as their facts, the messages dropped once the contract held the row, and every other table's rows whole.

A file the reader refuses is one problem line by its path and the reader's words.
"""

from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

from pydantic import BaseModel

from thirdviewbench.arguments import placed_at
from thirdviewbench.contracts.store import SessionRow
from thirdviewbench.data.build.check.records import (
    SOURCE_FOLDERS,
    Facts,
    SourceTables,
    Tables,
)
from thirdviewbench.data.build.folder.listing import Listed, Listing, Relative
from thirdviewbench.data.store import (
    SESSIONS_TABLE,
    TABLES,
    StoreError,
    Table,
    opened,
    read_rows,
    row_of,
)


def facts_of(path: Path, folder: Listed) -> list[Facts]:
    """Every session row of the file under the source folder as its facts, in file order, one row group in memory at a time: a row is held to its contract whole, the messages among it, and its facts kept.

    Raises:
        StoreError: no Parquet file the reader takes, or a row outside the record, by its number.
        OSError: the file cannot be opened or read, with its errno, for the caller's placing.
    """

    facts: list[Facts] = []
    with opened(path) as reader:
        for group in range(len(reader.counts())):
            for offset, record in enumerate(reader.records(group, None, None)):
                number = len(facts) + 1
                row = row_of(record, SessionRow, f"row {number}")
                facts.append(
                    Facts(
                        folder,
                        number,
                        group,
                        offset,
                        row.source,
                        row.session_sha256,
                        row.source_id,
                        row.raw_session_sha256,
                        row.session_model,
                        row.domain,
                    )
                )

    return facts


def read_table[Rows](
    root: Path,
    listing: Listing,
    relative: Relative,
    reader: Callable[[Path], Rows],
    problems: list[str],
) -> Rows | None:
    """The file at `relative` under the root through `reader`, None when the listing has no such file or the reader refused it, the refusal added to `problems` by the path and the reader's words.

    Raises:
        PlacedError: the file cannot be opened or read, placed at its listing path.
    """

    if relative not in listing.files:
        return None

    try:
        with placed_at(str(relative)):
            return reader(root / relative)
    except StoreError as error:
        problems.append(f"{relative}: {error}")

    return None


def reader_of(
    table: Table[BaseModel], folder: Listed
) -> Callable[[Path], Sequence[Facts] | Sequence[BaseModel]]:
    """How one table of the registry is read under the source folder: the sessions table as its rows' facts, any other whole under its own rule."""

    if table is SESSIONS_TABLE:
        return partial(facts_of, folder=folder)

    return partial(read_rows, table=table)


def tables_of(root: Path, listing: Listing) -> Tables:
    """Every source folder's tables read once, the registry's tables in its order, by the folder's name in listing order, and one problem per file the reader refused.

    Raises:
        PlacedError: a file cannot be opened or read, placed at its listing path.
    """

    by_source: dict[Listed, SourceTables] = {}
    problems: list[str] = []
    for folder in listing.folders_matching(SOURCE_FOLDERS):
        name = Listed(folder.name)
        by_source[name] = SourceTables(
            *(
                read_table(
                    root,
                    listing,
                    Relative(folder / table.name),
                    reader_of(table, name),
                    problems,
                )
                for table in TABLES
            )
        )

    return Tables(by_source, problems)

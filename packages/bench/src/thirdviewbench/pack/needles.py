"""The needle scan before an upload: every source's tables and source.yaml read for any entry of the typed needle file; a hit is said by the file's place, the row or line, the column and the entry's kind and id, never by the value.

The file and the match are the house's one reader's, readers/needles.py: its refusals name the
flag, the line and the kind, and its match reads a text as the fleet's grep does. The texts the
scan hands it: every string of every row of every table of the store's registry under
sources/<source>/, walked as the leak scan walks a record, and every line of source.yaml, each as
the row or the file holds it. A table the store's reader refuses is a problem by its place and a
fixed kind; root check says where.
"""

from pathlib import Path

from thirdviewbench.arguments import placed_at
from thirdviewbench.contracts.location import located
from thirdviewbench.contracts.pack import DATA_FOLDER
from thirdviewbench.contracts.store import SOURCE_YAML
from thirdviewbench.data.build.check.records import SOURCE_FOLDERS
from thirdviewbench.data.store import TABLES, StoreError, Table, read_rows
from thirdviewbench.pack.leaks import strings_in
from thirdviewbench.pack.plan import Planned
from thirdviewbench.readers.needles import Needles

# How a source's table is refused when the store's reader refuses it: by its place and this kind, root check naming the row.
NOT_READ = "refused by the store's reader, root check says where"

# How a source file that is no UTF-8 text is refused: by its place and this kind, the staging reader's words, never a byte of it.
NOT_UTF8 = "not UTF-8"

# The files of a source the scan reads: the store's tables by their names, and source.yaml by its lines.
TABLES_BY_NAME = {table.name: table for table in TABLES}
SOURCE_FILES = f"{SOURCE_FOLDERS}/*"


def is_source_file(item: Planned) -> bool:
    """Whether the planned file is one the scan reads: a table of the store or source.yaml under a source folder of a tier tree."""

    return (
        item.folder == DATA_FOLDER
        and item.relative.full_match(SOURCE_FILES)
        and (item.relative.name in TABLES_BY_NAME or item.relative.name == SOURCE_YAML)
    )


def row_hit(path: Path, table: Table, needles: Needles) -> str | None:
    """The first string of any row of the table at `path` that carries a needle, as the line's tail: the row by its number, the column by the renderer's words over the row's record, and the entry's kind and id; None when no row does.

    Raises:
        StoreError: the file is no table of the store, or a row is outside its record.
        OSError: the file cannot be read, with its errno.
    """

    for number, row in enumerate(read_rows(path, table), 1):
        document = row.model_dump(mode="json")
        for loc, text in strings_in(document):
            entry = needles.met_in(text)
            if entry is not None:
                where = located(loc, document, table.model, None).line

                return (
                    f"row {number}: {where}: carries the needle {entry.kind} {entry.id}"
                )

    return None


def line_hit(data: bytes, needles: Needles) -> str | None:
    """The first line of a text file that carries a needle, as the line's tail: the line by its number and the entry's kind and id; None when no line does."""

    for number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        entry = needles.met_in(line)
        if entry is not None:
            return f"line {number}: carries the needle {entry.kind} {entry.id}"

    return None


def source_problem(item: Planned, needles: Needles) -> str | None:
    """The problem the scan finds in one source file of the plan, None when none: a hit by the file's place, its position, kind and id; the fixed kind a table the store's reader refuses is said by; or the fixed kind of a source file that is no UTF-8 text.

    Raises:
        PlacedError: the file cannot be read, placed at its place.
    """

    table = TABLES_BY_NAME.get(item.relative.name)
    with placed_at(item.place):
        if table is None:
            try:
                found = line_hit(item.path.read_bytes(), needles)
            except UnicodeDecodeError:
                return f"{item.place}: {NOT_UTF8}"
        else:
            try:
                found = row_hit(item.path, table, needles)
            except StoreError:
                return f"{item.place}: {NOT_READ}"

    if found is None:
        return None

    return f"{item.place}: {found}"


def scanned(plan: list[Planned], needles: Needles) -> list[str]:
    """Every source file of the plan scanned: one line per problem, a hit by its position, kind and id, a table the store's reader refused, or a source file that is no UTF-8 text.

    Raises:
        PlacedError: a file cannot be read, placed at its place.
    """

    problems = []
    for item in plan:
        if not is_source_file(item):
            continue

        problem = source_problem(item, needles)
        if problem is not None:
            problems.append(problem)

    return problems


def source_files(plan: list[Planned]) -> int:
    """How many files of the plan the scan reads."""

    return sum(1 for item in plan if is_source_file(item))

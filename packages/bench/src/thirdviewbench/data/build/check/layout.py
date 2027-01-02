"""The layout gate: every entry of the root against LAYOUT and of the profiles tier against PROFILES_LAYOUT with the shape the layout implies.

The shape: tier.yaml present when the root has a source folder, each source folder holding its
source.yaml, a row under its own source folder, and no session or trajectory stored under two sources.
"""

from collections.abc import Iterable
from pathlib import Path

from thirdviewbench.contracts.root import BASE_FILE
from thirdviewbench.contracts.store import (
    SESSIONS_FILE,
    SOURCE_YAML,
    TASKS_FILE,
    TIER_FILE,
)
from thirdviewbench.data.build.check.readers import pattern_of
from thirdviewbench.data.build.check.records import (
    CALIBRATION,
    LAYOUT_FOLDERS,
    MISSING,
    PROFILES,
    PROFILES_FOLDERS,
    PROFILES_LAYOUT,
    PUBLIC_TIER,
    SOURCE_FOLDERS,
    SOURCE_RULE,
    TIER_YAML,
    Outcome,
    ProfilesTier,
    SourceTables,
    Tables,
    base_folders,
)
from thirdviewbench.data.build.folder.listing import Listing, Relative


def fits(relative: Relative, globs: Iterable[str]) -> bool:
    """Whether a listed path sits where one of the globs names an entry."""

    return any(relative.full_match(glob) for glob in globs)


def stray_problems(listing: Listing, profiles_tier: ProfilesTier) -> list[str]:
    """One line per entry of the root outside LAYOUT and of the profiles tier outside PROFILES_LAYOUT, a file or a folder, by the listed name, a folder's with its slash; a folder where a base file would be has the tier file check's own line."""

    bases = set(base_folders(profiles_tier.listing))
    strays = [
        *((relative, "") for relative in listing.files if pattern_of(relative) is None),
        *(
            (relative, "/")
            for relative in listing.folders
            if not fits(relative, LAYOUT_FOLDERS)
        ),
        *(
            (relative, "")
            for relative in profiles_tier.listing.files
            if not fits(relative, PROFILES_LAYOUT)
        ),
        *(
            (relative, "/")
            for relative in profiles_tier.listing.folders
            if not fits(relative, PROFILES_FOLDERS) and relative not in bases
        ),
    ]

    return [
        f"{relative}{mark}: not in the layout"
        for relative, mark in sorted(strays, key=lambda stray: stray[0].as_posix())
    ]


def rows_of(tables: SourceTables) -> list[tuple[str, list[str]]]:
    """Each table of a source that the folder holds, by its file's name in the registry's order, with its rows' own source names in order: what the own-source and the repeated-id lines read."""

    return [(name, [row.source for row in rows]) for name, rows in tables.by_table()]


def own_source_problems(tables: Tables) -> list[str]:
    """One line per row whose source field names another source than the folder its file sits under, by the file and the row; the name in the field is the row's text and stays unsaid."""

    return [
        f"{tables.table_path(source, file)}: row {number}: names another source than its folder"
        for source, held in tables.by_source.items()
        for file, names in rows_of(held)
        for number, name in enumerate(names, 1)
        if name != source
    ]


def repeated_id_problems(
    tables: Tables, file: str, ids: dict[str, list[tuple[str, int]]], what: str
) -> list[str]:
    """One line per row whose id an earlier source's row already carries, by both files and rows: a session or a trajectory under two sources of one tier.

    `ids` maps each id to the rows carrying it as (source, row) in listing order.
    """

    problems = []
    for rows in ids.values():
        first_source, first_row = rows[0]
        for source, number in rows[1:]:
            if source == first_source:
                continue

            problems.append(
                f"{tables.table_path(source, file)}: row {number}: its {what} is also under {tables.table_path(first_source, file)}, row {first_row}"
            )

    return problems


def session_ids(tables: Tables) -> dict[str, list[tuple[str, int]]]:
    """Every stored session id with the rows carrying it, (source, row) in listing order."""

    ids: dict[str, list[tuple[str, int]]] = {}
    for source, held in tables.by_source.items():
        for fact in held.sessions or []:
            ids.setdefault(fact.session_sha256, []).append((source, fact.number))

    return ids


def task_sessions(tables: Tables) -> dict[str, list[tuple[str, int]]]:
    """Every session with a stored trajectory row, with the rows carrying it, (source, row) in listing order."""

    ids: dict[str, list[tuple[str, int]]] = {}
    for source, held in tables.by_source.items():
        for number, row in enumerate(held.tasks or [], 1):
            ids.setdefault(row.session_sha256, []).append((source, number))

    return ids


def layout(
    root: Path,
    listing: Listing,
    profiles_tier: ProfilesTier,
    refusals: list[str],
    notices: list[str],
    tables: Tables,
) -> Outcome:
    """Every entry of the root against LAYOUT and of the profiles tier against PROFILES_LAYOUT, and the shape the layout implies.

    Named: a symlink, a file or a folder the layout does not name, tier.yaml missing under a root with a
    source folder, which the first build writes it with, a source folder without its source.yaml, a file refused, the
    notices guard's lines (a profile's sources URL with no section of profiles/NOTICES.md, a
    section naming a profile file the tier lacks or whose sources carry none of its URLs, a
    prompt-bearing line of a profile holding an attribution or licence form), a
    source named outside the rule, a row under another source than its folder, a session or a
    trajectory stored under two sources, and a calibration/ in the public tier. The two trees'
    lines come in one order, by the listed name.
    """

    symlinks = [*listing.symlinks, *profiles_tier.listing.symlinks]
    problems = [
        f"{relative}: a symlink, which a tier never holds"
        for relative in sorted(symlinks, key=Path.as_posix)
    ]
    if CALIBRATION in listing.folders and root.resolve().name == PUBLIC_TIER:
        problems.append(f"{CALIBRATION}/: not in the {PUBLIC_TIER} tier")

    problems.extend(stray_problems(listing, profiles_tier))
    if TIER_YAML not in listing.files and listing.folders_matching(SOURCE_FOLDERS):
        problems.append(f"{TIER_FILE}: {MISSING}")

    problems.extend(
        f"{folder / SOURCE_YAML}: {MISSING}"
        for folder in listing.folders_matching(SOURCE_FOLDERS)
        if Relative(folder / SOURCE_YAML) not in listing.files
    )

    problems.extend(refusals)
    problems.extend(notices)
    problems.extend(SOURCE_RULE.problems(listing))
    problems.extend(own_source_problems(tables))
    problems.extend(
        repeated_id_problems(tables, SESSIONS_FILE, session_ids(tables), "session")
    )
    problems.extend(
        repeated_id_problems(tables, TASKS_FILE, task_sessions(tables), "trajectory")
    )

    calibration = "absent"
    if CALIBRATION in listing.folders:
        calibration = "present"

    profiles = [
        relative
        for relative in profiles_tier.listing.files_matching(PROFILES)
        if relative.name != BASE_FILE
    ]
    sessions = sum(len(held.sessions or []) for held in tables.by_source.values())
    trajectories = sum(len(held.tasks or []) for held in tables.by_source.values())
    covered = (
        f"sources {len(listing.folders_matching(SOURCE_FOLDERS))}, "
        f"sessions {sessions}, "
        f"trajectories {trajectories}, "
        f"profiles {len(profiles)}, "
        f"calibration {calibration}"
    )

    return Outcome("layout", covered, problems)

"""The continuations gate: every continuation row against the session it summarises, its trajectory's facts and the tier file's continuation spec, by the fill's own reading of a current row, so a row root continue would write again is a line here."""

from pydantic import BaseModel

from thirdviewbench.contracts.store import (
    CONTINUATIONS_FILE,
    TASKS_FILE,
    TaskRow,
)
from thirdviewbench.data.build.check.records import (
    CONTINUATIONS,
    Outcome,
    Tables,
    earlier_row,
)
from thirdviewbench.data.build.check.tier_file import declared_of
from thirdviewbench.data.build.continuations import (
    NO_FACTS,
    Facts,
    facts_of,
    stale_fields,
)
from thirdviewbench.data.build.listing import Listing, Relative

# How a file of continuations stands with no spec in tier.yaml to hold its rows' prompts to, how the rows stand with no tier.yaml read to hold them to, and how the gate stands with no continuations file under sources/.
NO_SPEC = "tier.yaml pins no continuation spec"
NO_TIER_FILE = "no tier.yaml read to hold them to"
NO_FILE = "no continuations file under sources/"


def facts_held(
    listing: Listing,
    tables: Tables,
    source: str,
    trajectories: list[TaskRow] | None,
) -> dict[str, Facts] | None:
    """The trajectory facts of the source's sessions by session id, what a row's facts hash is held to, a session with no trajectory held to none.

    None, the hashes held to nothing, when the source's tasks file is there and the reader
    refused it, which the layout names.
    """

    if trajectories is None and tables.table_path(source, TASKS_FILE) in listing.files:
        return None

    return facts_of(trajectories or [])


def continuations(
    listing: Listing,
    records: dict[Relative, BaseModel],
    tables: Tables,
) -> Outcome:
    """Every continuation row against the tier and tier.yaml: one row per session, its session stored under its source, and each row current by the fill's reading of its three hashes and its style.

    Skipped, and said, with no continuations file under sources/; a file the reader refused is the
    layout's line, counted among the files here with no rows read from it. A file of rows under a
    tier.yaml that pins no spec is one line per file; with no tier.yaml read, the file missing or
    refused, which the layout names, the rows' prompt hashes are held to nothing and the line says
    so; a source whose tasks file the reader refused holds its rows' facts hashes to nothing.
    A session stored nowhere compares with nothing past its own line.
    """

    files = listing.files_matching(CONTINUATIONS)
    if not files:
        return Outcome("continuations", f"skipped, {NO_FILE}", [])

    declared = declared_of(records)
    spec = declared.continuations if declared is not None else None
    held = tables.held()
    problems = []
    count = 0
    sources = 0
    for source, held_tables in tables.by_source.items():
        rows = held_tables.continuations
        if rows is None:
            continue

        sources += 1
        count += len(rows)
        relative = tables.table_path(source, CONTINUATIONS_FILE)
        if rows and declared is not None and spec is None:
            problems.append(f"{relative}: {len(rows)} row(s) and {NO_SPEC}")

        facts = facts_held(listing, tables, source, held_tables.tasks)
        first_row: dict[str, int] = {}
        for number, row in enumerate(rows, 1):
            place = f"{relative}: row {number}"
            earlier = earlier_row(first_row, row.session_sha256, number)
            if earlier is not None:
                problems.append(f"{place}: repeats the session of row {earlier}")
                continue

            session = held.get((source, row.session_sha256))
            if session is None:
                problems.append(f"{place}: names a session its source lacks")
                continue

            held_facts = None
            if facts is not None:
                held_facts = facts.get(row.session_sha256, NO_FACTS)

            problems.extend(
                f"{place}: {words}"
                for words in stale_fields(row, session.session_model, spec, held_facts)
            )

    standing = "against the tier file's spec"
    if declared is None:
        standing = NO_TIER_FILE
    elif spec is None:
        standing = NO_SPEC
    covered = (
        f"{count} continuation(s) under {sources} source(s) in {len(files)} file(s), "
        f"{standing}"
    )

    return Outcome("continuations", covered, problems)

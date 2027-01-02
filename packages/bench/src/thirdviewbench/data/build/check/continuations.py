"""The continuations gate: every continuation row against the session it summarises, its trajectory's facts and the tier file's continuation spec, so a row root continue would not stand by is a line here.

A row is held to its session by style, the one reading the fill shares, and each of its
checkpoints to the trajectory's facts by the fill's own leak check, read here over the stored
tables with no model call: a checkpoint that states a fact of tasks.parquet which the session's
turns through its mark do not is a problem line at the checkpoint, so an edited fact is found by
the check and never by a rebuild. The prompts a row was written under are the spec its table
carries in its own file metadata, which the fill holds its rows current by, and tier.yaml pins
one per tier; the gate says when a table carries no spec or stands under one tier.yaml does not
pin, when a file of rows has no spec pinned, and compares no prompt itself.
"""

from pathlib import Path

from pydantic import BaseModel

from thirdviewbench.contracts.store import (
    CONTINUATIONS_FILE,
    TASKS_FILE,
    ContinuationRow,
    TaskRow,
)
from thirdviewbench.data.build.check.records import (
    CONTINUATIONS,
    Facts,
    Outcome,
    Tables,
    earlier_row,
)
from thirdviewbench.data.build.check.tier_file import declared_of
from thirdviewbench.data.build.continuations.compaction import leaked_fact, wire_texts
from thirdviewbench.data.build.continuations.continuations import (
    UNPINNED_SPEC,
    facts_of,
    spec_stood,
    stale_fields,
)
from thirdviewbench.data.build.folder.listing import Listing, Relative
from thirdviewbench.data.store import SESSIONS_TABLE, fetch_row

# How a file of continuations stands with no spec in tier.yaml to hold its rows' prompts to, how the rows stand with no tier.yaml read to hold them to, and how the gate stands with no continuations file under sources/.
NO_SPEC = "tier.yaml pins no continuation spec"
NO_TIER_FILE = "no tier.yaml read to hold them to"
NO_FILE = "no continuations file under sources/"


def facts_held(
    listing: Listing,
    tables: Tables,
    source: str,
    trajectories: list[TaskRow] | None,
) -> dict[str, list[str]] | None:
    """The trajectory facts of the source's sessions by session id, what a row's checkpoints are held against, a session with no trajectory held to none.

    None, the checkpoints held to nothing, when the source's tasks file is there and the reader
    refused it, which the layout names.
    """

    if trajectories is None and tables.table_path(source, TASKS_FILE) in listing.files:
        return None

    return facts_of(trajectories or [])


def leaked_lines(
    root: Path, sessions: Path, session: Facts, row: ContinuationRow, facts: list[str]
) -> list[str]:
    """The checkpoints of the row that state a fact of the trajectory which the session's turns through the checkpoint's mark do not, each by its number and the fact's position, in the fill's own words.

    The session's messages are fetched by the row's position in its sessions table, read once
    for the row, and each checkpoint is held to the wire text of the turns through its mark, the
    text the fill gave the compactor.
    """

    if not facts:
        return []

    stored = fetch_row(root / sessions, SESSIONS_TABLE, session.group, session.offset)
    texts = wire_texts(stored.messages)
    lines = []
    for number, checkpoint in enumerate(row.checkpoints, 1):
        given = "\n".join(texts[: checkpoint.up_to_turn])
        leaked = leaked_fact(checkpoint.text, given, facts)
        if leaked is not None:
            lines.append(
                f"checkpoint {number} states fact {leaked + 1} of {len(facts)}, absent from its input"
            )

    return lines


def continuations(
    listing: Listing,
    records: dict[Relative, BaseModel],
    tables: Tables,
    *,
    root: Path,
) -> Outcome:
    """Every continuation row against the tier and tier.yaml: one row per session, its session stored under its source, its style the session model's, and each checkpoint free of its trajectory's facts absent from its input.

    Skipped, and said, with no continuations file under sources/; a file the reader refused is the
    layout's line, counted among the files here with no rows read from it. A file of rows under a
    tier.yaml that pins no spec is one line per file, as is a table carrying no spec in its
    metadata or standing under a spec tier.yaml does not pin, by the file and the kind alone;
    with no tier.yaml read, the file missing or
    refused, which the layout names, the line says so; a source whose tasks file the reader
    refused holds its rows' checkpoints to no fact. A session stored nowhere compares with
    nothing past its own line.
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

        stood = spec_stood(root / relative, problems, str(relative))
        if stood is not None and spec is not None and stood != spec:
            problems.append(f"{relative}: {UNPINNED_SPEC}")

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

            problems.extend(
                f"{place}: {words}"
                for words in stale_fields(
                    row, session_model=session.session_model, current=None
                )
            )
            if facts is not None:
                sessions = tables.table_path(source, SESSIONS_TABLE.name)
                problems.extend(
                    f"{place}: {words}"
                    for words in leaked_lines(
                        root, sessions, session, row, facts.get(row.session_sha256, [])
                    )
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

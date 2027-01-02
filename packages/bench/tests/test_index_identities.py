"""Every index reader holds a source to one line per source id and per picked run through one class, IdentityLines, within its own scope.

The pins the other modules lack: the writer's tier read, the staging door and the runner under
a repeated picked run, and the queues' reader under a repeated source id; test_source_id_rule
and test_picked_run_rule hold the rest. The picked-run rule once lived in hand copies, and the
staging door and the runner admitted a tier with two lines under one picked run.
"""

import json
from pathlib import Path

import pytest
from helpers.replay import INDEXED, SESSIONS, run_tier
from helpers.root_build import (
    AGENT,
    FIRST,
    RECORDS,
    files_of,
    plant_sessions,
    plant_tier_file,
    row_for,
    run,
)
from helpers.root_draft import FORBIDDEN_SCRIPTS, options
from test_log_format_staging import STAGING, rewrite_rows, rows_of, staged
from test_picked_run_rule import RUN
from test_root_queues import (
    EMPTY_REPORT,
    EXAMPLES,
    options_of,
    staged_row,
    survey_folder,
)
from test_root_queues import staged as queued

from thirdviewbench.contracts.store import SESSIONS_FILE, SessionRow
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.build.queues import QueuesError, written
from thirdviewbench.data.store import SESSIONS_TABLE, read_rows, write_rows
from thirdviewbench.run.replay.tier import read_tier


def picked_twice(lines: list[dict[str, object]]) -> list[dict[str, object]]:
    """The index lines with the first two picked as one run."""

    for line in lines[:2]:
        line["raw_session_sha256"] = RUN

    return lines


def rows_picked_twice(rows: list[SessionRow]) -> list[SessionRow]:
    """The session rows with the first two picked as one run."""

    return [
        row.model_copy(update={"raw_session_sha256": RUN}) if index < 2 else row
        for index, row in enumerate(rows)
    ]


def test_the_writers_tier_read_refuses_a_table_naming_one_picked_run_twice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the writer built onto a tier whose source's sessions table names one picked run twice, which root check names; the build stops with that line on stderr, the run's id unsaid, and nothing written."""

    data = tmp_path / "data"
    root = data / "public"
    plant_tier_file(root)
    plant_sessions(
        root,
        AGENT,
        [
            row_for(RECORDS[1]).model_copy(update={"raw_session_sha256": RUN}),
            row_for(RECORDS[2]).model_copy(update={"raw_session_sha256": RUN}),
        ],
    )
    before = files_of(data)

    code, out, err = run(["build", str(root), "--from", str(FIRST)], capsys)

    assert (code, out, err) == (
        1,
        [],
        [
            f"root build: sources/{AGENT}/sessions.parquet row 2: names the raw session hash of sources/{AGENT}/sessions.parquet row 1: run root check"
        ],
    )
    assert RUN not in err[0]
    assert files_of(data) == before


def test_the_staging_door_refuses_a_tier_naming_one_picked_run_twice_under_one_source(
    tmp_path: Path,
) -> None:
    """What would drift silently: the door entered a staged row's source id alone, so a tier with two rows under one picked run went on to the paid calls.

    The repeat is refused by both rows' positions in the shared sentence, the run's id in no
    line.
    """

    root = staged(tmp_path)
    rows = rows_of(root, AGENT)
    rewrite_rows(
        root,
        AGENT,
        [
            *(row.model_copy(update={"raw_session_sha256": RUN}) for row in rows[:2]),
            *rows[2:],
        ],
    )
    out = tmp_path / "records.jsonl"

    with pytest.raises(ValueError) as refused:
        draft(options(out, paths=(root,), reading=STAGING, scripts=FORBIDDEN_SCRIPTS))

    assert str(refused.value) == (
        "path 1, source 1 of 2, row 2: names the raw session hash of path 1, source 1 of 2, row 1"
    )
    assert RUN not in str(refused.value)


def test_the_runner_refuses_a_tier_whose_source_indexes_one_picked_run_twice(
    tmp_path: Path,
) -> None:
    """What would drift silently: the runner's tier reader entered a row's source id alone, so a tier with two rows under one picked run ran where root check names the repeat.

    It is refused by the source's position and both rows in the shared sentence, the run's id
    in no line, and the hand-written tier reads as before.
    """

    repeated = run_tier(tmp_path / "repeated", sessions=rows_picked_twice(SESSIONS))

    with pytest.raises(ValueError) as refused:
        read_tier(repeated)

    assert str(refused.value) == "source 1 row 2: names the raw session hash of row 1"
    assert RUN not in str(refused.value)
    assert len(read_tier(run_tier(tmp_path / "plain")).index) == len(INDEXED)


def test_the_queues_reader_refuses_two_rows_under_one_source_id_in_one_source(
    tmp_path: Path,
) -> None:
    """What would drift silently: the queues' reader held a source to one row per picked run alone, so a staged tier with two rows under one source id, which root check names, was read.

    The repeat is refused at insertion by both positions, the id in no line.
    """

    survey = survey_folder(tmp_path, ["example-issues"])
    queued(tmp_path / "staging", "private", survey, ["example-issues"])
    tier = tmp_path / "staging" / "private"
    table = tier / "sources" / "example-issues" / SESSIONS_FILE
    rows = read_rows(table, SESSIONS_TABLE)
    first = rows[0]
    twin = staged_row(
        "example-issues", first.source_id, "e" * 64, first.domain, "A twin."
    )
    write_rows(table, SESSIONS_TABLE, [*rows, twin])
    report = tmp_path / "check.json"
    report.write_text(json.dumps(EMPTY_REPORT))
    (tmp_path / "out").mkdir()

    with pytest.raises(QueuesError) as refused:
        written(options_of(tmp_path / "out", [tier], survey, report, EXAMPLES))

    assert str(refused.value) == (
        f"tier 1, source 1, {SESSIONS_FILE}, row {len(rows) + 1}: "
        "names the source id of tier 1, source 1, row 1"
    )
    assert first.source_id not in str(refused.value)

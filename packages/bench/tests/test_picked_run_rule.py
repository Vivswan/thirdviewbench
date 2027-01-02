"""A picked run names one session within a source, at the writer and at root check.

Two rows of one source under one picked run are refused where they are written and named
where they are checked, by positions and the field's words, never the run's id. Root build and
root check once accepted what the queues' reader refused: two sessions sharing a picked run under
one source wrote clean and checked clean, and only the queues refused the file afterwards. A line
from no pick repeats nothing, and a run shared across two sources is two picks.
"""

from pathlib import Path

import pytest
from helpers.root import (
    SESSIONS,
    SIMILAR,
    SUBAGENT,
    TASK,
    clean_lines,
    scratch_tiers,
    with_sessions,
)
from helpers.root import run as root_check
from helpers.root_build import (
    AGENT,
    CHAT,
    OTHER_MESSAGES,
    PICK,
    RECORDS,
    assert_no_text,
    build,
    files_of,
    input_file,
    named,
    sessions_of,
)

from thirdviewbench.contracts.store import SessionRow

# The run PICK names, which no problem and no stderr line may carry.
RUN = PICK["raw_session_sha256"]

# A pick of the third agent record as PICK's run: two sessions under one picked run of one source.
THIRD_PICK = {**PICK, "source_id": "run-0003"}

# A pick of the chat record as PICK's run under its own source: one run shared across two sources.
CHAT_PICK = {**PICK, "source": CHAT, "source_id": "chat-0001", "session_model": None}

# A fifth agent record, other messages under a new key, picked as PICK's run: a session the tier lacks under a run a stored line names.
FRESH_PICKED = {
    **RECORDS[2],
    "source_id": "run-0005",
    "messages": OTHER_MESSAGES,
    "picked": {**PICK, "source_id": "run-0005"},
}


def picked_rows(run: str, rows: list[int]) -> list[SessionRow]:
    """The public tier's three session rows with the numbered rows picked as the run."""

    return [
        row.model_copy(update={"raw_session_sha256": run}) if number in rows else row
        for number, row in enumerate((TASK, SUBAGENT, SIMILAR), 1)
    ]


def test_two_records_of_one_source_picked_as_one_run_are_refused_by_line_and_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: two records of one source picked as one run under two sessions wrote two rows the queues' reader then refused.

    The writer refuses the later by the earlier's line and the field's words, the run's id
    unsaid, and writes nothing.
    """

    records = [{**RECORDS[1], "picked": PICK}, {**RECORDS[2], "picked": THIRD_PICK}]
    root = tmp_path / "data" / "public"

    code, out, err, report = build(tmp_path, input_file(tmp_path, records), capsys)

    assert (code, out) == (1, [])
    assert named(report) == [(2, AGENT, "run-0003", "index_disagrees")]
    assert report.problems[0].detail == (
        "line 1 holds this raw session hash as another session"
    )
    assert not root.exists()
    assert RUN not in report.model_dump_json()
    assert all(RUN not in line for line in err)
    assert_no_text(report, err)


def test_a_record_picked_as_a_run_a_stored_line_names_as_another_session_is_a_disagreement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a record picked as a run a stored line of its source names as another session joined the index beside it.

    The writer refuses it as a disagreement naming the stored row by its position, the run's id
    unsaid, and the tier stays as it was.
    """

    first = [RECORDS[0], {**RECORDS[1], "picked": PICK}, RECORDS[2]]
    code, _, _, _ = build(tmp_path, input_file(tmp_path, first), capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)
    assert code == 0

    code, out, err, report = build(
        tmp_path, input_file(tmp_path, [FRESH_PICKED]), capsys
    )

    assert (code, out) == (1, [])
    assert named(report) == [(1, AGENT, "run-0005", "index_disagrees")]
    assert report.problems[0].detail == (
        "row 2 of the source's sessions table holds this raw session hash as another session"
    )
    assert files_of(root) == before
    assert RUN not in report.model_dump_json()
    assert all(RUN not in line for line in err)
    assert_no_text(report, err)


def test_root_check_names_two_session_rows_under_one_picked_run_in_one_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: root check read a source's sessions by session id and source id and accepted two rows under one picked run, where the queues' reader refuses the file.

    The check names the repeat by both rows in the shared sentence, the run's id in no line,
    and a run on one row alone passes clean.
    """

    root = scratch_tiers(tmp_path) / "public"
    with_sessions(picked_rows(RUN, [1, 2]))(root)

    code, _, err = root_check([str(root)], capsys)

    assert (code, err) == (
        1,
        [
            f"sessions: {SESSIONS}: row 2: names the raw session hash of row 1",
            f"1 problem(s) under {root}",
        ],
    )
    assert RUN not in err[0]

    with_sessions(picked_rows(RUN, [1]))(root)

    assert root_check([str(root)], capsys) == (0, clean_lines(root), [])


@pytest.mark.parametrize(
    ("picks", "runs"),
    [
        ({1: PICK, 3: CHAT_PICK}, [None, RUN, None, RUN]),
        ({}, [None, None, None, None]),
    ],
    ids=["one run picked under two sources", "four sessions from no pick"],
)
def test_a_run_shared_across_sources_or_no_run_at_all_is_admitted(
    picks: dict[int, dict[str, object]],
    runs: list[str | None],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The rule is a source's: one run picked under two sources is two picks, and lines from no pick repeat nothing.

    The first input with those picks writes, its lines carry the runs as given in source and
    line order, and root check passes over the tier.
    """

    records = []
    for index, record in enumerate(RECORDS):
        pick = picks.get(index)
        records.append(record if pick is None else {**record, "picked": pick})

    root = tmp_path / "data" / "public"

    code, _, err, report = build(tmp_path, input_file(tmp_path, records), capsys)

    assert (code, err, report.problems) == (0, [], [])
    written = [
        row.raw_session_sha256
        for source in sorted((root / "sources").iterdir())
        for row in sessions_of(root, source.name)
    ]
    assert written == runs

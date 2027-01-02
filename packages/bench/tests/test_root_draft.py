"""The drafting pipeline over the hand-written logs under tests/data/root-draft.

The real sessions worker with its tails, stand-ins for the draft call, shared by drafters and
scorers, and for the embed call, so no call is paid and nothing leaves the machine.
"""

import json
import re
import shutil
import threading
import time
from collections.abc import Callable, Generator, Iterable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.audit import PLANTED, RETRY, InterruptingClock, StillClock, dying
from helpers.code import CODE
from helpers.draft import unanswered_record
from helpers.endpoint import (
    BOTH,
    ENDPOINTS,
    GROUP,
    KEY_VARIABLE,
    OTHER,
    TOKEN,
    grouped,
)
from helpers.replay import Answer, serving
from helpers.root_draft import (
    AUTHORS,
    DATA,
    DRAFTERS,
    EMBEDDER,
    EXPECTED_RECORDS,
    EXPECTED_REPORT,
    EXPECTED_STDERR,
    FORBIDDEN_SCRIPTS,
    LOG_A,
    LOG_B,
    LOGS,
    MODELS_ARGV,
    QUERY_MARKERS,
    READING,
    SCORER_A,
    SCORER_B,
    SCORERS,
    SESSION_A,
    SESSION_B,
    THINKING,
    TOOL_ONLY,
    UPSTREAM_A,
    UPSTREAM_B,
    UPSTREAM_C,
    asked,
    dropped_of,
    facts_request,
    folder_given,
    full_detail,
    grown,
    identified,
    last_reply_unnamed,
    log_of,
    options,
    prompts_of,
    query,
    query_request,
    records_of,
    score_request,
    scripted,
    trailing,
    weak_facts,
    without_replies,
)
from pydantic import BaseModel, ValidationError

import thirdviewbench.data.audit.walk.walk as walk_module
from thirdviewbench.arguments import GivenFile, Resolved
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.audit import RefusedLog
from thirdviewbench.contracts.build import BuildRecord
from thirdviewbench.contracts.classify import Hold
from thirdviewbench.contracts.draft import Draft, DraftFailure, DraftRequest
from thirdviewbench.contracts.draft import Message as DraftMessage
from thirdviewbench.contracts.refusal import Place
from thirdviewbench.contracts.survey.run import Message, Run, ToolCall, TruncatedText
from thirdviewbench.data.audit.call.retry import Clock, RunHold, RunnerRefusalError
from thirdviewbench.data.build.draft import cli as draft_cli
from thirdviewbench.data.build.draft.ledger import Ledger
from thirdviewbench.data.build.draft.options import (
    FolderName,
    Options,
    settings_of,
)
from thirdviewbench.data.build.draft.prompts import shipped, transcript
from thirdviewbench.data.build.draft.records import (
    READ_BACK,
    Cost,
    Dropped,
    Failed,
    RefusalWords,
    RefusedSession,
    Report,
    Settings,
    UnderStandard,
)
from thirdviewbench.data.build.draft.run import (
    draft,
    plan,
)
from thirdviewbench.data.build.draft.select import (
    Candidate,
    Scored,
    Slot,
    Slots,
    mean_of,
    score_of,
    walked,
)
from thirdviewbench.data.build.draft.stages import (
    Models,
    OversizeError,
    Scripts,
    Stage,
)
from thirdviewbench.data.build.draft.writer import report_path
from thirdviewbench.data.build.folder.hashes import session_id_of
from thirdviewbench.data.build.text.boilerplate import stripped_messages
from thirdviewbench.data.survey.sources.records import (
    messages_of,
    rendered_text,
    session_bytes,
    stored_bytes,
)
from thirdviewbench.readers.refused import os_words
from thirdviewbench.stopping import StoppedError
from thirdviewbench.workers import WorkerError

# The drafters' first ask for session B, the one under sessions/b, in the owner's words: the session with its one reader turn
# and the work after it, the template's ask for two queries, and after the kept block (empty in a first round) the frame's line.
SESSION_B_BODY = (
    "The session:\n"
    "\n"
    "user:\n"
    "Which test fails on main?\n"
    "\n"
    "assistant:\n"
    "[tool calls: Bash(command=pytest -q)]\n"
    "\n"
    "tool:\n"
    "1 failed\n"
    "\n"
    "assistant:\n"
    "One test fails on main: test_round_trip in tests/test_codec.py, on the empty input.\n"
    "\n"
    "Under queries, write 2 follow-up queries the person could send next, each on a different main subject of the session (such as what was asked, done, found, decided, or left open).\n"
    "Each query:\n"
    '- Speaks directly to the assistant as "you", never in the third person ("the assistant").\n'
    '- Stands on its own by naming its subject explicitly (no unresolved "this" or "that").\n'
    "- Requires several facts from the session to answer, not a single value.\n"
    '- Gives no instruction about answer length, layout, lists, tables, headings, wording, tone, or style, and avoids framing phrases like "walk me through" or "step by step".\n'
    "Under full_detail, write one direct query in the same voice that names the session's main topic in a short "
    'phrase and includes the exact phrase "explain everything, leave nothing out", with no list of subtopics to '
    'cover and no framing phrases like "walk me through".'
)
QUERY_HINT = '\n\nReturn JSON object: {"queries": [2 strings], "full_detail": string}.'
SESSION_B_ASK = f"{SESSION_B_BODY}\n{QUERY_HINT}"

# A drafter's reply whose three candidates all sit under the floor, so none is embedded and the session or a slot stays short.
WEAK = {"json": {"queries": ["weak one", "weak two"], "full_detail": "weak all"}}

# Session B one query short after the first round: drafter a's two queries on one point and drafter b's three under the floor leave three normal queries, and the redraft's first built query fills the fourth slot, in walk order.
SAME = f"same thing [vec x] {QUERY_MARKERS}"
TELL_ALL = f"tell all {QUERY_MARKERS} [vec tell-all]"
REDRAFT_KEPT = [
    SAME,
    TELL_ALL,
    query(SESSION_B, "c", 1),
    query(SESSION_B, "c", 2),
    query(SESSION_B, "a", 1, 1),
]

# Vectors whose cosines are exact in floating point: east and north apart, three-four against five at 0.6 and against four-three at 0.96, so a threshold of 0.6 is met exactly and passed clearly.
EAST = (1.0, 0.0)
NORTH = (0.0, 1.0)
THREE_FOUR = (3.0, 4.0)
FIVE = (5.0, 0.0)
FOUR_THREE = (4.0, 3.0)


def test_a_run_writes_the_writers_record_per_kept_session(tmp_path: Path) -> None:
    """The records file after a run over both logs, byte for byte, drifts silently without this pin.

    The expected records hold both sessions: the tool calls as assistant messages naming the
    tools, the last turn's after-window last, the model of the last reply as the session model,
    four normal queries and the full-detail one in walk order, every fact kept with its author
    and score, and the tier facts on every line.
    """

    out = tmp_path / "records.jsonl"

    draft(options(out))

    assert out.read_text(encoding="utf-8") == EXPECTED_RECORDS


def test_a_runs_report_is_returned_and_written_beside_the_records(
    tmp_path: Path,
) -> None:
    """The report a run returns, every flag value, the counts, the estimate and the measured cost, is the one written beside the records file, both pinned byte for byte."""

    out = tmp_path / "records.jsonl"

    report = draft(options(out))

    assert report == Report.model_validate_json(EXPECTED_REPORT)
    assert report_path(out).read_text(encoding="utf-8") == EXPECTED_REPORT


def test_a_run_says_the_estimate_a_line_per_session_and_the_cost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What a run says on stderr, the estimate before the first call, a line per session as it ends, the cost after and the run line, is pinned whole."""

    out = tmp_path / "records.jsonl"

    draft(options(out))

    assert capsys.readouterr().err == EXPECTED_STDERR


def test_a_dry_run_counts_the_input_says_the_estimate_and_calls_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run must walk the input and say the same estimate as a run, with every worker that posts a stand-in that would fail the run on its first request, and write nothing."""

    out = tmp_path / "records.jsonl"
    expected = Report.model_validate_json(EXPECTED_REPORT)

    report = plan(options(out, scripts=FORBIDDEN_SCRIPTS))

    assert not out.exists()
    assert not report_path(out).exists()
    assert report == expected.model_copy(
        update={
            "kept": [],
            "measured": Cost(models={}),
            "ramp": None,
            "settings": expected.settings.model_copy(update={"dry_run": True}),
        }
    )
    assert capsys.readouterr().err == "".join(
        line
        for line in EXPECTED_STDERR.splitlines(keepends=True)
        if line.startswith(("set", "estimate"))
    )


def test_a_rerun_resumes_past_the_lines_there_under_other_pacing(
    tmp_path: Path,
) -> None:
    """A rerun must draft nothing already on a line, whatever the pacing flags: every session counted as done, nothing selected, the file unchanged, no worker called."""

    out = tmp_path / "records.jsonl"
    draft(options(out))
    written = out.read_text(encoding="utf-8")

    again = draft(replace(options(out, scripts=FORBIDDEN_SCRIPTS), workers=3, window=2))

    assert (again.sessions, again.done, again.selected, again.kept) == (2, 2, [], [])
    assert out.read_text(encoding="utf-8") == written


def test_a_run_under_another_shaping_setting_refuses_the_records_file_by_name(
    tmp_path: Path,
) -> None:
    """A run under another floor or threshold must refuse the records file, naming every differing setting, before any call: the lines there were drafted under other rules."""

    out = tmp_path / "records.jsonl"
    draft(options(out))

    with pytest.raises(
        ValueError,
        match=r"the report beside records.jsonl says the records were drafted under other settings, score, similarity: another setting is a new --out",
    ):
        draft(
            options(
                out,
                score=0.6,
                similarity=0.8,
                scripts=FORBIDDEN_SCRIPTS,
            )
        )


def test_the_dry_run_refuses_an_older_report_by_its_place_and_kind_never_by_its_words(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A report written before a refused log's record named the worker's exit code carries the worker's words under refused, and resuming beside it printed them through pydantic's input_value, where the base resumed in silence.

    The dry run refuses it by the report's path, the place and the kind alone, exit 1, nothing of
    the words on stderr.
    """

    out = tmp_path / "records.jsonl"
    older = json.loads(EXPECTED_REPORT)
    older["refused"] = [{"path": "two.jsonl", "under": 1, "error": PLANTED}]
    report_path(out).write_text(json.dumps(older), encoding="utf-8")
    thresholds = [
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        *MODELS_ARGV,
    ]
    argv = [
        "root",
        "draft",
        "--log-folder",
        str(LOGS),
        "--out",
        str(out),
        *thresholds,
        "--dry-run",
    ]

    with pytest.raises(SystemExit) as refusal:
        args = build_parser().parse_args(argv)
        args.run(args)

    # pydantic's message cuts a long input short, so the sentence's head is looked for as well as the whole.
    head = PLANTED[:20]
    said = f"{refusal.value}\n{capsys.readouterr().err}"
    assert (PLANTED in said, head in said) == (False, False)
    assert refusal.value.code == (
        "root draft: the report beside records.jsonl: refused: missing: a new --out"
    )


def test_records_with_no_report_beside_them_are_refused(tmp_path: Path) -> None:
    """A records file with no report beside it says nothing of its settings: refused before any call, since a line under unknown rules cannot be extended."""

    out = tmp_path / "records.jsonl"
    draft(options(out))
    report_path(out).unlink()

    with pytest.raises(ValueError, match=r"records.jsonl has no report beside it"):
        draft(options(out, scripts=FORBIDDEN_SCRIPTS))


def test_a_limited_run_then_a_rerun_draft_each_session_once_into_the_same_file(
    tmp_path: Path,
) -> None:
    """Under --limit 1 the first session alone is drafted, and the rerun drafts the other, so the two runs write the file one run writes; each run's report beside the file counts that run alone, with done carrying the lines earlier runs wrote."""

    out = tmp_path / "records.jsonl"

    first = draft(options(out, limit=1))
    second = draft(options(out, limit=1))

    assert (first.selected, first.kept, second.done, second.selected, second.kept) == (
        [UPSTREAM_A],
        [UPSTREAM_A],
        1,
        [UPSTREAM_B],
        [UPSTREAM_B],
    )
    assert out.read_text(encoding="utf-8") == EXPECTED_RECORDS
    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert (beside.done, beside.selected, beside.kept, beside.interrupted) == (
        1,
        [UPSTREAM_B],
        [UPSTREAM_B],
        False,
    )


def test_a_record_under_other_tier_facts_refuses_the_resume_by_the_fields_name(
    tmp_path: Path,
) -> None:
    """A records file whose line was written under other truncation cuts than the flags' refuses the resume before any call, naming the differing fields alone.

    A resume that read the drafting record alone accepted it, paid every call of the second
    session and appended a line root build then refused as tier_disagrees.
    """

    out = tmp_path / "records.jsonl"
    draft(options(out, limit=1))
    line = json.loads(out.read_text(encoding="utf-8").split("\n")[0])
    for cut in ("tool_output_truncation", "drafted_truncation"):
        line["tier"][cut].update(threshold=20, head=10, tail=10)
    out.write_text(json.dumps(line) + "\n", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=r"records.jsonl: line 1 was drafted under other tier facts than the flags name, drafted_truncation, tool_output_truncation: a new --out",
    ):
        draft(options(out, limit=1, scripts=FORBIDDEN_SCRIPTS))


def redraft_scripted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The replies that leave session B one query short after the first round, as REDRAFT_KEPT reads them, scripted for a run over its log.

    Returns:
        The counts folder, where the stand-in records what the pipeline asked.
    """

    return scripted(
        tmp_path,
        monkeypatch,
        {
            query_request(SESSION_B, "a"): {
                "json": {
                    "queries": [SAME, f"same thing again [vec x] {QUERY_MARKERS}"],
                    "full_detail": TELL_ALL,
                }
            },
            query_request(SESSION_B, "b"): WEAK,
        },
    )


def test_a_duplicate_or_weak_candidate_never_reaches_the_kept_and_the_redraft_fills_the_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A candidate too close to a kept one, or under the floor, must drop, and a short session must get one redraft round whose first built query fills the empty slot, in walk order after the first round's, with nothing counted as a problem."""

    out = tmp_path / "records.jsonl"
    redraft_scripted(tmp_path, monkeypatch)

    report = draft(options(out, paths=(LOG_B,)))

    assert (report.kept, report.problems, prompts_of(out)) == (
        [UPSTREAM_B],
        {},
        [REDRAFT_KEPT],
    )


def test_the_drafters_first_ask_carries_the_session_as_the_transcript_spells_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drafters' first ask for session B is pinned whole: the transcript's headings and tool-call lines, the count asked for and the full-detail wording drift silently without it."""

    out = tmp_path / "records.jsonl"
    counts = redraft_scripted(tmp_path, monkeypatch)

    draft(options(out, paths=(LOG_B,)))

    assert asked(counts)[query_request(SESSION_B, "a")][1] == SESSION_B_ASK


def test_the_redraft_ask_names_the_queries_kept_so_far(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A redraft round's ask is the first ask with the kept queries listed after it, so a drafter writes distinct ones: a redraft that forgot the kept list would draft the same queries again."""

    out = tmp_path / "records.jsonl"
    counts = redraft_scripted(tmp_path, monkeypatch)

    draft(options(out, paths=(LOG_B,)))

    assert asked(counts)[query_request(SESSION_B, "a", 1)][1] == (
        SESSION_B_BODY
        + "\n\nThese queries are kept already. Write ones distinct from every one of them:\n"
        + "\n".join(f"- {text}" for text in REDRAFT_KEPT[:4])
        + f"\n{QUERY_HINT}"
    )


def test_a_session_still_short_after_the_redraft_is_dropped_and_written_nowhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session under --queries after its one redraft round must be one sidecar line, under-standard with queries short, counted in the report under its source and no line of the records file."""

    out = tmp_path / "records.jsonl"
    weak = {
        "json": {
            "queries": ["weak one", "weak two"],
            "full_detail": f"all {QUERY_MARKERS} [vec all]",
        }
    }
    scripted(
        tmp_path,
        monkeypatch,
        {
            query_request(SESSION_B, drafter, round_number): weak
            for round_number in (0, 1)
            for drafter in "abc"
        },
    )

    report = draft(options(out, paths=(LOG_B,)))

    assert (report.kept, report.dropped, report.failed) == (
        [],
        {"reader": {"under-standard": 1}},
        [],
    )
    assert dropped_of(out) == [
        Dropped(
            source=identified("reader"),
            source_id=identified(UPSTREAM_B),
            session_sha256=SESSION_B,
            drop=UnderStandard(short="queries"),
        )
    ]
    assert out.read_text(encoding="utf-8") == ""


def test_a_query_short_of_facts_after_its_redraft_drops_and_the_next_runner_up_comes_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kept query whose facts stay under --facts after its one redraft round must give its place to the next runner-up of its slot, which then gets facts of its own, the other kept queries standing."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, weak_facts(SESSION_B, query(SESSION_B, "a", 1)))

    report = draft(options(out, paths=(LOG_B,)))

    assert (report.kept, report.dropped, report.problems) == ([UPSTREAM_B], {}, {})
    assert prompts_of(out) == [
        [
            query(SESSION_B, "c", 1),
            query(SESSION_B, "a", 2),
            full_detail(SESSION_B, "a"),
            query(SESSION_B, "b", 1),
            query(SESSION_B, "b", 2),
        ]
    ]


def test_a_query_short_of_facts_with_no_runner_up_left_drops_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With one candidate per drafter and four queries kept, no normal runner-up is left: a kept query whose facts stay under the floor, replies within their schema, drops the session, listed under facts."""

    out = tmp_path / "records.jsonl"
    scripted(
        tmp_path, monkeypatch, weak_facts(SESSION_B, query(SESSION_B, "a", 1), count=1)
    )

    report = draft(options(out, paths=(LOG_B,), candidates=1, queries=4))

    assert (report.kept, report.dropped, report.problems) == (
        [],
        {"reader": {"under-standard": 1}},
        {},
    )
    assert dropped_of(out) == [
        Dropped(
            source=identified("reader"),
            source_id=identified(UPSTREAM_B),
            session_sha256=SESSION_B,
            drop=UnderStandard(short="facts"),
        )
    ]


@pytest.mark.parametrize(
    ("replies", "error", "scorers"),
    [
        (
            {query_request(SESSION_B, "b"): {"status": 503}},
            "draft request 2 of 3 failed, HTTP 503",
            {},
        ),
        (
            {score_request(SESSION_B, SCORER_B.id): {"status": 503}},
            f"score batch 1 of 1 failed, scorer {SCORER_B}: HTTP 503",
            {str(SCORER_B): 1},
        ),
        (
            {score_request(SESSION_B, SCORER_A.id): {"text": "no JSON here"}},
            (
                f"score batch 1 of 1 failed, scorer {SCORER_A}: the reply is not JSON, "
                "12 byte(s), opening with a letter"
            ),
            {str(SCORER_A): 1},
        ),
        (
            {
                query_request(SESSION_B, "b"): {
                    "json": {
                        "queries": [
                            f"x [embed fail] {QUERY_MARKERS} [vec x]",
                            f"y {QUERY_MARKERS} [vec y]",
                        ],
                        "full_detail": f"z {QUERY_MARKERS} [vec z]",
                    }
                }
            },
            "embed request 1 of 1 failed, HTTP 503",
            {},
        ),
        (
            {query_request(SESSION_B, "b"): {"outside": True}},
            "draft request 2 of 3: the route answered outside its shape",
            {},
        ),
    ],
    ids=[
        "a drafter's call",
        "a scorer's call",
        "a scorer's reply outside its schema",
        "the embedder's call",
        "a drafter's reply outside the route's shape, refused by the call",
    ],
)
def test_a_call_the_route_never_answers_fails_the_session_which_a_rerun_drafts_again(
    replies: dict[str, object],
    error: str,
    scorers: dict[str, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call failed past the retries at any stage, or a scorer's reply outside its schema, its whole batch unscored, must fail the session, listed with the call's words and written nowhere, never end the run, and a rerun must draft the session whole.

    A scorer's failure is counted under the scorer's name as --scorers gave it.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, replies)

    failed = draft(options(out, paths=(LOG_B,)))
    monkeypatch.delenv("STAND_IN_DRAFTS")
    again = draft(options(out, paths=(LOG_B,)))

    assert (failed.kept, failed.failed) == (
        [],
        [
            Failed(
                source_id=identified(UPSTREAM_B),
                session_sha256=SESSION_B,
                error=error,
                scorers=scorers,
            )
        ],
    )
    assert (again.done, again.kept, len(prompts_of(out))) == (0, [UPSTREAM_B], 1)


def test_a_sessions_worker_dying_past_the_retries_on_the_second_walk_is_said_by_the_worker_the_kind_the_exit_code_and_the_log_never_its_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The walk's failure line said the sessions worker's death past the retries with its stderr: it names the worker, the kind, the exit code and the earliest log the death can be laid to.

    The census's one run is spared, so the death is the second walk's, under the flight. The run
    ends as before: the doubling waits, the error raised, the report marked interrupted.
    """

    dying(monkeypatch, walk_module, "sessions.mts", 3, PLANTED, 3, spared=1)
    out = tmp_path / "records.jsonl"
    clock = StillClock()
    line = (
        "the walk failed: sessions.mts died, exit 3, while reading log 1 under path 1 or a "
        "log after it, finishing the sessions in flight"
    )

    with pytest.raises(WorkerError):
        draft(options(out, paths=(LOG_B,), clock=clock.clock()))

    err = capsys.readouterr().err
    written = report_path(out).read_text(encoding="utf-8")
    lines = [said for said in err.splitlines() if said.startswith("the walk failed")]
    assert (PLANTED in err, PLANTED in written, lines) == (False, False, [line])
    assert (clock.waits, Report.model_validate_json(written).interrupted) == (
        [1.0, 2.0],
        True,
    )


def test_a_drafter_outside_its_schema_and_a_scorer_refusal_are_counted_not_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reply outside its schema and a candidate a scorer declines are the models' own doing: each is counted by name, the declining once per scorer, the candidate is left out, and the session goes on through its redraft to a line."""

    out = tmp_path / "records.jsonl"
    scripted(
        tmp_path,
        monkeypatch,
        {
            query_request(SESSION_B, "a"): {"text": "no JSON here"},
            query_request(SESSION_B, "b"): {
                "json": {
                    "queries": [
                        f"refused [refuse] {QUERY_MARKERS} [vec r]",
                        query(SESSION_B, "b", 2),
                    ],
                    "full_detail": full_detail(SESSION_B, "b"),
                }
            },
        },
    )

    report = draft(options(out, paths=(LOG_B,)))

    assert (report.kept, report.problems) == (
        [UPSTREAM_B],
        {
            "a drafter's reply outside its schema": 1,
            "a candidate the scorer refused a question on": 2,
        },
    )
    assert prompts_of(out) == [
        [
            query(SESSION_B, "b", 2),
            full_detail(SESSION_B, "b"),
            query(SESSION_B, "c", 1),
            query(SESSION_B, "c", 2),
            query(SESSION_B, "a", 1, 1),
        ]
    ]


def test_a_refusal_after_a_hold_names_the_requests_own_place_and_pays_the_answers_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hold on the first drafter's request sends it again, which the call counts as a new request; a refusal on the third names its place among the session's asks, 3 of 3, and every send is paid for.

    The control is the same run without the hold: the same place in the refusal, one send
    fewer to the first drafter, since the held send is a paid call in the ledger, and the
    refused drafter's send lost in both, the route having answered it outside its shape.
    """

    out = tmp_path / "records.jsonl"
    refused = {query_request(SESSION_B, "c"): {"outside": True}}
    monkeypatch.setenv("STAND_IN_NOW", "0")
    clock = StillClock()

    scripted(
        tmp_path, monkeypatch, {query_request(SESSION_B, "a"): {"hold": 120}, **refused}
    )
    held = draft(options(out, paths=(LOG_B,), clock=clock.clock()))
    scripted(tmp_path, monkeypatch, refused)
    plain = draft(options(out, paths=(LOG_B,), clock=clock.clock()))

    error = "draft request 3 of 3: the route answered outside its shape"
    assert [failed.error for failed in held.failed] == [error]
    assert [failed.error for failed in plain.failed] == [error]
    assert held.holds == [Hold(reset_at=120.0)]
    assert [
        held.measured.models[f"example:drafter-{name}"].calls for name in "abc"
    ] == [2, 1, 1]
    assert [
        plain.measured.models[f"example:drafter-{name}"].calls for name in "abc"
    ] == [1, 1, 1]
    assert [r.measured.models["example:drafter-c"].lost for r in (held, plain)] == [
        1,
        1,
    ]


def test_a_refusal_with_a_window_of_three_pays_the_two_answered_beside_it_and_names_the_refused_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three drafters' requests in flight at once, the second refused by the route's shape: the first and the third are answered and charged one call each, and the session fails naming the second's place.

    The second's send is lost, a call made with no record, so its drafter is in the cost too.

    Before, the window's cleanup discarded the third's finished record.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {query_request(SESSION_B, "b"): {"outside": True}})

    report = draft(options(out, paths=(LOG_B,), window=3))

    assert [failed.error for failed in report.failed] == [
        "draft request 2 of 3: the route answered outside its shape"
    ]
    assert [
        report.measured.models[f"example:drafter-{name}"].calls for name in "abc"
    ] == [1, 1, 1]
    assert report.measured.models["example:drafter-b"].lost == 1


def test_a_refusal_on_a_drafter_of_a_second_group_names_its_place_among_every_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two drafters on one group and the third on another run as two groups; a refusal on the third's request names its place among all the session's asks, 3 of 3, never its place within its group's run, 1 of 1, as a status failure is said."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {query_request(SESSION_B, "c"): {"outside": True}})

    report = draft(
        options(
            out,
            paths=(LOG_B,),
            drafters=[*DRAFTERS[:2], grouped("drafter-c", OTHER)],
            endpoints=BOTH,
        )
    )

    assert [failed.error for failed in report.failed] == [
        "draft request 3 of 3: the route answered outside its shape"
    ]


def test_a_candidate_of_one_code_point_the_regex_engines_part_on_is_judged_by_the_schema_reader_then_the_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A query of U+0085 or U+001C alone fails the reply schema's non-blank pattern as Python's re reads it, so the reply is outside its schema and no candidate of it is kept.

    One of U+FEFF alone passes the pattern and the contract's NonEmpty alike, so the reply is
    no problem and its queries are candidates like any other (the lone code point then falls to
    the score floor, carrying no marker), where the retired worker's engine refused the whole
    reply.
    """

    out = tmp_path / "records.jsonl"
    scripted(
        tmp_path,
        monkeypatch,
        {
            query_request(SESSION_B, "a"): {
                "json": {
                    "queries": ["\ufeff", f"y {QUERY_MARKERS} [vec y]"],
                    "full_detail": f"z {QUERY_MARKERS} [vec z]",
                }
            },
            query_request(SESSION_B, "b"): {
                "json": {
                    "queries": ["\u0085", f"y {QUERY_MARKERS} [vec y]"],
                    "full_detail": f"z {QUERY_MARKERS} [vec z]",
                }
            },
            query_request(SESSION_B, "c"): {
                "json": {
                    "queries": ["\u001c", f"y {QUERY_MARKERS} [vec y]"],
                    "full_detail": f"z {QUERY_MARKERS} [vec z]",
                }
            },
        },
    )

    report = draft(options(out, paths=(LOG_B,)))

    assert report.problems == {"a drafter's reply outside its schema": 2}
    assert report.kept == [UPSTREAM_B]


def test_a_hold_pauses_the_run_once_and_the_held_call_goes_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Retry-After past the cap on a drafter's call must pause the run until the reset the record names, once, then send the call again and keep the session."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {query_request(SESSION_B, "a"): {"hold": 120}})
    monkeypatch.setenv("STAND_IN_NOW", "0")
    clock = StillClock()

    report = draft(options(out, paths=(LOG_B,), clock=clock.clock()))

    assert (report.kept, report.holds, clock.waits) == (
        [UPSTREAM_B],
        [Hold(reset_at=120.0)],
        [120.0],
    )


def test_the_command_line_requires_the_two_thresholds_and_the_run_its_models_and_endpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The design leaves the two thresholds to the pilot, and the three models and the endpoint to the run: a line without them is a usage error naming them, never a run under a default of any.

    The thresholds are argparse's required flags. The models and the group are
    optional to argparse for --sessions-only alone, which makes no call, so a line that runs
    without them is refused at the run, naming the first flag missing.
    """

    out = tmp_path / "records.jsonl"
    line = [
        "root",
        "draft",
        "--log-folder",
        str(LOGS),
        "--out",
        str(out),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        "--log-format",
        "claude-code",
    ]

    with pytest.raises(SystemExit) as refused:
        build_parser().parse_args(
            ["root", "draft", "--log-folder", str(LOGS), "--out", str(out)]
        )

    assert refused.value.code == 2
    assert "--score, --similarity" in capsys.readouterr().err

    with pytest.raises(SystemExit) as calling:
        args = build_parser().parse_args(line)
        args.run(args)

    assert calling.value.code == 2
    assert (
        "--drafters: required to run; --sessions-only, which makes no call, takes none"
        in capsys.readouterr().err
    )


def test_the_commands_refusal_on_a_workers_error_names_the_worker_the_kind_the_exit_code_and_the_log_never_its_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The root draft command's refusal on the worker's error the run ends on printed the error whole, the worker's stderr in it.

    It names the worker, the kind, the exit code and the earliest log a death is laid to, and the
    exit stays a message exit, status 1.
    """

    def refusing(options: Options) -> Report:
        raise WorkerError(options.scripts.sessions, 3, PLANTED).reading(
            Place("log 2 under path 1")
        )

    monkeypatch.setattr(draft_cli, "draft", refusing)
    out = tmp_path / "records.jsonl"
    thresholds = [
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        *MODELS_ARGV,
    ]
    argv = ["root", "draft", "--log-folder", str(LOGS), "--out", str(out), *thresholds]

    with pytest.raises(SystemExit) as refusal:
        args = build_parser().parse_args(argv)
        args.run(args)

    assert refusal.value.code == (
        "root draft: sessions.mts died, exit 3, while reading log 2 under path 1 or a log after it"
    )


def test_the_command_line_hands_the_owners_defaults_to_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The design's tree names the values the owner runs with: a line naming only the required flags, the models and the endpoint among them, hands them to the run with every other value defaulted, and the report comes back as JSON on stdout."""

    out = tmp_path / "records.jsonl"
    taken: list[Options] = []

    def stand_in_plan(given: Options) -> Report:
        taken.append(given)
        return Report.model_validate_json(EXPECTED_REPORT)

    monkeypatch.setattr(draft_cli, "plan", stand_in_plan)
    thresholds = [
        "--score",
        "0.7",
        "--similarity",
        "0.95",
        *MODELS_ARGV,
    ]
    args = build_parser().parse_args(
        [
            "root",
            "draft",
            "--log-folder",
            str(LOGS),
            "--out",
            str(out),
            *thresholds,
            "--dry-run",
        ]
    )
    args.run(args)

    (given,) = taken
    assert given == Options(
        paths=[],
        log_folder=folder_given(LOGS),
        out=GivenFile(str(out), Resolved(out)),
        score=0.7,
        similarity=0.95,
        drafters=DRAFTERS,
        scorers=SCORERS,
        embedder=EMBEDDER,
        endpoints=ENDPOINTS,
        reading=READING,
        source=FolderName("reader", "--source"),
        code=CODE,
    )
    assert json.loads(capsys.readouterr().out) == json.loads(EXPECTED_REPORT)


def test_the_command_line_refuses_a_drafter_named_twice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A drafter named twice would be asked twice and the pointer's drafting record would list it twice: the command refuses the line as a usage error, exit 2, before any walk."""

    out = tmp_path / "records.jsonl"
    thresholds = [
        "--score",
        "0.7",
        "--similarity",
        "0.95",
        *MODELS_ARGV[MODELS_ARGV.index("--scorers") :],
    ]

    with pytest.raises(SystemExit) as twice:
        line = [
            "root",
            "draft",
            "--log-folder",
            str(LOGS),
            "--out",
            str(out),
            *thresholds,
        ]
        args = build_parser().parse_args(
            [*line, "--drafters", "example:m", "example:m"]
        )
        args.run(args)

    assert twice.value.code == 2
    assert "--drafters names a model twice" in capsys.readouterr().err


def test_the_expected_records_are_the_writers_keyed_by_their_messages() -> None:
    """The expected records are the writer's, each trajectory keyed by the hash the writer gives the session's messages: a record outside the writer's contract, or an id off its bytes, would drift silently."""

    records = [
        BuildRecord.model_validate_json(text) for text in EXPECTED_RECORDS.splitlines()
    ]

    assert [session_id_of(session_bytes(r.messages)) for r in records] == [
        SESSION_A,
        SESSION_B,
    ]
    assert [
        session_id_of(session_bytes(r.messages))
        for r in records
        if r.trajectory is not None
    ] == [SESSION_A, SESSION_B]


def test_the_expected_records_carry_the_tier_facts_and_name_no_path() -> None:
    """Every expected record carries the tier facts the run was given and no path, so the pin holds on any machine."""

    records = [
        BuildRecord.model_validate_json(text) for text in EXPECTED_RECORDS.splitlines()
    ]

    assert all(r.tier == records[0].tier for r in records)
    assert all("path" not in json.loads(text) for text in EXPECTED_RECORDS.splitlines())


def test_the_hand_written_logs_sit_where_git_tracks_them() -> None:
    """The two logs once sat under a folder named logs, which the fleet's ignore rules hide from git, so a clone had none: the inventory under sessions/ would drift silently if they moved back."""

    assert sorted(path.name for path in (DATA / "sessions").rglob("*.jsonl")) == [
        "one.jsonl",
        "two.jsonl",
    ]


def scored_at(
    text: str,
    score: float | None,
    vector: tuple[float, ...] | None,
    slot: Slot = "normal",
) -> Scored:
    """One scored candidate of drafter a, by hand."""

    return Scored(Candidate(text, AUTHORS[0], slot), score, vector)


@pytest.mark.parametrize(
    ("items", "kept"),
    [
        (
            [scored_at("at the floor", 0.5, EAST), scored_at("under it", 0.49, NORTH)],
            ["at the floor"],
        ),
        (
            [
                scored_at("best", 0.9, THREE_FOUR),
                scored_at("at the threshold", 0.8, FIVE),
            ],
            ["best", "at the threshold"],
        ),
        (
            [
                scored_at("best", 0.9, THREE_FOUR),
                scored_at("too close", 0.8, FOUR_THREE),
            ],
            ["best"],
        ),
        (
            [
                scored_at("second by order", 0.9, EAST),
                scored_at("first by score", 0.95, NORTH),
                scored_at("third, a tie", 0.9, (-1.0, 0.0)),
            ],
            ["first by score", "second by order", "third, a tie"],
        ),
        (
            [
                scored_at("refused", None, EAST),
                scored_at("never embedded", 0.9, None),
                scored_at("kept", 0.6, NORTH),
            ],
            ["kept"],
        ),
    ],
    ids=[
        "the floor is kept, under it drops",
        "the threshold is kept",
        "above it drops",
        "score first then input order",
        "no score or no vector drops",
    ],
)
def test_the_walk_keeps_at_the_floor_and_at_the_threshold_and_drops_past_either(
    items: list[Scored], kept: list[str]
) -> None:
    """The design's two cutoffs read as the pointer contract does, score at or above the floor and similarity at or under the threshold, with ties in the drafters' order: a walk off by one at either edge would drift silently."""

    assert [item.text for item in walked(items, 0.5, 0.6)] == kept


def test_the_slots_fill_by_kind_in_walk_order_and_a_runner_up_takes_a_dropped_ones_place() -> (
    None
):
    """Two normal slots and one full-detail slot fill from the walk's survivors in order whatever the kinds' interleaving, the rest of each kind waits, and a dropped query's place goes to the next of its kind, or the session has none left."""

    survivors = [
        scored_at("f1", 0.9, EAST, "full_detail"),
        scored_at("n1", 0.9, EAST),
        scored_at("f2", 0.8, EAST, "full_detail"),
        scored_at("n2", 0.8, EAST),
        scored_at("n3", 0.7, EAST),
    ]

    slots = Slots.filled(survivors, 2, 1)

    assert [item.text for item in slots.kept] == ["f1", "n1", "n2"]
    assert {
        slot: [item.text for item in items] for slot, items in slots.runners.items()
    } == {
        "full_detail": ["f2"],
        "normal": ["n3"],
    }
    assert slots.replaced(slots.kept[1]).text == "n3"
    assert [item.text for item in slots.kept] == ["f1", "n3", "n2"]
    assert slots.replaced(slots.kept[1]) is None
    assert [item.text for item in slots.kept] == ["f1", "n2"]


def test_the_score_is_the_weakest_question_and_none_on_a_refusal() -> None:
    """A candidate fails on its weakest question under one scorer.

    So a leaking query with two strong answers scores low, a null under any of its questions leaves it unscored by that scorer, and the mean over the scorers is None once any of them declined it.
    Three scores at the floor mean the floor exactly, where a float sum over three came out a hair under it.
    """

    assert score_of({"grounded": 0.95, "specific": 0.95, "no_leakage": 0.2}) == 0.2
    assert score_of({"grounded": 0.95, "specific": None, "no_leakage": 0.2}) is None
    assert mean_of([0.2, 0.6]) == pytest.approx(0.4)
    assert mean_of([0.7, 0.7, 0.7]) == 0.7
    assert (mean_of([0.9, None]), mean_of([])) == (None, None)


def copied(tmp_path: Path, name: str, into: str = "logs") -> Path:
    """One of the hand-written logs copied under tmp_path, so a test may grow or remove it."""

    folder = tmp_path / into
    folder.mkdir(exist_ok=True)
    source = next(LOGS.rglob(name))
    return Path(shutil.copy(source, folder / name))


def changed_between_passes(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[], None]
) -> None:
    """The second walk of the input finds what `change` did after the census: the walk over the set's logs wrapped to run it before its second opening."""

    from thirdviewbench.data.build.draft import census as draft_census

    door = draft_census.sessions_in
    openings = {"count": 0}

    def opened(*args: object, **kwargs: object) -> object:
        openings["count"] += 1
        if openings["count"] == 2:
            change()

        return door(*args, **kwargs)

    monkeypatch.setattr(draft_census, "sessions_in", opened)


def test_a_log_grown_between_runs_is_the_same_session_done_by_its_source_id(
    tmp_path: Path,
) -> None:
    """A log that grew since its session was drafted is the same session, done: a rerun must draft nothing and write no second line, which the writer would refuse as key_repeated."""

    out = tmp_path / "records.jsonl"
    log = copied(tmp_path, "two.jsonl")

    first = draft(options(out, paths=(log,)))
    grown(log, UPSTREAM_B)
    again = draft(options(out, paths=(log,)))

    assert (first.kept, again.sessions, again.done, again.selected, again.kept) == (
        [UPSTREAM_B],
        1,
        1,
        [],
        [],
    )
    assert len(records_of(out)) == 1


def test_two_copies_of_one_session_in_one_input_keep_the_longer(tmp_path: Path) -> None:
    """Two copies of one session of different length in one input are one session: the longer stands, the rule being that a later copy extends the earlier, and one line is written."""

    out = tmp_path / "records.jsonl"
    short = copied(tmp_path, "two.jsonl", "first")
    long = copied(tmp_path, "two.jsonl", "second")
    grown(long, UPSTREAM_B)

    report = draft(options(out, paths=(short, long)))

    records = records_of(out)
    assert (report.sessions, report.selected, report.kept, len(records)) == (
        1,
        [UPSTREAM_B],
        [UPSTREAM_B],
        1,
    )
    assert len(records[0].messages) == 6


def test_a_session_changed_between_the_census_and_the_run_is_refused_by_its_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session whose log changed after the census is refused by its id, naming both hashes, never drafted under the new bytes and never left unaccounted."""

    out = tmp_path / "records.jsonl"
    log = copied(tmp_path, "two.jsonl")
    changed_between_passes(monkeypatch, lambda: grown(log, UPSTREAM_B))

    report = draft(options(out, paths=(log,)))

    assert (report.selected, report.kept, report.dropped, report.failed) == (
        [UPSTREAM_B],
        [],
        {},
        [],
    )
    (refused,) = report.refused_sessions
    assert (refused.source_id, refused.reason, refused.before) == (
        UPSTREAM_B,
        "changed since the census",
        SESSION_B,
    )
    assert re.fullmatch(r"[0-9a-f]{64}", refused.after or "")


def test_a_log_gone_between_the_census_and_the_run_is_listed_with_its_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A log the worker refuses on the second walk, a line that is not JSON written into it since the census, is listed as refused, and its selected session as not found again, so nothing vanishes between selected and the four ends."""

    out = tmp_path / "records.jsonl"
    log = copied(tmp_path, "two.jsonl")
    changed_between_passes(
        monkeypatch,
        lambda: log.write_text(
            "broken\n" + log.read_text(encoding="utf-8"), encoding="utf-8"
        ),
    )

    report = draft(options(out, paths=(log,)))

    assert report.refused == [RefusedLog(log=1, under=1, exit_code=1)]
    assert report.refused_sessions == [
        RefusedSession(
            source_id=identified(UPSTREAM_B),
            reason="not found again after the census",
        )
    ]
    assert (report.kept, report.dropped, report.failed) == ([], {}, [])


def test_every_selected_session_ends_in_exactly_one_of_kept_dropped_failed_or_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's invariant: the four ends partition the selected sessions. One session kept, one failed on a drafter's call, one changed between the census and the run; their union is the selected set and no session sits in two."""

    out = tmp_path / "records.jsonl"
    folder = tmp_path / "logs"
    copied(tmp_path, "one.jsonl")
    copied(tmp_path, "two.jsonl")
    third = folder / "three.jsonl"
    third.write_text(log_of(UPSTREAM_C, 1), encoding="utf-8")
    scripted(tmp_path, monkeypatch, {query_request(SESSION_B, "b"): {"status": 503}})
    changed_between_passes(monkeypatch, lambda: grown(third, UPSTREAM_C))

    report = draft(options(out, paths=(), log_folder=folder_given(folder)))

    ends = [
        set(report.kept),
        {dropped.source_id for dropped in dropped_of(out)},
        {failed.source_id for failed in report.failed},
        {refused.source_id for refused in report.refused_sessions},
    ]
    assert ends == [{UPSTREAM_A}, set(), {UPSTREAM_B}, {UPSTREAM_C}]
    assert set().union(*ends) == set(report.selected)
    assert sum(len(end) for end in ends) == len(report.selected) == 3


def test_a_records_file_whose_last_line_lacks_its_newline_is_ended_before_the_append(
    tmp_path: Path,
) -> None:
    """A valid last record with no newline after it must not have the next record joined onto its line: the run ends the line first, as the writer's own index rule has it."""

    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(LOG_A,)))
    out.write_bytes(out.read_bytes().rstrip(b"\n"))

    report = draft(options(out, paths=(LOG_B,)))

    text = out.read_text(encoding="utf-8")
    assert text.endswith("\n") and text.count("\n") == 2
    assert [record.source_id for record in records_of(out)] == [
        UPSTREAM_A,
        UPSTREAM_B,
    ]
    assert report.kept == [UPSTREAM_B]


def blank_query(blank: str) -> dict[str, object]:
    """Drafter a's queries reply for session B with one query blank, beside an ordinary one."""

    return {
        query_request(SESSION_B, "a"): {
            "json": {
                "queries": [blank, query(SESSION_B, "a", 2)],
                "full_detail": full_detail(SESSION_B, "a"),
            }
        }
    }


def blank_fact(blank: str) -> dict[str, object]:
    """Drafter a's facts reply for session B's first query with one fact blank, beside an ordinary one."""

    return {
        facts_request(SESSION_B, "a", query(SESSION_B, "a", 1)): {
            "json": {
                "facts": [blank, "a fact [true_in_log] [necessary] [specific] [vec f]"]
            }
        }
    }


@pytest.mark.parametrize(
    "replies",
    [
        blank_query("   "),
        blank_query("\u0085"),
        blank_fact("\t"),
        blank_fact("\u0085"),
    ],
    ids=[
        "a query of spaces",
        "a query of the next-line character",
        "a fact of a tab",
        "a fact of the next-line character",
    ],
)
def test_a_blank_candidate_is_outside_the_drafters_schema_and_counted(
    replies: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whitespace-only candidate must count as a reply outside the drafter's schema and never reach the record, where NonEmpty would end the run; under a floor of zero it would otherwise be kept.

    The worker's schema holds a candidate to JavaScript's non-space class, which lets U+0085
    through where Python's, the contract's, does not: the contract's rule is the one applied.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, replies)

    report = draft(options(out, paths=(LOG_B,), score=0.0))

    assert (report.kept, report.problems) == (
        [UPSTREAM_B],
        {"a drafter's reply outside its schema": 1},
    )


@pytest.mark.parametrize(
    ("log", "source_id", "reason"),
    [
        (
            last_reply_unnamed(log_of(UPSTREAM_C, 2)),
            UPSTREAM_C,
            "the last reply names no model",
        ),
        (
            log_of(UPSTREAM_C, 1, content=THINKING),
            UPSTREAM_C,
            "the session holds no reply",
        ),
        (
            without_replies(log_of(UPSTREAM_C, 1)),
            UPSTREAM_C,
            "the session holds no reply",
        ),
        (
            log_of(UPSTREAM_C, 1, content=[{"type": "text", "text": "   "}]),
            UPSTREAM_C,
            "the session holds no reply",
        ),
        (
            log_of(UPSTREAM_C, 1, content=[{"type": "text", "text": "\n"}]),
            UPSTREAM_C,
            "the session holds no reply",
        ),
    ],
    ids=[
        "a last reply naming no model after one that does",
        "a reply of thinking alone",
        "no reply at all",
        "a reply of spaces",
        "a reply of a newline",
    ],
)
def test_a_session_the_input_cannot_place_is_refused_at_the_door_before_any_call(
    log: str, source_id: str, reason: RefusalWords, tmp_path: Path
) -> None:
    """A session the tier cannot hold must be refused at the input door, listed, with no worker called: the drift is a paid session the writer refuses after.

    One with no reply, or no model on its last reply, would spend every call for nothing. The
    model is the last reply's own: a reply naming none leaves the session unfit, never under an
    earlier reply's model.
    """

    out = tmp_path / "records.jsonl"
    folder = tmp_path / "logs"
    folder.mkdir()
    (folder / "three.jsonl").write_text(log, encoding="utf-8")

    report = draft(
        options(
            out, paths=(), log_folder=folder_given(folder), scripts=FORBIDDEN_SCRIPTS
        )
    )

    assert (report.sessions, report.selected, report.kept, report.failed) == (
        0,
        [],
        [],
        [],
    )
    assert report.unfit == [
        RefusedSession(source_id=identified(source_id), reason=reason)
    ]


@pytest.mark.parametrize(
    "log",
    [
        log_of("cccccccc-cccc-4ccc-8ccc-cccccc\u0001ccccc", 1),
        log_of(UPSTREAM_C, 1, model="   "),
    ],
    ids=["a control character in the session id", "a blank model"],
)
def test_a_session_id_or_model_outside_the_readers_contract_is_refused_with_its_log_before_the_door(
    log: str, tmp_path: Path
) -> None:
    """A session id with a control character, or a blank model, is outside the reader's own contract, so the sessions reader refuses the log before the door sees a session.

    The log is listed among the refused logs by its name and line, no session is unfit, and no
    drafter is called.
    """

    out = tmp_path / "records.jsonl"
    folder = tmp_path / "logs"
    folder.mkdir()
    (folder / "three.jsonl").write_text(log, encoding="utf-8")

    report = draft(
        options(
            out, paths=(), log_folder=folder_given(folder), scripts=FORBIDDEN_SCRIPTS
        )
    )

    assert (report.sessions, report.selected, report.kept, report.failed) == (
        0,
        [],
        [],
        [],
    )
    assert report.refused == [RefusedLog(log=1, under=1, exit_code=1)]
    assert report.unfit == []


def test_a_reply_of_tool_calls_alone_is_a_reply_and_the_session_passes_the_door(
    tmp_path: Path,
) -> None:
    """A session whose one reply is a tool call with no text is work the person could ask about: the door lets it through and it is drafted, where a rule reading text alone would refuse it beside the thinking-only session."""

    out = tmp_path / "records.jsonl"
    folder = tmp_path / "logs"
    folder.mkdir()
    (folder / "three.jsonl").write_text(
        log_of(UPSTREAM_C, 1, content=TOOL_ONLY), encoding="utf-8"
    )

    report = draft(options(out, paths=(), log_folder=folder_given(folder)))

    assert (report.unfit, report.kept) == ([], [UPSTREAM_C])


@pytest.mark.parametrize(
    "content",
    [
        THINKING,
        [],
        [{"type": "text", "text": "\n"}],
        [{"type": "text", "text": "   "}],
        [{"type": "text", "text": "\u0085"}],
        [{"type": "tool_use", "id": "toolu_9", "input": {}}],
    ],
    ids=[
        "thinking alone",
        "an empty content array",
        "a newline",
        "spaces",
        "the next-line character",
        "a tool call with no name",
    ],
)
def test_a_trailing_record_with_no_usable_reply_leaves_the_session_model_to_the_last_reply(
    content: list[dict[str, object]], tmp_path: Path
) -> None:
    """A record after the last reply that contributes no usable reply by the door's own rule, no non-blank text and no named tool call, under another model, must not name the session model: the model is the last reply's own."""

    out = tmp_path / "records.jsonl"
    folder = tmp_path / "logs"
    folder.mkdir()
    (folder / "three.jsonl").write_text(
        trailing(log_of(UPSTREAM_C, 1), content, "other-model"), encoding="utf-8"
    )

    report = draft(options(out, paths=(), log_folder=folder_given(folder)))

    (record,) = records_of(out)
    assert (report.kept, record.session_model) == ([UPSTREAM_C], "example-model")


def test_an_opening_turn_blank_under_the_contract_is_unfit_and_the_session_beside_it_runs(
    tmp_path: Path,
) -> None:
    """An opening reader turn of U+0085 alone, which the worker's trim keeps and the contract's rule reads as blank, must leave that session unfit and the run whole, where the Run's task raised and aborted the plan over the folder."""

    out = tmp_path / "records.jsonl"
    folder = tmp_path / "logs"
    copied(tmp_path, "two.jsonl")
    (folder / "blank-opening.jsonl").write_text(
        log_of(UPSTREAM_C, 1).replace("Question 1 of the session.", "\\u0085"),
        encoding="utf-8",
    )

    report = plan(
        options(
            out, paths=(), log_folder=folder_given(folder), scripts=FORBIDDEN_SCRIPTS
        )
    )

    assert (report.sessions, report.selected) == (1, [UPSTREAM_B])
    assert report.unfit == [
        RefusedSession(
            source_id=identified(UPSTREAM_C), reason="the opening turn is blank"
        )
    ]


@pytest.mark.parametrize(
    ("rule", "kept", "unfit"),
    [
        (
            "Bash\t",
            [],
            [
                RefusedSession(
                    source_id=identified(UPSTREAM_C),
                    reason="the scrub left a field outside the contract",
                    place="messages.1.tool_calls.0.name",
                )
            ],
        ),
        ("Bash\tExampleCall", [UPSTREAM_C], []),
    ],
    ids=["the name emptied", "the name replaced"],
)
def test_a_scrub_that_empties_the_sole_tool_name_refuses_the_session_at_the_name(
    rule: str, kept: list[str], unfit: list[RefusedSession], tmp_path: Path
) -> None:
    """A call carries its name under the contract: a replacement that empties the sole tool call's name is refused at the name's place, as an emptied task is, where the text form kept the session with one empty call.

    A replacement that renames it leaves the reply usable and the session kept.
    """

    out = tmp_path / "records.jsonl"
    folder = tmp_path / "logs"
    folder.mkdir()
    (folder / "three.jsonl").write_text(
        log_of(UPSTREAM_C, 1, content=TOOL_ONLY), encoding="utf-8"
    )
    rules = tmp_path / "rules.tsv"
    rules.write_text(f"{rule}\n", encoding="utf-8")

    report = draft(
        options(out, paths=(), log_folder=folder_given(folder), scrub_list=rules)
    )

    assert (report.kept, report.unfit) == (kept, unfit)


@pytest.mark.parametrize(
    ("replaced", "reason", "place"),
    [
        ("Answer 1 of the session.", "the session holds no reply", None),
        (
            "Question 1 of the session.",
            "the scrub left a field outside the contract",
            "task",
        ),
    ],
    ids=["the sole answer", "the task"],
)
def test_a_scrub_that_empties_the_sole_answer_or_the_task_refuses_the_session_at_the_door(
    replaced: str,
    reason: str,
    place: str | None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The reply is judged after the scrub: a replacement that removes the sole answer leaves a session with no reply, unfit, where it was kept with an empty assistant message.

    One that empties the task is unfit too, where the Run's contract raised and aborted the run;
    its reason is the closed sentence with the field's place, never the survey's words, which
    carry the source and the row, and the line said names the session by its position alone.
    """

    out = tmp_path / "records.jsonl"
    folder = tmp_path / "logs"
    folder.mkdir()
    (folder / "three.jsonl").write_text(log_of(UPSTREAM_C, 1), encoding="utf-8")
    rules = tmp_path / "rules.tsv"
    rules.write_text(f"{replaced}\t\n", encoding="utf-8")

    report = draft(
        options(
            out,
            paths=(),
            log_folder=folder_given(folder),
            scrub_list=rules,
            scripts=FORBIDDEN_SCRIPTS,
        )
    )

    (refused,) = report.unfit
    err = capsys.readouterr().err
    assert (refused.source_id, report.sessions, report.failed) == (UPSTREAM_C, 0, [])
    assert (refused.reason, refused.place) == (reason, place)
    assert f"session refused, 1 of 1: {reason}\n" in err
    assert UPSTREAM_C not in err
    assert "String should" not in err


@pytest.mark.parametrize(
    ("first", "second", "kept", "unfit"),
    [
        (
            without_replies(log_of(UPSTREAM_C, 1)),
            log_of(UPSTREAM_C, 1),
            [UPSTREAM_C],
            [],
        ),
        (
            log_of(UPSTREAM_C, 1),
            without_replies(log_of(UPSTREAM_C, 1)),
            [UPSTREAM_C],
            [],
        ),
        (
            without_replies(log_of(UPSTREAM_C, 1)),
            without_replies(log_of(UPSTREAM_C, 1)),
            [],
            [
                RefusedSession(
                    source_id=identified(UPSTREAM_C),
                    reason="the session holds no reply",
                )
            ],
        ),
    ],
    ids=[
        "an unanswered copy then the answered one",
        "the answered copy then an unanswered one",
        "two unanswered copies",
    ],
)
def test_a_source_id_is_in_exactly_one_list_whatever_copies_the_walk_meets(
    first: str,
    second: str,
    kept: list[str],
    unfit: list[RefusedSession],
    tmp_path: Path,
) -> None:
    """Two copies of one source id resolve to one entry: an answered copy stands and no refusal of the other copy is listed, in either order, and two refused copies are one refusal, where the id sat both kept and unfit, or unfit twice."""

    out = tmp_path / "records.jsonl"
    folder = tmp_path / "logs"
    folder.mkdir()
    (folder / "first.jsonl").write_text(first, encoding="utf-8")
    (folder / "second.jsonl").write_text(second, encoding="utf-8")

    report = draft(options(out, paths=(), log_folder=folder_given(folder)))

    assert (report.kept, report.unfit) == (kept, unfit)


def test_one_sessions_messages_under_two_source_ids_are_drafted_once(
    tmp_path: Path,
) -> None:
    """One log copied under another session id is one session by its messages, the hash the writer keys the trajectory by: the census settles it before any call, so the writer meets one line for it.

    The id met first stands, the other is listed as its duplicate before any call, and one line is
    written.
    """

    out = tmp_path / "records.jsonl"
    log = copied(tmp_path, "two.jsonl")
    (log.parent / "under-another-id.jsonl").write_text(
        log.read_text(encoding="utf-8").replace(UPSTREAM_B, UPSTREAM_C),
        encoding="utf-8",
    )

    report = draft(options(out, paths=(), log_folder=folder_given(log.parent)))

    assert (report.sessions, report.selected, report.kept, len(records_of(out))) == (
        1,
        [UPSTREAM_B],
        [UPSTREAM_B],
        1,
    )
    assert report.unfit == [
        RefusedSession(
            source_id=identified(UPSTREAM_C),
            reason="the same messages as an earlier session, which stands for it",
        )
    ]


def test_two_kept_queries_of_one_text_at_similarity_one_each_get_their_own_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two kept queries of one text, which --similarity 1.0 allows, must both be kept and each get the facts drafted for them: a reply keyed by a handle of the text alone gave both the later one's.

    The vector named 3 has a cosine with itself a hair above one in floating point, which an
    unbounded cosine read as above the threshold, so the second query dropped.
    """

    out = tmp_path / "records.jsonl"
    same = f"same text [vec 3] {QUERY_MARKERS}"
    scripted(
        tmp_path,
        monkeypatch,
        {
            query_request(SESSION_B, "a"): {
                "json": {
                    "queries": [same, same],
                    "full_detail": full_detail(SESSION_B, "a"),
                }
            }
        },
    )

    report = draft(options(out, paths=(LOG_B,), similarity=1.0))

    (record,) = records_of(out)
    first, second = record.trajectory.queries[:2]
    assert (first.prompt, second.prompt, report.problems) == (same, same, {})
    assert len(first.facts) == len(second.facts) == 6
    assert {fact.text for fact in first.facts}.isdisjoint(
        fact.text for fact in second.facts
    )


@pytest.mark.parametrize(
    ("flags", "fragment"),
    [
        (
            ["--drafters", "example: ", "example:m"],
            "has no model id after its group's name",
        ),
        (
            ["--scorers", "example:", "example:m"],
            "has no model id after its group's name",
        ),
        (["--embedder", "example:  "], "has no model id after its group's name"),
        (["--tokenizer", "   "], "argument --tokenizer: blank"),
    ],
    ids=["a blank drafter", "a blank scorer", "a blank embedder", "a blank tokenizer"],
)
def test_a_blank_model_or_tokenizer_name_is_refused_at_the_parser(
    flags: list[str], fragment: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A blank model id after its group's name, or a blank tokenizer name, on the command line must be a usage error, exit 2 with a line that fits either, never a traceback or a worker's refusal later; the model's line names the form, never the text."""

    out = tmp_path / "records.jsonl"
    thresholds = [
        "--score",
        "0.7",
        "--similarity",
        "0.95",
        *MODELS_ARGV,
    ]

    with pytest.raises(SystemExit) as refused:
        build_parser().parse_args(
            [
                "root",
                "draft",
                "--log-folder",
                str(LOGS),
                "--out",
                str(out),
                *thresholds,
                *flags,
            ]
        )

    assert refused.value.code == 2
    assert fragment in capsys.readouterr().err


def test_the_options_refuse_one_scorer_where_two_or_more_are_averaged(
    tmp_path: Path,
) -> None:
    """The averaging needs two scorers, a rule the options keep for every run that calls: one scorer is refused naming the flag, and none is the --sessions-only run's alone."""

    with pytest.raises(
        ValueError, match="--scorers names one model: two or more are averaged"
    ):
        options(tmp_path / "records.jsonl", scorers=[SCORER_A])


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("scorers", ["  ", "example:m"]),
        ("scorers", ["example:m"]),
        ("scorers", ["example:m", "example:m"]),
        ("embedder", None),
        ("endpoints", []),
        ("embedder", "  "),
        ("tokenizer", "  "),
        ("drafters", ["example:m", "example:m"]),
        ("limit", -1),
        ("similarity", 0.0),
        ("retries", 101),
        ("scrub_list", "rules.tsv"),
        ("queries", True),
        ("backoff", "1"),
        ("candidates", 0),
        ("seed", -1),
        ("backoff_cap", -0.0),
        ("dry_run", "yes"),
        ("prompts", "2026-12-27.1"),
    ],
    ids=[
        "a blank scorer",
        "one scorer",
        "a scorer named twice",
        "the embedder missing beside the other roles",
        "no endpoint group beside the models",
        "a blank embedder",
        "a blank tokenizer",
        "a drafter named twice",
        "a limit below zero",
        "a similarity of zero",
        "retries past the most",
        "a scrub list that is no digest",
        "a boolean for a count",
        "a string for seconds",
        "no candidates",
        "a seed below zero",
        "a negative zero for seconds",
        "a string for a boolean",
        "a version where the prompts' hash is due",
    ],
)
def test_the_settings_refuse_what_the_parser_refuses(
    name: str, value: object, tmp_path: Path
) -> None:
    """The settings hold the parser's rules as types, so a report edited by hand, or a flag whose converter lapses, is refused the same way.

    A blank id, a drafter or a scorer named twice, one scorer where two or more are averaged, a
    role named without the others (the settings name every role, or none under
    --sessions-only), a limit below zero, a similarity of zero, retries past the most, a scrub
    list that is no digest, a boolean or a string where a number is due.
    """

    fields = settings_of(
        options(tmp_path / "records.jsonl"), dry_run=False
    ).model_dump()

    with pytest.raises(ValidationError, match=name):
        Settings.model_validate({**fields, name: value}, context=READ_BACK)


def test_an_interrupted_run_writes_its_report_with_what_it_paid_so_far(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run the user interrupts must leave a report, marked interrupted, that counts every send made up to the stop, the interrupted session's own included.

    A tally kept until a session ends lost all of a session interrupted midway, so a run stopped
    in its first session reported no cost. The stop lands on session A's first facts request, after its three queries calls, the two scorers' one batch each over the nine
    candidates and their one embed call, so those are the calls due, and no line is written.
    """

    out = tmp_path / "records.jsonl"
    first_facts = facts_request(SESSION_A, "a", query(SESSION_A, "a", 1))
    scripted(tmp_path, monkeypatch, {first_facts: {"hold": 120}})
    monkeypatch.setenv("STAND_IN_NOW", "0")

    with pytest.raises(StoppedError):
        draft(options(out, clock=InterruptingClock().clock()))

    report = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert (report.kept, report.interrupted, report.dropped, report.failed) == (
        [],
        True,
        {},
        [],
    )
    assert {model: cost.calls for model, cost in report.measured.models.items()} == {
        "example:drafter-a": 2,
        "example:drafter-b": 1,
        "example:drafter-c": 1,
        str(SCORER_A): 1,
        str(SCORER_B): 1,
        "example:embedder-model": 1,
    }
    assert out.read_text(encoding="utf-8") == ""


@pytest.mark.parametrize(
    ("script", "passes", "scorer_calls"),
    [
        ({"status": 429, "times": 1, "hold": 120}, 1, 2),
        ({"hold": 120}, 0, 1),
    ],
    ids=["a 429 then held", "held on the first attempt"],
)
def test_the_calls_before_a_hold_reach_the_tally_when_the_run_stops_during_the_hold(
    script: dict[str, object],
    passes: int,
    scorer_calls: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scorer's batch answered 429, then held when sent again, the run interrupted during its hold, counts both sends.

    A batch held on its first attempt is one send, counted the same, where a carry of zero
    attempts left the scorer out of the cost. Under the 429 the interrupt lands on the hold's
    pause, the retry's own wait passed.
    """

    out = tmp_path / "records.jsonl"
    held = score_request(SESSION_B, SCORER_A.id)
    scripted(tmp_path, monkeypatch, {held: script})
    monkeypatch.setenv("STAND_IN_NOW", "0")
    clock = InterruptingClock(passes=passes).clock()

    with pytest.raises(StoppedError):
        draft(options(out, paths=(LOG_B,), clock=clock))

    report = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    measured = {model: cost.calls for model, cost in report.measured.models.items()}
    assert (report.interrupted, report.kept, measured.get(str(SCORER_A))) == (
        True,
        [],
        scorer_calls,
    )
    assert report.measured.models[str(SCORER_A)].lost == 0


def test_the_calls_before_a_hold_are_counted_once_when_the_request_is_answered_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control for the hold: a request answered 429, held when sent again and answered after the pause is three sends, each counted once.

    The first scorer's query batch is answered 429, held when sent again and answered after the
    one pause, so its calls are those three sends and the five fact batches, and the second
    scorer's the six alone.
    """

    out = tmp_path / "records.jsonl"
    held = score_request(SESSION_B, SCORER_A.id)
    scripted(tmp_path, monkeypatch, {held: {"status": 429, "times": 1, "hold": 120}})
    monkeypatch.setenv("STAND_IN_NOW", "0")

    report = draft(options(out, paths=(LOG_B,)))

    assert (report.kept, len(report.holds)) == ([UPSTREAM_B], 1)
    assert (
        report.measured.models[str(SCORER_A)].calls,
        report.measured.models[str(SCORER_B)].calls,
    ) == (3 + 5, 1 + 5)


@pytest.mark.parametrize(
    ("replies", "interrupted", "problems"),
    [
        (
            {
                query_request(SESSION_B, "a"): {
                    "json": {"queries": ["only one"], "full_detail": "all of it"}
                },
                query_request(SESSION_B, "b"): {"hold": 120},
            },
            True,
            {"a drafter's reply outside its schema": 1},
        ),
        (
            {
                query_request(SESSION_B, "a"): {
                    "json": {
                        "queries": [
                            f"refused [refuse] {QUERY_MARKERS} [vec r]",
                            f"lost [fail] {QUERY_MARKERS} [vec l]",
                        ],
                        "full_detail": full_detail(SESSION_B, "a"),
                    }
                }
            },
            False,
            {"a candidate the scorer refused a question on": 2},
        ),
        (
            {
                query_request(SESSION_B, "a"): {
                    "json": {
                        "queries": [
                            f"refused [refuse] {QUERY_MARKERS} [vec r]",
                            query(SESSION_B, "a", 2),
                        ],
                        "full_detail": full_detail(SESSION_B, "a"),
                    }
                },
                score_request(SESSION_B, SCORER_B.id): {"hold": 120},
            },
            True,
            {"a candidate the scorer refused a question on": 1},
        ),
    ],
    ids=[
        "a shape failure beside an interrupted hold",
        "a refusal by both scorers beside a worker exit",
        "the first scorer's refusal beside the second scorer's interrupted hold",
    ],
)
def test_a_problem_a_completed_record_carries_reaches_the_report_whatever_ends_the_stage(
    replies: dict[str, object],
    interrupted: bool,
    problems: dict[str, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A problem on a record the route answered must be counted though a later request of the same stage is lost to a worker exit or left open by an interrupt, the second scorer's held batch after the first's answer among them.

    A count taken once the stage's records were all in vanished when the stage raised first.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, replies)
    monkeypatch.setenv("STAND_IN_NOW", "0")

    if interrupted:
        with pytest.raises(StoppedError):
            draft(options(out, paths=(LOG_B,), clock=InterruptingClock().clock()))
        report = Report.model_validate_json(
            report_path(out).read_text(encoding="utf-8")
        )
    else:
        report = draft(options(out, paths=(LOG_B,)))

    assert (report.interrupted, report.kept, report.problems) == (
        interrupted,
        [],
        problems,
    )


def test_a_problem_seen_before_a_failure_in_its_stage_reaches_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A drafter's reply outside its schema beside another drafter's call the route never answered must be counted in the failed session's report: a count kept until the session's end vanished when the stage raised first."""

    out = tmp_path / "records.jsonl"
    scripted(
        tmp_path,
        monkeypatch,
        {
            query_request(SESSION_B, "a"): {
                "json": {"queries": ["only one"], "full_detail": "all of it"}
            },
            query_request(SESSION_B, "b"): {"status": 503},
        },
    )

    report = draft(options(out, paths=(LOG_B,)))

    assert [failed.source_id for failed in report.failed] == [UPSTREAM_B]
    assert report.problems == {"a drafter's reply outside its schema": 1}


def test_a_problem_seen_before_an_interrupt_reaches_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A drafter's reply outside its schema in a session the user interrupts later must be counted in the report: a count kept until the session's end vanished with the stop."""

    out = tmp_path / "records.jsonl"
    scripted(
        tmp_path,
        monkeypatch,
        {
            query_request(SESSION_A, "a"): {"text": "no JSON here"},
            facts_request(SESSION_A, "a", query(SESSION_A, "b", 1)): {"hold": 120},
        },
    )
    monkeypatch.setenv("STAND_IN_NOW", "0")

    with pytest.raises(StoppedError):
        draft(options(out, clock=InterruptingClock().clock()))

    report = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert (report.interrupted, report.kept, report.problems) == (
        True,
        [],
        {"a drafter's reply outside its schema": 1},
    )


def test_a_run_with_nothing_selected_still_writes_its_report(tmp_path: Path) -> None:
    """A run that selects nothing, --limit 0 here, still writes its report beside where the records would go: the census of the input is the run's record even when no call follows."""

    out = tmp_path / "records.jsonl"

    report = draft(options(out, limit=0, scripts=FORBIDDEN_SCRIPTS))

    assert not out.exists()
    assert (
        Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
        == report
    )
    assert (report.sessions, report.selected, report.kept) == (2, [], [])


@pytest.mark.parametrize(
    "replies",
    [
        {
            query_request(SESSION_B, "a"): {
                "json": {
                    "queries": [
                        f"four wide [same] {QUERY_MARKERS}",
                        query(SESSION_B, "a", 2),
                    ],
                    "full_detail": full_detail(SESSION_B, "a"),
                }
            }
        },
        {
            **{
                query_request(SESSION_B, drafter, round_number): WEAK
                for drafter in "bc"
                for round_number in (0, 1)
            },
            query_request(SESSION_B, "a", 1): {
                "json": {
                    "queries": [
                        f"four wide [same] {QUERY_MARKERS}",
                        f"four wide too [near] {QUERY_MARKERS}",
                    ],
                    "full_detail": f"four wide unmarked {QUERY_MARKERS}",
                }
            },
        },
    ],
    ids=["within one round", "between the first round and the redraft"],
)
def test_vectors_of_two_widths_fail_the_session_and_never_the_run(
    replies: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An embedder answering vectors of two widths within one session is that session's failure, listed, where a bare ValueError in the cosine would have halted the run.

    Within one round, and between a round's survivors and the redraft's candidates, which a check
    over one round alone let through to the walk.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, replies)

    report = draft(options(out, paths=(LOG_B,)))

    assert report.failed == [
        Failed(
            source_id=identified(UPSTREAM_B),
            session_sha256=SESSION_B,
            error="embed: vectors of more than one width, 4 and 32",
            scorers={},
        )
    ]


@pytest.mark.parametrize(
    ("flags", "words"),
    [
        (["--similarity", "0"], "not a cosine above 0 and at most 1"),
        (["--out", "records.report.json"], "--out: names a report file"),
    ],
    ids=["a similarity of zero", "an out that is a report's name"],
)
def test_the_parser_reads_the_similarity_as_a_cosine_and_refuses_an_out_named_as_a_report(
    flags: list[str], words: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The similarity is a cosine, above zero and at most one, as root check reads its own; and an --out ending in .report.json would put the report at records.report.report.json beside a records file named as a report: both usage errors."""

    line = [
        "root",
        "draft",
        "--log-folder",
        str(LOGS),
        "--score",
        "0.7",
    ]
    given = dict(zip(flags[::2], flags[1::2], strict=True))
    out = given.get("--out", "records.jsonl")
    similarity = given.get("--similarity", "0.9")

    with pytest.raises(SystemExit) as refused:
        build_parser().parse_args(
            [*line, "--out", str(tmp_path / out), "--similarity", similarity]
        )

    assert refused.value.code == 2
    assert words in capsys.readouterr().err


@pytest.mark.parametrize(
    ("usage", "input_short", "output_short"),
    [(False, 1, 1), ("input", 0, 1), ("output", 1, 0)],
    ids=["no usage", "the input count alone", "the output count alone"],
)
def test_a_drafter_reply_without_a_usage_counts_as_a_call_whose_usage_was_not_reported(
    usage: object,
    input_short: int,
    output_short: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The report once summed a reply without a usage as 0 tokens, and one reporting a single count as no usage at all, a measured zero for unknown either way.

    Each count's coverage stands on its own: the call is counted and left out of the side the
    reply did not report.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {query_request(SESSION_B, "b"): {"usage": usage}})

    report = draft(options(out))

    models = report.measured.models
    b, a = models["example:drafter-b"], models["example:drafter-a"]
    assert (b.input_reported, b.output_reported) == (
        b.calls - input_short,
        b.calls - output_short,
    )
    assert (a.input_reported, a.output_reported) == (a.calls, a.calls)
    assert (b.input_tokens < a.input_tokens) == bool(input_short)
    assert (b.output_tokens < a.output_tokens) == bool(output_short)


def test_a_report_write_the_system_refuses_is_said_by_the_records_file_as_typed_and_the_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A records file reached through a link, in a folder the system refuses to write the report into: the error names the report by the path the command resolved, the link's target, which no line may carry.

    The write is stood in for by what a read-only folder raises, the resolved report's path as
    the error's filename, so the pin holds where the test runs as root. The command's renderer
    says the report beside the records file as typed and the kind alone.
    """

    target = tmp_path / "dest" / "planted-target.jsonl"
    target.parent.mkdir()
    link = tmp_path / "records.jsonl"
    link.symlink_to(target)
    real_write = Path.write_text

    def refusing_write(self: Path, *args: object, **kwargs: object) -> int:
        if self.name == report_path(target).name:
            raise PermissionError(13, "Permission denied", str(self))

        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", refusing_write)

    with pytest.raises(OSError) as refused:
        draft(
            replace(options(target), out=GivenFile(str(link), Resolved(link.resolve())))
        )

    line = os_words(refused.value)
    assert line == "the report beside records.jsonl: Permission denied"
    assert "planted-target" not in line
    assert not target.exists()


def test_a_blank_tool_name_refuses_the_log_at_the_worker_by_the_calls_place(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tool_use block naming a tool with spaces alone fails the contract's non-blank name in the turn's schema the worker checks: the log is refused before the door.

    The log is listed by its position and line with no session unfit, and neither the name's place's
    value nor the input reaches stderr.
    """

    folder = tmp_path / "logs"
    folder.mkdir()
    blank_tool = [
        {
            "type": "tool_use",
            "id": "toolu_1",
            "name": " ",
            "input": {"command": "planted-input-value"},
        }
    ]
    (folder / "three.jsonl").write_text(
        log_of(UPSTREAM_C, 1, content=blank_tool), encoding="utf-8"
    )
    out = tmp_path / "records.jsonl"

    report = draft(
        options(
            out, paths=(), log_folder=folder_given(folder), scripts=FORBIDDEN_SCRIPTS
        )
    )

    assert (report.sessions, report.unfit) == (0, [])
    assert report.refused == [RefusedLog(log=1, under=1, exit_code=1)]
    err = capsys.readouterr().err
    assert "input_value" not in err
    assert "planted-input-value" not in err


def test_the_transcript_over_a_stored_session_renders_a_cut_tool_output_as_the_renderer_does() -> (
    None
):
    """The draft reads a session the build wrote and renders it: a tool result stored in the cut form reaches the drafters as its head, the one marker naming the dropped tokens, and its tail.

    That is the same rendering the replay's renderer makes, and no truncation runs on the draft's
    path.

    Drifts silently without this: the transcript reading the stored object as text, or adding a
    marker of its own.
    """

    stored = stored_bytes(
        [
            Message(role="user", text="Run it.", kind="human", provenance="recorded"),
            Message(
                role="assistant",
                text="",
                tool_calls=[ToolCall(name="run", arguments={"command": "ls"})],
                kind="assistant",
                provenance="recorded",
            ),
            Message(
                role="tool",
                text=TruncatedText(
                    kind="truncated", head="a b\n", tail="\ny z", dropped_tokens=4
                ),
                kind="tool_result",
                provenance="recorded",
            ),
            Message(
                role="assistant", text="Done.", kind="assistant", provenance="recorded"
            ),
        ]
    )
    messages = messages_of(stored)
    run_read = Run(
        source="reader-1",
        source_id=UPSTREAM_A,
        pillar="coding",
        session_model="example-model",
        repository=None,
        task="Run it.",
        task_kind="session",
        language="en",
        verifiable=False,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=messages,
    )

    assert transcript(
        shipped().texts.drafter.frame, stripped_messages(run_read.messages)
    ) == (
        "user:\nRun it.\n\n"
        "assistant:\n[tool calls: run(command=ls)]\n\n"
        "tool:\na b\n\n[... 4 tokens dropped ...]\n\ny z\n\n"
        "assistant:\nDone."
    )
    assert (
        f"\n\ntool:\n{rendered_text(messages[2])}\n\nassistant:\nDone."
        in transcript(
            shipped().texts.drafter.frame, stripped_messages(run_read.messages)
        )
    )
    assert "tokens dropped" not in stored.decode()


def test_a_429_whose_failure_carries_a_retry_after_sets_the_stages_wait_before_the_resend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 429 the worker records with the route's Retry-After of three seconds is sent again after three seconds on the clock, the route's own ask, where the same 429 with no ask waits the policy's window of one; the resends are counted alike.

    Three runs of one session: bare, every request answered; the window form, a 429 once on
    every request carrying the marked query, then answered; the asked form, the same 429s with
    Retry-After 3. The two marked forms make the same scorer calls, more than the bare run by
    their 429s, and wait the same number of times, one second each in the window form, three in
    the asked form.
    """

    bare = draft(
        options(tmp_path / "bare.jsonl", paths=(LOG_B,), clock=StillClock().clock())
    )
    runs: dict[str, tuple[Report, list[float]]] = {}
    once: dict[str, object] = {"status": 429, "times": 1}
    for form, script in (
        ("window", once),
        ("asked", {**once, "retry_after": 3}),
    ):
        folder = tmp_path / form
        folder.mkdir()
        scripted(folder, monkeypatch, {score_request(SESSION_B, SCORER_A.id): script})
        clock = StillClock()
        report = draft(
            options(folder / "records.jsonl", paths=(LOG_B,), clock=clock.clock())
        )
        runs[form] = (report, clock.waits)

    window, window_waits = runs["window"]
    asked, asked_waits = runs["asked"]
    calls = {
        form: report.measured.models[str(SCORER_A)].calls
        for form, report in (("bare", bare), ("window", window), ("asked", asked))
    }
    assert calls["window"] == calls["asked"] > calls["bare"]
    assert (window_waits, asked_waits) == (
        [1.0] * len(window_waits),
        [3.0] * len(window_waits),
    )
    assert len(window_waits) >= 1
    assert [len(report.kept) for report in (bare, window, asked)] == [1, 1, 1]
    assert {
        report.measured.models[str(SCORER_A)].lost for report in (window, asked)
    } == {0}


def drained[T](steps: Generator[object, None, T]) -> T:
    """A stage's generator run to its end, its interim items passed over, its value returned."""

    try:
        while True:
            next(steps)
    except StopIteration as end:
        return end.value


def test_the_draft_call_spent_on_a_429_with_a_retry_after_is_sent_again_no_sooner_than_the_route_asked_and_both_calls_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The draft call itself under zero retries against a loopback route: a 429 with Retry-After 3 is its spent failure carrying the three seconds, and the stage waits them out.

    The second POST reaches the route no sooner than three seconds after the first, and the
    ledger holds two sends, the 429 and the answer.
    """

    def script(body: dict[str, object], ordinal: int) -> Answer:
        del body
        if ordinal == 1:
            return Answer(status=429, headers={"retry-after": "3"})

        return Answer(reply="a line")

    monkeypatch.setenv(KEY_VARIABLE, TOKEN)
    request = DraftRequest(
        id="0123456789ab:draft:0:m",
        model=None,
        messages=[DraftMessage(role="user", content="Write a line.")],
        reply_schema=None,
        max_tokens=64,
        reasoning=None,
    )
    ledger = Ledger(None)
    stop = threading.Event()
    clock = Clock(now=time.monotonic, sleep=lambda seconds, stop: stop.wait(seconds))

    with serving(script) as route:
        stage = Stage(
            scripts=Scripts(),
            models=Models(
                drafters=(grouped("m"),),
                scorers=(),
                pilot_scorers=(),
                embedder=grouped("e"),
                endpoints={GROUP: route.endpoint},
            ),
            window=1,
            retry=RETRY,
            clock=clock,
            run_hold=RunHold(),
            stop=stop,
            ledger=ledger,
            session="0" * 64,
        )
        records = drained(
            stage.ran(
                stage.drafter(grouped("m")),
                "draft",
                "draft",
                grouped("m"),
                [request],
                no_problem,
            )
        )
        received = route.received()

    kinds = [ledger.resolutions[send.id].kind for send in ledger.sends]
    assert [(record.attempts, record.failure) for record in records] == [(1, None)]
    assert len(received) == 2
    assert received[1].at - received[0].at >= 3.0
    assert (kinds, ledger.cost().models["example:m"].calls, ledger.open) == (
        ["retryable", "ok"],
        2,
        set(),
    )


def no_problem(index: int, record: Draft) -> tuple[()]:
    """No record of the loopback pin carries a problem."""

    del index, record

    return ()


class OtherCallRefusalError(RunnerRefusalError):
    """A refusal of a call other than the draft's, as a runner tomorrow may raise one: the base class alone, none of RefusedRequestError's fields."""


def test_a_refusal_of_any_call_ends_the_round_with_the_records_before_it_read_for_the_providers_verdict() -> (
    None
):
    """The stage reads a round's records for the provider's verdict before raising the refusal that ended it, whatever call refused: a 413 on request one and a base-class refusal on request two end the session as oversize, not refused.

    Caught by RefusedRequestError alone, a refusal of another call would pass the round's records
    by and end the session where the provider's 413 should; the send open for the refused request
    is resolved as lost when the run ends either way.
    """

    requests = [
        DraftRequest(
            id=f"0123456789ab:draft:{index}:m",
            model=None,
            messages=[DraftMessage(role="user", content="Write a line.")],
            reply_schema=None,
            max_tokens=64,
            reasoning=None,
        )
        for index in range(2)
    ]

    def runner(pulled: Iterable[BaseModel], window: int) -> Iterator[Draft | None]:
        del window
        for line, request in enumerate(pulled, 1):
            assert isinstance(request, DraftRequest)
            if line == 2:
                raise OtherCallRefusalError(f"request {line}: refused")

            yield unanswered_record(
                request,
                "m",
                1,
                DraftFailure(
                    kind="status",
                    status=413,
                    retry_after=None,
                    message="the route answered with an HTTP status",
                    reply_bytes=None,
                    opening=None,
                ),
                None,
            )

    ledger = Ledger(None)
    stage = Stage(
        scripts=Scripts(),
        models=Models(
            drafters=(grouped("m"),),
            scorers=(),
            pilot_scorers=(),
            embedder=grouped("e"),
            endpoints=ENDPOINTS,
        ),
        window=1,
        retry=RETRY,
        clock=StillClock().clock(),
        run_hold=RunHold(),
        stop=threading.Event(),
        ledger=ledger,
        session="0" * 64,
    )
    kept: dict[int, Draft] = {}

    def keep(index: int, record: Draft) -> None:
        kept[index] = record

    with pytest.raises(OversizeError) as ended:
        drained(
            stage.ran(
                runner, "draft", "draft", grouped("m"), requests, no_problem, keep
            )
        )

    assert (ended.value.status, sorted(kept), ledger.open) == (413, [0], set())

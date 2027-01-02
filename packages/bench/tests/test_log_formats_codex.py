"""The codex adapter on the Python side: the format table's row with its stop table, the walk's flags, the scan's refusal of a format it has no reader for, and the help.

Then the synthetic rollout through the real worker into the audit's windows and the draft's
transcript, the hand-written rollout per status word under packages/gateway/tests/data/sessions/codex/ends through
the worker, and the end rule judging each tail's stop word by the table of its own format, the
API's reason for an incomplete output counted beside the cut.
"""

import re
import threading
from pathlib import Path

import pytest
from helpers.audit import QUESTIONS_FILE, RETRY, StillClock
from helpers.endpoint import ENDPOINT_ARGV, GROUP

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.codex import CODEX_MARKERS, CodexMarkers
from thirdviewbench.contracts.refusal import Given, RefusalError, RuleError, log_place
from thirdviewbench.contracts.sessions import (
    LOG_FORMATS,
    READER_RULE,
    End,
    LogFormat,
    RosterReason,
    Tail,
    Turn,
)
from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.data.audit.walk.walk import (
    Log,
    Read,
    Reading,
    log_turns,
    window_words,
    windows_of,
)
from thirdviewbench.data.build.draft.input import reader_source, runs_of
from thirdviewbench.data.build.draft.prompts import shipped, transcript
from thirdviewbench.data.build.text.boilerplate import stripped_messages
from thirdviewbench.data.scan.logs import READERS
from thirdviewbench.data.survey.sources.formats.claude_code import (
    NO_STOP_REASON,
    SURVEY_FLAGS,
    end_of,
)
from thirdviewbench.readers.adapters import (
    ADAPTERS,
    NO_STOP_REASONS,
    Adapter,
    every_end_worded,
)
from thirdviewbench.workers import GATEWAY, PACKAGE, SCRIPTS

DATA = PACKAGE / "tests" / "data"
WORKER_DATA = GATEWAY / "tests" / "data"
CODEX = WORKER_DATA / "sessions" / "codex"
ROLLOUT = CODEX / "rollout.jsonl"
PINNED_TURNS = CODEX / "turns.jsonl"
PINNED_TAILS = CODEX / "tails.jsonl"
ENDS = CODEX / "ends"
SCAN = DATA / "scan"
AUDIT_LOGS = DATA / "audit" / "sessions"
READING = Reading("codex")
SESSION = "0c0c0c0c-0c0c-4c0c-8c0c-0c0c0c0c0c0c"

# The fact the survey counts on a report cut at an incomplete item, the codex table's; the API's reason rides beside it as the word, a colon and the reason.
CUT = "report cut at an incomplete item"

# The command lines of the two commands that read logs through the worker, past every required flag but --log-format.
AUDIT_RUN = [
    "audit",
    "run",
    "--questions",
    str(QUESTIONS_FILE),
    str(AUDIT_LOGS),
    "--model",
    f"{GROUP}:m",
    *ENDPOINT_ARGV,
]
ROOT_DRAFT = [
    "root",
    "draft",
    str(AUDIT_LOGS),
    "--out",
    "{out}/records.jsonl",
    "--score",
    "0.5",
    "--similarity",
    "0.9",
    "--drafters",
    f"{GROUP}:d",
    "--scorers",
    f"{GROUP}:s",
    f"{GROUP}:s2",
    "--embedder",
    f"{GROUP}:e",
    *ENDPOINT_ARGV,
]
AUDIT_SCAN = [
    "audit",
    "scan",
    "--root",
    f"alpha={SCAN / 'alpha'}",
    "--words",
    str(SCAN / "words"),
    "--out",
    "{out}",
]

# The session as every model of the draft reads it, built from the pinned turns alone: the harness blocks, the event copies and the reasoning never reach it.
EXPECTED_TRANSCRIPT = """user:
Keep every reply under ten words.

assistant:
Understood.

user:
List the files here.

assistant:
[tool calls: shell(command=ls, workdir=/example/project)]

assistant:
Two files: a.txt and b.txt.

user:
Describe this.

assistant:
[tool calls: apply_patch(*** Begin Patch
*** Add File: notes.txt
+A small picture.
*** End Patch), local_shell_call(type=exec, command=cat, notes.txt), web_search_call(type=search, query=example query)]

assistant:
A small picture.

user:
Thanks.

assistant:
Welcome."""


def with_out(argv: list[str], out: Path) -> list[str]:
    """The command line with `out` where its --out goes."""

    return [part.replace("{out}", str(out)) for part in argv]


def refused(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """A command line refused at exit 2, its stderr handed back."""

    with pytest.raises(SystemExit) as refusal:
        build_parser().parse_args(argv)

    assert refusal.value.code == 2

    return capsys.readouterr().err


def help_of(command: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """The command's help text on one line, argparse's wrapping undone, so a phrase is found whole."""

    with pytest.raises(SystemExit):
        build_parser().parse_args([*command, "--help"])

    return " ".join(capsys.readouterr().out.split())


def test_the_format_table_holds_a_row_per_adapter_and_the_codex_row_keys_on_the_log_itself_with_no_file_name_rule() -> (
    None
):
    """A reader that branched on the format's name would miss the third adapter: the table holds one row per --log-format value, and codex's says the key is the log's own, no agent-*.jsonl rule, no structural relay rule of the scan's.

    The worker tells a subagent's rollout apart by its session_meta, so a walk hands it every file.
    """

    assert (
        tuple(ADAPTERS) == LOG_FORMATS == ("claude-code", "generic", "codex", "staging")
    )
    assert ADAPTERS["codex"] == Adapter(
        keys_by_content=False,
        subagents_apart=False,
        harness_relays=False,
        stop_reasons=CODEX_MARKERS.stop_reasons,
        worker=True,
    )
    assert ADAPTERS["generic"].stop_reasons == NO_STOP_REASONS
    assert READING.args() == ["--log-format", "codex"]
    assert (READING.keys_by_content, READING.subagents_apart) == (False, False)


@pytest.mark.parametrize(
    "argv", [AUDIT_RUN, ROOT_DRAFT], ids=["audit run", "root draft"]
)
def test_audit_run_and_root_draft_take_codex_as_a_choice(
    argv: list[str], tmp_path: Path
) -> None:
    """The two commands that read logs through the worker take the third adapter at the command line: --log-format codex parses, and the walk's flags name it."""

    args = build_parser().parse_args(
        [*with_out(argv, tmp_path / "out"), "--log-format", "codex"]
    )

    assert args.log_format == "codex"
    assert Reading(args.log_format, args.relay_patterns).args() == [
        "--log-format",
        "codex",
    ]


def test_the_scan_refuses_codex_as_a_choice_naming_the_two_formats_it_reads_and_not_the_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The scan reads logs through its own Python readers, of which it has two: a format with no reader is refused at the command line among the choices, before any root is read, never met as a missing key once the walk begins."""

    out = tmp_path / "out"

    err = refused([*with_out(AUDIT_SCAN, out), "--log-format", "codex"], capsys)

    assert tuple(READERS) == ("claude-code", "generic")
    assert (
        "argument --log-format: invalid choice (choose from 'claude-code', 'generic')"
        in err
    )
    assert "codex" not in err
    assert not out.exists()


def test_the_help_of_audit_run_and_root_draft_names_codex_and_the_scans_help_names_its_two_readers_alone(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The flag's help is where a reader learns the adapters: the two commands that read through the worker describe codex beside the other two, and the scan describes the two it reads."""

    for command in (["audit", "run"], ["root", "draft"]):
        assert "codex, Codex CLI's rollout files" in help_of(command, capsys)

    scan = help_of(["audit", "scan"], capsys)
    assert "claude-code, Claude Code's own logs" in scan
    assert "generic, a role-and-message JSONL" in scan
    assert "codex" not in scan


def test_the_synthetic_rollout_reads_through_the_walk_into_the_pinned_records_the_audits_windows_and_the_drafts_transcript() -> (
    None
):
    """The audit's window and the draft's transcript are built from the worker's turns alone, so a codex session must look like a claude-code one past the worker.

    The walk over the synthetic rollout through the real worker yields the pinned turns and tail
    under the walk's own path; each turn's window counts its text blocks and closes at the next
    turn, the last open; the draft's door builds one Run whose transcript reads as every model
    reads a session, the harness blocks, the event copies and the reasoning never in it.
    """

    log = Log(
        ROLLOUT,
        1,
        Given("rollout.jsonl"),
        Given(str(ROLLOUT)),
        1,
        log_place(1, 1),
    )
    pinned = [
        Turn.model_validate_json(line).model_copy(update={"path": str(ROLLOUT)})
        for line in PINNED_TURNS.read_text(encoding="utf-8").splitlines()
    ] + [
        Tail.model_validate_json(line).model_copy(
            update={
                "path": str(ROLLOUT),
                "end": "report",
                "wordless": 0,
                "stop_reason": "completed",
            }
        )
        for line in PINNED_TAILS.read_text(encoding="utf-8").splitlines()
    ]

    handed = list(
        log_turns(
            [log],
            SCRIPTS / "sessions.mts",
            READING,
            True,
            RETRY,
            StillClock().clock(),
            threading.Event(),
            SURVEY_FLAGS,
        )
    )

    assert len(handed) == 1
    assert isinstance(handed[0], Read)
    assert handed[0].records == pinned

    turns = [record for record in handed[0].records if isinstance(record, Turn)]
    windows = windows_of(turns)
    assert [window_words(windows[turn.uuid]) for turn in turns] == [
        "1 block(s), closed",
        "1 block(s), closed",
        "1 block(s), closed",
        "1 block(s), open",
    ]

    runs = list(runs_of(handed[0].records, "reader"))
    assert len(runs) == 1
    run = runs[0]
    assert isinstance(run, Run)
    assert (run.source_id, run.session_model, run.ended) == (
        SESSION,
        "example-model-mini",
        True,
    )
    assert run.facts == {}
    assert run.task == "Keep every reply under ten words."
    assert (
        transcript(shipped().texts.drafter.frame, stripped_messages(run.messages))
        == EXPECTED_TRANSCRIPT
    )
    assert reader_source("codex", "reader").source_url == (
        "the reader's own session logs, read through the codex adapter, published nowhere"
    )


def tail_under(
    log_format: LogFormat, end: End, stop: str | None, reason: str | None = None
) -> Tail:
    """A tail as the worker writes one under --survey through `log_format`, ending `end` on a last reply under the stop word `stop`, None for a reply with none, with the API's `reason` for an incomplete output beside it where the reply carried one."""

    return Tail.model_validate(
        {
            "kind": "tail",
            "session_id": SESSION,
            "path": "<log>",
            "span": [],
            "model": None,
            "reader_rule": READER_RULE,
            "log_format": log_format,
            "relay_patterns": {"source": "none"},
            "end": end,
            "wordless": 0,
            "stop_reason": stop,
            "incomplete_reason": reason,
        }
    )


@pytest.mark.parametrize(
    ("log_format", "end", "stop", "reason", "ended", "facts"),
    [
        ("codex", "report", "completed", None, True, {}),
        ("codex", "report", "completed", "max_output_tokens", True, {}),
        ("codex", "report_cut", "incomplete", None, False, {CUT: 1}),
        (
            "codex",
            "report_cut",
            "incomplete",
            "max_output_tokens",
            False,
            {CUT: 1, "incomplete: max_output_tokens": 1},
        ),
        ("codex", "open", "incomplete", "max_output_tokens", False, {}),
        (
            "codex",
            "report_discarded",
            "failed",
            None,
            False,
            {"report discarded: a failed item": 1},
        ),
        (
            "codex",
            "report_discarded",
            "cancelled",
            None,
            False,
            {"report discarded: a cancelled item": 1},
        ),
        ("codex", "report", "in_progress", None, True, {"stop reason in_progress": 1}),
        (
            "codex",
            "report",
            "queued",
            "max_output_tokens",
            True,
            {"stop reason queued": 1, "queued: max_output_tokens": 1},
        ),
        ("codex", "report", "max_tokens", None, True, {"stop reason max_tokens": 1}),
        ("codex", "report_without_stop_reason", None, None, True, {NO_STOP_REASON: 1}),
        (
            "claude-code",
            "report",
            "completed",
            None,
            True,
            {"stop reason completed": 1},
        ),
        (
            "claude-code",
            "report",
            "incomplete",
            None,
            True,
            {"stop reason incomplete": 1},
        ),
        (
            "claude-code",
            "report_cut",
            "max_tokens",
            None,
            False,
            {"report cut at the token limit": 1},
        ),
        ("generic", "report", "completed", None, True, {"stop reason completed": 1}),
        (
            "generic",
            "report_without_stop_reason",
            None,
            None,
            True,
            {NO_STOP_REASON: 1},
        ),
    ],
    ids=[
        "codex completed, its own shape-deciding word",
        "codex completed with a reason beside it, nothing counted",
        "codex incomplete, its own cut word",
        "codex incomplete with the API's reason, counted beside the cut",
        "codex incomplete on a call last, open, nothing counted, the reason included",
        "codex failed, a discarded report",
        "codex cancelled, a discarded report",
        "codex in_progress, never a final state, counted by the word",
        "codex queued with a reason, both counted by the word",
        "codex max_tokens, the Claude API's word, counted",
        "codex without a status",
        "claude-code completed, codex's word, counted",
        "claude-code incomplete, codex's cut word, counted",
        "claude-code max_tokens, its own cut",
        "generic completed, counted under the empty table",
        "generic without a stop reason",
    ],
)
def test_the_end_rule_judges_a_tails_stop_word_by_the_table_of_its_own_format(
    log_format: LogFormat,
    end: End,
    stop: str | None,
    reason: str | None,
    ended: bool,
    facts: dict[str, int],
) -> None:
    """A codex run read against the Claude Code roster carried `stop reason completed` on every ordinary run: the end rule counts a tail's word by the stop table of the format the tail was read under.

    Codex's completed is a report with no fact, its incomplete a cut report and its failed and
    cancelled a discarded one, each counting the table's fact; a word outside its own format's
    table is counted by the word whichever format it is at home in, and generic's empty table
    counts every word. The API's reason for an incomplete output is counted beside whatever the
    word counts, as the word, a colon and the reason, and nothing where the word counts nothing.
    """

    assert end_of(tail_under(log_format, end, stop, reason)) == (ended, facts)


@pytest.mark.parametrize(
    ("name", "end", "stop", "reason", "ended", "facts"),
    [
        ("completed", "report", "completed", None, True, {}),
        ("incomplete", "report_cut", "incomplete", None, False, {CUT: 1}),
        (
            "incomplete-with-reason",
            "report_cut",
            "incomplete",
            "max_output_tokens",
            False,
            {CUT: 1, "incomplete: max_output_tokens": 1},
        ),
        (
            "failed",
            "report_discarded",
            "failed",
            None,
            False,
            {"report discarded: a failed item": 1},
        ),
        (
            "cancelled",
            "report_discarded",
            "cancelled",
            None,
            False,
            {"report discarded: a cancelled item": 1},
        ),
        (
            "in_progress",
            "report",
            "in_progress",
            None,
            True,
            {"stop reason in_progress": 1},
        ),
        ("queued", "report", "queued", None, True, {"stop reason queued": 1}),
        ("paused", "report", "paused", None, True, {"stop reason paused": 1}),
        (
            "no-status",
            "report_without_stop_reason",
            None,
            None,
            True,
            {NO_STOP_REASON: 1},
        ),
    ],
    ids=[
        "completed",
        "incomplete",
        "incomplete with incomplete_details.reason",
        "failed",
        "cancelled",
        "in_progress, never a final state",
        "queued, never a final state",
        "paused, a word of no table",
        "no status",
    ],
)
def test_a_rollout_through_the_worker_ends_by_codex_s_own_table_per_status(
    name: str,
    end: End,
    stop: str | None,
    reason: str | None,
    ended: bool,
    facts: dict[str, int],
) -> None:
    """The worker's codex adapter and the end rule read one table, contracts/codex.py's, each from its own side, so a word added to it tomorrow moves both or neither.

    A hand-written rollout per word of the table and per word beside it, the one with the API's
    reason for an incomplete output, a word the table does not know and a reply without a status,
    packages/gateway/tests/data/sessions/codex/ends, comes back through the real worker with the end, the stop word
    and the reason the table gives, and the end rule counts what the table says, the reason beside
    the cut and the word of no table by the word.
    """

    path = ENDS / f"{name}.jsonl"
    log = Log(path, 1, Given(path.name), Given(str(path)), 1, log_place(1, 1))

    handed = list(
        log_turns(
            [log],
            SCRIPTS / "sessions.mts",
            READING,
            True,
            RETRY,
            StillClock().clock(),
            threading.Event(),
            SURVEY_FLAGS,
        )
    )

    assert len(handed) == 1
    assert isinstance(handed[0], Read)
    tail = handed[0].records[-1]
    assert isinstance(tail, Tail)
    assert (tail.log_format, tail.end, tail.stop_reason, tail.incomplete_reason) == (
        "codex",
        end,
        stop,
        reason,
    )
    assert end_of(tail) == (ended, facts)


def test_the_adapter_rows_are_refused_when_an_end_has_a_word_in_no_table() -> None:
    """An end of contracts/sessions.py added tomorrow with a word in no adapter's table would be vocabulary no reader reaches: the rows are refused where the tables are gathered, before any worker reads a log.

    The rows as shipped pass, the Claude Code table reaching every end and codex's report_cut and
    report_discarded: without the Claude Code table report_refused has no word and the rows are
    refused, and without codex's they still pass.
    """

    def without(emptied: LogFormat) -> dict[LogFormat, Adapter]:
        return {
            log_format: row._replace(stop_reasons=NO_STOP_REASONS)
            if log_format == emptied
            else row
            for log_format, row in ADAPTERS.items()
        }

    with pytest.raises(RuleError, match=re.escape(RosterReason.END_UNLISTED)):
        every_end_worded(without("claude-code"))
    assert every_end_worded(without("codex")) == without("codex")
    assert every_end_worded(dict(ADAPTERS)) == ADAPTERS


def test_the_codex_roster_lists_no_word_under_two_readings() -> None:
    """A word listed as both contradicting and the shape's own is refused where the roster is built, before any worker reads it, the check test_survey_claude_code runs over the Claude Code roster run over codex's; the roster as shipped passes."""

    roster = CODEX_MARKERS.model_dump()
    table = roster["stop_reasons"]
    twice = {
        **roster,
        "stop_reasons": {
            **table,
            "shape_deciding_stop_reasons": [
                *table["shape_deciding_stop_reasons"],
                "incomplete",
            ],
        },
    }

    with pytest.raises(RefusalError, match=re.escape(RosterReason.WORD_TWICE)):
        CodexMarkers.model_validate(twice)
    assert CodexMarkers.model_validate(roster) == CODEX_MARKERS

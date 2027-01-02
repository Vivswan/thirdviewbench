"""The sessions worker's calls on the Python side.

The arguments are the log's tool_use input, which the draft's door hands the survey's Message and
the transcript renders; the audit's window names a call alone; the shape before, names without
calls, is refused at its place. The input is carried as the log's own JSON text, so a number past
2^53 and an object's integer-like keys reach here as the log wrote them, and the session id is a
function of the log's bytes alone.
"""

import json
from pathlib import Path

import pytest
from helpers.audit import a_turn
from helpers.root_draft import (
    FORBIDDEN_SCRIPTS,
    UPSTREAM_A,
    UPSTREAM_B,
    log_of,
    options,
)

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.sessions import (
    ReadingLine,
    SessionsRecord,
    SessionsRequest,
    ToolCalls,
    Turn,
)
from thirdviewbench.contracts.survey.run import Run, ToolCall
from thirdviewbench.data.audit.run import marker_of
from thirdviewbench.data.audit.walk.walk import reader_turns, texts_of
from thirdviewbench.data.build.draft.input import runs_of
from thirdviewbench.data.build.draft.prompts import shipped, transcript
from thirdviewbench.data.build.draft.run import plan
from thirdviewbench.data.build.text.boilerplate import stripped_messages
from thirdviewbench.workers import GATEWAY, PACKAGE, SCRIPTS, run_worker

SESSIONS = SCRIPTS / "sessions.mts"
LOG = PACKAGE / "tests" / "data" / "root-draft" / "sessions" / "a" / "one.jsonl"
TURNS = GATEWAY / "tests" / "data" / "sessions" / "turns.jsonl"

# The two calls the log holds, each tool_use block's name and input.
RENAME = ToolCall(name="Bash", arguments={"command": "git branch -m feat/example"})
NOTE = ToolCall(name="Edit", arguments={"file_path": "CHANGELOG.md"})

# Two inputs apart in a number past 2^53 alone, which a double cannot tell apart, and an input whose keys no JS object keeps in this order.
PAST_DOUBLE = 9007199254740993
EVEN_NEIGHBOUR = 9007199254740992
MIXED_KEYS: dict[str, object] = {"z": 1, "10": 2, "2": 3, "a": 4}


def one_call(folder: Path, source_id: str, arguments: dict[str, object]) -> Path:
    """A one-turn log of `source_id` under `folder`, its reply one Bash call with `arguments` as its input."""

    block: dict[str, object] = {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "Bash",
        "input": arguments,
    }
    path = folder / f"{source_id[:8]}.jsonl"
    path.write_text(log_of(source_id, 1, content=[block]), encoding="utf-8")

    return path


def read_run(path: Path) -> Run:
    """The one Run of the log at `path`, through the real worker under the claude-code adapter with the flags the door passes, the reading line left aside as the walk leaves it."""

    records = run_worker(
        SESSIONS,
        ["--log-format", "claude-code", "--tail", "--survey"],
        [SessionsRequest(path=str(path))],
        SessionsRecord,
    )

    (run,) = runs_of(
        (line.root for line in records if not isinstance(line.root, ReadingLine)),
        "reader",
    )

    assert isinstance(run, Run)
    return run


def test_the_drafts_calls_carry_the_workers_arguments_and_the_transcript_renders_them() -> (
    None
):
    """The real worker over the hand-written log, through the door: the Run's two messages of calls carry the tool_use inputs as their arguments, where a worker naming the tools alone left them None, and each tool's result is a message of its kind.

    The transcript shows each call rendered at read.
    """

    run = read_run(LOG)

    assert [(message.kind, message.tool_calls) for message in run.messages] == [
        ("human", []),
        ("assistant", [RENAME]),
        ("tool_result", []),
        ("assistant", []),
        ("human", []),
        ("assistant", [NOTE]),
        ("tool_result", []),
        ("assistant", []),
    ]
    assert "[tool calls: Bash(command=git branch -m feat/example)]" in transcript(
        shipped().texts.drafter.frame, stripped_messages(run.messages)
    )
    assert "[tool calls: Edit(file_path=CHANGELOG.md)]" in transcript(
        shipped().texts.drafter.frame, stripped_messages(run.messages)
    )


def test_two_inputs_apart_past_two_to_the_fifty_third_are_two_sessions(
    tmp_path: Path,
) -> None:
    """Two sessions whose one call differs in a number past 2^53 alone take two ids and the plan selects both, where a double gave them one id and the plan read the second as the first's twin; each number reaches the door whole."""

    folder = tmp_path / "logs"
    folder.mkdir()
    first = one_call(folder, UPSTREAM_A, {"id": PAST_DOUBLE})
    second = one_call(folder, UPSTREAM_B, {"id": EVEN_NEIGHBOUR})

    report = plan(
        options(
            tmp_path / "records.jsonl", paths=(first, second), scripts=FORBIDDEN_SCRIPTS
        )
    )

    assert (report.sessions, sorted(report.selected)) == (
        2,
        sorted([UPSTREAM_A, UPSTREAM_B]),
    )
    assert [
        read_run(path).messages[1].tool_calls[0].arguments for path in (first, second)
    ] == [
        {"id": PAST_DOUBLE},
        {"id": EVEN_NEIGHBOUR},
    ]


def test_an_objects_integer_like_keys_keep_the_logs_order_into_the_turn_and_the_transcript(
    tmp_path: Path,
) -> None:
    """The keys z, 10, 2, a reach the Message in the log's order and the transcript renders them so, where a JS object put the integer-like keys first, changing the transcript and the session id."""

    run = read_run(one_call(tmp_path, UPSTREAM_A, MIXED_KEYS))

    (call,) = run.messages[1].tool_calls
    assert isinstance(call.arguments, dict)
    assert list(call.arguments) == ["z", "10", "2", "a"]
    assert "[tool calls: Bash(z=1, 10=2, 2=3, a=4)]" in transcript(
        shipped().texts.drafter.frame, stripped_messages(run.messages)
    )


def test_the_window_marks_a_call_by_its_name_alone() -> None:
    """The find call's window names the tools called and never their arguments, which bear nothing on the format rule and would carry a command or a path into the call's state: one call its name, several their count and names."""

    assert marker_of(ToolCalls(kind="tools", calls=[RENAME])) == "[tool: Bash]"
    assert (
        marker_of(ToolCalls(kind="tools", calls=[RENAME, NOTE]))
        == "[2 tool calls: Bash, Edit]"
    )


def test_a_span_item_naming_tools_without_their_calls_is_refused_at_its_place() -> None:
    """No reader forwards the shape before, tool names alone: a pinned turn with its calls replaced by names is refused at the item, the calls missing and the names an extra key, so an old worker output never passes as a turn."""

    pinned = json.loads(TURNS.read_text(encoding="utf-8").splitlines()[1])
    assert pinned["ai_after"][0]["kind"] == "tools"
    pinned["ai_after"][0] = {"kind": "tools", "names": ["Bash"]}

    with pytest.raises(RefusalError) as raised:
        Turn.model_validate(pinned)

    assert {
        (".".join(str(part) for part in error["loc"]), error["type"])
        for error in raised.value.error.errors()
    } == {
        ("ai_after.0.tools.calls", "missing"),
        ("ai_after.0.tools.names", "extra_forbidden"),
    }


def test_the_audit_folds_a_tool_results_spans_into_the_human_turns_around_it() -> None:
    """The walk judges the reader's own turns: a tool result's span before joins the next human turn's, its span after the previous human turn's, and its text reaches neither.

    A window runs from one reader turn to the next, as it did when the worker passed the results
    over.
    """

    first = a_turn(0, [], ["call made"])
    result = a_turn(1, ["call made"], ["reply"]).model_copy(
        update={"kind": "tool_result", "text": "a.txt"}
    )
    second = a_turn(2, ["reply"], [])

    folded = reader_turns([first, result, second])

    assert [
        (turn.turn_index, texts_of(turn.ai_before), texts_of(turn.ai_after))
        for turn in folded
    ] == [
        (0, [], ["call made", "reply"]),
        (2, ["call made", "reply"], []),
    ]
    assert "a.txt" not in [text for turn in folded for text in texts_of(turn.ai_after)]

"""The codex exec stream reader over hand-written streams: each item type as its row or no row, the facts and the problem it counts, the worker's turns and end, and every refusal of the stream's own by the line's position and a kind.

What would drift silently: a command and a file change gathered into one calls turn with the
item's own call field as the arguments, a reasoning item and a todo list no turn, an item's start
and its deltas passed over so a stream opening on an item.completed reads whole, an error item,
the thread's error event and a failed turn each a counted fact and never a problem or a word of the
run, a command's output never a turn, an MCP call a call of its tool with the item's arguments as
the input, passed or failed, its server, result and error never a turn or a fact, an item of a type
outside the table kept with its problem and never refused or named by its text, every member of the
table framed without that problem, a line that is no JSON, a record whose type is outside the event
types, an item.completed without its item, an item without a type or the field its type carries, a null
naming field and a text of another kind each refused by the line and the kind with no value of the
stream's in the line, a null command carried as the item wrote it and a null text a block without words
where a missing field is the refusal, the framing an adapter imports carrying a text as written with the
shape held by the stream reader alone, and a batch of streams reading as the streams read one by one. The
shared typed() helper's own refusal, a value of another kind, is read once in tests/test_survey_formats.py
and tests/test_survey_refusal_places.py.
"""

import json
import re
from pathlib import Path

import pytest

from thirdviewbench.data.survey.sources.formats import claude_code, codex_exec
from thirdviewbench.data.survey.sources.records import RowShapeError

# The source and the row a refusal names, both figures of the caller's.
SOURCE = "example-source"
ROW = 7

# The value the streams plant where a word, an id, a path or a type belongs: no refusal, problem or fact below carries it.
PLANTED = "/example/planted-text"

# The hand-written streams, one file each.
STREAMS = Path(__file__).parent / "data" / "survey" / "formats" / "codex-exec"

# The command and the patch of the complete stream, as the worker hands the calls on: the item's own call field as the arguments.
TRAIN = ("command_execution", {"command": "python train.py --epochs 1"})
README = ("file_change", {"changes": [{"path": "output/README.md", "kind": "add"}]})

# The event types a refusal lists, in the module's order.
EVENT_LIST = ", ".join(codex_exec.EVENT_TYPES)

# A finished item of each type the table reads, with the field its type carries and nothing else.
ITEM_OF: dict[str, dict[str, object]] = {
    "agent_message": {"text": "Done."},
    "reasoning": {"text": PLANTED},
    "command_execution": {"command": "ls"},
    "web_search": {"query": "how to fine-tune"},
    "file_change": {"changes": []},
    "tool_call": {"tool": "example_tool"},
    "mcp_tool_call": {"tool": "example_tool", "arguments": {"path": "data/a.csv"}},
    "todo_list": {"items": []},
    "error": {"message": PLANTED},
}


def stream(name: str) -> str:
    """The hand-written stream's text."""

    return (STREAMS / f"{name}.jsonl").read_text(encoding="utf-8")


def read(name: str, row: int | None = ROW) -> claude_code.Session:
    """The hand-written stream through the reader as one log."""

    return codex_exec.turns_of(stream(name), SOURCE, row)


def completed(item: dict[str, object]) -> str:
    """One item.completed line of the item."""

    return json.dumps({"type": "item.completed", "item": item}) + "\n"


def test_the_complete_stream_reads_as_the_table_says_and_ends_on_its_closing_text() -> (
    None
):
    """The command and the patch, finished between the two texts, gather into one calls turn named by their types with the item's call field as the arguments, and the closing text ends the run.

    The thread and turn events, an item's start and its deltas are passed over; the reasoning item
    and the todo list are no turn; the closing text is a report with no stop reason, the worker's
    fact. No output, exit code or status of the command reaches a turn.
    """

    session = read("complete")

    assert session.turns == [
        ("assistant", "I will fine-tune on the training split.", []),
        ("assistant", "", [TRAIN, README]),
        ("assistant", "Done. The model is under output/ and scores 0.50.", []),
    ]
    assert (session.problems, session.ended) == ((), True)
    assert session.facts == {claude_code.NO_STOP_REASON: 1}
    assert "epoch 1" not in str(session.turns)
    assert "completed" not in str(session.turns)


def test_a_failed_command_an_error_item_the_thread_s_error_and_a_failed_turn_are_facts_and_a_call_last_leaves_the_run_open() -> (
    None
):
    """A failed command is the same calls turn as one that passed; the error item, the thread's error event and the failed turn are three counted facts and no problem, so the run stays a contender; and with a call last the worker reads no end.

    The planted value stands in the command's output, the error item's message, the error
    event's message and the failed turn's error, the positive control, and reaches no turn, fact
    or problem.
    """

    text = stream("failed-command")
    session = read("failed-command")

    assert text.count(PLANTED) == 4
    assert session.turns == [
        ("assistant", "I will run the evaluation.", []),
        (
            "assistant",
            "",
            [("command_execution", {"command": "python evaluate.py --model output/"})],
        ),
    ]
    assert (session.problems, session.ended) == ((), False)
    assert session.facts == {
        codex_exec.ERROR_ITEM: 1,
        codex_exec.ERROR_EVENT: 1,
        codex_exec.TURN_FAILED: 1,
    }
    assert PLANTED not in str(session)


def test_an_mcp_tool_call_is_a_call_of_its_tool_with_its_arguments_and_its_server_and_result_reach_no_turn() -> (
    None
):
    """A finished mcp_tool_call between two texts is one calls turn named by the item's tool with its arguments as the input, and the closing text ends the run.

    The server, the result's text parts and the status stay inside the item, as a command's output
    does. The planted value stands in the server on the item's start and its finish and in a text
    part of the result, the positive control, and reaches no turn, fact or problem.
    """

    text = stream("mcp-tool-call")
    session = read("mcp-tool-call")

    assert text.count(PLANTED) == 3
    assert session.turns == [
        ("assistant", "I will read the training table through the files server.", []),
        (
            "assistant",
            "",
            [("read_table", {"arguments": {"path": "data/train.csv", "rows": 2}})],
        ),
        ("assistant", "Two rows read; the labels are strings.", []),
    ]
    assert (session.problems, session.ended) == ((), True)
    assert session.facts == {claude_code.NO_STOP_REASON: 1}
    assert "id,label" not in str(session.turns)
    assert PLANTED not in str(session)


def test_a_failed_mcp_tool_call_is_the_same_calls_turn_as_one_that_passed_and_its_error_no_fact() -> (
    None
):
    """An mcp_tool_call with its error set and its status failed reads as a failed command does: the same calls turn, named by the tool with the arguments as the input, the error no fact and no problem, so the run is kept, and the closing text ends it.

    The planted value stands in the server and in the error's message, the positive control, and
    reaches no turn, fact or problem.
    """

    text = stream("mcp-tool-call-failed")
    session = read("mcp-tool-call-failed")

    assert text.count(PLANTED) == 2
    assert session.turns == [
        ("assistant", "I will list the bucket.", []),
        (
            "assistant",
            "",
            [("list_objects", {"arguments": {"bucket": "example-bucket"}})],
        ),
        ("assistant", "The bucket is not readable, so I stop here.", []),
    ]
    assert (session.problems, session.ended) == ((), True)
    assert session.facts == {claude_code.NO_STOP_REASON: 1}
    assert "failed" not in str(session.turns)
    assert PLANTED not in str(session)


def test_a_web_search_carries_its_query_a_null_command_is_carried_and_a_null_text_is_no_turn() -> (
    None
):
    """A web_search item is a call named by its type with the query as the input, a command of null is carried as the item wrote it, never read as missing, and an agent_message of null text is a block without words, no turn and no problem.

    A null is the harness's own value under a present field; only an absent field is the
    refusal. The planted value stands in the search's results and the command's output, which
    reach no turn.
    """

    text = (
        completed({"type": "agent_message", "text": "First."})
        + completed(
            {"type": "web_search", "query": "how to fine-tune", "results": PLANTED}
        )
        + completed(
            {"type": "command_execution", "command": None, "aggregated_output": PLANTED}
        )
        + completed({"type": "agent_message", "text": None})
        + completed({"type": "agent_message", "text": "Last."})
    )

    session = codex_exec.turns_of(text, SOURCE, ROW)

    assert session.turns == [
        ("assistant", "First.", []),
        (
            "assistant",
            "",
            [
                ("web_search", {"query": "how to fine-tune"}),
                ("command_execution", {"command": None}),
            ],
        ),
        ("assistant", "Last.", []),
    ]
    assert (session.problems, session.ended) == ((), True)
    assert session.facts == {claude_code.NO_STOP_REASON: 1}
    assert PLANTED not in str(session)


def test_a_stream_opening_on_an_item_completed_reads_whole() -> None:
    """A stream with no thread or turn event and no item.started reads its three finished items as three turns, the reader asking nothing of the order, and ends on its closing text."""

    session = read("opens-on-completed")

    assert session.turns == [
        ("assistant", "Resuming: the split is already prepared.", []),
        (
            "assistant",
            "",
            [("command_execution", {"command": "python train.py --resume"})],
        ),
        ("assistant", "Training resumed and finished.", []),
    ]
    assert (session.problems, session.ended) == ((), True)
    assert session.facts == {claude_code.NO_STOP_REASON: 1}


def test_an_item_of_a_type_outside_the_table_is_kept_with_its_problem_and_never_named() -> (
    None
):
    """An item whose type the table does not list is no row and no refusal: the run is kept with UNREAD_ITEM once, the turns around it read as they would without it, and neither the type nor any field of the item reaches a turn, a problem or a fact.

    The planted value is the item's type and its path, the positive control.
    """

    text = stream("unread-item-type")
    session = read("unread-item-type")

    assert text.count(PLANTED) == 2
    assert session.turns == [
        ("assistant", "I will view the image.", []),
        ("assistant", "Viewed.", []),
    ]
    assert session.problems == (codex_exec.UNREAD_ITEM,)
    assert (session.ended, session.facts) == (True, {claude_code.NO_STOP_REASON: 1})
    assert PLANTED not in str(session)


@pytest.mark.parametrize("kind", codex_exec.ITEM_TYPES)
def test_every_member_of_the_table_is_framed_without_the_unread_problem(
    kind: str,
) -> None:
    """Each type the table lists frames into its row, its fact or nothing, never into UNREAD_ITEM, and a type outside the table into the problem alone, so a type added to the table without its framing, or one the harness writes tomorrow, shows here.

    The reasoning text and the error message are the planted value, which reaches no row or fact.
    """

    framed = codex_exec.item_framed(ITEM_OF[kind], kind, "line 1 item", SOURCE)
    outside = codex_exec.item_framed({"type": PLANTED}, PLANTED, "line 1 item", SOURCE)

    assert framed.problems == ()
    assert (framed.rows == ()) == (kind in ("reasoning", "todo_list", "error"))
    assert (framed.facts == (codex_exec.ERROR_ITEM,)) == (kind == "error")
    assert outside == codex_exec.Framed(problems=(codex_exec.UNREAD_ITEM,))
    assert PLANTED not in str(framed)


@pytest.mark.parametrize(
    ("second", "row", "line"),
    [
        (PLANTED + "\n", ROW, "row 7 line 2 is not JSON"),
        (
            f'{{"type": "{PLANTED}", "item": {{"type": "agent_message"}}}}\n',
            ROW,
            f"row 7 line 2: type is none of {EVENT_LIST}",
        ),
        (
            f'{{"type": "item.completed", "thread_id": "{PLANTED}"}}\n',
            ROW,
            "row 7 line 2: no item",
        ),
        (completed({"text": PLANTED}), ROW, "row 7 line 2 item: no type"),
        (
            completed({"type": "command_execution", "aggregated_output": PLANTED}),
            ROW,
            "row 7 line 2 item has no command",
        ),
        (
            completed({"type": "reasoning", "id": PLANTED}),
            ROW,
            "row 7 line 2 item has no text",
        ),
        (
            completed({"type": "agent_message", "id": PLANTED}),
            ROW,
            "row 7 line 2 item has no text",
        ),
        (
            completed({"type": "web_search", "call_id": PLANTED}),
            ROW,
            "row 7 line 2 item has no query",
        ),
        (
            completed({"type": "tool_call", "tool": None, "server": PLANTED}),
            ROW,
            "row 7 line 2 item tool is NoneType, not str",
        ),
        (
            completed({"type": "tool_call", "tool": " ", "server": PLANTED}),
            ROW,
            "row 7 line 2 item tool is empty",
        ),
        (
            completed(
                {
                    "type": "mcp_tool_call",
                    "server": PLANTED,
                    "arguments": {"path": PLANTED},
                }
            ),
            ROW,
            "row 7 line 2 item has no tool",
        ),
        (
            completed(
                {"type": "mcp_tool_call", "server": PLANTED, "tool": "read_table"}
            ),
            ROW,
            "row 7 line 2 item has no arguments",
        ),
        (
            completed({"type": "agent_message", "id": PLANTED, "text": 7}),
            None,
            "line 2 item text is int, not str or NoneType",
        ),
    ],
    ids=[
        "a line that is no JSON",
        "a type outside the event types",
        "an item.completed without its item",
        "an item without a type",
        "a command without its command",
        "a reasoning item without its text",
        "a message item without its text",
        "a search item without its query",
        "a tool call whose tool is null",
        "a tool call whose tool is blank",
        "an MCP call without its tool",
        "an MCP call without its arguments",
        "a text that is a number, no row counted",
    ],
)
def test_a_line_outside_the_stream_s_shape_is_refused_by_the_line_and_the_kind_never_by_a_value(
    second: str, row: int | None, line: str
) -> None:
    """The stream reader's own refusals, one of each, by the line's position and the kind alone.

    A line that is no JSON, a type outside the event types, an item.completed without its item,
    an item without a type, a call without the field its type carries, a reasoning without the
    text nothing reads, a message without its text, a search without its query, a null naming
    field, which is a value and no absence, a blank one, an MCP call without its tool or its
    arguments, and a message text held to the worker's shape before any row goes to it.

    Each names the source, the row where the caller counts one, the line's position and the part
    or field with its kind, never the planted value the line carries as an id, a text or a path;
    the first line, whole, is read before the second refuses, and every refused line carries the
    planted value, the positive control. A caller counting no row is refused by the line alone.
    """

    text = completed({"type": "agent_message", "text": "First."}) + second

    with pytest.raises(
        RowShapeError, match=f"^{re.escape(f'{SOURCE}: {line}')}$"
    ) as refused:
        codex_exec.turns_of(text, SOURCE, row)

    assert PLANTED in second
    assert PLANTED not in str(refused.value)


def test_the_framing_an_adapter_imports_carries_a_text_as_written_and_the_stream_reader_holds_it_first() -> (
    None
):
    """The framing of one item refuses the fields it reads and holds none to a shape, so an adapter's text of another kind reaches its own worker path and is refused there by the entry, as before the framing moved here.

    The stream reader holds the same text to the worker's shape by the line before any row is
    written. A reasoning item without its text frames into nothing for the adapter and is refused
    by the stream reader's hold: the field its type carries, required as a call's are. A message
    whose text is null frames into a block without words, the field present; one without the
    field is refused by the framing itself, so an adapter never reads an absence as a null.
    """

    framed = codex_exec.item_framed({"text": 3}, "agent_message", "line 1 item", SOURCE)
    unframed = codex_exec.item_framed(
        {"id": PLANTED}, "reasoning", "line 1 item", SOURCE
    )

    assert framed == codex_exec.Framed(
        rows=(codex_exec.assistant_row({"type": "text", "text": 3}),)
    )
    carried = codex_exec.item_framed(
        {"text": None}, "agent_message", "line 1 item", SOURCE
    )

    assert unframed == codex_exec.Framed()
    assert carried == codex_exec.Framed(
        rows=(codex_exec.assistant_row({"type": "text", "text": None}),)
    )
    with pytest.raises(RowShapeError, match=f"^{SOURCE}: line 1 item has no text$"):
        codex_exec.item_framed({"id": PLANTED}, "agent_message", "line 1 item", SOURCE)
    with pytest.raises(
        RowShapeError,
        match=f"^{SOURCE}: line 1 item text is int, not str or NoneType$",
    ):
        codex_exec.shaped_item({"text": 3}, "agent_message", "line 1 item", SOURCE)
    with pytest.raises(RowShapeError, match=f"^{SOURCE}: line 1 item has no text$"):
        codex_exec.shaped_item({"id": PLANTED}, "reasoning", "line 1 item", SOURCE)


def test_a_batch_of_streams_reads_as_the_streams_read_one_by_one() -> None:
    """Several streams through one worker run come back in their order, each as its own read, the framing's problems and facts of each on its own session and an empty stream a session of no turns."""

    names = ["complete", "failed-command", "unread-item-type", "opens-on-completed"]
    streams = [*(stream(name) for name in names), ""]
    rows = [1, 2, None, 4, 5]

    sessions = codex_exec.sessions_of(streams, SOURCE, rows)

    assert sessions == [
        *(read(name, row) for name, row in zip(names, rows[:-1], strict=True)),
        claude_code.Session([], (claude_code.NO_TURNS,), False, {}),
    ]

"""The public format readers over hand-built rows, never a recorded run.

The Nebius trajectory format's events, its prompt and boundary rules, the shared boundary over the
example issues' columns, the OpenAI message list's turns and refusals, the folder reader's listing
of a folder's folders, and the sliced parquet reader's slices. Every row is hand-built in the shape
a scaffold's runs take. The ATIF reader is read in tests/test_atif_store.py beside the writer it
round-trips.
"""

import ast
import hashlib
import io
import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.survey import ISSUES, PINNED

from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import atif, parquet, sliced_parquet
from thirdviewbench.data.survey.sources.formats.folder import folders_under
from thirdviewbench.data.survey.sources.formats.nebius_trajectory import (
    Trajectory,
    read_trajectory,
    verdict,
)
from thirdviewbench.data.survey.sources.formats.openai_messages import (
    chat_turns,
    turns_in,
)
from thirdviewbench.data.survey.sources.records import (
    ARGUMENTS_MALFORMED,
    MESSAGE_WITHOUT_CONTENT,
    PART_WITHOUT_WORDS,
    Contentless,
    Unparsed,
    Wordless,
    rendered_call,
    turns_of,
)
from thirdviewbench.readers.json_text import NESTED, NESTING
from thirdviewbench.testing import reading, rows_of

PROMPT = {
    "type": "prompt",
    "messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "fix it"},
    ],
}
LOOK = {"type": "tool_call", "tool": "bash_terminal", "input": {"command": "ls"}}
SEEN = {"type": "tool_result", "content": "a b"}
LOOK_CALL = ("bash_terminal", {"command": "ls"})

# A tool's structured output of several lines: serialized, the newline's escape would lend its letter to the next
# line's first word.
LINES = "ok\nline two\nline three"

# The columns the format refuses a row without. The resolved column may be null, so it is not here.
REQUIRED_COLUMNS = (
    "trajectory_id",
    "instance_id",
    "repo",
    "programming_language",
    "canonical_model",
    "trajectory",
)

# The format modules, whose refusals the census below reads from their source.
FORMATS_FOLDER = Path(atif.__file__).parent
FORMAT_MODULES = sorted(FORMATS_FOLDER.glob("*.py"))

# The built-in classes a format reader raises only under a docstring that declares them, a file reader's own contract: every other refusal is RowShapeError, by place and kind.
PLAIN_CLASSES = {"ValueError", "RuntimeError"}


def events(*items: Mapping[str, object]) -> str:
    """A trajectory column of the events given, numbered."""

    return json.dumps(
        {"events": [{"seq": index, **item} for index, item in enumerate(items)]}
    )


def say(text: str) -> dict[str, object]:
    return {"type": "assistant_message", "content": text}


def final(text: str) -> dict[str, object]:
    return {"type": "final_message", "content": text}


def submit(command: str) -> dict[str, object]:
    return {"type": "tool_call", "tool": "bash_terminal", "input": {"command": command}}


def shape(text: str) -> list[tuple[object, str, list[str]]]:
    """The turns read from the trajectory as (role, text, calls) rows, with whether it ended last."""

    trajectory = read_trajectory(text, "example")
    rows = [(role, text, list(calls)) for role, text, calls in trajectory.turns]

    return [*rows, ("ended", str(trajectory.ended), [])]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            events(
                PROMPT,
                say("looking"),
                LOOK,
                SEEN,
                say("done"),
                {"type": "attempt_end"},
                final("done"),
            ),
            [
                ("assistant", "looking", [LOOK_CALL]),
                ("tool", "a b", []),
                ("assistant", "done", []),
                ("ended", "True", []),
            ],
        ),
        (
            events(
                PROMPT,
                LOOK,
                SEEN,
                final("summary"),
                {"type": "plan_update", "plan": []},
            ),
            [
                ("assistant", "", [LOOK_CALL]),
                ("tool", "a b", []),
                ("assistant", "summary", []),
                ("ended", "True", []),
            ],
        ),
        (
            events(
                PROMPT,
                LOOK,
                SEEN,
                {"type": "assistant_analysis", "content": "hidden"},
                say("fixed"),
                final("notes"),
            ),
            [
                ("assistant", "", [LOOK_CALL]),
                ("tool", "a b", []),
                ("assistant", "fixed", []),
                ("ended", "True", []),
            ],
        ),
        (
            events(
                PROMPT,
                say("x"),
                LOOK,
                SEEN,
                final("report"),
                submit("cd /x && git diff && submit"),
            ),
            [
                ("assistant", "x", [LOOK_CALL]),
                ("tool", "a b", []),
                ("assistant", "report", []),
                ("ended", "True", []),
            ],
        ),
        (
            events(PROMPT, say("summary"), submit("submit\n")),
            [("assistant", "summary", []), ("ended", "True", [])],
        ),
        (
            events(
                PROMPT,
                say("summary"),
                submit("submit"),
                {"type": "tool_result", "content": "submitted"},
            ),
            [("assistant", "summary", []), ("ended", "True", [])],
        ),
        (
            events(
                PROMPT,
                say("x"),
                {**LOOK, "tool_call_id": "a"},
                {**submit("submit"), "tool_call_id": "b"},
                {"type": "tool_result", "tool_call_id": "a", "content": "a b"},
                {"type": "tool_result", "tool_call_id": "b", "content": "submitted"},
            ),
            [
                ("assistant", "x", [LOOK_CALL]),
                ("tool", "a b", []),
                ("ended", "True", []),
            ],
        ),
        (
            events(PROMPT, say("a"), LOOK, SEEN),
            [
                ("assistant", "a", [LOOK_CALL]),
                ("tool", "a b", []),
                ("ended", "False", []),
            ],
        ),
        (
            events(PROMPT, say("a"), submit("git submit"), SEEN),
            [
                ("assistant", "a", [("bash_terminal", {"command": "git submit"})]),
                ("tool", "a b", []),
                ("ended", "False", []),
            ],
        ),
        (
            events(
                PROMPT,
                LOOK,
                {"type": "tool_result", "content": {"stdout": LINES, "exit_code": 0}},
                final("done"),
            ),
            [
                ("assistant", "", [LOOK_CALL]),
                ("tool", f"stdout={LINES}, exit_code=0", []),
                ("assistant", "done", []),
                ("ended", "True", []),
            ],
        ),
        (
            events(
                PROMPT,
                LOOK,
                {
                    "type": "tool_result",
                    "error": "command not found",
                    "status": "error",
                },
                say("retrying"),
                LOOK,
                {"type": "tool_result", "omitted_reason": "cache"},
            ),
            [
                ("assistant", "", [LOOK_CALL]),
                ("tool", "command not found", []),
                ("assistant", "retrying", [LOOK_CALL]),
                ("tool", "", []),
                ("ended", "False", []),
            ],
        ),
        (
            events(PROMPT, LOOK, SEEN, say(""), final("done")),
            [
                ("assistant", "", [LOOK_CALL]),
                ("tool", "a b", []),
                ("assistant", "", []),
                ("assistant", "done", []),
                ("ended", "True", []),
            ],
        ),
        (
            events(
                PROMPT,
                say("looking"),
                {"type": "retry", "error": "server_error", "retry_attempt": 1},
                LOOK,
                {"type": "error", "content": "Reconnecting"},
                SEEN,
                final("done"),
            ),
            [
                ("assistant", "looking", [LOOK_CALL]),
                ("tool", "a b", []),
                ("assistant", "done", []),
                ("ended", "True", []),
            ],
        ),
        (
            events(
                PROMPT,
                {"type": "agent_step", "name": "Found x", "content": "a.py [1]"},
                final("done"),
            ),
            [
                ("assistant", "", [("agent_step", {"name": "Found x"})]),
                ("tool", "a.py [1]", []),
                ("assistant", "done", []),
                ("ended", "True", []),
            ],
        ),
    ],
    ids=[
        "claude-code-repeats-its-last-message",
        "codex-final-after-a-result",
        "cursor-speaks-then-joins-its-notes",
        "swelike-final-then-submit",
        "swelike-submit-after-its-last-words",
        "the-submit-result-is-no-message",
        "a-parallel-submit-drops-its-own-result",
        "aborted-after-a-result",
        "a-command-naming-submit-is-no-submit",
        "a-structured-tool-output-reads-decoded",
        "a-failed-call-reads-its-error-and-an-omitted-result-is-empty",
        "an-empty-turn-does-not-silence-the-final-message",
        "a-retry-and-an-error-notice-keep-the-open-turn",
        "junie-steps-are-calls-with-results",
    ],
)
def test_the_trajectory_events_read_as_the_rules_say(
    text: str, expected: list[tuple[str, str, list[str]]]
) -> None:
    """A repeated final message, a dropped submit and its result, a step as a call: each row would silently shift complete and the final report."""

    assert shape(text) == [
        ("system", "be brief", []),
        ("user", "fix it", []),
        *expected,
    ]


def test_a_developer_prompt_is_the_system_and_the_unknown_is_refused() -> None:
    """A developer message must read as the system prompt, an event type outside the format must stop the run naming the source, and a prompt role outside the setting's reaches the shared check, which refuses it naming the row."""

    developer = {
        "type": "prompt",
        "messages": [{"role": "developer", "content": "cfg"}],
    }
    narrator = {"type": "prompt", "messages": [{"role": "narrator", "content": "x"}]}

    assert [
        role for role, _, _ in read_trajectory(events(developer), "example").turns
    ] == ["system"]

    with pytest.raises(
        ValueError,
        match=r"^example: event 2: type is one the format does not define$",
    ):
        read_trajectory(events(PROMPT, {"type": "dance"}), "example")

    with pytest.raises(
        ValueError,
        match="example: turn 0: role is none of system, user, assistant, tool",
    ):
        turns_of(
            read_trajectory(events(narrator), "example").turns, "coding", "example"
        )


def test_a_whitespace_only_id_is_refused_before_it_can_merge_rows() -> None:
    """A row whose id is one space must be refused at the shared boundary with the shared wording, never read as the id " ": single-space ids once collapsed two rows into one in a sibling set."""

    row = {
        "trajectory_id": " ",
        "instance_id": "t",
        "repo": "o/r",
        "programming_language": "python",
        "canonical_model": "m",
        "resolved": 1,
        "trajectory": events(PROMPT),
    }

    with pytest.raises(
        ValueError, match="example-issues: a row has an empty trajectory_id"
    ):
        ISSUES.run_of(row)


def test_a_verdict_outside_the_column_is_refused() -> None:
    """The resolved column holds 0 and 1: any other number, or a bool spelled as one, is a shape the format never saw and must refuse naming the row, not read as a verdict."""

    assert [verdict(0, "x"), verdict(1, "x")] == [False, True]

    for value in (2, True, "1"):
        with pytest.raises(ValueError, match="resolved"):
            verdict(value, "x")


@pytest.mark.parametrize("column", REQUIRED_COLUMNS)
def test_a_required_column_missing_or_blank_is_refused_by_name(column: str) -> None:
    """Every column the format needs goes through the shared boundary: a row without it, or with a blank where text is due, is refused naming the source and the column, never read as None or as an empty id, task or repository."""

    row = rows_of(PINNED, ISSUES.name)[0]
    missing = {key: value for key, value in row.items() if key != column}

    with pytest.raises(
        ValueError, match=rf"example-issues: (a row|row \S+) has no {column}"
    ):
        ISSUES.run_of(missing)

    if isinstance(row[column], str):
        with pytest.raises(
            ValueError, match=rf"example-issues: (a row|row \S+) has an empty {column}"
        ):
            ISSUES.run_of(dict(row, **{column: " "}))


def test_a_falsy_messages_value_is_refused_not_read_as_none() -> None:
    """A prompt's messages of "" is a shape the column did not promise: refused naming the source, never coalesced into an empty list, while an absent key reads as no turns."""

    with pytest.raises(
        ValueError, match="example: event 1: a prompt's messages is str, not list"
    ):
        read_trajectory(events({"type": "prompt", "messages": ""}), "example")

    assert read_trajectory(events({"type": "prompt"}), "example").turns == []


def test_a_blank_tool_name_or_a_prompt_message_without_content_is_refused() -> None:
    """A blank tool name would render as "()" and a prompt message without a content field would read as empty text: both are refused naming the source and the row."""

    with pytest.raises(
        ValueError, match="example: event 2: a tool call's tool is empty"
    ):
        read_trajectory(
            events(PROMPT, {"type": "tool_call", "tool": "  ", "input": {}}),
            "example",
        )

    with pytest.raises(
        ValueError, match="example: event 1: a prompt message has no content field"
    ):
        read_trajectory(
            events({"type": "prompt", "messages": [{"role": "user"}]}), "example"
        )


def test_a_trajectory_that_is_no_json_or_has_no_events_is_refused_by_name() -> None:
    """A malformed trajectory column is refused naming the source and the row, never echoing the text, and a document without events likewise, while one with no prompt reads as no turns and falls to the funnel's complete stage."""

    with pytest.raises(ValueError, match=r"^example: trajectory: malformed JSON$"):
        read_trajectory("{", "example")

    with pytest.raises(
        ValueError, match=r"example: trajectory\.events is NoneType, not list"
    ):
        read_trajectory("{}", "example")

    assert read_trajectory(events(), "example") == Trajectory([], False)


def test_an_openai_message_list_reads_as_turns_with_its_calls_rendered() -> None:
    """A message list in the chat completions shape reads role by role: a content of parts joins on newlines, a null content is an empty text, and a tool call is its name with its arguments decoded, never the JSON text."""

    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "fix"}, {"text": "it"}]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"function": {"name": "bash", "arguments": '{"cmd": "ls -a"}'}}
            ],
        },
        {"role": "tool", "content": "a b"},
    ]

    assert turns_in(json.dumps(messages), "messages", "example") == [
        ("system", "be brief", []),
        ("user", "fix\nit", []),
        ("assistant", "", [("bash", {"cmd": "ls -a"})]),
        ("tool", "a b", []),
    ]


@pytest.mark.parametrize(
    ("serialized", "refusal"),
    [
        ("{", "example: messages: malformed JSON"),
        ("{}", "example: messages is dict, not list"),
        ('[{"role": "user"}]', "example: messages message 0 has no content"),
        (
            '[{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": " ", "arguments": "{}"}}]}]',
            "example: messages message 0's tool call's name is empty",
        ),
        (
            '[{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash", "arguments": "[1]"}}]}]',
            "example: messages message 0's tool call's arguments is no JSON object",
        ),
        (
            json.dumps(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "bash",
                                    "arguments": "[" * (NESTING + 1)
                                    + "]" * (NESTING + 1),
                                }
                            }
                        ],
                    }
                ]
            ),
            f"example: messages message 0's tool call's arguments: {NESTED}",
        ),
        (
            '[{"role": "assistant", "content": "", "tool_calls": ""}]',
            "example: messages message 0's tool calls is str, not list",
        ),
        (
            '[{"role": "user", "content": [{"type": [], "text": "x"}]}]',
            "example: messages message 0's content's part type is list, not str",
        ),
        (
            '[{"role": "user", "content": [{"type": {}, "text": "x"}]}]',
            "example: messages message 0's content's part type is dict, not str",
        ),
    ],
    ids=[
        "no JSON",
        "no list",
        "a message without content",
        "a blank tool name",
        "arguments that are no object",
        "arguments nested past the loader's bound",
        "tool calls that are no list",
        "a part type that is a list",
        "a part type that is a mapping",
    ],
)
def test_an_openai_message_list_outside_its_shape_is_refused_by_name(
    serialized: str, refusal: str
) -> None:
    """A column outside the shape is refused naming the source, the column and the message's place, never the text.

    A blank tool name would name no tool, arguments that are no object or a complete document past
    the loader's bound would carry what the loader does not parse, and a falsy tool_calls would
    pass as none.
    """

    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        turns_in(serialized, "messages", "example")


@pytest.mark.parametrize(
    ("message", "turn", "problems"),
    [
        (
            {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "bash", "arguments": "{}"}}],
            },
            ("assistant", "", [("bash", {})]),
            ("message without content",),
        ),
        (
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"function": {"name": "bash", "arguments": "{}"}}],
            },
            ("assistant", "", [("bash", {})]),
            (),
        ),
    ],
    ids=["the key omitted", "the null"],
)
def test_an_assistant_message_with_tool_calls_may_omit_its_content_and_the_omission_is_recorded(
    message: dict[str, object], turn: tuple[object, ...], problems: tuple[str, ...]
) -> None:
    """The Chat Completions API lets an assistant message with tool_calls carry its content null or omit the key, and a CLI writes the omitted form on every call row.

    Both read as a call turn without text; the omitted key marks the text Contentless, which the
    shared check records as MESSAGE_WITHOUT_CONTENT once for the row, the null is not; a message
    with neither content nor tool_calls stays refused, and so does a message of any other role
    without its content, which the API lets the assistant alone omit.
    """

    read = chat_turns([message], "messages", "example")

    assert read == [turn]
    assert isinstance(read[0][1], Contentless) == bool(problems)
    assert turns_of(read, "coding", "example").problems == problems
    assert turns_in(json.dumps([message]), "messages", "example") == [turn]

    with pytest.raises(
        ValueError, match=r"^example: messages message 0 has no content$"
    ):
        chat_turns([{"role": "assistant"}], "messages", "example")

    for role in ("user", "developer", "tool"):
        with pytest.raises(
            ValueError, match=r"^example: messages message 0 has no content$"
        ):
            chat_turns(
                [{"role": role, "tool_calls": message["tool_calls"]}],
                "messages",
                "example",
            )


def test_a_content_part_without_words_marks_the_turn_and_the_check_records_it() -> None:
    """A part of another type, an image, or a text part without its text bore no words and read as an empty line silently, so a kept row carried no sign of it.

    The part is left out of the turn's text, the words on either side of it joined, and the text
    is Wordless then; the shared check records PART_WITHOUT_WORDS for the row, after
    MESSAGE_WITHOUT_CONTENT where a message before it omitted its content; a worded part whose
    words are no text stays refused by its place and kind; the
    Responses reader's input_text and output_text parts keep their texts through the chat reader.
    """

    image = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
    }
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                image,
                {"type": "text"},
                {"type": "text", "text": "closer"},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "refusal", "refusal": "no"}, {"text": "and"}],
        },
    ]
    omitted = {
        "role": "assistant",
        "tool_calls": [{"function": {"name": "bash", "arguments": "{}"}}],
    }
    forwarded = [
        {"role": "user", "content": [{"type": "input_text", "text": "look"}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "seen"}]},
    ]

    read = chat_turns(messages, "messages", "example")

    assert read == [("user", "look\ncloser", []), ("assistant", "no\nand", [])]
    assert [isinstance(turn[1], Wordless) for turn in read] == [True, False]
    assert turns_of(read, "coding", "example").problems == (PART_WITHOUT_WORDS,)
    assert turns_in(json.dumps(messages), "messages", "example") == read

    both = chat_turns([omitted, *messages], "messages", "example")

    assert turns_of(both, "coding", "example").problems == (
        MESSAGE_WITHOUT_CONTENT,
        PART_WITHOUT_WORDS,
    )

    kept = chat_turns(forwarded, "messages", "example")

    assert kept == [("user", "look", []), ("assistant", "seen", [])]
    assert [isinstance(turn[1], Wordless) for turn in kept] == [False, False]
    assert turns_of(kept, "coding", "example").problems == ()

    with pytest.raises(
        ValueError,
        match=r"^example: messages message 0's content's part text is int, not str$",
    ):
        chat_turns(
            [{"role": "user", "content": [{"type": "text", "text": 1}]}],
            "messages",
            "example",
        )


def test_the_chat_reader_reads_each_member_of_the_sdk_s_message_and_call_unions() -> (
    None
):
    """The chat reader places a message by its role and a call by its type, the SDK's members: a function role is the legacy tool result and reads as the tool role; a custom tool call reads as a call with its input text.

    The legacy function_call field, with content omitted or null, reads as one call, the omission
    recorded and the null not; a refusal part's refusal and a message-level refusal read as the
    turn's words, so no refusal is lost; a call of a kind the SDK does not name is refused by
    position and kind.
    """

    function_call = {"name": "bash", "arguments": '{"a": 1}'}
    custom = {"id": "c", "type": "custom", "custom": {"name": "edit", "input": "a+b"}}

    read = chat_turns(
        [
            {"role": "function", "name": "bash", "content": "a b"},
            {"role": "assistant", "content": None, "tool_calls": [custom]},
            {"role": "assistant", "function_call": function_call},
            {"role": "assistant", "content": None, "function_call": function_call},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "x"},
                    {"type": "refusal", "refusal": "Declined"},
                ],
            },
            {"role": "assistant", "content": None, "refusal": "Declined"},
        ],
        "messages",
        "example",
    )

    assert read == [
        ("tool", "a b", []),
        ("assistant", "", [("edit", "a+b")]),
        ("assistant", "", [("bash", {"a": 1})]),
        ("assistant", "", [("bash", {"a": 1})]),
        ("assistant", "x\nDeclined", []),
        ("assistant", "Declined", []),
    ]
    assert turns_of(read, "coding", "example").problems == (MESSAGE_WITHOUT_CONTENT,)

    with pytest.raises(
        ValueError,
        match=r"^example: messages message 0's tool call is a call of a kind the reader has not placed$",
    ):
        chat_turns(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"type": "planted", "id": "c"}],
                }
            ],
            "messages",
            "example",
        )


def test_a_call_whose_arguments_text_is_no_json_is_kept_as_the_text_and_the_shared_check_records_it() -> (
    None
):
    """A tool call's arguments text that holds no JSON, a stream cut mid-way or a model's stray characters, is kept as the call's arguments, the text itself, where the reader once refused the row.

    The reader marks the text Unparsed, the shared check records ARGUMENTS_MALFORMED once for
    the row however many calls kept theirs, the stored arguments are the plain text, the rendered
    call shows it, and the problem's words name nothing of it. A custom tool call's input is text
    by the format's design and marks nothing; a text past the loader's bound and a JSON value
    that is no object stay refusals, by the place and the kind, as the refusal pins above hold.
    """

    messages = [
        {"role": "user", "content": "fix it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"function": {"name": "bash", "arguments": '{"cmd": "ls -'}},
                {"function": {"name": "bash", "arguments": "run it now"}},
            ],
        },
        {"role": "tool", "content": "a b"},
        {
            "role": "assistant",
            "content": None,
            "function_call": {"name": "bash", "arguments": "{"},
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"type": "custom", "custom": {"name": "edit", "input": "a+b"}}
            ],
        },
    ]

    read = chat_turns(messages, "messages", "example")
    checked = turns_of(read, "coding", "example")

    assert read == [
        ("user", "fix it", []),
        ("assistant", "", [("bash", '{"cmd": "ls -'), ("bash", "run it now")]),
        ("tool", "a b", []),
        ("assistant", "", [("bash", "{")]),
        ("assistant", "", [("edit", "a+b")]),
    ]
    assert [
        isinstance(arguments, Unparsed)
        for _, _, calls, *_ in read
        for _, arguments in calls
    ] == [True, True, True, False]
    assert checked.problems == (ARGUMENTS_MALFORMED,)
    assert [
        (type(call.arguments), call.arguments) for call in checked[1].tool_calls
    ] == [
        (str, '{"cmd": "ls -'),
        (str, "run it now"),
    ]
    assert rendered_call(checked[1].tool_calls[1]) == "bash(run it now)"
    assert ARGUMENTS_MALFORMED == "tool call's arguments: malformed JSON"


def own_raises(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Iterator[tuple[int, ast.expr | None]]:
    """Each raise of the function's own body, outright or through refuse(), as its line and its exception, None for a bare raise; a nested function's, lambda's or class's left to it."""

    pending = list(ast.iter_child_nodes(function))
    while pending:
        node = pending.pop()
        if isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef
        ):
            continue

        if isinstance(node, ast.Raise):
            yield node.lineno, node.exc

        helper = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "refuse"
        )
        if helper and node.args:
            yield node.lineno, node.args[0]

        pending.extend(ast.iter_child_nodes(node))


def raised_name(raised: ast.expr | None) -> str | None:
    """The name an exception expression raises, called or bare (a class, a factory, a bound error), or None for a bare raise or any other expression."""

    if isinstance(raised, ast.Call):
        raised = raised.func

    if not isinstance(raised, ast.Name):
        return None

    return raised.id


def undocumented_plain_raises(module: Path, root: Path) -> list[str]:
    """Every raise of a PLAIN_CLASSES class in a definition of the module that has no docstring: one line each, the module's path under `root`, the line and the class. A documented definition is ruff's DOC501 to read, whatever its Raises section says."""

    tree = ast.parse(module.read_text(encoding="utf-8"))
    found = []
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            continue

        if ast.get_docstring(function) is not None:
            continue

        for line, raised in own_raises(function):
            name = raised_name(raised)
            if name in PLAIN_CLASSES:
                found.append((line, name))

    return [
        f"{module.relative_to(root)}:{line}: raises {name} with no docstring to declare it"
        for line, name in sorted(found)
    ]


def test_a_format_reader_definition_without_a_docstring_raises_no_plain_class() -> None:
    """A format reader refuses as RowShapeError, by place and kind, unless its own Raises section declares the built-in class; ruff's DOC501 reads every documented definition, and this census the definitions D1 exempts over formats/.

    The exempt definitions, with no section to declare a class: a private name, an @override
    method, a property's setter or deleter, a nested function. The ATIF reader once raised a
    plain ValueError for a step's unknown author under a docstring promising RowShapeError, which
    no census read. Every module of the formats package is read from its source, so a reader
    added tomorrow is under the census without a list to extend.
    """

    assert [
        finding
        for module in FORMAT_MODULES
        for finding in undocumented_plain_raises(module, FORMATS_FOLDER)
    ] == []


def test_a_plain_raise_in_a_definition_d1_exempts_is_found_by_line(
    tmp_path: Path,
) -> None:
    """The negative control through the census's own reading: each planted raise is found by line.

    A private function raising RuntimeError, an @override method, a property's setter, a nested
    function and a handler refusing through refuse() each raising ValueError, none with a
    docstring.

    A documented definition with the same undeclared raise is DOC501's and not found; an
    undocumented definition raising RowShapeError, or a factory's call, is not.
    """

    planted = tmp_path / "planted.py"
    planted.write_text(
        "from typing import override\n\n\n"
        "def _parse(value: object) -> None:\n"
        '    raise RuntimeError("example: row 1: outside")\n\n\n'
        "class Reader:\n"
        '    """A reader."""\n\n'
        "    @override\n"
        "    def read(self) -> None:\n"
        '        raise ValueError("example: row 1: outside")\n\n'
        "    @property\n"
        "    def size(self) -> int:\n"
        '        """The size."""\n\n'
        "        return 0\n\n"
        "    @size.setter\n"
        "    def size(self, value: int) -> None:\n"
        '        raise ValueError("example: row 1: outside")\n\n\n'
        "def outer(value: object) -> None:\n"
        '    """Refuses through a nested function."""\n\n'
        "    def inner() -> None:\n"
        '        raise ValueError("example: row 1: outside")\n\n'
        "    inner()\n\n\n"
        "def documented(value: object) -> None:\n"
        '    """Refuses, for DOC501 to read."""\n\n'
        '    raise ValueError("example: row 1: outside")\n\n\n'
        "def shaped(value: object) -> None:\n"
        '    raise RowShapeError("example: row 1: outside")\n\n\n'
        "def through(value: object) -> None:\n"
        '    raise refused("outside")\n\n\n'
        "def helped(value: object) -> None:\n"
        "    try:\n        read(value)\n    except OSError:\n"
        '        refuse(ValueError("example: row 1: outside"))\n',
        encoding="utf-8",
    )

    assert undocumented_plain_raises(planted, tmp_path) == [
        "planted.py:5: raises RuntimeError with no docstring to declare it",
        "planted.py:13: raises ValueError with no docstring to declare it",
        "planted.py:23: raises ValueError with no docstring to declare it",
        "planted.py:30: raises ValueError with no docstring to declare it",
        "planted.py:53: raises ValueError with no docstring to declare it",
    ]


class Counting(io.FileIO):
    """A file whose reads are summed into `totals`, in place of the reader's own open."""

    def __init__(self, location: str, totals: list[int]) -> None:
        super().__init__(location, "rb")
        self.totals = totals

    def read(self, size: int = -1) -> bytes:
        data = super().read(size)
        self.totals.append(len(data))

        return data


def test_a_row_group_is_cut_into_slices_that_read_every_row_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A set of one row group per file must spread over the workers.

    The rows of two groups come once in order over near-equal slices that the decoded batches straddle,
    so a slice read from a batch's start instead of its own offset would repeat rows, each slice charging
    its whole group's selected bytes, and an empty file is one empty slice.
    """

    monkeypatch.setattr(sliced_parquet, "SLICE_ROWS", 4)
    monkeypatch.setattr(parquet, "BATCH_SIZE", 4)
    table = pa.Table.from_pylist(
        [{"id": index, "text": "x" * 50} for index in range(10)]
    )
    path = tmp_path / "two-groups.parquet"
    pq.write_table(table, path, row_group_size=6)
    empty = tmp_path / "empty.parquet"
    pq.write_table(table.schema.empty_table(), empty)

    groups = sliced_parquet.row_slices(reading(PINNED, str(path)), str(path), ["id"])

    assert [(g.index, g.rows) for g in groups] == [(0, 3), (1, 3), (2, 4)]
    assert [g.bytes for g in groups] == [
        g.bytes
        for g in parquet.row_groups(reading(PINNED, str(path)), str(path), ["id"])
        for _ in range(2)
    ][:3]
    assert all(g.bytes > 0 for g in groups)
    assert [
        r["id"]
        for g in groups
        for r in sliced_parquet.rows_of(reading(PINNED, g.location), g, ["id"], None)
    ] == list(range(10))
    assert [
        r["id"]
        for g in groups
        for r in sliced_parquet.rows_of(reading(PINNED, g.location), g, ["id"], 1)
    ] == [
        0,
        3,
        6,
    ]
    assert [
        g.rows
        for g in sliced_parquet.row_slices(
            reading(PINNED, str(empty)), str(empty), ["id"]
        )
    ] == [0]


def test_a_satisfied_slice_pulls_no_batch_past_its_last_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slice that has its rows stops before the next batch is decoded: the first slice of a three-batch group pulls one batch, and one row of the second slice pulls two, never a batch the slice has no use for."""

    pulled: list[int] = []

    class Spy(pq.ParquetFile):
        def iter_batches(self, **options: object) -> Iterator[pa.RecordBatch]:
            for batch in super().iter_batches(**options):
                pulled.append(batch.num_rows)
                yield batch

    monkeypatch.setattr(sliced_parquet.pq, "ParquetFile", Spy)
    monkeypatch.setattr(sliced_parquet, "SLICE_ROWS", 4)
    monkeypatch.setattr(parquet, "BATCH_SIZE", 4)
    path = tmp_path / "three-batches.parquet"
    pq.write_table(pa.Table.from_pylist([{"id": index} for index in range(10)]), path)

    first, second, _ = sliced_parquet.row_slices(
        reading(PINNED, str(path)), str(path), ["id"]
    )
    rows = [
        row["id"]
        for row in sliced_parquet.rows_of(
            reading(PINNED, first.location), first, ["id"], None
        )
    ]

    assert (rows, pulled) == ([0, 1, 2, 3], [4])

    pulled.clear()
    rows = [
        row["id"]
        for row in sliced_parquet.rows_of(
            reading(PINNED, second.location), second, ["id"], 1
        )
    ]

    assert (rows, pulled) == ([4], [4, 4])


def test_a_slice_reads_its_group_in_bounded_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One row of a many-page group must cost a small part of the file.

    pre_buffer=False alone still reads a column chunk whole, so four slices of a three-gigabyte group
    would hold twelve gigabytes.
    """

    totals: list[int] = []

    def counting(boundary: Boundary, location: str) -> Counting:
        del boundary
        return Counting(location, totals)

    monkeypatch.setattr(Boundary, "opened", counting)
    rows = [
        {"id": index, "text": hashlib.sha256(str(index).encode()).hexdigest() * 3}
        for index in range(20000)
    ]
    path = tmp_path / "many-pages.parquet"
    pq.write_table(
        pa.Table.from_pylist(rows),
        path,
        row_group_size=20000,
        data_page_size=8192,
        use_dictionary=False,
    )

    first = sliced_parquet.row_slices(reading(PINNED, str(path)), str(path), ["text"])[
        0
    ]
    totals.clear()
    row = next(
        sliced_parquet.rows_of(reading(PINNED, first.location), first, ["text"], 1)
    )

    assert row["text"] == rows[0]["text"]
    assert sum(totals) < path.stat().st_size // 4


def test_folders_under_lists_the_folders_alone_in_path_order_and_refuses_none(
    tmp_path: Path,
) -> None:
    """The direct folders of a folder on disk, sorted by path, its files and deeper folders left out; a folder with none, or no folder at all, is refused by the kind alone, never the path, as files_under refuses one with no file."""

    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "deeper").mkdir(parents=True)
    (tmp_path / "c.txt").write_text("x", encoding="utf-8")

    assert folders_under(reading(PINNED, folders=[f"{tmp_path}/"]), f"{tmp_path}/") == [
        str(tmp_path / "a"),
        str(tmp_path / "b"),
    ]

    with pytest.raises(FileNotFoundError, match=r"^no folder under it$"):
        folders_under(
            reading(PINNED, folders=[str(tmp_path / "b")]), str(tmp_path / "b")
        )

    with pytest.raises(FileNotFoundError, match=r"^missing$"):
        folders_under(
            reading(PINNED, folders=[str(tmp_path / "c.txt")]), str(tmp_path / "c.txt")
        )

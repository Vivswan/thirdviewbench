"""The dsh event stream reader over hand-written bytes: the lines as events, a text line and the calls after it as one assistant turn, a result as a tool turn, the final line as the end, and every refusal by the line's position.

What would drift silently: a line of a type the harness never writes, a call without its tool or
with an input that is no mapping, and a text that is no text would each pass into a turn or stop
the read with the line's own words; each is one line naming the source and the line's position,
never the path or the token the line planted.
"""

import json
import re

import pytest

from thirdviewbench.data.survey.sources.formats import dsh
from thirdviewbench.data.survey.sources.records import RowShapeError, Turn

# A path and a token a line plants where a value belongs: no refusal below carries either.
PLANTED_PATH = "/srv/example/planted/trajectory.jsonl"
PLANTED_TOKEN = "example-token-0000"
PLANTED = f"{PLANTED_PATH} {PLANTED_TOKEN}"

# The source and the file a refusal names, as the adapter hands them.
SOURCE = "example-source"
WHERE = "row 1 trajectory.jsonl"


def stream(*events: object) -> str:
    """The events as the harness writes them, one JSON value per line, the file ending in a newline."""

    return "".join(json.dumps(event) + "\n" for event in events)


def read(text: str) -> tuple[list[Turn], bool]:
    """The stream's turns and end, through the reader's three callables as the adapter calls them."""

    events = dsh.events_of(text, SOURCE, WHERE)

    return dsh.turns_of(events, SOURCE, WHERE), dsh.ended(events)


def test_a_stream_reads_as_turns_with_the_calls_joined_to_the_text_before_them() -> (
    None
):
    """A text line and the calls after it are one assistant turn, each call its tool and its input as written; a result is a tool turn; a call with no text before it opens a turn of its own.

    Thinking, session, status and final lines make no turn.

    The final line's presence alone says the run ended; its text is not read.
    """

    text = stream(
        {"type": "session", "sessionId": "example-session"},
        {"type": "status", "phase": "example-phase"},
        {"type": "thinking", "text": "kept to the model"},
        {"type": "text", "text": "First the index."},
        {
            "type": "tool_call",
            "tool": "bash",
            "input": {"command": "ls -1 data", "timeout": 5},
        },
        {"type": "tool_call", "tool": "read", "input": {"path": "data/a.tsv"}},
        {"type": "tool_result", "result": "a.tsv\nb.tsv"},
        {"type": "tool_call", "tool": " plot ", "input": {}},
        {"type": "tool_result", "result": "ok", "truncated": True},
        {"type": "text", "text": "One."},
        {"type": "text", "text": "Two."},
        {"type": "final", "reason": {"kind": "example-end"}, "text": "Two."},
    )

    events = dsh.events_of(text, SOURCE, WHERE)
    turns, ended = read(text)

    assert [event["type"] for event in events] == [
        "session",
        "status",
        "thinking",
        "text",
        "tool_call",
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
        "text",
        "text",
        "final",
    ]
    assert turns == [
        (
            "assistant",
            "First the index.",
            [
                ("bash", {"command": "ls -1 data", "timeout": 5}),
                ("read", {"path": "data/a.tsv"}),
            ],
        ),
        ("tool", "a.tsv\nb.tsv", []),
        ("assistant", "", [("plot", {})]),
        ("tool", "ok", []),
        ("assistant", "One.", []),
        ("assistant", "Two.", []),
    ]
    assert ended
    assert not dsh.ended(events[:-1])
    assert read("") == ([], False)


@pytest.mark.parametrize(
    ("event", "line"),
    [
        ({"type": "text"}, "line 1 has no text"),
        ({"type": "text", "text": None}, "line 1 text is NoneType, not str"),
        ({"type": "tool_result"}, "line 1 has no result"),
        ({"type": "tool_result", "result": None}, "line 1 result is NoneType, not str"),
        ({"type": "tool_call", "input": {}}, "line 1 has no tool"),
        (
            {"type": "tool_call", "tool": None, "input": {}},
            "line 1 tool is NoneType, not str",
        ),
        ({"type": "tool_call", "tool": "bash"}, "line 1 has no input"),
        (
            {"type": "tool_call", "tool": "bash", "input": None},
            "line 1 input is NoneType, not dict",
        ),
    ],
    ids=[
        "text absent",
        "text null",
        "result absent",
        "result null",
        "tool absent",
        "tool null",
        "input absent",
        "input null",
    ],
)
def test_a_payload_field_absent_is_refused_by_position_and_a_null_by_its_kind(
    event: dict[str, object], line: str
) -> None:
    """A text, a result, a tool or an input the line does not carry is a refusal by the line's position, never an empty turn; a null in its place is outside the format, refused by the field's kind, since dsh writes each as text or a mapping."""

    with pytest.raises(
        RowShapeError, match=f"^{re.escape(f'{SOURCE}: {WHERE} {line}')}$"
    ):
        read(stream(event))


@pytest.mark.parametrize(
    ("text", "line"),
    [
        (PLANTED + "\n", "line 1 is not JSON"),
        (
            stream({"type": "session"}) + "\n" + stream({"type": "final"}),
            "line 2 is not JSON",
        ),
        (stream([]), "line 1 is list, not dict"),
        (stream({"kind": "text"}), "line 1 type is NoneType, not str"),
        (stream({"type": 3}), "line 1 type is int, not str"),
        (
            stream({"type": PLANTED}),
            "line 1: type is none of session, status, thinking, text, tool_call, tool_result, final",
        ),
        (
            stream({"type": "session"}, {"type": "tool_call", "input": {}}),
            "line 2 has no tool",
        ),
        (
            stream({"type": "tool_call", "tool": "  ", "input": {}}),
            "line 1 tool is empty",
        ),
        (
            stream({"type": "tool_call", "tool": "bash", "input": PLANTED}),
            "line 1 input is str, not dict",
        ),
        (
            stream({"type": "tool_call", "tool": "bash", "input": [PLANTED]}),
            "line 1 input is list, not dict",
        ),
        (stream({"type": "text", "text": 5}), "line 1 text is int, not str"),
        (
            stream({"type": "tool_result", "result": [PLANTED]}),
            "line 1 result is list, not str",
        ),
    ],
    ids=[
        "a line that is no JSON",
        "a blank line between two",
        "a line that is no mapping",
        "a line without a type",
        "a type that is no text",
        "a type the harness never writes",
        "a call without a tool",
        "a call whose tool is blank",
        "a call whose input is a sentence",
        "a call whose input is a list",
        "a text that is a number",
        "a result that is a list",
    ],
)
def test_a_line_outside_the_stream_s_shape_is_refused_by_its_position_never_by_its_words(
    text: str, line: str
) -> None:
    """Each refusal is one line naming the source, the file as handed in, the line's position and the field with its kind, carrying no word the line planted."""

    with pytest.raises(
        RowShapeError, match=f"^{re.escape(f'{SOURCE}: {WHERE} {line}')}$"
    ) as refused:
        read(text)

    assert PLANTED_PATH not in str(refused.value)
    assert PLANTED_TOKEN not in str(refused.value)


@pytest.mark.parametrize(
    "separator",
    ["\u2028", "\u2029", "\u0085"],
    ids=["a line separator", "a paragraph separator", "a next line"],
)
def test_a_separator_character_inside_a_string_is_no_line_break(separator: str) -> None:
    """JSON Lines break on LF alone: a line separator, a paragraph separator or a next-line character written literally inside a JSON string stays in the text, where a universal split would cut the line and refuse it."""

    text = stream(
        {"type": "text", "text": f"before{separator}after"}, {"type": "final"}
    )

    turns, ended = read(text.replace("\\u" + format(ord(separator), "04x"), separator))

    assert turns == [("assistant", f"before{separator}after", [])]
    assert ended


@pytest.mark.parametrize(
    "number",
    ["NaN", "Infinity", "-Infinity", "1e309"],
    ids=["NaN", "Infinity", "negative Infinity", "a numeral past the range"],
)
def test_a_number_json_cannot_write_back_is_refused_by_its_line(number: str) -> None:
    """A tool input holding NaN, an infinity or a numeral past the parser's range would be stored as null, so distinct inputs would take one session id: the line is refused as no JSON before any turn is built."""

    text = '{"type": "tool_call", "tool": "bash", "input": {"n": ' + number + "}}\n"

    with pytest.raises(
        RowShapeError, match=f"^{re.escape(f'{SOURCE}: {WHERE} line 1 is not JSON')}$"
    ):
        read(text)

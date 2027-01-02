"""The OpenTelemetry GenAI span reader over hand-written spans: traces grouped by id in order of first appearance, each in order of start, the file one unit, the spans as turns, and every refusal by byte or by span position, never by the file.

What would drift silently: a reader cutting the file by line would split a trace whose spans
interleave with another's; a read in the file's order would misplace a span written late; a span
of another operation, a tool call without arguments, an attribute holding no string and a key
repeated would each pass as a turn instead of one line naming the span's position, never a trace
id or a word the file planted.
"""

import json
import re
from collections.abc import Sequence
from pathlib import Path

import pytest
from helpers.survey import PINNED, Span, spans_of

from thirdviewbench.data.survey.sources.formats import otel_genai
from thirdviewbench.data.survey.sources.records import Row, RowGroup, RowShapeError
from thirdviewbench.testing import reading

# A sentence a span plants where a value belongs: no refusal below carries it.
PLANTED = "a sentence the span planted"

# A path a span plants where a value belongs, the leak class exactly: no refusal below carries it either.
PLANTED_PATH = "/home/user/planted/trace.jsonl"

# The two traces of the hand-written file, the prompt and the two calls of the first.
FIRST = "0000000000000000000000000000000a"
SECOND = "0000000000000000000000000000000b"
PROMPT = "List the files, then read the first."
MODEL = "example-model-a"
CALLS = ('{"command": "ls"}', '{"command": "cat a.txt"}')


def span(
    trace: str, start: int, operation: str, attributes: dict[str, str] | None = None
) -> Span:
    """One span of the trace at the start: its operation and the attributes given, each a string value, in OTLP's JSON shape."""

    pairs = {otel_genai.OPERATION: operation, **(attributes or {})}

    return {
        "traceId": trace,
        "spanId": f"{trace}-{start}",
        "parentSpanId": "",
        "name": f"{operation} example",
        "startTimeUnixNano": start,
        "endTimeUnixNano": start + 1,
        "status": {"code": "STATUS_CODE_OK"},
        "attributes": [
            {"key": key, "value": {"stringValue": value}}
            for key, value in pairs.items()
        ],
    }


def chat(trace: str, start: int, arguments: str, prompt: str | None = None) -> Span:
    """A chat span of the model calling bash with the arguments, the prompt on it when given."""

    attributes = {
        otel_genai.REQUEST_MODEL: MODEL,
        otel_genai.TOOL_NAME: "bash",
        otel_genai.TOOL_ARGUMENTS: arguments,
    }
    if prompt is not None:
        attributes[otel_genai.PROMPT] = prompt

    return span(trace, start, otel_genai.CHAT, attributes)


def tool(trace: str, start: int, message: str) -> Span:
    """An execute_tool span answering with the message."""

    return span(
        trace,
        start,
        otel_genai.EXECUTE_TOOL,
        {otel_genai.TOOL_NAME: "bash", otel_genai.TOOL_MESSAGE: message},
    )


def with_entry(base: Span, position: int, entry: object) -> Span:
    """The span with `entry` at `position` among its attributes, counted from one, appended past the last."""

    attributes = base["attributes"]
    assert isinstance(attributes, list)
    entries = list(attributes)
    entries[position - 1 : position] = [entry]

    return {**base, "attributes": entries}


# The file's lines: the second trace's answer first, then the two traces' spans out of their order, so first appearance and start order both show.
LINES = [
    tool(SECOND, 1, "x"),
    chat(FIRST, 2, CALLS[1]),
    chat(FIRST, 0, CALLS[0], PROMPT),
    chat(SECOND, 0, '{"command": "pwd"}', "Where am I?"),
    tool(FIRST, 3, "the first file's text"),
    tool(FIRST, 1, "a.txt b.txt"),
]

# A chat span of five attributes, the operation, the model, the tool's name, its arguments and the prompt, and a tool span, which the refusal cases break.
CHAT_SPAN = chat(FIRST, 0, CALLS[0], PROMPT)
TOOL_SPAN = tool(FIRST, 1, "x")


def read(spans: Sequence[object], where: str = "row 2") -> list[otel_genai.ReadSpan]:
    """The spans read once, as the adapter reads them before the turns."""

    return otel_genai.read_spans(spans, "example", where)


def written(path: Path, spans: list[Span]) -> Path:
    """The spans as one JSON Lines file, a character outside ASCII written as itself, so a line can hold a literal U+2028 inside a string."""

    path.write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in spans),
        encoding="utf-8",
    )

    return path


def read_whole(
    path: Path, columns: tuple[str, ...] = otel_genai.COLUMNS, limit: int | None = None
) -> list[Row]:
    """Every row of the file through the reader's two halves as a survey calls them."""

    return [
        row
        for group in otel_genai.trace_groups(
            reading(PINNED, str(path)), str(path), columns
        )
        for row in otel_genai.trace_rows(
            reading(PINNED, group.location), group, columns, limit
        )
    ]


def test_the_file_is_one_unit_of_traces_by_first_appearance_each_in_order_of_start(
    tmp_path: Path,
) -> None:
    """Two traces interleaved in one file are one unit of two rows, the trace seen first first, each row's spans in order of their start whatever the file's order, the unit's bytes the file's."""

    path = written(tmp_path / "spans.jsonl", LINES)

    groups = otel_genai.trace_groups(
        reading(PINNED, str(path)), str(path), otel_genai.COLUMNS
    )
    rows = read_whole(path)

    assert groups == [RowGroup(str(path), 0, 2, path.stat().st_size)]
    assert [
        (row["trace"], row["position"], [s["startTimeUnixNano"] for s in spans_of(row)])
        for row in rows
    ] == [(SECOND, 1, [0, 1]), (FIRST, 2, [0, 1, 2, 3])]
    assert rows[1]["spans"] == [LINES[2], LINES[5], LINES[1], LINES[4]]


@pytest.mark.parametrize(
    ("limit", "positions"),
    [(None, [1, 2]), (0, []), (1, [1])],
    ids=["no limit", "zero", "one"],
)
def test_a_limit_counts_traces_and_the_asked_columns_alone_come_back(
    tmp_path: Path, limit: int | None, positions: list[int]
) -> None:
    """A survey's --limit caps traces, not spans, from the first trace on, and a row holds the asked columns alone."""

    path = written(tmp_path / "spans.jsonl", LINES)

    assert read_whole(path, ("position",), limit) == [
        {"position": position} for position in positions
    ]


def test_an_empty_file_plans_no_unit_and_a_column_not_yielded_is_refused_by_name(
    tmp_path: Path,
) -> None:
    """A file with no bytes is a plan of nothing, not a unit of zero traces, and a column outside the three is refused before the file is read, naming the file and the column."""

    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    path = written(tmp_path / "spans.jsonl", LINES)

    assert (
        otel_genai.trace_groups(
            reading(PINNED, str(empty)), str(empty), otel_genai.COLUMNS
        )
        == []
    )

    with pytest.raises(RowShapeError, match=r"^no column trace_id$"):
        otel_genai.trace_groups(reading(PINNED, str(path)), str(path), ("trace_id",))


def test_the_spans_read_as_turns_in_order_and_the_first_chat_span_carries_the_prompt(
    tmp_path: Path,
) -> None:
    """A chat span is the model's turn, its one call the tool's name and the arguments object the span holds, behind the user's prompt when the span carries one; an execute_tool span is the tool's answer.

    A call whose arguments are no JSON object keeps the text as written, and first_chat is the
    first chat span's attributes past any tool span before it.
    """

    path = written(tmp_path / "spans.jsonl", LINES)
    rows = read_whole(path)

    turns = list(otel_genai.turns_of(read(spans_of(rows[1])), "example", "row 2"))

    assert turns == [
        ("user", PROMPT, []),
        ("assistant", "", [("bash", {"command": "ls"})]),
        ("tool", "a.txt b.txt", []),
        ("assistant", "", [("bash", {"command": "cat a.txt"})]),
        ("tool", "the first file's text", []),
    ]
    assert list(
        otel_genai.turns_of(
            read([chat(FIRST, 5, "not json"), chat(FIRST, 6, "[1, 2]")], "r"),
            "example",
            "r",
        )
    ) == [
        ("assistant", "", [("bash", "not json")]),
        ("assistant", "", [("bash", "[1, 2]")]),
    ]
    assert (
        otel_genai.first_chat(read([TOOL_SPAN, CHAT_SPAN], "r"), "example", "r")[
            otel_genai.PROMPT
        ]
        == PROMPT
    )


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (PLANTED, "line 2: malformed JSON"),
        ("[1]", "line 2 is no JSON object"),
        (
            json.dumps({k: v for k, v in LINES[0].items() if k != "traceId"}),
            "line 2 has no traceId",
        ),
        (json.dumps({**LINES[0], "traceId": 5}), "line 2: traceId is int, not str"),
        (
            json.dumps({**LINES[0], "traceId": None}),
            "line 2: traceId is NoneType, not str",
        ),
        (json.dumps({**LINES[0], "traceId": " "}), "line 2: traceId is no trace id"),
        (
            json.dumps({**LINES[0], "traceId": PLANTED_PATH}),
            "line 2: traceId is no trace id",
        ),
        (
            json.dumps({**LINES[0], "traceId": "example-trace"}),
            "line 2: traceId is no trace id",
        ),
        (
            json.dumps({**LINES[0], "traceId": FIRST[:-1]}),
            "line 2: traceId is no trace id",
        ),
        (
            json.dumps({k: v for k, v in LINES[0].items() if k != "startTimeUnixNano"}),
            "line 2 has no startTimeUnixNano",
        ),
        (
            json.dumps({**LINES[0], "startTimeUnixNano": "1"}),
            "line 2: startTimeUnixNano is str, not int",
        ),
        (
            json.dumps({**LINES[0], "startTimeUnixNano": True}),
            "line 2: startTimeUnixNano is bool, not int",
        ),
        (
            json.dumps({**LINES[0], "startTimeUnixNano": None}),
            "line 2: startTimeUnixNano is NoneType, not int",
        ),
    ],
    ids=[
        "no JSON",
        "no object",
        "no trace id",
        "a trace id of another kind",
        "a null trace id",
        "a blank trace id",
        "a planted path as the trace id",
        "a word as the trace id",
        "a trace id one hex short",
        "no start",
        "a start spelled as text",
        "a start that is a flag",
        "a null start",
    ],
)
def test_a_line_the_grouping_cannot_place_is_refused_by_its_number_in_the_plan_and_the_read_alike(
    tmp_path: Path, line: str, expected: str
) -> None:
    """A line that is not JSON, or no span with a trace id of OTLP's 32-hex form and a start, is refused as the house shape class naming the line's number, in the plan and in the worker's read alike, never the file, the parser's words nor the text.

    An absent id or start and a null one are refused alike, never read as empty, and a path, a word
    or a short id is no trace id, so a source id drawn from the file is a figure by construction.
    """

    path = tmp_path / "spans.jsonl"
    path.write_text(f"{json.dumps(LINES[1])}\n{line}\n", encoding="utf-8")

    with pytest.raises(RowShapeError) as planned:
        otel_genai.trace_groups(
            reading(PINNED, str(path)), str(path), otel_genai.COLUMNS
        )
    with pytest.raises(RowShapeError) as reread:
        list(
            otel_genai.trace_rows(
                reading(
                    PINNED, RowGroup(str(path), 0, 2, path.stat().st_size).location
                ),
                RowGroup(str(path), 0, 2, path.stat().st_size),
                otel_genai.COLUMNS,
                None,
            )
        )

    assert (str(planned.value), str(reread.value)) == (expected, expected)
    assert PLANTED not in expected
    assert PLANTED_PATH not in expected
    assert str(path) not in expected


@pytest.mark.parametrize(
    ("spans", "line"),
    [
        ([PLANTED], "row 2 span 1 is str, not dict"),
        (
            {**CHAT_SPAN, "attributes": PLANTED},
            "row 2 span 1 attributes is str, not list",
        ),
        (
            [with_entry(CHAT_SPAN, 2, PLANTED)],
            "row 2 span 1 attribute 2 is str, not dict",
        ),
        (
            [with_entry(CHAT_SPAN, 2, {"key": 3, "value": {"stringValue": "x"}})],
            "row 2 span 1 attribute 2 key is int, not str",
        ),
        (
            [with_entry(CHAT_SPAN, 2, {"key": "k", "value": {"intValue": "3"}})],
            "row 2 span 1 attribute 2 holds no stringValue",
        ),
        (
            [with_entry(CHAT_SPAN, 2, {"key": "k", "value": {"stringValue": 3}})],
            "row 2 span 1 attribute 2 stringValue is int, not str",
        ),
        (
            [
                with_entry(
                    CHAT_SPAN,
                    6,
                    {"key": otel_genai.PROMPT, "value": {"stringValue": PLANTED}},
                )
            ],
            "row 2 span 1 attribute 6 repeats a key",
        ),
        (
            [span(FIRST, 0, PLANTED)],
            "row 2 span 1: operation is none of chat, execute_tool",
        ),
        (
            [span(FIRST, 0, otel_genai.CHAT, {otel_genai.TOOL_NAME: "bash"})],
            "row 2 span 1 has no gen_ai.request.model",
        ),
        (
            [
                span(
                    FIRST,
                    0,
                    otel_genai.CHAT,
                    {otel_genai.REQUEST_MODEL: MODEL, otel_genai.TOOL_NAME: "bash"},
                )
            ],
            "row 2 span 1: a tool call without arguments",
        ),
        (
            [
                span(
                    FIRST,
                    0,
                    otel_genai.CHAT,
                    {
                        otel_genai.REQUEST_MODEL: MODEL,
                        otel_genai.TOOL_ARGUMENTS: CALLS[0],
                    },
                )
            ],
            "row 2 span 1: tool arguments without a tool name",
        ),
        (
            [span(FIRST, 0, otel_genai.CHAT, {otel_genai.REQUEST_MODEL: MODEL})],
            "row 2 span 1: no payload the format reads",
        ),
        (
            [
                span(
                    FIRST,
                    0,
                    otel_genai.CHAT,
                    {otel_genai.REQUEST_MODEL: MODEL, otel_genai.PROMPT: PROMPT},
                )
            ],
            "row 2 span 1: no payload the format reads",
        ),
        (
            [TOOL_SPAN, span(FIRST, 1, otel_genai.EXECUTE_TOOL)],
            "row 2 span 2: an execute_tool span without a tool message",
        ),
        (
            {k: v for k, v in CHAT_SPAN.items() if k != "attributes"},
            "row 2 span 1 attributes is NoneType, not list",
        ),
        (
            {**CHAT_SPAN, "attributes": None},
            "row 2 span 1 attributes is NoneType, not list",
        ),
        (
            [with_entry(CHAT_SPAN, 2, {"value": {"stringValue": "x"}})],
            "row 2 span 1 attribute 2 key is NoneType, not str",
        ),
        (
            [with_entry(CHAT_SPAN, 2, {"key": "k"})],
            "row 2 span 1 attribute 2 value is NoneType, not dict",
        ),
        (
            [with_entry(CHAT_SPAN, 2, {"key": "k", "value": None})],
            "row 2 span 1 attribute 2 value is NoneType, not dict",
        ),
        (
            [span(FIRST, 0, PLANTED_PATH)],
            "row 2 span 1: operation is none of chat, execute_tool",
        ),
    ],
    ids=[
        "a span that is no mapping",
        "attributes that are no list",
        "an attribute that is no mapping",
        "a key that is no text",
        "a value holding no string",
        "a string value of another kind",
        "a key repeated",
        "an operation outside the two",
        "a chat span without its request model",
        "a tool call without arguments",
        "tool arguments without a tool name",
        "a chat span with no payload",
        "a chat span with a prompt alone",
        "a tool span without a message",
        "attributes absent",
        "attributes null",
        "an attribute without a key",
        "an attribute without a value",
        "an attribute with a null value",
        "an operation that is a planted path",
    ],
)
def test_a_span_outside_the_encoding_is_refused_by_its_position_never_by_its_text(
    spans: list[object] | dict[str, object], line: str
) -> None:
    """Each refusal is one line naming the source, the row, the span's position and what is wrong with its kind, carrying neither the trace id, nor the sentence or the path the span planted.

    An absent list, key or value and a null one are refused alike, since OTLP writes no null and
    nothing reads as empty.
    """

    if isinstance(spans, dict):
        spans = [spans]

    with pytest.raises(
        RowShapeError, match=f"^{re.escape(f'example: {line}')}$"
    ) as refused:
        list(otel_genai.turns_of(read(spans), "example", "row 2"))

    assert PLANTED not in str(refused.value)
    assert PLANTED_PATH not in str(refused.value)
    assert FIRST not in str(refused.value)


def test_a_trace_without_a_chat_span_is_refused_by_the_row() -> None:
    """A trace of tool spans alone carries no record of its run: first_chat refuses it naming the row, once read_spans has read each span's encoding."""

    with pytest.raises(RowShapeError, match=r"^example: row 1 has no chat span$"):
        otel_genai.first_chat(read([TOOL_SPAN], "row 1"), "example", "row 1")

    with pytest.raises(
        RowShapeError, match=r"^example: row 1 span 1 is str, not dict$"
    ):
        read([PLANTED], "row 1")


def test_a_line_holding_a_literal_line_separator_inside_a_string_is_one_span(
    tmp_path: Path,
) -> None:
    """The reader cuts lines at the physical line feed alone: a tool message holding a literal U+2028 is one JSON line, parsed whole, the character carried in the tool turn's text; str.splitlines would have cut it in two and refused both halves."""

    message = "two rows\u2028of one message"
    path = written(
        tmp_path / "spans.jsonl",
        [chat(FIRST, 0, CALLS[0], PROMPT), tool(FIRST, 1, message)],
    )
    assert "\u2028" in path.read_text(encoding="utf-8")
    assert path.read_bytes().count(b"\n") == 2

    rows = read_whole(path)
    turns = list(
        otel_genai.turns_of(read(spans_of(rows[0]), "row 1"), "example", "row 1")
    )

    assert [(row["trace"], len(spans_of(row))) for row in rows] == [(FIRST, 2)]
    assert turns[-1] == ("tool", message, [])

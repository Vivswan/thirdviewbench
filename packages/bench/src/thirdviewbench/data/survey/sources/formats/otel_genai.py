"""OpenTelemetry GenAI spans, one JSON span per line as a capture tool exports them: grouped into traces by trace id and ordered by start, then read as turns, a chat span the model's turn with its tool call and an execute_tool span the tool's result.

The spans of one trace may sit anywhere in the file, so the file is one unit, read whole to plan
and whole again to read, each line cut at the physical line feed alone. A span's start is whatever
counter the exporter wrote, a step counter in the one set read so far: it orders the trace's spans
and is never read as a time. Every attribute value the sets read so far carry is a string, so the
reader takes that one kind and refuses another; an attribute is present or absent, never null, so
a field a span's kind needs and lacks is refused by the span's position, never read as empty.

What the reader ignores and what it refuses: a span's other keys and an attribute under a key the
turns do not read are ignored, though every entry must be of the encoding; a blank line is refused
as no JSON object, never skipped; a file with no bytes plans no unit. The checks here are local:
the trace id and the start, the attributes' shapes, the operation, a call's arguments beside its
name and a tool span's message. The role, the text, the call under the ToolCall contract and the
kind are records.turns_of's. The encoding permits one call per span, a tool name beside its
arguments, so no turn here holds two: a second pair would repeat a key and is refused as one. A
structured messages attribute, gen_ai.input.messages as an array or a key-value list, refuses
centrally as a value holding no string; a string-valued messages attribute is ignored as unread.

The trace id is held to OTLP's form, 32 hex characters, so a source id drawn from it is a figure
by construction; the span id is not read, and no shape is held on it, since the one set read so far
writes 17-character span ids outside OTLP's 16 hex. Lines are counted from one, and a refusal of a
line names its number and the kind, never the file or the line's text.
"""

import re
from collections.abc import Iterator, Sequence

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.survey.run import Arguments
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats.jsonl import lines_from
from thirdviewbench.data.survey.sources.records import (
    Row,
    RowGroup,
    RowShapeError,
    Turn,
    category_of,
    typed,
)
from thirdviewbench.readers.json_text import MALFORMED, json_value

# The span's own keys, as OTLP's JSON encoding names them.
TRACE_ID = "traceId"
START = "startTimeUnixNano"
ATTRIBUTES = "attributes"

# A trace id as OTLP's JSON encoding writes it: 32 hex characters, so the id is a figure and never a word or a path.
TRACE_ID_FORM = re.compile(r"[0-9a-fA-F]{32}")

# The attribute keys the GenAI semantic conventions name: a span's operation, the model a chat span asked, the tool it calls and its arguments as JSON text, the prompt on a trace's first chat span, and an execute_tool span's answer.
OPERATION = "gen_ai.operation.name"
REQUEST_MODEL = "gen_ai.request.model"
TOOL_NAME = "gen_ai.tool.name"
TOOL_ARGUMENTS = "gen_ai.tool.call.arguments"
PROMPT = "gen_ai.prompt"
TOOL_MESSAGE = "gen_ai.tool.message"

# The two GenAI operations the sets read so far write; any other, embeddings or invoke_agent among the conventions', is refused by position rather than skipped, since a skipped span would hide a turn.
CHAT = "chat"
EXECUTE_TOOL = "execute_tool"

# The operation and the attributes of one span, checked once for the trace, which the record, the model check and the turns all read.
type ReadSpan = tuple[str, dict[str, str]]

# The row a trace becomes: its trace id, its position among the file's traces, which a refusal names in place of the id, and its spans in order.
COLUMNS = ("trace", "position", "spans")

type Span = dict[str, object]


def span_at(boundary: Boundary, number: int, line: bytes) -> tuple[str, int, Span]:
    """The line as a span with the two values the grouping needs: a trace id of OTLP's 32-hex form and a start that is a whole number, neither absent nor null.

    Raises:
        RowShapeError: the line is no UTF-8, no JSON under the loader's bounds or no JSON object, or its span lacks a trace id or a start, holds one in another kind, null included, or a trace id outside the form; by line number and kind.
    """

    where = boundary.worded(f"line {number}")
    try:
        span = json_value(line.decode("utf-8"))
    except ValueError as error:
        refuse(RowShapeError(f"{where}: {category_of(error)}"))

    if not isinstance(span, dict):
        raise RowShapeError(f"{where} is no JSON object")

    for key in (TRACE_ID, START):
        if key not in span:
            raise RowShapeError(f"{where} has no {key}")

    trace = typed(span[TRACE_ID], str, TRACE_ID, where)
    if TRACE_ID_FORM.fullmatch(trace) is None:
        raise RowShapeError(f"{where}: {TRACE_ID} is no trace id")

    start = typed(span[START], int, START, where)

    return trace, start, span


def traces_in(
    boundary: Boundary, location: str
) -> tuple[list[tuple[str, list[Span]]], int]:
    """Every trace of the file in order of first appearance, each with its spans in order of their start, the file's order breaking a tie, and the bytes of the file's lines.

    Raises:
        RowShapeError: a line is not JSON or no JSON object, or its span lacks a trace id or a start or holds one outside its form, said by position and line number.
        OSError: the declaration leaves the file out, or it cannot be opened or read, said by position and kind through the boundary.
    """

    timed: dict[str, list[tuple[int, Span]]] = {}
    size = 0
    with boundary.opened(location) as file:
        for number, (_, line) in enumerate(lines_from(file, 0), 1):
            size += len(line)
            trace, start, span = span_at(boundary, number, line)
            timed.setdefault(trace, []).append((start, span))

    traces = [
        (trace, [span for _, span in sorted(spans, key=lambda pair: pair[0])])
        for trace, spans in timed.items()
    ]

    return traces, size


def trace_groups(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """The file as one unit holding every trace, from one read of it through the boundary's door, or no unit for a file with no span.

    Args:
        boundary: the boundary the file is opened through.
        location: the span file, on the hub or on disk.
        columns: the row's keys, which must be among COLUMNS.

    Returns:
        One RowGroup, or none for an empty file.

    Raises:
        RowShapeError: a column asked for is none the reader yields, said by position; a line is not JSON or no JSON object, or its span lacks a trace id or a start or holds one outside its form, said by position and line number.
        OSError: the declaration leaves the file out, or it cannot be opened or read, said by position and kind.
    """

    missing = [column for column in columns if column not in COLUMNS]
    if missing:
        raise RowShapeError(boundary.worded(f"no column {', '.join(missing)}"))

    traces, size = traces_in(boundary, location)
    if not traces:
        return []

    return [RowGroup(location, 0, len(traces), size)]


def trace_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The unit's traces as rows, the asked columns alone, the first `limit` of them or all under None.

    Yields:
        One dict per trace: its id, its position counted from one, and its spans in order.
    """

    left = group.rows if limit is None else min(group.rows, limit)
    if left <= 0:
        return

    traces, _ = traces_in(boundary, group.location)
    for position, (trace, spans) in enumerate(traces[:left], 1):
        row = {"trace": trace, "position": position, "spans": spans}
        yield {column: row[column] for column in columns}


def attributes_of(span: object, what: str, source: str) -> dict[str, str]:
    """The span's attributes as one mapping of key to string value: an attribute is present or absent, OTLP's encoding writes no null, so an absent list, entry key or value is refused as a kind, never read as empty.

    Raises:
        RowShapeError: the span is no mapping, its attributes are absent or no list, an entry is no mapping, its key absent or no text, its value absent, without a string or of another kind, or a key repeats; the entry by its position, never its key.
    """

    attributes: dict[str, str] = {}
    record = typed(span, dict, what, source)
    entries = typed(record.get(ATTRIBUTES), list, f"{what} {ATTRIBUTES}", source)
    for index, raw in enumerate(entries, 1):
        where = f"{what} attribute {index}"
        entry = typed(raw, dict, where, source)
        key = typed(entry.get("key"), str, f"{where} key", source)
        value = typed(entry.get("value"), dict, f"{where} value", source)
        if "stringValue" not in value:
            raise RowShapeError(f"{source}: {where} holds no stringValue")

        if key in attributes:
            raise RowShapeError(f"{source}: {where} repeats a key")

        attributes[key] = typed(
            value["stringValue"], str, f"{where} stringValue", source
        )

    return attributes


def operation_of(attributes: dict[str, str], what: str, source: str) -> str:
    """The span's operation, chat or execute_tool, a chat span carrying the model it asked, which the conventions write on every one.

    Raises:
        RowShapeError: the span records another operation or none, named by the span's position and the two operations, never by the operation's text; a chat span without its request model, by position.
    """

    operation = attributes.get(OPERATION)
    if operation not in (CHAT, EXECUTE_TOOL):
        raise RowShapeError(
            f"{source}: {what}: operation is none of {CHAT}, {EXECUTE_TOOL}"
        )

    if operation == CHAT and REQUEST_MODEL not in attributes:
        raise RowShapeError(f"{source}: {what} has no {REQUEST_MODEL}")

    return operation


def arguments_of(text: str, what: str, source: str) -> Arguments:
    """A call's arguments as the span gave them: the JSON object the attribute's text holds, decoded, or the text as written when it is no JSON or another value.

    Raises:
        RowShapeError: the text is JSON past the loader's bounds, by the span's place and the kind; kept as written it would hide a value the loader refuses.
    """

    try:
        parsed_text = json_value(text)
    except ValueError as error:
        kind = category_of(error)
        if kind == MALFORMED:
            return text

        refuse(RowShapeError(f"{source}: {what}: {kind}"))

    if isinstance(parsed_text, dict):
        return parsed_text

    return text


def chat_turns(attributes: dict[str, str], what: str, source: str) -> Iterator[Turn]:
    """A chat span's turns: the user's prompt when the span carries one, then the model's turn, its text empty and its one tool call the tool's name with the span's own arguments when the span names a tool. Each turn is of its role's own kind.

    The prompt sits on a trace's first chat span alone by the format, so its absence is a span
    with no human turn before it, never an empty one. The model's payload on a chat span is the
    call pair, the one the sets read so far write; a span with neither half, one whose model spoke
    through a structured messages attribute among them, is refused, never an empty turn, and a
    half-written pair is refused by the half it lacks.

    Raises:
        RowShapeError: the span carries no tool name and no arguments, a tool name and no arguments, or arguments and no tool name.
    """

    prompt = attributes.get(PROMPT)
    if prompt is not None:
        yield "user", prompt, []

    name = attributes.get(TOOL_NAME)
    arguments = attributes.get(TOOL_ARGUMENTS)
    if name is None and arguments is None:
        raise RowShapeError(f"{source}: {what}: no payload the format reads")

    if arguments is None:
        raise RowShapeError(f"{source}: {what}: a tool call without arguments")

    if name is None:
        raise RowShapeError(f"{source}: {what}: tool arguments without a tool name")

    yield "assistant", "", [(name, arguments_of(arguments, what, source))]


def read_spans(spans: Sequence[object], source: str, where: str) -> list[ReadSpan]:
    """Each span of the trace as its operation and its attributes, the encoding checked once here for every reader of the trace.

    Args:
        spans: the trace's spans, in order.
        source: the source's name, for a refusal.
        where: the row, for a refusal.

    Raises:
        RowShapeError: a span is outside the encoding, records an operation outside the two, or is a chat span without its request model, named by the span's position.
    """

    read = []
    for index, span in enumerate(spans, 1):
        what = f"{where} span {index}"
        attributes = attributes_of(span, what, source)
        read.append((operation_of(attributes, what, source), attributes))

    return read


def turns_of(read: Sequence[ReadSpan], source: str, where: str) -> Iterator[Turn]:
    """The trace's read spans as turns in order: a chat span the model's turn behind the prompt it carries, an execute_tool span the tool's result, every turn of its role's own kind since the format marks no other.

    Args:
        read: the trace's spans as read_spans read them.
        source: the source's name, for a refusal.
        where: the row, for a refusal.

    Yields:
        One or two turns per chat span, one per execute_tool span.

    Raises:
        RowShapeError: a chat span carries no payload or half a call, or an execute_tool span no tool message, which the format writes on every one, named by the span's position.
    """

    for index, (operation, attributes) in enumerate(read, 1):
        what = f"{where} span {index}"
        if operation == CHAT:
            yield from chat_turns(attributes, what, source)
            continue

        message = attributes.get(TOOL_MESSAGE)
        if message is None:
            raise RowShapeError(
                f"{source}: {what}: an execute_tool span without a tool message"
            )

        yield "tool", message, []


def first_chat(read: Sequence[ReadSpan], source: str, where: str) -> dict[str, str]:
    """The attributes of the trace's first chat span, where a capture tool puts what it records once per trace.

    Raises:
        RowShapeError: no span of the trace is a chat span, named by the row.
    """

    for operation, attributes in read:
        if operation == CHAT:
            return attributes

    raise RowShapeError(f"{source}: {where} has no chat span")

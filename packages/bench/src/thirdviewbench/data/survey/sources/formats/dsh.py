"""The dsh harness's event stream, one JSON object per line: a session line, status lines, the model's thinking and text, its tool calls with their results, and a final line that closes the stream.

The text a model writes and the calls that follow it before any result are one assistant turn, as
an ATIF agent step is; a result is a tool turn; thinking, session and status lines are the
harness's own and make no turn. The final line marks the end alone: whether its text repeats the
model's last words or states the harness's reason is not on record, so neither it nor its reason
is read.
"""

from collections.abc import Sequence

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.data.survey.sources.records import (
    Call,
    RowShapeError,
    Turn,
    nonempty,
    typed,
)
from thirdviewbench.readers.json_line import JsonLineError, every_line_of, loaded_json

type Event = dict[str, object]

# The line types the stream carries, in the order a refusal names them.
TYPES = ("session", "status", "thinking", "text", "tool_call", "tool_result", "final")

# The lines that become turns, and the one that closes a stream.
TEXT = "text"
TOOL_CALL = "tool_call"
TOOL_RESULT = "tool_result"
FINAL = "final"

# The keys of a call's tool and input and of a result's text; a text line's words sit under its own type's name.
TOOL = "tool"
INPUT = "input"
RESULT = "result"

ASSISTANT = "assistant"
TOOL_ROLE = "tool"


def events_of(text: str, source: str, where: str) -> list[Event]:
    """The stream's lines, each one mapping with a type among TYPES.

    Args:
        text: the stream, whole.
        source: the source's name, for a refusal.
        where: the file the stream came from, for a refusal.

    Returns:
        The events in line order, so an event's position is its line's.

    The lines are the shared line reader's: split on LF alone, so a separator character written
    inside a string stays in its line, and a number JSON cannot write back refused with the line.

    Raises:
        RowShapeError: a line is not JSON, a blank one, one holding NaN or an infinity included, is no mapping, or has a type that is no text or none of TYPES, named by the line's position.
    """

    events = []
    for number, line in every_line_of(text.encode("utf-8")):
        what = f"{where} line {number}"
        try:
            parsed = loaded_json(line)
        except JsonLineError:
            refuse(RowShapeError(f"{source}: {what} is not JSON"))

        event = typed(parsed, dict, what, source)
        kind = typed(event.get("type"), str, f"{what} type", source)
        if kind not in TYPES:
            raise RowShapeError(f"{source}: {what}: type is none of {', '.join(TYPES)}")

        events.append(event)

    return events


def payload(event: Event, key: str, what: str, source: str) -> object:
    """The event's value under the key, which a line of its type carries: a line without it is refused by its position, and a null is handed on for the field's own kind check, since dsh writes each payload as text or a mapping and never as null.

    Raises:
        RowShapeError: the key is absent.
    """

    if key not in event:
        raise RowShapeError(f"{source}: {what} has no {key}")

    return event[key]


def call_of(event: Event, what: str, source: str) -> Call:
    """A tool_call line as the tool's name and its input as the harness wrote it, both present on every such line.

    Raises:
        RowShapeError: the tool or the input is absent, the tool is no text or blank, or the input is no mapping.
    """

    name = nonempty(
        payload(event, TOOL, what, source), f"{what} {TOOL}", source
    ).strip()
    arguments = typed(
        payload(event, INPUT, what, source), dict, f"{what} {INPUT}", source
    )

    return name, arguments


def assistant_turn(words: str | None, calls: list[Call]) -> list[Turn]:
    """The open assistant turn as a one-item list, or none when no text and no call is open."""

    if words is None and not calls:
        return []

    return [(ASSISTANT, words or "", calls)]


def turns_of(events: Sequence[Event], source: str, where: str) -> list[Turn]:
    """The events as turns.

    Args:
        events: the stream's events, as events_of lists them.
        source: the source's name, for a refusal.
        where: the file the events came from, for a refusal.

    Returns:
        A text line and the calls after it as one assistant turn, a result as a tool turn, the other lines as none, in order.

    Raises:
        RowShapeError: a text, a result, a tool or an input is absent from its line, a text or a result is no text, a tool is blank or an input no mapping, named by the line's position.
    """

    turns: list[Turn] = []
    words: str | None = None
    calls: list[Call] = []
    for number, event in enumerate(events, 1):
        what = f"{where} line {number}"
        kind = event["type"]
        if kind == TEXT:
            turns.extend(assistant_turn(words, calls))
            words = typed(
                payload(event, TEXT, what, source), str, f"{what} {TEXT}", source
            )
            calls = []
            continue

        if kind == TOOL_CALL:
            calls.append(call_of(event, what, source))
            continue

        if kind == TOOL_RESULT:
            turns.extend(assistant_turn(words, calls))
            words, calls = None, []
            result = typed(
                payload(event, RESULT, what, source), str, f"{what} {RESULT}", source
            )
            turns.append((TOOL_ROLE, result, []))

    turns.extend(assistant_turn(words, calls))

    return turns


def ended(events: Sequence[Event]) -> bool:
    """Whether the stream reached its final line: the run ended by its own closing step."""

    return any(event["type"] == FINAL for event in events)

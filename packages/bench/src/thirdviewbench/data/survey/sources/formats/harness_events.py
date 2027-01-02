"""An agent harness's event log, one JSON record per line: each event a step counter i, a time ts, a kind and a name, the rest by kind.

A model event carries the model's words under text and its calls under calls, each a name and an
args mapping carried whole, or, when its ok is false, a call that failed and was retried, which the
human never saw and which makes no turn; a tool event the tool's result, or its error when ok is
false; a node event opens or ends a node of the run, the one that ends it saying under stopped
whether the run finished or hit a limit; note and brain events are the run's metadata. The turns
are the model and tool events in order, the rest skipped, and a kind outside the five is refused by
its position.

What the format says by an explicit null: a text of null is a turn without words, a calls of null
no call made, a result or an error of null an answer without words, a stopped of null a finished
run. A field the event lacks says nothing, and is refused by the event's position and the field:
no turn is made for it, and no run is finished by it. Lines are cut at the line feed alone, so a
line separator inside a JSON string stays in its string.

Extra keys on an event or a call are ignored. A blank line inside the log is refused by its line
position, and an empty log holds no event: no turn, and no end, so the run reads as cut off. The
module checks here that an event is a mapping and its kind one of the five, that ok is a boolean,
calls a list and each call's name text and args a mapping, and that stopped is null or text; a
text, a result or an error reaches records.turns_of as it stands, which checks that it is text or
null by the turn's index.
"""

from collections.abc import Iterator, Sequence

from thirdviewbench.data.survey.sources.records import (
    Call,
    RowShapeError,
    Turn,
    nonempty,
    parsed_json,
    typed,
)

type Event = dict[str, object]

# Closed: an event outside the five is a shape the format never wrote, refused rather than skipped.
KINDS = ("note", "node", "model", "tool", "brain")

# Only the model's and the tool's events reach the human as turns; the node's end alone says whether the run finished.
MODEL = "model"
TOOL = "tool"
NODE = "node"

# The node event's event value that ends the run: its stopped is null when the run finished and a limit's words when one cut it.
END = "end"

# What separates the log's records: the line feed alone, never a separator a JSON string may hold.
LINE_FEED = "\n"

# The problem recorded on a kept run whose log ends before its node end event.
CUT_OFF = "cut off"

# The problem recorded once on a kept run with a model event that failed: nothing arrived that turn.
FAILED_CALL = "failed model call"


def events_of(text: str, source: str, where: str) -> list[Event]:
    """The log's events, one per line, each a mapping, the lines cut at the line feed alone and a last empty piece after the final line feed dropped.

    Args:
        text: the log, decoded.
        source: the source, for a refusal.
        where: the file the log came from, for a refusal.

    Returns:
        The events in line order.

    Raises:
        RowShapeError: a line is no JSON or no mapping, named by its position.
    """

    lines = text.split(LINE_FEED)
    if lines and lines[-1] == "":
        lines.pop()

    events = []
    for number, line in enumerate(lines, 1):
        what = f"{where} line {number}"
        events.append(typed(parsed_json(line, what, source), dict, what, source))

    return events


def field_of(event: Event, key: str, what: str, source: str) -> object:
    """The event's value under the key, a null included: the format's own word.

    Raises:
        RowShapeError: the event lacks the key, named by the event's position and the key.
    """

    if key not in event:
        raise RowShapeError(f"{source}: {what} has no {key}")

    return event[key]


def call_of(call: object, what: str, source: str) -> Call:
    """One call as its name and its args, the mapping the harness wrote, carried whole.

    Raises:
        RowShapeError: the call is no mapping, has no name, or has args that are no mapping.
    """

    record = typed(call, dict, what, source)
    name = nonempty(record.get("name"), f"{what} name", source).strip()
    args = typed(record.get("args"), dict, f"{what} args", source)

    return name, args


def model_calls(event: Event, what: str, source: str) -> list[Call]:
    """The model event's calls, each its name and its args; none under a null.

    Raises:
        RowShapeError: calls is absent, is neither null nor a list, or a call is not the shape the format states.
    """

    calls = field_of(event, "calls", what, source)
    if calls is None:
        return []

    return [
        call_of(call, f"{what} call", source)
        for call in typed(calls, list, f"{what} calls", source)
    ]


def succeeded(event: Event, what: str, source: str) -> bool:
    """Whether a model or tool event's call came back: its ok.

    Raises:
        RowShapeError: ok is absent or no boolean.
    """

    return typed(field_of(event, "ok", what, source), bool, f"{what} ok", source)


def tool_text(event: Event, what: str, source: str) -> object:
    """The tool's answer: its result, or its error when ok is false, a null one an answer without words.

    Raises:
        RowShapeError: ok is absent or no boolean, or the answer's field is absent.
    """

    key = "result" if succeeded(event, what, source) else "error"

    return field_of(event, key, what, source)


def kind_of(raw: object, what: str, source: str) -> tuple[Event, object]:
    """The event as a mapping with its kind, one of the format's five.

    Raises:
        RowShapeError: the event is no mapping, or names a kind the format does not have, never by the kind's text.
    """

    event = typed(raw, dict, what, source)
    kind = event.get("kind")
    if kind not in KINDS:
        raise RowShapeError(f"{source}: {what}: kind is none of {', '.join(KINDS)}")

    return event, kind


def turns_of(events: Sequence[object], source: str, where: str) -> Iterator[Turn]:
    """The events as turns in order: a model event whose call came back as the assistant's text and calls, a tool event as the tool's answer, a failed model event and the other kinds skipped.

    Args:
        events: the log's events.
        source: the source, for a refusal.
        where: the file the events came from, for a refusal.

    Yields:
        One turn per tool event and per model event whose ok is true.

    Raises:
        RowShapeError: an event is no mapping, names a kind the format does not have, lacks a field its kind carries, or is not the shape its kind states, named by its position and never by its words.
    """

    for index, raw in enumerate(events):
        what = f"{where} event {index + 1}"
        event, kind = kind_of(raw, what, source)
        if kind == MODEL and succeeded(event, what, source):
            text = field_of(event, "text", what, source)
            yield "assistant", text, model_calls(event, what, source)
        elif kind == TOOL:
            yield TOOL, tool_text(event, what, source), []


def failed_calls(events: Sequence[object], source: str, where: str) -> int:
    """How many model events failed, their ok false: each a turn on which nothing arrived, which the adapter records once per run as FAILED_CALL.

    Raises:
        RowShapeError: an event is no mapping, names a kind the format does not have, or a model event has no boolean ok.
    """

    failed = 0
    for index, raw in enumerate(events):
        what = f"{where} event {index + 1}"
        event, kind = kind_of(raw, what, source)
        if kind == MODEL and not succeeded(event, what, source):
            failed += 1

    return failed


def ending_of(events: Sequence[object], source: str, where: str) -> bool | None:
    """Whether the run finished, by the last node event that ends one: True under an explicit null stopped, False under a limit's words, None when no node event ends, the log cut off before it.

    Raises:
        RowShapeError: an event is no mapping or names a kind the format does not have, or a node end lacks stopped or holds one that is neither null nor text.
    """

    ending = None
    for index, raw in enumerate(events):
        what = f"{where} event {index + 1}"
        event, kind = kind_of(raw, what, source)
        if kind != NODE or event.get("event") != END:
            continue

        stopped = field_of(event, "stopped", what, source)
        if stopped is not None:
            typed(stopped, str, f"{what} stopped", source)
        ending = stopped is None

    return ending

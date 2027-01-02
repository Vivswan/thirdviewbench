"""A provider's streamed reply, the SSE body as the archive stored it, assembled into the message its plain document carries through the SDK that owns each dialect's accumulation, then read as that document.

The chat completions chunks go through openai's ChatCompletionStreamState, the Responses events
through its ResponseStreamState, the Messages events through anthropic's accumulate_event, the
function behind its MessageStream. The framing is anthropic's Stream.raw_events, the SDK's own
decoder of the standard's line rules over a response, read here off the stored body, which tells
an event with no name from one named message as the SDK's stream classes do; the openai SDK
exposes no decoder without a client. What is this module's own is the SDKs' reading of the events,
mirrored from their stream classes, which take a client this tree never builds: a chat stream ends
at [DONE], a Responses stream at response.completed, response.failed or response.incomplete, each
carrying the response whole as the SDK's get_final_response returns it, a Messages stream at
message_stop; in a Messages stream a ping and an event with no name pass, an error event fails the
stream before its data is read, and an event without data passes; a chat event whose data carries
an error, a Responses error event and response.failed fail the stream. The stream's dialect is told
by its opening event, the first past any leading ping, the Messages stream's keepalive, which no
other dialect names; a stream of pings alone is a Messages stream that ends before its opening
event; lines before the first event that are no field of the standard, a status line or a header
a capture kept, the decoder passes over by the standard's own rules. A Responses terminal event
that arrives before any lifecycle event, a stream that failed before it was created, carries the
response whole and ends the stream as it would after one. One gateway spelling is read at the
chunk boundary and nowhere else: a chat chunk's finish_reason written as the empty string where the
documented stream carries null until the terminal chunk reads as that null, so the terminal chunk's
word stands and a stream cut among such chunks carries none. Each event is validated
against the SDK's own event model, so an event the SDK does not define is refused by its position
and kind until the SDK defines it, and a field added to a known event tomorrow rides through
unread; past the first event, an event's name is not read beyond ping, error and none in a
Messages stream, as the SDKs read none, so a name alone decides nothing and the data decides
all; the accumulators run with warnings silenced and the SDK's models serialize with their
warnings off, so a value of another shape inside the accumulated message reaches the readers, which
refuse it by position and kind, and never a line. A
stream that ends before its terminal event is cut: the message is what accumulated and the stop
word what the partial document carries, so the reply's shape decides its end; a chat call still
streaming its arguments is carried with the fragment as its arguments and the chat reader's
CALL_CUT recorded, a Responses item still in flight is left out, the state keeping its partial
snapshot private. A failed stream's error is its kind, the API's own word for what went wrong,
held to the stop word's grammar and counted, never its message. The anthropic accumulator is
imported from the streaming module's own file, the one path the SDK exposes it on without a
client.
"""

import contextlib
import warnings
from collections.abc import Callable, Generator, Sequence
from typing import Literal, NamedTuple, Protocol

import anthropic
import httpx2
import openai
from anthropic.lib.streaming._messages import accumulate_event
from anthropic.types import RawMessageStreamEvent
from openai.lib.streaming.chat import ChatCompletionStreamState
from openai.lib.streaming.responses import ResponseStreamState
from openai.types.chat import ChatCompletionChunk
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponseInProgressEvent,
    ResponseQueuedEvent,
    ResponseStreamEvent,
)
from pydantic import TypeAdapter

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.data.survey.sources.formats import provider_bodies
from thirdviewbench.data.survey.sources.formats.openai_messages import admitted
from thirdviewbench.data.survey.sources.formats.provider_bodies import (
    Dialect,
    Reply,
    stop_word,
)
from thirdviewbench.data.survey.sources.records import (
    RowShapeError,
    parsed_json,
    typed,
)

# How a stream's dialect is told by its opening event, the first past any leading ping: a Messages stream opens with message_start, a Responses stream's events are named response.*, a chat stream's events carry no name, their data a chunk object.
MESSAGE_START = "message_start"
RESPONSE_PREFIX = "response."
CHUNK = "chat.completion.chunk"

# The events the SDKs' stream classes act on beside the data: the chat stream's end sentinel, the Messages stream's keepalive, which passes, and both APIs' error event.
DONE = "[DONE]"
PING = "ping"
ERROR = "error"

# A Responses stream's events the assembly acts on: the lifecycle events, each carrying the API's response object as it stands; the done event of an output item, carrying the item whole.
# The three terminal events, after which the state hands the response back whole, the failed one among them. A Messages stream's terminal event.
LIFECYCLE = (ResponseCreatedEvent, ResponseQueuedEvent, ResponseInProgressEvent)
ITEM_DONE = "response.output_item.done"
RESPONSE_ENDS = (ResponseCompletedEvent, ResponseFailedEvent, ResponseIncompleteEvent)
MESSAGE_STOP = "message_stop"

# A failed stream's error kind: the key the dialect's error object names it under, and the word standing where the error names none, the event's own kind.
CODE = "code"
TYPE = "type"
FAILED = "failed"

# A gateway's spelling of a chat chunk's finish_reason before the end: the empty string where the documented stream carries null until the terminal chunk; read as that null at the chunk boundary, on a choice that is a mapping, and nowhere else.
EMPTY_FINISH = ""
FINISH_REASON = "finish_reason"

# The shapes named in a refusal of an event outside the SDK's model.
CHAT = "the chat completions stream's shape"
RESPONSES = "the Responses stream's shape"
MESSAGES = "the Messages stream's shape"

# The SDK models each event is held to, built once.
CHAT_CHUNK: TypeAdapter[ChatCompletionChunk] = TypeAdapter(ChatCompletionChunk)
RESPONSE_EVENT: TypeAdapter[ResponseStreamEvent] = TypeAdapter(ResponseStreamEvent)
MESSAGE_EVENT: TypeAdapter[RawMessageStreamEvent] = TypeAdapter(RawMessageStreamEvent)

# What the accumulators raise on a stream outside their order: a content event before its item or of another item's kind, a call's delta before its function, an identity that changed, an index outside the content, a tool's partial JSON that does not parse.
OUT_OF_ORDER = (
    RuntimeError,
    ValueError,
    TypeError,
    AttributeError,
    IndexError,
    KeyError,
    AssertionError,
)

# The response the decoder reads the body through: the standard's content type.
EVENT_STREAM = {"content-type": "text/event-stream"}

type Ending = Literal["complete", "cut", "failed"]
type Snapshot = openai.BaseModel | anthropic.BaseModel | None


class Event(Protocol):
    """One server-sent event as the SDK's decoder yields it: its name, None for an event without one, and its data."""

    @property
    def event(self) -> str | None:
        """The event's name, None where the event carried none."""

    @property
    def data(self) -> str:
        """The event's data lines joined."""


class Assembled(NamedTuple):
    """A stream assembled: the message as its plain document, how the stream ended, and a failed stream's error kind."""

    document: dict[str, object]
    ending: Ending
    failure: str | None


class StreamReply(NamedTuple):
    """A streamed reply read: the reply as provider_bodies reads the assembled document, how the stream ended, a failed stream's error kind, and the problems of a reply short of its terminal event."""

    reply: Reply
    ending: Ending
    failure: str | None
    problems: tuple[str, ...]


def events_of(body: str) -> list[Event]:
    """The body's events by the standard's line rules, through the anthropic SDK's decoder over a response built from the text: a final event without its blank line is none, as the standard says."""

    response = httpx2.Response(200, headers=EVENT_STREAM, text=body)

    return list(anthropic.Stream.raw_events(response))


@contextlib.contextmanager
def in_order(where: str, source: str) -> Generator[None]:
    """The accumulator's own refusal of a stream outside its order as the house's, by the event's place and kind, never the SDK's words.

    And the accumulator's warnings silenced, since pydantic's serializer warns with the value it
    could not serialize, the SDK dumping its own snapshot at every chunk.

    Raises:
        RowShapeError: the accumulator raised one of OUT_OF_ORDER.
    """

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            yield
        except OUT_OF_ORDER:
            refuse(RowShapeError(f"{source}: {where} is outside the stream's order"))


def dumped(model: openai.BaseModel | anthropic.BaseModel) -> dict[str, object]:
    """The model as the API's own mapping, the serializer's warnings off: a value of another shape inside it is the readers' to refuse by position and kind, never a printed line."""

    return model.to_dict(warnings=False)


def document_of(snapshot: Snapshot, what: str, source: str) -> dict[str, object]:
    """The accumulated message as its plain document.

    Raises:
        RowShapeError: nothing accumulated, the stream ending or failing before its opening event took.
    """

    if snapshot is None:
        raise RowShapeError(f"{source}: {what} ends before its opening event")

    return dumped(snapshot)


def error_kind(error: object, key: str, fallback: str, where: str, source: str) -> str:
    """A failed stream's error as its kind: the error's word under the key, the API's own for what went wrong, in the stop word's form; the event's own kind where the error names none; never the error's message."""

    word = typed(error, dict, f"{where}'s error", source).get(key)
    if word is None:
        return fallback

    place = f"{where}'s error {key}"

    return stop_word(typed(word, str, place, source), place, source)


def documented(data: object) -> object:
    """The chunk's data with a gateway's empty-string finish_reason read as the documented null, on each choice that is a mapping; every other shape is left as it is for the SDK's model to judge."""

    if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
        return data

    choices = [
        {**choice, FINISH_REASON: None}
        if isinstance(choice, dict) and choice.get(FINISH_REASON) == EMPTY_FINISH
        else choice
        for choice in data["choices"]
    ]

    return {**data, "choices": choices}


def chat_assembled(events: Sequence[Event], what: str, source: str) -> Assembled:
    """The chunks accumulated by the openai SDK's chat stream state into the completion.

    Complete at [DONE], failed at a data carrying an error, as the SDK's stream reads one, cut when
    the events end before either; a chunk's empty-string finish_reason is read as the documented
    null first.
    """

    state = ChatCompletionStreamState()
    snapshot: Snapshot = None
    for index, event in enumerate(events):
        where = f"{what} event {index}"
        if event.data.startswith(DONE):
            return Assembled(document_of(snapshot, what, source), "complete", None)

        data = parsed_json(event.data, where, source)
        if isinstance(data, dict) and data.get(ERROR):
            kind = error_kind(data[ERROR], TYPE, ERROR, where, source)
            return Assembled(document_of(snapshot, what, source), FAILED, kind)

        chunk = admitted(CHAT_CHUNK, documented(data), where, CHAT, source)
        with in_order(where, source):
            state.handle_chunk(chunk)
            snapshot = state.current_completion_snapshot

    return Assembled(document_of(snapshot, what, source), "cut", None)


def responses_assembled(events: Sequence[Event], what: str, source: str) -> Assembled:
    """The events accumulated by the openai SDK's Responses stream state, which hands the response back whole after a terminal event.

    Complete at response.completed or response.incomplete, failed at response.failed or an error
    event, cut when the events end before any. A terminal event before any lifecycle event, the
    stream of a response that failed before it was created, carries the response whole and ends
    the stream by itself, where the state would refuse it as out of order.

    The state keeps its partial snapshot private, so a cut or failed stream's document is the
    API's response object as the last lifecycle event carried it, its output the items the state
    handed back as done, by their index as the state keeps them; an item still in flight is not
    among them.
    """

    state = ResponseStreamState(input_tools=openai.omit, text_format=openai.omit)
    lifecycle: openai.BaseModel | None = None
    done: dict[int, dict[str, object]] = {}
    for index, event in enumerate(events):
        where = f"{what} event {index}"
        data = parsed_json(event.data, where, source)
        parsed = admitted(RESPONSE_EVENT, data, where, RESPONSES, source)
        if parsed.type == ERROR:
            document = cut_document(lifecycle, done, what, source)
            return Assembled(
                document, FAILED, error_kind(data, CODE, ERROR, where, source)
            )

        if lifecycle is None and isinstance(parsed, RESPONSE_ENDS):
            return Assembled(
                dumped(parsed.response), *response_ending(parsed, where, source)
            )

        with in_order(where, source):
            handed = state.handle_event(parsed)

        if isinstance(parsed, LIFECYCLE):
            lifecycle = parsed.response

        for built in handed:
            if built.type == ITEM_DONE:
                done[built.output_index] = dumped(built.item)
            elif isinstance(built, RESPONSE_ENDS):
                return Assembled(
                    dumped(built.response), *response_ending(built, where, source)
                )

    return Assembled(cut_document(lifecycle, done, what, source), "cut", None)


def response_ending(
    built: ResponseCompletedEvent | ResponseFailedEvent | ResponseIncompleteEvent,
    where: str,
    source: str,
) -> tuple[Ending, str | None]:
    """How a Responses stream ended at its terminal event: complete, or failed with the response's error kind, the status word standing where the response names no error."""

    if not isinstance(built, ResponseFailedEvent):
        return "complete", None

    error = built.response.error
    if error is None:
        return FAILED, FAILED

    return FAILED, error_kind(dumped(error), CODE, FAILED, where, source)


def cut_document(
    lifecycle: openai.BaseModel | None,
    done: dict[int, dict[str, object]],
    what: str,
    source: str,
) -> dict[str, object]:
    """A Responses stream's document short of its terminal event: the API's response object as the last lifecycle event carried it, its output the items handed back as done, in index order.

    Raises:
        RowShapeError: no lifecycle event came, the stream ending or failing before its opening event took.
    """

    if lifecycle is None:
        raise RowShapeError(f"{source}: {what} ends before its opening event")

    return {**dumped(lifecycle), "output": [done[index] for index in sorted(done)]}


def messages_failure(event: Event, where: str, source: str) -> str:
    """A Messages stream's error event as its kind: the error object's type, the event's own kind where the event carries no data or the error names none."""

    if not event.data:
        return ERROR

    data = typed(parsed_json(event.data, where, source), dict, where, source)

    return error_kind(data.get(ERROR), TYPE, ERROR, where, source)


def messages_assembled(events: Sequence[Event], what: str, source: str) -> Assembled:
    """The events accumulated by the anthropic SDK's accumulate_event, each call returning the message so far: complete at message_stop, failed at an error event, cut when the events end before either.

    A ping, an event with no name and one without data pass, in the order the SDK's stream reads
    them.
    """

    snapshot: Snapshot = None
    buffers: dict[int, bytes] = {}
    for index, event in enumerate(events):
        where = f"{what} event {index}"
        if event.event is None or event.event == PING:
            continue

        if event.event == ERROR:
            kind = messages_failure(event, where, source)
            return Assembled(document_of(snapshot, what, source), FAILED, kind)

        if not event.data:
            continue

        data = parsed_json(event.data, where, source)
        parsed = admitted(MESSAGE_EVENT, data, where, MESSAGES, source)
        with in_order(where, source):
            snapshot = accumulate_event(
                event=parsed, current_snapshot=snapshot, json_bufs=buffers
            )

        if parsed.type == MESSAGE_STOP:
            return Assembled(document_of(snapshot, what, source), "complete", None)

    return Assembled(document_of(snapshot, what, source), "cut", None)


def opening_of(events: Sequence[Event]) -> tuple[int, Event] | None:
    """The stream's opening event with its position, the first past any leading ping, the Messages stream's keepalive, which no other dialect names; None for a stream of pings alone."""

    return next(
        ((index, event) for index, event in enumerate(events) if event.event != PING),
        None,
    )


def stream_dialect(events: Sequence[Event], what: str, source: str) -> Dialect:
    """The stream's dialect by its opening event, a closed rule.

    A message_start opens a Messages stream, a response.* name a Responses stream, an event with no
    name whose data is a chunk object a chat stream; pings alone are a Messages stream's, read to
    its end before any opening.

    Raises:
        RowShapeError: the opening event opens none of the three.
    """

    opening = opening_of(events)
    if opening is None:
        return "anthropic_messages"

    index, first = opening
    if first.event == MESSAGE_START:
        return "anthropic_messages"

    if first.event is not None and first.event.startswith(RESPONSE_PREFIX):
        return "responses"

    if first.event is None and not first.data.startswith(DONE):
        data = parsed_json(first.data, f"{what} event {index}", source)
        if isinstance(data, dict) and data.get("object") == CHUNK:
            return "chat_completions"

    raise RowShapeError(
        f"{source}: {what} opens with an event outside the three dialects"
    )


# The assemblers by dialect, after the functions they name.
ASSEMBLERS: dict[Dialect, Callable[[Sequence[Event], str, str], Assembled]] = {
    "chat_completions": chat_assembled,
    "responses": responses_assembled,
    "anthropic_messages": messages_assembled,
}


def assembled(body: str, what: str, source: str) -> Assembled:
    """The stream assembled by the dialect its first event tells: the message as its plain document, how the stream ended, and a failed stream's error kind.

    Raises:
        RowShapeError: the body holds no event.
    """

    events = events_of(body)
    if not events:
        raise RowShapeError(f"{source}: {what} holds no event")

    return ASSEMBLERS[stream_dialect(events, what, source)](events, what, source)


def reply_of(body: str, what: str, source: str) -> StreamReply:
    """The streamed reply as the adapter reads it.

    The assembled document's reply through provider_bodies, the turn and the stop word its plain
    document gives, with how the stream ended, a failed stream's error kind and the problems of a
    reply short of its terminal event beside it.
    """

    built = assembled(body, what, source)
    if built.ending == "complete":
        reply = provider_bodies.reply_of(built.document, what, source)
        return StreamReply(reply, built.ending, built.failure, ())

    reply, problems = provider_bodies.cut_reply_of(built.document, what, source)

    return StreamReply(reply, built.ending, built.failure, problems)

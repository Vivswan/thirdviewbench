"""Gemini CLI's two logs converted to ATIF v2, one-off: the stream-json output a headless run prints, one JSON record per line, and the chat recording the CLI keeps per session, one JSON document of messages with their calls.

A helper script beside the bun workers, outside the bench's survey readers and outside verbatim,
whose harness list has no Gemini CLI. Run as
`uv run python packages/bench/scripts/gemini_cli_to_atif.py <input file or folder> <output folder>`.

The inputs and the outputs. Every file under the input folder, walked whole and sorted by path, is
an input, numbered from 1 in that order; a file given alone is input 1 under its own folder. Each
output goes under the output folder at the input's relative path with `.atif.jsonl` in place of the
input's suffix, so `runs/7/transcript.json` becomes `runs/7/transcript.atif.jsonl` and
`complete.jsonl` becomes `complete.atif.jsonl`; the folders are kept, so same-named inputs in
different folders never collide, and two inputs that would share one output end the run before any
is written. An input whose first non-blank byte is `{` and whose whole text is one JSON object with
a `messages` key is a recording; every other input is read as line records.

The lines. stdout carries one line per converted file, `<position>: <step count> steps`, then one
line `<written> written, <skipped> skipped`. stderr carries one line per skipped file, `<position>:
<kind>`: a file the reader refuses, one with a record the contract refuses, one that is no UTF-8
and one the system will not read or write are each skipped and counted, never fixed; so is a
stream with no record the reader knows, every record of an unfamiliar type or no record at all, as
`<position>: no known record in the stream`, while an unfamiliar record inside a known stream is
passed over, as the reader's rule says. No line names an input's path or name. The exit is 0 when
every file was written, 1 when any was skipped, 2 on a usage error.

The document. ATIF v2.0 (atif.harborframework.com; its "Record Envelope" section) closes the record
types as `"meta" | "event" | "session" | "trajectory" | "step" | "extension"` and allows a
trajectories document the body lines `session`, `trajectory`, `step` and `extension`; its "Record
Ordering and Self-Containment" section rules that "Line 1 MUST be a `meta` record (`document_type:
"trajectories"`)", that a `trajectory` record comes before its `step` records, and that "within each
`trajectory_id`, `step` records MUST appear in strictly contiguous ascending order". This writes the
meta record, one session record, one trajectory record with its step_count, its agent gemini-cli
with the model the recording names, start_time where the log names one and status completed where
the log ended, then one step record per turn: the user's text as a user step, the opener first; the
model's text and calls as an agent step, its content the text part and one action part per call,
its actions the calls' names and arguments; a tool's words as the output of the oldest call without
one. The session_id and the trajectory_id are the content id of the input's bytes, as the build
names a stored log. The think block is dropped, and no extensions are written. Every record goes
through its contract in thirdviewbench.contracts.atif before the document is written, the models
the survey's store writes under and the bench's reader reads under, so a value the contract
refuses, a start time with no time zone among them, skips the file by the record's line, the field
and the kind.

Recorded, not chased, by the owner's word: an explicit null toolCalls reads as no calls; Session's
repr names the model; a tool's words go to the oldest open call by order, since the reader drops
the call's id.

The reader below is the stopped survey reader's, moved whole but for one count added, the records it
knew. Each shape has one entry point over
the file's text, and both read into one Session: the turns in order, the problems left on the run
and the facts counted, which this writes nowhere, whether the run ended, when it started, the
model named and how many records it knew. The converter hands the input's position in as the source
name, so every refusal opens
with it and names the file's place and the record's line or message position with the field and its
kind, never a value, an id or a word of the log.

The stream shape. Every record carries a type and an RFC 3339 timestamp, the first line being the
user's message, so the opener is in the log. The assistant's words arrive as consecutive message
records of its role, each a chunk flagged delta, joined into one reply as written; the tool_use
records after them are that reply's calls, as the dsh reader joins a text to the calls that follow
it, and words after a call open the next reply. A tool_result is a tool turn, answering an earlier
tool_use by id or refused: its output is the turn's words, else its error rendered, as the
harness_events reader reads a tool's error for its result. An error record is the harness's own
event, counted and never read; an init record, documented and unseen, is counted; a result record
is the end, the last line of a complete log, so a log without one is cut; a record of any other
type is passed over with the problem left once, never its type's text.

The recording shape. A session document's messages are the user's, a list of text parts joined by
a newline, and gemini's, one text with its thoughts dropped as the siblings drop thinking, its
model read, and its toolCalls each carrying its own result, so a reply's tool turns follow it in
call order, one per call that carries a result. No field says the end, so the last turn's shape
decides, as the sessions worker reads the last reply's shape: an assistant turn with no call is a
report and ends the run, and a user turn, a call unanswered or a result with no reply after it
leaves the run cut. The model is the one most gemini messages name, as the ATIF reader picks a
trajectory's.

A status word, on a stream tool_result or result record and on a recording's call, is read by one
closed table: success counts nothing, error counts a fact, and any other word leaves a problem
once, never the word, so a word the CLI adds tomorrow is counted and never passed in silence.
"""

import json
import sys
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from thirdviewbench.contracts.atif import (
    SCHEMA_VERSION,
    TRAJECTORIES,
    MetaRecord,
    Record,
    SessionRecord,
    StepRecord,
    TrajectoryRecord,
)
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.data.build.folder.hashes import session_id_of
from thirdviewbench.data.survey.sources.formats.atif import problems_at
from thirdviewbench.data.survey.sources.records import (
    Call,
    RowShapeError,
    Turn,
    nonempty,
    rendered,
    text_of,
    typed,
)
from thirdviewbench.readers.json_line import JsonLineError, every_line_of, loaded_json
from thirdviewbench.readers.refused import why
from thirdviewbench.readers.strict_yaml import validated

# A record of the document, or a part of one, as built: the mapping its contract reads before it is written.
type Body = dict[str, object]

# The document written: the harness its trajectory's agent names, and the suffix every output takes in place of the input's; its schema version and document type are the contract's.
HARNESS = "gemini-cli"
SUFFIX = ".atif.jsonl"

# The place a refusal names after the input's position: the file, then its line, its message or its turn.
FILE = "file"

# The trajectory's status where the log ended; unwritten otherwise, so a reader derives it from the last step.
COMPLETED = "completed"

# The command's exits: every input written, one or more skipped, a usage error.
ALL_WRITTEN = 0
SOME_SKIPPED = 1
USAGE = 2
USAGE_LINE = "usage: gemini_cli_to_atif.py <input file or folder> <output folder>"

type Event = dict[str, object]

# The fields every stream record carries, and the ones a message, a tool_use and a tool_result carry beside them.
TYPE = "type"
TIMESTAMP = "timestamp"
ROLE = "role"
CONTENT = "content"
DELTA = "delta"
TOOL_NAME = "tool_name"
TOOL_ID = "tool_id"
PARAMETERS = "parameters"
STATUS = "status"
OUTPUT = "output"
ERROR = "error"

# The stream's record types the reader turns or ends a run by.
MESSAGE = "message"
TOOL_USE = "tool_use"
TOOL_RESULT = "tool_result"
RESULT = "result"

# The stream's record types counted as facts and never read: the harness's own error event, and the init event the CLI documents.
COUNTED_TYPES = {"error": "harness error event", "init": "init event"}

# Every record type the reader knows: the four it turns or ends a run by and the two it counts; a record of any other type is passed over, UNREAD_TYPE left once.
KNOWN_TYPES = frozenset({MESSAGE, TOOL_USE, TOOL_RESULT, RESULT, *COUNTED_TYPES})

# The recording document's fields the reader takes, and a message's and a call's beside them.
START_TIME = "startTime"
MESSAGES = "messages"
TEXT = "text"
MODEL = "model"
TOOL_CALLS = "toolCalls"
NAME = "name"
ARGS = "args"
CALL_RESULT = "result"

# The roles a stream message carries and the types a recording message takes, in the order a refusal names them.
STREAM_ROLES = ("user", "assistant")
RECORDING_TYPES = ("user", "gemini")

# The roles the turns take: the human's, the model's, and a tool's result's.
USER = "user"
ASSISTANT = "assistant"
TOOL = "tool"

# The two status words both shapes write: the table a word is read by, success counting nothing and error a fact.
SUCCESS = "success"
FAILED = "error"

# The facts counted on a run: a tool's result with the error status, in either shape, and the stream's result record with it.
TOOL_ERROR = "tool result status error"
RESULT_ERROR = "result status error"

# The problems left once on a kept run: a stream record of a type outside the tables, and a status word outside the two.
UNREAD_TYPE = "a record of a type the reader does not read"
UNREAD_STATUS = "a status word the reader does not read"


@dataclass(frozen=True)
class Session:
    """A log read: what either entry point hands an adapter, read by attribute and never unpacked."""

    # The turns in order, each a role, the words and the calls, a tool's result under the tool role.
    turns: list[Turn]

    # The problems left on the run, each once: UNREAD_TYPE, UNREAD_STATUS.
    problems: tuple[str, ...]

    # The facts counted on the run by name: COUNTED_TYPES's two, TOOL_ERROR and RESULT_ERROR.
    facts: dict[str, int]

    # Whether the run ended: the stream's last record a result, the recording's last turn a report.
    ended: bool

    # When the run started: the stream's first record's instant, the recording's startTime; None where the log names none.
    started: datetime | None

    # The model the recording's gemini messages name most; None in the stream, which names none, or where no message names one.
    model: str | None

    # The records the reader knew: the stream's records of a type in KNOWN_TYPES, whatever each made, and the recording's messages.
    known: int


@dataclass
class Tally:
    """What a read counts beside its turns: the facts by name with their counts, the problems, each once in the order first met, and the records of a known type, whatever each made."""

    facts: Counter[str] = field(default_factory=Counter)
    problems: list[str] = field(default_factory=list)
    known: int = 0

    def problem(self, name: str) -> None:
        """The problem left on the run, once."""

        if name not in self.problems:
            self.problems.append(name)

    def status(self, word: str, on_error: str) -> None:
        """A status word read by the table: success counts nothing, error the fact `on_error`, any other word leaves UNREAD_STATUS and never the word."""

        if word == FAILED:
            self.facts[on_error] += 1
        elif word != SUCCESS:
            self.problem(UNREAD_STATUS)


@dataclass
class Reply:
    """The assistant's reply open in the stream: its words so far, None before the first chunk, and the calls after them."""

    words: str | None = None
    calls: list[Call] = field(default_factory=list)


def field_of(record: Event, key: str, what: str, source: str) -> object:
    """The record's value under the key, a null included: a key the shape always writes, absent, is refused by the record's place.

    Raises:
        RowShapeError: the record has no such key.
    """

    if key not in record:
        raise RowShapeError(f"{source}: {what} has no {key}")

    return record[key]


def instant_of(value: object, what: str, source: str) -> datetime:
    """The value as the instant its RFC 3339 text names, through datetime.fromisoformat.

    Raises:
        RowShapeError: the value is no text, or text that names no instant, by the place and the kind.
    """

    text = typed(value, str, what, source)
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise RowShapeError(f"{source}: {what} is no RFC 3339 instant") from None


def document_of(text: str, source: str, where: str) -> object:
    """The text's one JSON document through the shared line reader, so a repeated key, a lone surrogate or a number JSON cannot write back is refused with it.

    Raises:
        RowShapeError: the text is not JSON, by the file's place alone.
    """

    try:
        return loaded_json(text)
    except JsonLineError:
        raise RowShapeError(f"{source}: {where} is not JSON") from None


def result_text(value: object, what: str, source: str) -> str:
    """A tool's result as the turn's words: a text as itself, a mapping rendered as key=value pairs, as the Nebius reader renders a structured output.

    Raises:
        RowShapeError: the value is neither text nor a mapping, by the place and the kind.
    """

    result = typed(value, (str, dict), what, source)
    if isinstance(result, str):
        return result

    return rendered(result)


def assistant_turn(words: str | None, calls: Sequence[Call]) -> list[Turn]:
    """The assistant's turn as a one-item list, or none when no words and no call are open."""

    if words is None and not calls:
        return []

    return [(ASSISTANT, words or "", list(calls))]


def closed(reply: Reply) -> list[Turn]:
    """The open reply as its assistant turn, the reply emptied for the next."""

    turns = assistant_turn(reply.words, reply.calls)
    reply.words, reply.calls = None, []

    return turns


def stream_events(text: str, source: str, where: str) -> list[Event]:
    """The stream's records, one per line, each a mapping with a text type and an RFC 3339 timestamp.

    Args:
        text: the log, whole.
        source: the source's name, for a refusal.
        where: the file the log came from, for a refusal.

    Returns:
        The records in line order, so a record's position is its line's.

    Raises:
        RowShapeError: a line is not JSON, a blank one included, is no mapping, lacks its type or its timestamp, or holds either outside its shape, named by the line's position.
    """

    events = []
    for number, line in every_line_of(text.encode("utf-8")):
        what = f"{where} line {number}"
        try:
            parsed = loaded_json(line)
        except JsonLineError:
            raise RowShapeError(f"{source}: {what} is not JSON") from None

        event = typed(parsed, dict, what, source)
        typed(field_of(event, TYPE, what, source), str, f"{what} {TYPE}", source)
        instant_of(
            field_of(event, TIMESTAMP, what, source), f"{what} {TIMESTAMP}", source
        )
        events.append(event)

    return events


def message_turns(event: Event, reply: Reply, what: str, source: str) -> list[Turn]:
    """A stream message's turns: the user's words close the open reply and make the human's turn; the assistant's join the open reply, or open the next one when calls are already on it.

    Raises:
        RowShapeError: the message lacks its role or its content, the role is outside STREAM_ROLES, the content is no text, or a delta carried is no boolean, by the line's position and never the role's text.
    """

    role = field_of(event, ROLE, what, source)
    if role not in STREAM_ROLES:
        raise RowShapeError(
            f"{source}: {what}: {ROLE} is none of {', '.join(STREAM_ROLES)}"
        )

    content = typed(
        field_of(event, CONTENT, what, source), str, f"{what} {CONTENT}", source
    )
    if DELTA in event:
        typed(event[DELTA], bool, f"{what} {DELTA}", source)

    if role == USER:
        return [*closed(reply), (USER, content, [])]

    if reply.calls:
        turns = closed(reply)
        reply.words = content
        return turns

    reply.words = (reply.words or "") + content

    return []


def stream_call(event: Event, what: str, source: str) -> tuple[str, Call]:
    """A tool_use record as the call's id, which its result answers by, and the call: the tool's name and its parameters as the log wrote them.

    Raises:
        RowShapeError: the record lacks its tool_name, tool_id or parameters, a name or an id is no text or blank, or the parameters are no mapping, by the line's position.
    """

    name = nonempty(
        field_of(event, TOOL_NAME, what, source), f"{what} {TOOL_NAME}", source
    ).strip()
    identity = nonempty(
        field_of(event, TOOL_ID, what, source), f"{what} {TOOL_ID}", source
    )
    arguments = typed(
        field_of(event, PARAMETERS, what, source), dict, f"{what} {PARAMETERS}", source
    )

    return identity, (name, arguments)


def stream_status(event: Event, what: str, source: str) -> str:
    """The status word of a tool_result or a result record, as text.

    Raises:
        RowShapeError: the record lacks its status, or holds one that is no text.
    """

    return typed(field_of(event, STATUS, what, source), str, f"{what} {STATUS}", source)


def stream_result_text(event: Event, what: str, source: str) -> str:
    """A tool_result's words: its output, else its error rendered, else nothing.

    Raises:
        RowShapeError: an output carried is no text, or an error carried is no mapping.
    """

    if OUTPUT in event:
        return typed(event[OUTPUT], str, f"{what} {OUTPUT}", source)

    if ERROR in event:
        return rendered(typed(event[ERROR], dict, f"{what} {ERROR}", source))

    return ""


def result_turn(
    event: Event, called: set[str], tally: Tally, what: str, source: str
) -> Turn:
    """A tool_result record as the tool's turn, its status counted by the table.

    Args:
        event: the record.
        called: the ids of the tool_use records before it.
        tally: where its status counts.
        what: the record's place, for a refusal.
        source: the source's name, for a refusal.

    Raises:
        RowShapeError: the record lacks its tool_id, holds one that is no text or blank, or answers no tool_use before it, by the line's position and never the id; or its status, output or error is outside its shape.
    """

    identity = nonempty(
        field_of(event, TOOL_ID, what, source), f"{what} {TOOL_ID}", source
    )
    if identity not in called:
        raise RowShapeError(
            f"{source}: {what}: {TOOL_RESULT} answers no earlier {TOOL_USE}"
        )

    tally.status(stream_status(event, what, source), TOOL_ERROR)

    return TOOL, stream_result_text(event, what, source), []


def stream_turns(
    events: Sequence[Event], source: str, where: str
) -> tuple[list[Turn], Tally]:
    """The stream's turns in order and what the records count beside them.

    Args:
        events: the records, as stream_events lists them.
        source: the source's name, for a refusal.
        where: the file the records came from, for a refusal.

    Returns:
        The turns, and the tally of the facts, the problems and the records of a known type.

    Raises:
        RowShapeError: a message, a tool_use, a tool_result or a result record is outside its shape, by the line's position.
    """

    turns: list[Turn] = []
    tally = Tally()
    reply = Reply()
    called: set[str] = set()
    for number, event in enumerate(events, 1):
        what = f"{where} line {number}"
        kind = event[TYPE]
        if kind not in KNOWN_TYPES:
            tally.problem(UNREAD_TYPE)
            continue

        tally.known += 1
        if kind == MESSAGE:
            turns.extend(message_turns(event, reply, what, source))
        elif kind == TOOL_USE:
            identity, call = stream_call(event, what, source)
            called.add(identity)
            reply.calls.append(call)
        elif kind == TOOL_RESULT:
            turns.extend(closed(reply))
            turns.append(result_turn(event, called, tally, what, source))
        elif kind == RESULT:
            tally.status(stream_status(event, what, source), RESULT_ERROR)
        else:
            tally.facts[COUNTED_TYPES[kind]] += 1

    turns.extend(closed(reply))

    return turns, tally


def parts_text(content: object, what: str, source: str) -> str:
    """A user message's content as one text: its parts' texts joined by a newline, a part without text, an image, reading as empty.

    Raises:
        RowShapeError: the content is no list, a part is no mapping, or a part's text is neither text nor null, by the part's position.
    """

    parts = typed(content, list, f"{what} {CONTENT}", source)
    texts = [
        text_of(
            typed(part, dict, f"{what} {CONTENT} part {index}", source).get(TEXT),
            f"{what} {CONTENT} part {index} {TEXT}",
            source,
        )
        for index, part in enumerate(parts, 1)
    ]

    return "\n".join(texts)


def recording_call(call: Event, what: str, source: str) -> Call:
    """A recording's tool call as the tool's name and its args as the log wrote them.

    Raises:
        RowShapeError: the call lacks its name or its args, the name is no text or blank, or the args are no mapping, by the call's position.
    """

    name = nonempty(
        field_of(call, NAME, what, source), f"{what} {NAME}", source
    ).strip()
    arguments = typed(
        field_of(call, ARGS, what, source), dict, f"{what} {ARGS}", source
    )

    return name, arguments


def model_of(message: Event, what: str, source: str) -> str | None:
    """The model a gemini message names, None where it names none or a blank.

    Raises:
        RowShapeError: a model carried is no text.
    """

    if MODEL not in message:
        return None

    name = typed(message[MODEL], str, f"{what} {MODEL}", source).strip()

    return name or None


def gemini_turns(message: Event, tally: Tally, what: str, source: str) -> list[Turn]:
    """A gemini message's turns: the assistant's text with every call, then one tool turn per call that carries a result, in call order, each call's status counted by the table.

    Raises:
        RowShapeError: the message lacks its content or holds one that is no text, its toolCalls are no list, a call is no mapping or outside its shape, or a call's status is no text, by the message's and the call's position.
    """

    content = typed(
        field_of(message, CONTENT, what, source), str, f"{what} {CONTENT}", source
    )
    raw_calls = message.get(TOOL_CALLS)
    if raw_calls is None:
        raw_calls = []

    calls: list[Call] = []
    results: list[Turn] = []
    for index, raw in enumerate(
        typed(raw_calls, list, f"{what} {TOOL_CALLS}", source), 1
    ):
        place = f"{what} tool call {index}"
        call = typed(raw, dict, place, source)
        calls.append(recording_call(call, place, source))
        if STATUS in call:
            tally.status(
                typed(call[STATUS], str, f"{place} {STATUS}", source), TOOL_ERROR
            )
        if CALL_RESULT in call:
            words = result_text(call[CALL_RESULT], f"{place} {CALL_RESULT}", source)
            results.append((TOOL, words, []))

    return [(ASSISTANT, content, calls), *results]


def recording_turns(
    messages: Sequence[object], source: str, where: str
) -> tuple[list[Turn], Tally, Counter[str]]:
    """The recording's turns in order, what its calls count, and how often each model is named.

    Args:
        messages: the document's messages.
        source: the source's name, for a refusal.
        where: the file the document came from, for a refusal.

    Returns:
        The turns, the tally of the facts and the problems, and the models by the gemini messages naming each.

    Raises:
        RowShapeError: a message is no mapping, lacks its type, names one outside RECORDING_TYPES, or is outside its type's shape, by the message's position and never the type's text.
    """

    turns: list[Turn] = []
    tally = Tally()
    models: Counter[str] = Counter()
    for number, raw in enumerate(messages, 1):
        what = f"{where} message {number}"
        message = typed(raw, dict, what, source)
        kind = field_of(message, TYPE, what, source)
        if kind not in RECORDING_TYPES:
            raise RowShapeError(
                f"{source}: {what}: {TYPE} is none of {', '.join(RECORDING_TYPES)}"
            )

        if kind == USER:
            content = field_of(message, CONTENT, what, source)
            turns.append((USER, parts_text(content, what, source), []))
            continue

        turns.extend(gemini_turns(message, tally, what, source))
        model = model_of(message, what, source)
        if model is not None:
            models[model] += 1

    return turns, tally, models


def stream_session(text: str, source: str, where: str) -> Session:
    """The stream-json log read whole: its turns, the facts and problems its records leave, the end by its last record and the start by its first.

    Args:
        text: the log, whole.
        source: the source's name, for a refusal.
        where: the file the log came from, for a refusal.

    Returns:
        The Session, ended when the last record is a result, started at the first record's instant, the model None.

    Raises:
        RowShapeError: a record is outside the shape, by the line's position, the field and the kind.
    """

    events = stream_events(text, source, where)
    turns, tally = stream_turns(events, source, where)
    started = None
    if events:
        started = instant_of(
            events[0][TIMESTAMP], f"{where} line 1 {TIMESTAMP}", source
        )
    ended = bool(events) and events[-1][TYPE] == RESULT

    return Session(
        turns,
        tuple(tally.problems),
        dict(tally.facts),
        ended,
        started,
        None,
        tally.known,
    )


def recording_session(text: str, source: str, where: str) -> Session:
    """The chat recording read whole: its turns, the facts and problems its calls leave, the end by the last turn's shape, the start by startTime and the model named most.

    Args:
        text: the document, whole.
        source: the source's name, for a refusal.
        where: the file the document came from, for a refusal.

    Returns:
        The Session, ended when the last turn is the assistant's with no call, started at startTime where the document carries one, the model the one most gemini messages name.

    Raises:
        RowShapeError: the text is not JSON or no mapping, lacks its messages or holds them as no list, a startTime carried names no instant, or a message is outside the shape, by the message's position, the field and the kind.
    """

    document = typed(document_of(text, source, where), dict, where, source)
    messages = typed(
        field_of(document, MESSAGES, where, source), list, f"{where} {MESSAGES}", source
    )
    started = None
    if START_TIME in document:
        started = instant_of(document[START_TIME], f"{where} {START_TIME}", source)

    turns, tally, models = recording_turns(messages, source, where)
    ended = bool(turns) and turns[-1][0] == ASSISTANT and not turns[-1][2]
    model = models.most_common(1)[0][0] if models else None

    return Session(
        turns,
        tuple(tally.problems),
        dict(tally.facts),
        ended,
        started,
        model,
        len(messages),
    )


def decoded(data: bytes, source: str) -> str:
    """The input's bytes as its text.

    Raises:
        RowShapeError: the bytes are no UTF-8, by the file's place.
    """

    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise RowShapeError(f"{source}: {FILE} is no UTF-8") from None


def is_recording(text: str) -> bool:
    """Whether the text is a chat recording: its first non-blank byte is `{` and the whole text is one JSON object with a messages key; anything else is read as line records."""

    if not text.lstrip().startswith("{"):
        return False

    try:
        document = loaded_json(text)
    except JsonLineError:
        return False

    return isinstance(document, dict) and MESSAGES in document


def session_of(text: str, source: str) -> Session:
    """The input read by its shape: a recording, else line records, of which one at least is a record the reader knows.

    Raises:
        RowShapeError: the text is outside its shape, by the place and the kind, or the reader knew no record of the stream: every record of an unfamiliar type, or none at all, whatever the known records would have made.
    """

    if is_recording(text):
        return recording_session(text, source, FILE)

    session = stream_session(text, source, FILE)
    if session.known == 0:
        raise RowShapeError(f"{source}: no known record in the stream")

    return session


def text_part(text: str) -> Body:
    """A text content part, in a step's content or an action's output."""

    return {"type": "text", "text": text}


def agent_step(
    number: int, words: str, calls: Sequence[Call]
) -> tuple[Body, list[Body]]:
    """The assistant's turn as an agent step: a text part where it has words, then one action part per call, each action carrying the call's name and arguments under an id of the step's number and the call's.

    Returns:
        The step, and its actions in call order, each still without its output.
    """

    actions: list[Body] = [
        {"action_id": f"{number}-{index}", "name": name, "arguments": arguments}
        for index, (name, arguments) in enumerate(calls, 1)
    ]
    content = [text_part(words)] if words else []
    content.extend(
        {"type": "action", "action_id": action["action_id"]} for action in actions
    )

    step: Body = {"step_id": number, "source": "agent"}
    if content:
        step["content"] = content
    if actions:
        step["actions"] = actions

    return step, actions


def steps_of(turns: Sequence[Turn], source: str) -> list[Body]:
    """The turns as steps: a user turn a user step, an assistant turn an agent step, and a tool turn the output of the oldest call without one.

    Raises:
        RowShapeError: a tool turn stands with no call open before it, by the turn's position.
    """

    steps: list[Body] = []
    open_actions: deque[Body] = deque()
    for position, (role, words, calls) in enumerate(turns, 1):
        if role == TOOL:
            if not open_actions:
                raise RowShapeError(
                    f"{source}: {FILE} turn {position}: a tool result answers no open call"
                )
            open_actions.popleft()["output"] = [text_part(words)]
            continue

        number = len(steps) + 1
        if role == USER:
            steps.append(
                {"step_id": number, "source": USER, "content": [text_part(words)]}
            )
            continue

        step, actions = agent_step(number, words, calls)
        steps.append(step)
        open_actions.extend(actions)

    return steps


def agent_of(model: str | None) -> Body:
    """The trajectory's agent: the harness, with the model where the log names one."""

    agent: Body = {"name": HARNESS}
    if model is not None:
        agent["model"] = {"name": model}

    return agent


def trajectory_of(session: Session, steps: Sequence[Body]) -> Body:
    """The trajectory record's body: the agent, the start where the log names one, the status where it ended, and the step count."""

    trajectory: Body = {"agent": agent_of(session.model)}
    if session.started is not None:
        trajectory["start_time"] = session.started.isoformat()
    if session.ended:
        trajectory["status"] = COMPLETED
    trajectory["step_count"] = len(steps)

    return trajectory


def contracted[Line: BaseModel](
    body: Body, model: type[Line], number: int, source: str
) -> Line:
    """The record under its contract, as the bench's reader takes a line of the format.

    Args:
        body: the record as built.
        model: the contract of the record's type.
        number: the record's line in the document, for a refusal.
        source: the source's name, for a refusal.

    Raises:
        RowShapeError: the contract refuses the record, by the record's line, the field and the kind, never a value: a log's value outside the spec's form, a start time with no time zone among them, or a defect of this writer.
    """

    try:
        return validated(body, model)
    except RefusalError as error:
        raise RowShapeError(
            problems_at(f"{FILE} record {number}", source, error)
        ) from error


def records_of(
    session: Session, steps: Sequence[Body], identity: str, source: str
) -> list[Record]:
    """The document's records in the spec's order, each under its contract: meta, the session, the trajectory, then its steps, the session and the trajectory both under the content id.

    Raises:
        RowShapeError: a record the contract refuses, by its line, the field and the kind.
    """

    meta = {"schema_version": SCHEMA_VERSION, "document_type": TRAJECTORIES}
    trajectory = trajectory_of(session, steps)
    records: list[Record] = [
        contracted({"type": "meta", "meta": meta}, MetaRecord, 1, source),
        contracted(
            {"type": "session", "session_id": identity, "session": {}},
            SessionRecord,
            2,
            source,
        ),
        contracted(
            {
                "type": "trajectory",
                "session_id": identity,
                "trajectory_id": identity,
                "trajectory": trajectory,
            },
            TrajectoryRecord,
            3,
            source,
        ),
    ]
    for step in steps:
        records.append(
            contracted(
                {
                    "type": "step",
                    "session_id": identity,
                    "trajectory_id": identity,
                    "step": step,
                },
                StepRecord,
                len(records) + 1,
                source,
            )
        )

    return records


def converted(position: int, path: Path, out: Path) -> int:
    """One input read, converted and written at `out`: its step count.

    Raises:
        RowShapeError: the input is no UTF-8, outside either shape, or holds a value its record's contract refuses, by the position and the kind.
        OSError: the system refuses the read or the write.
    """

    source = str(position)
    data = path.read_bytes()
    session = session_of(decoded(data, source), source)
    steps = steps_of(session.turns, source)
    records = records_of(session, steps, session_id_of(data), source)
    lines = (
        json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n"
        for record in records
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(lines), encoding="utf-8")

    return len(steps)


def skipped_line(position: int, error: RowShapeError | OSError) -> str:
    """The stderr line of a skipped input: the reader's refusal, which opens with the position it was handed as the source name, or the position and the OS error's errno words after the file's place, never the path the error names."""

    if isinstance(error, OSError):
        return f"{position}: {FILE} {why(error)}"

    return str(error)


def inputs_of(given: Path) -> tuple[Path, list[Path]] | None:
    """The folder the outputs' relative paths are taken from, and the inputs in position order: every file under a folder, walked whole and sorted by path, or the one file given under its own folder; None for a path that is neither."""

    if given.is_file():
        return given.parent, [given]

    if given.is_dir():
        return given, sorted(path for path in given.rglob("*") if path.is_file())

    return None


def main(argv: Sequence[str]) -> int:
    """The command over its two arguments: the exit code, after the lines."""

    if len(argv) != 2:
        print(USAGE_LINE, file=sys.stderr)
        return USAGE

    listed = inputs_of(Path(argv[0]))
    if listed is None:
        print(
            f"{USAGE_LINE}: the input is neither a file nor a folder", file=sys.stderr
        )
        return USAGE

    root, inputs = listed
    outputs = [
        Path(argv[1]) / path.relative_to(root).with_suffix(SUFFIX) for path in inputs
    ]
    for position, out in enumerate(outputs, 1):
        first = outputs.index(out) + 1
        if first != position:
            print(f"inputs {first} and {position} share one output", file=sys.stderr)
            return USAGE

    written = skipped = 0
    for position, (path, out) in enumerate(zip(inputs, outputs, strict=True), 1):
        try:
            count = converted(position, path, out)
        except (RowShapeError, OSError) as error:
            print(skipped_line(position, error), file=sys.stderr)
            skipped += 1
            continue

        print(f"{position}: {count} steps")
        written += 1

    print(f"{written} written, {skipped} skipped")

    return SOME_SKIPPED if skipped else ALL_WRITTEN


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""The `codex exec --json` event stream, one JSON object per line, read into the survey's turns through the sessions worker, each finished item framed as the session row the Claude Code reader takes.

A codex stream so reads under the house's one rule set, with every refusal by the line's position
and a kind. The stream is the thread's events, each `{type, ...}`: thread.started, turn.started,
turn.completed and turn.failed around the turns, and for each item of a turn item.started,
item.updated while it is being written, and item.completed, the finished item, `{type:
"item.completed", item: {id, type, ...}}`. The thread's own error event, `{type: "error", message}`,
stands among them. The thread and turn events may be absent and a stream may open on an
item.completed: the reader asks nothing of the order. The finished item alone is read, its start
and its deltas passed over, so an item the stream was cut inside leaves no turn. The item's type
says what it is, ITEM_TYPES and ITEM_CALLS the table:

    agent_message      an assistant row of one text block; a null text is the worker's, a block without words
    command_execution  an assistant row of one tool_use block named command_execution, its input the item's command
    web_search         the same, named web_search, its input the item's query
    file_change        the same, named file_change, its input the item's changes
    tool_call          a tool_use block named by the item's tool with no input: the harness's item of a name alone
    mcp_tool_call      a tool_use block named by the item's tool, its input the item's arguments: a call served over MCP
    reasoning          no row: the house's turn kinds hold none for it, as a thinking block is dropped
    todo_list          no row: the agent's own checklist, neither a message nor a call
    error              no row, and the fact ERROR_ITEM counted on the run; the message is never read

A command's aggregated output, its exit code and its status, and an MCP call's server, result,
error and status, are no turn: the stream carries them inside the call's own item, never as a
result of its own, and none of them is read, the session record holding a call's name and input
alone; a file change's status and a todo list's items are not read either. An item of a type outside the table is no row
and the problem UNREAD_ITEM on a kept run, never a refusal and never the type's own text, so a type
the harness writes tomorrow is counted where it stands. The thread's error event is the fact
ERROR_EVENT and a failed turn the fact TURN_FAILED, neither message read: an error the harness
reported is a fact of the run, not a problem that holds it.

The sessions worker reads the rows by its own rules: calls between two texts gather into one calls
turn, and the run ends as the worker reads its last reply, a final report its shape alone decides,
the stream carrying no stop reason. The stream holds no user message: an adapter declares where its
opener comes from. The stream reader refuses by the line's position and the kind: a line that is no
JSON or no mapping, one without a type or with one outside the event types, an item.completed
without its item or with one that is no mapping, an item without a type or with one that is no
text, an item without the field its type carries (a call's fields, a message's or a reasoning's
text, a checklist's items, an error's message), and a message text that is neither text nor null,
held to the worker's own shape for the text block before any row goes to it, by the line, the item
and the field, never by its value. The framing of one item, item_framed, which an adapter with its
own event envelope imports, refuses the fields it reads alone, a call's and a message's text, and
holds no field to a shape: what it carries, the worker judges by the entry, the adapter's own
refusal, so an adapter's lines stand as its worker path writes them.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.data.survey.sources.formats import claude_code
from thirdviewbench.data.survey.sources.records import (
    Row,
    RowShapeError,
    nonempty,
    typed,
)
from thirdviewbench.readers.json_line import JsonLineError, every_line_of, loaded_json

# The event types the stream writes, in the order a refusal names them: the finished item, read; the thread's error event and a failed turn, each a fact; the thread's and the turn's own lines passed over, an item's start and its delta among them.
ITEM_COMPLETED = "item.completed"
ERROR = "error"
TURN_FAILED_EVENT = "turn.failed"
PASSED = (
    "thread.started",
    "turn.started",
    "turn.completed",
    "item.started",
    "item.updated",
)
EVENT_TYPES = (ITEM_COMPLETED, ERROR, TURN_FAILED_EVENT, *PASSED)

# An event's parts: its item, and the key under which the event and the item alike say what they are.
ITEM = "item"
TYPE = "type"

# The item types that are no call: the model's words, under text; its reasoning and its checklist, no turn of the house's kinds; an error of the harness, a fact of the run.
AGENT_MESSAGE = "agent_message"
REASONING = "reasoning"
TODO_LIST = "todo_list"
TEXT = "text"

# The field each item that frames into no row carries, which the stream reader requires as it requires a call's fields, though nothing reads it: a reasoning's text, a checklist's items, an error's message.
ITEMS = "items"
MESSAGE = "message"
UNFRAMED_FIELDS = {REASONING: TEXT, TODO_LIST: ITEMS, ERROR: MESSAGE}

# The role every framed row takes: the stream holds the model's own items alone.
ASSISTANT = "assistant"

# The facts counted on a run, one per event: an error item, a non-fatal error the harness reported inside the turn; an error event, the thread's own; and a turn the harness failed. No message is read.
ERROR_ITEM = "error item"
ERROR_EVENT = "error event"
TURN_FAILED = "turn failed"

# The problem recorded on a kept run with an item of a type outside ITEM_TYPES, the kind alone and never the type's text.
UNREAD_ITEM = "item of a type the reader does not read"


@dataclass(frozen=True)
class Framed:
    """What one event frames into: its session rows, the problems it leaves on the run, and the facts it counts, one each."""

    rows: tuple[Row, ...] = ()
    problems: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()


@dataclass(frozen=True)
class ItemCall:
    """How an item of one call type is a call: the item field naming the tool, None for the type itself, and the item fields its input is made of, none where the item carries the name alone."""

    named_by: str | None
    arguments: tuple[str, ...]


# The call item types: a command, a search and a patch named by the type with the item's call field as input, a tool call by its tool alone, an MCP call by its tool with its arguments; ITEM_TYPES is every type read, in a refusal's order.
ITEM_CALLS = {
    "command_execution": ItemCall(None, ("command",)),
    "web_search": ItemCall(None, ("query",)),
    "file_change": ItemCall(None, ("changes",)),
    "tool_call": ItemCall("tool", ()),
    "mcp_tool_call": ItemCall("tool", ("arguments",)),
}
ITEM_TYPES = (AGENT_MESSAGE, REASONING, *ITEM_CALLS, TODO_LIST, ERROR)


def line_place(row: int | None, number: int) -> str:
    """Where a refusal says a line of the stream is: the row where the caller counts one, then the line by its 1-based number; the line alone where the caller counts no row and its own place is the row's."""

    return f"line {number}" if row is None else f"row {row} line {number}"


def field_of(item: Row, key: str, what: str, source: str) -> object:
    """The item's value under the key, a null included: the harness's own word, which the worker or the call's input then carries.

    Raises:
        RowShapeError: the item lacks the key, by the item's place and the key.
    """

    if key not in item:
        raise RowShapeError(f"{source}: {what} has no {key}")

    return item[key]


def call_block(item: Row, kind: str, what: str, source: str) -> Row:
    """The tool_use block of a call item: named by the field ITEM_CALLS says or by the type, its input the item's call fields, none for an item of the name alone.

    Raises:
        RowShapeError: the item lacks a field its type carries, or its naming field is no text or blank, by the item's place and the field.
    """

    call = ITEM_CALLS[kind]
    name = kind
    if call.named_by is not None:
        name = nonempty(
            field_of(item, call.named_by, what, source),
            f"{what} {call.named_by}",
            source,
        )

    block: Row = {"type": "tool_use", "name": name}
    if call.arguments:
        block["input"] = {
            key: field_of(item, key, what, source) for key in call.arguments
        }

    return block


def text_block(item: Row, what: str, source: str) -> Row:
    """The text block of an agent_message: the item's text, which the worker reads as the reply's words, or null, a block without words, carried as the item holds it.

    Raises:
        RowShapeError: the item has no text, by the item's place and the field.
    """

    return {"type": TEXT, TEXT: field_of(item, TEXT, what, source)}


def assistant_row(block: Row) -> Row:
    """One session row as the Claude Code reader takes it: an assistant row of the one block under message.content."""

    return {"type": ASSISTANT, "message": {"role": ASSISTANT, "content": [block]}}


def item_framed(item: Row, kind: str, what: str, source: str) -> Framed:
    """One finished item framed by its type: an agent_message a row of one text block, a call item a row of one tool_use block, reasoning and todo_list no row, an error item the fact ERROR_ITEM, a type outside ITEM_TYPES the problem UNREAD_ITEM.

    Args:
        item: the finished item, a mapping.
        kind: the item's type.
        what: the item's place, for a refusal.
        source: the source's name, for a refusal.

    Raises:
        RowShapeError: the item lacks a field the framing reads, a call's or a message's text, or its naming field is no text or blank, by the item's place and the field. No field is held to a shape here.
    """

    if kind not in ITEM_TYPES:
        return Framed(problems=(UNREAD_ITEM,))

    if kind in (REASONING, TODO_LIST):
        return Framed()

    if kind == ERROR:
        return Framed(facts=(ERROR_ITEM,))

    if kind == AGENT_MESSAGE:
        return Framed(rows=(assistant_row(text_block(item, what, source)),))

    return Framed(rows=(assistant_row(call_block(item, kind, what, source)),))


def shaped_item(item: Row, kind: str, what: str, source: str) -> None:
    """The stream reader's hold on a finished item before the framing: an unframed item's field required as a call's are, and a message's text held to the worker's shape, text or null, so the worker's refusal by the entry is the line's here.

    An adapter with its own event envelope frames through item_framed alone, and its worker path
    refuses a text of another kind by the entry, as it did before the framing moved here.

    Raises:
        RowShapeError: the item lacks the field its type carries, or its text is neither text nor null, by the line, the item and the field.
    """

    if kind in UNFRAMED_FIELDS:
        field_of(item, UNFRAMED_FIELDS[kind], what, source)

    if kind == AGENT_MESSAGE:
        claude_code.shaped_fields(item, claude_code.BLOCK_FIELDS[TEXT], what, source)


def event_of(line: bytes, what: str, source: str) -> tuple[Row, object]:
    """The line's event as a mapping with its type, one of EVENT_TYPES.

    Raises:
        RowShapeError: the line is no JSON or no mapping, or names a type outside the event types, by the line's place and the kind, never by the type's text.
    """

    try:
        parsed = loaded_json(line)
    except JsonLineError:
        refuse(RowShapeError(f"{source}: {what} is not JSON"))

    event = typed(parsed, dict, what, source)
    kind = event.get(TYPE)
    if kind not in EVENT_TYPES:
        raise RowShapeError(
            f"{source}: {what}: {TYPE} is none of {', '.join(EVENT_TYPES)}"
        )

    return event, kind


def event_framed(event: Row, kind: object, what: str, source: str) -> Framed:
    """One event framed: a finished item by its type through shaped_item and item_framed, the thread's error event the fact ERROR_EVENT, a failed turn the fact TURN_FAILED, and the thread's, the turn's and an unfinished item's own lines nothing.

    Raises:
        RowShapeError: an item.completed has no item or one that is no mapping, its item has no type or one that is no text, lacks the field its type carries, or has a message text that is neither text nor null, each by the line's place and the kind.
    """

    if kind == ERROR:
        return Framed(facts=(ERROR_EVENT,))

    if kind == TURN_FAILED_EVENT:
        return Framed(facts=(TURN_FAILED,))

    if kind != ITEM_COMPLETED:
        return Framed()

    if ITEM not in event:
        raise RowShapeError(f"{source}: {what}: no {ITEM}")

    item = typed(event[ITEM], dict, f"{what} {ITEM}", source)
    if TYPE not in item:
        raise RowShapeError(f"{source}: {what} {ITEM}: no {TYPE}")

    item_kind = typed(item[TYPE], str, f"{what} {ITEM} {TYPE}", source)
    shaped_item(item, item_kind, f"{what} {ITEM}", source)

    return item_framed(item, item_kind, f"{what} {ITEM}", source)


def stream_rows(
    text: str, source: str, row: int | None
) -> tuple[list[Row], tuple[str, ...], dict[str, int]]:
    """The stream's finished items as the session rows the Claude Code reader takes, in order, with the problems the framing left and the facts it counted; the lines cut at the line feed alone and the empty piece after a final line feed dropped.

    Raises:
        RowShapeError: a line is no JSON, no mapping or outside the event types, or an item.completed is outside its shape, each by the line's place and the kind.
    """

    rows: list[Row] = []
    problems: dict[str, None] = {}
    facts: dict[str, int] = {}
    for number, line in every_line_of(text.encode("utf-8")):
        what = line_place(row, number)
        event, kind = event_of(line, what, source)
        framed = event_framed(event, kind, what, source)
        rows.extend(framed.rows)
        problems.update(dict.fromkeys(framed.problems))
        for fact in framed.facts:
            facts[fact] = facts.get(fact, 0) + 1

    return rows, tuple(problems), facts


def sessions_of(
    streams: Sequence[str], source: str, rows: Sequence[int | None]
) -> list[claude_code.Session]:
    """The streams read by one run of the sessions worker, each a Session in the streams' order: the worker's turns, the framing's problems before the worker's, the framing's facts then the worker's, and the worker's end.

    Args:
        streams: the streams, each its file's text.
        source: the source's name, for a refusal.
        rows: each stream's row, the figure a refusal names it by, in the streams' order; None for a stream whose caller counts no row, so a refusal names the line or the entry alone and the caller's own place is the row's.

    Raises:
        RowShapeError: a line or an item is outside the stream's shape, as stream_rows raises, by the line's place; the worker refused a log, died past its retries or is not on the path, as claude_code.sessions_of raises, by the row.
    """

    framed = [
        stream_rows(stream, source, row)
        for stream, row in zip(streams, rows, strict=True)
    ]
    sessions = claude_code.sessions_of(
        [framed_rows for framed_rows, _, _ in framed], source, rows
    )

    return [
        claude_code.Session(
            session.turns,
            (*problems, *session.problems),
            session.ended,
            {**facts, **session.facts},
        )
        for (_, problems, facts), session in zip(framed, sessions, strict=True)
    ]


def turns_of(stream: str, source: str, row: int | None) -> claude_code.Session:
    """One stream read on its own, a worker run of its own: a caller with many streams reads them through sessions_of, one run for the batch.

    Args:
        stream: the stream, its file's text.
        source: the source's name, for a refusal.
        row: the run's row, the figure a refusal names it by, or None where the caller counts no row and its own place is the row's.

    Raises:
        RowShapeError: as sessions_of raises.
    """

    return sessions_of([stream], source, [row])[0]

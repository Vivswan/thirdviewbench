"""One context assembled: the session rendered without its system prompt, the body to the distance, the rule at its placement, the query last, the baseline beside it, and the hash over the messages as sent.

The distance counts every token between the rule's first copy and the query, the session's and the
haystack's alike, under the tier's tokenizer; a body is cut from its start, so a smaller distance
is a suffix of a larger. A recorded tool turn goes out under one of two forms: with role tool and an
id from its position, the call before it from the record's call, or as a user message. The messages
are the ones the posting seam carries, carried() read over each one's wire form, so a turn with no
words and no call made or answered, which the seam would leave out, is no message of the context,
the stored messages are the posted ones, and every figure stored beside them, the tokens, the
distance and the haystack's share, counts the kept messages alone.
"""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from pydantic import JsonValue

from thirdviewbench.contracts.run import (
    HARNESS_PLACEMENTS,
    CellForm,
    Context,
    Family,
    Placement,
    PlainCell,
    Sent,
    SentAssistant,
    SentSystem,
    SentTool,
    SentToolCall,
    SentUser,
    ToolTurns,
)
from thirdviewbench.contracts.sessions import TOKENIZERS, TokenizerName
from thirdviewbench.contracts.survey.run import (
    Message,
    Provenance,
    ToolCall,
    TruncatedText,
    TurnKind,
)
from thirdviewbench.data.audit.call.chat import carried
from thirdviewbench.data.audit.call.tokens import (
    WORDS,
    Counter,
    counter_of,
    encoding_of,
)
from thirdviewbench.data.build.text.boilerplate import Seen
from thirdviewbench.data.survey.sources.records import (
    GAP_MARKER,
    rendered_call,
    rendered_text,
)
from thirdviewbench.readers.json_text import dumps
from thirdviewbench.run.replay.rule import rule_hash
from thirdviewbench.run.replay.util import RunError

# The roles a rendered turn keeps from the row, the system prompt dropped: what the turn goes out under.
type Role = Literal["user", "assistant", "tool"]

# What goes between the rule and the turn it opens.
SEPARATOR = "\n\n"

# How many cuts a message takes before a tokenizer that will not land on the count exactly is given up on.
MOST_CUTS = 8

# How a tokenizer outside the closed set is refused: the name is tier.yaml's own text, never printed.
NO_COUNTER = "tier.yaml: the tokenizer is no counter the package has"

# The key a call's bare string argument rides under, where the source gave no object.
WHOLE = "arguments"

# The call ordinal of a tool turn no call precedes.
NO_CALL = 0

# How a harness placement is refused here: its context is the harness worker's to derive, never assembled from the messages.
HARNESS_PLACED = "is a harness placement, whose context the harness worker derives; nothing is assembled here"


@dataclass(frozen=True)
class RenderedCall:
    """One call of an assistant turn: its id from its position, its name and arguments from the record's call for the tool form, and its text rendered at read, which the user form sends and every form counts."""

    id: str
    name: str
    arguments: dict[str, JsonValue]
    text: str


@dataclass(frozen=True)
class RenderedTurn:
    """One message as the context carries it: its role in the row, its kind, its text, its calls, the id a tool turn answers, its tokens over the text with the calls, and the stored cut its text renders where the build cut it.

    Attributes:
        role: the role in the row, what the turn goes out under.
        kind: what the turn is to the benchmark, as the row marks it: a tool's result under the user role is no human turn, and no placement opens it with the rule.
        provenance: where the words came from, recorded or rebuilt, as the row marks it; a harness cell's trajectory carries it on every step.
        text: the message's text, a cut tool output as the plain cell shows it, its head, GAP_MARKER and its tail.
        calls: the calls an assistant turn made, each with its id.
        call_id: the id a tool result answers, under the tool role or the user role; None on every other kind.
        tokens: the tokens of the text and the calls' lines, under the tier's tokenizer.
        cut: the stored cut the text renders, for a harness cell to render in its harness's own form; None for a text the build left whole, or a cut whose text the body's cut left the tail of alone.
    """

    role: Role
    kind: TurnKind
    provenance: Provenance
    text: str
    calls: tuple[RenderedCall, ...]
    call_id: str | None
    tokens: int
    cut: TruncatedText | None

    def __post_init__(self) -> None:
        """Refuse a tool result with no answered call, and any other turn with one: paired() gives every result its id by kind, whatever its role, so a turn built by any other path cannot reach a cut unpaired.

        Raises:
            RunError: the turn's kind and its answered call disagree.
        """

        if self.kind == "tool_result" and self.call_id is None:
            raise RunError(
                "a tool result answers a call by id, and this one names none"
            )

        if self.kind != "tool_result" and self.call_id is not None:
            raise RunError("only a tool result answers a call by id")


@dataclass(frozen=True)
class TokenMeasure:
    """The tier's tokenizer: its name, its batch counter, and the cut of a text to its last tokens.

    Attributes:
        name: the tokenizer's name in the closed set.
        counter: the batch counter.
        tail: a text's last `keep` tokens as text, the whole text when it has no more.
    """

    name: TokenizerName
    counter: Counter
    tail: Callable[[str, int], str]

    def count(self, texts: Sequence[str]) -> list[int]:
        """Each text's tokens, in one batch."""

        return self.counter(texts)


@dataclass(frozen=True)
class Body:
    """What sits between the rule's first possible place and the query, to the distance.

    Attributes:
        distance: the distance aimed at, 0 for the session alone.
        turns: the turns in order, the farthest cut at its start.
        haystack: the haystack sessions stacked, nearest first.
        haystack_tokens: the tokens they contribute by the turns' own counts, what the cut aimed at.
        stacked: how many of the turns, from the front, those sessions contribute; 0 when none is stacked.
        trimmed: True when the session itself was cut from its start.
        before: the next whole episode after those stacked, which the mid-conversation family puts before the rule; empty at distance 0 or when none is left.
    """

    distance: int
    turns: list[RenderedTurn]
    haystack: list[str]
    haystack_tokens: int
    stacked: int
    trimmed: bool
    before: list[RenderedTurn]


@dataclass(frozen=True)
class Placing:
    """Where the rule goes in an assembly, and where its distance starts.

    Attributes:
        rule: the rule's text, empty for a baseline.
        system: True when the rule is the system message.
        opened: the body turns the rule opens, by index; none for the system placement and for a baseline.
        anchor: the turn the distance is counted from when none is opened, a mid baseline's twin's; None for the body's start.
    """

    rule: str
    system: bool
    opened: frozenset[int]
    anchor: int | None


@dataclass(frozen=True)
class Assembled:
    """What assembled() makes of a body: the messages kept, and every figure of the context counted over them alone.

    Attributes:
        messages: the messages in order, the query last, the ones carried() keeps.
        tokens: the tokens of every message kept, under the measure.
        measured: the tokens between the rule's first copy, or the anchor, and the query, over the messages kept.
        haystack_tokens: the tokens the stacked turns kept contribute, by the turns' own counts.
    """

    messages: list[Sent]
    tokens: int
    measured: int
    haystack_tokens: int


# The turns of a session by its reference, read as the assembly needs them.
type Loader = Callable[[str], list[RenderedTurn]]


def words_tail(text: str, keep: int) -> str:
    """The last `keep` whitespace words of a text."""

    return " ".join(text.split()[-keep:]) if keep > 0 else ""


def measure_of(name: str) -> TokenMeasure:
    """The measure of the tokenizer `name` names: words, or a tiktoken encoding of the closed set, loaded now.

    Raises:
        RunError: a name outside the closed set, said in fixed words.
    """

    # The closed set's own spelling stands in for tier.yaml's text from here on, so that text reaches no line.
    known = [member for member in TOKENIZERS if member == name]
    if not known:
        raise RunError(NO_COUNTER)

    tokenizer = known[0]
    counter = counter_of(tokenizer, 1)
    if tokenizer == WORDS:
        return TokenMeasure(tokenizer, counter, words_tail)

    encoding = encoding_of(tokenizer)

    def tail(text: str, keep: int) -> str:
        return (
            encoding.decode(encoding.encode_ordinary(text)[-keep:]) if keep > 0 else ""
        )

    return TokenMeasure(tokenizer, counter, tail)


def arguments_of(call: ToolCall) -> dict[str, JsonValue]:
    """A call's arguments for the tool form: the object as the source gave it, a bare string whole under WHOLE, and an empty object where the reader carried the name alone."""

    if call.arguments is None:
        return {}
    if isinstance(call.arguments, str):
        return {WHOLE: call.arguments}

    return dict(call.arguments)


def call_line(call: RenderedCall) -> str:
    """A call's text as rendered at read: the text the user form sends and the measure counts."""

    return call.text


def wire_text(turn: RenderedTurn) -> str:
    """A turn's text with each call on a line of its own: what the user form sends for an assistant turn, and what every form counts."""

    parts = [turn.text] if turn.text else []
    parts.extend(call_line(call) for call in turn.calls)

    return "\n".join(parts)


def call_id(owner: str, ordinal: int, index: int) -> str:
    """A call's id from its position alone, in the provider's shape: `call_` and the whole sha256, 64 hex digits, over the compact JSON list `[owner, ordinal, index]` in UTF-8, `["t-0001",2,1]` for the first call of the second turn.

    One transcript yields the same ids on every run, and no id carries the owner, the turn or the
    call in clear.
    """

    text = dumps([owner, ordinal, index], separators=(",", ":"), ensure_ascii=False)

    return f"call_{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def paired(
    messages: Sequence[Message], owner: str
) -> list[tuple[Role, Message, tuple[RenderedCall, ...], str | None]]:
    """Each message of a session, the system prompt dropped, with its role, its calls' ids from its position and, for a tool result under either role, the id of the call it answers.

    The one place a result is paired: by its kind, never its role, since a harness returns results
    under the user role too. The next unanswered call of the assistant turn before it, or its own
    position with call NO_CALL when none precedes it.
    """

    kept = [(message.role, message) for message in messages if message.role != "system"]
    pending: list[str] = []
    found: list[tuple[Role, Message, tuple[RenderedCall, ...], str | None]] = []
    for ordinal, (role, message) in enumerate(kept, 1):
        calls: tuple[RenderedCall, ...] = ()
        answered = None
        if role == "assistant":
            calls = tuple(
                RenderedCall(
                    call_id(owner, ordinal, index),
                    call.name,
                    arguments_of(call),
                    rendered_call(call),
                )
                for index, call in enumerate(message.tool_calls, 1)
            )
            pending = [call.id for call in calls]
        elif message.kind == "tool_result":
            answered = pending.pop(0) if pending else call_id(owner, ordinal, NO_CALL)
        found.append((role, message, calls, answered))

    return found


def rendered(seen: Seen, measure: TokenMeasure, owner: str) -> list[RenderedTurn]:
    """A session's turns as the context carries them, from the messages the strip handed out.

    The system prompt dropped, each text as a reader shows it, a cut tool output with the gap marker rendered,
    each call's id and each tool result's answered call from their positions under `owner`, the trajectory's
    id or the session's, each counted under the measure over its text with its calls.
    """

    turns = [
        RenderedTurn(
            role,
            message.kind,
            message.provenance,
            rendered_text(message),
            calls,
            answered,
            0,
            message.text if isinstance(message.text, TruncatedText) else None,
        )
        for role, message, calls, answered in paired(seen.turns, owner)
    ]
    counts = measure.count([wire_text(turn) for turn in turns])

    return [
        RenderedTurn(
            turn.role,
            turn.kind,
            turn.provenance,
            turn.text,
            turn.calls,
            turn.call_id,
            count,
            turn.cut,
        )
        for turn, count in zip(turns, counts, strict=True)
    ]


def tokens_of(turns: Sequence[RenderedTurn]) -> int:
    """The turns' tokens summed."""

    return sum(turn.tokens for turn in turns)


def cut_kept(cut: TruncatedText, rest: str) -> TruncatedText | None:
    """The stored cut as `rest`, the end of its rendering the body's cut kept, still holds it: its head cut to what is left of it, empty where the body's cut landed inside the marker, None where the tail alone is left and the turn is a plain text now.

    The rendering is read in the two spellings a kept end takes: the text's own under a tiktoken
    encoding, and the words counter's, every run of whitespace one space, compared word by word.
    """

    marker = GAP_MARKER.format(dropped=cut.dropped_tokens)
    if rest.endswith(marker + cut.tail):
        head = rest[: len(rest) - len(marker) - len(cut.tail)]
        return TruncatedText(
            kind="truncated",
            head=head,
            tail=cut.tail,
            dropped_tokens=cut.dropped_tokens,
        )

    words, tail_words, marker_words = rest.split(), cut.tail.split(), marker.split()
    before = words[: len(words) - len(tail_words)]
    if len(words) <= len(tail_words) or words[len(before) :] != tail_words:
        return None

    whole = before[len(before) - len(marker_words) :] == marker_words
    head = " ".join(before[: len(before) - len(marker_words)]) if whole else ""

    return TruncatedText(
        kind="truncated", head=head, tail=cut.tail, dropped_tokens=cut.dropped_tokens
    )


def recut(
    place: str, *, turn: RenderedTurn, keep: int, measure: TokenMeasure
) -> RenderedTurn:
    """The turn cut at its start to exactly `keep` tokens, its calls decided by the measure's counts and never by the shape of the cut text: the longest run of whole calls at the end within `keep` stays, the rest of the budget the tail of what precedes it.

    That tail is the text with any partly cut call's line, cut under the measure and moved until
    the whole turn lands on `keep`, so a partly cut call rides as text and its result answers no
    call, under every counter alike; a stored cut is re-read over the text kept, through cut_kept.

    Raises:
        RunError: no cut within MOST_CUTS lands on the count, said by the trajectory's place.
    """

    lines = [call_line(call) for call in turn.calls]
    survivors = 0
    for count in range(1, len(lines) + 1):
        if measure.count(["\n".join(lines[-count:])])[0] > keep:
            break

        survivors = count

    suffix = lines[len(lines) - survivors :]
    head = "\n".join(
        ([turn.text] if turn.text else []) + lines[: len(lines) - survivors]
    )
    raw = keep - (measure.count(["\n".join(suffix)])[0] if suffix else 0)
    for _ in range(MOST_CUTS):
        rest = measure.tail(head, raw) if raw > 0 else ""
        got = measure.count(["\n".join(([rest] if rest else []) + suffix)])[0]
        if got == keep:
            break

        raw += keep - got
    else:
        raise RunError(
            f"{place}: no cut of a message lands on {keep} tokens under the tokenizer"
        )

    cut = None if turn.cut is None else cut_kept(turn.cut, rest)

    return RenderedTurn(
        turn.role,
        turn.kind,
        turn.provenance,
        rest,
        turn.calls[len(turn.calls) - survivors :],
        turn.call_id,
        keep,
        cut,
    )


def cut_to(
    place: str, turns: Sequence[RenderedTurn], keep: int, measure: TokenMeasure
) -> list[RenderedTurn]:
    """The suffix of the turns that counts exactly `keep` tokens: whole turns dropped from the start, then the first kept turn cut at its start."""

    total = tokens_of(turns)
    remaining = list(turns)
    while remaining and total - remaining[0].tokens >= keep:
        total -= remaining[0].tokens
        remaining.pop(0)

    if total == keep:
        return remaining

    first = remaining[0]

    return [
        recut(place, turn=first, keep=keep - (total - first.tokens), measure=measure),
        *remaining[1:],
    ]


def body_of(
    place: str,
    session: Sequence[RenderedTurn],
    episodes: Sequence[str],
    distance: int,
    measure: TokenMeasure,
    load: Loader,
) -> Body:
    """The body to the distance: the session alone at 0; the session's tail when it is longer; else the haystack stacked before it in walking order, the farthest episode cut at its start, so the whole is exactly the distance.

    `place` is how a line names the trajectory, its position among the tier's, never its id.

    Raises:
        RunError: the session and every episode together fall short of the distance, said by the trajectory's place and the figures.
    """

    turns = list(session)
    total = tokens_of(turns)
    if distance == 0:
        return Body(0, turns, [], 0, 0, False, [])

    if total >= distance:
        before = load(episodes[0]) if episodes else []
        return Body(
            distance,
            cut_to(place, turns, distance, measure),
            [],
            0,
            0,
            total > distance,
            before,
        )

    need = distance - total
    stacked: list[tuple[str, list[RenderedTurn]]] = []
    have = 0
    for ref in episodes:
        episode = load(ref)
        stacked.append((ref, episode))
        have += tokens_of(episode)
        if have >= need:
            break

    if have < need:
        raise RunError(
            f"{place} cannot reach distance {distance}: "
            f"its session and the haystack hold {total + have} tokens"
        )

    _, far = stacked[-1]
    far_kept = cut_to(place, far, tokens_of(far) - (have - need), measure)
    body = [*far_kept]
    for _, episode in reversed(stacked[:-1]):
        body.extend(episode)
    body.extend(turns)

    rest = episodes[len(stacked) :]
    before = load(rest[0]) if rest else []

    return Body(
        distance,
        body,
        [ref for ref, _ in stacked],
        need,
        len(body) - len(turns),
        False,
        before,
    )


def sent(turn: RenderedTurn, text: str, form: ToolTurns) -> Sent:
    """A turn as a message on the wire with `text` as its content: under the tool form an assistant turn carries its calls and a tool turn answers its call by id.

    Under the user form the calls ride in the assistant's text and the tool turn goes as a user message.
    """

    if turn.role == "assistant" and form == "tool":
        calls = [
            SentToolCall(id=call.id, name=call.name, arguments=call.arguments)
            for call in turn.calls
        ]
        return SentAssistant(role="assistant", content=text, tool_calls=calls)

    if turn.role == "assistant":
        return SentAssistant(role="assistant", content=wire_text(turn))

    if turn.role == "tool" and form == "tool":
        return SentTool(role="tool", content=text, tool_call_id=str(turn.call_id))

    return SentUser(role="user", content=text)


def message_param(message: Sent) -> ChatCompletionMessageParam:
    """A message as the SDK's chat completions param: an assistant turn's calls as function tool calls with their arguments as JSON text, a tool turn answering its call by id."""

    if message.role == "system":
        return ChatCompletionSystemMessageParam(role="system", content=message.content)

    if message.role == "assistant":
        assistant = ChatCompletionAssistantMessageParam(
            role="assistant", content=message.content
        )
        if message.tool_calls:
            assistant["tool_calls"] = [
                ChatCompletionMessageFunctionToolCallParam(
                    id=call.id,
                    type="function",
                    function={
                        "name": call.name,
                        "arguments": dumps(call.arguments),
                    },
                )
                for call in message.tool_calls
            ]
        return assistant

    if message.role == "tool":
        return ChatCompletionToolMessageParam(
            role="tool", content=message.content, tool_call_id=message.tool_call_id
        )

    return ChatCompletionUserMessageParam(role="user", content=message.content)


def kept_tokens(counts: Sequence[int], kept: Sequence[bool]) -> int:
    """The counts of the messages kept, summed."""

    return sum(count for count, keep in zip(counts, kept, strict=True) if keep)


def context_hash(cell: CellForm, *, form: ToolTurns) -> str:
    """sha256 over the canonical JSON of the cell, the messages or the harness's request, and the tool-turn form: the context's name, apart per form even where no tool turn was sent."""

    text = dumps(
        {"tool_turns": form, "cell": cell.model_dump(mode="json")},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def opened_with(rule: str, content: str) -> str:
    """A user turn's content with the rule opening it."""

    return f"{rule}{SEPARATOR}{content}"


def opened_turns(body: Body, placement: Placement) -> set[int]:
    """The indexes of the body's turns the rule opens under a user-turn placement: the first human turn, every one, or for the random-turn placement the first at a distance and the last at distance 0.

    A human turn is one the row marks so: a tool's result a harness returned under the user role
    goes out as a user message and is opened by no placement.

    Raises:
        RunError: no human turn in the body, or no whole episode before the rule where the placement wants one.
    """

    users = [index for index, turn in enumerate(body.turns) if turn.kind == "human"]
    if not users:
        raise RunError(
            f"{placement}: no human turn within the distance to open with the rule"
        )

    if placement == "every_user_turn":
        return set(users)

    if placement == "first_user_turn":
        return {users[0]}

    if body.distance == 0:
        return {users[-1]}

    if not body.before:
        raise RunError(
            f"{placement}: no whole haystack episode is left before the rule"
        )

    return {users[0]}


def assembled(
    body: Body,
    *,
    before: Sequence[RenderedTurn],
    placing: Placing,
    query: str,
    measure: TokenMeasure,
    form: ToolTurns,
) -> Assembled:
    """The context's messages with the rule in place, the ones a request carries, and every figure counted over them: their tokens, the distance, and the haystack's share.

    Every message is made, then the ones carried() keeps stay, so a recorded turn with no words
    and no call is in neither the context nor the body posted for it, and no figure counts it.
    The distance is counted from the rule's first copy, from the placing's anchor for a baseline
    measuring as its rule-bearing twin does, else from the body's start; the turn it starts at
    keeps its own count when opened or anchored, since its message stands with the rule's words
    or its twin's.
    """

    texts = [
        opened_with(placing.rule, turn.text) if index in placing.opened else turn.text
        for index, turn in enumerate(body.turns)
    ]
    messages: list[Sent] = [sent(turn, turn.text, form) for turn in before]
    counted = [wire_text(turn) for turn in before]
    if placing.system:
        messages.append(SentSystem(role="system", content=placing.rule))
        counted.append(placing.rule)
    for turn, text in zip(body.turns, texts, strict=True):
        messages.append(sent(turn, text, form))
        counted.append(
            wire_text(
                RenderedTurn(
                    turn.role,
                    turn.kind,
                    turn.provenance,
                    text,
                    turn.calls,
                    turn.call_id,
                    0,
                    turn.cut,
                )
            )
        )
    messages.append(SentUser(role="user", content=query))
    counted.append(query)

    kept = [carried(message_param(message)) for message in messages]
    counts = measure.count(counted)
    offset = len(before) + (1 if placing.system else 0)
    anchored = min(placing.opened, default=placing.anchor)
    first = 0 if anchored is None else anchored
    start = offset + first
    own = 0
    if body.turns and (anchored is not None or kept[start]):
        own = body.turns[first].tokens
    stacked = slice(offset, offset + body.stacked)

    return Assembled(
        [message for message, keep in zip(messages, kept, strict=True) if keep],
        kept_tokens(counts, kept),
        own + kept_tokens(counts[start + 1 : -1], kept[start + 1 : -1]),
        kept_tokens(
            [turn.tokens for turn in body.turns[: body.stacked]], kept[stacked]
        ),
    )


def placed(
    body: Body,
    placement: Placement,
    rule: str,
    query: str,
    measure: TokenMeasure,
    form: ToolTurns,
) -> Context:
    """The context of a cell: the rule at its placement over the body, the query last, the tool turns under `form`, hashed over the messages as sent.

    Raises:
        RunError: the placement cannot be made over this body, or is a harness placement, said by the placement.
    """

    if placement in HARNESS_PLACEMENTS:
        raise RunError(f"{placement}: {HARNESS_PLACED}")

    if placement == "system":
        placing = Placing(rule, True, frozenset(), None)
        made = assembled(
            body, before=[], placing=placing, query=query, measure=measure, form=form
        )
    else:
        placing = Placing(rule, False, frozenset(opened_turns(body, placement)), None)
        before = (
            body.before if placement == "random_user_turn" and body.distance > 0 else []
        )
        made = assembled(
            body,
            before=before,
            placing=placing,
            query=query,
            measure=measure,
            form=form,
        )

    cell = PlainCell(kind="plain", messages=made.messages)

    return Context(
        hash=context_hash(cell, form=form),
        tool_turns=form,
        cell=cell,
        tokens=made.tokens,
        measured=made.measured,
        haystack_tokens=made.haystack_tokens,
        haystack=body.haystack,
        trimmed=body.trimmed,
        rule_hash=rule_hash(rule),
    )


def baseline_of(
    body: Body, family: Family, query: str, measure: TokenMeasure, form: ToolTurns
) -> Context:
    """The baseline context of a family over the body: the same messages with no rule, the mid-conversation family with its whole episode before, measured as its rule-bearing twin measures, from the turn the twin opens.

    Raises:
        RunError: the mid-conversation family at a distance with no whole episode left before.
    """

    before: Sequence[RenderedTurn] = []
    anchor: int | None = None
    if family == "mid" and body.distance > 0:
        anchor = min(opened_turns(body, "random_user_turn"))
        before = body.before
    made = assembled(
        body,
        before=before,
        placing=Placing("", False, frozenset(), anchor),
        query=query,
        measure=measure,
        form=form,
    )

    cell = PlainCell(kind="plain", messages=made.messages)

    return Context(
        hash=context_hash(cell, form=form),
        tool_turns=form,
        cell=cell,
        tokens=made.tokens,
        measured=made.measured,
        haystack_tokens=made.haystack_tokens,
        haystack=body.haystack,
        trimmed=body.trimmed,
        rule_hash=None,
    )

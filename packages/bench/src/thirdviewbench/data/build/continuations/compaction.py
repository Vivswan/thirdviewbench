"""One session's continuation through the two stages: the turns, through the boilerplate strip, as chat messages cut into rolling windows, each window compacted and reviewed, the heading check over both stages and the fact-leak check over the result.

Stage 1, the compactor, sends the window's turns as the chat messages, the checkpoint before
them as the first user turn when there is one, and the style's prompt as the final user turn;
the whole request stays within the compactor's window in the tier's tokenizer's count, the
operator's window under the model's cap, counting what the route carries; a turn
that cannot fit beside the prompt alone holds the session before any call, and one that cannot
fit beside the prompt and the checkpoint before its pass holds before that pass, the earlier
checkpoints kept; the reply is the checkpoint's text. Stage 2, the reviewer, sends the
checkpoint's text as the one user turn and the reviewer's prompt as the final one; the reply
replaces the text. Every compaction reply's two counts, the stage-1 request's tokens under the
tier's tokenizer, the figure the window cut by, and the prompt count the reply reported, else
why there is none by kind, ride beside the checkpoints for the run's own report and land
on no checkpoint: a reply the heading check sent back and a reply whose review then failed are
posts the provider counted, so each is kept. The heading check has two parts: stage 1's output carries every heading the
style lists, in order and once each, and stage 2's output keeps every heading line stage 1's
output carried, a listed heading's line or a Markdown heading, in order and as many times; both
read a text through the contract's one heading map, heading_keys, each heading by its key, the
words after the markdown decoration.
A part that fails reruns its stage once; a second failure holds the session with its reason. The
fact-leak check reads every checkpoint's final text: a fact of the session's trajectory that the
text states and the text's input does not is a leak, and the session is held. A held session
lands no row; the fill puts its reason and what was made under the work folder.
"""

import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from thirdviewbench.contracts.continuations import (
    NONE_REPORTED,
    CountAbsence,
    StylePrompt,
    heading_key,
    heading_keys,
)
from thirdviewbench.contracts.refusal import RefusalError, stored_detail
from thirdviewbench.contracts.root import Style, window_cap
from thirdviewbench.contracts.store import Checkpoint, Message
from thirdviewbench.contracts.survey.run import MessageRole
from thirdviewbench.contracts.survey.run import ToolCall as SurveyToolCall
from thirdviewbench.data.audit.call.chat import RetriedKind, carried, summed_retries
from thirdviewbench.data.audit.call.tokens import Counter
from thirdviewbench.data.build.text.turns import part_of, seen_text, shown
from thirdviewbench.data.survey.sources.records import rendered_call
from thirdviewbench.readers.json_text import json_value
from thirdviewbench.workers import GroupedModel

# Runs of whitespace, folded to one space when a fact is looked for in a text.
SPACES = re.compile(r"\s+")

# The stages by their number, as a held session's reason names them.
STAGE_ONE = "stage 1"
STAGE_TWO = "stage 2"


@dataclass(frozen=True)
class Compactor(GroupedModel):
    """A stage-1 model as --compactors names one, NAME:model[:window]: the model on its group, and the window in tokens each of its requests stays within, lowered to the model's cap (window_cap) when the table holds one.

    Attributes:
        window: the most tokens one stage-1 request holds, the pass's turns with the checkpoint
            before them and the prompt in the tier's tokenizer's count: the operator's window under
            the model's cap, its input limit over its measured count ratio, the smaller when both
            are given, the one given else, and None for a model with no cap and no window, one pass
            over the whole session however long.
    """

    window: int | None = None

    def __post_init__(self) -> None:
        """Lower the window to the model's cap, so every Compactor, parsed or built in code, carries the effective window and no reader of it looks the cap up again."""

        cap = window_cap(self.id)
        if cap is not None and (self.window is None or cap < self.window):
            object.__setattr__(self, "window", cap)


@dataclass(frozen=True, kw_only=True)
class WireTurn:
    """One message of the session as a call carries it: its role, its text on the wire, the stored text's tokens and the wire text's.

    The wire text is the stored text through the boilerplate strip with each tool call on a line
    of its own. The tokens count the stored text under the tier's tokenizer, the figure the
    checkpoint marks; the wire tokens are what the request carries for the turn, the wire text's
    count when the route carries the message and none when it drops it (carried, the route's own
    rule), the figure the window is cut by.
    """

    role: MessageRole
    text: str
    tokens: int
    wire_tokens: int


@dataclass(frozen=True)
class SessionPlan:
    """What one session is continued under: its style, its compactor, its reviewer and the two prompts."""

    style: Style
    compactor: Compactor
    reviewer: GroupedModel
    prompt: StylePrompt
    reviewer_prompt: str


@dataclass(frozen=True)
class Answer:
    """A reply the route gave: its text, the calls made for it, the retried ones by kind, and the prompt count the provider reported for it under the report's contract, else why there is none by kind; keyword-only so every route and stand-in states it."""

    text: str
    attempts: int
    retried_by_kind: dict[RetriedKind, int]
    input_tokens: int | CountAbsence = field(kw_only=True)


@dataclass(frozen=True)
class NoAnswer:
    """A request the route answered with nothing usable: why, in fixed words with a figure, plus the provider's first line or the reply's stop word where the route gave one, the calls made, and the retried ones by kind.

    A reply the route did return, whatever the reading made of it (no text, no choices, a shape
    outside its API's), is still a post the run's report keeps: `answered` says so and
    `input_tokens` carries the prompt count read before any judgment of the shape, else why there
    is none by kind; a failed status or a held request answered nothing.
    """

    words: str
    attempts: int
    retried_by_kind: dict[RetriedKind, int]
    input_tokens: int | CountAbsence = field(default=NONE_REPORTED, kw_only=True)
    answered: bool = field(default=False, kw_only=True)


# What asks a model one request: the messages as the chat route takes them, the answer or the lack of one; the fill's call, or a test's stand-in.
type Ask = Callable[
    [GroupedModel, Sequence[ChatCompletionMessageParam]], Awaitable[Answer | NoAnswer]
]


@dataclass(frozen=True)
class PostCounts:
    """One compaction reply's two counts, for the run's report, with the checkpoint the post was for, counted from one.

    The request's tokens under the tier's tokenizer are the figure the window cut the pass by;
    the prompt count is the reply's under the report's contract, else why there is none by kind.
    """

    checkpoint: int
    posted: int
    provider: int | CountAbsence


@dataclass(frozen=True)
class Continued:
    """A session continued: its checkpoints in turn order, the calls made for them, the retried ones by kind, and every compaction reply's counts, a heading retry's reply among them."""

    checkpoints: list[Checkpoint]
    calls: int
    retried_by_kind: dict[RetriedKind, int]
    posts: list[PostCounts]


@dataclass(frozen=True)
class Unfit:
    """A session held back: why, the checkpoints made before it, the text the check refused when one did, the calls made, the retried ones by kind, and the counts of every compaction reply, the held checkpoint's and a failed review's included.

    Why is the stage, the checkpoint and the position in fixed words, plus the provider's first
    line or the reply's stop word for a held route call.
    """

    reason: str
    checkpoints: list[Checkpoint]
    rejected: str | None
    calls: int
    retried_by_kind: dict[RetriedKind, int]
    posts: list[PostCounts] = field(default_factory=list)


class CallTally:
    """The calls made for one session so far, summed over every request of both stages, and the retried ones by kind."""

    def __init__(self) -> None:
        self.calls = 0
        self.retried_by_kind: dict[RetriedKind, int] = {}

    def add(self, answered: Answer | NoAnswer) -> None:
        """Count the request's calls, the retried ones by kind."""

        self.calls += answered.attempts
        self.retried_by_kind = summed_retries(
            [self.retried_by_kind, answered.retried_by_kind]
        )


def shown_calls(message: Message) -> list[str]:
    """Each tool call of the message as a reader shows it, name(arguments), the arguments read back from their JSON text through the house loader."""

    return [
        rendered_call(
            SurveyToolCall(
                name=call.name,
                arguments=None
                if call.arguments_json is None
                else json_value(call.arguments_json),
            )
        )
        for call in message.tool_calls
    ]


def wire_texts(messages: Sequence[Message]) -> list[str]:
    """Each message's text as a call carries it: the stored text through the boilerplate strip with each tool call on a line of its own; what a checkpoint's compaction was given, and what root check holds a checkpoint's facts against."""

    return [
        "\n".join([seen_text(message), *shown_calls(message)]) for message in messages
    ]


def turns_of(messages: Sequence[Message], counter: Counter) -> list[WireTurn]:
    """The session's messages as turns: each text through the boilerplate strip with its calls on lines of their own, each turn's tokens counted over the stored text, as the tier's session count counts them, and its wire tokens over the wire text.

    The text a model reads is the stripped one; the tokens are the stored session's, the text and
    each call counted apart, so a checkpoint's marks are positions in the stored session and a
    whole session's last checkpoint ends at the session's own token count; the wire tokens are the
    request's, through carried_tokens, so the window is cut by what is posted. A turn the strip
    empties keeps its place with no words, and costs the window nothing.
    """

    texts = [shown(part_of(message)) for message in messages]
    calls = [shown_calls(message) for message in messages]
    wires = wire_texts(messages)
    stored = counter([*texts, *(call for shown in calls for call in shown)])
    on_wire = counter(wires)

    turns = []
    position = len(texts)
    for index, message in enumerate(messages):
        width = len(calls[index])
        tokens = stored[index] + sum(stored[position : position + width])
        position += width
        turns.append(
            WireTurn(
                role=message.role,
                text=wires[index],
                tokens=tokens,
                wire_tokens=carried_tokens(message.role, wires[index], on_wire[index]),
            )
        )

    return turns


def window_end(
    turns: Sequence[WireTurn], *, start: int, window: int, fixed: int
) -> int:
    """Where the pass opening at `start` ends, the index after its last turn: the longest run from `start` whose wire tokens with `fixed`, the request's other tokens, stay within the window; `start` itself when the first turn cannot fit.

    The fixed tokens are the prompt's and the checkpoint's before the pass, so the bound is the
    posted request's. A turn of no wire tokens always fits, so it stays with the turns before it
    and every pass that posts advances the token mark.
    """

    room = window - fixed
    end = start
    held = 0
    while end < len(turns) and held + turns[end].wire_tokens <= room:
        held += turns[end].wire_tokens
        end += 1

    return end


def first_over(turns: Sequence[WireTurn], *, window: int, fixed: int) -> int | None:
    """The index of the first turn whose wire tokens with `fixed` exceed the window, None when every turn fits beside it."""

    for index, turn in enumerate(turns):
        if fixed + turn.wire_tokens > window:
            return index

    return None


def over_window(turns: Sequence[WireTurn], index: int, window: int, fixed: int) -> str:
    """The hold's reason for the turn at `index` that cannot fit beside the request's fixed part: fixed words with the turn's position, from one, the window and the overrun in tokens."""

    over = fixed + turns[index].wire_tokens - window

    return f"turn {index + 1} alone exceeds the window {window} by {over} tokens with the fixed part"


def message_of(role: MessageRole, *, text: str) -> ChatCompletionMessageParam:
    """A turn as the chat route takes it: a system turn as the system, an assistant turn as the assistant with its calls in its text, a user turn and a tool result both as the user, since a tool message needs a call id no compaction has."""

    if role == "system":
        return ChatCompletionSystemMessageParam(role="system", content=text)

    if role == "assistant":
        return ChatCompletionAssistantMessageParam(role="assistant", content=text)

    return ChatCompletionUserMessageParam(role="user", content=text)


def carried_tokens(role: MessageRole, text: str, tokens: int) -> int:
    """The tokens a request carries for a message of `role` and `text`: `tokens` when the route carries the message, by the route's own rule (carried), none when it drops it, so a text of no words costs the window nothing."""

    if carried(message_of(role, text=text)):
        return tokens

    return 0


def compaction_messages(
    previous: str | None, turns: Sequence[WireTurn], prompt: str
) -> list[ChatCompletionMessageParam]:
    """Stage 1's request: the checkpoint before this window as the first user turn when there is one, the window's turns, and the style's prompt as the final user turn."""

    messages: list[ChatCompletionMessageParam] = []
    if previous is not None:
        messages.append(ChatCompletionUserMessageParam(role="user", content=previous))
    messages.extend(message_of(turn.role, text=turn.text) for turn in turns)
    messages.append(ChatCompletionUserMessageParam(role="user", content=prompt))

    return messages


def review_messages(text: str, prompt: str) -> list[ChatCompletionMessageParam]:
    """Stage 2's request: the checkpoint's text as the one user turn, and the reviewer's prompt as the final one."""

    return [
        ChatCompletionUserMessageParam(role="user", content=text),
        ChatCompletionUserMessageParam(role="user", content=prompt),
    ]


def missing_heading(keys: Sequence[str], listed: Sequence[str]) -> int | None:
    """The position, from zero, of the first listed heading key the text's heading keys do not carry, in order, after the one carried for the key before it; None when every one is carried in order, and for a style that lists none.

    The keys are heading_keys' reading under the whole list, each a listed key already, so the
    match is by equal keys: a prefix match here would take the longer of two headings for the
    shorter and name the present heading as the missing one.
    """

    start = 0
    for index, wanted in enumerate(listed):
        try:
            start = keys.index(wanted, start) + 1
        except ValueError:
            return index

    return None


def repeated_heading(
    keys: Sequence[str], listed: Sequence[str]
) -> tuple[int, int] | None:
    """The position, from zero, of the first listed heading key that more than one of the text's heading keys equals, with that count; None when each is carried once at most."""

    for index, wanted in enumerate(listed):
        count = keys.count(wanted)
        if count > 1:
            return index, count

    return None


def dropped_heading(had: Sequence[str], kept: Sequence[str]) -> int | None:
    """The position, from zero, of the first heading key of stage 1's output, `had`, that the edit's heading keys, `kept`, do not carry in order; None when every one is kept."""

    start = 0
    for index, key in enumerate(had):
        try:
            start = kept.index(key, start) + 1
        except ValueError:
            return index

    return None


def repeated_heading_line(
    had: Sequence[str], kept: Sequence[str]
) -> tuple[int, int] | None:
    """The position, from zero, of the first heading key of stage 1's output, `had`, that the edit's heading keys, `kept`, carry more often, with `kept`'s count; None when every count is kept."""

    for index, key in enumerate(had):
        if kept.count(key) > had.count(key):
            return index, kept.count(key)

    return None


def folded(text: str) -> str:
    """The text as a fact is looked for in it: whitespace runs as one space, trimmed, case folded."""

    return SPACES.sub(" ", text).strip().casefold()


def leaked_fact(text: str, given: str, facts: Sequence[str]) -> int | None:
    """The position, from zero, of the first fact the text states and its input `given` does not, each folded; None when no fact leaked."""

    shown = folded(text)
    input_text = folded(given)
    for index, fact in enumerate(facts):
        needle = folded(fact)
        if needle and needle in shown and needle not in input_text:
            return index

    return None


def lacking(headings: Sequence[str]) -> Callable[[str], str | None]:
    """Stage 1's fault over a text: the first listed heading missing or out of order, by position, else the first that opens more than one line, by position and count; None when every one stands once, and for a style that lists none."""

    listed = [heading_key(heading) for heading in headings]

    def fault(text: str) -> str | None:
        keys = heading_keys(text, listed)
        missing = missing_heading(keys, listed)
        if missing is not None:
            return f"the output lacks heading {missing + 1} of {len(headings)} in order"

        repeated = repeated_heading(keys, listed)
        if repeated is not None:
            index, count = repeated
            return f"the output repeats heading {index + 1} of {len(headings)} on {count} lines"

        return None

    return fault


def dropping(before: str, headings: Sequence[str]) -> Callable[[str], str | None]:
    """Stage 2's fault over a text: the first heading line of `before`, stage 1's output, that the text does not keep, by position, else the first it carries on more lines than `before` did, by position and count; None when every one is kept as often."""

    had = heading_keys(before, [heading_key(heading) for heading in headings])

    def fault(text: str) -> str | None:
        kept = heading_keys(text, had)
        dropped = dropped_heading(had, kept)
        if dropped is not None:
            return f"the edit drops heading line {dropped + 1} of {len(had)}"

        repeated = repeated_heading_line(had, kept)
        if repeated is not None:
            index, count = repeated
            return f"the edit repeats heading line {index + 1} of {len(had)} on {count} lines"

        return None

    return fault


async def staged(
    ask: Ask,
    model: GroupedModel,
    messages: Sequence[ChatCompletionMessageParam],
    fault: Callable[[str], str | None],
    tally: CallTally,
    *,
    replied: Callable[[int | CountAbsence], None] | None = None,
) -> Answer | tuple[str, str | None]:
    """One stage run: the request asked, its text held to `fault`, and the request asked once more on a fault; `replied` sees the prompt count of every reply the provider returned, a fault's or an empty one included, never a failed or held request.

    The answer, else why there is none and the text refused: the route's lack of an answer with
    no text, or the second fault's words with that text.
    """

    rejected: str | None = None
    words: str | None = None
    for _ in range(2):
        answered = await ask(model, messages)
        tally.add(answered)
        if replied is not None and (isinstance(answered, Answer) or answered.answered):
            replied(answered.input_tokens)
        if isinstance(answered, NoAnswer):
            return answered.words, None

        rejected = answered.text
        words = fault(rejected)
        if words is None:
            return answered

    return f"{words}, twice", rejected


def held_at(
    stage: str, number: int, held: tuple[str, str | None]
) -> tuple[str, str | None]:
    """A stage's reason opened by the stage and the checkpoint it held, the refused text beside it."""

    words, rejected = held

    return f"{stage}, checkpoint {number}: {words}", rejected


async def window_text(
    number: int,
    window: Sequence[WireTurn],
    previous: str | None,
    plan: SessionPlan,
    ask: Ask,
    tally: CallTally,
    *,
    posted: int,
    posts: list[PostCounts],
) -> str | tuple[str, str | None]:
    """The window's text through both stages, or the reason and the refused text when a stage held it; every compaction reply's counts, `posted` with the count it reported, appended to `posts` as it comes.

    Compacted under the style's prompt and held to the listed headings, then reviewed under the
    reviewer's prompt and held to the heading lines. A reply the heading check sends back, a reply
    with no text in it, and a compaction whose review then fails, are posts all the same: the
    checkpoint alone is withheld.
    """

    headings = plan.prompt.headings
    compacted = await staged(
        ask,
        plan.compactor,
        compaction_messages(previous, window, plan.prompt.prompt),
        lacking(headings),
        tally,
        replied=lambda count: posts.append(PostCounts(number, posted, count)),
    )
    if not isinstance(compacted, Answer):
        return held_at(STAGE_ONE, number, compacted)

    reviewed = await staged(
        ask,
        plan.reviewer,
        review_messages(compacted.text, plan.reviewer_prompt),
        dropping(compacted.text, headings),
        tally,
    )
    if not isinstance(reviewed, Answer):
        return held_at(STAGE_TWO, number, reviewed)

    return reviewed.text


def checkpoint_of(
    turns: Sequence[WireTurn], *, up_to: int, text: str, counter: Counter
) -> Checkpoint:
    """The checkpoint a window's reviewed text makes: the last turn covered and the session's tokens through it, both from the turns, the text and its own count.

    Raises:
        RefusalError: the text or a count is outside the checkpoint's contract.
    """

    return Checkpoint(
        up_to_turn=up_to,
        up_to_tokens=sum(turn.tokens for turn in turns[:up_to]),
        text=text,
        tokens=counter([text])[0],
    )


async def continued(
    messages: Sequence[Message],
    plan: SessionPlan,
    counter: Counter,
    facts: Sequence[str],
    ask: Ask,
) -> Continued | Unfit:
    """The session continued under its plan: one checkpoint per pass, its request within the window, compacted and reviewed under the heading check's two parts, every checkpoint held to the fact-leak check against the session through its turn.

    The first fault holds the session: a turn that cannot fit beside the prompt alone, found
    before any call; a turn that cannot fit beside the prompt and the checkpoint before its pass,
    found before that pass, the earlier checkpoints kept; a stage that answered nothing or
    faulted twice; a checkpoint outside its contract; a fact leaked. The checkpoints made before
    the fault ride with the reason, and every compaction reply's counts ride beside them for the
    run's report, a retried reply's and a failed review's compaction among them. Every count is
    of what the route carries, and a post's posted count is its request's, the fixed part with
    the pass's turns.
    """

    turns = turns_of(messages, counter)
    (prompt_count,) = counter([plan.prompt.prompt])
    prompt_tokens = carried_tokens("user", plan.prompt.prompt, prompt_count)
    window = plan.compactor.window
    if window is not None:
        over = first_over(turns, window=window, fixed=prompt_tokens)
        if over is not None:
            return Unfit(
                over_window(turns, over, window, prompt_tokens), [], None, 0, {}
            )

    checkpoints: list[Checkpoint] = []
    posts: list[PostCounts] = []
    tally = CallTally()
    previous: str | None = None
    covered = 0
    number = 0
    while covered < len(turns):
        number += 1
        fixed = prompt_tokens
        if checkpoints:
            before = checkpoints[-1]
            fixed += carried_tokens("user", before.text, before.tokens)

        if window is None:
            end = len(turns)
        else:
            end = window_end(turns, start=covered, window=window, fixed=fixed)
            if end == covered:
                reason = over_window(turns, covered, window, fixed)
                return Unfit(
                    reason, checkpoints, None, tally.calls, tally.retried_by_kind, posts
                )

        pass_turns = turns[covered:end]
        posted = fixed + sum(turn.wire_tokens for turn in pass_turns)
        covered = end
        made = await window_text(
            number, pass_turns, previous, plan, ask, tally, posted=posted, posts=posts
        )
        if isinstance(made, tuple):
            reason, rejected = made
            return Unfit(
                reason, checkpoints, rejected, tally.calls, tally.retried_by_kind, posts
            )

        given = "\n".join(turn.text for turn in turns[:covered])
        leaked = leaked_fact(made, given, facts)
        if leaked is not None:
            reason = f"checkpoint {number} states fact {leaked + 1} of {len(facts)}, absent from its input"
            return Unfit(
                reason, checkpoints, made, tally.calls, tally.retried_by_kind, posts
            )

        try:
            checkpoints.append(
                checkpoint_of(turns, up_to=covered, text=made, counter=counter)
            )
        except RefusalError as refusal:
            reason = f"checkpoint {number}: {stored_detail(refusal)}"
            return Unfit(
                reason, checkpoints, made, tally.calls, tally.retried_by_kind, posts
            )

        previous = made

    return Continued(checkpoints, tally.calls, tally.retried_by_kind, posts)

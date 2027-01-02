"""The build's one transformation of a session's text: an oversized tool output cut to its head and its tail, stored in the survey Message's structured form.

A tool output over the threshold is cut as a coding harness cuts one before the model sees it, so
the tier never holds a whole stdout dump while a session whose tool dumped one stays runnable. The
cut runs on the tokenizer's own units, so it is exact whatever a counter does at a boundary: under
a tiktoken encoding the head is the output's first `head` tokens and the tail its last `tail`
tokens, each cut back to a character boundary where a token holds part of a character's bytes;
under the words counter the head is the text before the word that follows the first `head`, the
leading whitespace with it, and the tail the last `tail` words. The gap holds at least one token.
The tokens are the ones the tier's counter counts, the same encoding over the same pieces of the
text, so the threshold and the row's tokens agree.

The cut is stored as TruncatedText, the head, the tail and the dropped count, never as text around
a marker: a stored text is a string and a cut an object, so no output's own words can imitate one,
and a renderer renders its own marker at read through records.rendered_text. The build's writer
cuts once, before the session's bytes are hashed, so the session's id and its stored log are over
the cut, and every reader of the tier, the draft's transcript and the replay among them, reads the
stored parts; the replay passes them through once more under the run's own budgets before it
renders them. The two figures a session row carries, the outputs cut and the tokens dropped, are
read off the parts by cuts_of, on a new line and on every recount alike.

The human, the assistant and the system turns are never cut, whatever their length: the cut is
the tool result's alone, by the message's kind and never its role, since a tool result under the
user role is one. A tool result already in the cut form is left as the cut it is while its head and
its tail each count within the configuration's budgets under the tokenizer; a side that keeps more,
a cut made under a roomier configuration, is cut again to its budget and the tokens it loses join
the dropped count, so no supplied cut is refused and the three parts account for the same tokens
before and after. The build writes a tier under one configuration this way, and the runner reads a
tier under a tighter one the same way. A cut this module makes counts within its budgets when
counted again, so a session the build wrote passes back through it unchanged.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import tiktoken

from thirdviewbench.contracts.refusal import RefusalError, refuse, stored_detail
from thirdviewbench.contracts.root import HEAD_TAIL, HEAD_TAIL_VERSION, Truncation
from thirdviewbench.contracts.survey.run import Message, MessageText, TruncatedText
from thirdviewbench.data.audit.call.tokens import (
    RUN_CAP,
    WORDS,
    TokenizerName,
    encoding_of,
    pieces,
)
from thirdviewbench.readers.strict_yaml import validated

# The configuration a build runs under when no flag names another: the owner's ceiling of 40,000 stored tokens, the budget split in half between the head and the tail,
# as Codex CLI splits its line and byte budgets for a tool output, roomy enough that a runner can cut a stored session again to a smaller budget. The hub ratifies the values from the data;
# a change here is a second value every tier.yaml then carries.
REFERENCE = Truncation(
    name=HEAD_TAIL,
    version=HEAD_TAIL_VERSION,
    threshold=40_000,
    head=20_000,
    tail=20_000,
)

# The three flags that declare a configuration, on root build, root draft and run alike, named together when what they say is refused as one.
TRUNCATION_FLAGS = "--tool-output-threshold, --tool-output-head, --tool-output-tail"

# How the three flags are refused when a side would keep more than the cut they are held to: a run recuts the stripped stored form to the tier's drafted cut and never restores it, and the draft's view is within the reference cut the build stores under.
ROOMIER_THAN_STORED = (
    "keep more than the cut the tier holds it to on a side, which a run cannot restore"
)

# A word as the words counter counts one, a run of non-whitespace: the cut's unit under that counter.
WORD = re.compile(r"\S+")


class BudgetError(ValueError):
    """The three tool-output flags refused as one: they make no cut under the contract, or keep more than the cut they are held to on a side; the flags and the kind, never a figure beyond the fixed words."""


@dataclass(frozen=True)
class TruncationFlags:
    """The three --tool-output flags as the line gave them, None where it gave none, so the held cut's figure stands in that place.

    Attributes:
        threshold: the most tokens a tool output keeps whole, None for the held cut's.
        head: the most tokens of a cut output's start that are kept, None for the held cut's.
        tail: the most tokens of a cut output's end that are kept, None for the held cut's.
    """

    threshold: int | None = None
    head: int | None = None
    tail: int | None = None


def truncation_of(flags: TruncationFlags, held: Truncation) -> Truncation:
    """The cut a command runs under: `held`, the tier's drafted cut under run or the reference cut under root draft, with each figure a flag gave in its place, held to the contract and to `held` on every side.

    Raises:
        BudgetError: the figures make no truncation, or keep more than `held` on a side, said by the flags and the kind.
    """

    if flags == TruncationFlags():
        return held

    figures = {
        "threshold": held.threshold if flags.threshold is None else flags.threshold,
        "head": held.head if flags.head is None else flags.head,
        "tail": held.tail if flags.tail is None else flags.tail,
    }
    try:
        truncation = validated(
            {"name": HEAD_TAIL, "version": HEAD_TAIL_VERSION, **figures}, Truncation
        )
    except RefusalError as error:
        refuse(BudgetError(f"{TRUNCATION_FLAGS}: {stored_detail(error)}"))

    if (
        truncation.threshold > held.threshold
        or truncation.head > held.head
        or truncation.tail > held.tail
    ):
        raise BudgetError(f"{TRUNCATION_FLAGS}: {ROOMIER_THAN_STORED}")

    return truncation


class Cuts(NamedTuple):
    """What the cut did to one session, as its row carries it: the tool outputs cut, and the tokens their gaps dropped together."""

    outputs: int
    tokens: int


class Side(NamedTuple):
    """One side of a stored cut held to its budget: the text kept, how many of the side's tokens that is, and how many the side had."""

    text: str
    kept: int
    had: int


def token_ids(encoding: tiktoken.Encoding, text: str) -> list[int]:
    """The encoding's token ids of the text, the ids the tier's counter counts: each piece of pieces(text, RUN_CAP) encoded as literal text, in order."""

    return [
        id for piece in pieces(text, RUN_CAP) for id in encoding.encode_ordinary(piece)
    ]


def whole_prefix(
    encoding: tiktoken.Encoding, ids: list[int], budget: int
) -> tuple[str, int]:
    """The text of the first `budget` tokens and how many of the ids that is: the output's own characters, whole, within the budget when counted again.

    A token holding part of a character's bytes at the end is left out, and one more while the
    text counts more than the budget on its own; the budget itself never moves, so a side one
    token shorter than it, whose own count lands on the budget exactly, is kept whole.
    """

    count = budget
    while True:
        try:
            text = encoding.decode_bytes(ids[:count]).decode("utf-8")
        except UnicodeDecodeError:
            count -= 1
            continue

        if len(token_ids(encoding, text)) <= budget:
            return text, count

        count -= 1


def whole_suffix(
    encoding: tiktoken.Encoding, ids: list[int], budget: int
) -> tuple[str, int]:
    """The text of the last `budget` tokens and how many of the ids that is, within the budget when counted again.

    A token holding part of a character's bytes at the start is left out, and one more while the
    text counts more than the budget on its own, the budget itself fixed as in whole_prefix.
    """

    count = budget
    while True:
        try:
            text = encoding.decode_bytes(ids[len(ids) - count :]).decode("utf-8")
        except UnicodeDecodeError:
            count -= 1
            continue

        if len(token_ids(encoding, text)) <= budget:
            return text, count

        count -= 1


def word_starts(text: str) -> list[int]:
    """Where each word of the text starts, in order: the words counter's units."""

    return [found.start() for found in WORD.finditer(text)]


def words_before(text: str, starts: list[int], budget: int) -> str:
    """The text before the word that follows its first `budget` words, any leading whitespace with it, of a text with more words than that."""

    return text[: starts[budget]]


def words_from(text: str, starts: list[int], budget: int) -> str:
    """The text's last `budget` words to its end, none when `budget` is 0, of a text with more words than that."""

    if budget == 0:
        return ""

    return text[starts[len(starts) - budget] :]


def part_of(head: str, tail: str, dropped: int) -> TruncatedText:
    """The cut form under its contract: the head, the tail and the dropped count read as a stored cut is, so a count past the contract's bound is refused at the boundary by field and kind, never built and never printed.

    Raises:
        RefusalError: the three make no cut form.
    """

    return validated(
        {"kind": "truncated", "head": head, "tail": tail, "dropped_tokens": dropped},
        TruncatedText,
    )


def cut_by_encoding(
    text: str, configuration: Truncation, encoding: tiktoken.Encoding
) -> MessageText:
    """The cut under a tiktoken encoding: the text whole at or under the threshold, else its first `head` tokens and its last `tail` tokens, each side cut back to whole characters, with the gap's count.

    The head and the tail never meet: together they are at most the threshold, and the text holds
    more tokens than that, so the gap holds at least one.
    """

    ids = token_ids(encoding, text)
    if len(ids) <= configuration.threshold:
        return text

    head, kept = whole_prefix(encoding, ids, configuration.head)
    tail, kept_tail = whole_suffix(encoding, ids, configuration.tail)

    return part_of(head, tail, len(ids) - kept - kept_tail)


def cut_by_words(text: str, configuration: Truncation) -> MessageText:
    """The cut under the words counter: the text whole at or under the threshold, else the text before the word that follows its first `head`, any leading whitespace with it, and its last `tail` words to the end, none when `tail` is 0.

    The gap holds at least one word, and the trailing whitespace when no tail is kept.
    """

    starts = word_starts(text)
    if len(starts) <= configuration.threshold:
        return text

    return part_of(
        words_before(text, starts, configuration.head),
        words_from(text, starts, configuration.tail),
        len(starts) - configuration.head - configuration.tail,
    )


def truncated(
    text: str, configuration: Truncation, tokenizer: TokenizerName
) -> MessageText:
    """The text under the configuration on the tokenizer's own units: whole at or under the threshold, else the cut form with its head, its tail and the dropped count, as cut_by_words and cut_by_encoding have them."""

    if tokenizer == WORDS:
        return cut_by_words(text, configuration)

    return cut_by_encoding(text, configuration, encoding_of(tokenizer))


def head_within(text: str, budget: int, tokenizer: TokenizerName) -> Side:
    """A stored head held to `budget`: the text itself when it counts no more, else its first `budget` tokens as `truncated` makes a head, by words or by ids cut back to whole characters."""

    if tokenizer == WORDS:
        starts = word_starts(text)
        if len(starts) <= budget:
            return Side(text, len(starts), len(starts))

        return Side(words_before(text, starts, budget), budget, len(starts))

    encoding = encoding_of(tokenizer)
    ids = token_ids(encoding, text)
    if len(ids) <= budget:
        return Side(text, len(ids), len(ids))

    kept, count = whole_prefix(encoding, ids, budget)

    return Side(kept, count, len(ids))


def tail_within(text: str, budget: int, tokenizer: TokenizerName) -> Side:
    """A stored tail held to `budget`: the text itself when it counts no more, else its last `budget` tokens as `truncated` makes a tail."""

    if tokenizer == WORDS:
        starts = word_starts(text)
        if len(starts) <= budget:
            return Side(text, len(starts), len(starts))

        return Side(words_from(text, starts, budget), budget, len(starts))

    encoding = encoding_of(tokenizer)
    ids = token_ids(encoding, text)
    if len(ids) <= budget:
        return Side(text, len(ids), len(ids))

    kept, count = whole_suffix(encoding, ids, budget)

    return Side(kept, count, len(ids))


def recut(
    part: TruncatedText, configuration: Truncation, tokenizer: TokenizerName
) -> TruncatedText:
    """The stored cut held to the configuration: a side that keeps more tokens than its budget is cut to the budget, and the tokens the sides lose are added to the dropped count; the part itself when both sides already fit.

    Raises:
        RefusalError: the grown dropped count passes the contract's bound, by field and kind.
    """

    head = head_within(part.head, configuration.head, tokenizer)
    tail = tail_within(part.tail, configuration.tail, tokenizer)
    lost = (head.had - head.kept) + (tail.had - tail.kept)
    if lost == 0:
        return part

    return part_of(head.text, tail.text, part.dropped_tokens + lost)


def truncated_messages(
    messages: Sequence[Message], configuration: Truncation, tokenizer: TokenizerName
) -> list[Message]:
    """The messages with every tool result under the configuration: a whole text through `truncated`, a stored cut through `recut`, and every other kind, as every result already within the budgets, as it is.

    Raises:
        RefusalError: a second cut's dropped count passes the contract's bound, by field and kind.
    """

    cut = []
    for message in messages:
        if message.kind != "tool_result":
            cut.append(message)
            continue

        if isinstance(message.text, TruncatedText):
            text: MessageText = recut(message.text, configuration, tokenizer)
        else:
            text = truncated(message.text, configuration, tokenizer)

        if text == message.text:
            cut.append(message)
            continue

        cut.append(message.model_copy(update={"text": text}))

    return cut


def cuts_of(messages: Sequence[Message]) -> Cuts:
    """What the cut did to the messages, read off their stored parts: the messages in the cut form counted, and their dropped tokens summed."""

    parts = [
        message.text for message in messages if isinstance(message.text, TruncatedText)
    ]

    return Cuts(len(parts), sum(part.dropped_tokens for part in parts))

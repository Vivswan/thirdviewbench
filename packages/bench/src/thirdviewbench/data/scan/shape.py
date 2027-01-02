"""The shape figures: each reply's words and devices as markdown-it-py reads them, the split of its words between prose and devices, each measure's sides over the pairs that have that reply, and the paired comparisons over the pairs that have both."""

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from markdown_it import MarkdownIt
from markdown_it.token import Token

from thirdviewbench.contracts.scan import (
    Measure,
    Paired,
    Replies,
    Shape,
    Side,
    Sides,
    Threshold,
)

# The CommonMark reading with GFM tables, which the renderer's parser gives a reply too: markdown-it-py's own table rule sits off its commonmark preset until enabled.
MARKDOWN = MarkdownIt("commonmark").enable("table")

# The info word of a fence that renders as a diagram.
MERMAID = "mermaid"

# The blocks whose words sit in a table cell or a list item, where the length rule below decides prose.
CELL = frozenset({"th", "td"})
ITEM = "list_item"

# The tokens that carry their block's text whole, with no inline run under them.
VERBATIM = frozenset({"fence", "code_block", "html_block"})

# The blocks a reader meets as a device: the first of them ends the reply's opening words.
DEVICE_OPENERS = frozenset(
    {"table_open", "bullet_list_open", "ordered_list_open", "fence", "code_block"}
)

# A table cell or a list item past this many words is prose set in a device.
PROSE_CELL_WORDS = 12
PROSE_ITEM_WORDS = 15

# The share of the accepted replies a threshold sits at.
ACCEPTED_SHARE = 0.9

# Where a run of words sits: a paragraph of its own, a table cell, a list item, or another device.
type Place = Literal["prose", "cell", "item", "device"]

# The replies before and after one pair's turn.
type Pair = tuple[str, str]


@dataclass(frozen=True)
class Words:
    """One run of a reply's words: where the parser places it, and how many there are."""

    place: Place
    count: int


@dataclass(frozen=True)
class Reading:
    """A reply as the parser reads it: its runs of words in order, its tables, whether it holds a mermaid fence, and the words before its first device, None when it has none."""

    words: tuple[Words, ...]
    tables: int
    mermaid: bool
    before_first_device: int | None


@dataclass(frozen=True)
class ReplyStats:
    """One reply's shape: its words, the longest paragraph of its own, its tables, and whether it holds a diagram."""

    words: int
    longest_prose_paragraph: int
    tables: int
    mermaid: bool


@dataclass(frozen=True)
class ProseSplit:
    """One reply's words split between prose and devices, and how many came before the first device."""

    total: int
    prose: int
    device: int
    before_first_device: int


def word_count(text: str) -> int:
    """The whitespace words of the text."""

    return len(text.split())


def place_of(open_blocks: Sequence[str]) -> Place:
    """Where an inline run's words sit, by the blocks open around it with the innermost last: a cell, an item, prose under a paragraph of its own, else a device."""

    around = [block for block in open_blocks if block != "paragraph"]
    if not around:
        return "prose"

    if around[-1] in CELL:
        return "cell"

    if around[-1] == ITEM:
        return "item"

    return "device"


@dataclass
class Walk:
    """One pass over the token stream: the runs placed so far, the blocks open around the cursor with the innermost last, the open list items' own words, and the figures gathered on the way."""

    words: list[Words] = field(default_factory=list)
    open_blocks: list[str] = field(default_factory=list)
    items: list[int] = field(default_factory=list)
    tables: int = 0
    mermaid: bool = False
    before_first_device: int | None = None

    def note(self, token: Token) -> None:
        """The figures a token moves: the words before the first device, a table, a mermaid fence."""

        if token.type in DEVICE_OPENERS and self.before_first_device is None:
            self.before_first_device = sum(run.count for run in self.words)

        if token.type == "table_open":
            self.tables += 1

        if token.type == "fence" and token.info.split()[:1] == [MERMAID]:
            self.mermaid = True

    def place(self, token: Token) -> None:
        """The token's words placed: a verbatim block's as device, a list item's gathered until the item closes, any other inline run's by the blocks open around it."""

        if token.type in VERBATIM:
            self.words.append(Words("device", word_count(token.content)))
        elif token.type == "inline" and place_of(self.open_blocks) == "item":
            self.items[-1] += word_count(token.content)
        elif token.type == "inline":
            self.words.append(
                Words(place_of(self.open_blocks), word_count(token.content))
            )
        elif token.type == "list_item_open":
            self.items.append(0)
            self.open_blocks.append(ITEM)
        elif token.type == "list_item_close":
            self.words.append(Words("item", self.items.pop()))
            self.open_blocks.pop()
        elif token.nesting == 1:
            self.open_blocks.append(token.type.removesuffix("_open"))
        elif token.nesting == -1:
            self.open_blocks.pop()


def reading_of(text: str) -> Reading:
    """The reply as one pass over markdown-it-py's token stream reads it."""

    walk = Walk()
    for token in MARKDOWN.parse(text):
        walk.note(token)
        walk.place(token)

    return Reading(
        tuple(walk.words), walk.tables, walk.mermaid, walk.before_first_device
    )


def reply_stats(text: str) -> ReplyStats:
    """The reply's shape, as the scripts measured a reply before and after a correction."""

    reading = reading_of(text)
    prose = [run.count for run in reading.words if run.place == "prose"]

    return ReplyStats(
        words=word_count(text),
        longest_prose_paragraph=max(prose, default=0),
        tables=reading.tables,
        mermaid=reading.mermaid,
    )


def is_prose(run: Words) -> bool:
    """Whether a run of words reads as prose: a paragraph of its own, or a cell or an item long enough to be one."""

    if run.place == "cell":
        return run.count > PROSE_CELL_WORDS

    if run.place == "item":
        return run.count > PROSE_ITEM_WORDS

    return run.place == "prose"


def prose_split(text: str) -> ProseSplit:
    """The reply's words split between prose and devices, and the words before its first device, all of them when it has none."""

    reading = reading_of(text)
    prose = sum(run.count for run in reading.words if is_prose(run))
    device = sum(run.count for run in reading.words if not is_prose(run))
    before_first = reading.before_first_device
    if before_first is None:
        before_first = prose + device

    return ProseSplit(word_count(text), prose, device, before_first)


def side_of(values: Sequence[float]) -> Side | None:
    """One side of a measure, None over no reply."""

    if not values:
        return None

    return Side(median=statistics.median(values), least=min(values), most=max(values))


def measure_of(before: Sequence[float], after: Sequence[float]) -> Measure:
    """A measure over the paired pairs, before and after, and the pairs that went down."""

    fewer = sum(1 for b, a in zip(before, after, strict=True) if a < b)

    return Measure(before=side_of(before), after=side_of(after), fewer_after=fewer)


def threshold_of(before: Sequence[float], after: Sequence[float]) -> Threshold | None:
    """The 90th percentile of the measure over the accepted replies, and the failing replies above it, None over no pair."""

    if not after:
        return None

    accepted = sorted(after)
    line = accepted[math.ceil(ACCEPTED_SHARE * len(accepted)) - 1]

    return Threshold(
        accepted_90th=line, failing_above=sum(1 for b in before if b > line)
    )


def prose_share(splits: Sequence[ProseSplit]) -> float | None:
    """The median of prose words over words across the replies, None over none."""

    if not splits:
        return None

    return statistics.median(split.prose / max(split.total, 1) for split in splits)


def replies_of(replies_before: Sequence[str], replies_after: Sequence[str]) -> Replies:
    """The reply figures each side on its own: over every reply before a kept pair's turn, and over every reply after one."""

    before = [reply_stats(reply) for reply in replies_before]
    after = [reply_stats(reply) for reply in replies_after]

    return Replies(
        with_reply_before=len(before),
        with_reply_after=len(after),
        words=Sides(
            before=side_of([s.words for s in before]),
            after=side_of([s.words for s in after]),
        ),
        longest_prose_paragraph=Sides(
            before=side_of([s.longest_prose_paragraph for s in before]),
            after=side_of([s.longest_prose_paragraph for s in after]),
        ),
        tables_before=sum(1 for s in before if s.tables > 0),
        tables_after=sum(1 for s in after if s.tables > 0),
        mermaid_after=sum(1 for s in after if s.mermaid),
    )


def paired_of(pairs: Sequence[Pair]) -> Paired:
    """The paired figures over the pairs with a reply on both sides."""

    before = [prose_split(reply) for reply, _ in pairs]
    after = [prose_split(reply) for _, reply in pairs]

    return Paired(
        pairs=len(pairs),
        total_words=measure_of([s.total for s in before], [s.total for s in after]),
        prose_words=measure_of([s.prose for s in before], [s.prose for s in after]),
        device_words=measure_of([s.device for s in before], [s.device for s in after]),
        words_before_first_device=measure_of(
            [s.before_first_device for s in before],
            [s.before_first_device for s in after],
        ),
        words_threshold=threshold_of(
            [s.total for s in before], [s.total for s in after]
        ),
        prose_threshold=threshold_of(
            [s.prose for s in before], [s.prose for s in after]
        ),
        prose_share_before=prose_share(before),
        prose_share_after=prose_share(after),
    )


def shape_of(
    replies_before: Sequence[str], replies_after: Sequence[str], pairs: Sequence[Pair]
) -> Shape:
    """The shape figures: the sides on their own over the replies each side has, and the paired comparisons over the pairs with both."""

    return Shape(
        replies=replies_of(replies_before, replies_after), paired=paired_of(pairs)
    )

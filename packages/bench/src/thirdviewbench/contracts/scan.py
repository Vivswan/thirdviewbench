"""The keyword scan's records: a session log's line as the scan reads it, hits.tsv's row, pairs.tsv's row with the hand labels' columns beside it, the labels file's row by position, and report.json over the kept pairs, figures alone.

The log line is the boundary: every field a downstream model constrains is validated there,
strictly and with the same bound, so no record past it can fail a later model.
"""

from typing import Annotated, Literal, Self

from pydantic import (
    ConfigDict,
    Discriminator,
    Field,
    RootModel,
    Tag,
    model_validator,
)

from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    ContractMeta,
    ContractRules,
    JsonObject,
    Reason,
    RuleError,
    Text,
    listed,
    ordinals,
)
from thirdviewbench.contracts.root import SAFE_COUNT, Count, Timestamp
from thirdviewbench.contracts.sessions import HarnessSessionId, LogFormat

# What a line break becomes in the hit list's prefix column, plain ASCII, so a turn stays one row of the TSV.
NEWLINE_MARK = " [nl] "

# How many characters of a turn the prefix holds, counted before the line breaks are marked.
PREFIX_CHARS = 500

# A root's label as --root gives it, the root column of both tables: a word, never a path.
LABEL = r"^[a-z0-9][a-z0-9_-]*$"

# A cell of either table: anything but a tab or a line break, so a row stays one line.
CELL = r"^[^\t\r\n]*$"

# The first 8 characters of a session file's name, the key every row names a session by.
SESSION8 = r"^[^\t\r\n]{1,8}$"

# The first 8 characters of a turn's uuid.
UUID8 = r"^[0-9a-f]{8}$"

# A pair's utterance hash: the first 12 hex digits of the sha1 over the normalised text.
UTTERANCE_HASH = r"^[0-9a-f]{12}$"

# The columns a labels row is read by, its first nine: set, n, root, session8, turn_uuid8, turn_idx, one the scan never reads, pushback, object. The reader's own columns follow them, and a file with no header row has these nine alone.
LABEL_COLUMNS = 9

# The one population every figure of the report is read over: the rows pairs.tsv keeps.
POPULATION = "pairs"

Cell = Annotated[str, Field(pattern=CELL), TEXT_RULE]
Label = Annotated[str, Field(pattern=LABEL), TEXT_RULE]
Session8 = Annotated[str, Field(pattern=SESSION8), TEXT_RULE]
Uuid8 = Annotated[str, Field(pattern=UUID8), TEXT_RULE]
Share = Annotated[float, Field(ge=0, le=1)]
Ratio = Annotated[float, Field(ge=0)]

# How a turn was located, in the pack's words: the walk locates each turn exactly, pfull; the two shorter prefix matches are values the column's readers know.
Match = Literal["pfull", "p80", "p40"]


class LogReason(Reason):
    """Why a line of a log is refused beyond its shape: under generic a tool block of no tool; under any format a usage whose fields sum past the largest count."""

    TOOL_UNNAMED = "block {0} is a tool block without a name"
    USAGE_PAST_COUNT = "sums its token fields past the largest count"


listed(LogReason)


class Block(Contract):
    """One block of a message's content list, as the scan reads it: the text blocks count, every other block passes."""

    model_config = ConfigDict(extra="allow", strict=True)
    __pydantic_extra__: JsonObject = Field(init=False)

    type: Text = Field(description="The block's type; text is the one read.")
    text: Text | None = Field(default=None, description="A text block's text.")


class GenericBlock(Block):
    """A block of a generic row's content: a text block counts, a tool block carries its tool's name, which the row's rule holds it to, and every other block passes."""

    name: Text | None = Field(
        default=None, description="A tool block's tool, which no tool block is without."
    )


class Usage(Contract):
    """A reply's token usage: the three fields whose sum is the context size the reply was written at, each a count, zero when absent or null."""

    model_config = ConfigDict(extra="allow", strict=True)
    __pydantic_extra__: JsonObject = Field(init=False)

    input_tokens: Count | None = Field(default=None, description="The uncached input.")
    cache_read_input_tokens: Count | None = Field(
        default=None, description="The input read from the cache."
    )
    cache_creation_input_tokens: Count | None = Field(
        default=None, description="The input written to the cache."
    )

    @model_validator(mode="after")
    def context_is_a_count(self) -> Usage:
        """The three fields' sum, the context size every reader of the usage computes, is a count itself: a sum past the largest count is refused here, at the first field, before any arithmetic downstream meets it."""

        read = self.cache_read_input_tokens or 0
        written = self.cache_creation_input_tokens or 0
        if (self.input_tokens or 0) + read + written > SAFE_COUNT:
            raise RuleError(("input_tokens",), LogReason.USAGE_PAST_COUNT)

        return self


class Message(Contract):
    """A line's message, as the scan reads it: its content, its usage and its model; every other key passes."""

    model_config = ConfigDict(extra="allow", strict=True)
    __pydantic_extra__: JsonObject = Field(init=False)

    content: Text | list[Block] | None = Field(
        default=None,
        description="The text, or the blocks of which the text ones count.",
    )
    usage: Usage | None = Field(default=None, description="A reply's token usage.")
    model: Text | None = Field(default=None, description="A reply's model.")


class UserLine(Contract):
    """A user line of a log: the reader's own turn, a meta line or a tool result, with the identity every reader turn carries; every other key passes."""

    model_config = ConfigDict(extra="allow", strict=True)
    __pydantic_extra__: JsonObject = Field(init=False)

    type: Literal["user"] = Field(description="The line's type.")
    uuid: HarnessSessionId = Field(
        description="The turn's uuid, lowercase hex in its five groups: the key reader turns are kept once by, and the source of the pairs' uuid prefix."
    )
    timestamp: Timestamp = Field(
        description="The turn's timestamp as the log spells it, RFC 3339 with its time zone, so the fold's arithmetic reads every one alike, and one cell of the hit list, since the form holds no tab or line break."
    )
    is_meta: bool = Field(
        default=False,
        alias="isMeta",
        description="True on a line the harness wrote under the user's role.",
    )
    message: Message | None = Field(default=None, description="The turn's message.")


class OtherLine(Contract):
    """Any line of a log but a user line: a reply, a summary, a snapshot, by its type and its message alone; every other key passes."""

    model_config = ConfigDict(extra="allow", strict=True)
    __pydantic_extra__: JsonObject = Field(init=False)

    type: Text = Field(description="The line's type; assistant is the one read.")
    message: Message | None = Field(default=None, description="A reply's message.")


# Above the union it tags, which names it.
def line_kind(document: object) -> str:
    """The tag a log line takes in the union: user for a mapping whose type says so, other for everything else."""

    if isinstance(document, dict) and document.get("type") == "user":
        return "user"

    return "other"


class LogLine(
    ContractRules,
    RootModel[
        Annotated[
            Annotated[UserLine, Tag("user")] | Annotated[OtherLine, Tag("other")],
            Discriminator(line_kind),
        ]
    ],
    metaclass=ContractMeta,
):
    """One line of a Claude Code session log as the scan reads it: a user line with its identity, or any other line by its type, told apart by the type the line itself gives, so a user line without its identity is refused and never read as another kind."""


class GenericMessage(Contract):
    """A generic row's message when it is an object: its content, its id, by which split replies join, its usage and its model; every other key passes."""

    model_config = ConfigDict(extra="allow", strict=True)
    __pydantic_extra__: JsonObject = Field(init=False)

    id: Text | None = Field(default=None, description="The message's id.")
    content: Text | list[GenericBlock | Text] | None = Field(
        default=None,
        description="The text, or the blocks of which the text ones and the bare strings count.",
    )
    usage: Usage | None = Field(default=None, description="A reply's token usage.")
    model: Text | None = Field(default=None, description="A reply's model.")


class GenericRow(Contract):
    """A row of a generic role-and-message JSONL: its kind by type else role, its words under one of four spellings, the message as an object or as text, the content or the text on the row; every other key passes."""

    model_config = ConfigDict(extra="allow", strict=True)
    __pydantic_extra__: JsonObject = Field(init=False)

    type: Text | None = Field(default=None, description="The row's kind, read first.")
    role: Text | None = Field(
        default=None, description="The row's kind where it has no type."
    )
    id: Text | None = Field(
        default=None,
        description="The row's id, by which split replies join where the content sits on the row.",
    )
    message: GenericMessage | Text | None = Field(
        default=None, description="The message as an object, or as its text."
    )
    content: Text | list[GenericBlock | Text] | None = Field(
        default=None, description="The content on the row itself."
    )
    text: Text | None = Field(default=None, description="The text on the row itself.")
    usage: Usage | None = Field(
        default=None, description="A reply's usage where the content sits on the row."
    )

    @property
    def kind(self) -> str | None:
        """The row's kind: its type, else its role."""

        return self.type if self.type is not None else self.role

    def words(
        self,
    ) -> tuple[str | list[GenericBlock | str] | None, str | None, Usage | None]:
        """The row's content, the id its replies join by and its usage, from the first of the four spellings the row carries: the message key, the content key, the text key; nothing from a row without words."""

        if "message" in self.model_fields_set:
            if isinstance(self.message, GenericMessage):
                return self.message.content, self.message.id, self.message.usage

            return self.message, None, None

        if "content" in self.model_fields_set:
            return self.content, self.id, self.usage

        return self.text, None, None

    @model_validator(mode="after")
    def every_tool_block_names_its_tool(self) -> Self:
        """Refuse a tool block whose name is absent or null, by the block's position under the spelling the row's words take, as the worker refuses it: a call of no tool is a block neither reader passes."""

        place = (
            ("message", "content")
            if "message" in self.model_fields_set
            else ("content",)
        )
        content, _, _ = self.words()
        if not isinstance(content, list):
            return self

        for ordinal, block in ordinals(content):
            if (
                isinstance(block, GenericBlock)
                and block.type == "tool_use"
                and block.name is None
            ):
                raise RuleError(place, LogReason.TOOL_UNNAMED, ordinal)

        return self


class GenericTimedRow(GenericRow):
    """A row the scan keeps, a user's or an assistant's, with the zoned timestamp the fold and the weeks need, which the row must carry since the adapter derives the uuid but no time."""

    timestamp: Timestamp = Field(
        description="The row's timestamp, RFC 3339 with its time zone, so the fold's arithmetic reads every one alike, and one cell of the hit list, since the form holds no tab or line break."
    )


class GenericUserLine(GenericTimedRow):
    """A user row of a generic log: the reader's turn."""


class GenericReplyLine(GenericTimedRow):
    """An assistant row of a generic log: a reply, or one part of a reply split over rows sharing a message id."""


class GenericOtherLine(Contract):
    """A row of a generic log of any other kind, which passes unread, as the worker passes it: a mapping of any keys, its content held to no typing and no block rule."""

    model_config = ConfigDict(extra="allow", strict=True)
    __pydantic_extra__: JsonObject = Field(init=False)


# Above the union it tags, which names it.
def generic_kind(document: object) -> str:
    """The tag a generic row takes in the union: user or assistant for a mapping whose type says so, its role when the type is absent or null, other for everything else. The worker reads the kind by the same rule."""

    if not isinstance(document, dict):
        return "other"

    kind = document.get("type")
    if kind is None:
        kind = document.get("role")
    if kind in ("user", "assistant"):
        return kind

    return "other"


class GenericLine(
    ContractRules,
    RootModel[
        Annotated[
            Annotated[GenericUserLine, Tag("user")]
            | Annotated[GenericReplyLine, Tag("assistant")]
            | Annotated[GenericOtherLine, Tag("other")],
            Discriminator(generic_kind),
        ]
    ],
    metaclass=ContractMeta,
):
    """One row of a generic log as the scan reads it: a user row or an assistant row with its timestamp, or any other row, told apart by the kind the row itself gives."""


# The line contract of each format adapter, by which read_log validates a line.
LINE_CONTRACTS: dict[LogFormat, type[LogLine | GenericLine]] = {
    "claude-code": LogLine,
    "generic": GenericLine,
}


class HitRow(Contract):
    """One row of hits.tsv: a reader turn whose text holds a keyword, by its identifiers and its marked prefix, the one place a turn's text is written."""

    model_config = ConfigDict(extra="forbid")

    timestamp: Cell = Field(description="The turn's timestamp as the log spells it.")
    root: Label = Field(
        description="The root's label as --root gave it, never its path."
    )
    session: Cell = Field(
        description="The log's session key whole: a Claude Code log's file name without its suffix, which that harness spells from the session id, or a generic log's uuid5."
    )
    keys: Cell = Field(
        description="The keywords the turn holds, comma-joined in the keywords file's order."
    )
    prefix: Cell = Field(
        description="The turn's first PREFIX_CHARS characters, the reminders cut, each line break NEWLINE_MARK and each tab a space."
    )


class PairRow(Contract):
    """One row of pairs.tsv, thirteen columns in the pack's order less its project: a reader's own turn kept after the relay judgement and the fold, by identifiers and counts, then the hand labels' four columns.

    The label columns are empty without --labels or for a turn no label names.
    """

    model_config = ConfigDict(extra="forbid")

    timestamp: Cell = Field(description="The hit's timestamp.")
    root: Label = Field(description="The hit's root label.")
    session: Cell = Field(description="The hit's session key whole.")
    turn_idx: Count = Field(
        description="The turn's index among the log's user and assistant lines, from zero."
    )
    turn_uuid8: Uuid8 = Field(description="The first 8 characters of the turn's uuid.")
    utterance_hash: Annotated[str, Field(pattern=UTTERANCE_HASH), TEXT_RULE] = Field(
        description="The hash of the turn's normalised text, shared by its copies."
    )
    match: Match = Field(description="How the turn was located: pfull, exactly.")
    copies: Annotated[int, Field(ge=1)] = Field(
        description="The rows folded into this one, itself included."
    )
    keys: Cell = Field(description="The hit's keys.")
    set: Cell = Field(description="The label's set, empty when unlabelled.")
    n: Cell = Field(
        description="The label's number within its set, empty when unlabelled."
    )
    pushback: Cell = Field(
        description="The label's pushback verdict, empty when unlabelled."
    )
    object: Cell = Field(description="The label's object, empty when unlabelled.")


class LabelRow(Contract):
    """One row of the reader's labels file, read by position: the set and the number that name the label, the key of the turn, and the two verdicts."""

    model_config = ConfigDict(extra="forbid")

    set: Cell = Field(description="Column 1: the set the label belongs to.")
    n: Cell = Field(description="Column 2: the label's number within its set.")
    root: Label = Field(description="Column 3: the turn's root label.")
    session8: Session8 = Field(description="Column 4: the turn's session prefix.")
    turn_uuid8: Uuid8 = Field(description="Column 5: the turn's uuid prefix.")
    turn_idx: Count = Field(description="Column 6: the turn's index.")
    pushback: Cell = Field(description="Column 8: the pushback verdict, yes or no.")
    object: Cell = Field(
        description="Column 9: what was pushed back on, reply or artifact."
    )


class Relay(Contract):
    """The phrase rows dropped as relays, by the rule that dropped each: a turn an agent or the harness sent as the reader."""

    model_config = ConfigDict(extra="forbid")

    subagent_transcript: Count = Field(
        description="In an agent-* log, where the human never types."
    )
    sender_tag: Count = Field(description="Carrying one of the harness's own tags.")
    role_opener: Count = Field(description="Opening by assigning the reader a role.")
    first_turn: Count = Field(
        description="The first reader turn of its log, a brief with nothing before it."
    )


class Counts(Contract):
    """The counts over the chain: what the walk read and refused, what the phrases selected, what the judgement kept, what the fold merged, and the kept pairs by week and by keyword."""

    model_config = ConfigDict(extra="forbid")

    logs: Count = Field(description="The session logs under the roots.")
    logs_refused: Count = Field(
        description="Of them, the logs that could not be read at all."
    )
    lines_refused: Count = Field(
        description="The lines refused at their place in a log that was read, no JSON or outside the line contract, the log's other lines kept."
    )
    user_turns: Count = Field(description="The reader turns seen, each uuid once.")
    hits: Count = Field(
        description="Of them, the turns holding a keyword, the rows of hits.tsv."
    )
    phrase_rows: Count = Field(
        description="Of the hits, the rows whose marked prefix holds a selection phrase."
    )
    relay: Relay = Field(description="The phrase rows dropped as relays, by rule.")
    located: Count = Field(
        description="The phrase rows judged the reader's own, before the fold."
    )
    pairs: Count = Field(description="The rows of pairs.tsv, after the fold.")
    folded_copies: Count = Field(description="The located rows folded as copies.")
    folded_resends: Count = Field(description="The located rows folded as resends.")
    corrected_again: Count = Field(
        description="The pairs whose next reader turn holds a next-turn term."
    )
    per_week: dict[Text, Count] = Field(
        description="The pairs per ISO week, YYYY-Www, weeks with none left out."
    )
    per_keyword: list[Count] = Field(
        description="The pairs with a reply before whose marked prefix holds each keyword, in the keywords file's order, as ctx.py tallied its terms."
    )


class Side(Contract):
    """One side of a reply measure: its median, its least and its most over the replies measured."""

    model_config = ConfigDict(extra="forbid")

    median: float = Field(description="The median.")
    least: float = Field(description="The smallest value.")
    most: float = Field(description="The largest value.")


class Sides(Contract):
    """A reply measure before and after the pairs' turns, each side over the pairs that have that reply, the two sides measured apart."""

    model_config = ConfigDict(extra="forbid")

    before: Side | None = Field(
        description="Over the replies before the turns, None with no pair that has one."
    )
    after: Side | None = Field(
        description="Over the replies after the turns, None with no pair that has one."
    )


class Measure(Contract):
    """A reply measure before and after the pairs' turns over the pairs that have both replies, and how many of them went down."""

    model_config = ConfigDict(extra="forbid")

    before: Side | None = Field(
        description="Over the replies before, None with no paired pair."
    )
    after: Side | None = Field(
        description="Over the replies after, None with no paired pair."
    )
    fewer_after: Count = Field(description="The pairs whose after is below its before.")


class Threshold(Contract):
    """A line between the accepted replies and the failing ones, drawn on one measure over the paired pairs."""

    model_config = ConfigDict(extra="forbid")

    accepted_90th: float = Field(
        description="The 90th percentile of the measure over the replies after the turns."
    )
    failing_above: Count = Field(
        description="The replies before the turns whose measure is above it."
    )


class Replies(Contract):
    """The reply figures each side on its own: every pair with a reply before counts on the before side, every pair with a reply after on the after side."""

    model_config = ConfigDict(extra="forbid")

    with_reply_before: Count = Field(
        description="The pairs with a reply before their turn."
    )
    with_reply_after: Count = Field(
        description="The pairs with a reply after their turn."
    )
    words: Sides = Field(description="Whitespace words.")
    longest_prose_paragraph: Sides = Field(
        description="Words in the longest paragraph that is no list, table, heading, quote or fence."
    )
    tables_before: Count = Field(description="The replies before holding a table.")
    tables_after: Count = Field(description="The replies after holding a table.")
    mermaid_after: Count = Field(
        description="The replies after holding a mermaid fence."
    )


class Paired(Contract):
    """The paired figures over the pairs with a reply on both sides: each measure's medians and the pairs that fell, the thresholds, and the prose share."""

    model_config = ConfigDict(extra="forbid")

    pairs: Count = Field(description="The pairs with a reply on both sides.")
    total_words: Measure = Field(description="Whitespace words.")
    prose_words: Measure = Field(
        description="Words in prose paragraphs, and in a table cell or list item long enough to be prose."
    )
    device_words: Measure = Field(
        description="Words in tables, lists, headings, quotes, code blocks and HTML blocks, the long cells and items apart."
    )
    words_before_first_device: Measure = Field(
        description="Words before the first table, list or code block, all of them when there is none."
    )
    words_threshold: Threshold | None = Field(
        description="The threshold on words, None with no paired pair."
    )
    prose_threshold: Threshold | None = Field(
        description="The threshold on prose words, None with no paired pair."
    )
    prose_share_before: Ratio | None = Field(
        description="The median of prose words over words before, None with no paired pair; the two counts split words differently, so the ratio may pass one."
    )
    prose_share_after: Ratio | None = Field(
        description="The median of prose words over words after, None with no paired pair, past one as before."
    )


class Shape(Contract):
    """The shape figures over the kept pairs: the two sides on their own, and the paired comparisons."""

    model_config = ConfigDict(extra="forbid")

    replies: Replies = Field(description="Each side over the pairs that have it.")
    paired: Paired = Field(description="Over the pairs that have both.")


class Buckets(Contract):
    """Context sizes counted into four ranges of tokens."""

    model_config = ConfigDict(extra="forbid")

    under_100k: Count = Field(description="Below 100,000.")
    from_100k: Count = Field(description="From 100,000 below 300,000.")
    from_300k: Count = Field(description="From 300,000 below 600,000.")
    from_600k: Count = Field(description="From 600,000 up.")


class Distribution(Contract):
    """The context sizes of a set of replies: how many, their median and range, and the buckets."""

    model_config = ConfigDict(extra="forbid")

    replies: Count = Field(description="The replies measured.")
    median: float | None = Field(description="The median size, None with no reply.")
    least: Count | None = Field(description="The smallest size, None with no reply.")
    most: Count | None = Field(description="The largest size, None with no reply.")
    buckets: Buckets = Field(description="The sizes by range.")


class ContextReport(Contract):
    """The context figures: the reply before each kept pair's turn against the base rate of every reply in the logs that hold a kept pair, each share drawn at 300,000 tokens as the scripts drew it."""

    model_config = ConfigDict(extra="forbid")

    failing: Distribution = Field(
        description="The reply before each kept pair's turn, where there is one."
    )
    failing_over_300k: Share | None = Field(
        description="The share of the failing replies above 300,000 tokens, 300,000 itself below the line, None with no reply."
    )
    sessions: Count = Field(description="The logs holding a kept pair.")
    all_replies: Distribution = Field(
        description="Every reply with text and a usage in those logs."
    )
    all_replies_from_300k: Share | None = Field(
        description="The share of all those replies at 300,000 tokens or more, None with no reply."
    )


class SetCheck(Contract):
    """How one set of the labels file came through the selection."""

    model_config = ConfigDict(extra="forbid")

    rows: Count = Field(description="The set's labels.")
    kept: Count = Field(description="Of them, the turns kept as pairs.")
    folded: Count = Field(description="Of them, the turns folded into another pair.")
    absent: Count = Field(description="Of them, the turns not among the located rows.")
    pairs_outside: Count = Field(description="The kept pairs the set does not name.")


class Labels(Contract):
    """The check of the labels against the selection: each set's fate, and the kept pairs by what their labels say."""

    model_config = ConfigDict(extra="forbid")

    sets: dict[Text, SetCheck] = Field(description="Per set, by its name in the file.")
    pairs_by_category: dict[Text, Count] = Field(
        description="The kept pairs per reading of their label: confirmed reply pushback, artifact pushback, not a pushback, unlabelled, or another pushback verdict as the file spells it."
    )


class ScanReport(Contract):
    """report.json: the counts over the chain, then the shape, context and labels figures, every one read over the one population the file names, the rows pairs.tsv keeps, numbers alone and never a turn's text."""

    model_config = ConfigDict(extra="forbid")

    population: Literal["pairs"] = Field(
        description="The one selection every figure below is read over: the rows pairs.tsv keeps after the relay judgement and the fold, never the pack's five per-script selections."
    )
    counts: Counts = Field(description="The counts over the chain.")
    shape: Shape = Field(description="The shape figures over the pairs.")
    context: ContextReport = Field(description="The context figures over the pairs.")
    labels: Labels | None = Field(
        description="The labels check, None without --labels."
    )

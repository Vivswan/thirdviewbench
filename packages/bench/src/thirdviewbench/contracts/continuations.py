"""The continuations' prompts file: ContinuePrompts, the --prompts FILE of root continue, and the tier file's spec read off it.

The file holds, per style of the closed set, the harness's own compaction prompt edited in
place to ask for no final outcome, with its provenance (the product, its version, where the
text was read from and the sha256 of the untouched original) and the headings the prompt fixes
in its output, and one reviewer prompt for every style. The file is given by --prompts and
read by path through the shared loader of the question sets. tier.yaml pins, per style,
prompt_hash over the prompt's text as loaded, utf-8 with its one trailing newline, beside the
product and its version, and each continuations table carries the spec it was written under in
its own metadata, so root check holds a table to the tier file. HeldContinuation is the record of a session root continue held back,
kept under the work folder beside the table.
"""

import hashlib
import re
from collections.abc import Sequence
from string import Formatter
from typing import Annotated, ClassVar, Literal, Self

from markdown_it import MarkdownIt
from markdown_it.token import Token
from pydantic import ConfigDict, Field, Strict, model_validator
from pydantic.functional_validators import AfterValidator

from thirdviewbench.contracts.refusal import (
    Contract,
    Reason,
    RuleError,
    SetContract,
    Text,
    listed,
)
from thirdviewbench.contracts.root import (
    LINE_BREAKS,
    STYLES,
    CompactionPrompt,
    ContinuationSpec,
    Count,
    Hash,
    Line,
    ModelId,
    NonEmpty,
    SessionId,
    SourceName,
    Style,
    Timestamp,
)
from thirdviewbench.contracts.store import Checkpoint, Positive

# A line break as CommonMark reads one, CRLF, CR or LF: the one line table the prompt's heading rule, the compactor's heading checks and the parser's token maps share; str.splitlines would count a form feed or a line separator too and shift the maps.
LINE_BREAK = re.compile(r"\r\n|\r|\n")

# Leading `#` marks with the space after them, a heading's ATX marks.
HASH_MARKS = re.compile(r"^#+\s*")

# The CommonMark parser that reads a heading's inline marks, and the checkpoint's Markdown headings in the compactor.
COMMONMARK = MarkdownIt("commonmark")

# The inline tokens that are decoration alone, the bold and emphasis wrappers; every other token carries words.
EMPHASIS_WRAPPERS = frozenset({"strong_open", "strong_close", "em_open", "em_close"})

# One trailing colon or period after a heading's words.
TRAILING_MARK = re.compile(r"[.:]$")


class PromptReason(Reason):
    """Every reason a prompts file is refused for by a rule beyond its fields' shapes, each one fixed sentence."""

    PLACEHOLDER = "carries a field a format fill would take"
    CARRIAGE_RETURN = "carries a carriage return"
    NOT_ONE_NEWLINE = "does not end with one newline"
    HEADING_AGAIN = "names a heading twice"
    HEADING_NOT_IN_PROMPT = "names a heading that opens no line of the style's prompt"


listed(PromptReason)


def fills_a_field(text: str) -> bool:
    """Whether the text holds a field a format fill would read, by the formatter's own parser: a named field, which format_map fills, or a numbered or an empty one, which it raises on, with or without a conversion or a format spec.

    A prompt is sent as it is and never filled, so the parser decides what a fill would touch and
    nothing more: an escaped brace pair is a literal brace, and a text the parser cannot read, a
    lone brace in prose, holds no field past the ones read before it, a field after the lone
    brace included, which no fill would reach either.
    """

    fields: list[str] = []
    try:
        for _, field, _, _ in Formatter().parse(text):
            if field is not None:
                fields.append(field)
    except ValueError:
        pass

    return bool(fields)


def prompt_text(text: str) -> str:
    """The text when it is a prompt as sent: no field a fill would take, no carriage return, and one trailing newline with no line break before it, so the hash a row names is the hash of the bytes on the wire.

    Raises:
        RuleError: a field, a carriage return, or an end other than one newline.
    """

    if fills_a_field(text):
        raise RuleError((), PromptReason.PLACEHOLDER)

    if "\r" in text:
        raise RuleError((), PromptReason.CARRIAGE_RETURN)

    if not text.endswith("\n") or text[-2:-1] in ("", *LINE_BREAKS):
        raise RuleError((), PromptReason.NOT_ONE_NEWLINE)

    return text


# A prompt as the file holds it and a call sends it: non-blank, one trailing newline, no field to fill.
PromptText = Annotated[NonEmpty, AfterValidator(prompt_text)]


def prompt_hash(text: str) -> str:
    """The sha256 hex of a prompt's text in utf-8, as loaded: what tier.yaml's continuation spec pins per style and for the reviewer, which root continue holds a style's rows current by."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def as_written(token: Token) -> str:
    """The inline token's words as the key keeps them: a code span with its backticks, else the token's content, CommonMark's reading of a text (an escape or an entity decoded)."""

    if token.type == "code_inline":
        return f"{token.markup}{token.content}{token.markup}"

    return token.content


def heading_key(line: str) -> str:
    """The line's heading key: CommonMark's reading of its words, the numbering kept, after the markdown decoration is removed.

    The decoration: leading `#` marks, the bold and emphasis wrapper tokens of markdown-it-py's
    inline parse (strong_open, strong_close, em_open, em_close), one trailing colon or period,
    and the surrounding whitespace. Every other inline token stays by its type: a code span with
    its backticks, a text as CommonMark reads it (an escape or an entity decoded, an intraword
    mark kept), raw HTML, a link's text. The words stay as written otherwise, case included, and
    a numbering `1.` stays and must match.

    The one function the prompt contract, stage 1 and stage 2 read a heading by, so an escape
    decoded on the prompt's side is decoded on the output's side too and the keys compare
    equal. The inline precedence (a code span before a run, an escaped mark, a run inside a run)
    is the parser's, never read here by hand. The hash marks are the rule's own strip, since the
    block parser would read a numbered heading as a list item and drop its numbering.
    """

    words = HASH_MARKS.sub("", line.strip())
    inline = COMMONMARK.parseInline(words)
    children = inline[0].children if inline else None
    read = "".join(
        as_written(token)
        for token in children or ()
        if token.type not in EMPHASIS_WRAPPERS
    )

    return TRAILING_MARK.sub("", read).strip()


def opens_with(key: str, wanted: str) -> bool:
    """Whether a heading line's key opens with a wanted key whole: alone, or followed by a character that is no letter or digit.

    So a heading is never read inside a longer word, and its content may follow it on its line;
    the one test the prompt contract and stage 1's heading check share.
    """

    if not key.startswith(wanted):
        return False

    rest = key[len(wanted) :]

    return rest == "" or not rest[0].isalnum()


def lines_of(text: str) -> list[str]:
    """The text's lines on CommonMark's line breaks, CRLF, CR or LF, the line table the parser's token maps count in, so a form feed or a line separator stays inside its line as the parser keeps it."""

    return LINE_BREAK.split(text)


def heading_keys(text: str, wanted: Sequence[str]) -> list[str]:
    """The heading keys of a text, in order: for each line outside a code block, the wanted key its key opens with, a listed heading's for the contract and stage 1, a carried heading's for stage 2, else its own key when a CommonMark heading spans the line.

    The one reading of a text every heading check makes. A line opening with a wanted key is
    carried as that key, the rest of the line being the section's content a reviewer may edit,
    so a heading returned as plain words is kept the way a listed heading is matched under any
    decoration; a fenced or indented code line is a heading of no kind, listed or not. An ATX
    heading is its one line and a Setext heading every line of its text before the underline;
    the lines are lines_of's, the parser's own table.
    """

    lines = lines_of(text)
    tokens = COMMONMARK.parse(text)
    marked: set[int] = set()
    coded: set[int] = set()
    for index, token in enumerate(tokens):
        if token.type in ("fence", "code_block") and token.map is not None:
            coded.update(range(token.map[0], token.map[1]))

        if token.type != "heading_open":
            continue

        # The inline token after the opener maps the heading's content lines alone; the opener's map takes in a Setext underline.
        span = tokens[index + 1].map or token.map
        if span is not None:
            marked.update(range(span[0], span[1]))

    keys: list[str] = []
    for number, line in enumerate(lines):
        if number in coded:
            continue

        key = heading_key(line)
        opened = [want for want in wanted if opens_with(key, want)]
        if opened:
            # The longest wanted key, where one wanted key opens with another's words.
            keys.append(max(opened, key=len))
        elif number in marked:
            keys.append(key)

    return keys


class StylePrompt(Contract):
    """One style's compaction prompt: the edited text the compactor is sent, the provenance of the original it was edited from, and the headings the output must carry and the reviewer must keep."""

    model_config = ConfigDict(extra="forbid")

    product: NonEmpty = Field(
        description="The harness product the prompt was edited from, as the product names itself."
    )
    product_version: NonEmpty = Field(
        description="The product's version the original was read from, as the product spells it."
    )
    read_from: NonEmpty = Field(
        description="One sentence of provenance: where the original text was read."
    )
    original_sha256: Hash = Field(
        description="The sha256 of the original, untouched prompt text, never sent: provenance alone."
    )
    headings: Annotated[list[Line], Strict()] = Field(
        description="The heading lines the prompt fixes, in the output's order, each opening a line of the prompt by its heading key; empty for a prompt that fixes none, which the heading check then leaves to the reviewer's part alone."
    )
    prompt: PromptText = Field(
        description="The edited prompt the compactor is sent as the final user turn after the session's turns, ending with one newline and filled with nothing."
    )

    @model_validator(mode="after")
    def headings_once_and_opening_the_prompt(self) -> Self:
        """Each heading is named once and opens a line of the prompt, both by its heading key over the whole list, so the check asks the output for nothing the prompt never asked and a line of the longer heading never stands for the shorter.

        Raises:
            RuleError: a heading named again under any decoration, or one that opens no line of the prompt, by its position.
        """

        listed = [heading_key(heading) for heading in self.headings]
        keys = heading_keys(self.prompt, listed)
        seen: set[str] = set()
        for index, key in enumerate(listed):
            if key in seen:
                raise RuleError(("headings", index), PromptReason.HEADING_AGAIN)

            if key not in keys:
                raise RuleError(("headings", index), PromptReason.HEADING_NOT_IN_PROMPT)

            seen.add(key)

        return self


class ReviewerPrompt(Contract):
    """The second stage's prompt, one for every style: the reviewer reads a checkpoint's text under it and edits any leaked final result out."""

    model_config = ConfigDict(extra="forbid")

    prompt: PromptText = Field(
        description="The reviewer's prompt, sent as the final user turn after the checkpoint's text, ending with one newline and filled with nothing."
    )


class ContinuePrompts(SetContract):
    """The prompts file: every style's compaction prompt with its provenance and headings, and the reviewer's prompt. tier.yaml pins the prompts by the hashes of their texts, the rows stand under that pin, and git names the file."""

    model_config = ConfigDict(extra="forbid")

    what: ClassVar[str] = "a continue prompts file"

    styles: dict[Style, StylePrompt] = Field(
        # The keys are the closed set and a mapping holds each once, so the count alone says every style has its prompt. Ajv lets a key outside an enum through unless the names are closed too.
        min_length=len(STYLES),
        json_schema_extra={"propertyNames": {"enum": list(STYLES)}},
        description="Per style of the closed set, its compaction prompt; every style has its entry.",
    )
    reviewer: ReviewerPrompt = Field(
        description="The reviewer's prompt, the second stage every continuation passes."
    )


def spec_of(prompts: ContinuePrompts) -> ContinuationSpec:
    """The tier file's continuation spec for the file: per style the product, its version and the hash of the prompt as loaded, and the reviewer prompt's hash, the figures every row of the tier is held to."""

    return ContinuationSpec(
        prompts={
            style: CompactionPrompt(
                product=entry.product,
                version=entry.product_version,
                sha256=prompt_hash(entry.prompt),
            )
            for style, entry in prompts.styles.items()
        },
        reviewer_prompt_sha256=prompt_hash(prompts.reviewer.prompt),
    )


class HeldContinuation(Contract):
    """One session root continue held back, as the work folder keeps it beside the table: its identity, the models its plan named, why it was held, what was made before the fault and the text the check refused.

    The reason is fixed words with positions, plus the provider's first line, scrubbed and cut,
    or the reply's stop word for a held route call. Written as
    <work>/<tier>/<source>/<session>.json; after a run the tier's folder holds the records of
    the held sessions absent from the tables and no other, a source the run did not read
    excepted; the texts a record keeps are the ones that carry no configured credential and no
    needle of the run's file.
    """

    model_config = ConfigDict(extra="forbid")

    source: SourceName = Field(description="The source's folder name.")
    session_sha256: SessionId = Field(description="The session's id.")
    style: Style = Field(description="The style the session model picked.")
    compactor_model: ModelId = Field(description="The compactor, by its id.")
    reviewer_model: ModelId = Field(description="The reviewer, by its id.")
    reason: Text = Field(
        description="Why the session was held: the stage, the checkpoint and the position in the fill's own words, plus the provider's first line, scrubbed and cut, or the reply's stop word for a held route call; never a text of the session."
    )
    checkpoints: Annotated[list[Checkpoint], Strict()] = Field(
        description="The checkpoints made before the fault, in turn order, cut before the first whose text carries a configured credential or a needle of the run's file; empty when the first window faulted."
    )
    rejected: Text | None = Field(
        description="The text the check refused, a stage's second output or a leaking checkpoint; None when the route answered nothing, and when the text carries a configured credential or a needle of the run's file, which no record quotes."
    )


# Why a post of the report carries no provider count, by kind: the reply's usage block reported none, or reported a count outside Count's contract (a bool, a string, a fraction, a negative or an object), which unreports the post and aborts nothing.
type CountAbsence = Literal["no count reported", "a count outside the schema"]
NONE_REPORTED: CountAbsence = "no count reported"
OUTSIDE_COUNT: CountAbsence = "a count outside the schema"


class UsageCount(Contract):
    """The prompt count a reply's usage block reported, held to the report's Count contract at the boundary through the house's validation, so whatever the contract refuses, by type or by bound, is refused there and never a hand-coded subset of it."""

    model_config = ConfigDict(extra="forbid")

    count: Count = Field(description="The count as the usage block reported it.")


class MeasuredPost(Contract):
    """One compaction post of a root continue run, as the run's report keeps it.

    The compactor by its id, the session the post was for, the checkpoint the post was for (a
    rejected or retried reply has a post too), and its two counts: the request's under the
    tier's tokenizer and the provider's reported prompt count.
    """

    model_config = ConfigDict(extra="forbid")

    compactor: ModelId = Field(description="The compactor, by its id.")
    source: SourceName = Field(description="The session's source folder.")
    session_sha256: SessionId = Field(description="The session's id.")
    checkpoint: Positive = Field(
        description="The checkpoint the post was for, counted from one in the session; a rejected or retried reply has a post too."
    )
    posted: Positive = Field(
        description="The request's tokens as posted, the checkpoint before it, the pass's turns and the prompt under the tier's tokenizer: the figure the window cut the pass by."
    )
    provider: Count | CountAbsence = Field(
        description="The provider's prompt count of the same request, off its reply's usage block under the report's Count contract; else why there is none, by kind."
    )


class ContinueReport(Contract):
    """What one root continue run measured, the build's own telemetry: every compaction post's two counts, which no table carries and the benchmark never reads.

    Written once per run as <work>/<tier>/continue-<UTC stamp>.json through the work folder's
    one writer, the same check over every string as a held record's; root continue's closing
    lines read the largest count ratios per compactor off these posts against the cap table.
    """

    model_config = ConfigDict(extra="forbid")

    started: Timestamp = Field(
        description="When the run started, an RFC 3339 instant in UTC, the stamp the file is named by."
    )
    posts: Annotated[list[MeasuredPost], Strict()] = Field(
        description="Every compaction post the run made, in the order the sessions were read, a held session's posts included; empty for a run that posted nothing."
    )

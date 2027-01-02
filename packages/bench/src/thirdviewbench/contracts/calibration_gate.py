"""The calibration gate's two shapes: the labels file one reader filled, one row per stored reply, and the gate's record, per profile the panel's agreement with those labels on the stored votes and the verdict, calibrated or greyed.

A check column is keyed by the sha256 of its line's text, so a check list cut or reordered
carries every unchanged line's labels across and greys the changed line alone; the resolved
profile's hash and the line's place ride beside the key as context, never as the key. The
outcome column is the reader's own verdict on the pair, kept apart from the check cells, and is
reported, never gated.
"""

from typing import Annotated, Literal, Self, get_args

from pydantic import ConfigDict, Field, model_validator

from thirdviewbench.contracts.calibration import RATE_PLACES, Rate
from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    Ordinal,
    Reason,
    RuleError,
    listed,
    ordinals,
)
from thirdviewbench.contracts.root import SOURCE_NAME, Count, GroupedId, Hash
from thirdviewbench.contracts.run import RuleName
from thirdviewbench.contracts.score import Version as SettledVersion
from thirdviewbench.contracts.votes import Modality

# What a reader wrote in a cell: yes, no, or not applicable, which leaves the column's denominator.
Cell = Literal["yes", "no", "na"]
CELLS: tuple[Cell, ...] = get_args(Cell)

# What the gate shows a profile as: calibrated when every gated column passes, greyed otherwise.
Verdict = Literal["calibrated", "greyed"]

# A stored reply's id, its file's stem under the replies folder, and a pair's, its folder's name: the tier's name shape, so a line names one by position and never carries a text.
ReplyId = Annotated[str, Field(pattern=rf"^{SOURCE_NAME}$"), TEXT_RULE]

# The labels file's fixed columns, in its order: the reply id first, skim and facts, the check columns between, the outcome last.
REPLY_COLUMN = "reply"
SKIM_COLUMN = "skim"
FACTS_COLUMN = "facts"
OUTCOME_COLUMN = "outcome"

# The first part of a check column's header, before the line's text hash, the profile's hash and the place, colon-separated.
CHECK_WORD = "check"

# The share of labeled rows the panel's verdict agrees with the label on, from which a column passes: nine in ten, the scoring page's threshold, compared in whole numbers so exactly nine in ten passes.
PASS_SHARE = (9, 10)


class GateReason(Reason):
    """Every reason a labels file or a gate record is refused for beyond its schema, each one fixed sentence: the contract's closed vocabulary, which a RuleError carries and nothing else."""

    COLUMN_AGAIN = "keys the line column {0} keys"
    REPLY_AGAIN = "labels the reply row {0} labels"
    CELLS_OFF_COLUMNS = "holds another count of cells than the file has check columns"
    AGREED_PAST_ROWS = "agrees on more rows than carry a label"
    RATE_OFF_COUNTS = "is None exactly when no row carries a label, else agreed over rows to four places"
    PASS_OFF_SHARE = "is true exactly when at least nine in ten labeled rows agree"
    SKIM_PASS_OFF_SHARE = "is true exactly when at least nine in ten rows agree and more rows than the word-count baseline's"
    ORDERS_OFF_SKIM = "the two orders' rows and agreed sum to skim's"
    ORDERS_UNEVEN = "holds other rows than faster_as_b"
    BASELINE_OFF_SKIM = "is over other rows than skim's"
    CHECKS_OUT_OF_ORDER = "lists the check lines out of the profile's order"
    VERDICT_OFF_COLUMNS = (
        "is calibrated exactly when skim, facts and every check column pass"
    )
    JUDGE_AGAIN = "names a judge entry {0} names"
    PROFILE_AGAIN = "names a profile entry {0} names"


listed(GateReason)


def reaches(agreed: int, rows: int) -> bool:
    """Whether `agreed` of `rows` labeled rows is at least PASS_SHARE of them; no row carrying a label reaches nothing."""

    numerator, denominator = PASS_SHARE

    return rows > 0 and agreed * denominator >= rows * numerator


def once_each(
    values: list[str],
    reason: GateReason,
    place: tuple[str, ...],
    tail: tuple[str, ...] = (),
) -> None:
    """Refuse a value given again among `values`: at the later one's index between `place` and `tail`, with the earlier one's position in the sentence.

    Raises:
        RuleError: a value repeats.
    """

    seen: dict[str, Ordinal] = {}
    for position, value in ordinals(values):
        if value in seen:
            raise RuleError((*place, int(position) - 1, *tail), reason, seen[value])

        seen[value] = position


class CheckKey(Contract):
    """What a check column's header carries: the key, and beside it where the line sat when it was labeled."""

    model_config = ConfigDict(extra="forbid")

    text_hash: Hash = Field(
        description="sha256 of the check line's UTF-8 text as the resolved profile holds it: the key the column is joined to a line by."
    )
    profile_hash: Hash = Field(
        description="sha256 of the resolved profile the line sat in when labeled, as profile check prints it: context beside the key."
    )
    place: Count = Field(
        description="The line's place in that profile's check list, from zero: context beside the key."
    )


class LabelsRow(Contract):
    """One row of the labels file: one stored reply as the reader labeled it."""

    model_config = ConfigDict(extra="forbid")

    reply: ReplyId = Field(description="The stored reply's id.")
    skim: Cell = Field(
        description="Whether this reader gets this reply faster than the other of its pair."
    )
    facts: Cell = Field(
        description="Whether every fact of the query is present, placed and reachable in the reply."
    )
    checks: list[Cell] = Field(
        description="One cell per check column, in the file's order: whether the reply meets the line."
    )
    outcome: Cell = Field(
        description="The reader's own verdict on the pair, whether this reply kept the rule, given apart from the check cells."
    )


class LabelsFile(Contract):
    """The labels file read: its check columns by key, its rows, and the file's hash, the label set's name."""

    model_config = ConfigDict(extra="forbid")

    columns: list[CheckKey] = Field(
        description="The check columns in the file's order, each line's text hash once."
    )
    rows: list[LabelsRow] = Field(
        description="One row per stored reply labeled, in the file's order, each reply once, each with one cell per check column."
    )
    sha256: Hash = Field(
        description="sha256 of the file's bytes: the label set's hash, which the gate's record names."
    )

    @model_validator(mode="after")
    def keyed_once_and_cells_per_column(self) -> Self:
        """Refuse a line keyed by two columns, a reply labeled by two rows, and a row with another count of cells than there are columns, which the schema cannot say across fields."""

        once_each(
            [column.text_hash for column in self.columns],
            GateReason.COLUMN_AGAIN,
            ("columns",),
            ("text_hash",),
        )
        once_each(
            [row.reply for row in self.rows],
            GateReason.REPLY_AGAIN,
            ("rows",),
            ("reply",),
        )
        for index, row in enumerate(self.rows):
            if len(row.checks) != len(self.columns):
                raise RuleError(("rows", index, "checks"), GateReason.CELLS_OFF_COLUMNS)

        return self


class Agreement(Contract):
    """One column against the labels: the rows that carry a label, how many the panel's verdict agrees with, and the share."""

    model_config = ConfigDict(extra="forbid")

    rows: Count = Field(
        description="The rows carrying a label, the denominator: a not-applicable cell leaves it."
    )
    agreed: Count = Field(
        description="The rows the panel's verdict agrees with the label on."
    )
    rate: Rate | None = Field(
        description="agreed over rows, to RATE_PLACES; None when no row carries a label: undefined, never zero."
    )

    @model_validator(mode="after")
    def rate_from_the_counts(self) -> Self:
        """Refuse more agreed rows than labeled ones, and a rate off the counts, which the schema cannot say across fields."""

        if self.agreed > self.rows:
            raise RuleError(("agreed",), GateReason.AGREED_PAST_ROWS)

        expected = (
            None if self.rows == 0 else round(self.agreed / self.rows, RATE_PLACES)
        )
        if self.rate != expected:
            raise RuleError(("rate",), GateReason.RATE_OFF_COUNTS)

        return self


class GatedColumn(Agreement):
    """A column the verdict rests on: facts, or a check line, passing at PASS_SHARE."""

    passes: bool = Field(
        description="Whether the column passes: at least nine in ten labeled rows agree."
    )

    @model_validator(mode="after")
    def passes_at_the_share(self) -> Self:
        """Refuse a pass off the counts, which the schema cannot say across fields."""

        if self.passes != reaches(self.agreed, self.rows):
            raise RuleError(("passes",), GateReason.PASS_OFF_SHARE)

        return self


class CheckColumn(GatedColumn):
    """One check line of the resolved profile against its column of the labels, keyed by the line's text hash."""

    place: Count = Field(
        description="The line's place in the resolved profile's check list, from zero."
    )
    text_hash: Hash = Field(
        description="sha256 of the line's text, the key its labels were joined by; a line no column of the labels carries has no labeled row and fails."
    )


class SkimLeftOut(Contract):
    """The pairs with skim votes that skim leaves out, by kind, so none goes in silence."""

    model_config = ConfigDict(extra="forbid")

    identical: Count = Field(
        description="Skim keys showing one reply as both sides, an identical pair's."
    )
    no_preference: Count = Field(
        description="Stored pairs whose skim cells name no faster reply: both yes, both no, or one not applicable."
    )


class Skim(Agreement):
    """Skim against the labels on the pairs whose skim cells name the faster reply, each pair a row under each of its two orders, the word-count baseline beside it on the same rows; the outcome column enters none of it."""

    faster_as_a: Agreement = Field(
        description="The rows where the reply the reader gets faster was shown as reply A."
    )
    faster_as_b: Agreement = Field(
        description="The rows where the reply the reader gets faster was shown as reply B, so a panel that always picks one side agrees on half."
    )
    word_count_baseline: Agreement = Field(
        description="The word-count baseline on the same rows: the reply with fewer words picked as the faster, equal counts a tie."
    )
    left_out: SkimLeftOut = Field(
        description="The pairs with skim votes left out of the rows, by kind."
    )
    passes: bool = Field(
        description="Whether skim passes: at least nine in ten rows agree, and more rows than the word-count baseline agrees on."
    )

    @model_validator(mode="after")
    def orders_sum_and_baseline_beside(self) -> Self:
        """Refuse orders with other rows than each other, since every pair gives one row to each, orders that do not sum to the whole, a baseline over other rows, and a pass off the counts, which the schema cannot say across fields."""

        if self.faster_as_a.rows != self.faster_as_b.rows:
            raise RuleError(("faster_as_a",), GateReason.ORDERS_UNEVEN)

        rows = self.faster_as_a.rows + self.faster_as_b.rows
        agreed = self.faster_as_a.agreed + self.faster_as_b.agreed
        if (rows, agreed) != (self.rows, self.agreed):
            raise RuleError(("faster_as_a",), GateReason.ORDERS_OFF_SKIM)

        if self.word_count_baseline.rows != self.rows:
            raise RuleError(("word_count_baseline",), GateReason.BASELINE_OFF_SKIM)

        beats = self.agreed > self.word_count_baseline.agreed
        if self.passes != (reaches(self.agreed, self.rows) and beats):
            raise RuleError(("passes",), GateReason.SKIM_PASS_OFF_SHARE)

        return self


class ProfileGate(Contract):
    """One profile's gate: every column against the labels under the current panel, question file and modality, and the verdict."""

    model_config = ConfigDict(extra="forbid")

    profile: RuleName = Field(
        description="The profile's name in its path form, as the profile library names it: a reader's folder and stem, or a standalone file's stem, in the rule set's shape; a spelling outside it is refused at the command's flag, never here."
    )
    profile_hash: Hash = Field(
        description="sha256 of the resolved profile's canonical JSON, which every vote counted names."
    )
    stale: Count = Field(
        description="The votes under the profile the gate left out: by a judge outside the panel, or under another question set, classify prompts file or modality than the current."
    )
    unvoted: Count = Field(
        description="The labeled rows, skim orders and outcome pairs with no current vote to judge them, counted as disagreeing, never dropped: only an na cell leaves a denominator."
    )
    skim: Skim = Field(
        description="Skim on the pairs whose skim cells name the faster reply, under both orders, gated; the outcome column enters none of it."
    )
    facts: GatedColumn = Field(
        description="Facts by its reduction, a majority per fact and question then all yes, against the facts column, gated."
    )
    checks: list[CheckColumn] = Field(
        description="One per check line of the resolved profile, in the profile's order, each gated."
    )
    outcome: Agreement = Field(
        description="The reader's verdict on each pair against the panel's, every check line of the profile met by a reply or not: reported, never gated."
    )
    verdict: Verdict = Field(
        description="calibrated when skim, facts and every check line pass, else greyed."
    )

    @model_validator(mode="after")
    def verdict_from_the_columns(self) -> Self:
        """Refuse check lines out of the profile's order and a verdict off the columns, which the schema cannot say across fields."""

        if [check.place for check in self.checks] != list(range(len(self.checks))):
            raise RuleError(("checks",), GateReason.CHECKS_OUT_OF_ORDER)

        passing = (
            self.skim.passes
            and self.facts.passes
            and all(check.passes for check in self.checks)
        )
        if (self.verdict == "calibrated") != passing:
            raise RuleError(("verdict",), GateReason.VERDICT_OFF_COLUMNS)

        return self


class GateRecord(Contract):
    """The gate's record under --out: what every profile was decided under, and each profile's gate, which the score command reads before it shows a profile's score."""

    model_config = ConfigDict(extra="forbid")

    panel: list[GroupedId] = Field(
        min_length=1,
        description="The judges, each as NAME:model, in sorted order, each once: the panel every vote counted was cast by.",
    )
    questions_sha256: Hash = Field(
        description="sha256 of that question set's file, byte for byte."
    )
    prompts_sha256: Hash = Field(
        description="sha256 of the classify prompts file every vote counted was cast under, byte for byte."
    )
    modality: Modality = Field(
        description="How the judges were given every reply counted: image or text."
    )
    labels_sha256: Hash = Field(description="The label set's hash, the labels file's.")
    pass_line: SettledVersion = Field(
        description="The pass lines the votes were reduced by, by version: the shared module's one constant, the string score.yaml names too, part of the calibration key."
    )
    scoring_version: SettledVersion = Field(
        description="The scoring version that carries the pass line and the reductions."
    )
    unmatched_columns: Count = Field(
        description="The labels' check columns whose text hash no line of the profiles given carries, left out, never named."
    )
    profiles: list[ProfileGate] = Field(
        min_length=1,
        description="One per profile given, sorted by name, each named once.",
    )

    @model_validator(mode="after")
    def each_once(self) -> Self:
        """Refuse a judge named again and a profile gated again, which the schema cannot say across fields."""

        once_each(list(self.panel), GateReason.JUDGE_AGAIN, ("panel",))
        once_each(
            [gate.profile for gate in self.profiles],
            GateReason.PROFILE_AGAIN,
            ("profiles",),
            ("profile",),
        )

        return self

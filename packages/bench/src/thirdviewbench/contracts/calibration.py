"""The records of the calibration loop: one line per unit of the units file the reader labels, and the report over records.jsonl against those labels."""

from functools import partial
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, ConfigDict, Field, model_validator

from thirdviewbench.contracts.audit import QuestionTexts
from thirdviewbench.contracts.questions import ClassName, Name
from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    Given,
    Reason,
    RuleError,
    listed,
)
from thirdviewbench.contracts.sessions import (
    SHA256,
    HarnessSessionId,
    ReaderRuleForm,
    TokenizerName,
)

# What the reader says of a unit: positive when the turn pushes back on how the reply was shown.
Label = Literal["positive", "negative"]

# The places every ratio is written to, so two rounds' JSON differ on the numbers alone, never on a float's spelling.
RATE_PLACES = 4

# A ratio of the report, from 0 to 1, rounded to RATE_PLACES as it is built.
Rate = Annotated[
    float, Field(ge=0, le=1), AfterValidator(partial(round, ndigits=RATE_PLACES))
]


class UnitReason(Reason):
    """Every reason a unit line is refused for, by a rule of its contract or by the dry run holding it to the question set, each one fixed sentence."""

    LEAVES_AGAINST_LABEL = "a positive unit names at least one leaf, a negative none"
    LEAF_AGAIN = "names a leaf again"
    LEAF_OFF_THE_SET = "names none of the set's measured leaves"
    CHOICE_IS_THE_BLOCK_QUESTION = "names the block question, its classes numbered per turn, which no unit can label"
    CHOICE_OFF_THE_SET = "names no choice question of the set's find section"
    CLASS_OFF_THE_QUESTION = "names a class its question never offers"


listed(UnitReason)


class LabelingReason(Reason):
    """Every reason the labeling kit refuses a row for beyond the units contract: a family row's overall class or reason against its label, an adjudication's pick against its union, a record's merged file against its queue, each one fixed sentence."""

    OVERALL_AGAINST_LABEL = "a positive unit's overall question is at the class that means pushback, a negative unit's is not"
    REASON_AGAINST_LABEL = "is no reason for the label given"
    PICK_OUTSIDE_THE_UNION = "names a leaf outside the union"
    PICK_AGAIN = "names a leaf again"
    MERGED_AGAINST_QUEUE = (
        "the merged file and its counts exist exactly when no unit is queued"
    )


listed(LabelingReason)


class FigureReason(Reason):
    """Every reason a calibration figure or the report is refused for by a rule across its fields, each one fixed sentence."""

    RECALL_UNDEFINED = "recall is None exactly when the labels say yes to no unit"
    PRECISION_UNDEFINED = "precision is None exactly when no unit reaches the threshold"
    F1_UNDEFINED = "f1 is None exactly when recall or precision is"
    AVERAGE_PRECISION_UNDEFINED = (
        "average_precision is defined when the route answered a positive"
    )
    MEAN_UNDEFINED = "mean is None exactly when no leaf has an average precision"
    SPREAD_UNDEFINED = "spread is None exactly when fewer than two runs have the figure"
    RUNS_PAST_THE_SET = "a figure's runs never pass the set's runs"
    RUN_LISTED_TWICE = "lists a run a second time"
    BLOCK_OF_UNLISTED_RUN = "a block of a run the report does not list"


listed(FigureReason)


class Unit(Contract):
    """One line of the units file: a turn as records.jsonl names it, with the reader's label, the leaves the label rests on, and the reader's class per choice question where given.

    The names are the question set's: the audit's dry run holds them to the set it asks under,
    the leaves to the find section's measured leaves, each choice to a choice question and a
    class it offers, and the label to the class of the overall question where the unit names one.
    """

    model_config = ConfigDict(extra="forbid")

    session: HarnessSessionId = Field(
        description="The session id, as the record's session_id."
    )
    uuid: HarnessSessionId = Field(description="The turn's uuid, as the record's uuid.")
    label: Label = Field(description="The reader's label.")
    leaves: list[Name] = Field(
        description="The leaves true of a positive, by the find section's names, at least one, each once; none for a negative."
    )
    choices: dict[Name, ClassName] = Field(
        default_factory=dict,
        description="The reader's class per choice question of the find call, by the question's name, where the reader gave one: the report rates that question per class over the units that carry it.",
    )

    @model_validator(mode="after")
    def leaves_with_the_label(self) -> Self:
        """Refuse a positive with no leaves, a negative with any, and a leaf given twice, which the schema cannot say across fields."""

        if (self.label == "positive") == (len(self.leaves) == 0):
            raise RuleError((), UnitReason.LEAVES_AGAINST_LABEL)

        seen: set[str] = set()
        for index, leaf in enumerate(self.leaves):
            if leaf in seen:
                raise RuleError(("leaves", index), UnitReason.LEAF_AGAIN)

            seen.add(leaf)

        return self


class Rates(Contract):
    """One question against the labels at one threshold: the four counts over the units the route answered, and the two ratios."""

    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(
        description="The probability an answer counts as yes from."
    )
    true_positives: int = Field(
        ge=0,
        description="Units the labels say yes to, answered at or above the threshold.",
    )
    false_positives: int = Field(
        ge=0,
        description="Units the labels say no to, answered at or above the threshold.",
    )
    false_negatives: int = Field(
        ge=0, description="Units the labels say yes to, answered below the threshold."
    )
    true_negatives: int = Field(
        ge=0, description="Units the labels say no to, answered below the threshold."
    )
    recall: Rate | None = Field(
        description="true_positives over the units the labels say yes to, to RATE_PLACES, None when there are none: undefined, never zero."
    )
    precision: Rate | None = Field(
        description="true_positives over the units answered at or above the threshold, to RATE_PLACES, None when there are none: undefined, never zero."
    )
    f1: Rate | None = Field(
        description="The harmonic mean of recall and precision, to RATE_PLACES, zero when both are zero, None when either is undefined."
    )

    @model_validator(mode="after")
    def undefined_where_nothing_divides(self) -> Self:
        """Refuse a ratio where its denominator is zero and none where it is not, and an f1 defined apart from its two, which the schema cannot say."""

        if (self.recall is None) != (self.true_positives + self.false_negatives == 0):
            raise RuleError((), FigureReason.RECALL_UNDEFINED)

        if (self.precision is None) != (
            self.true_positives + self.false_positives == 0
        ):
            raise RuleError((), FigureReason.PRECISION_UNDEFINED)

        if (self.f1 is None) != (self.recall is None or self.precision is None):
            raise RuleError((), FigureReason.F1_UNDEFINED)

        return self


class QuestionReport(Contract):
    """One yes-or-no question over the units with a record under the version: the labels' yes and no among the units the route answered, the refusals, the rates per threshold, and the average precision over the ranked probabilities."""

    model_config = ConfigDict(extra="forbid")

    name: Name = Field(description="The question's name, the key of its answer.")
    positives: int = Field(
        ge=0, description="Units the route answered that the labels say yes to."
    )
    negatives: int = Field(
        ge=0, description="Units the route answered that the labels say no to."
    )
    refusals: int = Field(
        ge=0,
        description="Units the route refused the question for, counted in no rate.",
    )
    rates: list[Rates] = Field(description="One per threshold, in threshold order.")
    average_precision: Rate | None = Field(
        description="The average precision over the units ranked by probability, to RATE_PLACES, the units the route refused, never asked, or has no record for one step below every answered one; None when no unit among them is a positive."
    )

    @model_validator(mode="after")
    def defined_beside_an_answered_positive(self) -> Self:
        """Refuse an undefined average precision beside an answered positive, which ranks, so it is defined; the schema cannot say it across fields."""

        if self.average_precision is None and self.positives > 0:
            raise RuleError((), FigureReason.AVERAGE_PRECISION_UNDEFINED)

        return self


class ClassRates(Contract):
    """One class of a choice question against the rest: how often the route chose it, how often the labels name it, and its rates per threshold over the units with a truth."""

    model_config = ConfigDict(extra="forbid")

    value: ClassName = Field(description="The class.")
    chosen: int = Field(
        ge=0,
        description="Units the route answered with this class chosen, at any probability.",
    )
    truths: int = Field(
        ge=0, description="Units whose unit names this class as the reader's."
    )
    rates: list[Rates] = Field(
        description="One per threshold, in threshold order, the class chosen at or above the threshold read as yes, over the units with a truth; empty when none has one."
    )


class ChoiceReport(Contract):
    """One choice question over the units with a record under the version: the refusals, the units with a truth, and each class against the rest."""

    model_config = ConfigDict(extra="forbid")

    name: Name = Field(
        description="The question's readable name, the key of its answer."
    )
    answered: int = Field(
        ge=0, description="Units the route answered the question for."
    )
    refusals: int = Field(
        ge=0,
        description="Units the route refused the question for, counted in no rate.",
    )
    with_truth: int = Field(
        ge=0,
        description="Units answered whose unit names a class for the question, the ones the rates are over.",
    )
    classes: list[ClassRates] = Field(
        description="The classes the find calls offered under the version, in the order offered, then any class a unit names that they never offered: held to the offer counts.json declares, which the call can only miss."
    )


class MeanAveragePrecision(Contract):
    """The find call's average precision over its measured leaves, averaged: the macro mean over the leaves that have one."""

    model_config = ConfigDict(extra="forbid")

    leaves: int = Field(
        ge=0, description="The measured leaves whose average precision is defined."
    )
    mean: Rate | None = Field(
        description="The mean of those leaves' average precision, to RATE_PLACES, None when no leaf has one."
    )

    @model_validator(mode="after")
    def mean_over_some_leaf(self) -> Self:
        """Refuse a mean over no leaf and none over some, which the schema cannot say across fields."""

        if (self.mean is None) != (self.leaves == 0):
            raise RuleError((), FigureReason.MEAN_UNDEFINED)

        return self


class ThresholdSpread(Contract):
    """One figure's spread across the runs of a set at one threshold: the most minus the least, over the runs that have the figure there."""

    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(
        description="The probability an answer counts as yes from."
    )
    runs: int = Field(
        ge=0, description="The runs with the figure defined at the threshold."
    )
    spread: Rate | None = Field(
        description="The most minus the least of the figure over those runs, to RATE_PLACES, None when fewer than two runs have it."
    )

    @model_validator(mode="after")
    def spread_over_two_runs(self) -> Self:
        """Refuse a spread over fewer than two runs and none over two or more, which the schema cannot say across fields."""

        if (self.spread is None) != (self.runs < 2):
            raise RuleError((), FigureReason.SPREAD_UNDEFINED)

        return self


class Spread(Contract):
    """How far the runs of one set under one version disagree: the loop's acceptance delta read from it."""

    model_config = ConfigDict(extra="forbid")

    runs: int = Field(ge=2, description="The runs of the set under the version.")
    overall_f1: list[ThresholdSpread] = Field(
        description="The spread of the f1 on the overall question across the runs, one per threshold, in threshold order."
    )

    @model_validator(mode="after")
    def figures_within_the_runs(self) -> Self:
        """Refuse a figure over more runs than the set has under the version, which the schema cannot say across fields."""

        if any(rate.runs > self.runs for rate in self.overall_f1):
            raise RuleError((), FigureReason.RUNS_PAST_THE_SET)

        return self


class VersionReport(Contract):
    """The report under one version of the records of one run of one set, the questions file they were asked under, the prompts file around them, a tokenizer and a reader rule: the records under another are never merged into it."""

    model_config = ConfigDict(extra="forbid")

    set: Given = Field(description="The set's name, as the command line gave it.")
    run: int = Field(
        ge=1,
        description="Which run of the set this is, in the command line's order, 1 for a set run once.",
    )
    questions_sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The sha256 of the questions file the records were asked under, the set of record's or a candidate's."
    )
    prompts_sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The sha256 of the prompts file the records were asked under, the lines around the questions and the state."
    )
    tokenizer: TokenizerName = Field(
        description="The tokenizer the records' reply_tokens were counted with."
    )
    reader_rule: ReaderRuleForm = Field(
        description="The reader rule the records' turns were read under, as their reader_rule."
    )
    recorded: int = Field(ge=0, description="Units with a record under this version.")
    question_texts: QuestionTexts = Field(
        description="The characters of the question texts asked under this version, as the run's record beside the records carries them."
    )
    questions: list[QuestionReport | ChoiceReport] = Field(
        description=(
            "The overall question first, under the report's name for it, then the "
            "section's measured leaves in the set's order, then each choice question the "
            "find call asks every turn with its classes; the helpers, never scored, and the "
            "block questions, which name the blocks of one unit, left out."
        )
    )
    mean_average_precision: MeanAveragePrecision = Field(
        description="The macro mean of the measured leaves' average precision."
    )
    spread: Spread | None = Field(
        description="How far the set's runs under this version disagree, the same on each of them, None where the set has one run under it."
    )


class MissingUnit(Contract):
    """A unit of the units file no record covers."""

    model_config = ConfigDict(extra="forbid")

    session: HarnessSessionId = Field(description="The unit's session id.")
    uuid: HarnessSessionId = Field(description="The unit's uuid.")


class SetReport(Contract):
    """One run of one set as the command line gave it: its units file, and the units of it no record covers."""

    model_config = ConfigDict(extra="forbid")

    name: Given = Field(
        description="The set's name, as the command line gave it, never blank.",
    )
    run: int = Field(
        ge=1,
        description="Which run of the set this is, in the command line's order, 1 for a set run once.",
    )
    units: int = Field(ge=0, description="The units the units file lists.")
    units_sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The units file's sha256, lowercase hex."
    )
    missing: list[MissingUnit] = Field(
        description="The units no record of the run covers, in the units file's order."
    )


class Report(Contract):
    """The classifier against the reader's labels over one or more sets, each a records file against a units file.

    Per set and version seen, per question: the rates at each threshold and the
    refusals, the spread across a set's runs, and the units no record covers.
    """

    model_config = ConfigDict(extra="forbid")

    sets: list[SetReport] = Field(
        description="The runs of the sets, in the command line's order."
    )
    thresholds: list[float] = Field(
        description="The thresholds every rate is read at, in order."
    )
    versions: list[VersionReport] = Field(
        description=(
            "One per questions file, prompts file, tokenizer and reader rule some run's records carry"
            " and per run, the versions in order of first appearance across the runs, the runs in the command line's order under each, listed units or not."
        )
    )

    @model_validator(mode="after")
    def blocks_of_listed_runs(self) -> Self:
        """Refuse a run listed twice and a block of a run the report does not list, which the schema cannot say across fields."""

        runs = [f"{run.name} run {run.run}" for run in self.sets]
        seen: set[str] = set()
        for position, run in enumerate(runs):
            if run in seen:
                raise RuleError(("sets", position), FigureReason.RUN_LISTED_TWICE)
            seen.add(run)

        for position, block in enumerate(self.versions):
            if f"{block.set} run {block.run}" not in seen:
                raise RuleError(
                    ("versions", position), FigureReason.BLOCK_OF_UNLISTED_RUN
                )

        return self

"""The records of the calibration loop: one line per unit of the units file the reader labels, and the report over records.jsonl against those labels."""

from functools import partial
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from thirdviewbench.contracts.audit import View
from thirdviewbench.contracts.classify import repeated

# The questions a positive unit's label rests on: the nine leaves of the find call and the restated rule.
Leaf = Literal[
    "too_long",
    "said_twice",
    "wrong_device",
    "too_dense",
    "in_pieces",
    "point_last",
    "hard_words",
    "unmarked_guess",
    "many_questions",
    "restated_rule",
]

# What the reader says of a unit: positive when the turn pushes back on how the reply was shown.
Label = Literal["positive", "negative"]

# The places every ratio is written to, so two rounds' JSON differ on the numbers alone, never on a float's spelling.
RATE_PLACES = 4

# A ratio of the report, from 0 to 1, rounded to RATE_PLACES as it is built.
Rate = Annotated[
    float, Field(ge=0, le=1), AfterValidator(partial(round, ndigits=RATE_PLACES))
]


class Unit(BaseModel):
    """One line of the units file: a turn as records.jsonl names it, with the reader's label and the leaves the label rests on."""

    model_config = ConfigDict(extra="forbid")

    session: str = Field(description="The session id, as the record's session_id.")
    uuid: str = Field(description="The turn's uuid, as the record's uuid.")
    label: Label = Field(description="The reader's label.")
    leaves: list[Leaf] = Field(
        description="The leaves true of a positive, at least one, each once; none for a negative."
    )

    @model_validator(mode="after")
    def leaves_with_the_label(self) -> Self:
        """Refuse a positive with no leaves, a negative with any, and a leaf given twice, which the schema cannot say across fields."""

        if (self.label == "positive") == (len(self.leaves) == 0):
            raise ValueError("a positive unit names at least one leaf, a negative none")

        twice = repeated(self.leaves)
        if twice:
            raise ValueError(f"leaves repeat {', '.join(twice)}")

        return self


class Rates(BaseModel):
    """One question of one view against the labels at one threshold: the four counts over the units the route answered, and the two ratios."""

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

    @model_validator(mode="after")
    def undefined_where_nothing_divides(self) -> Self:
        """Refuse a ratio where its denominator is zero and none where it is not, which the schema cannot say."""

        if (self.recall is None) != (self.true_positives + self.false_negatives == 0):
            raise ValueError(
                "recall is None exactly when the labels say yes to no unit"
            )

        if (self.precision is None) != (
            self.true_positives + self.false_positives == 0
        ):
            raise ValueError(
                "precision is None exactly when no unit reaches the threshold"
            )

        return self


class QuestionReport(BaseModel):
    """One question of one view over the units with a record under the version: the labels' yes and no among the units the route answered, the refusals, and the rates per threshold."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="The question's name, the key of its answer.")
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


class ViewReport(BaseModel):
    """One view over the units with a record under the version."""

    model_config = ConfigDict(extra="forbid")

    view: View = Field(description="The call.")
    questions: list[QuestionReport] = Field(
        description="The overall question first, then the leaves, in the records' order."
    )


class AgreementRate(BaseModel):
    """Two views against each other on the overall question at one threshold."""

    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(
        description="The probability an answer counts as yes from."
    )
    agreed: int = Field(
        ge=0,
        description="Units both views answer yes to, or both no, at the threshold.",
    )
    rate: Rate | None = Field(
        description="agreed over the units compared, to RATE_PLACES, None when none was compared."
    )


class Agreement(BaseModel):
    """Two views against each other on the overall question, over the units with both calls answered."""

    model_config = ConfigDict(extra="forbid")

    first: View = Field(description="The one call.")
    second: View = Field(description="The other.")
    compared: int = Field(
        ge=0,
        description="Units with both views' calls whose overall question neither refused.",
    )
    rates: list[AgreementRate] = Field(
        description="One per threshold, in threshold order."
    )

    @model_validator(mode="after")
    def rates_within_the_compared(self) -> Self:
        """Refuse a rate where nothing was compared and none where something was, and more agreed than compared, which the schema cannot say across fields."""

        for rates in self.rates:
            if (rates.rate is None) != (self.compared == 0):
                raise ValueError("rate is None exactly when no unit was compared")

            if rates.agreed > self.compared:
                raise ValueError("agreed never passes compared")

        return self


class VersionReport(BaseModel):
    """The report under one version of the records, a question version, a tokenizer and a reader rule: the records under another are never merged into it."""

    model_config = ConfigDict(extra="forbid")

    question_version: str = Field(
        description="The version of the question wording the records were asked under."
    )
    tokenizer: str = Field(
        description="The tokenizer the records' reply_tokens were counted with."
    )
    reader_rule: str = Field(
        description="The reader rule the records' turns were read under, as their reader_rule."
    )
    recorded: int = Field(ge=0, description="Units with a record under this version.")
    views: list[ViewReport] = Field(
        description="The views some record under this version holds, in call order."
    )
    agreement: list[Agreement] = Field(description="Every pair of those views.")


class MissingUnit(BaseModel):
    """A unit of the units file no record covers."""

    model_config = ConfigDict(extra="forbid")

    session: str = Field(description="The unit's session id.")
    uuid: str = Field(description="The unit's uuid.")


class Report(BaseModel):
    """The classifier against the reader's labels over one records file: per question version seen, per view and question, the rates at each threshold and the refusals, the agreement between views, and the units no record covers."""

    model_config = ConfigDict(extra="forbid")

    units: int = Field(ge=0, description="The units the units file lists.")
    units_sha256: str = Field(description="The units file's sha256, lowercase hex.")
    thresholds: list[float] = Field(
        description="The thresholds every rate is read at, in order."
    )
    versions: list[VersionReport] = Field(
        description="One per question version and tokenizer the records carry, in order of first appearance, listed units or not."
    )
    missing: list[MissingUnit] = Field(
        description="The units no record covers, in the units file's order."
    )

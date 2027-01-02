"""The scores: a leaf of the find call on one split, the find call's and the find section's score, the trust-region penalty, a set's Tune and Val scores, and the Round-0 noise readings of the call and the section."""

from typing import Self

from pydantic import ConfigDict, Field, model_validator

from thirdviewbench.contracts.audit import Probability
from thirdviewbench.contracts.questions import Name
from thirdviewbench.contracts.refusal import Contract, RuleError
from thirdviewbench.contracts.tune.words import Sha256, TuneReason, distinct_names
from thirdviewbench.data.tune.constants import (
    STRATA,
    VIEWS_OF,
    Section,
    Stratum,
    Tag,
    View,
)
from thirdviewbench.data.tune.formulas import (
    ap_comb_of,
    leaves_ap_of,
    len_excess_of,
    mean_of,
    same_figure,
    tune_formula,
    val_formula,
)
from thirdviewbench.data.tune.util import close


class LeafRow(Contract):
    """One leaf of the find call on one split: its positives, the tag they earn, its average precision, and its precision and recall at the report threshold."""

    model_config = ConfigDict(extra="forbid")

    view: View
    leaf: Name
    positives: int = Field(ge=0)
    tag: Tag
    average_precision: Probability | None
    precision: Probability | None
    recall: Probability | None
    threshold: float


class ViewScore(Contract):
    """The find call on one split: the runs its reading is the mean of, AP_overall, AP_leaves over the frozen measured leaves, AP_comb, the Brier score of the overall, and every leaf's row.

    AP_leaves is what the measured leaves' rows give and AP_comb what the two figures give; a
    record saying otherwise is refused wherever it is read.
    """

    model_config = ConfigDict(extra="forbid")

    view: View
    runs: int = Field(ge=1)
    ap_overall: Probability | None
    measured_leaves: list[Name]
    ap_leaves: Probability | None
    ap_comb: Probability | None
    brier: Probability | None
    leaves: list[LeafRow]

    @model_validator(mode="after")
    def figures_as_its_parts(self) -> Self:
        """Refuse a measured leaf twice, a measured leaf without its row, a row twice, an AP_leaves other than the rows give, or an AP_comb other than the figures give."""

        distinct_names(self.measured_leaves, ("measured_leaves",))
        names = [row.leaf for row in self.leaves]
        if len(set(names)) != len(names):
            raise RuleError(("leaves",), TuneReason.LEAF_TWICE)

        if any(leaf not in names for leaf in self.measured_leaves):
            raise RuleError(("leaves",), TuneReason.NO_MEASURED_ROW)

        rows = [(row.leaf, row.positives, row.average_precision) for row in self.leaves]
        if not same_figure(self.ap_leaves, leaves_ap_of(rows, self.measured_leaves)):
            raise RuleError(("ap_leaves",), TuneReason.AP_LEAVES)

        if not same_figure(self.ap_comb, ap_comb_of(self.ap_overall, self.ap_leaves)):
            raise RuleError(("ap_comb",), TuneReason.AP_COMB_FIGURES)

        return self


class SectionScore(Contract):
    """The find section on one split: the find call's score, the find section's AP_comb, the mean over its one call, and the length penalty's parts, the excess what the characters give."""

    model_config = ConfigDict(extra="forbid")

    section: Section
    units: int = Field(ge=0)
    units_sha256: Sha256
    positives: int = Field(ge=0)
    views: list[ViewScore]
    ap_comb: Probability | None
    chars: int = Field(ge=0)
    chars_round0: int = Field(ge=1)
    len_excess: float = Field(ge=0)

    @model_validator(mode="after")
    def figures_as_its_parts(self) -> Self:
        """Refuse views other than the find call, an AP_comb other than its mean, or a length excess other than the characters give."""

        views = [view.view for view in self.views]
        if views != list(VIEWS_OF[self.section]):
            raise RuleError(("views",), TuneReason.NOT_THE_SECTIONS_VIEW)

        if not same_figure(
            self.ap_comb, mean_of([view.ap_comb for view in self.views])
        ):
            raise RuleError(("ap_comb",), TuneReason.AP_COMB_MEAN)

        if not close(self.len_excess, len_excess_of(self.chars, self.chars_round0)):
            raise RuleError(("len_excess",), TuneReason.LEN_EXCESS)

        return self


class KlPenalty(Contract):
    """The trust-region penalty of a candidate on Tune: by view and stratum the mean Bernoulli KL over the stratum's negatives, by stratum the find section's mean over its one call, and the value, the equal mean over the strata."""

    model_config = ConfigDict(extra="forbid")

    by_view: dict[View, dict[Stratum, float]]
    by_stratum: dict[Stratum, float]
    value: float = Field(ge=0)


class TuneScore(Contract):
    """A question set on Tune: each stratum's section score, the KL penalty against the incumbent, 0 for the incumbent itself, and Tune_score, what the locked formula gives of them."""

    model_config = ConfigDict(extra="forbid")

    section: Section
    strata: dict[Stratum, SectionScore]
    kl: KlPenalty
    score: float

    @model_validator(mode="after")
    def score_as_its_parts(self) -> Self:
        """Refuse strata or a KL table other than the two strata and the find call give, or a Tune_score other than the formula's.

        A stratum not of the find section or without an AP_comb, strata disagreeing on the length
        excess, and KL means other than their parts give are refused too.
        """

        if set(self.strata) != set(STRATA):
            raise RuleError(("strata",), TuneReason.NOT_THE_TWO_STRATA)

        for stratum in STRATA:
            score = self.strata[stratum]
            if score.section != self.section:
                raise RuleError(("strata", stratum), TuneReason.ANOTHER_SECTION)

            if score.ap_comb is None:
                raise RuleError(("strata", stratum), TuneReason.NO_POSITIVE)

        excesses = {self.strata[stratum].len_excess for stratum in STRATA}
        if len(excesses) != 1:
            raise RuleError(("strata",), TuneReason.EXCESSES_DIFFER)

        kl = self.kl
        if set(kl.by_view) != set(VIEWS_OF[self.section]) or any(
            set(by_stratum) != set(STRATA) for by_stratum in kl.by_view.values()
        ):
            raise RuleError(("kl", "by_view"), TuneReason.KL_VIEWS)

        if set(kl.by_stratum) != set(STRATA):
            raise RuleError(("kl", "by_stratum"), TuneReason.NOT_THE_TWO_STRATA)

        for stratum in STRATA:
            by_view = [kl.by_view[view][stratum] for view in VIEWS_OF[self.section]]
            if not close(kl.by_stratum[stratum], sum(by_view) / len(by_view)):
                raise RuleError(
                    ("kl", "by_stratum", stratum), TuneReason.KL_STRATUM_MEAN
                )

        if not close(kl.value, sum(kl.by_stratum[s] for s in STRATA) / len(STRATA)):
            raise RuleError(("kl", "value"), TuneReason.KL_NEG_MEAN)

        expected = tune_formula(
            self.strata["random"].ap_comb,
            self.strata["keyword"].ap_comb,
            excesses.pop(),
            kl.value,
        )
        if not close(self.score, expected):
            raise RuleError(("score",), TuneReason.NOT_THE_FORMULAS)

        return self


class ValScore(Contract):
    """A question set on Val: the find section score and Val_score, what the locked formula gives of it."""

    model_config = ConfigDict(extra="forbid")

    section: Section
    val: SectionScore
    score: float

    @model_validator(mode="after")
    def score_as_its_parts(self) -> Self:
        """Refuse a section score not of the find section or without an AP_comb, or a Val_score other than the formula's."""

        if self.val.section != self.section:
            raise RuleError(("val",), TuneReason.ANOTHER_SECTION)

        if self.val.ap_comb is None:
            raise RuleError(("val",), TuneReason.NO_POSITIVE)

        expected = val_formula(self.val.ap_comb, self.val.len_excess)
        if not close(self.score, expected):
            raise RuleError(("score",), TuneReason.NOT_THE_FORMULAS)

        return self


class Pairing(Contract):
    """One pairing of the find call's runs, read as their mean, and the figure it gives."""

    model_config = ConfigDict(extra="forbid")

    runs: list[int]
    figure: Probability | None


class ViewNoise(Contract):
    """The find call's Round-0 noise on Val: AP_overall per baseline run in run order, the spread of runs 1 and 2 that decides its branch, how many runs it reads from here on, and view_run_spread, over every listed single run."""

    model_config = ConfigDict(extra="forbid")

    view: View
    runs: int = Field(ge=1)
    ap_overall_per_run: list[Probability | None]
    single_run_spread: float = Field(ge=0)
    reading_runs: int = Field(ge=1, le=2)
    spread: float = Field(ge=0)


class SectionNoise(Contract):
    """The find section's Round-0 noise on Val: the find call under `varied` once it reads 2 runs and pairs, AP_comb per pairing, and section_run_spread."""

    model_config = ConfigDict(extra="forbid")

    section: Section
    varied: list[View]
    pairings: list[Pairing]
    spread: float = Field(ge=0)

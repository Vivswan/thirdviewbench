"""The locks: the winner's precision and recall trade-off, the find section as locked and the lock written once after the loop froze, the shadow models and their lock and choice, and the Tune-only locks written before Round 0."""

from pathlib import Path
from typing import Self

from pydantic import ConfigDict, Field, model_validator

from thirdviewbench.contracts.audit import Probability
from thirdviewbench.contracts.refusal import Contract, RuleError, Text
from thirdviewbench.contracts.root import Timestamp
from thirdviewbench.contracts.sessions import ModelId
from thirdviewbench.contracts.tune.inputs import (
    CandidateFile,
    FileRecord,
    RunFile,
    Vocabulary,
)
from thirdviewbench.contracts.tune.words import (
    SCORED_SPLITS,
    LockStatement,
    ScoredSplit,
    Sha256,
    ShadowRuleWord,
    TuneReason,
)
from thirdviewbench.data.tune.constants import (
    SECTIONS,
    STRATA,
    VIEWS_OF,
    Section,
    Stratum,
    View,
)
from thirdviewbench.data.tune.formulas import mean_of, same_figure
from thirdviewbench.data.tune.util import above


class TradeOffRow(Contract):
    """The find call's precision and recall at one threshold on one split."""

    model_config = ConfigDict(extra="forbid")

    split: ScoredSplit
    view: View
    threshold: float
    precision: Probability | None
    recall: Probability | None


class TradeOff(Contract):
    """The recall and precision trade-off of the winner on its own Tune and Val runs, by hash, over a grid of thresholds: what the operating threshold is chosen by."""

    model_config = ConfigDict(extra="forbid")

    loop: Sha256
    section: Section
    winner: CandidateFile
    runs: dict[ScoredSplit, dict[View, list[RunFile]]]
    rows: list[TradeOffRow] = Field(min_length=1)

    @model_validator(mode="after")
    def runs_and_rows_on_every_split(self) -> Self:
        """Refuse a trade-off without a run, or without a row, of the find call on each scored split: the evidence the threshold rests on."""

        covered = {(row.split, row.view) for row in self.rows}
        for split in SCORED_SPLITS:
            by_view = self.runs.get(split, {})
            for view in VIEWS_OF[self.section]:
                if not by_view.get(view):
                    raise RuleError(("runs", split), TuneReason.NO_FIND_RUN)

                if (split, view) not in covered:
                    raise RuleError(("rows",), TuneReason.NO_FIND_ROW)

        return self


class SectionLock(Contract):
    """The find section as locked: the winner and the round it was accepted in, 0 for the baseline, the baseline, the Val AP_comb of each and the Val gain, the operating threshold the classifier ships with, and the trade-off it was chosen by."""

    model_config = ConfigDict(extra="forbid")

    winner: CandidateFile
    winner_round: int = Field(ge=0)
    baseline: CandidateFile
    val_ap_comb_winner: Probability | None
    val_ap_comb_baseline: Probability | None
    val_gain: float
    operating_threshold: Probability
    trade_off: TradeOff


class Lock(Contract):
    """The lock, written once after the loop froze and before any sealed record is read.

    Its id is the sha256 of the record with the id left out, so a changed threshold is a changed
    id; the rest is the loop, the log and Round 0 it rests on, the winner and operating
    threshold, and the statement.
    """

    model_config = ConfigDict(extra="forbid")

    id: Sha256
    loop: Sha256
    locked_at: Timestamp
    rounds: FileRecord
    rounds_count: int = Field(ge=1)
    round0: FileRecord
    sections: dict[Section, SectionLock]
    statement: LockStatement

    @model_validator(mode="after")
    def the_section(self) -> Self:
        """Refuse a lock short of the find section, or naming another."""

        if set(self.sections) != set(SECTIONS):
            raise RuleError(("sections",), TuneReason.ONE_SECTION)

        return self


class ShadowModel(Contract):
    """One shadow model on Tune.

    Its name as given, the models its runs' calls name, its Tune run files by stratum and view,
    the AP_comb per stratum under the find section, its stratified figure, and its score, the
    find section's stratified figure.
    """

    model_config = ConfigDict(extra="forbid")

    name: ModelId
    requested_models: list[ModelId]
    runs: dict[Stratum, dict[View, list[RunFile]]]
    ap_comb: dict[Section, dict[Stratum, Probability | None]]
    stratified: dict[Section, Probability | None]
    score: Probability | None

    @model_validator(mode="after")
    def stratified_as_its_strata(self) -> Self:
        """Refuse a section other than find, strata other than the two, a stratified figure other than the strata's mean, or a score other than the find section's stratified figure."""

        if set(self.ap_comb) != set(SECTIONS):
            raise RuleError(("ap_comb",), TuneReason.ONE_SECTION)

        if set(self.stratified) != set(SECTIONS):
            raise RuleError(("stratified",), TuneReason.ONE_SECTION)

        for section in SECTIONS:
            if set(self.ap_comb[section]) != set(STRATA):
                raise RuleError(("ap_comb", section), TuneReason.NOT_THE_TWO_STRATA)

            expected = mean_of([self.ap_comb[section][stratum] for stratum in STRATA])
            if not same_figure(self.stratified[section], expected):
                raise RuleError(("stratified", section), TuneReason.STRATIFIED_MEAN)

        if not same_figure(self.score, self.stratified[SECTIONS[0]]):
            raise RuleError(("score",), TuneReason.NOT_THE_FIND_FIGURE)

        return self


class ShadowRefusal(Contract):
    """A shadow model the route refused, so its pair was never run: the model's name as the plan names it and the runner's refusal file by path and sha256."""

    model_config = ConfigDict(extra="forbid")

    name: ModelId
    file: FileRecord


class ShadowLock(Contract):
    """The shadow-model lock.

    Every model given in its order with its score, the chosen one, the highest score, the first
    named on a tie, and the rule in words; or, when every model's pair was refused by the route,
    no model, no choice, and the refusals by file, the choice left to the shadow command.
    """

    model_config = ConfigDict(extra="forbid")

    models: list[ShadowModel]
    chosen: ModelId | None
    refused: list[ShadowRefusal]
    rule: ShadowRuleWord

    @model_validator(mode="after")
    def chosen_as_the_scores_give(self) -> Self:
        """Refuse models and refusals together or neither, a model or a refusal named twice, a model without a score, a choice other than the highest score, the first named on a tie, or a choice where no model stands."""

        if bool(self.models) == bool(self.refused):
            raise RuleError(("models",), TuneReason.MODELS_OR_REFUSALS)

        if self.refused:
            names = [refusal.name for refusal in self.refused]
            if len(set(names)) != len(names):
                raise RuleError(("refused",), TuneReason.REFUSED_TWICE)

            if self.chosen is not None:
                raise RuleError(("chosen",), TuneReason.CHOSEN_WHERE_REFUSED)

            return self

        names = [model.name for model in self.models]
        if len(set(names)) != len(names):
            raise RuleError(("models",), TuneReason.MODEL_TWICE)

        if any(model.score is None for model in self.models):
            raise RuleError(("models",), TuneReason.MODEL_NO_SCORE)

        best = self.models[0]
        for model in self.models[1:]:
            if above(model.score, best.score):
                best = model

        if self.chosen != best.name:
            raise RuleError(("chosen",), TuneReason.NOT_THE_SCORES_MODEL)

        return self


class Shadow(Contract):
    """The shadow choice made after the locks, once, when the route for the shadow models landed: the loop, the baseline whose pinned Tune runs the comparison read, and the lock with a model chosen."""

    model_config = ConfigDict(extra="forbid")

    loop: Sha256
    written_at: Timestamp
    baseline: CandidateFile
    shadow: ShadowLock

    @model_validator(mode="after")
    def a_model_chosen(self) -> Self:
        """Refuse a shadow record without a choice: the record exists to make one."""

        if self.shadow.chosen is None:
            raise RuleError(("shadow", "chosen"), TuneReason.NO_MODEL_CHOSEN)

        return self


class Locks(Contract):
    """The Tune-only locks, written once under the root before Round 0, from the baseline's Tune runs alone.

    The root, the baseline and the vocabulary its set declares, the two Tune units files by hash,
    the shadow model, chosen by its stratified Tune AP_comb, and per stratum the Runs record Round
    0 takes as the baseline's Tune runs. Nothing from Val or Sealed is read for them.
    """

    model_config = ConfigDict(extra="forbid")

    root: Text
    written_at: Timestamp
    baseline: CandidateFile
    vocabulary: Vocabulary = Field(
        description="The vocabulary the baseline set declares, which the locks' figures were read under and Round 0 holds the loop's to."
    )
    units: dict[Stratum, FileRecord]
    shadow: ShadowLock
    tune: dict[Stratum, FileRecord]

    @model_validator(mode="after")
    def both_strata_under_the_root(self) -> Self:
        """Refuse a root that is not an absolute resolved path, or tables short of a stratum."""

        root = Path(self.root)
        if not root.is_absolute() or str(root) != str(root.resolve()):
            raise RuleError(("root",), TuneReason.NOT_ABSOLUTE)

        if set(self.units) != set(STRATA):
            raise RuleError(("units",), TuneReason.NOT_BOTH_STRATA)

        if set(self.tune) != set(STRATA):
            raise RuleError(("tune",), TuneReason.NOT_BOTH_STRATA)

        return self

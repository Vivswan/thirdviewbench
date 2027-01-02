"""The sealed replay: a measured sealed leaf, the operating point, the predeclared verdict on Sealed, a round on the curve, the replay record, and the sealed runs it reads."""

from typing import Literal, Self

from pydantic import ConfigDict, Field, model_validator

from thirdviewbench.contracts.audit import Probability
from thirdviewbench.contracts.questions import Name
from thirdviewbench.contracts.refusal import Contract, RuleError, TextPath
from thirdviewbench.contracts.root import Timestamp
from thirdviewbench.contracts.tune.gate import Bootstrap
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord
from thirdviewbench.contracts.tune.score import SectionScore
from thirdviewbench.contracts.tune.words import SealedWord, Sha256, TuneReason
from thirdviewbench.data.tune.constants import MAX_ROUNDS, Section, View


class LeafCollapse(Contract):
    """One measured sealed leaf of the find call: the baseline's and the winner's average precision, and whether the winner let a leaf the baseline measured fall below the collapse line."""

    model_config = ConfigDict(extra="forbid")

    view: View
    leaf: Name
    positives: int = Field(ge=0)
    baseline: Probability | None
    winner: Probability | None
    collapsed: bool


class OperatingPoint(Contract):
    """The find call's precision and recall on Sealed at the locked operating threshold."""

    model_config = ConfigDict(extra="forbid")

    view: View
    threshold: Probability
    precision: Probability | None
    recall: Probability | None


class SealedVerdict(Contract):
    """The predeclared verdict of the find section on Sealed, every number it used: the positives against the floor, the winner's and the baseline's sealed scores, the margin, the bootstrap, the gain retention, the leaves, and the word."""

    model_config = ConfigDict(extra="forbid")

    section: Section
    winner: CandidateFile
    winner_round: int = Field(ge=0)
    baseline: CandidateFile
    positives: int = Field(ge=0)
    min_positives: int = Field(ge=1)
    measured_leaves: list[Name]
    baseline_sealed: SectionScore | None
    winner_sealed: SectionScore | None
    delta: float | None
    margin: float
    clears_margin: bool | None
    bootstrap: Bootstrap | None
    clears_bootstrap: bool | None
    val_gain: float | None
    sealed_gain: float | None
    retention: float | None
    clears_retention: bool | None
    leaves: list[LeafCollapse]
    operating: list[OperatingPoint]
    verdict: SealedWord


class CurvePoint(Contract):
    """One round of the find section on the curve: its Tune_score, its Val_score when it advanced, its outcome, and its sealed AP_comb once replayed."""

    model_config = ConfigDict(extra="forbid")

    round: int = Field(ge=0)
    section: Section
    tune_score: float | None
    val_score: float | None
    outcome: Literal["baseline", "accepted", "rejected"]
    sealed_ap_comb: Probability | None


class Replay(Contract):
    """The sealed replay: the loop, the lock it ran under, the find section's verdict, and the curve with its Sealed column."""

    model_config = ConfigDict(extra="forbid")

    loop: Sha256
    replayed_at: Timestamp
    lock: FileRecord
    sections: dict[Section, SealedVerdict]
    curve: list[CurvePoint]


class SealedPick(Contract):
    """One round's picked candidate of the find section with its sealed runs."""

    model_config = ConfigDict(extra="forbid")

    round: int = Field(ge=1, le=MAX_ROUNDS)
    section: Section
    runs: TextPath


class SealedRuns(Contract):
    """The sealed records the replay reads: the baseline's Runs record, and one per round for every picked candidate, each once. A relative path is from this record's own folder."""

    model_config = ConfigDict(extra="forbid")

    baseline: TextPath
    picks: list[SealedPick]

    @model_validator(mode="after")
    def each_pick_once(self) -> Self:
        """Refuse a round and section listed twice."""

        keys = [(pick.round, pick.section) for pick in self.picks]
        if len(set(keys)) != len(keys):
            raise RuleError(("picks",), TuneReason.PICK_TWICE)

        return self

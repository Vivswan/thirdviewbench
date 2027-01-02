"""The rounds log: the find section in one round, one round of the loop as its checkpoint, and where the loop stands in the log."""

from typing import Literal, Self

from pydantic import ConfigDict, Field, model_validator

from thirdviewbench.contracts.refusal import Contract, RuleError
from thirdviewbench.contracts.root import Timestamp
from thirdviewbench.contracts.tune.gate import GateSummary
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord, RunFile
from thirdviewbench.contracts.tune.words import Outcome, Sha256, TuneReason
from thirdviewbench.data.tune.constants import (
    MAX_CONSECUTIVE_REJECTIONS,
    MAX_ROUNDS,
    SECTIONS,
    Section,
    Stratum,
    View,
)


class SectionRound(Contract):
    """The find section in one round: open or frozen.

    When open, the selection by hash, the picked candidate with its sha256, its Tune runs and
    shadow runs, the Tune scores, whether it advanced, the gate's summary when it did, the outcome
    the gate's word gives, the incumbent after the round, and the Tune_score that incumbent is
    held to from here on: the candidate's less its KL term on an acceptance, the incumbent's own
    otherwise.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["open", "frozen"]
    selection: FileRecord | None
    candidate: CandidateFile | None
    candidate_tune_runs: dict[Stratum, dict[View, list[RunFile]]] | None
    candidate_shadow_runs: dict[Stratum, dict[View, list[RunFile]]] | None
    candidate_tune_score: float | None
    incumbent_tune_score: float | None
    advanced: bool
    gate: GateSummary | None
    outcome: Outcome
    incumbent_after: CandidateFile
    incumbent_after_tune_score: float | None

    @model_validator(mode="after")
    def the_outcome_fits_the_status(self) -> Self:
        """Refuse a frozen find section that played, an open one short of its parts, or an outcome other than the gate's word gives.

        A frozen find section with a selection, a candidate, a score or any outcome but frozen; an open
        one without its selection, candidate, runs or scores; an advance without a gate or a gate
        without an advance; an outcome other than the gate's word gives, rejected without a gate;
        and an acceptance whose incumbent after is not the candidate.
        """

        if self.status == "frozen":
            if (
                self.selection is not None
                or self.candidate is not None
                or self.candidate_tune_runs is not None
                or self.candidate_shadow_runs is not None
                or self.candidate_tune_score is not None
                or self.incumbent_tune_score is not None
                or self.incumbent_after_tune_score is not None
                or self.advanced
                or self.gate is not None
                or self.outcome != "frozen"
            ):
                raise RuleError(("status",), TuneReason.FROZEN_PLAYS)

            return self

        if (
            self.selection is None
            or self.candidate is None
            or self.candidate_tune_runs is None
            or self.candidate_tune_score is None
            or self.incumbent_tune_score is None
            or self.incumbent_after_tune_score is None
            or self.outcome == "frozen"
        ):
            raise RuleError(("status",), TuneReason.OPEN_SHORT)

        if self.advanced != (self.gate is not None):
            raise RuleError(("gate",), TuneReason.GATE_WITH_ADVANCE)

        outcome = "rejected" if self.gate is None else self.gate.verdict
        if self.outcome != outcome:
            raise RuleError(("outcome",), TuneReason.NOT_THE_GATES_OUTCOME)

        if (
            self.outcome == "accepted"
            and self.incumbent_after.sha256 != self.candidate.sha256
        ):
            raise RuleError(("incumbent_after",), TuneReason.ACCEPTED_INCUMBENT)

        return self


class RoundRecord(Contract):
    """One round of the loop, the checkpoint of the rounds log: the loop, the round, when it was written, and the find section's round with the sha256 of its picked candidate file, keyed by the find section."""

    model_config = ConfigDict(extra="forbid")

    loop: Sha256
    round: int = Field(ge=1, le=MAX_ROUNDS)
    written_at: Timestamp
    sections: dict[Section, SectionRound]

    @model_validator(mode="after")
    def the_section(self) -> Self:
        """Refuse a round short of the find section, or naming another."""

        if set(self.sections) != set(SECTIONS):
            raise RuleError(("sections",), TuneReason.ONE_SECTION)

        return self


class SectionStatus(Contract):
    """Where the loop stands in the log: open or frozen, the rounds it played and its consecutive rejections, which say why it froze when it did."""

    model_config = ConfigDict(extra="forbid")

    section: Section
    status: Literal["open", "frozen"]
    rounds_played: int = Field(ge=0, le=MAX_ROUNDS)
    consecutive_rejections: int = Field(ge=0, le=MAX_CONSECUTIVE_REJECTIONS)
    incumbent: CandidateFile

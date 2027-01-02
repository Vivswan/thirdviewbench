"""The Val gate: the paired bootstrap of a delta, the gate's arithmetic and its verdict, a set's Tune entry and the Tune selection of a round, the self-test's controls, and the gate verdict as the rounds log carries it."""

from typing import Self

from pydantic import ConfigDict, Field, model_validator

from thirdviewbench.contracts.audit import Probability
from thirdviewbench.contracts.refusal import Contract, RuleError, Text
from thirdviewbench.contracts.root import Timestamp
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord, RunFile
from thirdviewbench.contracts.tune.score import TuneScore, ValScore
from thirdviewbench.contracts.tune.words import Control, Sha256, TuneReason, Verdict
from thirdviewbench.data.tune.constants import MAX_ROUNDS, Section, Stratum, View
from thirdviewbench.data.tune.formulas import delta_floor_of, word_of
from thirdviewbench.data.tune.util import above, at_least, close


class Bootstrap(Contract):
    """A paired session-cluster bootstrap of a delta: the resamples, the seed, how many resamples with no positive were retaken, the share of deltas above zero, and the deltas' mean and central 95 percent."""

    model_config = ConfigDict(extra="forbid")

    resamples: int = Field(ge=1)
    seed: int
    sessions: int = Field(ge=1)
    retaken: int = Field(ge=0)
    probability_positive: Probability
    mean_delta: float
    low: float
    high: float


class GateReading(Contract):
    """The gate's arithmetic on one candidate against the incumbent, every number it used.

    The three Val scores, the delta against its floor, the bootstrap of the Val_score delta
    against its bar, and the verdict. The delta, the two clears and the word are what the parts
    give, and a line's reasons are read off them; the floor and the spread are held to Round 0 by
    the log.
    """

    model_config = ConfigDict(extra="forbid")

    candidate_val: ValScore
    incumbent_val: ValScore
    baseline_val: ValScore
    delta: float
    section_run_spread: float = Field(ge=0)
    delta_floor: float = Field(ge=0)
    clears_delta: bool
    bootstrap: Bootstrap
    accept_probability: Probability
    clears_bootstrap: bool
    verdict: Verdict

    @model_validator(mode="after")
    def numbers_and_word_as_its_checks(self) -> Self:
        """Refuse scores not all of the find section, a delta other than the scores give, a floor other than the spread gives, a clear other than its numbers give, or a word other than the two checks give."""

        sections = {
            self.candidate_val.section,
            self.incumbent_val.section,
            self.baseline_val.section,
        }
        if len(sections) != 1:
            raise RuleError(("candidate_val", "section"), TuneReason.SECTIONS_DIFFER)

        delta = self.candidate_val.score - self.incumbent_val.score
        if not close(self.delta, delta):
            raise RuleError(("delta",), TuneReason.NOT_THE_SCORES_DELTA)

        if not close(self.delta_floor, delta_floor_of(self.section_run_spread)):
            raise RuleError(("delta_floor",), TuneReason.NOT_THE_SPREADS_FLOOR)

        if self.clears_delta != above(self.delta, self.delta_floor):
            raise RuleError(("clears_delta",), TuneReason.NOT_THE_DELTAS_CLEAR)

        if self.clears_bootstrap != at_least(
            self.bootstrap.probability_positive, self.accept_probability
        ):
            raise RuleError(("clears_bootstrap",), TuneReason.NOT_THE_BOOTSTRAPS_CLEAR)

        word = word_of(self.clears_delta, self.clears_bootstrap)
        if self.verdict != word:
            raise RuleError(("verdict",), TuneReason.NOT_THE_CHECKS_WORD)

        return self


class GateVerdict(Contract):
    """The Val gate of the find section in one round as the log admits it.

    The loop, the round, the three question set files, the selection and the validation that
    admitted the candidate, the records the incumbent's and the baseline's Val readings are
    pinned in, the candidate's and the incumbent's Val run files by hash, and the reading.
    """

    model_config = ConfigDict(extra="forbid")

    loop: Sha256
    round: int = Field(ge=1, le=MAX_ROUNDS)
    written_at: Timestamp
    section: Section
    candidate: CandidateFile
    incumbent: CandidateFile
    baseline: CandidateFile
    selection: FileRecord
    validation: FileRecord
    incumbent_pinned: FileRecord = Field(
        description="The record the incumbent's Val reading is pinned in: Round 0's for the baseline, the accepting round's gate record for an accepted candidate."
    )
    baseline_pinned: FileRecord = Field(
        description="Round 0's record, by path and sha256."
    )
    candidate_runs: dict[View, list[RunFile]]
    incumbent_runs: dict[View, list[RunFile]]
    reading: GateReading

    @model_validator(mode="after")
    def the_reading_is_the_sections(self) -> Self:
        """Refuse a reading not of the find section."""

        if self.reading.candidate_val.section != self.section:
            raise RuleError(
                ("reading", "candidate_val", "section"), TuneReason.ANOTHER_SECTION
            )

        return self


class TuneEntry(Contract):
    """One question set's Tune reading in a selection: the file, the passing validation that admitted it, None for the incumbent, its Tune run files by hash per stratum and view, its shadow-model run files when they were made, and its score."""

    model_config = ConfigDict(extra="forbid")

    candidate: CandidateFile
    validation: FileRecord | None
    validated: bool
    runs: dict[Stratum, dict[View, list[RunFile]]]
    shadow_runs: dict[Stratum, dict[View, list[RunFile]]] | None
    tune: TuneScore

    @model_validator(mode="after")
    def validated_with_its_record(self) -> Self:
        """Refuse a validated entry without its validation file, or one claiming a file while unvalidated."""

        if self.validated != (self.validation is not None):
            raise RuleError(("validated",), TuneReason.VALIDATED_FILE)

        return self


class Selection(Contract):
    """The Tune selection of the find section's round: the incumbent, every candidate, the one picked by its file, and whether it advances to Val; the pick and the advance are what the entries' own Tune scores give."""

    model_config = ConfigDict(extra="forbid")

    loop: Sha256
    round: int = Field(ge=1, le=MAX_ROUNDS)
    written_at: Timestamp
    section: Section
    incumbent: TuneEntry
    candidates: list[TuneEntry] = Field(min_length=1)
    picked: CandidateFile
    advances: bool

    @model_validator(mode="after")
    def pick_and_advance_as_its_scores(self) -> Self:
        """Refuse a pick other than the highest Tune_score, the first on a tie, or an advance other than strictly above the incumbent.

        An entry not of the find section, an incumbent claiming a validation or paying a KL penalty,
        and a candidate file twice are refused too; whether every candidate is validated the log
        checks against the validation records.
        """

        if self.incumbent.tune.section != self.section:
            raise RuleError(
                ("incumbent", "tune", "section"), TuneReason.ANOTHER_SECTION
            )

        for index, entry in enumerate(self.candidates):
            if entry.tune.section != self.section:
                raise RuleError(
                    ("candidates", index, "tune", "section"), TuneReason.ANOTHER_SECTION
                )

        if self.incumbent.validated:
            raise RuleError(("incumbent", "validated"), TuneReason.INCUMBENT_VALIDATED)

        if self.incumbent.tune.kl.value != 0.0:
            raise RuleError(
                ("incumbent", "tune", "kl", "value"), TuneReason.INCUMBENT_KL
            )

        shas = [entry.candidate.sha256 for entry in self.candidates]
        if len(set(shas)) != len(shas):
            raise RuleError(("candidates",), TuneReason.FILE_TWICE)

        best = max(self.candidates, key=lambda entry: entry.tune.score)
        if self.picked.sha256 != best.candidate.sha256:
            raise RuleError(("picked",), TuneReason.NOT_THE_SCORES_PICK)

        advances = above(best.tune.score, self.incumbent.tune.score)
        if self.advances != advances:
            raise RuleError(("advances",), TuneReason.NOT_THE_SCORES_ADVANCE)

        return self


class ControlResult(Contract):
    """One control of the gate's self-test: what the gate must say, what it said, and the numbers behind it."""

    model_config = ConfigDict(extra="forbid")

    expected: Verdict
    verdict: Verdict
    delta: float
    probability_positive: Probability
    passes: bool


class SelfTest(Contract):
    """The gate's self-test on the find section: the three controls and whether all three came out as they must."""

    model_config = ConfigDict(extra="forbid")

    loop: Sha256
    written_at: Timestamp
    section: Section
    amount: float = Field(gt=0, le=1)
    controls: dict[Control, ControlResult]
    passes: bool


class GateSummary(Contract):
    """The gate verdict as the rounds log carries it: where it was written, the bootstrap it ran, the candidate's Val run files by hash, and its deciding numbers."""

    model_config = ConfigDict(extra="forbid")

    path: Text
    sha256: Sha256
    resamples: int = Field(ge=1)
    seed: int
    candidate_runs: dict[View, list[RunFile]]
    candidate_val_score: float
    incumbent_val_score: float
    candidate_ap_comb: Probability | None
    delta: float
    delta_floor: float
    probability_positive: Probability
    verdict: Verdict

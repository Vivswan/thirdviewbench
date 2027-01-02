"""The brief and the candidate validation: a unit in error and the error table a brief carries, what a brief bundle holds, a proposer's tags, and the three checks of a candidate with the problems they find."""

from typing import Self

from pydantic import ConfigDict, Field, model_validator

from thirdviewbench.contracts.audit import Probability
from thirdviewbench.contracts.questions import Name
from thirdviewbench.contracts.refusal import Contract, RuleError, Text
from thirdviewbench.contracts.root import Timestamp
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord
from thirdviewbench.contracts.tune.loop import TemplatePins
from thirdviewbench.contracts.tune.words import (
    ERROR_TABLE_FILE,
    Anonymized,
    CheckName,
    Sha256,
    TuneReason,
    ValidationFault,
    Verdict,
)
from thirdviewbench.data.tune.constants import (
    MAX_ROUNDS,
    TEMPLATES,
    VALIDATION_CHECKS,
    Section,
    Stratum,
    View,
)


class ErrorEntry(Contract):
    """One unit in error, as a proposer sees it: its session anonymized, and its stratum."""

    model_config = ConfigDict(extra="forbid")

    session: Anonymized
    stratum: Stratum


class ErrorRow(Contract):
    """One question of the find call over both Tune strata at the report threshold: the positives, the units read yes that the labels say no to, the positives read below the threshold, and the answers refused or never read."""

    model_config = ConfigDict(extra="forbid")

    view: View
    question: Name
    positives: int = Field(ge=0)
    false: list[ErrorEntry]
    missed: list[ErrorEntry]
    unanswered: int = Field(ge=0)


class ErrorTable(Contract):
    """The per-leaf error table of the incumbents on Tune, the only data a brief carries: the threshold, the rows, and the anonymized sessions issued per stratum, which a candidate's tags must come from."""

    model_config = ConfigDict(extra="forbid")

    threshold: Probability
    rows: list[ErrorRow]
    issued: dict[Stratum, list[Anonymized]]


class Bundle(Contract):
    """What a brief bundle holds.

    The loop, the round it was written for, the pins, the threshold, the find section's accepted or
    rejected bits per prior round and its incumbent by file, and exactly the files written, by
    name under the bundle and sha256, the error table among them.
    """

    model_config = ConfigDict(extra="forbid")

    loop: Sha256
    written_at: Timestamp
    round: int = Field(ge=1)
    pins: TemplatePins
    threshold: Probability
    history: dict[Section, list[Verdict]]
    incumbents: dict[Section, CandidateFile]
    files: list[FileRecord]

    @model_validator(mode="after")
    def the_files_the_round_needs(self) -> Self:
        """Refuse a bundle whose files list lacks the error table's entry, or a brief's for a section it names an incumbent for."""

        listed_paths = {record.path for record in self.files}
        if ERROR_TABLE_FILE not in listed_paths:
            raise RuleError(("files",), TuneReason.NO_ERROR_TABLE_ENTRY)

        for section in self.incumbents:
            for template in TEMPLATES:
                if f"{section}/{template}.md" not in listed_paths:
                    raise RuleError(("files",), TuneReason.NO_BRIEF_ENTRY)

        return self


class ClauseTag(Contract):
    """One Tune session tag on a changed clause: the anonymized session, as the bundle issued it, and its stratum."""

    model_config = ConfigDict(extra="forbid")

    session: Anonymized
    stratum: Stratum


class Tags(Contract):
    """A proposer's support for its changes: per changed or added place of the set, the Tune session tags carrying it."""

    model_config = ConfigDict(extra="forbid")

    clauses: dict[Text, list[ClauseTag]]


class Problem(Contract):
    """One fault a check found, by position: the change, clause or leaf it is at, counted from one, the tag within a clause when it has one, and the fault, one fixed sentence; nothing of the records' text."""

    model_config = ConfigDict(extra="forbid")

    position: int | None = Field(default=None, ge=1)
    tag: int | None = Field(default=None, ge=1)
    fault: ValidationFault


class Check(Contract):
    """One check of a candidate: its name, whether it holds, and the problems it found, none when it holds and one at least when it fails."""

    model_config = ConfigDict(extra="forbid")

    name: CheckName
    holds: bool
    problems: list[Problem]

    @model_validator(mode="after")
    def problems_as_it_holds(self) -> Self:
        """Refuse a check that holds with a problem, or fails without one: a failing check with no problem would say nothing of what failed."""

        if self.holds and self.problems:
            raise RuleError(("problems",), TuneReason.HOLDS_WITH_A_PROBLEM)

        if not self.holds and not self.problems:
            raise RuleError(("problems",), TuneReason.FAILS_WITHOUT_A_PROBLEM)

        return self


class Validation(Contract):
    """A candidate for the find section in one round against the baseline it was derived from and its tags, under one bundle: the bundle record and its error table by hash, the three checks in their order, and whether all hold."""

    model_config = ConfigDict(extra="forbid")

    loop: Sha256
    round: int = Field(ge=1, le=MAX_ROUNDS)
    section: Section
    written_at: Timestamp
    candidate: CandidateFile
    baseline: CandidateFile
    bundle: FileRecord
    error_table: FileRecord
    checks: list[Check]
    valid: bool

    @model_validator(mode="after")
    def the_three_checks_and_the_bit_they_give(self) -> Self:
        """Refuse a check list other than the three in order, each once, or a bit other than every check holding."""

        names = [check.name for check in self.checks]
        if names != list(VALIDATION_CHECKS):
            raise RuleError(("checks",), TuneReason.NOT_THE_THREE_CHECKS)

        if self.valid != all(check.holds for check in self.checks):
            raise RuleError(("valid",), TuneReason.NOT_THE_CHECKS_BIT)

        return self

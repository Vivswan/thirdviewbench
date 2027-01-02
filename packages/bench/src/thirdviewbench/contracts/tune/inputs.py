"""What the tune commands take: the find section's auxiliary questions, the loop's vocabulary, a pinned file, an audit run and a split's runs, the shadow-model runs, a candidate with its runs, and a question set file as the log names it."""

from typing import Self

from pydantic import ConfigDict, Field, model_validator

from thirdviewbench.contracts.questions import Name, Overall
from thirdviewbench.contracts.refusal import Contract, RuleError, Text, TextPath
from thirdviewbench.contracts.sessions import ModelId
from thirdviewbench.contracts.tune.words import (
    FileStem,
    Sha256,
    TuneReason,
    distinct_names,
)
from thirdviewbench.data.tune.constants import STRATA, VIEWS, Stratum, View


class Auxiliary(Contract):
    """The find section's questions a candidate keeps the baseline's text of: every question that is neither the overall nor a leaf, in the set's order, and those among them that offer classes, whose classes it keeps too."""

    model_config = ConfigDict(extra="forbid")

    questions: list[Name]
    choices: list[Name]


class Vocabulary(Contract):
    """The loop's vocabulary, derived from the baseline set's find section and frozen in the loop at Round 0: how the overall is read, the leaves in the set's order, and the auxiliary questions.

    The overall's name and class and the leaf names are frozen; every question's text, the
    overall's among them, stays a candidate's to change.
    """

    model_config = ConfigDict(extra="forbid")

    overall: Overall
    leaves: list[Name]
    auxiliary: Auxiliary

    @model_validator(mode="after")
    def names_apart(self) -> Self:
        """Refuse a leaf named twice, an auxiliary question that is the overall, a leaf or one named before, or an auxiliary choice outside the auxiliary questions or named before."""

        distinct_names(self.leaves, ("leaves",))
        taken = {self.overall.question, *self.leaves}
        for index, name in enumerate(self.auxiliary.questions):
            if name in taken:
                raise RuleError(("auxiliary", "questions", index), TuneReason.NOT_APART)

            taken.add(name)

        chosen: set[str] = set()
        for index, name in enumerate(self.auxiliary.choices):
            if name not in self.auxiliary.questions or name in chosen:
                raise RuleError(
                    ("auxiliary", "choices", index), TuneReason.NOT_AN_AUXILIARY_CHOICE
                )

            chosen.add(name)

        return self


class FileRecord(Contract):
    """A file a record pins: its path and the sha256 of its bytes."""

    model_config = ConfigDict(extra="forbid")

    path: Text
    sha256: Sha256


class RunFile(Contract):
    """One audit run as the loop pins it: its records file and the counts.json beside it, each by path and sha256."""

    model_config = ConfigDict(extra="forbid")

    records: FileRecord
    counts: FileRecord


class Runs(Contract):
    """One split's audit runs: the units file, and under the find call the records files whose readings are read, in run order, each with its counts.json beside it. A relative path is from this record's own folder."""

    model_config = ConfigDict(extra="forbid")

    units: TextPath
    records: dict[View, list[TextPath]] = Field(
        description="Under the find call, the records.jsonl of each run, run 1 first."
    )

    @model_validator(mode="after")
    def a_run_under_the_find_call_each_once(self) -> Self:
        """Refuse a records map without the find call's runs, one with none, or one listing a file twice."""

        if set(self.records) != set(VIEWS):
            raise RuleError(("records",), TuneReason.NOT_THE_FIND_CALLS)

        for view, paths in self.records.items():
            if not paths:
                raise RuleError(("records", view), TuneReason.NO_RUN)

            if len({str(path) for path in paths}) != len(paths):
                raise RuleError(("records", view), TuneReason.FILE_TWICE)

        return self


class ShadowRuns(Contract):
    """A candidate's runs under the locked shadow model: the model's name as the locks record names it, and per Tune stratum the Runs record. Listed in the log when present, never scored."""

    model_config = ConfigDict(extra="forbid")

    model: ModelId
    tune: dict[Stratum, TextPath]

    @model_validator(mode="after")
    def both_strata(self) -> Self:
        """Refuse shadow runs short of a Tune stratum."""

        if set(self.tune) != set(STRATA):
            raise RuleError(("tune",), TuneReason.NOT_BOTH_STRATA)

        return self


class Candidate(Contract):
    """A candidate question set with its runs: the set's file, its Tune runs per stratum, its Val runs once it advanced, and its shadow-model runs when they were made. A relative path is from this record's own folder."""

    model_config = ConfigDict(extra="forbid")

    name: FileStem
    questions: TextPath
    tune: dict[Stratum, TextPath] = Field(
        description="Per Tune stratum, the Runs record of the candidate's runs on it, both strata."
    )
    val: TextPath | None = Field(
        default=None, description="The Runs record on Val, None before it advanced."
    )
    shadow: ShadowRuns | None = Field(
        default=None,
        description="The candidate's Tune runs under the locked shadow model, None when none were made.",
    )

    @model_validator(mode="after")
    def both_strata(self) -> Self:
        """Refuse a candidate short of a Tune stratum."""

        if set(self.tune) != set(STRATA):
            raise RuleError(("tune",), TuneReason.NOT_BOTH_STRATA)

        return self


class CandidateFile(Contract):
    """A question set file as the log names it: by name, path and the sha256 of its bytes."""

    model_config = ConfigDict(extra="forbid")

    name: FileStem
    path: Text
    sha256: Sha256

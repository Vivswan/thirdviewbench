"""The loop's identity: a split as the loop froze it, the sealed split before the lock, the brief's templates as pinned, the loop record written once at Round 0, and Round 0's reading."""

from pathlib import Path
from typing import ClassVar, Self

from pydantic import ConfigDict, Field, model_validator

from thirdviewbench.contracts.questions import Name
from thirdviewbench.contracts.refusal import (
    Contract,
    Given,
    RuleError,
    SetContract,
    Text,
)
from thirdviewbench.contracts.root import Timestamp
from thirdviewbench.contracts.tune.inputs import (
    CandidateFile,
    FileRecord,
    RunFile,
    Vocabulary,
)
from thirdviewbench.contracts.tune.score import (
    SectionNoise,
    TuneScore,
    ValScore,
    ViewNoise,
)
from thirdviewbench.contracts.tune.words import (
    SCORED_SPLITS,
    ScoredSplit,
    Sha256,
    SplitName,
    TuneReason,
    distinct_names,
)
from thirdviewbench.data.tune.constants import (
    SECTIONS,
    VIEWS,
    Section,
    View,
)


def find_runs_on_every_split(
    runs: dict[ScoredSplit, dict[View, list[RunFile]]],
) -> None:
    """Refuse pinned runs short of a run of the find call on a scored split, under any of its views: the evidence every reading of the loop rests on.

    Raises:
        RuleError: a split lists no run under a view of the find call, at the split's place.
    """

    for split in SCORED_SPLITS:
        by_view = runs.get(split, {})
        for view in VIEWS:
            if not by_view.get(view):
                raise RuleError(("runs", split), TuneReason.NO_FIND_RUN)


class SplitRecord(Contract):
    """A split as the loop froze it: its units file, how many units, sessions and positives it lists, its session set by hash, and under the find section the measured leaves, those with positives at or over the floor."""

    model_config = ConfigDict(extra="forbid")

    name: SplitName
    units: Given
    units_sha256: Sha256
    count: int = Field(ge=0)
    sessions: int = Field(ge=0)
    sessions_sha256: Sha256 = Field(
        description="The sha256 of the distinct session ids sorted and joined by newlines: what the splits were checked disjoint over at Round 0."
    )
    positives: int = Field(ge=0)
    measured_leaves: dict[Section, list[Name]]

    @model_validator(mode="after")
    def measured_once_under_the_section(self) -> Self:
        """Refuse a measured leaf twice, or the find section missing."""

        if set(self.measured_leaves) != set(SECTIONS):
            raise RuleError(("measured_leaves",), TuneReason.ONE_SECTION)

        for section, names in self.measured_leaves.items():
            distinct_names(names, ("measured_leaves", section))

        return self


class SealedSplit(Contract):
    """The sealed split as the loop knows it before the lock: its units file by sha256 and its session set by count and hash, no label read, no count of positives, no measured leaf."""

    model_config = ConfigDict(extra="forbid")

    units: Given
    units_sha256: Sha256
    sessions: int = Field(ge=1)
    sessions_sha256: Sha256


class TunePrompts(SetContract):
    """The brief's three templates, prompts/tune.yaml's shape: one text per template name, each rendered with the generator's fields and nothing else."""

    model_config = ConfigDict(extra="forbid")

    what: ClassVar[str] = "a templates file"

    proposer: Text
    trimmer: Text
    merger: Text


class TemplatePins(Contract):
    """The brief's templates as pinned at Round 0: the templates file by its path and the sha256 of its bytes, which the generator refuses to see move."""

    model_config = ConfigDict(extra="forbid")

    pinned_at: Timestamp
    templates: FileRecord


class Loop(Contract):
    """The loop's identity, written once at Round 0 and read and verified by every later command.

    Its id is the sha256 of the record with the id left out, so a changed field is a changed id.
    The rest: the seed and the resamples, the baseline and the vocabulary derived from it, the
    template pins, the three scored splits and the sealed split's identity, the runs the find call
    reads, the baseline's characters, the Round-0 run files by hash, the Round-0 record, the locks
    record, and where the log, the lock and the replay live.
    """

    model_config = ConfigDict(extra="forbid")

    id: Sha256
    created_at: Timestamp
    root: Text
    seed: int
    resamples: int = Field(ge=1)
    baseline: CandidateFile
    vocabulary: Vocabulary = Field(
        description="The vocabulary the baseline set's find section declares, frozen here at Round 0: what every reading loads, every brief lists and every validation holds a candidate to."
    )
    pins: TemplatePins
    splits: dict[ScoredSplit, SplitRecord]
    sealed: SealedSplit
    reading_runs: dict[View, int]
    chars: dict[Section, int]
    runs: dict[ScoredSplit, dict[View, list[RunFile]]]
    round0: FileRecord
    locks: FileRecord = Field(
        description="The Tune-only locks record under the root, made before Round 0, by path and sha256."
    )
    rounds_path: Text
    lock_path: Text
    replay_path: Text

    @model_validator(mode="after")
    def whole(self) -> Self:
        """Refuse a loop that is not whole.

        Short of a scored split, the reading runs, the characters or a split's runs; a split
        listing no run of the find call, the evidence every reading rests on; a split measuring a
        leaf outside the vocabulary; a root that is not an absolute resolved path; or a Round 0,
        log, lock or replay path other than the canonical one under the root.
        """

        root = Path(self.root)
        if not root.is_absolute() or str(root) != str(root.resolve()):
            raise RuleError(("root",), TuneReason.NOT_ABSOLUTE)

        expected = {
            ("round0", "path"): (self.round0.path, root / "round0.json"),
            ("locks", "path"): (self.locks.path, root / "locks.json"),
            ("rounds_path",): (self.rounds_path, root / "rounds.jsonl"),
            ("lock_path",): (self.lock_path, root / "lock.json"),
            ("replay_path",): (self.replay_path, root / "replay.json"),
        }
        for place, (given, canonical) in expected.items():
            if given != str(canonical):
                raise RuleError(place, TuneReason.NOT_CANONICAL)

        if set(self.splits) != set(SCORED_SPLITS):
            raise RuleError(("splits",), TuneReason.THREE_SPLITS)

        if set(self.reading_runs) != set(VIEWS):
            raise RuleError(("reading_runs",), TuneReason.ONE_SECTION)

        if set(self.chars) != set(SECTIONS):
            raise RuleError(("chars",), TuneReason.ONE_SECTION)

        if set(self.runs) != set(SCORED_SPLITS):
            raise RuleError(("runs",), TuneReason.THREE_SPLITS)

        find_runs_on_every_split(self.runs)

        for name, split in self.splits.items():
            for section, leaves in split.measured_leaves.items():
                for index, leaf in enumerate(leaves):
                    if leaf not in self.vocabulary.leaves:
                        raise RuleError(
                            ("splits", name, "measured_leaves", section, index),
                            TuneReason.LEAF_NOT_FROZEN,
                        )

        return self


class Round0(Contract):
    """Round 0's reading, pinned by the loop record by sha256: the Val noise of the find call and of the find section, and the baseline's own Tune and Val scores."""

    model_config = ConfigDict(extra="forbid")

    written_at: Timestamp
    views: dict[View, ViewNoise]
    sections: dict[Section, SectionNoise]
    tune: dict[Section, TuneScore]
    val: dict[Section, ValScore]

    @model_validator(mode="after")
    def the_section_and_its_view(self) -> Self:
        """Refuse a Round 0 short of the find call's noise or the find section's noise or score."""

        if set(self.views) != set(VIEWS):
            raise RuleError(("views",), TuneReason.ONE_SECTION)

        for name, table in (
            ("sections", self.sections),
            ("tune", self.tune),
            ("val", self.val),
        ):
            if set(table) != set(SECTIONS):
                raise RuleError((name,), TuneReason.ONE_SECTION)

        return self

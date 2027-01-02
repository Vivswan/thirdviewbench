"""The merge of one batch's family labels into the frozen units file, under the labeling protocol of 2026-12-28: the label and the leaves a majority of the panel gave, the adjudication queue, the agreement figures, and a record with every sha256.

Reads: --questions, a question set file, or --vocabulary, a loop record, exactly one, for the
vocabulary the merge orders its leaves by and reads the positive rule from, derived from the set's
find section as the loop derives it, or the one the loop froze at Round 0, read through the loop's
own reader with its pins verified; --batch, the batch's unlabeled units file from the split
sampler, whose rows give the session and uuid of every unit in order, the placeholder fields left
unread; --families, the panel's family files, one per family and named by it as <family>.jsonl, an
odd count of PANEL_FLOOR or more with distinct stems under NAME_RULE, each one row per unit of the
batch, in the family row shape (the units contract's keys plus confidence and reason); under
apply-adjudication, --adjudication, the adjudicator's picks for the queued units. Makes no model
call and reads no session log.

Writes under --out: <batch stem>-merged.jsonl in the units contract's shape, agreement.json,
adjudication-queue.jsonl, and record.json with every input's and output's sha256. The merged file
is written only once every positive carries a leaf: a batch with a queued unit gets its merged file
from apply-adjudication, never a half-decided one from merge, and a merged file already under --out
is never overwritten. record.json lists the panel in the order given, the operator's statement of
it; the other outputs are the same whatever that order, since the merge takes the rows in the
families' name order. Every input is read once, whole, and validated before anything is written,
every hash in record.json is of the bytes that read returned or the kit wrote but the vocabulary's
source, a set pinned by its bytes and a loop by its verified id, and a refusal names a file by its
name alone, never its folder, a key the file wrote by its position, and leaves nothing under --out.

Claims, under the protocol, a majority being more than half of an odd panel (2 of 3, 3 of 5, 4 of
7), the panel odd since an even one could tie on the label and a tie could only be settled
positive: the label is the majority's; a positive's leaves are the leaves a majority gave it, each
a leaf of the vocabulary, in its order; a positive's class of the overall question is the class
that means pushback and a negative's is not, as the vocabulary's overall declares them; a positive
no leaf of which reaches a majority is queued with the union of every family's leaves, and the
adjudicator's pick, 1 or more leaves from that union, becomes its leaves; the choices are kept when
a majority gave the same choices as a whole, since a half-set the units contract refuses must never
be written; agreement.json carries Fleiss' kappa and the exact agreement rate on the label over the
batch, and per leaf of the vocabulary the exact agreement among the units positive by majority, a
family that labeled the unit negative counting as giving no leaf.

The flow per batch: each family labels the batch under the labeler brief and writes its file; the
merge writes the queue, the agreement, the record, and the merged file when no unit is queued;
when the queue is not empty, the adjudication session writes its picks and apply-adjudication
writes the merged file and a record naming the adjudication file too. Run from anywhere:

    uv run python -m thirdviewbench.data.tune.labeling.merge --questions SET.yaml --batch units-x.jsonl --families <family>.jsonl [<family>.jsonl ...] --out DIR
    uv run python -m thirdviewbench.data.tune.labeling.merge apply-adjudication --vocabulary loop.json --batch units-x.jsonl --families ... --adjudication adjudication.jsonl --out DIR
"""

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from thirdviewbench.arguments import given_output_folder
from thirdviewbench.contracts.calibration import Label, LabelingReason, Unit
from thirdviewbench.contracts.questions import Name
from thirdviewbench.contracts.refusal import RuleError
from thirdviewbench.contracts.sessions import HarnessSessionId
from thirdviewbench.contracts.tune.inputs import Vocabulary
from thirdviewbench.data.tune.access import read_question_set, vocabulary_of
from thirdviewbench.data.tune.labeling.panel import (
    NAME_RULE,
    ODD_RULE,
    PANEL_FLOOR,
    check_panel_size,
    is_family_name,
)
from thirdviewbench.data.tune.labeling.util import (
    BatchUnit,
    Input,
    InputRefusalError,
    Parser,
    UnitKey,
    digest,
    existing_file,
    given,
    key_of,
    made_folder,
    present,
    read_batch,
    read_input,
    rows_of,
    write_file,
)
from thirdviewbench.data.tune.loop import read_loop
from thirdviewbench.data.tune.util import given_path

# The protocol the merge follows, written into every record.
PROTOCOL = "2026-12-28"

# The two flags the vocabulary comes under, one of them given: a question set file, or a loop record it was frozen in.
QUESTIONS = "questions"
LOOP = "vocabulary"
Source = Literal["questions", "vocabulary"]

# The places every rate of agreement.json is written to.
PLACES = 4

# The key the units contract carries the reader's choices under, the one spelling of it here.
CHOICES = "choices"

# The names of the outputs under --out, the merged file's taken from the batch's stem.
QUEUE_NAME = "adjudication-queue.jsonl"
AGREEMENT_NAME = "agreement.json"
RECORD_NAME = "record.json"
MERGED_SUFFIX = "-merged.jsonl"

# Why a family gave its label, one code per row from this closed list: the labeler brief's own words, quoted as the rows carry them, new_task among them.
PositiveReason = Literal["names_fault", "fault_revealed", "rule_reask"]
NegativeReason = Literal["new_task", "substance", "acknowledgment", "artifact", "relay"]
Reason = PositiveReason | NegativeReason
POSITIVE_REASONS = frozenset(get_args(PositiveReason))


class FamilyRow(Unit):
    """One row of a family file: the unit as the units contract has it, its leaves any names until the merge holds them to the vocabulary, with the labeler's confidence in the row and the reason code for its label."""

    confidence: int = Field(
        ge=1,
        le=3,
        description="How sure the labeler is of the row: 3 sure, 2 probable, 1 a coin flip.",
    )
    reason: Reason = Field(description="Why the label, one code of the closed list.")

    @model_validator(mode="after")
    def reason_with_the_label(self) -> Self:
        """Refuse a positive's reason on a negative row and a negative's on a positive one, which the schema cannot say across fields."""

        if (self.label == "positive") != (self.reason in POSITIVE_REASONS):
            raise RuleError(("reason",), LabelingReason.REASON_AGAINST_LABEL)

        return self


class QueuedUnit(BaseModel):
    """One row of adjudication-queue.jsonl: a unit positive by majority with no leaf at a majority, and the union of every family's leaves the adjudicator picks from."""

    model_config = ConfigDict(extra="forbid")

    session: HarnessSessionId = Field(description="The unit's session id.")
    uuid: HarnessSessionId = Field(description="The unit's uuid.")
    union: list[Name] = Field(
        min_length=1,
        description="Every leaf any family gave the unit, in the vocabulary's order.",
    )


class Adjudication(BaseModel):
    """One row of adjudication.jsonl: the adjudicator's pick for one queued unit, 1 or more leaves from the union."""

    model_config = ConfigDict(extra="forbid")

    session: HarnessSessionId = Field(description="The unit's session id.")
    uuid: HarnessSessionId = Field(description="The unit's uuid.")
    union: list[Name] = Field(
        min_length=1,
        description="The union as the queue gave it, copied, so the pick is checked against the union it was made from.",
    )
    pick: list[Name] = Field(
        min_length=1, description="The leaves picked, each in the union, each once."
    )
    reason: PositiveReason = Field(
        description="Why the pick, one code of the closed list's positive side."
    )

    @model_validator(mode="after")
    def pick_within_the_union(self) -> Self:
        """Refuse a pick naming a leaf outside the union or one twice, by the leaf's place, which the schema cannot say across fields."""

        seen: set[str] = set()
        for index, leaf in enumerate(self.pick):
            if leaf not in self.union:
                raise RuleError(("pick", index), LabelingReason.PICK_OUTSIDE_THE_UNION)

            if leaf in seen:
                raise RuleError(("pick", index), LabelingReason.PICK_AGAIN)

            seen.add(leaf)

        return self


class LeafAgreement(BaseModel):
    """One leaf's exact agreement among the units positive by majority."""

    model_config = ConfigDict(extra="forbid")

    leaf: Name = Field(description="The leaf.")
    agreed: int = Field(
        ge=0,
        description="Positives on which every family agrees on the leaf: all gave it, or none did.",
    )
    rate: float | None = Field(
        description="agreed over the positives, to PLACES, None when there is no positive."
    )


class Agreement(BaseModel):
    """agreement.json: the panel's families against each other over one batch, on the label and on the leaves."""

    model_config = ConfigDict(extra="forbid")

    units: int = Field(ge=1, description="The units of the batch.")
    positives: int = Field(ge=0, description="Units positive by majority.")
    unanimous: int = Field(ge=0, description="Units every family gave one label.")
    exact_rate: float = Field(description="unanimous over units, to PLACES.")
    fleiss_kappa: float | None = Field(
        description="Fleiss' kappa on the label over the units, to PLACES; None when every vote of the batch is one label, where chance agreement is total and kappa undefined."
    )
    leaves: list[LeafAgreement] = Field(
        description="One per leaf of the vocabulary, in its order."
    )


class FileRecord(BaseModel):
    """One file the merge read or wrote: its name, never its folder, and its sha256."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="The file's name.")
    sha256: str = Field(description="The file's sha256, lowercase hex.")


class Counts(BaseModel):
    """The merged file's units: by label, the adjudicated among the positives, and the leaves over the positives."""

    model_config = ConfigDict(extra="forbid")

    units: int = Field(ge=0, description="The units of the merged file.")
    positives: int = Field(ge=0, description="Units labeled positive.")
    negatives: int = Field(ge=0, description="Units labeled negative.")
    adjudicated: int = Field(
        ge=0, description="Positives whose leaves came from the adjudication."
    )
    leaves: dict[str, int] = Field(
        description="Per leaf of the vocabulary, in its order, the positives carrying it."
    )


class VocabularySource(BaseModel):
    """The file the merge took its vocabulary from: under --questions the question set, by its name and its bytes' sha256; under --vocabulary the loop record, by its name and its id, the sha256 the record was verified over."""

    model_config = ConfigDict(extra="forbid")

    source: Source = Field(description="The flag the file came under.")
    file: FileRecord = Field(description="The file, by name and sha256.")


class Record(BaseModel):
    """record.json: every input and output by sha256, the vocabulary's source among them, so the family files and the merged file freeze together, with the counts of the merged file once it is written."""

    model_config = ConfigDict(extra="forbid")

    protocol: str = Field(description="The protocol the merge followed, PROTOCOL.")
    vocabulary: VocabularySource = Field(
        description="The file the vocabulary came from, under which flag."
    )
    batch: FileRecord = Field(description="The batch's unlabeled units file.")
    families: dict[str, FileRecord] = Field(
        description="The family files, by family in the order given, the operator's statement of the panel."
    )
    adjudication: FileRecord | None = Field(
        description="The adjudication file under apply-adjudication, None under merge."
    )
    outputs: dict[str, FileRecord] = Field(
        description="The files written, by role: queue, agreement, and merged once every positive carries a leaf."
    )
    queued: int = Field(
        ge=0, description="Units still waiting for the adjudication, 0 once merged."
    )
    counts: Counts | None = Field(
        description="The merged file's counts, None while a unit is queued."
    )

    @model_validator(mode="after")
    def merged_once_nothing_is_queued(self) -> Self:
        """Refuse a merged output or counts beside a queued unit, and their absence with none queued, which the schema cannot say across fields."""

        settled = self.queued == 0
        if ("merged" in self.outputs) != settled or (
            self.counts is not None
        ) != settled:
            raise RuleError((), LabelingReason.MERGED_AGAINST_QUEUE)

        return self


class Votes(NamedTuple):
    """One unit of the batch with its rows, one per family in the families' name order whatever order the files were given, so the outputs built from them owe nothing to that order."""

    unit: BatchUnit
    rows: tuple[FamilyRow, ...]


def choices_of(row: Unit) -> dict[str, str]:
    """The reader's choices of a row by choice name: with unit_of, the one place the merge touches the choices field."""

    return row.choices


def rate(part: int, whole: int) -> float | None:
    """`part` over `whole` to PLACES, None when `whole` is zero: undefined, never zero."""

    if whole == 0:
        return None

    return round(part / whole, PLACES)


def record_of(source: Input) -> FileRecord:
    """The record of an input as read: its name and the sha256 of the bytes that read returned."""

    return FileRecord(name=source.file.name, sha256=source.sha256)


def require_within(
    source: Input, number: int, row: FamilyRow, vocabulary: Vocabulary
) -> None:
    """Refuse a row outside the vocabulary: a leaf outside its leaves, by the leaf's position, or a label against the class of the overall question, when the overall is read from a choice question.

    The protocol's rule, which the units contract left to the question set: a positive's class
    of the overall question is the class that means pushback and a negative's is not.

    Raises:
        InputRefusalError: the row is outside the vocabulary, named by the file's name and the line.
    """

    for index, leaf in enumerate(row.leaves):
        if leaf not in vocabulary.leaves:
            raise InputRefusalError.at(
                source.file,
                f"leaves.{index}: names a leaf outside the vocabulary",
                number,
            )

    overall = vocabulary.overall
    if overall.choice is None:
        return

    if (row.label == "positive") != (
        row.choices.get(overall.question) == overall.choice
    ):
        raise InputRefusalError.at(
            source.file, f"{CHOICES}: {LabelingReason.OVERALL_AGAINST_LABEL}", number
        )


def read_family(
    source: Input, batch: list[BatchUnit], vocabulary: Vocabulary
) -> dict[UnitKey, FamilyRow]:
    """The family file's rows by unit, exactly the batch's units, each within the vocabulary.

    Raises:
        InputRefusalError: a row outside the family row shape or the vocabulary, or a unit listed twice or outside the batch, named by name and line; a unit of the batch with no row, named by the file's name and the unit.
    """

    wanted = {key_of(unit) for unit in batch}
    rows: dict[UnitKey, FamilyRow] = {}
    for number, row in rows_of(FamilyRow, source):
        require_within(source, number, row, vocabulary)
        if key_of(row) not in wanted:
            raise InputRefusalError.at(
                source.file,
                f"unit {row.session} {row.uuid} is outside the batch",
                number,
            )

        if key_of(row) in rows:
            raise InputRefusalError.at(
                source.file, f"unit {row.session} {row.uuid} is listed twice", number
            )

        rows[key_of(row)] = row

    missing = [unit for unit in batch if key_of(unit) not in rows]
    if missing:
        first = missing[0]
        raise InputRefusalError.at(
            source.file,
            f"unit {first.session} {first.uuid} has no row, {len(missing)} of {len(batch)} missing",
        )

    return rows


def family_paths(paths: list[Path]) -> dict[str, Path]:
    """The family files by family, in the order given, each family named by its file's stem.

    Raises:
        InputRefusalError: a stem outside NAME_RULE, or a family given twice, named by the file's name; a count under PANEL_FLOOR or even, named by the flag.
    """

    by_family: dict[str, Path] = {}
    for path in paths:
        family = path.stem
        if not is_family_name(family):
            raise InputRefusalError.at(path, f"the stem is no family name: {NAME_RULE}")

        if family in by_family:
            raise InputRefusalError.at(path, f"the family {family} is given twice")

        by_family[family] = path

    check_panel_size(len(by_family))

    return by_family


def read_adjudications(
    source: Input, queue: list[QueuedUnit]
) -> dict[UnitKey, Adjudication]:
    """The adjudication file's picks by unit, exactly the queue's units, each made from the queue's union.

    Raises:
        InputRefusalError: a row outside the adjudication shape, a unit adjudicated twice or outside the queue, or a pick made from another union, named by name and line; a queued unit with no adjudication, named by the file's name and the unit.
    """

    unions = {key_of(queued): queued.union for queued in queue}
    picks: dict[UnitKey, Adjudication] = {}
    for number, pick in rows_of(Adjudication, source):
        if key_of(pick) not in unions:
            raise InputRefusalError.at(
                source.file,
                f"unit {pick.session} {pick.uuid} is not in the queue",
                number,
            )

        if key_of(pick) in picks:
            raise InputRefusalError.at(
                source.file,
                f"unit {pick.session} {pick.uuid} is adjudicated twice",
                number,
            )

        if pick.union != unions[key_of(pick)]:
            raise InputRefusalError.at(
                source.file,
                f"unit {pick.session} {pick.uuid} was adjudicated from another union",
                number,
            )

        picks[key_of(pick)] = pick

    missing = [queued for queued in queue if key_of(queued) not in picks]
    if missing:
        first = missing[0]
        raise InputRefusalError.at(
            source.file,
            f"unit {first.session} {first.uuid} has no adjudication, {len(missing)} of {len(queue)} missing",
        )

    return picks


def majority_of(size: int) -> int:
    """The fewest votes that are more than half of a panel of `size`: 2 of 3, 3 of 5, 4 of 7."""

    return size // 2 + 1


def majority_label(rows: tuple[FamilyRow, ...]) -> Label:
    """The label a majority of the rows give, which an odd panel always has."""

    positives = sum(row.label == "positive" for row in rows)
    if positives >= majority_of(len(rows)):
        return "positive"

    return "negative"


def leaves_at(
    rows: tuple[FamilyRow, ...], votes: int, leaves: Sequence[str]
) -> list[str]:
    """The leaves `votes` or more of the rows give, in the vocabulary's order, `leaves`: the union at 1, the agreed leaves at majority_of(len(rows))."""

    tally = Counter(leaf for row in rows for leaf in row.leaves)

    return [leaf for leaf in leaves if tally[leaf] >= votes]


def agreed_choices(rows: tuple[FamilyRow, ...]) -> dict[str, str]:
    """The choices a majority of the rows give alike, as one whole, in the key order of the first such row, the rows standing in the families' name order; none when no whole set reaches that.

    Each row's choices pass the units contract together, so counting them whole
    keeps the merged unit from carrying a half-set the contract refuses, as an
    agreed object with a split fixed_after would be.
    """

    needed = majority_of(len(rows))
    counted = Counter(tuple(sorted(choices_of(row).items())) for row in rows)
    for row in rows:
        choices = choices_of(row)
        if choices and counted[tuple(sorted(choices.items()))] >= needed:
            return dict(choices)

    return {}


def unit_of(
    unit: BatchUnit, label: Label, leaves: list[str], choices: dict[str, str]
) -> Unit:
    """A merged unit in the units contract's shape, the choices key present only when some choice is agreed, as the units files are written today."""

    if choices:
        return Unit(
            session=unit.session,
            uuid=unit.uuid,
            label=label,
            leaves=leaves,
            choices=choices,
        )

    return Unit(session=unit.session, uuid=unit.uuid, label=label, leaves=leaves)


def decide(votes: Votes, leaves: Sequence[str]) -> Unit | QueuedUnit:
    """The unit the panel's rows settle, or the queued unit when the label is positive with no leaf at a majority, its leaves in the vocabulary's order, `leaves`."""

    label = majority_label(votes.rows)
    if label == "negative":
        return unit_of(votes.unit, label, [], agreed_choices(votes.rows))

    agreed = leaves_at(votes.rows, majority_of(len(votes.rows)), leaves)
    if not agreed:
        return QueuedUnit(
            session=votes.unit.session,
            uuid=votes.unit.uuid,
            union=leaves_at(votes.rows, 1, leaves),
        )

    return unit_of(votes.unit, label, agreed, agreed_choices(votes.rows))


def settled(
    votes: Votes,
    decision: Unit | QueuedUnit,
    picks: dict[UnitKey, Adjudication],
    leaves: Sequence[str],
) -> Unit:
    """The decision as a unit: itself when settled, else the queued unit as a positive carrying the adjudicator's pick in the vocabulary's order, `leaves`."""

    if isinstance(decision, Unit):
        return decision

    pick = picks[key_of(decision)].pick
    picked = [leaf for leaf in leaves if leaf in pick]

    return unit_of(votes.unit, "positive", picked, agreed_choices(votes.rows))


def fleiss_kappa(table: Sequence[tuple[int, ...]]) -> float | None:
    """Fleiss' kappa over `table`, one row per unit holding the raters per category, every row summing to the same count of raters; None when every rating fell in one category, where chance agreement is total and kappa undefined."""

    raters = sum(table[0])
    per_unit = [
        (sum(count * count for count in row) - raters) / (raters * (raters - 1))
        for row in table
    ]
    observed = sum(per_unit) / len(table)

    totals = [sum(column) for column in zip(*table, strict=True)]
    shares = [total / (len(table) * raters) for total in totals]
    chance = sum(share * share for share in shares)
    if chance == 1:
        return None

    return (observed - chance) / (1 - chance)


def agreement_of(votes: list[Votes], leaves: Sequence[str]) -> Agreement:
    """The agreement figures over the batch: kappa and the exact rate on the label, and per leaf of the vocabulary, `leaves`, the exact agreement among the units positive by majority."""

    table = []
    for unit in votes:
        positives = sum(row.label == "positive" for row in unit.rows)
        table.append((positives, len(unit.rows) - positives))

    unanimous = sum(len({row.label for row in unit.rows}) == 1 for unit in votes)
    positive_units = [unit for unit in votes if majority_label(unit.rows) == "positive"]
    agreements = []
    for leaf in leaves:
        agreed = sum(
            len({leaf in row.leaves for row in unit.rows}) == 1
            for unit in positive_units
        )
        agreements.append(
            LeafAgreement(
                leaf=leaf, agreed=agreed, rate=rate(agreed, len(positive_units))
            )
        )

    kappa = fleiss_kappa(table)

    return Agreement(
        units=len(votes),
        positives=len(positive_units),
        unanimous=unanimous,
        exact_rate=round(unanimous / len(votes), PLACES),
        fleiss_kappa=None if kappa is None else round(kappa, PLACES),
        leaves=agreements,
    )


def counts_of(units: list[Unit], adjudicated: int, leaves: Sequence[str]) -> Counts:
    """The merged file's counts, `adjudicated` the positives whose leaves came from the adjudication, per leaf of the vocabulary, `leaves`."""

    positives = [unit for unit in units if unit.label == "positive"]
    tally = Counter(leaf for unit in positives for leaf in unit.leaves)

    return Counts(
        units=len(units),
        positives=len(positives),
        negatives=len(units) - len(positives),
        adjudicated=adjudicated,
        leaves={leaf: tally[leaf] for leaf in leaves},
    )


def write_lines(path: Path, rows: Sequence[BaseModel]) -> FileRecord:
    """Write `rows` to `path` as JSON Lines, a key left unset on a row left out, and return the file's record, its sha256 of the bytes written."""

    data = "".join(
        row.model_dump_json(exclude_unset=True) + "\n" for row in rows
    ).encode("utf-8")
    write_file(path, data)

    return FileRecord(name=path.name, sha256=digest(data))


def write_json(path: Path, model: BaseModel) -> FileRecord:
    """Write `model` to `path` as indented JSON and return the file's record, its sha256 of the bytes written."""

    data = (model.model_dump_json(indent=2) + "\n").encode("utf-8")
    write_file(path, data)

    return FileRecord(name=path.name, sha256=digest(data))


def read_vocabulary(
    questions: Path | None, loop: Path | None
) -> tuple[Vocabulary, VocabularySource]:
    """The vocabulary under the one flag given, with its source: derived from the question set at `questions` as the loop derives it, or the one frozen in the loop record at `loop`, read through the loop's reader with its id and pins verified.

    Raises:
        ValueError: the file is refused, as the library's reader says, by the file's name and the kind.
    """

    if questions is not None:
        file = read_question_set(given_path(questions))
        return vocabulary_of(file), VocabularySource(
            source=QUESTIONS, file=FileRecord(name=questions.name, sha256=file.sha256)
        )

    assert loop is not None
    record = read_loop(given_path(loop))

    return record.vocabulary, VocabularySource(
        source=LOOP, file=FileRecord(name=loop.name, sha256=record.id)
    )


def merge(
    batch_path: Path,
    family_files: list[Path],
    adjudication_path: Path | None,
    out: Path,
    vocabulary: Vocabulary,
    source: VocabularySource,
) -> str:
    """Merge the batch under the family files, and the adjudication file when given, within the vocabulary and in its order, write the outputs under `out`, and return the one-line summary.

    Raises:
        InputRefusalError: an input refused, as the read functions say, or a merged file already under `out`.
    """

    merged_path = out / f"{batch_path.stem}{MERGED_SUFFIX}"
    if present(merged_path):
        raise InputRefusalError.at(
            merged_path, "already written, frozen; remove it to merge again"
        )

    leaves = vocabulary.leaves
    batch_source = read_input(given(batch_path))
    batch = read_batch(batch_source)
    paths = family_paths(family_files)
    sources = {family: read_input(given(path)) for family, path in paths.items()}
    families = {
        family: read_family(source, batch, vocabulary)
        for family, source in sources.items()
    }
    panel = sorted(paths)
    votes = [
        Votes(unit, tuple(families[family][key_of(unit)] for family in panel))
        for unit in batch
    ]
    decisions = [decide(unit, leaves) for unit in votes]
    queue = [decision for decision in decisions if isinstance(decision, QueuedUnit)]

    adjudication = None
    picks: dict[UnitKey, Adjudication] = {}
    if adjudication_path is not None:
        adjudication_source = read_input(given(adjudication_path))
        picks = read_adjudications(adjudication_source, queue)
        adjudication = record_of(adjudication_source)

    made_folder(out)
    outputs = {
        "queue": write_lines(out / QUEUE_NAME, queue),
        "agreement": write_json(out / AGREEMENT_NAME, agreement_of(votes, leaves)),
    }

    queued = len(queue) if adjudication is None else 0
    counts = None
    if queued == 0:
        units = [
            settled(unit, decision, picks, leaves)
            for unit, decision in zip(votes, decisions, strict=True)
        ]
        outputs["merged"] = write_lines(merged_path, units)
        counts = counts_of(units, len(queue), leaves)

    record = Record(
        protocol=PROTOCOL,
        vocabulary=source,
        batch=record_of(batch_source),
        families={family: record_of(source) for family, source in sources.items()},
        adjudication=adjudication,
        outputs=outputs,
        queued=queued,
        counts=counts,
    )
    write_json(out / RECORD_NAME, record)

    if counts is None:
        return f"{len(batch)} units, {queued} queued for adjudication; the merged file waits for apply-adjudication; written under {out}"

    return f"{counts.units} units, {counts.positives} positive, {counts.negatives} negative, {counts.adjudicated} adjudicated; written under {out}"


def arguments(argv: list[str]) -> argparse.Namespace:
    """The command line parsed: the apply-adjudication form when `argv` opens with that word, the merge form otherwise, `adjudication` None under the latter."""

    apply = argv[:1] == ["apply-adjudication"]
    parser = Parser(
        prog="merge.py apply-adjudication" if apply else "merge.py",
        description=(
            "Merge one batch's family files into the frozen units file: the label and the leaves more than half of the panel gave, the panel odd so no label can tie;"
            " a positive with no leaf at a majority is queued for the adjudicator."
            + (" Folds the adjudicator's picks into the queued units." if apply else "")
        ),
    )
    vocabulary = parser.add_mutually_exclusive_group(required=True)
    vocabulary.add_argument(
        f"--{QUESTIONS}",
        type=existing_file,
        help="a question set file, whose find section gives the vocabulary as the loop derives it: the leaves in its order, and the overall question and class the positive rule follows",
    )
    vocabulary.add_argument(
        f"--{LOOP}",
        type=existing_file,
        help="a loop record, loop.json, whose frozen vocabulary the merge follows, read through the loop's reader with its pins verified; one of the two flags, never both",
    )
    parser.add_argument(
        "--batch",
        required=True,
        type=existing_file,
        help="the batch's unlabeled units file, which names every unit in order",
    )
    parser.add_argument(
        "--families",
        required=True,
        nargs="+",
        type=existing_file,
        metavar="FILE",
        help=f"the panel's family files, {PANEL_FLOOR} or more and {ODD_RULE}, distinct, each named by its family as <family>.jsonl ({NAME_RULE}); record.json lists them in the order given",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=given_output_folder,
        help="the folder the outputs go under, made when missing: outside the repository, or inside it where git ignores",
    )
    if apply:
        parser.add_argument(
            "--adjudication",
            required=True,
            type=existing_file,
            help="adjudication.jsonl, one pick per queued unit",
        )
    else:
        parser.set_defaults(adjudication=None)

    return parser.parse_args(argv[1:] if apply else argv)


def main(argv: list[str] | None = None) -> None:
    """Merge under the command line, print the summary, and exit with the refusal as one line when an input is refused, the vocabulary's file by the library's own reader."""

    args = arguments(sys.argv[1:] if argv is None else argv)
    try:
        vocabulary, source = read_vocabulary(args.questions, args.vocabulary)
        summary = merge(
            args.batch,
            args.families,
            args.adjudication,
            Path(args.out.given),
            vocabulary,
            source,
        )
    except ValueError as error:
        raise SystemExit(f"merge: {error}") from error

    print(summary)


if __name__ == "__main__":
    main()

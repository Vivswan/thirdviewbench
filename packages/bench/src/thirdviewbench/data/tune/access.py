"""Every read of the audit's records, the units files and the question set files, through the library's own readers, in one module, so a change in those readers is one edit here.

Reads: a units file through read_units, a records.jsonl through read_records with its counts.json
through run_beside, a question set file through question_source. Writes nothing. Claims: a reading
scores every listed unit of a split, a refused, never asked or unrecorded answer at 0.0 and
never dropped; the find call's overall is read as the run's measured overall declares it; a
leaf's score is its raw probability under its own name; the leaves a split and a reading carry are
the loop's frozen vocabulary's, derived here from the baseline set's find section. Every run is
read for a named question set file and a named split: a run asked under another file, or covering
another units file than the split's, is refused before a record of it is read.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Concatenate

import numpy as np

from thirdviewbench.contracts.audit import AuditRecord, Run
from thirdviewbench.contracts.questions import Overall
from thirdviewbench.contracts.refusal import (
    Place,
    field_place,
    key_place,
    line_place,
    refuse,
)
from thirdviewbench.contracts.sessions import ModelId, Sha256
from thirdviewbench.contracts.tune.inputs import (
    Auxiliary,
    CandidateFile,
    FileRecord,
    RunFile,
    Runs,
    Vocabulary,
)
from thirdviewbench.data.audit.call.questions import overall_of, question_source
from thirdviewbench.data.audit.records.records import read_records
from thirdviewbench.data.audit.report import (
    probability_of,
    run_beside,
    truth_of,
    was_asked,
)
from thirdviewbench.data.audit.walk.units import read_units
from thirdviewbench.data.tune.constants import (
    FIND,
    OVERALL,
    QUESTION_SET_SUFFIX,
    SECTIONS,
    VIEWS,
    Section,
    View,
)
from thirdviewbench.data.tune.reading import Reading
from thirdviewbench.data.tune.shapes import QuestionSetFile, SectionTexts, Split
from thirdviewbench.data.tune.util import (
    GivenPath,
    is_file_at,
    listed,
    read_record,
    require_record_shape,
    sha256_at,
    under,
)
from thirdviewbench.readers.refused import one_line, why

# The audit's run record beside a records file.
COUNTS = "counts.json"


def sourced[**Rest, T](
    read: Callable[Concatenate[GivenPath, Rest], T],
) -> Callable[Concatenate[GivenPath, Rest], T]:
    """The one boundary every reader of a file a command names is defined under.

    An OS error anywhere in the read, on the file's own bytes or on a file it pins or lists, is a
    refusal by the file's place and the errno's kind, never a traceback, a path or the system's
    text; a reader's own refusal passes as it is.
    """

    @wraps(read)
    def reading(given: GivenPath, *rest: Rest.args, **more: Rest.kwargs) -> T:
        try:
            return read(given, *rest, **more)
        except OSError as error:
            refuse(ValueError(f"{given.where}: {why(error)}"))

    return reading


def placed[T](given: GivenPath, read: Callable[[Path], T]) -> T:
    """A library reader run over the file given, its own refusal said again by the file's place: the library names the path it was handed, which a record stored or a command resolved, and a line names the place instead, with the kind the library gave.

    Raises:
        ValueError: the reader refused, by the place and the kind, or an OS error stopped it, by the place and the errno's kind.
    """

    try:
        return read(given.path)
    except OSError as error:
        refuse(ValueError(f"{given.where}: {why(error)}"))
    except ValueError as error:
        refuse(ValueError(placed_refusal(error, given)))


def placed_refusal(error: ValueError, given: GivenPath) -> str:
    """A library's refusal said by the file's place.

    The prefix the library names the path by, the basename and a colon, or the basename, a colon
    and a line number, gives way to the place, or the place and the line; a line opening otherwise
    is said whole under the place. A renderer of the error's kind: nothing of the path reaches its
    result.
    """

    text = one_line(error)
    name = given.path.name + ":"
    if not text.startswith(name):
        return f"{given.where}: {text}"

    rest = text[len(name) :]
    number, colon, kind = rest.partition(": ")
    if colon and number.isdigit():
        return f"{line_place(given.where, int(number))}: {kind}"

    return f"{given.where}: {rest.lstrip()}"


@dataclass(frozen=True)
class Audit:
    """One records.jsonl read whole with the audit's run record beside it: its path, the questions file and prompts file the records were asked under, the standing record per turn, the run, and both files by hash."""

    path: Path
    where: Place
    questions_sha256: Sha256
    prompts_sha256: Sha256
    by_turn: dict[tuple[str, str], AuditRecord]
    run: Run
    files: RunFile


@dataclass(frozen=True)
class RunPaths:
    """A Runs record resolved: itself as given, its units file, and under the find call its records files in run order, each once, each by its place under the record and its path."""

    given: GivenPath
    units: GivenPath
    records: dict[View, list[GivenPath]]

    def every_file(self) -> list[GivenPath]:
        """Every file a load would read: the record, the units file, each records file and the counts beside it."""

        files = [self.given, self.units]
        for records in self.records.values():
            for record in records:
                files.extend([record, counts_beside(record)])

        return files


def counts_beside(records: GivenPath) -> GivenPath:
    """The audit's run record beside a records file, by its fixed name under the records file's place."""

    return GivenPath(field_place(records.where, COUNTS), records.path.with_name(COUNTS))


@dataclass(frozen=True)
class Loaded:
    """A Runs record loaded for one question set file on one split.

    The split, under the find call the reading of each run in run order, the characters per
    section the runs were asked under, the questions file and prompts file they share, the models
    their calls name, and the run files by hash.
    """

    where: Place
    path: Path
    split: Split
    readings: dict[View, list[Reading]]
    chars: dict[Section, int]
    questions_sha256: Sha256
    prompts_sha256: Sha256
    models: tuple[ModelId, ...]
    files: dict[View, list[RunFile]]


def run_paths(given: GivenPath) -> RunPaths:
    """The Runs record given with every file it names resolved from the record's folder and placed under it.

    Raises:
        ValueError: the file is no .json file, cannot be read or holds no record of the model, or the find call lists one file twice under two spellings.
    """

    require_record_shape(given, "a Runs record")
    runs = read_record(Runs, given)
    records = {}
    for view in VIEWS:
        files = [
            listed(given, f"records.{view}", number, record)
            for number, record in enumerate(runs.records[view], 1)
        ]
        if len({file.path for file in files}) != len(files):
            raise ValueError(f"{given.where}: records.{view} lists a file twice")

        records[view] = files

    return RunPaths(
        given=given, units=under(given, "units", runs.units), records=records
    )


def read_split(given: GivenPath, vocabulary: Vocabulary) -> Split:
    """The units file given as a split under the loop's vocabulary: a truth for the overall and for each of its leaves.

    Raises:
        ValueError: the file is outside the units contract, by its place and the line, or a unit names a leaf outside the vocabulary, by the file's place and the unit's number.
    """

    units = placed(given, read_units)
    for number, unit in enumerate(units.units, 1):
        if any(leaf not in vocabulary.leaves for leaf in unit.leaves):
            raise ValueError(
                f"{given.where}: unit {number}: names a leaf outside the loop's vocabulary"
            )

    truth = {
        question: np.array(
            [truth_of(unit, question) for unit in units.units], dtype=bool
        )
        for question in (OVERALL, *vocabulary.leaves)
    }

    return Split(
        path=given.path,
        sha256=units.sha256,
        sessions=tuple(unit.session for unit in units.units),
        uuids=tuple(unit.uuid for unit in units.units),
        truth=truth,
    )


def require_covered(where: Place, run: Run, split: Split) -> None:
    """Refuse a run whose own record names no units file, or another than the split's.

    Raises:
        ValueError: the run covered no --units file, or one with another sha256.
    """

    if run.units is None:
        raise ValueError(
            f"{where}: the run covered no units file, which a split's run always does"
        )

    if run.units.sha256 != split.sha256:
        raise ValueError(
            f"{where}: the run covered another units file than the split's, by sha256"
        )


def read_audit(given: GivenPath, split: Split) -> Audit:
    """The records file given with its counts.json, one standing record per turn, read for the split.

    The run record is read first and checked against the split before any record is read.

    Raises:
        ValueError: the records file is missing or holds no record, no sound counts.json is beside
            it, the run covered another units file than the split's, a record is outside its
            contract, two records stand for one turn, or a record was asked under another questions
            file or prompts file than the run record says, each one line naming
            the file by its place.
    """

    if not is_file_at(given):
        raise ValueError(f"{given.where}: no such records file")

    counts = counts_beside(given)
    run = placed(counts, run_beside).run
    require_covered(counts.where, run, split)
    records = placed(given, read_records)
    if not records:
        raise ValueError(f"{given.where}: holds no record")

    by_turn: dict[tuple[str, str], AuditRecord] = {}
    for number, record in enumerate(records, 1):
        turn = (record.session_id, record.uuid)
        if turn in by_turn:
            raise ValueError(f"{key_place(given.where, number)}: stands twice")

        asked_under = (record.questions_sha256, record.prompts_sha256)
        if asked_under != (run.questions_sha256, run.prompts_sha256):
            raise ValueError(
                f"{key_place(given.where, number)}: asked under another questions file "
                "or prompts file than counts.json says"
            )

        by_turn[turn] = record

    return Audit(
        path=given.path,
        where=given.where,
        questions_sha256=run.questions_sha256,
        prompts_sha256=run.prompts_sha256,
        by_turn=by_turn,
        run=run,
        files=RunFile(
            records=FileRecord(path=str(given.path), sha256=sha256_at(given)),
            counts=FileRecord(path=str(counts.path), sha256=sha256_at(counts)),
        ),
    )


def chars_of(audit: Audit) -> dict[Section, int]:
    """The characters of the question texts the records were asked under: the find call's."""

    return dict.fromkeys(SECTIONS, audit.run.question_texts.find)


def answer_of(answers: dict, question: str) -> tuple[float, bool]:
    """A yes-or-no question's probability from a call's answers and whether one was read: 0.0 and False for a refusal or a question never asked."""

    if not was_asked(answers, question):
        return 0.0, False

    probability = probability_of(answers, question)
    if probability is None:
        return 0.0, False

    return probability, True


def reading_of(
    split: Split, audit: Audit, view: View, vocabulary: Vocabulary
) -> Reading:
    """The find call's reading on the split from one run: per listed unit, the overall as the run's measured overall declares it and each leaf of the vocabulary by name, a unit with no record at 0.0 throughout."""

    questions = (OVERALL, *vocabulary.leaves)
    overall = audit.run.measured[view].overall
    probability = {question: np.zeros(split.count) for question in questions}
    answered = {question: np.zeros(split.count, dtype=bool) for question in questions}
    for index, turn in enumerate(zip(split.sessions, split.uuids, strict=True)):
        record = audit.by_turn.get(turn)
        if record is None:
            continue

        answers = record.find.answers
        read = None
        if was_asked(answers, overall.question):
            read = overall_of(answers, overall)
        probability[OVERALL][index] = 0.0 if read is None else read
        answered[OVERALL][index] = read is not None
        for leaf in vocabulary.leaves:
            probability[leaf][index], answered[leaf][index] = answer_of(answers, leaf)

    return Reading(
        view=view,
        sessions=split.sessions,
        uuids=split.uuids,
        truth={question: split.truth[question] for question in questions},
        probability=probability,
        answered=answered,
        prompts_sha256=audit.prompts_sha256,
    )


def require_asked_under(audit: Audit, file: CandidateFile) -> None:
    """Refuse a run asked under another question set file than the one it is read for.

    Raises:
        ValueError: the run's questions file sha256 is not the file's.
    """

    if audit.questions_sha256 != file.sha256:
        raise ValueError(
            f"{audit.where}: the run was asked under another questions file than the one "
            "it is read for"
        )


@sourced
def load_runs(
    given: GivenPath, units_sha256: str, file: CandidateFile, vocabulary: Vocabulary
) -> Loaded:
    """The Runs record given loaded as the question set `file`'s runs on the frozen split with that units hash, the split and the readings under the loop's vocabulary.

    The units file's bytes are checked against the frozen sha256 before a label of it is parsed,
    and every run against the split and the file before its records are read. The readings are
    under the find call in run order.

    Raises:
        ValueError: the record, the units file or a records file is refused, the units file cannot
            be read or is not the frozen split's by hash, a run covered another units file or was asked
            under another question set, or the runs disagree on their question texts or their prompts
            file, each one line by the record's place and the kind.
    """

    paths = run_paths(given)
    if sha256_at(paths.units) != units_sha256:
        raise ValueError(f"{given.where}: names a units file of another hash")

    split = read_split(paths.units, vocabulary)

    readings: dict[View, list[Reading]] = {}
    files: dict[View, list[RunFile]] = {}
    audits: list[Audit] = []
    for view, records in paths.records.items():
        for record in records:
            audit = read_audit(record, split)
            require_asked_under(audit, file)
            audits.append(audit)
            readings.setdefault(view, []).append(
                reading_of(split, audit, view, vocabulary)
            )
            files.setdefault(view, []).append(audit.files)

    if not audits:
        raise ValueError(f"{given.where}: lists no run")

    first = audits[0]
    for audit in audits[1:]:
        if audit.run.question_texts != first.run.question_texts:
            raise ValueError(
                f"{given.where}: lists runs asked under different question texts; one Runs "
                "record holds one question set's runs"
            )
        if audit.prompts_sha256 != first.prompts_sha256:
            raise ValueError(
                f"{given.where}: lists runs asked under different prompts files; one Runs "
                "record holds one prompts file's runs"
            )

    return Loaded(
        where=given.where,
        path=given.path,
        split=split,
        readings=readings,
        chars=chars_of(first),
        questions_sha256=first.questions_sha256,
        prompts_sha256=first.prompts_sha256,
        models=tuple(
            sorted(
                {
                    record.find.requested_model
                    for audit in audits
                    for record in audit.by_turn.values()
                }
            )
        ),
        files=files,
    )


@sourced
def read_question_set(given: GivenPath) -> QuestionSetFile:
    """The question set file given, read whole through the library's loader, in the library's format, under the boundary.

    Raises:
        ValueError: the path does not carry the format's suffix, the file is outside the contract, by its place and the library's kind, or an OS error stopped the read, by its place and the kind.
    """

    if given.path.suffix != QUESTION_SET_SUFFIX:
        raise ValueError(
            f"{given.where}: a question set file is {QUESTION_SET_SUFFIX}, the library's "
            "format"
        )

    source = placed(given, question_source)
    sections = {}
    for name, texts in source.texts.sections().items():
        sections[name] = SectionTexts(
            overall_question=texts.overall.question,
            overall_choice=texts.overall.choice,
            leaves=tuple(texts.leaves),
            questions=dict(texts.questions),
            choices={
                question: dict(classes) for question, classes in texts.choices.items()
            },
        )

    return QuestionSetFile(
        path=given.path,
        sha256=source.sha256,
        sections=sections,
    )


def vocabulary_of(file: QuestionSetFile) -> Vocabulary:
    """The loop's vocabulary as the find section of the question set declares it.

    How the overall is read, the leaves in the set's order, and the auxiliary questions: every
    question of the section that is neither the overall nor a leaf, in file order, and those
    among them that offer classes.
    """

    texts = file.sections[FIND]
    measured = {texts.overall_question, *texts.leaves}
    questions = [name for name in texts.questions if name not in measured]

    return Vocabulary(
        overall=Overall(question=texts.overall_question, choice=texts.overall_choice),
        leaves=list(texts.leaves),
        auxiliary=Auxiliary(
            questions=questions,
            choices=[name for name in questions if name in texts.choices],
        ),
    )


def file_of(name: str, file: QuestionSetFile, path: Path) -> CandidateFile:
    """A question set file read whole, as the log names it: by name, by `path`, the resolved one a record stores, and by the sha256 of its bytes."""

    return CandidateFile(name=name, path=str(path), sha256=file.sha256)


def candidate_file(name: str, given: GivenPath) -> CandidateFile:
    """The question set file given as the log names it, its bytes hashed.

    Raises:
        ValueError: the file is outside the contract.
    """

    return file_of(name, read_question_set(given), given.path)

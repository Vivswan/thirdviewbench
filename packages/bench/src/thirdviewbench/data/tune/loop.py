"""The loop's identity: one record written at Round 0 under the artifacts root, its id the sha256 of the record itself.

Every later command reads and verifies it before it touches an input, so the seed, the resamples,
the baseline and the vocabulary derived from it, the template pins, the frozen splits, the reading
runs and the Round-0 files are one set for the whole loop. A changed field is a changed id, and a
second Round 0, lock, replay, selection, gate, validation or bundle under the same root is refused
by the presence of the first. Every record the loop reads under itself is held to its vocabulary:
a leaf name outside it is refused where the record is loaded.
"""

import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel

from thirdviewbench.contracts.refusal import (
    Place,
    field_place,
    line_place,
    named_place,
    refuse,
    round_place,
)
from thirdviewbench.contracts.tune.inputs import (
    CandidateFile,
    FileRecord,
    RunFile,
    Vocabulary,
)
from thirdviewbench.contracts.tune.locks import Locks
from thirdviewbench.contracts.tune.loop import (
    Loop,
    SealedSplit,
    TemplatePins,
    TunePrompts,
)
from thirdviewbench.contracts.tune.replay import LeafCollapse
from thirdviewbench.contracts.tune.score import LeafRow
from thirdviewbench.contracts.tune.words import SCORED_SPLITS
from thirdviewbench.data.tune.access import sourced
from thirdviewbench.data.tune.constants import (
    RESAMPLES,
    SEED,
    TEMPLATE_FIELDS,
    TEMPLATES,
    Section,
    View,
)
from thirdviewbench.data.tune.util import (
    GivenPath,
    canonical,
    document_of,
    identified_document,
    identity_of,
    is_file_at,
    pinned_path,
    read_input,
    require_absent,
    require_tune_side,
    sha256_at,
    sha256_of,
    sha256_of_text,
    validated,
)
from thirdviewbench.readers import unread
from thirdviewbench.readers.json_line import JsonLineError, lines_of, loaded_json
from thirdviewbench.readers.question_sets import read_set
from thirdviewbench.readers.refused import why

# The files a loop keeps under its root, by name, the Tune-only locks among them, the folder its rounds' records live in, and the numbered attempts a candidate's validations are written as.
LOOP_FILE = "loop.json"
ROUND0_FILE = "round0.json"
ROUNDS_FILE = "rounds.jsonl"
LOCK_FILE = "lock.json"
LOCKS_FILE = "locks.json"
SHADOW_FILE = "shadow.json"
REPLAY_FILE = "replay.json"
ROUNDS_DIR = "rounds"
SELECTION_FILE = "selection.json"
GATE_FILE = "gate.json"
VALIDATIONS_DIR = "validations"
ATTEMPT = re.compile(r"^(?P<sha>[0-9a-f]{64})-(?P<attempt>\d+)\.json$")
BUNDLE_DIR = "bundle"
BUNDLE_FILE = "bundle.json"
LOCK_DIR = "lock"

# A placeholder as a template writes one: a dollar sign, then a known field name, braced or bare.
PLACEHOLDER = re.compile(
    r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}|(?P<bare>[A-Za-z_][A-Za-z0-9_]*))"
)

# The field a score, a split and a sealed verdict keep their measured leaves under, which the vocabulary check reads through every nested record.
MEASURED_LEAVES = "measured_leaves"


def with_identity(loop: Loop) -> Loop:
    """The loop with its id set to its own identity."""

    return loop.model_copy(update={"id": identity_of(loop)})


def sessions_sha256(sessions: Sequence[str]) -> str:
    """A session set as the loop records it: the sha256 of the distinct ids sorted and joined by newlines."""

    return sha256_of_text("\n".join(sorted(set(sessions))))


def sessions_of(given: GivenPath) -> list[str]:
    """A units file's session ids, one per line: each line's session read, no label, leaf or choice parsed; how the sealed set is read, and how every split is read before a label of it is.

    Raises:
        ValueError: a line is no JSON object with a session id, named by the file's place and the line, or the file lists no unit.
    """

    sessions = []
    for number, line in lines_of(read_input(given)):
        try:
            record = loaded_json(line)
        except JsonLineError:
            refuse(
                ValueError(
                    f"{line_place(given.where, number)}: no JSON object with a session id"
                )
            )

        fields = record if isinstance(record, dict) else None
        if fields is None:
            raise ValueError(
                f"{line_place(given.where, number)}: no JSON object with a session id"
            )

        session = fields.get("session")
        if not isinstance(session, str) or session == "":
            raise ValueError(f"{line_place(given.where, number)}: no session id")

        sessions.append(session)

    if not sessions:
        raise ValueError(f"{given.where}: lists no unit")

    return sessions


def sealed_identity(given: GivenPath, sessions: Sequence[str]) -> SealedSplit:
    """The sealed split as the loop records it: the units file by sha256, the session set by count and hash, nothing of what the set holds."""

    return SealedSplit(
        units=str(given.path),
        units_sha256=sha256_at(given),
        sessions=len(set(sessions)),
        sessions_sha256=sessions_sha256(sessions),
    )


def require_distinct[K: str](files: Mapping[K, GivenPath]) -> None:
    """Refuse two splits declared on one units file, by the files' bytes.

    Args:
        files: per split name, its units file.

    Raises:
        ValueError: two names hash to one file, or one cannot be read, by its place.
    """

    seen: set[str] = set()
    for given in files.values():
        sha = sha256_at(given)
        if sha in seen:
            raise ValueError("two splits share a units file")

        seen.add(sha)


def require_disjoint(splits: Mapping[str, Sequence[str]]) -> None:
    """Refuse two splits that share a session: Tune, Val and Sealed are whole sessions apart.

    Args:
        splits: per split name, its session ids.

    Raises:
        ValueError: two splits share a session, named with the count.
    """

    names = list(splits)
    for index, one in enumerate(names):
        for other in names[index + 1 :]:
            shared = set(splits[one]) & set(splits[other])
            if shared:
                raise ValueError(
                    f"the {one} and {other} splits share {len(shared)} session(s); the "
                    "splits are whole sessions apart"
                )


def require_fresh(root: Path) -> None:
    """Refuse a root that already holds a loop or a Round 0.

    Raises:
        ValueError: loop.json or round0.json is under the root.
    """

    require_absent(canonical(LOOP_FILE, root / LOOP_FILE), "the loop")
    require_absent(canonical(ROUND0_FILE, root / ROUND0_FILE), "Round 0")


def placeholders_of(text: str, where: Place) -> list[str]:
    """Every placeholder the text names, in order: each dollar sign must open a known field, braced or bare; a dollar sign opening anything else is refused, so a malformed placeholder never reaches a bundle.

    Raises:
        ValueError: a dollar sign is not followed by a field name, or names a field the generator does not fill, named with its line.
    """

    names = []
    for number, line in enumerate(text.split("\n"), 1):
        position = 0
        while (at := line.find("$", position)) != -1:
            match = PLACEHOLDER.match(line, at)
            if match is None:
                raise ValueError(
                    f"{line_place(where, number)}: a dollar sign opens no field name at "
                    f"column {at + 1}"
                )

            name = match.group("braced") or match.group("bare")
            if name not in TEMPLATE_FIELDS:
                raise ValueError(
                    f"{line_place(where, number)}: names a field the generator does not fill"
                )

            names.append(name)
            position = match.end()

    return names


def require_template_text(text: str, where: Place) -> None:
    """Refuse a template text that is no template: one naming none of the generator's fields, one with a malformed placeholder, or one naming an unknown field.

    Raises:
        ValueError: the text names no $field, has a malformed placeholder, or names an unknown field, each by its line under `where`.
    """

    if not placeholders_of(text, where):
        raise ValueError(
            f"{where}: names none of the generator's fields "
            f"({', '.join(f'${field}' for field in TEMPLATE_FIELDS)}), so it is no template"
        )


def templates_of(given: GivenPath) -> TunePrompts:
    """The three templates of the file at `given`, prompts/tune.yaml's shape, read through the shared loader and each text checked as a template.

    Raises:
        ValueError: the file is no .yaml file, cannot be read, is outside the contract, or a text is no template, each named by `given`'s place and never by a text.
    """

    texts = read_set(given.path, TunePrompts, str(given.where)).texts
    for name in TEMPLATES:
        require_template_text(getattr(texts, name), field_place(given.where, name))

    return texts


def pins_of(given: GivenPath, *, pinned_at: str) -> TemplatePins:
    """The templates file pinned: its path and the sha256 of its bytes, not from a Val or sealed folder, every text a template.

    Raises:
        ValueError: the path names Val or the sealed set, is not a file, or the file is outside prompts/tune.yaml's shape or holds a text that is no template.
    """

    require_tune_side(given)
    if not is_file_at(given):
        raise ValueError(f"{given.where}: no such templates file")

    templates_of(given)

    return TemplatePins(
        pinned_at=pinned_at,
        templates=FileRecord(path=str(given.path), sha256=sha256_at(given)),
    )


def require_same_files(pinned: Sequence[FileRecord], what: str, where: Place) -> None:
    """Refuse a pinned file that is gone or whose bytes no longer hash as pinned, named by `where`, the record that pins it as the argument gave it, and by what it is to that record, never by its stored path.

    Raises:
        ValueError: a file moved, or an OS error stopped its hashing, named by the place, what it is and the kind.
    """

    for record in pinned:
        path = pinned_path(record.path)
        try:
            if not unread.is_file_at(path):
                raise ValueError(f"{where}: {what} is gone")

            digest = sha256_of(path)
        except OSError as error:
            refuse(ValueError(f"{where}: {what}: {why(error)}"))

        if digest != record.sha256:
            raise ValueError(f"{where}: {what} has moved from the pinned sha256")


def same_runs(
    listed: Mapping[View, Sequence[RunFile]], pinned: Mapping[View, Sequence[RunFile]]
) -> bool:
    """Whether the listed runs are the pinned ones: the same records and counts hashes in the same order."""

    return {
        view: [(run.records.sha256, run.counts.sha256) for run in runs]
        for view, runs in listed.items()
    } == {
        view: [(run.records.sha256, run.counts.sha256) for run in runs]
        for view, runs in pinned.items()
    }


def require_same_runs(
    listed: Mapping[View, Sequence[RunFile]],
    pinned: Mapping[View, Sequence[RunFile]],
    where: Place,
    what: str,
) -> None:
    """Refuse runs that are not the pinned ones, file for file in run order.

    Raises:
        ValueError: the hashes differ, named by where they were listed and what they had to be.
    """

    if not same_runs(listed, pinned):
        raise ValueError(
            f"{where}: the runs are not {what}, file for file in run order"
        )


def baseline_file(baseline: CandidateFile) -> FileRecord:
    """The baseline question set as a pinned file."""

    return FileRecord(path=baseline.path, sha256=baseline.sha256)


def scored_split_files(loop: Loop) -> list[FileRecord]:
    """Every scored split's units file as pinned."""

    return [
        FileRecord(path=loop.splits[name].units, sha256=loop.splits[name].units_sha256)
        for name in SCORED_SPLITS
    ]


def verify(loop: Loop, where: Place) -> None:
    """Refuse a loop whose Round 0, locks record, baseline file, templates, frozen units files or Round-0 run files no longer hash as pinned, or whose seed or resamples are not the locked ones, each said under `where`, the loop as the argument gave it.

    Raises:
        ValueError: a pinned file moved, named by what it is to the loop, or the numbers are not the locked ones.
    """

    if loop.resamples != RESAMPLES or loop.seed != SEED:
        raise ValueError(
            f"{where}: the loop runs {loop.resamples} resamples under the seed {loop.seed}, "
            f"not the locked {RESAMPLES} under {SEED}"
        )

    require_same_files([loop.round0], "Round 0", where)
    require_same_files([loop.locks], "the locks record", where)
    require_same_files(
        [baseline_file(loop.baseline)], "the baseline question set", where
    )
    require_same_files([loop.pins.templates], "the templates file", where)

    require_same_files(scored_split_files(loop), "a frozen units file", where)
    require_same_files(
        [FileRecord(path=loop.sealed.units, sha256=loop.sealed.units_sha256)],
        "the sealed units file",
        where,
    )
    for split, by_view in loop.runs.items():
        for view, runs in by_view.items():
            require_same_files(
                [record for run in runs for record in (run.records, run.counts)],
                f"a Round-0 {split} {view} run file",
                where,
            )


def require_under_root(loop: Loop, given: GivenPath) -> None:
    """Refuse a loop record whose recorded root is not the record's own folder, exactly: a copy elsewhere never reopens the loop.

    Raises:
        ValueError: the folder differs.
    """

    if Path(loop.root) != given.path.parent:
        raise ValueError(
            f"{given.where}: the loop names a root that is not its own folder; a copy "
            "elsewhere never reopens the loop"
        )


@sourced
def read_loop(given: GivenPath) -> Loop:
    """The loop record given, verified under the boundary: its id over the document as written, then its pins.

    Raises:
        ValueError: the record is outside its model, its id is not its own, a file it pins moved, or an OS error stopped a read, by the record's place and the kind.
    """

    document = identified_document(given, "the loop")
    loop = validated(Loop, document, given.where)
    require_under_root(loop, given)
    verify(loop, given.where)

    return loop


def read_locks(given: GivenPath) -> Locks:
    """The locks record given.

    Raises:
        ValueError: the file is not there or cannot be read, is no JSON object, or is outside the model, named by the file's place.
    """

    return validated(Locks, document_of(read_input(given), given.where), given.where)


def measured_names(field: object) -> Iterator[str]:
    """The names a measured_leaves field holds: a list of them, or a table of lists keyed by section."""

    if isinstance(field, dict):
        for names in field.values():
            yield from names
    elif isinstance(field, list):
        yield from field


def leaf_names(value: object) -> Iterator[str]:
    """Every leaf name a record carries, in the record's order: each score's measured leaves and leaf rows, a split's measured leaves, a sealed verdict's measured leaves and collapses, through every nested record, list and table."""

    if isinstance(value, (LeafRow, LeafCollapse)):
        yield value.leaf
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            field = getattr(value, name)
            if name == MEASURED_LEAVES:
                yield from measured_names(field)
            else:
                yield from leaf_names(field)
    elif isinstance(value, dict):
        for item in value.values():
            yield from leaf_names(item)
    elif isinstance(value, list):
        for item in value:
            yield from leaf_names(item)


def require_known_leaves(
    record: BaseModel, vocabulary: Vocabulary, where: Place
) -> None:
    """Refuse a record naming a leaf outside the loop's vocabulary, by the name's position among the record's leaf names.

    Raises:
        ValueError: a leaf name is outside the vocabulary.
    """

    for number, name in enumerate(leaf_names(record), 1):
        if name not in vocabulary.leaves:
            raise ValueError(
                f"{where}: leaf name {number} is outside the loop's vocabulary"
            )


def same_loop(loop: Loop, recorded: str, where: Place) -> None:
    """Refuse a record of another loop.

    Raises:
        ValueError: the recorded loop id is not this loop's.
    """

    if recorded != loop.id:
        raise ValueError(
            f"{where}: belongs to the loop {recorded[:12]}, not {loop.id[:12]}"
        )


def round_dir(loop: Loop, number: int) -> Path:
    """Where a round's records live under the loop's root."""

    return Path(loop.root) / ROUNDS_DIR / str(number)


def selection_path(loop: Loop, number: int, section: Section) -> GivenPath:
    """Where a round's one Tune selection lives, placed by its fixed name."""

    return canonical(SELECTION_FILE, round_dir(loop, number) / section / SELECTION_FILE)


def gate_path(loop: Loop, number: int, section: Section) -> GivenPath:
    """Where a round's one gate verdict lives, placed by its fixed name."""

    return canonical(GATE_FILE, round_dir(loop, number) / section / GATE_FILE)


def validations_dir(loop: Loop, number: int, section: Section) -> Path:
    """Where a round's validations live."""

    return round_dir(loop, number) / section / VALIDATIONS_DIR


def attempt_place(number: int, section: Section, attempt: int) -> Place:
    """The place of one validation attempt: the round, the section and the attempt's number."""

    return named_place(round_place(number, section), "validation attempt", attempt)


def attempt_files(
    loop: Loop, number: int, section: Section, sha256: str
) -> list[tuple[int, GivenPath]]:
    """Every file a candidate's validation attempts in a round were written to, by attempt number, each placed by its round, section and number."""

    folder = validations_dir(loop, number, section)
    found = []
    try:
        for path in folder.iterdir() if unread.is_folder_at(folder) else ():
            match = ATTEMPT.fullmatch(path.name)
            if match and match.group("sha") == sha256:
                attempt = int(match.group("attempt"))
                found.append(
                    (attempt, GivenPath(attempt_place(number, section, attempt), path))
                )
    except OSError as error:
        refuse(ValueError(f"{round_place(number, section)}: validations: {why(error)}"))

    return sorted(found)


def validation_attempts(
    loop: Loop, number: int, section: Section, sha256: str
) -> list[GivenPath]:
    """A candidate's validations in a round so far, by attempt number."""

    return [given for _, given in attempt_files(loop, number, section, sha256)]


def next_validation_path(
    loop: Loop, number: int, section: Section, sha256: str
) -> GivenPath:
    """Where the candidate's next validation attempt is written: one more than the last file's number, an attempt that reads as none counted among the files all the same."""

    numbers = [number for number, _ in attempt_files(loop, number, section, sha256)]
    attempt = max(numbers, default=0) + 1

    return GivenPath(
        attempt_place(number, section, attempt),
        validations_dir(loop, number, section) / f"{sha256}-{attempt}.json",
    )


def bundle_dir(loop: Loop, number: int) -> Path:
    """Where a round's one bundle lives."""

    return round_dir(loop, number) / BUNDLE_DIR


def locks_path(loop: Loop) -> GivenPath:
    """Where the loop's Tune-only locks are written, once, placed by its fixed name."""

    return canonical(LOCKS_FILE, Path(loop.root) / LOCKS_FILE)


def tradeoff_path(loop: Loop, section: Section) -> GivenPath:
    """Where the one trade-off lives, placed by its fixed name."""

    name = f"tradeoff-{section}.json"

    return canonical(name, Path(loop.root) / LOCK_DIR / name)


def selftest_path(loop: Loop, section: Section) -> GivenPath:
    """Where the one self-test lives, placed by its fixed name."""

    name = f"selftest-{section}.json"

    return canonical(name, Path(loop.root) / name)

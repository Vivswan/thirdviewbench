"""The tier as the runner reads it: tier.yaml, hashed as read, the sources, every source's sessions indexed by reference to their rows, the trajectories from every source's tasks table by their sessions, and the continuations by session.

A session is read from its row alone: the index keeps, per <source>/<id>, the row's coordinates,
the table's file, the row group and the offset, which the store's fetch reads one row group by, so
no session is read before the run needs it and no file whole. The index itself reads three scalar
columns of the sessions table and never a message. The trajectories are selected by the seed, and
the haystack walked for each is the tier's other sessions of the same family, in the seed's order.

Every refusal names a role, a flag, a trajectory by its position among the tier's, a source by
its position, a row by its number or its coordinates, or a figure: never a path under the tier
and never a line of a session.
"""

import hashlib
import random
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel

from thirdviewbench.contracts.build import Name
from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.contracts.root import (
    SOURCE_NAME,
    Hash,
    SessionId,
    SessionRef,
    Setting,
    Source,
    session_ref,
)
from thirdviewbench.contracts.run import BySplit, Selection
from thirdviewbench.contracts.store import (
    SOURCE_YAML,
    SOURCES_FOLDER,
    TIER_FILE,
    Checkpoint,
    TaskRow,
    TierFile,
    survey_message,
)
from thirdviewbench.contracts.survey.run import Message
from thirdviewbench.data.build.check.records import IdentityLines, earlier_row
from thirdviewbench.data.store import (
    CONTINUATIONS_TABLE,
    SESSIONS_TABLE,
    TASKS_TABLE,
    StoreError,
    Table,
    column_values,
    fetch_row,
    read_rows,
)
from thirdviewbench.readers.strict_yaml import loaded_yaml, parsed, refusal, validated
from thirdviewbench.readers.unread import is_file_at, is_folder_at
from thirdviewbench.run.replay.util import RunError

# A source folder's name, whole.
NAME = re.compile(rf"^{SOURCE_NAME}$")

# The columns of the sessions table the index reads: the row's id and the two identity fields every reader of a tier holds a source to, the messages never among them.
INDEX_COLUMNS = ("session_sha256", "source_id", "raw_session_sha256")


@dataclass(frozen=True)
class SourceFacts:
    """A source as the runner needs it: its folder name, its setting and its family."""

    name: Name
    setting: Setting
    family: str


@dataclass(frozen=True)
class Coordinates:
    """Where one row sits: the table's file, the row group and the offset in it, what the store's fetch reads the row back by, that group alone.

    Attributes:
        file: the table's file under its source.
        group: the row group's index, from zero.
        offset: the row's offset in the group, from zero.
    """

    file: Path
    group: int
    offset: int


@dataclass(frozen=True)
class Identity:
    """A session row's two identity fields, as the identity lines hold a source to them."""

    source_id: str
    raw_session_sha256: str | None


def place_of(position: int, count: int) -> str:
    """How a line names a trajectory: its position among the tier's trajectories, from one, in listing and file order, and their count, never its session."""

    return f"trajectory {position} of {count}"


@dataclass(frozen=True)
class Pointer:
    """One trajectory of the tier: its session, its position among the tier's, the source folder its row sits under, and the row.

    Attributes:
        id: the trajectory's own session's id, its key, which no line carries.
        position: its position among the tier's trajectories, from one.
        count: the tier's trajectories.
        source: the source folder the row sits under.
        task: the row.
    """

    id: SessionId
    position: int
    count: int
    source: Name
    task: TaskRow

    def place(self) -> str:
        """How a line names the trajectory: place_of over its position and the count."""

        return place_of(self.position, self.count)

    @property
    def session(self) -> str:
        """The trajectory's own session as a reference, <source>/<id>: the row's session under its source folder."""

        return session_ref(self.source, self.task.session_sha256)


@dataclass(frozen=True)
class Tier:
    """A tier read: its root, tier.yaml parsed and hashed, its sources, the coordinates of every session row and of every continuation row by session reference, and every trajectory's pointer by its session.

    Attributes:
        root: the tier's folder.
        tier_sha256: the sha256 of tier.yaml's bytes as read, the key every record of the run names the tier by.
        declared: tier.yaml parsed.
        sources: per source folder name, its facts, in listing order.
        index: per <source>/<id>, the session row's coordinates.
        continuations: per <source>/<id>, the continuation row's coordinates, for the sessions that have one.
        pointers: per session, its trajectory's pointer.
    """

    root: Path
    tier_sha256: Hash
    declared: TierFile
    sources: dict[Name, SourceFacts]
    index: dict[SessionRef, Coordinates]
    continuations: dict[SessionRef, Coordinates]
    pointers: dict[SessionId, Pointer]

    def position_of(self, ref: str) -> int:
        """The position of the reference's source among the sources, from one: how a line names it."""

        return list(self.sources).index(ref.split("/", 1)[0]) + 1

    def fetched[Row: BaseModel](
        self, ref: str, at: Coordinates, table: Table[Row]
    ) -> Row:
        """The row at the coordinates under the table's record, that row group alone read.

        Raises:
            RunError: no row group or no row at the coordinates, or the row outside its record, said by the source's position and the store's words.
            OSError: the file cannot be read.
        """

        try:
            return fetch_row(at.file, table, at.group, at.offset)
        except StoreError as error:
            refuse(RunError(f"source {self.position_of(ref)}: {error}"))

    def messages(self, ref: str) -> list[Message]:
        """The messages of the session `ref` names, its row fetched by its coordinates, in the survey's form with the kind as stored.

        Raises:
            RunError: the row outside its record or none at its coordinates, said by the source's position and the store's words.
            OSError: the file cannot be read.
        """

        row = self.fetched(ref, self.index[ref], SESSIONS_TABLE)

        return [survey_message(message) for message in row.messages]

    def checkpoints(self, ref: str) -> list[Checkpoint]:
        """The checkpoints of the session's continuation, in turn order; none for a session with no row.

        Raises:
            RunError: the row outside its record or none at its coordinates, said by the source's position and the store's words.
            OSError: the file cannot be read.
        """

        at = self.continuations.get(ref)
        if at is None:
            return []

        return self.fetched(ref, at, CONTINUATIONS_TABLE).checkpoints


def read_tier_file(root: Path) -> tuple[TierFile, Hash]:
    """tier.yaml under the root parsed under its contract, and the sha256 of its bytes as read, which every record of the run names the tier by.

    Raises:
        RunError: the file is outside the contract, said by its place and kind.
        OSError: the file is missing or cannot be read, the system's own refusal with its errno.
    """

    data = (root / TIER_FILE).read_bytes()
    try:
        declared = validated(loaded_yaml(data), TierFile)
    except (RefusalError, yaml.YAMLError) as error:
        refuse(RunError(f"{TIER_FILE}: {refusal(error)}"))

    return declared, hashlib.sha256(data).hexdigest()


def read_sources(root: Path) -> dict[Name, SourceFacts]:
    """Every source under sources/ with a source.yaml, by folder name.

    Raises:
        RunError: a source.yaml outside its contract, said by the source's position and the kind.
    """

    folder = root / SOURCES_FOLDER
    folders = sorted(folder.iterdir()) if is_folder_at(folder) else []
    sources: dict[Name, SourceFacts] = {}
    for position, entry in enumerate(folders, 1):
        file = entry / SOURCE_YAML
        if not NAME.match(entry.name) or not is_file_at(file):
            continue

        try:
            source = parsed(file, Source).root
        except (RefusalError, yaml.YAMLError) as error:
            refuse(RunError(f"source {position}: {refusal(error)}"))

        sources[entry.name] = SourceFacts(entry.name, source.setting, source.family)

    return sources


def column_of(
    file: Path, table: Table[BaseModel], column: str, position: int
) -> list[tuple[object, int, int]]:
    """One column of a source's table, each value held to its field, with every row's group and offset, in file order.

    Raises:
        RunError: no table of the store, no such column, or a value outside the field's contract, said by the source's position and the store's words.
        OSError: the file cannot be read.
    """

    try:
        return list(column_values(file, table, column))
    except StoreError as error:
        refuse(RunError(f"source {position}: {error}"))


def read_index(
    root: Path, sources: dict[Name, SourceFacts]
) -> dict[SessionRef, Coordinates]:
    """Every session row of every source by <source>/<id>, to its coordinates: the three index columns read and no message, one row per source and session, per source and source id and per source and raw session hash.

    Raises:
        RunError: a table or a value outside the contract, said by the source's position and the store's words; a row repeating the session, the source id or the raw session hash of an earlier row of its source, by both rows.
        OSError: a file cannot be read.
    """

    index: dict[SessionRef, Coordinates] = {}
    identities = IdentityLines()
    for position, name in enumerate(sources, 1):
        file = root / SOURCES_FOLDER / name / SESSIONS_TABLE.name
        if not is_file_at(file):
            continue

        sessions, source_ids, picked_runs = (
            column_of(file, SESSIONS_TABLE, column, position)
            for column in INDEX_COLUMNS
        )
        first_row: dict[str, int] = {}
        rows = zip(sessions, source_ids, picked_runs, strict=True)
        for number, (
            (session, group, offset),
            (source_id, _, _),
            (raw_session_sha256, _, _),
        ) in enumerate(rows, 1):
            earlier = earlier_row(first_row, str(session), number)
            if earlier is not None:
                raise RunError(
                    f"source {position} row {number}: repeats the session of row {earlier}"
                )

            identity = Identity(
                str(source_id),
                None if raw_session_sha256 is None else str(raw_session_sha256),
            )
            repeat = identities.repeat_of((name,), identity, f"row {number}")
            if repeat is not None:
                raise RunError(f"source {position} row {number}: {repeat}")

            index[session_ref(name, str(session))] = Coordinates(file, group, offset)

    return index


def read_continuations(
    root: Path, sources: dict[Name, SourceFacts]
) -> dict[SessionRef, Coordinates]:
    """Every continuation row of every source by <source>/<id>, to its coordinates: the session column read and no checkpoint, one row per session.

    Raises:
        RunError: a table or a value outside the contract, said by the source's position and the store's words; a row repeating the session of an earlier row of its file, by both rows.
        OSError: a file cannot be read.
    """

    found: dict[SessionRef, Coordinates] = {}
    for position, name in enumerate(sources, 1):
        file = root / SOURCES_FOLDER / name / CONTINUATIONS_TABLE.name
        if not is_file_at(file):
            continue

        first_row: dict[str, int] = {}
        column = column_of(file, CONTINUATIONS_TABLE, "session_sha256", position)
        for number, (session, group, offset) in enumerate(column, 1):
            earlier = earlier_row(first_row, str(session), number)
            if earlier is not None:
                raise RunError(
                    f"source {position} row {number}: repeats the session of row {earlier}"
                )

            found[session_ref(name, str(session))] = Coordinates(file, group, offset)

    return found


def read_tasks(
    root: Path, sources: dict[Name, SourceFacts]
) -> dict[SessionId, list[tuple[Name, TaskRow]]]:
    """Every trajectory row of every source's tasks table by its session, each with its source folder, in listing and file order: the table read whole where a session is read by the row.

    Raises:
        RunError: a table or a row outside the contract, said by the source's position and the store's words.
        OSError: a file cannot be read.
    """

    found: dict[SessionId, list[tuple[Name, TaskRow]]] = {}
    for position, name in enumerate(sources, 1):
        file = root / SOURCES_FOLDER / name / TASKS_TABLE.name
        if not is_file_at(file):
            continue

        try:
            rows = read_rows(file, TASKS_TABLE)
        except StoreError as error:
            refuse(RunError(f"source {position}: {error}"))

        for row in rows:
            found.setdefault(row.session_sha256, []).append((name, row))

    return found


def pointer_of(
    session: SessionId, found: list[tuple[Name, TaskRow]], position: int, count: int
) -> Pointer:
    """The one trajectory row under the session, named in every line by its position among the tier's `count` trajectories, its source the folder its row sits under, which the row names too.

    Raises:
        RunError: several rows under the session, or a row naming another source than its folder, each by the trajectory's place.
    """

    if len(found) > 1:
        raise RunError(
            f"{place_of(position, count)}: {len(found)} rows under {SOURCES_FOLDER}/"
        )

    ((source, row),) = found
    if row.source != source:
        raise RunError(
            f"{place_of(position, count)}: its row names another source than its folder"
        )

    return Pointer(session, position, count, source, row)


def references_held(pointer: Pointer, index: dict[SessionRef, Coordinates]) -> None:
    """The pointer's own session is in the index.

    Raises:
        RunError: the session the index lacks, by the trajectory's place.
    """

    if pointer.session not in index:
        raise RunError(f"{pointer.place()}: its session is not in the index")


def read_tier(root: Path) -> Tier:
    """The tier under `root`: every file the runner needs validated before anything is assembled, the session rows by their coordinates alone.

    Raises:
        RunError: a file outside its contract, a session with two trajectory rows, or a session the index lacks, each said by place.
        OSError: tier.yaml is missing, or a file cannot be read.
    """

    declared, tier_sha256 = read_tier_file(root)
    sources = read_sources(root)
    index = read_index(root, sources)
    continuations = read_continuations(root, sources)
    rows = read_tasks(root, sources)
    count = len(rows)
    pointers = {
        session: pointer_of(session, found, position, count)
        for position, (session, found) in enumerate(rows.items(), 1)
    }
    for pointer in pointers.values():
        references_held(pointer, index)

    return Tier(root, tier_sha256, declared, sources, index, continuations, pointers)


def source_of(tier: Tier, ref: str) -> SourceFacts:
    """The source a session reference sits under."""

    return tier.sources[ref.split("/", 1)[0]]


def of_setting(tier: Tier, pointers: list[Pointer], setting: Setting) -> list[Pointer]:
    """The pointers whose own session's source is of the setting."""

    return [
        pointer
        for pointer in pointers
        if source_of(tier, pointer.session).setting == setting
    ]


def selected(tier: Tier, setting: Setting, selection: Selection) -> list[Pointer]:
    """The trajectories the run covers: the split's, in its order, or as many of the setting as the count asks, selected by the tier's seed.

    Raises:
        RunError: a split the tier does not carry, a split or a tier with no trajectory of the setting, or a count past them.
    """

    if selection.kind == "split":
        split: BySplit = selection
        ids = tier.declared.splits.get(split.name)
        if ids is None:
            raise RunError(f"--split: the tier carries no split {split.name}")

        missing = [index for index, id in enumerate(ids, 1) if id not in tier.pointers]
        if missing:
            raise RunError(
                f"--split: entry {missing[0]} of {len(ids)} of the split {split.name} names no trajectory of the tier"
            )

        chosen = of_setting(tier, [tier.pointers[id] for id in ids], setting)
        if not chosen:
            raise RunError(
                f"--split: the split {split.name} has no trajectory of setting {setting}"
            )

        return chosen

    pointers = of_setting(
        tier, [tier.pointers[id] for id in sorted(tier.pointers)], setting
    )
    if not pointers:
        raise RunError(f"--setting: the tier has no trajectory of setting {setting}")

    count = selection.trajectories
    if count > len(pointers):
        raise RunError(
            f"--trajectories: {count} asked, the tier has {len(pointers)} of setting {setting}"
        )

    return random.Random(tier.declared.seed).sample(pointers, count)


def own_sessions(tier: Tier) -> set[str]:
    """Every trajectory's own session, which no haystack walk stacks."""

    return {pointer.session for pointer in tier.pointers.values()}


def haystack_of(tier: Tier, pointer: Pointer) -> list[str]:
    """The sessions walked for a trajectory's haystack, in order: the tier's other sessions of the same setting and family, no trajectory's own session among them, in the order the seed and the trajectory's session give."""

    family = source_of(tier, pointer.session)
    taken = own_sessions(tier)
    rest = sorted(
        ref
        for ref in tier.index
        if ref not in taken
        and source_of(tier, ref).setting == family.setting
        and source_of(tier, ref).family == family.family
    )
    random.Random(f"{tier.declared.seed}:{pointer.id}").shuffle(rest)

    return rest

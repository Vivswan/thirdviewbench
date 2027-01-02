"""The store of the flagged logs: one copy per content by its sha256, an index line per session the walk found in it, one publication under the index's lock landing the walk's bytes alone, and the check at a run's end that every positive is held."""

import contextlib
import fcntl
import fnmatch
import hashlib
import os
import re
import threading
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

from thirdviewbench.contracts.audit import (
    AfterSpan,
    AuditRecord,
    Copy,
    RefusedLog,
)
from thirdviewbench.contracts.refusal import Given, Place, copy_place, refuse
from thirdviewbench.contracts.sessions import HarnessSessionId, Sha256
from thirdviewbench.data.audit.call.parallel import say
from thirdviewbench.data.audit.call.retry import Clock, Notice, Retry
from thirdviewbench.data.audit.records.records import after_span
from thirdviewbench.data.audit.walk.walk import (
    Known,
    Log,
    Reading,
    Session,
    aside_line,
    walk_logs,
    windows_of,
)
from thirdviewbench.readers.generic_logs import opens, record_lines
from thirdviewbench.readers.json_line import JsonLineError, every_line_of, loaded_json
from thirdviewbench.readers.refused import why
from thirdviewbench.readers.strict_yaml import RefusalError, validated
from thirdviewbench.readers.unread import is_file_at, is_folder_at
from thirdviewbench.workers import exit_words

# What other modules import. The lock, the part, the index line and the file names stay here, so every writer lands a copy through publish alone.
__all__ = [
    "INDEX",
    "Lines",
    "LogChangedError",
    "Logs",
    "Seen",
    "Sources",
    "Store",
    "TurnKey",
    "copied_sessions",
    "cover_positives",
    "covers",
    "publish",
    "read_again",
    "stored_of",
]

# The store's index: one Copy line per copy and session, appended under its lock, by which a run finds its sessions' copies without walking the store.
INDEX = "sessions.jsonl"

# The name of a writer's own file before the copy is renamed into place: the hash, the writer's pid, the suffix. The sweep touches no other .part.
PART_NAME = re.compile(r"^(?P<sha256>[0-9a-f]{64})\.(?P<pid>\d+)\.part$")

# How the store opens its index: made when absent, read for its last byte, appended to.
INDEX_FLAGS = os.O_RDWR | os.O_CREAT | os.O_APPEND

# How a writer opens its part: made or emptied, written from the start.
PART_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_TRUNC

# The mode of a file the store makes.
FILE_MODE = 0o644

# Every turn walked, by session id and uuid, with each log of the walk that holds it and the window after the turn that log holds, for the copies the run ends with.
type Sources = dict[tuple[str, str], dict[Path, AfterSpan]]

# One turn, by session id and uuid.
type TurnKey = tuple[str, str]


@dataclass(frozen=True)
class Store:
    """The store as a run has it: as given, which counts.json records, its folder, and the words a refusal names it by, --store, the variable or the default, never the path.

    Every read and write of the store is a method here, each inside `probed`, the one boundary
    that turns an OS error into the store's words, the file's name and the errno's words.

    Attributes:
        given: the store as the flag, the variable or the default spelled it.
        _folder: the store's folder, read by no code outside this class, so no caller can print its path.
        origin: the words a refusal names the store by.
    """

    given: Given
    _folder: Path
    origin: Given

    def refused(self, name: str, kind: str) -> ValueError:
        """The store's refusal of the file `name`, or of the store itself for no name: the store's words, the name and the kind, never a path."""

        place = self.origin
        if name:
            place = f"{place}: {name}"

        return ValueError(f"{place}: {kind}")

    @contextlib.contextmanager
    def probed(self, name: str) -> Generator[None]:
        """The boundary of every operation on the store: an OS error inside is refused by the store's words, the file's `name` or role when the operation has one, and the errno's words, never a path.

        A listed name is a stored value, so a listing names its entries by the role "a listed file".
        """

        try:
            yield
        except OSError as unread:
            refuse(self.refused(name, why(unread)))

    def is_folder(self) -> bool:
        """Whether the store is there as a folder."""

        with self.probed(""):
            return is_folder_at(self._folder)

    @contextlib.contextmanager
    def opened(self, name: str, flags: int) -> Generator[int]:
        """A descriptor on the file `name` under `flags`, closed at the block's end, the open and the close inside the boundary."""

        with self.probed(name):
            file = os.open(self._folder / name, flags, FILE_MODE)
        try:
            yield file
        finally:
            with self.probed(name):
                os.close(file)

    @contextlib.contextmanager
    def locked(self) -> Generator[int]:
        """The index's descriptor under an exclusive advisory lock, held to the block's end, the store made when absent: one writer or reader at a time, so one writer lands each copy and recovery meets no writer halfway."""

        with self.probed(""):
            self._folder.mkdir(parents=True, exist_ok=True)

        with self.opened(INDEX, INDEX_FLAGS) as index:
            with self.probed(INDEX):
                fcntl.flock(index, fcntl.LOCK_EX)
            yield index

    def index_bytes(self) -> bytes | None:
        """The index's bytes, None before the first copy lands."""

        with self.probed(INDEX):
            try:
                return (self._folder / INDEX).read_bytes()
            except FileNotFoundError:
                return None

    def written(self, name: str, file: int, data: bytes) -> None:
        """Every byte of `data` written at the descriptor open on the file `name`, in as many writes as it takes."""

        with self.probed(name):
            done = 0
            while done < len(data):
                done += os.write(file, data[done:])

    def append(self, index: int, copies: Iterable[Copy]) -> None:
        """The copies' lines appended to the index open at `index` and on disk, after a newline of their own when the index's last record lacks one, so two records never join as }{ and the next read refuses the file."""

        lines = b"".join(
            copy.model_dump_json().encode("utf-8") + b"\n" for copy in copies
        )
        with self.probed(INDEX):
            size = os.fstat(index).st_size
            if size and os.pread(index, 1, size - 1) != b"\n":
                lines = b"\n" + lines
            self.written(INDEX, index, lines)
            os.fsync(index)

    def digest(self, name: str) -> tuple[str, int] | None:
        """The sha256 and the length of the file's bytes, read whole; None when there is no file `name`."""

        with self.probed(name):
            try:
                content = (self._folder / name).read_bytes()
            except FileNotFoundError:
                return None

        return hashlib.sha256(content).hexdigest(), len(content)

    def landed(self, name: str, sha256: str, size: int) -> bool:
        """Whether the copy stands at `name`: a file there whose bytes hash to `sha256` at `size` bytes, the hash and length its name and index line carry; False with no file there.

        A file there with other bytes is refused by place, never taken for the copy: nothing
        resting on it is removed, published or counted as covering.
        """

        found = self.digest(name)
        if found is None:
            return False

        if found != (sha256, size):
            raise self.refused(name, "bytes do not match the hash")

        return True

    def complete(self, part: str, sha256: str, size: int) -> bool:
        """Whether a writer's part holds the copy whole: its bytes hash to `sha256` at `size` bytes."""

        return self.digest(part) == (sha256, size)

    def verified(self, name: str, sha256: str, digest: str) -> None:
        """Refuse, by place, the copy `name` the sessions worker read as `digest` when that is not `sha256`, the hash its name and index line carry: the bytes changed under the name, and its turns count for nothing.

        Raises:
            ValueError: the digests disagree, by the store's words, the name and the kind.
        """

        if digest != sha256:
            raise self.refused(
                name, "the sessions worker read bytes that do not match the hash"
            )

    def files(self, pattern: str) -> list[str]:
        """The names of the regular files in the store matching `pattern`, sorted; a listing that fails is refused as the store's, an entry the system will not stat as a listed file's, never read as empty."""

        with self.probed(""):
            entries = [
                entry
                for entry in self._folder.iterdir()
                if fnmatch.fnmatch(entry.name, pattern)
            ]

        with self.probed("a listed file"):
            return sorted(entry.name for entry in entries if is_file_at(entry))

    def prepared(self, name: str, under: int, said: str | None = None) -> Log:
        """The file `name` as the walker's record: its path resolved and checked to be a file inside the boundary, so the walker never probes it again, its given name the store's as the flag spelled it and the copy's.

        `under` is its place among the files handed, and `said` the words every line names the
        log by, a refusal here among them, its name when none is given.
        """

        words = name if said is None else said
        with self.probed(words):
            path = (self._folder / name).resolve()
            if not is_file_at(path):
                raise ValueError(f"{self.origin}: {words}: not a file in the store")

        return Log(
            path,
            under,
            Given(name if said is None else said),
            Given(f"{self.given}/{name}"),
            under,
            copy_place(under),
        )

    def read(self, name: str, said: str | None = None) -> bytes:
        """The file's bytes, whole; a refusal names the file by `said` when given, else by its name."""

        with self.probed(name if said is None else said):
            return (self._folder / name).read_bytes()

    def remove(self, name: str, said: str | None = None) -> None:
        """The file `name` gone from the store, whether or not it was there; a refusal names the file by `said` when given, else by its name."""

        with self.probed(name if said is None else said):
            (self._folder / name).unlink(missing_ok=True)

    def replace(self, name: str, target: str) -> None:
        """The file `name` renamed over `target` in one step."""

        with self.probed(name):
            (self._folder / name).replace(self._folder / target)

    def write(self, name: str, content: bytes) -> None:
        """The bytes at the file `name`, on disk whole, or the file removed."""

        try:
            with self.opened(name, PART_FLAGS) as file, self.probed(name):
                self.written(name, file, content)
                os.fsync(file)
        except BaseException:
            self.remove(name)
            raise


class Seen(NamedTuple):
    """What the walk read in one log: the sha256 of the bytes the sessions worker parsed, the ids of the sessions it found in them, and the words a refusal names the log by, never its path."""

    sha256: Sha256
    sessions: set[HarnessSessionId]
    place: Place


class Holding(NamedTuple):
    """One window after a turn, and the copy in the store that holds it, under the turn's session."""

    copy: Copy
    window: AfterSpan


class Cover(NamedTuple):
    """What the cover check ends with: the uuids of the positive turns no copy holds, in record order, and the copies the positives rest on, sorted by session id and hash."""

    uncovered: list[str]
    copies: list[Copy]


class Published(NamedTuple):
    """What one publication leaves in the store: the copies, one per session the walk found in the bytes, as the index names them, and how many index lines it appended, none when each was there."""

    copies: list[Copy]
    appended: int


class LogChangedError(ValueError):
    """A log whose bytes are no longer the ones the walk read, or cannot be read again: its publication is refused by place, and the copies in the store stand."""


# Per turn, the windows after it the copies read so far hold, each with its copy.
type Held = dict[TurnKey, list[Holding]]

# The logs the walk read, by path: what the copies the run ends with are published from.
type Logs = dict[Path, Seen]


def copy_file(sha256: str) -> str:
    """<sha256>.jsonl, the copy's name in the store: identical copies share one name, divergent ones sit side by side."""

    return f"{sha256}.jsonl"


def part_file(sha256: str) -> str:
    """This writer's own part of the copy, by the hash and the pid, so two runs writing one copy never share a file."""

    return f"{sha256}.{os.getpid()}.part"


def index_place(store: Store, number: int | None = None) -> str:
    """How a refusal names the store's index: the store's own words, the index's name, and the line when the refusal has one."""

    place = f"{store.origin}: {INDEX}"
    if number is None:
        return place

    return f"{place}:{number}"


def read_index(store: Store) -> list[Copy]:
    """Every line the store's index names, in index order, none before the first copy lands.

    Raises:
        ValueError: a line of the index is no Copy, or the index is there and cannot be read, by the store's words, the index and the line, never read as no copy.
    """

    data = store.index_bytes()
    if data is None:
        return []

    copies: list[Copy] = []
    for number, line in every_line_of(data):
        try:
            copies.append(validated(loaded_json(line), Copy))
        except (JsonLineError, RefusalError) as error:
            refuse(ValueError(f"{index_place(store, number)}: {error}"))

    return copies


def finished(store: Store, copy: Copy) -> bool:
    """Whether the copy stands: a file at its name whose bytes hash to it, already there or by renaming a writer's complete part now, the writer having ended between its lines and the rename. False with neither. Under the index lock.

    Every part of the hash that does not hold the copy whole goes in the same pass, whatever its
    order, as does a complete one beside a copy that stands; a file at the name holding other
    bytes is refused by place, every part left where it is.
    """

    destination = copy_file(copy.sha256)
    standing = store.landed(destination, copy.sha256, copy.bytes)
    for part in store.files(f"{copy.sha256}.*.part"):
        if not PART_NAME.match(part):
            continue

        if standing or not store.complete(part, copy.sha256, copy.bytes):
            store.remove(part)
            continue

        store.replace(part, destination)
        standing = True

    return standing


def indexed_copies(store: Store, sessions: set[str]) -> list[tuple[int, Copy]]:
    """The index lines of the sessions, each with its line number."""

    return [
        (number, copy)
        for number, copy in enumerate(read_index(store), 1)
        if copy.session_id in sessions
    ]


def missing_words(store: Store, number: int, copy: Copy) -> str:
    """The refusal for an index line whose copy the store does not hold, by its place."""

    return (
        f"{index_place(store, number)} names {copy_file(copy.sha256)} of session "
        f"{copy.session_id}, which is not in the store"
    )


def held_copies(store: Store, sessions: set[str]) -> list[Copy]:
    """The copies of the sessions the store's index names, each in place.

    Raises:
        ValueError: the index names a copy of one of the sessions that is not in the store, by its line, never read as no copy.
    """

    held: list[Copy] = []
    lines = indexed_copies(store, sessions)
    if not lines:
        return held

    with store.locked():
        for number, copy in lines:
            if not finished(store, copy):
                raise ValueError(missing_words(store, number, copy))

            held.append(copy)

    return held


class Stored(NamedTuple):
    """One copy under a session key as the record rule reads it: the copy, its records as bytes in order, and the place a line names it by, its position in the store or the walk's place of the current log."""

    copy: Copy
    lines: list[bytes]
    words: Place


# By session id, the copies under its key as read.
type Keyed = dict[str, list[Stored]]


def copied_sessions(
    copies: Sequence[Copy],
    store: Store,
    sessions_script: Path,
    reading: Reading,
    retry: Retry,
    clock: Clock,
) -> Iterator[tuple[Copy, Session]]:
    """Every session the copies hold under a line of its own, with that line, read through the sessions worker as the audit reads a log, under the run's `reading`, run again past a death under `retry`; a copy the worker refuses is said and holds none.

    The copies go to the walker as records the store prepared, each named by its position among
    them, so nothing probes their paths outside the store and no line says a hash; a copy the
    worker read as other bytes than its hash names is refused by place, its turns counting for
    nothing. Which copies a record rests on is the record rule's, Lines, over what is handed back.
    """

    if not copies:
        return

    by_name: dict[str, dict[str, Copy]] = {}
    for copy in copies:
        by_name.setdefault(copy_file(copy.sha256), {})[copy.session_id] = copy

    logs = [
        store.prepared(name, under, str(copy_place(under)))
        for under, name in enumerate(by_name, 1)
    ]
    by_path = {
        log.path: (name, by_name[name]) for log, name in zip(logs, by_name, strict=True)
    }
    walked = walk_logs(
        logs, sessions_script, reading, Known(), None, retry, clock, threading.Event()
    )
    for handed in walked:
        if isinstance(handed, Notice):
            say(aside_line(handed))
            continue

        if isinstance(handed, RefusedLog):
            words = exit_words("the sessions worker", "refusal", handed.exit_code)
            say(f"{store.origin}: {copy_place(handed.under)}: {words}")
            continue

        name, lines = by_path[handed.path]
        store.verified(name, next(iter(lines.values())).sha256, handed.sha256)
        copy = lines.get(handed.id)
        if copy is not None:
            yield copy, handed


def stored_of(store: Store, copied: Iterable[tuple[Copy, Session]]) -> Keyed:
    """The copies read, by session key, each with its records read off the store once per file and the position words the walker named it by."""

    lines: dict[str, list[bytes]] = {}
    keyed: Keyed = {}
    for copy, session in copied:
        if copy.sha256 not in lines:
            lines[copy.sha256] = record_lines(store.read(copy_file(copy.sha256)))

        state = Stored(copy, lines[copy.sha256], copy_place(session.log.under))
        keyed.setdefault(session.id, []).append(state)

    return keyed


def consistent(lines: Sequence[bytes], other: Sequence[bytes]) -> bool:
    """Whether two states are one session's: either opens the other by record bytes in order."""

    return opens(lines, other) or opens(other, lines)


def one_chain(states: Sequence[Stored]) -> bool:
    """Whether the states are one line: in order of length, each opens the next."""

    ordered = sorted(states, key=lambda state: len(state.lines))

    return all(
        opens(shorter.lines, longer.lines) for shorter, longer in pairwise(ordered)
    )


def up_to_the_branch(states: Sequence[Stored]) -> list[Stored]:
    """The states' one line: all of them when they are one chain, else the ones consistent with every other, the chain up to the branch, the branching extensions left out."""

    return [
        state
        for state in states
        if all(consistent(state.lines, other.lines) for other in states)
    ]


def histories(named: Sequence[Stored]) -> list[list[Stored]]:
    """The named copies as the histories they belong to: each joins the first history every copy of which it is consistent with, else opens one."""

    groups: list[list[Stored]] = []
    for state in named:
        for group in groups:
            if all(consistent(state.lines, member.lines) for member in group):
                group.append(state)
                break
        else:
            groups.append([state])

    return groups


class Lines:
    """The record rule over the copies under each session key: a record names its log by hash and rests on the copies of the line through the copy so named, with the other copies the session's records name on that history.

    A copy on no record's line holds nothing, said once by its position.

    A record naming no stored copy rests on the one history the session's records name, or, when
    they name none, on every copy when the copies are one chain; copies that branch with no record
    to tell them apart hold nothing, said by their positions, never the longer picked, and a line
    through a named copy stops at a branch past it, the record resting on the chain up to the
    branch. The current log's bytes anchor nothing by themselves: a replaced source is another
    state, told by the hash.
    """

    def __init__(
        self, store: Store, keyed: Keyed, records: Iterable[AuditRecord]
    ) -> None:
        self.store = store
        self.keyed = keyed
        self.records: dict[str, list[AuditRecord]] = {}
        for record in records:
            self.records.setdefault(record.session_id, []).append(record)

        self.groups: dict[str, list[list[Stored]]] = {}
        for key, states in keyed.items():
            named = {record.log_sha256 for record in self.records.get(key, [])}
            self.groups[key] = histories(
                [state for state in states if state.copy.sha256 in named]
            )

    def of(self, record: AuditRecord) -> list[Stored]:
        """The copies the record may rest on, under its session key: its own log's history, up to a branch the records do not tell apart."""

        states = self.keyed.get(record.session_id, [])
        groups = self.groups.get(record.session_id, [])
        own = [
            group
            for group in groups
            if any(state.copy.sha256 == record.log_sha256 for state in group)
        ]
        if own:
            group = own[0]
        elif len(groups) == 1:
            group = groups[0]
        elif groups:
            return []
        else:
            return list(states) if one_chain(states) else []

        return up_to_the_branch(
            [
                state
                for state in states
                if all(consistent(state.lines, member.lines) for member in group)
            ]
        )

    def rests_on(self, record: AuditRecord, copy: Copy) -> bool:
        """Whether the record may rest on the copy."""

        return any(state.copy.sha256 == copy.sha256 for state in self.of(record))

    def chosen(self, record: AuditRecord, holdings: Sequence[Holding]) -> list[Holding]:
        """The one holding the record rests on among those holding its window: the record's own log's copy when it is among them, else the longest copy of its line; none when none is on the line."""

        line = {state.copy.sha256: state for state in self.of(record)}
        on_line = [holding for holding in holdings if holding.copy.sha256 in line]
        own = [
            holding for holding in on_line if holding.copy.sha256 == record.log_sha256
        ]
        if own:
            return own[:1]

        if not on_line:
            return []

        return [max(on_line, key=lambda holding: len(line[holding.copy.sha256].lines))]

    def say_aside(self) -> None:
        """Say once, by position, every copy no record of its session rests on: one off every named history, one branching from another past what the records name or with no record naming either, or a prefix of branches no record names."""

        for key, states in self.keyed.items():
            resting: set[str] = set()
            for record in self.records.get(key, []):
                resting.update(state.copy.sha256 for state in self.of(record))

            named = [state for group in self.groups.get(key, []) for state in group]
            for state in states:
                if state.copy.sha256 in resting:
                    continue

                place = f"{self.store.origin}: {state.words}"
                if any(not consistent(state.lines, one.lines) for one in named):
                    say(
                        f"{place}: holds the session's key over other content than any "
                        "log its records name; it holds nothing"
                    )
                    continue

                other = next(
                    (one for one in states if not consistent(state.lines, one.lines)),
                    None,
                )
                if other is None:
                    say(
                        f"{place}: holds the session's key, and no record of the session "
                        "names a log; it holds nothing"
                    )
                elif named:
                    say(
                        f"{place}: shares a session key with {other.words} with other "
                        "content past the log its records name; neither holds anything"
                    )
                else:
                    say(
                        f"{place}: shares a session key with {other.words} with other "
                        "content, and no record names either; neither holds anything"
                    )


def windows_held(held: Iterable[tuple[Copy, Session]]) -> Held:
    """Per turn, the windows after it the copies hold, each with its copy, from the sessions read out of the copies' own bytes."""

    windows: Held = {}
    for copy, session in held:
        for uuid, window in windows_of(session.turns).items():
            windows.setdefault((session.id, uuid), []).append(Holding(copy, window))

    return windows


def sweep_parts(store: Store, indexed: Mapping[str, int]) -> None:
    """Remove the parts in the store's name form no writer is behind: of a hash the index does not name, or of a copy that stands, its bytes verified against the hash and the index line's length.

    Under the index lock, since a live writer holds it from its part to the rename. Any other
    .part is not the store's.
    """

    for part in store.files("*.part"):
        found = PART_NAME.match(part)
        if found is None:
            continue

        sha256 = found["sha256"]
        if sha256 not in indexed:
            store.remove(part)
            continue

        if store.landed(copy_file(sha256), sha256, indexed[sha256]):
            store.remove(part)


def swept(store: Store) -> None:
    """The store's orphaned parts removed, none when the store is not there yet; a store that is no folder is left to the read, which refuses it."""

    if not store.is_folder():
        return

    with store.locked():
        sweep_parts(store, {copy.sha256: copy.bytes for copy in read_index(store)})


def read_again(source: Path, seen: Seen) -> bytes:
    """The log's bytes, read again for its copy.

    Raises:
        LogChangedError: the log cannot be read again, by `seen.place`, never its path.
    """

    try:
        return source.read_bytes()
    except OSError as unread:
        refuse(
            LogChangedError(
                f"{seen.place}: {why(unread)} when read again for its copy, so no "
                "copy of it is published"
            )
        )


def publish(store: Store, content: bytes, seen: Seen) -> Published:
    """The one way a copy lands, for every writer: the bytes refused unless their sha256 is the walk's, their part written, an index line per session the walk found in them, and the rename into place, all under the index lock.

    So one writer lands each copy, and no copy holds bytes the audit never read: a log replaced
    since the walk, by another's or by other text under the same ids, publishes nothing, and the
    copies in the store stand. A copy counts as landed only once its bytes are read and hash to
    its name; a file at the name with other bytes is refused by place and nothing lands over it. A writer that ends between its lines and the rename leaves a
    complete part the next reader finishes; one that ends before its lines leaves a part the next
    cover sweeps.

    Returns:
        The copies, one per session, as the index names them, and the lines appended.

    Raises:
        LogChangedError: the bytes are not the ones the walk read, by `seen.place`; nothing is written.
        ValueError: a line of the index is no Copy, or the store cannot be read or written, by the store's words and the file, never a path.
    """

    sha256 = hashlib.sha256(content).hexdigest()
    if sha256 != seen.sha256:
        raise LogChangedError(
            f"{seen.place}: changed since it was read, so no copy of it is published; "
            "the copies in the store stand"
        )

    copy = copy_file(sha256)
    part = part_file(sha256)
    copies = [
        Copy(session_id=session_id, sha256=sha256, bytes=len(content))
        for session_id in sorted(seen.sessions)
    ]
    with store.locked() as index:
        listed = {(line.sha256, line.session_id) for line in read_index(store)}
        landed = store.landed(copy, sha256, len(content))
        if not landed:
            store.write(part, content)

        new = [line for line in copies if (sha256, line.session_id) not in listed]
        store.append(index, new)

        if not landed:
            store.replace(part, copy)

    return Published(copies, len(new))


def covers(windows: Iterable[AfterSpan], recorded: AfterSpan) -> bool:
    """Whether one of the windows holds the recorded one: as many blocks after the turn and closed at least as far.

    The hash is not compared: a tool call or an API error appended after the last text moves it
    and not the size, and the blocks the record was scored on are there, so the grown log covers
    the record though no re-audit is due.
    """

    return any(
        window.blocks_after >= recorded.blocks_after
        and window.after_closed >= recorded.after_closed
        for window in windows
    )


def covering(held: Sequence[Holding], window: AfterSpan) -> list[Holding]:
    """The holdings whose window holds the recorded one."""

    return [holding for holding in held if covers([holding.window], window)]


def flagged_logs(positives: Sequence[AuditRecord], sources: Sources) -> list[Path]:
    """The logs of this run's walk that hold a positive turn, each once, in the order the positives name them."""

    flagged = [
        path
        for record in positives
        for path in sources.get((record.session_id, record.uuid), {})
    ]

    return list(dict.fromkeys(flagged))


def hold(held: Held, copies: Sequence[Copy], source: Path, sources: Sources) -> None:
    """Hold, for every turn of the walk the log holds, the window the walk read after it, under the copy of the turn's session: the copy's bytes being the walk's, its windows are the walk's."""

    by_session = {copy.session_id: copy for copy in copies}
    for (session_id, uuid), seen in sources.items():
        if source in seen and session_id in by_session:
            holding = Holding(by_session[session_id], seen[source])
            held.setdefault((session_id, uuid), []).append(holding)


def cover_positives(
    records: Sequence[AuditRecord],
    sources: Sources,
    logs: Mapping[Path, Seen],
    store: Store,
    sessions_script: Path,
    reading: Reading,
    retry: Retry,
    clock: Clock,
) -> Cover:
    """Publish every flagged log of this run as the walk read it, and check that every positive turn's window is held by a copy in the store, the copies read under the run's `reading`.

    A copy is the bytes the walk read, indexed under the sessions the walk found in them; a log
    changed since, by another's bytes or by other text under the same ids, is said by place and
    publishes nothing, so no copy carries text the audit never classified. The copies read are
    the positives' sessions' alone, found through the index. A positive whose log is gone or
    changed rests on an earlier copy when one holds its window, a copy holding the turn's uuid
    alone being too little: a copy of the log before it grew holds a shorter window than the
    record was scored on; where the adapter keys by content, on a copy of its own log's line
    alone, the record rule of Lines over every standing record in `records`. With no positive
    standing, nothing is read or written.

    Returns:
        The uuids of the positive turns no copy holds the window of, in record order, and the copies the positives rest on, sorted by session id and hash.
    """

    positives = [record for record in records if record.positive]
    if not positives:
        return Cover([], [])

    swept(store)
    sessions = {record.session_id for record in positives}
    copied = list(
        copied_sessions(
            held_copies(store, sessions), store, sessions_script, reading, retry, clock
        )
    )
    held = windows_held(copied)
    keyed = stored_of(store, copied) if reading.keys_by_content else {}
    for source in flagged_logs(positives, sources):
        seen = logs[source]
        try:
            content = read_again(source, seen)
            published = publish(store, content, seen)
        except LogChangedError as refusal:
            say(str(refusal))
            continue

        hold(held, published.copies, source, sources)
        if not reading.keys_by_content:
            continue

        for copy in published.copies:
            states = keyed.setdefault(copy.session_id, [])
            if all(state.copy.sha256 != copy.sha256 for state in states):
                states.append(Stored(copy, record_lines(content), seen.place))

    lines = Lines(store, keyed, records)
    lines.say_aside()
    uncovered: list[str] = []
    resting: dict[tuple[str, str], Copy] = {}
    for record in positives:
        turn = (record.session_id, record.uuid)
        holdings = covering(held.get(turn, []), after_span(record))
        if reading.keys_by_content:
            holdings = lines.chosen(record, holdings)
        if not holdings:
            uncovered.append(record.uuid)
            continue

        for holding in holdings:
            resting[holding.copy.session_id, holding.copy.sha256] = holding.copy

    return Cover(uncovered, [resting[key] for key in sorted(resting)])

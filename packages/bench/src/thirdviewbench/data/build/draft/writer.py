"""The records file's one write path and its reads.

The report beside the file and the settings it must agree with; the file read whole and
reconciled against the picks (existing, into Done); the part file every change goes through
(RecordsWrite); and the read-back the report is held to.
"""

import contextlib
import os
import secrets
import stat
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, NamedTuple, Self

from pydantic import BaseModel

from thirdviewbench.arguments import GivenFile, placed_at
from thirdviewbench.contracts.build import BuildRecord, Picked, TierFacts
from thirdviewbench.contracts.location import located
from thirdviewbench.contracts.refusal import (
    RefusalError,
    first_problem,
    refuse,
    stored_detail,
)
from thirdviewbench.data.audit.call.parallel import say
from thirdviewbench.data.build.draft.input import (
    Picks,
)
from thirdviewbench.data.build.draft.options import (
    DROPPED_SUFFIX,
    LISTS,
    REPORT_SUFFIX,
    Options,
    SessionKey,
    Version,
)
from thirdviewbench.data.build.draft.records import (
    READ_BACK,
    CandidateRecord,
    Dropped,
    PickKind,
    PicksReport,
    Report,
    Settings,
    identity,
)
from thirdviewbench.data.survey.sources.records import session_id
from thirdviewbench.pack.leaks import strings_in
from thirdviewbench.readers.json_line import JsonLineError, lines_of, loaded_json
from thirdviewbench.readers.needles import NeedleKind, Needles
from thirdviewbench.readers.refused import os_words
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import found_at, is_there


@dataclass(frozen=True)
class Done:
    """What the records file holds a line for already: the sessions by the id their messages hash to, and by source id, the writer's key, so a grown log's session is done too.

    Also the lines by kind; the picks settled, each by its provenance record's hash; the lines of
    no current pick to drop, counted; the kept lines as read, which the one write path of the
    file writes first, before this run's lines; and the bytes of a torn last line a killed run
    left, which that write path's rewrite leaves out.
    """

    sessions: frozenset[str]
    keys: frozenset[SessionKey]
    trajectories: int
    haystack: int
    settled: frozenset[str] = frozenset()
    redone: int = 0
    kept: tuple[bytes, ...] = ()
    items: frozenset[tuple[str, str]] = frozenset()
    dropped: frozenset[tuple[str, str]] = frozenset()
    torn: int = 0
    needles: Needles | None = None

    def lists_dropped(self, source: str, session: str) -> bool:
        """Whether the sidecar lists the session as dropped by an earlier run, looked up by its source's name as identity() writes it and its id."""

        return (identity(source, self.needles), session) in self.dropped

    def holds(self, key: SessionKey, version: Version) -> bool:
        """Whether the version ended already, so a rerun asks it no more.

        The sidecar lists it dropped by its source, as identity() writes it, and session id; else
        under the picks input the pick's identity is among the settled; else the records file
        holds the session's hash or its source and source id.
        """

        if self.lists_dropped(key[0], version.session):
            return True

        if version.identity is not None:
            return version.identity in self.settled

        return version.session in self.sessions or key in self.keys


def report_path(out: Path) -> Path:
    """Where the report sits beside the records file."""

    return out.with_suffix(REPORT_SUFFIX)


def dropped_path(out: Path) -> Path:
    """Where the dropped-sessions sidecar sits beside the records file."""

    return out.with_suffix(DROPPED_SUFFIX)


def drops_words(out: GivenFile) -> str:
    """The sidecar's place as a line names it: beside the records file by the name the operator gave it."""

    return f"the drops beside {out.name}"


def dropped_before(out: GivenFile) -> frozenset[tuple[str, str]]:
    """The sessions the sidecar beside the records file lists as dropped by an earlier run, each by its source as the line names it and the id its messages hash to: the resume's cursor beside the records file, under every door.

    The file is read and validated whole before anything is appended, and named by its place
    beside the records file as the operator gave it.

    Raises:
        ValueError: a line is no JSON or outside the Dropped contract, said by the place, the line and the first problem's place and kind, never its text.
    """

    place = drops_words(out)
    with placed_at(place):
        beside = dropped_path(out.path)
        if not is_there(beside):
            return frozenset()

        data = beside.read_bytes()

    dropped: set[tuple[str, str]] = set()
    for number, raw in lines_of(data):
        try:
            document = loaded_json(raw)
        except JsonLineError as error:
            refuse(ValueError(f"{place}: line {number}: {error}"))

        try:
            line = validated(document, Dropped, context=READ_BACK)
        except RefusalError as error:
            refuse(ValueError(f"{place}: line {number}: {stored_detail(error)}"))

        dropped.add((line.source, line.session_sha256))

    return frozenset(dropped)


def beside_words(out: GivenFile) -> str:
    """The report's place as a line names it: beside the records file by the name the operator gave it."""

    return f"the report beside {out.name}"


def write_report(out: GivenFile, report: Report) -> None:
    """The report beside the records file, as indented JSON, its folder made when missing; a write the system refuses is placed as the report beside the file as given."""

    with placed_at(beside_words(out)):
        out.path.parent.mkdir(parents=True, exist_ok=True)
        report_path(out.path).write_text(
            report.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )


def refuse_other_settings(out: GivenFile, settings: Settings) -> None:
    """Refuse a records file drafted under other settings than the per-run ones, by the report beside it, the file named as the operator gave it.

    The report is read through the shared renderer, as every stored file is, so one outside the
    Report contract is refused by the place and the kind, never by a value it carries, which may
    be a worker's words.

    A records file, or a sidecar holding a line, with no report beside them is a new --out too:
    the lines were written under settings the report alone records; an empty sidecar, which a
    run that dropped nothing leaves, is no output.

    Raises:
        ValueError: the report's settings differ, the differing ones named, the records have no report beside them, or the report is no JSON or outside its contract: each a new --out, named by the report's file name and the field by position.
    """

    beside = report_path(out.path)
    with placed_at(beside_words(out)):
        present = is_there(beside)
        drops = found_at(dropped_path(out.path))
        written = is_there(out.path) or (drops is not None and drops.st_size > 0)
        if not present and written:
            raise ValueError(f"{out.name} has no report beside it: a new --out")
        if not present:
            return

        data = beside.read_bytes()

    try:
        document = loaded_json(data)
        earlier = validated(document, Report, context=READ_BACK)
    except JsonLineError as error:
        refuse(ValueError(f"the report beside {out.name}: {error}: a new --out"))
    except RefusalError as error:
        refuse(
            ValueError(
                f"the report beside {out.name}: {stored_detail(error)}: a new --out"
            )
        )

    theirs, ours = earlier.settings.shaping(), settings.shaping()
    # Both sides' keys: a setting one side leaves out, the queues artifact under another door, differs too.
    differing = sorted(
        key for key in {*theirs, *ours} if theirs.get(key) != ours.get(key)
    )
    if differing:
        raise ValueError(
            f"the report beside {out.name} says the records were drafted under other "
            f"settings, {', '.join(differing)}: another setting is a new --out"
        )


# The raw reader of the records file whole, bound to the file by the one read entry, which alone owns it and hands it to every reader of the file.
type Reader = Callable[[], bytes]


def list_of(picked: Picked | None, drafted: bool) -> PickKind:
    """The list a written line counts under: its provenance's kind under the picks input, else by the trajectory it carries, a logs run's line a trajectory one and a line without one a haystack's.

    A sessions-only run writes a trajectories-list pick with no trajectory, so the provenance's
    kind decides where one is present.
    """

    if picked is not None:
        return picked.kind

    return "trajectory" if drafted else "haystack"


def picked_kind(document: object) -> PickKind:
    """The list a records line counts under, read off its JSON without the contract: the provenance's kind when the line carries one, else by its trajectory.

    A line outside the contract counts by the same reading and is refused where the file is read
    whole.
    """

    if not isinstance(document, dict):
        return "haystack"

    picked = document.get("picked")
    kind = picked.get("kind") if isinstance(picked, dict) else None
    if kind in ("trajectory", "haystack"):
        return kind

    return "trajectory" if document.get("trajectory") is not None else "haystack"


def existing(
    out: GivenFile,
    tier: TierFacts,
    picks: Picks | None,
    whole: Reader,
    source: str | None = None,
    needles: Needles | None = None,
) -> Done:
    """The sessions the records file holds a line for already, by the id their messages hash to and by source id, the file read and validated whole before anything is appended, and named as the operator gave it; nothing is written here.

    Every record's tier facts are held to `tier`, the ones the flags name, field by
    field, the drafting record among them and None there under --sessions-only, since the
    report beside the file vouches for the run that wrote the report and not for the lines,
    and a line appended under other facts is a file root build refuses whole. A line without
    a trajectory is a session line, a haystack pick's or any pick's under --sessions-only,
    stacked with no call.

    Under the picks input every written line is reconciled against the current picks before any
    count or skip: a line whose provenance record's hash is a current pick's, with the pick's
    summary's task kind, language and domain on it, settles that pick; a line whose hash is no
    current pick's, the pick changed in any field or gone from the shortlist, or whose facts are
    another row's, is counted to drop and left out of every count; the kept lines are returned
    for the one write path, which writes them before this run's lines; a current pick without a
    line is drafted.

    Under the plain logs input every line is one source's, `source` as --source names it: a
    record under another source is refused by line and field before it is counted or kept,
    since the report beside the file vouches for the run that wrote the report and not for the
    lines, and a resume must credit no other source's record by hash. `source` is None where a
    file holds many sources by design, the queues door's staged tiers among them. `needles` is
    the run's needle file, which the sidecar's lines name their sources under.

    Raises:
        ValueError: a line is no JSON or outside the writer's contract, said by the file's name, the line and the first problem's place and kind, never its text; a record under other tier facts, named by field;
            or under the plain logs input a record under another source than --source names.
    """

    sessions: set[str] = set()
    keys: set[SessionKey] = set()
    items: set[tuple[str, str]] = set()
    settled: set[str] = set()
    kept: list[bytes] = []
    trajectories = 0
    haystack = 0
    dropped = 0
    before = dropped_before(out)
    same_picks = (
        {}
        if picks is None
        else {
            wanted.identity: (
                wanted.summary.task_kind,
                wanted.summary.language,
                wanted.summary.domain,
            )
            for wanted in picks.wanted
        }
    )
    with placed_at(out.name):
        if not is_there(out.path):
            return Done(frozenset(), frozenset(), 0, 0, dropped=before, needles=needles)

    read = whole()
    torn = torn_tail(read)
    data = read[: len(read) - torn]

    for number, raw in lines_of(data):
        try:
            document = loaded_json(raw)
        except JsonLineError as error:
            refuse(ValueError(f"{out.name}: line {number}: {error}"))

        try:
            record = BuildRecord.model_validate(document)
        except RefusalError as error:
            refuse(
                ValueError(
                    f"{out.name}: line {number}: {first_problem(error.error, document, BuildRecord)}"
                )
            )

        differing = sorted(
            name
            for name in TierFacts.model_fields
            if getattr(record.tier, name) != getattr(tier, name)
        )
        if differing:
            raise ValueError(
                f"{out.name}: line {number} was drafted under other tier facts than the "
                f"flags name, {', '.join(differing)}: a new --out"
            )

        if source is not None and record.source.name != source:
            raise ValueError(
                f"{out.name}: line {number}: source: another source than --source "
                "names: a new --out"
            )

        identity = settled_by(record)
        facts = (record.task_kind, record.language, record.domain)
        if identity is not None and same_picks.get(identity) != facts:
            dropped += 1
            continue

        kept.append(raw)
        if identity is not None:
            settled.add(identity)
        session = session_id(record.messages)
        sessions.add(session)
        keys.add((record.source.name, record.source_id))
        if record.trajectory is not None:
            # The queued item's identity as the record keeps it: its source and the session id it was drafted under.
            items.add((record.source.name, session))
        if list_of(record.picked, record.trajectory is not None) == "trajectory":
            trajectories += 1
        else:
            haystack += 1

    return Done(
        frozenset(sessions),
        frozenset(keys),
        trajectories,
        haystack,
        frozenset(settled),
        dropped,
        tuple(kept),
        frozenset(items),
        before,
        torn,
        needles,
    )


def settled_by(record: BuildRecord) -> str | None:
    """The pick a written line settles, its provenance record's hash; None for a line of the logs input."""

    return None if record.picked is None else record.picked.identity


# The part file's name: a dot before the records file's name and a random middle the system mints, under this suffix; --out refuses both the dot and the suffix, so no run's output is ever named like a part.
PART_PREFIX = "."
PART_SUFFIX = ".part"

# The minted middle: eight characters of this class, chosen by the writer itself.
PART_TOKEN_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789_"
PART_TOKEN = frozenset(PART_TOKEN_CHARS)
PART_TOKEN_LENGTH = 8


def reserved_part(name: str, output: str) -> bool:
    """Whether a file's name has the writer's reserved shape beside the output named `output`: the dot, the output's name itself, a dot, a minted token of the token's class and length, and the part suffix, nothing more and nothing else."""

    head = PART_PREFIX + output + "."
    if not (name.startswith(head) and name.endswith(PART_SUFFIX)):
        return False

    token = name[len(head) : len(name) - len(PART_SUFFIX)]

    return len(token) == PART_TOKEN_LENGTH and set(token) <= PART_TOKEN


class Gated(NamedTuple):
    """A record's line that passed the needle gate, the one type the records file's write takes.

    gate() is its one maker and Tallied.take the one caller of the write, so every append passes
    the gate by that route.
    """

    line: bytes


@dataclass(frozen=True)
class Hit:
    """The gate's refusal: the record, or a line of its candidates, carried a needle, named by kind and id and by the place it was met, never by the value.

    The place is the refusal renderer's own-place form over the record's contract: declared
    names and indices, a mapping's key by its position among the keys, never its text.
    """

    kind: NeedleKind
    id: str
    place: str


def hit_in(
    document: dict[str, object], contract: type[BaseModel], needles: Needles
) -> Hit | None:
    """The first needle met in any string of `document`, a line's JSON form, by the reader's rule over pack's walk of a record: named by kind and id and by the renderer's place under `contract`; None when none is."""

    for loc, text in strings_in(document):
        entry = needles.met_in(text)
        if entry is not None:
            # The walk's parts are a rule's own place, never pydantic's labelled location, so a key a record wrote prints by its position among the mapping's keys.
            place = located((), document, contract, None, place=loc).line
            return Hit(entry.kind, entry.id, place)

    return None


def gate(record: BuildRecord, needles: Needles | None) -> Gated | Hit:
    """The needle gate before every append: the needle file's entries, met by the reader's rule in any string of the record's JSON form; a Hit for the first string carrying one, else the record's line, outright without a file.

    The house leak classes, a path, a host, an address, a credential, stay pack's scan, where
    their scope over the packed rows is defined once: a tool call's absolute path is no needle.
    """

    line = Gated((record.model_dump_json() + "\n").encode("utf-8"))
    if needles is None:
        return line

    hit = hit_in(record.model_dump(mode="json", by_alias=True), BuildRecord, needles)

    return line if hit is None else hit


def gate_candidates(
    candidates: Sequence[CandidateRecord], needles: Needles | None
) -> Hit | None:
    """The needle gate over the candidates log's lines before their write: a Hit for the first line carrying a needle, placed at the line's index among the session's lines and the field under the line's contract; None without a file or a hit.

    The record gate never sees these lines: a candidate under the floor, a runner-up, and every
    candidate of a dropped session reach the log alone.
    """

    if needles is None:
        return None

    for index, candidate in enumerate(candidates):
        document = candidate.model_dump(mode="json", by_alias=True)
        hit = hit_in(document, CandidateRecord, needles)
        if hit is not None:
            return replace(hit, place=f"candidates.{index}.{hit.place}")

    return None


def written_whole(file: IO[bytes], data: bytes) -> None:
    """`data` out to the raw file `file`, whole: a write the system refuses or cuts short is cut back to where the data began, as far as the system lets it, before the refusal goes on.

    The one append of the records file and the two logs beside it, the candidates and the
    drops, each raw so every byte is handed to the system as it is written and no torn line
    stays.
    """

    start = file.tell()
    view = memoryview(data)
    try:
        while view:
            view = view[file.write(view) :]
    except BaseException:
        with contextlib.suppress(OSError):
            file.truncate(start)
        raise


def fault_point(step: str, write: RecordsWrite) -> None:
    """The seam every step of the records file's write path passes before it acts, named by the step: copy, append, sync, replace, or the readback after the write.

    The run does nothing here; a test injects a failure of any kind at a step through this one
    place.
    """

    del step, write


def minted(out: Path) -> IO[bytes]:
    """The part file beside `out`, under a fresh name of the reserved shape, opened exclusively and raw by the one call that returns the file holding its descriptor.

    Raw, so every byte is handed to the system as it is written and a cut write is cut back
    exactly.

    Ownership by object: the file owns the descriptor from the system call's return, so a stop
    at any instruction after it, an interrupt or a trace among them, releases the file with the
    stack and closes the descriptor; no bare number is ever held. The name on disk is reclaimed,
    never owned: the next writer's entry sweeps every part of the reserved shape beside the
    output, so a stop, a kill or a power loss before finish() leaves nothing the next run keeps.

    Written by hand on the probe's evidence, a stop at every instruction offset of each maker
    under CPython 3.13: tempfile's own maker, _mkstemp_inner under mkstemp and under
    NamedTemporaryFile(delete=False) alike, holds the descriptor as a bare int for the six
    instructions after os.open returns, and a stop at any of them keeps the descriptor; io.open
    returns the owning file from C, and a stop at any of this function's or Path.open's offsets
    keeps nothing. No library can close a window that sits inside tempfile's maker; the two
    atomic-write packages, safer and the archived atomicwrites, are not installed here.
    """

    while True:
        token = "".join(
            secrets.choice(PART_TOKEN_CHARS) for _ in range(PART_TOKEN_LENGTH)
        )
        try:
            return (out.parent / f"{PART_PREFIX}{out.name}.{token}{PART_SUFFIX}").open(
                "xb", buffering=0
            )
        except FileExistsError:
            continue


class RecordsWrite:
    """The one write path of the records file: every line goes through a part file beside it until the first session ends, then into the file itself, each line written whole and synced as its session ends.

    The changes: the lines a run appends, the rewrite that drops lines, and the rewrite with
    nothing to draft. The part is minted on entry with the kept lines, the rewrite's, the torn
    last line a killed run left out of them; the first session's end syncs it and moves it into
    the file's place by one atomic move, and the descriptor stays open on the moved file, so
    every later line appends to the records file itself, synced at its session's end: a kill
    loses nothing that ended. A run no session ends in moves the part at finish(), so the
    rewrite lands all the same. A session's candidates are written before its line, so no line
    stands whose candidates the log lacks, and nothing here rolls a line back.

    A failure inside a write before the first session ends, the system's refusal, a short write
    or an interrupt during it, or a companion file's failure through broke(), leaves the file
    exactly as it was, the part discarded at finish(); a stop between writes before that end,
    the interrupt or the cap, lands the part at finish() with every line written whole, the
    rewrite with it; after the first end, the file holds every session that ended, and a line a
    failure cut short is cut back to its start by the raw write itself.
    The part's descriptor is owned by object, the file the one
    open call returned, stored on the writer with no call between, so finish() reaches it from
    the caller's finally whatever stops the entry after the open; before that store the file
    sits on the stack alone and the unwinding releases it; the name is reclaimed by the sweep on
    entry rather than owned. One writer per output at a time; a second concurrent writer on one
    output was never supported. An existing file keeps its mode across the rewrite, a new one
    takes the process's umask. No path outside the reserved shape is ever removed, and the moved
    file never is. The one-writer rule over the draft package, no other scope writing, moving or
    removing a file, is enforced by the shared write census under tests/.

    Attributes:
        out: the records file as the operator gave it.
        kept: the lines of the file kept, written first.
        torn: the bytes of a torn last line the resume read found, which the rewrite leaves out, said once the part took the file's place.
        file: the part's file, owned by object from the open's return, None before the mint and after finish(); the part's name is the only path this write removes, beside the stale parts of the reserved shape it sweeps first.
        writing: whether a write is in flight, so a part caught mid-line is never promoted.
        written: the lines written so far, the kept lines first, which the readback is held to.
        broken: whether a failure of any kind broke the write along the way.
        promoted: whether the part took the file's place already, at the first session's end.
    """

    def __init__(self, out: GivenFile, kept: Sequence[bytes], torn: int = 0) -> None:
        self.out = out
        self.kept = kept
        self.torn = torn
        self.file: IO[bytes] | None = None
        self.writing = False
        self.written = 0
        self.broken = False
        self.promoted = False

    @property
    def part(self) -> Path | None:
        """The part this write minted, None before it did and once it was moved or removed."""

        if self.file is None or self.promoted:
            return None

        return Path(self.file.name)

    def swept(self) -> int:
        """Remove the stale parts of an earlier run beside the records file, the writer's own by construction, and return their count, which the caller says and never a name.

        The reserved shape, matched by structure and never by a pattern: a dot, the file's own
        name by string equality, a dot, the minted token by its class and length, and the part
        suffix; a sibling output's part, under a longer or another name, is never touched.
        """

        stale = 0
        with os.scandir(self.out.path.parent) as entries:
            for entry in entries:
                if not reserved_part(entry.name, self.out.path.name):
                    continue

                found = found_at(Path(entry.path), follow_symlinks=False)
                if found is not None and stat.S_ISREG(found.st_mode):
                    Path(entry.path).unlink()
                    stale += 1

        return stale

    def __enter__(self) -> Self:
        """Sweep the stale parts, mint the part beside the records file under a name --out refuses, and write the kept lines whole, a torn last line left out of them.

        A failure of any kind breaks the part, placed as the records file when it is the system's.
        """

        try:
            with placed_at(self.out.name):
                stale = self.swept()
                if stale:
                    say(
                        f"records: {stale} stale part file(s) of an earlier run removed"
                    )
                fault_point("copy", self)
                self.writing = True
                # The store follows the open's return with no call between, so finish() reaches the file from the caller's finally; no handler sits here, since before the store the file sits on the stack alone and the unwinding releases it.
                self.file = minted(self.out.path)
                file = self.file
                with contextlib.suppress(FileNotFoundError):
                    os.fchmod(file.fileno(), stat.S_IMODE(self.out.path.stat().st_mode))
                for line in self.kept:
                    written_whole(file, line + b"\n")
                self.written = len(self.kept)
                self.writing = False
        except BaseException:
            self.broken = True
            raise

        return self

    def write(self, gated: Gated) -> None:
        """One gated line out, whole, into the part or, once it took the file's place, the file.

        A write the system refuses or cuts short is cut back to the line's start, then the
        failure breaks the write, placed as the records file when it is the system's.
        """

        file = self.file
        if file is None:
            raise ValueError("the records write is not open")

        try:
            with placed_at(self.out.name):
                fault_point("append", self)
                self.writing = True
                written_whole(file, gated.line)
                self.written += 1
                self.writing = False
        except BaseException:
            self.broken = True
            raise

    def said_cut(self) -> None:
        """Say the torn last line the rewrite left out, once, after the part took the file's place, so the words come after the repair and never before a replacement that fails."""

        if self.torn:
            say(
                f"records: a torn last line of a killed run, {self.torn} byte(s), cut back"
            )
            self.torn = 0

    def ended(self) -> None:
        """The session's line made durable as the session ends: synced, and at the first session's end the part moved into the file's place, the descriptor kept on the moved file.

        Raises:
            OSError: a sync or the move the system refused, placed as the records file.
        """

        file = self.file
        if file is None:
            raise ValueError("the records write is not open")

        try:
            with placed_at(self.out.name):
                fault_point("sync", self)
                file.flush()
                os.fsync(file.fileno())
                if not self.promoted:
                    fault_point("replace", self)
                    Path(file.name).replace(self.out.path)
                    self.promoted = True
                    self.said_cut()
        except BaseException:
            self.broken = True
            raise

    def __exit__(self, *_: object) -> None:
        """Nothing here: finish() decides the part's fate, on every path, from the caller's finally; an interrupt or a cap between sessions still lands the rewrite."""

    def broke(self) -> None:
        """A write that belongs with a session's end failed, the candidates file's or the sidecar's, before any session ended: the part is discarded at finish() and the file stays exactly as it was, the rewrite with it.

        After the first end the file is the part's already and nothing is discarded.
        """

        if not self.promoted:
            self.broken = True

    def finish(self) -> bool:
        """The write closed: a part no session's end moved is synced and moved into the file's place when every write ended whole, else discarded; a moved file is synced and left as it is.

        Returns:
            Whether the file holds exactly the lines written: the part took the file's place with
            every write whole, or every write into the moved file ended whole.

        Raises:
            OSError: a sync or the move the system refused, placed as the records file.
        """

        try:
            file = self.file
            if self.broken or self.writing or file is None:
                return False

            with placed_at(self.out.name):
                fault_point("sync", self)
                file.flush()
                os.fsync(file.fileno())
                file.close()
                if not self.promoted:
                    fault_point("replace", self)
                    Path(file.name).replace(self.out.path)
                    self.promoted = True
                    self.said_cut()
                self.file = None

            return True
        except BaseException:
            self.broken = True
            raise
        finally:
            self.close()
            leftover = self.file
            self.file = None
            if leftover is not None and not self.promoted:
                Path(leftover.name).unlink(missing_ok=True)

    def close(self) -> None:
        """Close the part's file on any path out; a file closed already stays closed, by the io module's own contract, so a descriptor number the system has since handed to another file is never closed by this one."""

        if self.file is not None:
            with contextlib.suppress(OSError):
                self.file.close()


def unread_kind(failure: BaseException) -> str:
    """The kind of a read's failure as the report carries it, never a path.

    The records file's place and the errno's words for the system's refusal, never its own text;
    a reader's own sentence for a line it could not read; the failure's class for anything else,
    an interrupt among them.
    """

    if isinstance(failure, OSError):
        return os_words(failure)
    if isinstance(failure, ValueError):
        return str(failure)

    return type(failure).__name__


# The bytes one read of the records file asks the system for; the file is read in these until a read returns none.
READ_CHUNK = 1 << 20


def torn_tail(data: bytes) -> int:
    """The bytes of a torn last line a killed run left: an unterminated last line that is no JSON, cut mid-write.

    0 for a file that ends whole, or whose unterminated last line is a record, which the one
    write path ends with its newline as the writer's own index rule has it.
    """

    tail = data[data.rfind(b"\n") + 1 :]
    if not tail:
        return 0

    try:
        loaded_json(tail)
    except JsonLineError:
        return len(tail)

    return 0


def complete_lines(data: bytes) -> bytes:
    """The records file's bytes less a torn last line, which is no line of the file and which the one write path's rewrite leaves out."""

    return data[: len(data) - torn_tail(data)]


def read_chunk(file: IO[bytes]) -> bytes:
    """One chunk of the records file as the system hands it, none at the end: the one read primitive of every read of the file, so a test can hand a short read here."""

    return file.read(READ_CHUNK)


def counted_lines(out: GivenFile, whole: Reader) -> tuple[int, int]:
    """The lines the records file holds on disk, read back after every write so the report says what the file holds and never what a run meant to write: the trajectories list's lines and the haystack list's, by picked_kind; none for no file.

    Raises:
        ValueError: a line is no JSON, said by the file's name and the line; or the file changed under the read.
    """

    with placed_at(out.name):
        if not is_there(out.path):
            return 0, 0

    data = complete_lines(whole())
    trajectories = 0
    haystack = 0
    for number, raw in lines_of(data):
        try:
            document = loaded_json(raw)
        except JsonLineError as error:
            refuse(ValueError(f"{out.name}: line {number}: {error}"))

        if picked_kind(document) == "trajectory":
            trajectories += 1
        else:
            haystack += 1

    return trajectories, haystack


def read_or_refused[Read](
    options: Options,
    read: Callable[[Reader], Read],
    unread: Callable[[str], Report] | None,
) -> Read:
    """The one entry every read of the records file passes: the resume read, the count before the first write and the readback after the last, in a draft or a dry run.

    The raw reader is a closure here, bound to the records file, handed to `read` and named
    nowhere else, so a new read site reaches the file through this entry alone. What the read
    returns; for a read refused at any depth, an OS error placed at the records file's listing
    name among them, the unread report `unread` makes of the failure's kind is written beside
    the file, its end line said, and the refusal goes on. `unread` None is the dry run's mode,
    which writes nothing: the refusal goes on bare.
    """

    def whole() -> bytes:
        """The records file read whole: its size by fstat at the open, then chunks until a read returns no bytes, and as many bytes as the size said; fewer or more is a file changed under the read, refused by place and kind."""

        out = options.out
        with placed_at(out.name), out.path.open("rb") as file:
            size = os.fstat(file.fileno()).st_size
            chunks = []
            while chunk := read_chunk(file):
                chunks.append(chunk)

        data = b"".join(chunks)
        if len(data) != size:
            raise ValueError(f"{out.name}: changed under the read")

        return data

    try:
        with placed_at(options.out.name):
            return read(whole)
    except BaseException as unreadable:
        if unread is not None:
            report = unread(unread_kind(unreadable))
            write_report(options.out, report)
            if report.picks is not None:
                say(picks_lines(report.picks)[0])
        raise


def read_back(
    options: Options, write: RecordsWrite, whole_write: bool, whole: Reader
) -> tuple[int, int]:
    """The records file read back after the write, its lines held to the lines written when the write ended whole.

    Raises:
        ValueError: the lines read back are not the lines written, a line is no JSON, or the file changed under the read.
        OSError: the records file cannot be read.
    """

    with placed_at(options.out.name):
        fault_point("readback", write)
    lines = counted_lines(options.out, whole)
    if whole_write and sum(lines) != write.written:
        raise ValueError(
            f"{options.out.name}: the lines read back are not the lines written"
        )

    return lines


def picks_lines(report: PicksReport) -> tuple[str, list[str]]:
    """The count line a run over the picks says last, the caps echoed from the shortlist, and one line per list whose lines and problems do not add up to its picks."""

    tallies = {"trajectories": report.trajectories, "haystack": report.haystack}
    caps = {"trajectories": report.caps.trajectories, "haystack": report.caps.haystack}
    counted = []
    short = []
    for name in LISTS:
        tally = tallies[name]
        lines = "unread" if tally.lines is None else str(tally.lines)
        counted.append(
            f"{name}: {lines} line(s), {tally.problems} problem(s), "
            f"{tally.picks} pick(s), cap {caps[name]}"
        )
        if tally.lines is not None and tally.lines + tally.problems != tally.picks:
            short.append(
                f"picks: {name}: {tally.lines} line(s) and {tally.problems} problem(s) "
                f"are not the {tally.picks} pick(s)"
            )

    return f"picks: {'; '.join(counted)}", short

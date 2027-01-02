"""The sessions under the paths: each log's human turns through the sessions worker, grouped by session id, each turn paired with the reply the reader last saw, and a log the worker refuses handed back by name."""

import contextlib
import hashlib
import tempfile
import threading
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Self

from pydantic import TypeAdapter

from thirdviewbench.contracts.audit import AfterSpan, RefusedLog
from thirdviewbench.contracts.refusal import Given, Place, log_place, refuse
from thirdviewbench.contracts.sessions import (
    FilePatterns,
    HarnessSessionId,
    LogFormat,
    NoPatterns,
    ReadingLine,
    SessionsRecord,
    SessionsRequest,
    Sha256,
    SpanItem,
    Tail,
    TextBlock,
    Turn,
)
from thirdviewbench.data.audit.call.retry import (
    Clock,
    Notice,
    Retry,
    fatal,
    rerun_wait,
)
from thirdviewbench.readers.adapters import ADAPTERS, Adapter
from thirdviewbench.readers.json_text import dumps
from thirdviewbench.readers.refused import FileRefusalError, why
from thirdviewbench.readers.relay_patterns import PatternsFile, recorded_patterns
from thirdviewbench.readers.unread import is_folder_at
from thirdviewbench.workers import WorkerError, exit_words, run_worker

REPLY_JOIN = "\n\n"

# The name prefix of a Claude Code subagent transcript, which that harness writes beside the session's own log.
SUBAGENT_PREFIX = "agent-"

# How the run ends when the worker read a patterns file whose bytes are not the ones the command hashed: the flag and the kind, never a hash or a path.
PATTERNS_CHANGED = "--relay-patterns: changed since it was read"

# How the run ends when the worker's reading line names another adapter than the command's flag: the flag and the kind.
FORMAT_OTHER = "--log-format: another format than the command's"

# How the run ends when a worker writes a record before its reading line, which every run opens with.
RECORD_FIRST = "the sessions worker: a record before its reading line"

# What the worker writes after its reading line: a turn, or under --tail a session's tail.
type Record = Turn | Tail

# A span as the contract serializes it, which the fingerprint of the span after a turn hashes.
SPAN = TypeAdapter(list[SpanItem])


@dataclass(frozen=True)
class Reading:
    """What every log of a run is read under, the sessions worker's two flags: the format adapter, and the relay patterns file when one was given, which the worker is handed by its path and every record names by its sha256."""

    log_format: LogFormat
    relay_patterns: PatternsFile | None = None

    def args(self) -> list[str | Path]:
        """The worker's flags, as its command line takes them before the requests file, the patterns file as a Path for the launch to make absolute."""

        flags: list[str | Path] = ["--log-format", self.log_format]
        if self.relay_patterns is not None:
            flags.extend(["--relay-patterns", self.relay_patterns.path])

        return flags

    @property
    def patterns(self) -> FilePatterns | NoPatterns:
        """What a record says the relays were read under: the file by its sha256, or none."""

        return recorded_patterns(self.relay_patterns)

    @property
    def adapter(self) -> Adapter:
        """The adapter's facts, by the format's name."""

        return ADAPTERS[self.log_format]

    @property
    def keys_by_content(self) -> bool:
        """Whether the session key is derived from the log's content, so two logs can derive one and the prefix rule holds them: the adapter's flag."""

        return self.adapter.keys_by_content

    @property
    def subagents_apart(self) -> bool:
        """Whether a folder walk leaves the agent-*.jsonl files aside: the adapter's flag, that harness naming its subagent transcripts so and the worker reading their records as sidechain, which yield no turn."""

        return self.adapter.subagents_apart

    def refuse_other_reading(self, line: ReadingLine) -> None:
        """Refuse a run of the worker under another reading than the command's: another adapter than the flag named, or other patterns than the command hashed.

        The patterns file is read twice, by the command for its hash and by the worker for its
        entries, so a rewrite between the two would give one run two readings.

        Raises:
            FileRefusalError: the worker's reading line names another format or other patterns than this reading's, by the flag and the kind.
        """

        if line.log_format != self.log_format:
            raise FileRefusalError(FORMAT_OTHER)

        if line.relay_patterns != self.patterns:
            raise FileRefusalError(PATTERNS_CHANGED)


@dataclass(frozen=True)
class Log:
    """One session log under the paths, or one copy of the store handed to the walker."""

    # The log's path, resolved.
    path: Path

    # The 1-based place, among the paths given, of the folder the log was walked under or of the log named outright.
    under: int

    # The path under that folder, or the name of a log named outright: how the counts say it, never an absolute path.
    name: Given

    # The log's path as the operator gave it: the path argument as typed, and under a folder the file's path beneath it; never resolved, so a symlink's target stays unnamed.
    given: Given

    # The 1-based place among every log of the walk, with or without a turn, the position a collision line names the log by, the same count in the scan.
    ordinal: int

    # The words every line names the log by: its position among the logs walked under the path's place, or for a store's copy its position among the copies; never its name or its path.
    place: Place


@dataclass(frozen=True)
class Step:
    """One reader turn between the span the reader last saw and the turn audited, with the AI's work after it, which holds no text: tool calls or an API error alone."""

    text: str
    items: list[SpanItem]


@dataclass(frozen=True)
class Unit:
    """One reader turn to audit: the turn, the AI's span the reader last saw before it, the reader turn that span answered, the reader's next own turn, what sat between the span and the turn, and the record it audits again."""

    # The sessions record, which carries the span after the turn.
    turn: Turn

    # The span the reader last saw before the turn: the reply's blocks, with the tool calls and the error markers among them.
    before: list[SpanItem]

    # The reader turn the span answered, None when the span came before any reader turn.
    prompt: str | None

    # The reader's next own turn, None for the session's last.
    next_text: str | None

    # The reader turns between the span and this turn, each with the AI's markers after it, in order: none when the span came right before this turn.
    between: list[Step] = field(default_factory=list)

    # The window after the turn as its record carries it, when the turn has one and the log now holds a longer one: the record this audit supersedes.
    supersedes: AfterSpan | None = None

    @property
    def turns_back(self) -> int:
        """How many reader turns back the span sat: 0 when it came right before this turn."""

        return len(self.between)

    @property
    def after_span(self) -> AfterSpan:
        """The fingerprint of what follows the turn, as its record will carry it."""

        return fingerprint(self.turn.ai_after, self.next_text)

    @property
    def reply(self) -> str:
        """The reply the reader last saw: the span's text blocks, joined."""

        return REPLY_JOIN.join(texts_of(self.before))

    @property
    def after(self) -> list[SpanItem]:
        """The AI's span after the turn: up to the next reader turn, or to the log's end for the session's last turn."""

        return self.turn.ai_after


def texts_of(items: Sequence[SpanItem]) -> list[str]:
    """The text blocks of a span, in order, the markers among them left out."""

    return [item.text for item in items if isinstance(item, TextBlock)]


def fingerprint(after: Sequence[SpanItem], next_text: str | None) -> AfterSpan:
    """The fingerprint of what follows a turn: the span after it, text blocks counted, whether the reader's next own turn closed it, and a hash over both.

    The hash is over the span as the contract serializes it, text blocks and markers alike, and
    the next turn's text, so two windows share a hash exactly when they are the same.
    """

    digest = hashlib.sha256(SPAN.dump_json(list(after)))
    digest.update(b"\n")
    digest.update(dumps(next_text).encode("utf-8"))

    return AfterSpan(
        blocks_after=len(texts_of(after)),
        after_closed=next_text is not None,
        after_hash=digest.hexdigest(),
    )


def windows_of(turns: Sequence[Turn]) -> dict[str, AfterSpan]:
    """Per uuid, the window after each turn of one session's turns in log order."""

    return {
        turn.uuid: fingerprint(
            turn.ai_after, turns[index + 1].text if index + 1 < len(turns) else None
        )
        for index, turn in enumerate(turns)
    }


def extends(current: AfterSpan, recorded: AfterSpan) -> bool:
    """Whether the window `current` strictly extends `recorded`: at least as many blocks after the turn and closed at least as far, and more of one of them.

    A shorter or equal window never does, nor one closed with fewer blocks, so a stale copy never
    displaces a grown one, two copies converge in one run, and a rerun over unchanged copies
    audits nothing.
    """

    size = (current.blocks_after, current.after_closed)
    recorded_size = (recorded.blocks_after, recorded.after_closed)

    return (
        current.blocks_after >= recorded.blocks_after
        and current.after_closed >= recorded.after_closed
        and size != recorded_size
    )


def same_size(one: AfterSpan, other: AfterSpan) -> bool:
    """Whether two windows are of one size, as many blocks after the turn and closed alike, whatever their markers: what a claim covers and a copy holds, since a marker after the last text moves the hash alone."""

    return (one.blocks_after, one.after_closed) == (
        other.blocks_after,
        other.after_closed,
    )


def window_words(span: AfterSpan) -> str:
    """A window's size as a notice says it."""

    closed = "closed" if span.after_closed else "open"

    return f"{span.blocks_after} block(s), {closed}"


def kept_line(turn: Turn, current: AfterSpan, standing: AfterSpan) -> str:
    """The notice for a turn the log now shows a window of that does not extend the one standing, recorded or claimed by another copy this run: a stale copy, or another history; the standing one stays."""

    return (
        f"turn {turn.turn_index} of session {turn.session_id[:8]} kept: the log's "
        f"window after it ({window_words(current)}) does not extend the one standing "
        f"({window_words(standing)})"
    )


def standing_of(
    recorded: AfterSpan | None, claimed: AfterSpan | None
) -> AfterSpan | None:
    """The window that stands for a turn among the one recorded and the one claimed this run: the claim when it extends the record, else the record, or whichever is there."""

    if recorded is None or claimed is None:
        return recorded or claimed

    return claimed if extends(claimed, recorded) else recorded


# Per session id, per turn uuid, the window after the turn as recorded.
type Windows = dict[str, dict[str, AfterSpan]]

# Per session id, per turn uuid, every window after the turn claimed this run, one per copy that audits it.
type Claims = dict[str, dict[str, list[AfterSpan]]]


@dataclass
class Known:
    """What a walk knows of the turns handled: the windows recorded in records.jsonl, and the windows claimed by the sessions handed out this run, apart, since a claim is pending work and no record, and supersedes nothing when it fails.

    Attributes:
        recorded: per session id and uuid, the window after the turn its standing record carries.
        claimed: per session id and uuid, every window after the turn a session handed out this run will audit, one per copy.
        last: per session id, the uuids of its last recorded turn by the records' own index, every copy's own where divergent copies each left one: what a unit of any copy is after or before, never the copy at hand.
    """

    recorded: Windows = field(default_factory=dict)
    claimed: Claims = field(default_factory=dict)
    last: dict[str, set[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class Session:
    """One session id's human turns in one log, the tools' results folded into the spans around them, the log as walked with the sha256 of the bytes the sessions worker read, and the turns left to audit."""

    id: HarnessSessionId
    log: Log
    sha256: Sha256
    turns: list[Turn]
    units: list[Unit]

    @property
    def path(self) -> Path:
        """The log's path, resolved."""

        return self.log.path


class Pathed(Protocol):
    """What the walk asks of a record the sessions worker writes: the log it came from, by which the records are grouped, and a copy with that path as the operator gave it."""

    path: str

    def model_copy(self, *, update: Mapping[str, object]) -> Self: ...


@dataclass(frozen=True)
class Read[Record: Pathed]:
    """One log the worker read whole, with its records in log order: the human turns, and under --tail the sessions' tails after them."""

    log: Log
    records: list[Record]


# What the walk hands back besides a session: a log the worker refused, or the wait before the worker's next run.
type Aside = RefusedLog | Notice


def aside_line(aside: Aside) -> str:
    """The stderr line for what the walk handed back: a notice's own text, or the log refused, by its position among the logs walked and the worker's exit code, never the worker's words and never its name."""

    if isinstance(aside, Notice):
        return aside.said

    words = exit_words("the sessions worker", "refusal", aside.exit_code)
    return f"log {aside.log} under path {aside.under}: {words}"


def refused(error: OSError) -> None:
    """A folder the walk cannot read ends the walk: an unreadable subtree must never read as empty."""

    raise error


def is_log(name: str, subagents_apart: bool) -> bool:
    """Whether a file under a walked folder is a log to read: a *.jsonl, and under the claude-code adapter not an agent-*.jsonl subagent transcript."""

    if not name.endswith(".jsonl"):
        return False

    return not (subagents_apart and name.startswith(SUBAGENT_PREFIX))


def files_under(
    path: Path, subagents_apart: bool
) -> Iterator[tuple[Path, Given, Given]]:
    """The path itself, or for a folder every *.jsonl under it, the agent-*.jsonl subagent logs left aside under `subagents_apart`, sorted, each resolved, named by its path under the folder, and with its path as the operator gave it.

    Under the claude-code adapter the sessions worker reads a subagent transcript's records as
    sidechain and yields no turn for them. A walk hands it none of the agent-*.jsonl files, which
    it would read for nothing with no count changed. A log named outright is read whatever its name.

    Raises:
        OSError: the system will not stat the path or walk the folder, as it raised it; session_files places it.
    """

    if not is_folder_at(path):
        yield path.resolve(), Given(path.name), Given(str(path))
        return

    files = sorted(
        folder / name
        for folder, _, names in path.walk(on_error=refused)
        for name in names
        if is_log(name, subagents_apart)
    )
    for file in files:
        name = Given(file.relative_to(path).as_posix())
        yield file.resolve(), name, Given(file.as_posix())


def session_files(paths: Iterable[Path], reading: Reading) -> Iterator[Log]:
    """Every log under the paths once, resolved and numbered in walk order: a folder and a file inside it name that file one time, by its first naming; the subagent transcripts aside where the adapter says so.

    Raises:
        FileRefusalError: the system will not stat a path or walk a folder among the paths given, by the path's place
            among them and the errno's kind, never its text, which an operator's whole list handed as one argument has
            made longer than the system takes.
    """

    seen: set[Path] = set()
    for under, path in enumerate(paths, 1):
        try:
            found = list(files_under(path, reading.subagents_apart))
        except OSError as error:
            refuse(FileRefusalError(f"path {under}: {why(error)}"))

        for file, name, given in found:
            if file in seen:
                continue

            seen.add(file)
            yield Log(file, under, name, given, len(seen), log_place(len(seen), under))


def reply_before(
    turns: Sequence[Turn], index: int
) -> tuple[list[SpanItem], str | None, list[Step]] | None:
    """The span the reader last saw before `turns[index]`, the reader turn it answered, and the reader turns walked past to reach it, each with the AI's markers after it.

    A turn's own span before it is the AI's work since the previous reader turn. A turn that
    follows nothing but an error or a tool call has no text there, so the search walks back to the
    latest turn whose span has some, keeping every marker it walks past.

    Returns:
        The span's items, the text of the reader turn before the span or None when none came, and the steps between the span and the turn in order, or None when no reply came before.
    """

    between: list[Step] = []
    for back in range(index + 1):
        at = index - back
        items = turns[at].ai_before
        if texts_of(items):
            prompt = turns[at - 1].text if at > 0 else None
            return items, prompt, between

        if at > 0:
            between.insert(0, Step(turns[at - 1].text, items))

    return None


def unit_at(
    turns: Sequence[Turn], index: int, supersedes: AfterSpan | None = None
) -> Unit | None:
    """The unit of `turns[index]`: the turn, the reply the reader last saw before it with what sat between, the reader turn that reply answered, the next own turn, and the record `supersedes` names; None when no reply came before it."""

    found = reply_before(turns, index)
    if found is None:
        return None

    before, prompt, between = found
    next_text = turns[index + 1].text if index + 1 < len(turns) else None

    return Unit(turns[index], before, prompt, next_text, between, supersedes)


def units_of(
    turns: Sequence[Turn],
    recorded: Mapping[str, AfterSpan],
    claimed: Mapping[str, Sequence[AfterSpan]],
    listed: set[str] | None,
) -> tuple[list[Unit], list[Notice]]:
    """The turns with a reply before them to audit, and a notice for each turn kept as it stands.

    A turn is audited when `recorded` holds no window of it or one the log's window strictly
    extends, more blocks after the turn or the reader's next turn come since, and no window in
    `claimed` covers the log's window, one of the same size or a longer one. A turn whose window
    is the one recorded or claimed is skipped in silence; one whose window the record is not
    extended by, a stale copy or another history, or that a claim covers, is kept with a notice;
    two copies whose windows neither extends the other, divergent follow-ups, are both audited,
    and the tally settles them by their windows. A unit supersedes the window recorded, never a
    claim, which is pending work and no record. When a list is given, the turns whose uuid is not
    in `listed` are left alone.

    Returns:
        The units in turn order, each with its reply and what sat between, and the notices.
    """

    units = []
    kept = []
    for index, turn in enumerate(turns):
        if listed is not None and turn.uuid not in listed:
            continue

        next_text = turns[index + 1].text if index + 1 < len(turns) else None
        current = fingerprint(turn.ai_after, next_text)
        record = recorded.get(turn.uuid)
        claims = claimed.get(turn.uuid, ())
        covering = [c for c in claims if same_size(c, current) or extends(c, current)]
        behind_record = record is not None and not extends(current, record)
        if behind_record or covering:
            claim = covering[0] if covering else (claims[-1] if claims else None)
            standing = standing_of(record, claim)
            if standing is not None and standing != current:
                kept.append(Notice(said=kept_line(turn, current, standing)))
            continue

        unit = unit_at(turns, index, record)
        if unit is None:
            continue

        units.append(unit)

    return units, kept


def reader_turns(turns: Sequence[Turn]) -> list[Turn]:
    """The session's human turns, each tool result the harness logged under the user role folded into the AI's work around it.

    The result's span before joins the next human turn's, its span after the previous human
    turn's, and its text, a tool's output, reaches no window: the audit judges the reader's own
    turns, and a window runs from one to the next as it did when the worker passed the results
    over.
    """

    folded: list[Turn] = []
    pending: list[SpanItem] = []
    for turn in turns:
        if turn.kind == "human":
            folded.append(
                turn.model_copy(update={"ai_before": [*pending, *turn.ai_before]})
            )
            pending = []
            continue

        pending.extend(turn.ai_before)
        if folded:
            last = folded[-1]
            folded[-1] = last.model_copy(
                update={"ai_after": [*last.ai_after, *turn.ai_after]}
            )

    return folded


def grouped(turns: Iterable[Turn]) -> dict[str, list[Turn]]:
    """The turns by session id, ids in order of first appearance, turns in log order."""

    sessions: dict[str, list[Turn]] = {}
    for turn in turns:
        sessions.setdefault(turn.session_id, []).append(turn)

    return sessions


def requests_file(logs: Sequence[Log], folder: Path) -> Path:
    """The requests file under `folder`: one request per log, in order."""

    path = folder / "requests.jsonl"
    with path.open("w", encoding="utf-8") as sink:
        for log in logs:
            sink.write(SessionsRequest(path=str(log.path)).model_dump_json() + "\n")

    return path


def read_of[Record: Pathed](
    held: list[Record], logs: Sequence[Log], at: dict[Path, int]
) -> Read[Record]:
    """The records in hand as their log, read whole, each record's path the log's as the operator gave it, never the resolved one the worker was asked."""

    log = logs[at[Path(held[-1].path)]]

    return Read(log, [record.model_copy(update={"path": log.given}) for record in held])


def after_the_reading(
    lines: Iterator[SessionsRecord], reading: Reading
) -> Iterator[Record]:
    """The worker's records with its reading line taken off: the line every run opens with, required before any record and held to both of the command's flags.

    Raises:
        FileRefusalError: a record came before the reading line, or the line names another format or other patterns than the command's.
    """

    read = False
    for line in lines:
        if isinstance(line.root, ReadingLine):
            reading.refuse_other_reading(line.root)
            read = True
            continue

        if not read:
            raise FileRefusalError(RECORD_FIRST)

        yield line.root


def served(records: Iterator[Record], held: list[Record]) -> Iterator[list[Record]]:
    """Each log's records, handed back once the next log's first record proves the log whole, the records of the log in hand kept in `held` for the caller to judge when the run ends.

    The worker writes one log's records whole before it reads the next request, so a log's records
    arrive contiguous; a log with no human turn yields nothing outside --tail, and under it its
    tails alone.
    """

    for record in records:
        if held and record.path != held[-1].path:
            yield list(held)
            held.clear()

        held.append(record)


def unless_stopped(
    lines: Iterator[SessionsRecord], stop: threading.Event
) -> Iterator[SessionsRecord]:
    """The worker's lines while the walk runs, the reading line among them: the stop is read before every pull from the worker, so once it is set no line is pulled, and a worker whose first line was never pulled never started."""

    while not stop.is_set():
        line = next(lines, None)
        if line is None:
            return

        yield line


def handed(
    held: list[Record], logs: Sequence[Log], at: dict[Path, int], stop: threading.Event
) -> list[Read[Record]]:
    """The log in hand as its hand-out, or none once the walk is stopped: the stop is read before the read and again before the hand-out, so nothing is read or handed out after it."""

    if stop.is_set():
        return []

    read = read_of(held, logs, at)

    return [] if stop.is_set() else [read]


def one_run(
    logs: Sequence[Log],
    start: int,
    sessions_script: Path,
    args: Sequence[str | Path],
    reading: Reading,
    at: dict[Path, int],
    held: list[Record],
    stop: threading.Event,
) -> Generator[Read[Record]]:
    """One run of the sessions worker over the logs from `start`: each log read whole, handed out as the next log's first record proves it, and the log in hand last once the run ended whole.

    One rule at every hand-off point: the worker's lines come through unless_stopped before
    the reading line is taken off, so the worker starts and a line is pulled only while the walk
    runs, and every hand-out goes through handed, so no log is read or handed out after the stop. The requests file lives in a folder
    of its own, removed once the run is over, whatever ended it.
    """

    with tempfile.TemporaryDirectory() as folder:
        requests = requests_file(logs[start:], Path(folder))
        lines = run_worker(sessions_script, [*args, requests], [], SessionsRecord)
        with contextlib.closing(lines):
            records = after_the_reading(unless_stopped(lines, stop), reading)
            for whole in served(records, held):
                yield from handed(whole, logs, at, stop)

    if held:
        yield from handed(held, logs, at, stop)


def log_turns(
    logs: Sequence[Log],
    sessions_script: Path,
    reading: Reading,
    tail: bool,
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
    flags: Sequence[str] = (),
) -> Generator[Read[Record] | Aside]:
    """Every log of `logs` the worker writes a record for, a human turn or under `tail` a session's tail, with its records, in log order, through as many runs of the sessions worker as it takes, until `stop` is set.

    The logs' paths go to the worker as they are, never probed here.

    Each run reads a requests file of the paths of the logs left, written here and removed once the
    run is over, whatever ended it, under `reading`'s flags and --tail under `tail`, its reading line checked and taken off first. A failure line comes once the log in hand was written whole,
    since the worker reads the next request only after, so that log is handed back first. A log
    the worker refuses (exit 1, the line naming the request, kind refused) is handed back as refused,
    and the next run starts at the log after it. A worker that dies with no line is run again from
    the log in hand after `retry.wait`, up to `retry.retries` times in a row, since a death names
    no log to go past. Past them the walk ends on its error naming the log in hand, or the log the
    run began at when no turn came: the turns in hand do not prove their log whole, so it is the
    earliest log the cause can be. Closed before its end, the generator closes the worker's run
    with it, so the process is ended and waited for and its pipes shut the moment the caller lets
    go, never at garbage collection. The stop is read at every hand-off point by one rule, before a
    worker starts, before every pull of a record and before every hand-out (one_run's helpers),
    so a stop at once waits for no input and hands out nothing more, the log in hand included.

    Yields:
        Each log read whole, a RefusedLog for one refused, a Notice for each run that died.

    Raises:
        WorkerError: the worker exited EXIT_USAGE, failed outside any log, refused a path that is no log of the run, or died past the retries.
        FileRefusalError: the worker wrote a record before its reading line, or read under another format or other patterns than the command's.
    """

    args = [*reading.args(), *(("--tail",) if tail else ()), *flags]
    at = {log.path: index for index, log in enumerate(logs)}
    start = 0
    deaths = 0
    while start < len(logs) and not stop.is_set():
        began = start
        held: list[Record] = []
        try:
            for read in one_run(
                logs, start, sessions_script, args, reading, at, held, stop
            ):
                yield read
                start = at[read.log.path] + 1
                deaths = 0

            return
        except WorkerError as error:
            report = error.report
            if report is not None and held:
                for read in handed(held, logs, at, stop):
                    yield read
                    start = at[read.log.path] + 1

            if fatal(error):
                raise

            failure = error.failure
            if report is None or failure != "refusal":
                deaths += 1
                if deaths > retry.retries:
                    earliest = start
                    if held:
                        earliest = at.get(Path(held[-1].path), start)
                    refuse(error.reading(logs[earliest].place))

                yield from rerun_wait(
                    sessions_script.name, failure, error, deaths, retry, clock, stop
                )
                continue

            # The worker names the refused log by its request alone, 1-based among the logs this run was handed.
            request = report.request
            if request is None or not 1 <= request <= len(logs) - began:
                raise

            refused_at = began + request - 1
            yield RefusedLog(
                log=refused_at + 1, under=logs[refused_at].under, exit_code=error.code
            )
            start = refused_at + 1
            deaths = 0


def walk_logs(
    logs: Sequence[Log],
    sessions_script: Path,
    reading: Reading,
    known: Known,
    listed: dict[str, set[str]] | None,
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
) -> Generator[Session | Aside]:
    """Every session in the logs, prepared records whose paths the caller resolved and checked, one log at a time, as the sessions worker reads them, with what the walk met on the way; the walk probes no path of theirs.

    Args:
        logs: the logs as records, each with its resolved path, and the name and place a line names it by.
        sessions_script: the sessions worker, run over every log, and again from the log in hand when it dies.
        reading: the format adapter and the relay patterns file the worker reads every log under.
        known: the windows recorded and the windows claimed this run, per session id and uuid, read when each log is reached: a later copy of a session audits none of them again, but a turn whose window the log strictly extends is audited again.
        listed: per session id, the uuids of the turns to audit, or None for every turn with a reply.
        retry: the runs allowed after a worker death, and the waits between them.
        clock: where the waits are slept.
        stop: set once the run wants nothing more of the walk, which ends it and any wait of its own at once.

    Yields:
        One Session per session id per log, in log order, a RefusedLog for a log the worker refused, a Notice for each worker run that died and for each recorded turn kept against a log that does not extend its window.

    Raises:
        FileRefusalError: the worker read the patterns file as other bytes than the command hashed.
    """

    for handed in log_turns(logs, sessions_script, reading, False, retry, clock, stop):
        if not isinstance(handed, Read):
            yield handed
            continue

        turns = [record for record in handed.records if isinstance(record, Turn)]
        for session_id, gathered in grouped(turns).items():
            session_turns = reader_turns(gathered)
            if not session_turns:
                continue

            wanted = None
            if listed is not None:
                wanted = listed.get(session_id, set())

            units, kept = units_of(
                session_turns,
                known.recorded.get(session_id, {}),
                known.claimed.get(session_id, {}),
                wanted,
            )
            yield from kept
            yield Session(
                id=session_id,
                log=handed.log,
                sha256=session_turns[0].log_sha256,
                turns=session_turns,
                units=units,
            )


def walk(
    paths: Iterable[Path],
    sessions_script: Path,
    reading: Reading,
    known: Known,
    listed: dict[str, set[str]] | None,
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
) -> Generator[Session | Aside]:
    """Every session under the operator's paths: each log under them found and named here, by its path under the folder walked and that folder's place among the paths given, then walked as walk_logs walks it.

    Args:
        paths: session logs, or folders walked for them.
        sessions_script: the sessions worker, run over every log, and again from the log in hand when it dies.
        reading: the format adapter and the relay patterns file the worker reads every log under, by which a folder walk leaves the subagent transcripts aside too.
        known: the windows recorded and the windows claimed this run, per session id and uuid.
        listed: per session id, the uuids of the turns to audit, or None for every turn with a reply.
        retry: the runs allowed after a worker death, and the waits between them.
        clock: where the waits are slept.
        stop: set once the run wants nothing more of the walk.

    Yields:
        What walk_logs yields over the logs found.

    Raises:
        FileRefusalError: the system will not stat a path or walk a folder among the paths given, by the path's place and the errno's kind, as session_files raises it.
    """

    logs = list(session_files(paths, reading))

    return walk_logs(logs, sessions_script, reading, known, listed, retry, clock, stop)

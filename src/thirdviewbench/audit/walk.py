"""The sessions under the paths: each log's human turns through the sessions worker, grouped by session id, each turn paired with the reply the reader last saw, and a log the worker refuses handed back by name."""

import contextlib
import tempfile
import threading
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from thirdviewbench.audit.retry import (
    Clock,
    Notice,
    Retry,
    failure_of,
    fatal,
    rerun_wait,
)
from thirdviewbench.contracts.audit import RefusedLog
from thirdviewbench.contracts.sessions import SessionsRequest, Turn
from thirdviewbench.workers import WorkerError, run_worker

REPLY_JOIN = "\n\n"


@dataclass(frozen=True)
class Log:
    """One session log under the paths."""

    # The log's path, resolved.
    path: Path

    # The 1-based place, among the paths given, of the folder the log was walked under or of the log named outright.
    under: int

    # The path under that folder, or the name of a log named outright: how the counts say it, never an absolute path.
    name: str


@dataclass(frozen=True)
class Unit:
    """One human turn to audit: the turn and the reply the reader last saw before it."""

    # The sessions record.
    turn: Turn

    # The assistant texts the reader last saw, joined.
    reply: str

    # How many human turns back the reply sat: 0 when it came right before this turn.
    turns_back: int


@dataclass(frozen=True)
class Session:
    """One session id's human turns in one log, and the ones left to audit."""

    id: str
    path: Path
    turns: list[Turn]
    units: list[Unit]


@dataclass(frozen=True)
class Read:
    """One log the worker read whole, with its human turns in log order."""

    log: Log
    turns: list[Turn]


# What the walk hands back besides a session: a log the worker refused, or the wait before the worker's next run.
type Aside = RefusedLog | Notice


def refused(error: OSError) -> None:
    """A folder the walk cannot read ends the walk: an unreadable subtree must never read as empty."""

    raise error


def files_under(path: Path, under: int) -> Iterator[Log]:
    """The path itself, or for a folder every *.jsonl under it but the agent-*.jsonl subagent logs, sorted, each named by its path under the folder, `under` the path's place among those given.

    The sessions worker reads a subagent transcript's records as sidechain and yields no turn for
    them. A walk hands it none of the agent-*.jsonl files, which it would read for nothing with no
    count changed. A log named outright is read whatever its name.
    """

    if not path.is_dir():
        yield Log(path.resolve(), under, path.name)
        return

    files = sorted(
        folder / name
        for folder, _, names in path.walk(on_error=refused)
        for name in names
        if name.endswith(".jsonl") and not name.startswith("agent-")
    )
    for file in files:
        yield Log(file.resolve(), under, file.relative_to(path).as_posix())


def session_files(paths: Iterable[Path]) -> Iterator[Log]:
    """Every log under the paths once, resolved: a folder and a file inside it name that file one time, by its first naming."""

    seen: set[Path] = set()
    for under, path in enumerate(paths, 1):
        for log in files_under(path, under):
            if log.path in seen:
                continue

            seen.add(log.path)
            yield log


def reply_before(turns: Sequence[Turn], index: int) -> tuple[str, int] | None:
    """The reply the reader last saw before `turns[index]`, with how many turns back it sat.

    A turn's own assistant_texts are the replies since the previous human turn. A turn that follows
    nothing but an error has none, so the search walks back to the latest turn that has some.

    Returns:
        The replies joined, oldest first, and the number of turns walked back, or None when no reply came before.
    """

    for back, turn in enumerate(reversed(turns[: index + 1])):
        if turn.assistant_texts:
            return REPLY_JOIN.join(turn.assistant_texts), back

    return None


def units_of(
    turns: Sequence[Turn], done: set[str], listed: set[str] | None
) -> list[Unit]:
    """The turns with a reply before them whose uuid is not in `done` and, when a list is given, is in `listed`, each with that reply."""

    units = []
    for index, turn in enumerate(turns):
        if turn.uuid in done:
            continue

        if listed is not None and turn.uuid not in listed:
            continue

        found = reply_before(turns, index)
        if found is None:
            continue

        reply, turns_back = found
        units.append(Unit(turn=turn, reply=reply, turns_back=turns_back))

    return units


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


def read_of(held: list[Turn], logs: Sequence[Log], at: dict[Path, int]) -> Read:
    """The turns in hand as their log, read whole."""

    return Read(logs[at[Path(held[-1].path)]], held)


def served(turns: Iterator[Turn], held: list[Turn]) -> Iterator[list[Turn]]:
    """Each log's turns, handed back once the next log's first turn proves the log whole, the turns of the log in hand kept in `held` for the caller to judge when the run ends.

    The worker writes one log's turns whole before it reads the next request, so a log's turns
    arrive contiguous, and a log with no human turn yields nothing.
    """

    for turn in turns:
        if held and turn.path != held[-1].path:
            yield list(held)
            held.clear()

        held.append(turn)


def log_turns(
    paths: Iterable[Path],
    sessions_script: Path,
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
) -> Iterator[Read | Aside]:
    """Every log under the paths with a human turn, with its turns, in log order, through as many runs of the sessions worker as it takes, until `stop` is set.

    Each run reads a requests file of the paths of the logs left, written here and removed once the
    run is over, whatever ended it. A failure line comes once the log in hand was written whole,
    since the worker reads the next request only after, so that log is handed back first. A log
    the worker refuses (exit 1, the line naming the log, kind refused) is handed back as refused,
    and the next run starts at the log after it. A worker that dies with no line is run again from
    the log in hand after `retry.wait`, up to `retry.retries` times in a row, and then ends the
    walk on its error, since a death names no log to go past. Closed before its end, the generator
    closes the worker's run with it, so the process is waited for and its pipes shut the moment the
    caller lets go, never at garbage collection.

    Yields:
        Each log read whole, a RefusedLog for one refused, a Notice for each run that died.

    Raises:
        WorkerError: the worker exited EXIT_USAGE, failed outside any log, refused a path that is no log of the run, or died past the retries.
    """

    logs = list(session_files(paths))
    at = {log.path: index for index, log in enumerate(logs)}
    start = 0
    deaths = 0
    while start < len(logs) and not stop.is_set():
        held: list[Turn] = []
        try:
            with tempfile.TemporaryDirectory() as folder:
                requests = requests_file(logs[start:], Path(folder))
                turns = run_worker(sessions_script, [str(requests)], [], Turn)
                with contextlib.closing(turns):
                    for whole in served(turns, held):
                        read = read_of(whole, logs, at)
                        yield read
                        start = at[read.log.path] + 1
                        deaths = 0

            if held:
                yield read_of(held, logs, at)

            return
        except WorkerError as error:
            if error.report is not None and held:
                read = read_of(held, logs, at)
                yield read
                start = at[read.log.path] + 1

            if fatal(error):
                raise

            failure = failure_of(error)
            if failure != "refusal":
                deaths += 1
                if deaths > retry.retries:
                    raise

                yield from rerun_wait(
                    sessions_script, failure, error, deaths, retry, clock, stop
                )
                continue

            refused_at = at.get(Path(error.report.path))
            if refused_at is None:
                raise

            refused = logs[refused_at]
            yield RefusedLog(
                path=refused.name, under=refused.under, error=error.report.error
            )
            start = refused_at + 1
            deaths = 0


def walk(
    paths: Iterable[Path],
    sessions_script: Path,
    done: dict[str, set[str]],
    listed: dict[str, set[str]] | None,
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
) -> Iterator[Session | Aside]:
    """Every session under the paths, one log at a time, as the sessions worker reads them, with what the walk met on the way.

    Args:
        paths: session logs, or folders walked for them.
        sessions_script: the sessions worker, run over every log, and again from the log in hand when it dies.
        done: per session id, the uuids of the turns already recorded, read when each log is reached, so a caller recording turns as it goes keeps a later copy of a session from being audited again.
        listed: per session id, the uuids of the turns to audit, or None for every turn with a reply.
        retry: the runs allowed after a worker death, and the waits between them.
        clock: where the waits are slept.
        stop: set once the run wants nothing more of the walk, which ends it and any wait of its own at once.

    Yields:
        One Session per session id per log, in log order, a RefusedLog for a log the worker refused, a Notice for each worker run that died.
    """

    for handed in log_turns(paths, sessions_script, retry, clock, stop):
        if not isinstance(handed, Read):
            yield handed
            continue

        for session_id, session_turns in grouped(handed.turns).items():
            wanted = None
            if listed is not None:
                wanted = listed.get(session_id, set())

            units = units_of(session_turns, done.get(session_id, set()), wanted)
            yield Session(
                id=session_id, path=handed.log.path, turns=session_turns, units=units
            )

"""The sessions under the paths: each log's human turns through the sessions worker, grouped by session id, each turn paired with the reply the reader last saw."""

import contextlib
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import groupby
from operator import attrgetter
from pathlib import Path

from thirdviewbench.contracts.sessions import SessionsRequest, Turn
from thirdviewbench.workers import run_worker

REPLY_JOIN = "\n\n"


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


def refused(error: OSError) -> None:
    """A folder the walk cannot read ends the walk: an unreadable subtree must never read as empty."""

    raise error


def files_under(path: Path) -> Iterator[Path]:
    """The path itself, or for a folder every *.jsonl under it but the agent-*.jsonl subagent logs, sorted.

    The sessions worker reads a subagent transcript's records as sidechain and yields no turn for
    them. A walk hands it none of the agent-*.jsonl files, which it would read for nothing with no
    count changed. A log named outright is read whatever its name.
    """

    if not path.is_dir():
        yield path
        return

    yield from sorted(
        folder / name
        for folder, _, names in path.walk(on_error=refused)
        for name in names
        if name.endswith(".jsonl") and not name.startswith("agent-")
    )


def session_files(paths: Iterable[Path]) -> Iterator[Path]:
    """Every log under the paths once, resolved: a folder and a file inside it name that file one time."""

    seen: set[Path] = set()
    for path in paths:
        for file in files_under(path):
            resolved = file.resolve()
            if resolved in seen:
                continue

            seen.add(resolved)
            yield resolved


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


def units_of(turns: Sequence[Turn], done: set[str]) -> list[Unit]:
    """The turns with a reply before them whose uuid is not in `done`, each with that reply."""

    units = []
    for index, turn in enumerate(turns):
        if turn.uuid in done:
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


def log_turns(
    paths: Iterable[Path], sessions_script: Path
) -> Iterator[tuple[Path, list[Turn]]]:
    """Every log under the paths with a human turn, with its turns, in log order, through one run of the sessions worker.

    The worker reads a requests file of every log's path, written here and removed once the run is
    over, whatever ended it. It writes one log's turns before it reads the next request, so each
    log's turns arrive contiguous, and a log with no human turn yields nothing. Closed before its
    end, the generator closes the worker's run with it, so the process is waited for and its
    pipes shut the moment the caller lets go, never at garbage collection.
    """

    with tempfile.TemporaryDirectory() as folder:
        requests = Path(folder) / "requests.jsonl"
        with requests.open("w", encoding="utf-8") as sink:
            for file in session_files(paths):
                sink.write(SessionsRequest(path=str(file)).model_dump_json() + "\n")

        turns = run_worker(sessions_script, [str(requests)], [], Turn)
        with contextlib.closing(turns):
            for path, log in groupby(turns, key=attrgetter("path")):
                yield Path(path), list(log)


def walk(
    paths: Iterable[Path], sessions_script: Path, done: dict[str, set[str]]
) -> Iterator[Session]:
    """Every session under the paths, one log at a time, as the sessions worker reads them.

    Args:
        paths: session logs, or folders walked for them.
        sessions_script: the sessions worker, run once over every log.
        done: per session id, the uuids of the turns already recorded, read when each log is reached, so a caller recording turns as it goes keeps a later copy of a session from being audited again.

    Yields:
        One Session per session id per log, in log order.
    """

    for path, turns in log_turns(paths, sessions_script):
        for session_id, session_turns in grouped(turns).items():
            units = units_of(session_turns, done.get(session_id, set()))
            yield Session(id=session_id, path=path, turns=session_turns, units=units)

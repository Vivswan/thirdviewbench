"""The audit tests' shared material: the hand-written logs and expected files, the stand-in workers, the clocks the tests drive, and the helpers that build a run's options, a marked log and what a run wrote."""

import json
import os
import signal
import threading
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

from thirdviewbench.audit.known import read_known
from thirdviewbench.audit.retry import (
    Clock,
    Retry,
)
from thirdviewbench.audit.run import (
    Options,
    Views,
    Workers,
)
from thirdviewbench.audit.tokens import Tokenizer
from thirdviewbench.contracts.audit import (
    AuditRecord,
    Counts,
    Run,
)
from thirdviewbench.contracts.sessions import READER_RULE, Turn
from thirdviewbench.workers import ROOT

DATA = ROOT / "tests" / "data" / "audit"
LOGS = DATA / "sessions"
SESSION_ONE = "11111111-1111-4111-8111-111111111111"
ONE = (LOGS / "one.jsonl").read_bytes()
TWO = (LOGS / "two.jsonl").read_bytes()
AGENT_LOG = LOGS / "agent-0a0a0a0a.jsonl"

STAND_INS = ROOT / "tests" / "helpers" / "workers"
FORBIDDEN = STAND_INS / "forbidden.mts"
WORKERS = Workers(classify=STAND_INS / "classify.mts", render=STAND_INS / "render.mts")

# A count with no encoding to load, so the tests pin numbers a reader can check by eye.
WORDS = Tokenizer("words", lambda text: len(text.split()))
KNOWN = read_known(DATA / "known.tsv")
SESSION_TWO = "22222222-2222-4222-8222-222222222222"

# One turn of session one the logs hold, for the units a test lists.
HELD = {"session": SESSION_ONE, "uuid": "0a0a0005-0000-4000-8000-000000000000"}
SESSION_LONG = "44444444-4444-4444-8444-444444444444"
SESSION_THREE = "33333333-3333-4333-8333-333333333333"
FAILING = (DATA / "failing.jsonl").read_bytes()
CRASHED = "classify.mts exited 3: the stand-in crashed"
REFUSED = "classify.mts exited 1: POST /v1/decisions: the stand-in was asked to fail"
ECHO = STAND_INS / "echo.mts"
SESSIONS_STAND_IN = STAND_INS / "sessions.mts"
DIED = "sessions.mts exited 3: the stand-in died"

# A line the sessions parser skips, having no sessionId, which the stand-in reads for the log's fate.
UNREADABLE = b'{"stand-in": "[unreadable]"}\n'

# Two retries, so a worker that dies loses a turn on its third run, and the jitter's pick at its top, so every wait is its base.
RETRY = Retry(retries=2, backoff=1.0, cap=60.0, uniform=max)

# What every reading of the test clock moves it on by, so a run's wall time is its readings and its waits: one at the start, one per classify request at the hold's gate, one at the end.
TICK = 30.0

# How long the pausing clock holds a sleep in real time: past a stand-in's delayed answers, short of a test's patience.
MOMENT = 1.5

# The run's own line, as the expected run says it: eighteen requests, so nineteen ticks before the end's reading.
RUN_LINE = (
    "run: 18 calls (18 route calls) in 9.5 min, 1.9 calls/min, peak 1 sessions in flight, "
    "0 turn(s) failed, 0 log(s) refused, 0 hold(s)"
)

# The expected files name the repository root as <root>, which every comparison fills in.
EXPECTED_RECORDS = (
    (DATA / "records.jsonl").read_text(encoding="utf-8").replace("<root>", str(ROOT))
)
EXPECTED_COUNTS = (DATA / "counts.json").read_text(encoding="utf-8")
EXPECTED_LINES = EXPECTED_RECORDS.splitlines(keepends=True)
EXPECTED_RUN = Counts.model_validate_json(EXPECTED_COUNTS).run

# A copy of session one that shares its first turn and then diverges: another reply, then a positive turn.
DIVERGENT = ONE.splitlines(keepends=True)[0] + b"".join(
    json.dumps(record).encode() + b"\n"
    for record in (
        {
            "type": "assistant",
            "sessionId": SESSION_ONE,
            "uuid": "0a0a0011-0000-4000-8000-000000000000",
            "timestamp": "2026-01-03T09:00:06.000Z",
            "message": {
                "id": "msg_a9",
                "role": "assistant",
                "model": "example-model",
                "content": [{"type": "text", "text": "Different."}],
            },
        },
        {
            "type": "user",
            "sessionId": SESSION_ONE,
            "uuid": "0a0a0012-0000-4000-8000-000000000000",
            "timestamp": "2026-01-03T09:01:00.000Z",
            "message": {"role": "user", "content": "Fine. [pushback]"},
        },
    )
)


class FakeClock:
    """A clock the tests drive: a reading moves it on by TICK and a sleep by its length, so no test waits and every wall time is pinned. The sessions in flight read it from their own threads, so each move is under a lock."""

    def __init__(self) -> None:
        self.time = 0.0
        self.waits: list[float] = []
        self.lock = threading.Lock()

    def now(self) -> float:
        """The time, moved on by TICK for the next reading."""

        with self.lock:
            now = self.time
            self.time += TICK
            return now

    def sleep(self, seconds: float, stop: threading.Event) -> None:
        """Keep the wait and move the time on by it, unless the run is stopped."""

        if stop.is_set():
            return

        with self.lock:
            self.waits.append(seconds)
            self.time += seconds

    def clock(self) -> Clock:
        """This clock as the run takes it."""

        return Clock(now=self.now, sleep=self.sleep)


class StillClock:
    """A clock the tests drive that no reading moves: time passes in its sleeps alone, so two holds read within one window end at one instant."""

    def __init__(self) -> None:
        self.time = 0.0
        self.waits: list[float] = []
        self.lock = threading.Lock()

    def now(self) -> float:
        """The time, which no reading moves."""

        return self.time

    def sleep(self, seconds: float, stop: threading.Event) -> None:
        """Keep the wait and move the time on by it, unless the run is stopped."""

        if stop.is_set():
            return

        with self.lock:
            self.waits.append(seconds)
            self.time += seconds

    def clock(self) -> Clock:
        """This clock as the run takes it."""

        return Clock(now=self.now, sleep=self.sleep)


class PausingClock:
    """A clock the tests drive whose sleeps hold for a real moment before the time moves on.

    The time moves to the sleep's end, measured from the sleeper's last reading, so a hold another
    session reads meanwhile finds the pause in effect, as on the real clock, and two sleepers of
    one pause end at one instant.
    """

    def __init__(self) -> None:
        self.time = 0.0
        self.waits: list[float] = []
        self.lock = threading.Lock()
        self.local = threading.local()

    def now(self) -> float:
        """The time, which no reading moves, kept as the thread's last reading."""

        with self.lock:
            self.local.last = self.time
            return self.time

    def sleep(self, seconds: float, stop: threading.Event) -> None:
        """Keep the wait, hold for the moment unless the run is stopped, then move the time to the sleep's end."""

        if stop.is_set():
            return

        with self.lock:
            self.waits.append(seconds)
            end = getattr(self.local, "last", self.time) + seconds

        stop.wait(MOMENT)
        with self.lock:
            self.time = max(self.time, end)

    def clock(self) -> Clock:
        """This clock as the run takes it."""

        return Clock(now=self.now, sleep=self.sleep)


class InterruptingClock(StillClock):
    """A still clock whose first sleep interrupts the run, as the user's Ctrl-C would during a pause, and holds until the stop lands, so the pause ends with the interrupt.

    A terminal delivers the interrupt to the whole process group, so when `worker` names a file of
    worker pids the worker whose pid comes last is signalled too. A later sleep, the run already
    stopping, returns at once and counts for nothing.
    """

    def __init__(self, worker: Path | None = None) -> None:
        super().__init__()
        self.worker = worker

    def sleep(self, seconds: float, stop: threading.Event) -> None:
        """Keep the wait, send the process and the worker their interrupt, and hold until the stop is set."""

        if stop.is_set():
            return

        with self.lock:
            self.waits.append(seconds)

        if self.worker is not None:
            os.kill(int(self.worker.read_text().split()[-1]), signal.SIGINT)
        os.kill(os.getpid(), signal.SIGINT)
        stop.wait(5)


def options(
    out: Path,
    *,
    paths: tuple[Path, ...] = (LOGS,),
    views: Views = "both",
    threshold: float = 0.5,
    limit: int | None = None,
    clock: FakeClock | StillClock | PausingClock | Clock | None = None,
    workers: Workers = WORKERS,
    tokenizer: Tokenizer = WORDS,
) -> Options:
    """One run's options over the hand-written logs, every worker but sessions a stand-in, under RETRY, one session at a time with a cap of three, each worker's requests one at a time, and a clock of the test's or a fresh one."""

    if clock is None:
        clock = FakeClock()
    ticking = clock if isinstance(clock, Clock) else clock.clock()

    return Options(
        paths=paths,
        out=out,
        known=KNOWN,
        model="stand-in-model",
        threshold=threshold,
        limit=limit,
        views=views,
        parallel=1,
        parallel_cap=3,
        classify_window=1,
        render_window=1,
        retry=RETRY,
        clock=ticking,
        workers=workers,
        tokenizer=tokenizer,
    )


def run_under(parallel: int, parallel_cap: int, **changes: object) -> Run:
    """The expected run's record under another ramp, and any other field changed."""

    return EXPECTED_RUN.model_copy(
        update={"parallel": parallel, "parallel_cap": parallel_cap, **changes}
    )


def by_session(lines: Sequence[str]) -> dict[str, list[str]]:
    """The record lines per session id, in file order."""

    grouped: dict[str, list[str]] = {}
    for line in lines:
        grouped.setdefault(json.loads(line)["session_id"], []).append(line)

    return grouped


def renders(out: Path) -> list[str]:
    """The folder names under renders/, sorted."""

    return sorted(path.name for path in (out / "renders").iterdir())


def marked(marker: str, tmp_path: Path, after: bytes = b'"Thanks.') -> Path:
    """A copy of the first log with `marker` written after the text `after`, the "Thanks." turn's by default, under tmp_path."""

    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir(exist_ok=True)
    log.write_bytes(ONE.replace(after, after + b" " + marker.encode()))
    return log


def long_session(
    turns: int,
    tmp_path: Path,
    marker: str = "[slow]",
    asked: dict[int, str] | None = None,
) -> Path:
    """A log of one session with `turns` human turns, each answered by a reply of its own carrying `marker`, a human turn carrying a marker of its own where `asked` names it by number, under tmp_path."""

    records = []
    for index in range(turns):
        number = 2 * index + 1
        question = f"Question {index + 1}."
        if asked is not None and index + 1 in asked:
            question = f"{question} {asked[index + 1]}"

        records.append(
            {
                "type": "user",
                "sessionId": SESSION_LONG,
                "uuid": f"0b0b{number:04x}-0000-4000-8000-000000000000",
                "timestamp": f"2026-01-04T09:{index:02d}:00.000Z",
                "isSidechain": False,
                "message": {"role": "user", "content": question},
            }
        )
        records.append(
            {
                "type": "assistant",
                "sessionId": SESSION_LONG,
                "uuid": f"0b0b{number + 1:04x}-0000-4000-8000-000000000000",
                "timestamp": f"2026-01-04T09:{index:02d}:05.000Z",
                "isSidechain": False,
                "message": {
                    "id": f"msg_long_{index + 1}",
                    "role": "assistant",
                    "model": "example-model",
                    "content": [
                        {"type": "text", "text": f"Answer {index + 1}. {marker}"}
                    ],
                },
            }
        )

    log = tmp_path / "logs" / "long.jsonl"
    log.parent.mkdir(exist_ok=True)
    log.write_text("".join(json.dumps(record) + "\n" for record in records))
    return log


def peaks(counts_folder: Path) -> list[int]:
    """The most requests the classify stand-in had in flight at once, one figure per run of it."""

    return [int(line) for line in (counts_folder / "peak").read_text().split()]


def lost(
    session_id: str, path: Path, turn_index: int, uuid: str, attempts: int
) -> dict[str, object]:
    """The fields of a lost turn but its failures, for a FailedTurn literal."""

    return {
        "session_id": session_id,
        "path": str(path),
        "turn_index": turn_index,
        "uuid": uuid,
        "attempts": attempts,
    }


def records_text(out: Path) -> str:
    """records.jsonl as written, empty when the run wrote none."""

    path = out / "records.jsonl"
    if not path.exists():
        return ""

    return path.read_text(encoding="utf-8")


def copy_name(content: bytes) -> str:
    """The name a copy of these bytes of session one takes under sessions/."""

    return f"{SESSION_ONE}-{sha256(content).hexdigest()[:8]}.jsonl"


def copies(out: Path) -> list[str]:
    """The names under sessions/, sorted, or none when the folder is not there."""

    folder = out / "sessions"
    if not folder.exists():
        return []

    return sorted(path.name for path in folder.iterdir())


def records_of(out: Path) -> list[AuditRecord]:
    """records.jsonl as written, parsed."""

    return [
        AuditRecord.model_validate_json(line) for line in records_text(out).splitlines()
    ]


def no_encoding(text: str) -> int:
    """A count whose encoding never loads."""

    raise RuntimeError(f"no encoding to count {len(text)} characters with")


def a_turn(index: int, replies: list[str]) -> Turn:
    """A turn of one hand-built session, with or without replies of its own."""

    return Turn(
        session_id="s",
        path="s.jsonl",
        turn_index=index,
        uuid=f"u{index}",
        timestamp="t",
        text="hi",
        assistant_texts=replies,
        reader_rule=READER_RULE,
    )

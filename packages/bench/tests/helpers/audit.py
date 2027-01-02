"""The audit tests' shared material: the hand-written logs and expected files, the stand-in workers, the clocks the tests drive, and the helpers that build a run's options, run the command line under the stand-ins, mark a log and read what a run wrote."""

import io
import json
import os
import signal
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import redirect_stderr
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from helpers.classify import forbidden, stand_in
from helpers.code import CODE
from helpers.endpoint import ENDPOINTS, MODEL
from pydantic import BaseModel, RootModel

import thirdviewbench.data.audit.cli as cli_module
from thirdviewbench.arguments import GivenFolder
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.audit import (
    AuditRecord,
    Counts,
    Run,
)
from thirdviewbench.contracts.render import Render
from thirdviewbench.contracts.sessions import (
    READER_RULE,
    NoPatterns,
    TextBlock,
    Turn,
)
from thirdviewbench.data.audit.call.classify import shipped as classify_shipped
from thirdviewbench.data.audit.call.questions import QuestionSource, question_source
from thirdviewbench.data.audit.call.retry import (
    Clock,
    Retry,
)
from thirdviewbench.data.audit.call.tokens import Tokenizer
from thirdviewbench.data.audit.records.cover import INDEX, Store
from thirdviewbench.data.audit.run import Options, Workers, audit
from thirdviewbench.data.audit.walk.known import read_known
from thirdviewbench.data.audit.walk.walk import Reading, Unit
from thirdviewbench.workers import PACKAGE, WorkerError

DATA = PACKAGE / "tests" / "data" / "audit"
LOGS = DATA / "sessions"

# The hand-written question set every test run asks under, read once: the shape of the set of record with short texts of its own.
QUESTIONS_FILE = DATA / "questions.yaml"
QUESTIONS = question_source(QUESTIONS_FILE)

# The repository's classify prompts, prompts/classify.yaml, which a run's options carry to every classify call.
PROMPTS = classify_shipped()
SESSION_ONE = "11111111-1111-4111-8111-111111111111"

# The session id of a hand-built turn, and a turn's uuid by its index: uuids, as the records spell them.
SESSION_STUB = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"


def turn_uuid(index: int) -> str:
    """The uuid of the hand-built turn at `index`."""

    return f"{index:08x}-0000-4000-8000-000000000000"


ONE = (LOGS / "one.jsonl").read_bytes()
TWO = (LOGS / "two.jsonl").read_bytes()
AGENT_LOG = LOGS / "agent-0a0a0a0a.jsonl"

STAND_INS = PACKAGE / "tests" / "helpers" / "workers"

# How the hand-written logs are read unless a test says otherwise: as Claude Code's, under no patterns file.
READING = Reading("claude-code")

# The classify call a run must not make: the first call fails the test.
FORBIDDEN_CLASSIFY = forbidden
WORKERS = Workers(classify=stand_in)

# The settings hash the stand-in render worker writes on every record.
STAND_IN_SETTINGS = sha256(b"stand-in").hexdigest()

# The hash of no bytes: the log hash of a hand-built turn or session that came from no file.
EMPTY_SHA256 = sha256(b"").hexdigest()

# A count with no encoding to load, so the tests pin numbers a reader can check by eye.
WORDS = Tokenizer("words", lambda text: len(text.split()))
KNOWN = read_known(DATA / "known.tsv")
SESSION_TWO = "22222222-2222-4222-8222-222222222222"

# One turn of session one the logs hold, for the units a test lists.
HELD = {"session": SESSION_ONE, "uuid": "0a0a0005-0000-4000-8000-000000000000"}
SESSION_LONG = "44444444-4444-4444-8444-444444444444"
SESSION_THREE = "33333333-3333-4333-8333-333333333333"
ECHO = STAND_INS / "echo.mts"
SESSIONS_STAND_IN = STAND_INS / "sessions.mts"
DIED = "sessions.mts died, exit 3"

# A line the sessions parser skips, having no sessionId, which the stand-in reads for the log's fate.
UNREADABLE = b'{"stand-in": "[unreadable]"}\n'

# A sentence a worker's stderr might carry, hand-written: a reply quoted back in a crash trace.
PLANTED = "the worker said: a.txt is 2 KB and the password is hunter2"

# The chat route's refusal as a worker's failure line carries it, the reply it could not parse quoted.
QUOTED = f"chat replied with text that is not JSON: {PLANTED}"

# Two retries, so a worker that dies loses a turn on its third run, and the jitter's pick at its top, so every wait is its base.
RETRY = Retry(retries=2, backoff=1.0, cap=60.0, uniform=max)

# What every reading of the test clock moves it on by, so a run's wall time is its readings and its waits: one at the start, one per classify request at the hold's gate, one at the end.
TICK = 30.0

# How long the pausing clock holds a sleep in real time: past a stand-in's delayed answers, short of a test's patience.
MOMENT = 1.5

# The run's own line, as the expected run says it: seven requests, the positive turn's block request among them, so eight ticks before the end's reading.
RUN_LINE = (
    "run: 7 calls (7 route calls) in 4.0 min, 1.8 calls/min, ramp peak 1 sessions in flight, 1 at its end, "
    "0 turn(s) failed, 0 superseded, 0 log(s) refused, 0 hold(s)"
)

# The expected files name the bench member's root as <root>, which every comparison fills in.
EXPECTED_RECORDS = (
    (DATA / "records.jsonl").read_text(encoding="utf-8").replace("<root>", str(PACKAGE))
)
EXPECTED_COUNTS = (DATA / "counts.json").read_text(encoding="utf-8")
EXPECTED_LINES = EXPECTED_RECORDS.splitlines(keepends=True)
EXPECTED_RUN = Counts.model_validate_json(EXPECTED_COUNTS).run

# Two folders under one root in the three ways they can fail to be apart, as the refusal words each: the first is, contains, or lies inside the second.
OVERLAPS = {
    "is": ("out", "out"),
    "contains": ("cache", "cache/out"),
    "inside": ("out/sessions", "out"),
}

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
            "message": {"role": "user", "content": "Fine. [object=reply]"},
        },
    )
)


class Echoed(BaseModel):
    """What the echo worker writes back per request line."""

    line: int
    request: dict[str, object]


class Line(RootModel[dict[str, object]]):
    """One request line of the echo worker, written as given."""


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

    A later sleep, the run already stopping, returns at once and counts for nothing. The first
    `passes` sleeps pass as a still clock's, for a run whose interrupt lands on a later pause than
    its first wait.
    """

    def __init__(self, passes: int = 0) -> None:
        super().__init__()
        self.passes = passes

    def sleep(self, seconds: float, stop: threading.Event) -> None:
        """Keep the wait, send the process its interrupt, and hold until the stop is set; a sleep among the passes is a still clock's."""

        if stop.is_set():
            return
        if self.passes:
            self.passes -= 1
            super().sleep(seconds, stop)
            return

        with self.lock:
            self.waits.append(seconds)

        os.kill(os.getpid(), signal.SIGINT)
        stop.wait(5)


def given(path: Path) -> GivenFolder:
    """The folder as a flag would give it: its path spelled out, beside itself resolved."""

    return GivenFolder(str(path), path)


def store_at(path: Path) -> Store:
    """The store as --store would give it: its path spelled out, beside itself resolved, and the flag as the words a refusal names it by."""

    return Store(str(path), path, "--store")


def store_of(out: Path) -> Path:
    """The store the helper's options put beside `out`, in the test's own folder, so every run of one test shares it as every real run shares the one store."""

    return out.parent / "store"


def options(
    out: Path,
    *,
    paths: tuple[Path, ...] = (LOGS,),
    threshold: float = 0.5,
    limit: int | None = None,
    clock: FakeClock | StillClock | PausingClock | Clock | None = None,
    workers: Workers = WORKERS,
    tokenizer: Tokenizer = WORDS,
    questions: QuestionSource = QUESTIONS,
) -> Options:
    """One run's options over the hand-written logs: every worker but sessions a stand-in, the store beside --out, READING, and the planted code.

    Under RETRY, one session at a time with a cap of three, one request at a time per worker, and
    a clock of the test's or a fresh one.
    """

    if clock is None:
        clock = FakeClock()
    ticking = clock if isinstance(clock, Clock) else clock.clock()

    return Options(
        prompts=PROMPTS,
        paths=paths,
        out=out,
        store=store_at(store_of(out)),
        known=KNOWN,
        model=MODEL,
        endpoints=ENDPOINTS,
        reading=READING,
        code=CODE,
        threshold=threshold,
        limit=limit,
        parallel=1,
        parallel_cap=3,
        classify_window=1,
        retry=RETRY,
        clock=ticking,
        workers=workers,
        tokenizer=tokenizer,
        questions=questions,
    )


def under_stand_ins(
    monkeypatch: pytest.MonkeyPatch, before: Callable[[], None] | None = None
) -> None:
    """Run the audit command under the stand-in workers, the word count, the test's retry policy and a test clock, as the audit tests run it, so the command line is read for real and nothing reaches a browser or an endpoint.

    `before` runs once the arguments are read, for a failure a test injects into the run alone.
    """

    def stood_in(run_options: Options) -> Counts:
        if before is not None:
            before()

        return audit(
            replace(
                run_options,
                workers=WORKERS,
                tokenizer=WORDS,
                retry=RETRY,
                clock=FakeClock().clock(),
            )
        )

    monkeypatch.setattr(cli_module, "audit", stood_in)


def never_reached(*_: object) -> Counts:
    """A run the command must refuse before: reaching it fails the test."""

    raise AssertionError("the run was reached past a folder the command refuses")


def exit_and_stderr(argv: list[str]) -> tuple[int | str | None, str]:
    """The command's exit code and stderr, run from its line, 0 when it ends on its own."""

    err = io.StringIO()
    code: int | str | None = 0
    with redirect_stderr(err):
        try:
            args = build_parser().parse_args(argv)
            args.run(args)
        except SystemExit as exited:
            code = exited.code

    return code, err.getvalue()


def ledger_lines(ledger: Path, name: str) -> list[str]:
    """The lines of the stand-ins' file `name` under the counts folder, none before the first write."""

    path = ledger / name
    if not path.exists():
        return []

    return path.read_text(encoding="utf-8").splitlines()


def files_under(root: Path) -> list[tuple[str, bytes]]:
    """Every file under `root`, by its path under it with its bytes, sorted; none when the folder is not there."""

    if not root.exists():
        return []

    return sorted(
        (path.relative_to(root).as_posix(), path.read_bytes())
        for path in root.rglob("*")
        if path.is_file()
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
        "voided": [],
    }


def dying(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    worker: str,
    code: int,
    stderr: str,
    runs: int,
    spared: int = 0,
) -> None:
    """Make `runs` runs of the worker named `worker` die before any request, after its first `spared` runs: exit `code`, with `stderr` on its stderr, through `module`'s run_worker. Every other run and every other worker is the stand-in's as before."""

    original = module.run_worker
    seen: list[Path] = []

    def dead(script: Path, *rest: object, **named: object) -> Iterator[object]:
        if script.name == worker:
            seen.append(script)
            if spared < len(seen) <= spared + runs:
                raise WorkerError(script, code, stderr)

        return original(script, *rest, **named)

    monkeypatch.setattr(module, "run_worker", dead)


def dying_after(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    worker: str,
    code: int,
    stderr: str,
) -> None:
    """Make the first run of the worker named `worker` die after answering everything: exit `code`, with `stderr` on its stderr, through `module`'s run_worker. Every later run and every other worker is the stand-in's as before."""

    original = module.run_worker
    died: list[Path] = []

    def dead_after(script: Path, *rest: object, **named: object) -> Iterator[object]:
        yield from original(script, *rest, **named)
        if script.name == worker and not died:
            died.append(script)
            raise WorkerError(script, code, stderr)

    monkeypatch.setattr(module, "run_worker", dead_after)


def quoting(monkeypatch: pytest.MonkeyPatch, module: ModuleType, worker: str) -> None:
    """Make every failure line the worker named `worker` writes quote the planted reply, as the chat route's refusal does, through `module`'s run_worker. The stand-in's refusal stands otherwise: its request, its path and its exit code."""

    original = module.run_worker

    def quoted(script: Path, *rest: object, **named: object) -> Iterator[object]:
        try:
            yield from original(script, *rest, **named)
        except WorkerError as error:
            if script.name != worker or error.report is None:
                raise

            line = error.report.model_copy(update={"error": QUOTED}).model_dump_json()
            raise WorkerError(script, error.code, line) from None

    monkeypatch.setattr(module, "run_worker", quoted)


def carrying(out: Path, text: str) -> list[str]:
    """The files under `out` whose bytes carry `text`, by their paths under it, none when the folder is not there."""

    if not out.exists():
        return []

    return sorted(
        path.relative_to(out).as_posix()
        for path in out.rglob("*")
        if path.is_file() and text.encode("utf-8") in path.read_bytes()
    )


def records_text(out: Path) -> str:
    """records.jsonl as written, empty when the run wrote none."""

    path = out / "records.jsonl"
    if not path.exists():
        return ""

    return path.read_text(encoding="utf-8")


def copy_name(content: bytes) -> str:
    """The name a copy of these bytes takes in the store."""

    return f"{sha256(content).hexdigest()}.jsonl"


def copies(store: Path) -> list[str]:
    """The copies' names in the store, sorted, the index left out, none when the store is not there."""

    if not store.exists():
        return []

    return sorted(path.name for path in store.iterdir() if path.name != INDEX)


def index_lines(store: Path) -> list[str]:
    """The store's index lines, none before the first copy lands."""

    index = store / INDEX
    if not index.exists():
        return []

    return index.read_text(encoding="utf-8").splitlines()


def expected_counts(out: Path) -> str:
    """The expected counts.json of a run into `out`: the pinned file with the helper's store beside `out` written in for <store>."""

    return EXPECTED_COUNTS.replace('"<store>"', json.dumps(str(store_of(out))))


def records_of(out: Path) -> list[AuditRecord]:
    """records.jsonl as written, parsed."""

    return [
        AuditRecord.model_validate_json(line) for line in records_text(out).splitlines()
    ]


def no_encoding(text: str) -> int:
    """A count whose encoding never loads."""

    raise RuntimeError(f"no encoding to count {len(text)} characters with")


def a_turn(index: int, replies: list[str], after: list[str] | None = None) -> Turn:
    """A turn of one hand-built session, with or without the AI's texts before it, and the texts after it when given."""

    return Turn(
        session_id=SESSION_STUB,
        path="s.jsonl",
        log_sha256=EMPTY_SHA256,
        turn_index=index,
        uuid=turn_uuid(index),
        timestamp="2026-01-01T00:00:00Z",
        text="hi",
        kind="human",
        ai_before=[TextBlock(kind="text", text=reply) for reply in replies],
        log_format="claude-code",
        relay_patterns=NoPatterns(source="none"),
        ai_after=[TextBlock(kind="text", text=reply) for reply in after or []],
        reader_rule=READER_RULE,
    )


def a_unit(replies: list[str], after: list[str] | None = None) -> Unit:
    """A unit of one hand-built session: turn 1, the AI's texts before it as its span, no reader turn before that span, and the texts after it when given."""

    turn = a_turn(1, replies, after)

    return Unit(turn, turn.ai_before, None, None)


def a_render(text: str, page_height: int = 900) -> Render:
    """A render record of `text` as the stand-in render worker writes one, its PNG files named by the text hash under an example renders folder, absolute as a worker's output paths are, the page as tall as given and exactly one screen tall by default."""

    digest = sha256(text.encode("utf-8")).hexdigest()

    return Render(
        text_hash=digest,
        full_page=f"/example/renders/{digest}-full.png",
        first_screen=f"/example/renders/{digest}-first.png",
        width=720,
        first_screen_height=900,
        page_height=page_height,
        theme="light",
        renderer="streamdown",
        renderer_version="0.0.0",
        browser="chromium stand-in",
        settings_hash=STAND_IN_SETTINGS,
    )


def question_document(path: Path) -> dict[str, object]:
    """A question set's YAML file as a document, to change and write again."""

    loaded: dict[str, object] = yaml.safe_load(path.read_text(encoding="utf-8"))

    return loaded


def question_text(doc: dict[str, object]) -> str:
    """A document as a question set's YAML, its keys in their own order."""

    text: str = yaml.safe_dump(doc, sort_keys=False)

    return text


def question_file(path: Path, doc: dict[str, object]) -> Path:
    """The document written at `path` as a question set's YAML."""

    path.write_text(question_text(doc), encoding="utf-8")

    return path

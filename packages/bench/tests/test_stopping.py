"""The stop convention: SIGINT and SIGTERM end every command on one stderr line, "<command>: interrupted", and the shell's exit for the signal, 130 or 143, never a traceback; the first SIGINT drains a run's units in flight and a second ends it at once.

The mechanism's pins send this process the signal inside each context manager. The commands' pins
send a real signal, by pid, to a child running the command through main() over hand-written data,
the suite's stand-ins where a call is made, and read the exit code, the stderr and the files the
command left.
"""

import argparse
import ast
import asyncio
import contextlib
import fcntl
import gc
import json
import os
import pty
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import AsyncGenerator, Callable, Generator, Iterable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
from helpers.audit import QUESTIONS_FILE, SESSIONS_STAND_IN, long_session
from helpers.audit import options as audit_options
from helpers.audit import records_of as audit_records_of
from helpers.command_child import DUMP_SIGNAL
from helpers.continue_prompts import prompts_text
from helpers.contracts import TIER_FILE as TIER_DOCUMENT
from helpers.endpoint import ENDPOINT_ARGV, GROUP, KEY_VARIABLE, MODEL, OTHER_ARGV
from helpers.replay import RULES_PROFILE, Answer, run_tier, serving
from helpers.root_build import FIRST, RECORDS, files_of, row_for
from helpers.root_build import write as build_write
from helpers.root_draft import (
    LOG_A,
    LOG_B,
    MODELS_ARGV,
    SESSION_B,
    UPSTREAM_A,
    query_request,
    records_of,
    scripted,
)
from helpers.sources_dir import committed, written_dir

from thirdviewbench import cli
from thirdviewbench.contracts.audit import Counts
from thirdviewbench.contracts.sessions import SessionsRecord, SessionsRequest
from thirdviewbench.contracts.store import (
    EMBEDDINGS_FILE,
    SESSIONS_FILE,
    TIER_FILE,
    EmbeddingRow,
    TierFile,
)
from thirdviewbench.data.audit import run as audit_run
from thirdviewbench.data.audit.call.chat import in_windows
from thirdviewbench.data.audit.call.parallel import Ramp, in_flight
from thirdviewbench.data.build.draft import cli as draft_cli
from thirdviewbench.data.build.draft.records import Report
from thirdviewbench.data.build.draft.writer import report_path
from thirdviewbench.data.build.folder.documents import yaml_bytes
from thirdviewbench.data.store import EMBEDDINGS_TABLE, SESSIONS_TABLE, write_rows
from thirdviewbench.stopping import (
    STOP_SIGNALS,
    StoppedError,
    draining,
    run_stoppable,
    stopping_on_signal,
)
from thirdviewbench.workers import PACKAGE, WorkerError, ending, run_worker

# Where the child's helper module runs from, so the helpers import as the suite imports them.
TESTS = PACKAGE / "tests"

# How long a child gets to reach its hold and to end after the signal: far above the seconds either takes.
WAIT_SECONDS = 60.0

# How long a child still running at its bound gets to write every thread's stack on DUMP_SIGNAL, before the kill.
DUMP_SECONDS = 5.0

# The bound the dump's own pin gives its sleeping child: past the instant its mark is written, short of the suite's patience.
SHORT_BOUND = 0.5

# How long a child a command ended may stay in /proc before it counts as left behind: the kernel's reap of an orphan, after the command's own exit, takes milliseconds.
REAP_SECONDS = 1.0

# How often a mark or an end is looked for.
POLL_SECONDS = 0.005

# The moment the main thread gets after a signal left the pending set to run its Python handler, before a second signal goes.
HANDLER_SECONDS = 0.1

# The gap between two signals to this process, well past the handler's run.
SECOND_SIGNAL_GAP = 0.2

# The two stop signals and the shell's exit for each.
STOP_EXITS = [(signal.SIGINT, 130), (signal.SIGTERM, 143)]
STOP_IDS = ["interrupt", "terminate"]

# The turn of root embed's held session: the embed stand-in marks its arrival and waits for a release.
HELD_TEXT = "Held. [mark arrived] [after go]"

# Where a stop's raise lands on a loop's own stack, each by construction: from a callback the loop runs, or inside a task the main task has not awaited.
LANDINGS = ["callback", "task"]


@contextmanager
def running(
    stand_ins: str, argv: list[str], env: dict[str, str] | None = None
) -> Generator[subprocess.Popen[str]]:
    """The command through main() in a child, under the named stand-ins and the environment's variables with `env` laid over them, killed on the way out when it still runs."""

    process = subprocess.Popen(
        [sys.executable, "-m", "helpers.command_child", stand_ins, "--", *argv],
        cwd=TESTS,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, **(env or {})},
    )
    try:
        yield process
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


# A launcher for the child at a terminal: the session leader (start_new_session) takes the pseudo-terminal on its stdin as its controlling terminal, then becomes the command.
OWNING_THE_TERMINAL = (
    "import fcntl, os, sys, termios\n"
    "fcntl.ioctl(0, termios.TIOCSCTTY, 0)\n"
    "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
)


@contextmanager
def at_a_terminal(
    stand_ins: str, argv: list[str], env: dict[str, str] | None = None
) -> Generator[tuple[subprocess.Popen[str], int]]:
    """The command through main() in a child that leads a session whose controlling terminal is a fresh pseudo-terminal, so a 0x03 written to the terminal's master is the user's Ctrl+C.

    The line discipline sends SIGINT to the terminal's foreground group, the child's. Yields the
    child and the master's descriptor, killed and closed on the way out.
    """

    master, slave = pty.openpty()
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            OWNING_THE_TERMINAL,
            "-m",
            "helpers.command_child",
            stand_ins,
            "--",
            *argv,
        ],
        cwd=TESTS,
        stdin=slave,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, **(env or {})},
        start_new_session=True,
    )
    os.close(slave)
    try:
        yield process, master
    finally:
        os.close(master)
        if process.poll() is None:
            process.kill()
            process.wait()


def stopped_at(
    child: subprocess.Popen[str], master: int, signum: signal.Signals
) -> None:
    """The user's stop at the terminal: Ctrl+C through the line discipline for SIGINT, a kill for SIGTERM, which no key sends."""

    if signum == signal.SIGINT:
        os.write(master, b"\x03")
    else:
        child.send_signal(signum)


def marked_pid(mark: Path, was: int | None = None) -> int:
    """The pid a worker other than `was` wrote to the mark, within the bound: the worker's own word that it reached its hold, taken once whole (a shell stand-in ends its pid with a newline), never the file a write has opened and not yet filled."""

    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        found = mark.read_text(encoding="utf-8").strip() if mark.exists() else ""
        if found.isdigit() and int(found) != was:
            return int(found)
        assert time.monotonic() < deadline, f"no whole mark within {WAIT_SECONDS} s"
        time.sleep(POLL_SECONDS)


def terminated_pid(counts: Path, worker: str) -> int | None:
    """The pid the worker's SIGTERM mark holds, None with no mark: the worker the command ended, told from one that died otherwise and from any other worker."""

    mark = counts / f"{worker}-terminated"

    return int(mark.read_text(encoding="utf-8")) if mark.exists() else None


def awaited(mark: Path) -> None:
    """Wait for the mark a child writes when it reaches its hold, within the bound."""

    deadline = time.monotonic() + WAIT_SECONDS
    while not mark.exists():
        assert time.monotonic() < deadline, f"no mark within {WAIT_SECONDS} s"
        time.sleep(POLL_SECONDS)


def ended(
    process: subprocess.Popen[str], *, within: float = WAIT_SECONDS
) -> tuple[int, str, str]:
    """The child's exit code, stdout and stderr once it ended, within the bound.

    A child still running at the bound is sent DUMP_SIGNAL, on which the launcher writes every
    thread's stack to its stderr, given DUMP_SECONDS for it, then killed, and the test fails on
    the stacks and the stderr so far, so a hang names the frame the child stood in: a dump with
    no Python frame of its own means the child hung past the interpreter's run, and a child that
    died of the signal means faulthandler was already finalized.
    """

    try:
        out, err = process.communicate(timeout=within)
    except subprocess.TimeoutExpired:
        process.send_signal(DUMP_SIGNAL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.communicate(timeout=DUMP_SECONDS)
        process.kill()
        out, err = process.communicate()
        pytest.fail(
            f"the child did not end within {within} s; exit {process.returncode} after "
            f"{DUMP_SIGNAL.name} and the kill; its stderr, the stacks on the signal last:\n{err}"
        )

    return process.returncode, out, err


def pending_signals(pid: int) -> int:
    """The signals pending for the process or any thread of it, as one mask, read from /proc; a thread gone between the listing and the read counts for nothing."""

    mask = 0
    for task in Path(f"/proc/{pid}/task").iterdir():
        try:
            lines = (task / "status").read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            continue
        for line in lines:
            if line.startswith(("SigPnd:", "ShdPnd:")):
                mask |= int(line.split()[1], 16)

    return mask


def delivered(pid: int, signum: signal.Signals) -> None:
    """Wait until the signal is pending on no thread of the child, the kernel's word that a thread took it, then a moment for the Python handler, which the main thread runs before its next line.

    A second standard signal sent while the first is still pending folds into it, so the second
    goes only after this.
    """

    bit = 1 << (signum - 1)
    deadline = time.monotonic() + WAIT_SECONDS
    while pending_signals(pid) & bit:
        assert time.monotonic() < deadline, (
            f"the signal stayed pending {WAIT_SECONDS} s"
        )
        time.sleep(POLL_SECONDS)

    time.sleep(HANDLER_SECONDS)


def traffic_of(counts: Path) -> list[str]:
    """The stand-ins' traffic events, in order."""

    lines = (counts / "traffic.jsonl").read_text(encoding="utf-8").splitlines()

    return [json.loads(line)["event"] for line in lines]


def waiting_registry(root: Path, mark: Path, go: Path) -> Path:
    """A sources directory whose registry writes `mark` at its import and waits for `go` before it binds its names, committed, so a command loading it holds there."""

    folder = written_dir(root)
    registry = folder / "registry.py"
    wait = (
        "import os\n"
        "import time\n\n"
        f'open({str(mark)!r}, "w").close()\n'
        f"while not os.path.exists({str(go)!r}):\n"
        "    time.sleep(0.01)\n\n"
    )
    text = registry.read_text(encoding="utf-8")
    registry.write_text(text.replace("NAME = ", wait + "NAME = ", 1), encoding="utf-8")
    committed(folder, "wait at import")

    return folder


def opened_folder(pid: int, folder: Path) -> bool:
    """Whether the child holds a descriptor on `folder`, read from /proc: the build opens its data folder to lock it, so the descriptor is the child at the lock."""

    for link in Path(f"/proc/{pid}/fd").iterdir():
        try:
            if link.readlink() == folder:
                return True
        except OSError:
            continue

    return False


def children_of(pid: int) -> list[int]:
    """The pids of the process's children, from /proc; none for a process that replaced itself or is gone.

    Read again for a moment while none show, since a shell that forks its command does so right
    after it wrote its mark: the read is the proof of what the stand-in left, the exec form
    leaving nothing to find.
    """

    deadline = time.monotonic() + SECOND_SIGNAL_GAP
    while True:
        try:
            text = Path(f"/proc/{pid}/task/{pid}/children").read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        found = [int(word) for word in text.split()]
        if found or time.monotonic() >= deadline:
            return found
        time.sleep(POLL_SECONDS)


def state_of(pid: int) -> str:
    """The process's state letter from /proc, R, S, Z and the rest, or "gone" once it is reaped."""

    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return "gone"

    return stat.rpartition(")")[2].split()[0]


def survivors(pids: Iterable[int]) -> list[int]:
    """The pids still running once REAP_SECONDS have passed, a zombie counting as gone: a process its parent killed stays in /proc until the parent, or init after the parent's exit, reaps it, which is the kernel's timing and no child left behind."""

    asked = tuple(pids)
    deadline = time.monotonic() + REAP_SECONDS
    while True:
        alive = [pid for pid in asked if state_of(pid) not in ("gone", "Z")]
        if not alive or time.monotonic() >= deadline:
            return alive
        time.sleep(POLL_SECONDS)


def waiting_git(folder: Path, mark: Path) -> Path:
    """A git stand-in under `folder`, first on a PATH, that writes its pid to `mark` whole, renamed into place, and waits a minute, so a command asking git holds there; its folder is returned for the PATH.

    The wait replaces the shell (exec), so the pid the command kills is the waiting process
    itself and it leaves no descendant; the check pin proves it by reading its children.
    """

    folder.mkdir()
    script = folder / "git"
    script.write_text(
        f'#!/bin/sh\necho $$ > "{mark}.part" && mv "{mark}.part" "{mark}"\nexec sleep 60\n',
        encoding="utf-8",
    )
    script.chmod(0o755)

    return folder


def holding_sources_dir(root: Path, mark: Path, go: Path) -> Path:
    """A sources directory whose adapter writes `mark` and waits for `go` before its first row, committed, so a survey over it holds inside its worker pool."""

    folder = written_dir(root)
    adapter = folder / "coding" / "example_dir_set.py"
    wait = (
        f'    open({str(mark)!r}, "w").close()\n'
        f"    while not os.path.exists({str(go)!r}):\n"
        "        time.sleep(0.01)\n"
    )
    text = adapter.read_text(encoding="utf-8")
    text = text.replace("import json\n", "import json\nimport os\nimport time\n", 1)
    text = text.replace("    del boundary\n", "    del boundary\n" + wait, 1)
    adapter.write_text(text, encoding="utf-8")
    committed(folder, "hold in rows_of")

    return folder


@dataclass(frozen=True)
class Named:
    """A session as the flight asks for one: an id and nothing else."""

    id: str


def audit_argv(log: Path, out: Path) -> list[str]:
    """The audit run command line over one log: one session and one request at a time, the stand-in model."""

    return [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(log),
        "--out",
        str(out),
        "--log-format",
        "claude-code",
        "--model",
        str(MODEL),
        *ENDPOINT_ARGV,
        "--parallel",
        "1",
        "--classify-window",
        "1",
    ]


def draft_argv(out: Path) -> list[str]:
    """The root draft command line over the two hand-written logs, named outright: one session and one request at a time, the word count, the stand-in models."""

    return [
        "root",
        "draft",
        str(LOG_A),
        str(LOG_B),
        "--out",
        str(out),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        "--workers",
        "1",
        "--window",
        "1",
        "--tokenizer",
        "words",
        *MODELS_ARGV,
    ]


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=STOP_IDS)
def test_a_stop_signal_raises_at_once_and_the_handlers_found_go_back(
    signum: signal.Signals,
) -> None:
    """Under stopping_on_signal either stop signal must raise StoppedError in the main thread at once, not drained, and leave the handlers as found.

    A run that returns leaves the process as it found it, and no stop signal reaches Python's
    own handling, a traceback for SIGINT and death with no line for SIGTERM.
    """

    found = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}

    with pytest.raises(StoppedError) as stop, stopping_on_signal():
        assert signal.getsignal(signum) is not found[signum]
        os.kill(os.getpid(), signum)
        time.sleep(1)
        pytest.fail("the signal raised nothing")

    assert (stop.value.signum, stop.value.drained) == (signum, False)
    assert {s: signal.getsignal(s) for s in found} == found


def test_the_first_interrupt_drains_and_the_blocks_end_raises_drained() -> None:
    """Under draining the first SIGINT must call the drain and let the block run to its end, which then raises StoppedError drained, so a run hands back every outcome its units answered before the interrupt ends it, and the handler found goes back."""

    seen: list[str] = []
    found = signal.getsignal(signal.SIGINT)

    with (
        pytest.raises(StoppedError) as stop,
        draining(lambda: seen.append("drain"), lambda: seen.append("abandon")),
    ):
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(SECOND_SIGNAL_GAP)
        seen.append("after")

    assert seen == ["drain", "after"]
    assert (stop.value.signum, stop.value.drained) == (signal.SIGINT, True)
    assert signal.getsignal(signal.SIGINT) is found


def test_a_second_interrupt_ends_the_block_at_once() -> None:
    """Under draining a second SIGINT must call the abandon and raise StoppedError at once, not drained, the drain called once: the user who presses twice waits for no call in flight."""

    seen: list[str] = []

    with (
        pytest.raises(StoppedError) as stop,
        draining(lambda: seen.append("drain"), lambda: seen.append("abandon")),
    ):
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(SECOND_SIGNAL_GAP)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(1)
        seen.append("after")

    assert seen == ["drain", "abandon"]
    assert (stop.value.signum, stop.value.drained) == (signal.SIGINT, False)


def test_a_terminate_under_draining_ends_the_block_at_once_with_no_drain() -> None:
    """Under draining SIGTERM must call the abandon and raise StoppedError at once, not drained, with no drain called: a kill's grace period is never spent on the units in flight."""

    seen: list[str] = []

    with (
        pytest.raises(StoppedError) as stop,
        draining(lambda: seen.append("drain"), lambda: seen.append("abandon")),
    ):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(1)
        seen.append("after")

    assert seen == ["abandon"]
    assert (stop.value.signum, stop.value.drained) == (signal.SIGTERM, False)


async def sent(signum: signal.Signals) -> None:
    """The signal sent to this process from inside a task's own frame."""

    os.kill(os.getpid(), signum)


async def held_after(landing: str, signum: signal.Signals) -> None:
    """A wait far past a handler's run, the signal sent to this process at `landing` once the loop runs.

    From a callback the loop runs on its own stack, or inside a task this one does not await,
    gathered after so the test leaves no exception of its own unretrieved.
    """

    loop = asyncio.get_running_loop()
    if landing == "callback":
        loop.call_soon(os.kill, os.getpid(), signum)
        await asyncio.sleep(WAIT_SECONDS)
        return

    sender = loop.create_task(sent(signum))
    try:
        await asyncio.sleep(WAIT_SECONDS)
    finally:
        await asyncio.gather(sender, return_exceptions=True)


def stopped_by(run: Callable[[], object]) -> int | None:
    """The signal's number when `run` ends by a StoppedError, None when it returns; the error goes with this frame, so what its traceback kept alive can be collected."""

    try:
        run()
    except StoppedError as error:
        return error.signum

    return None


@asynccontextmanager
async def closing_after() -> AsyncGenerator[None]:
    """A block whose exit awaits, as the routes' askers and clients do on their way out."""

    try:
        yield
    finally:
        await asyncio.sleep(0)


def asyncio_log(caplog: pytest.LogCaptureFixture) -> list[str]:
    """What asyncio logged, its exception handler's lines included, once the garbage a failed task leaves behind is collected."""

    gc.collect()

    return [
        record.getMessage() for record in caplog.records if record.name == "asyncio"
    ]


@pytest.mark.parametrize("landing", LANDINGS)
@pytest.mark.parametrize("signum", STOP_SIGNALS, ids=STOP_IDS)
def test_a_stop_raised_on_a_loops_own_stack_leaves_the_loop_at_once(
    caplog: pytest.LogCaptureFixture, landing: str, signum: signal.Signals
) -> None:
    """A stop whose raise lands on an asyncio loop's own stack on the main thread must leave the loop as the StoppedError at once, nothing logged.

    The loop re-raises KeyboardInterrupt and SystemExit alone from a callback or a task step,
    and logs any other BaseException as "Exception in callback" while the run goes on, which
    held root embed's call past its pin's bound on CI.
    """

    ran_out = False

    async def held() -> None:
        nonlocal ran_out
        await held_after(landing, signum)
        ran_out = True

    with stopping_on_signal(), asyncio.Runner() as runner:
        seen = stopped_by(lambda: runner.run(held()))

    assert (seen, ran_out, asyncio_log(caplog)) == (signum, False, [])


@pytest.mark.parametrize("signum", STOP_SIGNALS, ids=STOP_IDS)
def test_a_stop_in_a_calls_first_step_ends_the_window_with_the_call_retrieved(
    caplog: pytest.LogCaptureFixture, signum: signal.Signals
) -> None:
    """A stop that lands in a call's first step, before the window's run has awaited the call, must end the window as the StoppedError with the call retrieved, nothing logged.

    The call leaves the window only once its run returned, so the retrieval at the window's
    end reaches a call the stop failed, which the loop would else destroy with its exception
    logged.
    """

    async def handle(request: int, _line: int) -> int:
        os.kill(os.getpid(), signum)
        await asyncio.sleep(WAIT_SECONDS)
        return request

    with stopping_on_signal():
        seen = stopped_by(lambda: list(in_windows([1], handle, 1)))

    assert (seen, asyncio_log(caplog)) == (signum, [])


@pytest.mark.parametrize("signum", STOP_SIGNALS, ids=STOP_IDS)
def test_a_stop_inside_one_of_two_gathered_calls_ends_the_run_with_every_task_retrieved(
    caplog: pytest.LogCaptureFixture, signum: signal.Signals
) -> None:
    """A stop that lands inside one of two calls gathered under a run's main coroutine, the other still pending, must end run_stoppable as the StoppedError with nothing logged.

    The failed call's stop reaches the main coroutine only on the loop's next run, whose step
    would fail it during the close with nothing left to read its exception, so the run cancels
    the tasks left before the loop runs again and reads the main task's exception itself.
    """

    async def held() -> None:
        await asyncio.sleep(WAIT_SECONDS)

    async def stopping() -> None:
        os.kill(os.getpid(), signum)

    async def both() -> list[None]:
        async with closing_after():
            return list(await asyncio.gather(held(), stopping()))

    with stopping_on_signal():
        seen = stopped_by(lambda: run_stoppable(both()))

    assert (seen, asyncio_log(caplog)) == (signum, [])


def test_off_the_main_thread_the_blocks_run_under_the_main_threads_handlers() -> None:
    """Off the main thread both context managers must install nothing and refuse nothing.

    The interpreter runs a handler on the main thread alone and signal.signal refuses any other
    thread, so a flight on a worker thread runs under the command's own handlers.
    """

    found = signal.getsignal(signal.SIGINT)
    seen: list[bool] = []

    def run() -> None:
        with stopping_on_signal(), draining(lambda: None, lambda: None):
            seen.append(signal.getsignal(signal.SIGINT) is found)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(WAIT_SECONDS)

    assert (seen, thread.is_alive()) == ([True], False)


def test_the_stop_signals_are_handled_in_one_module_and_no_code_line_names_keyboard_interrupt() -> (
    None
):
    """Under src/ the signal module is imported by stopping.py alone, and no except or raise line names KeyboardInterrupt: a second handler, or a command's own arm, would be a second convention beside this one. A docstring may name both."""

    modules = sorted((PACKAGE / "src" / "thirdviewbench").rglob("*.py"))
    importing = re.compile(r"^(import signal|from signal import)", re.MULTILINE)
    naming = re.compile(r"^\s*(except|raise)\b.*KeyboardInterrupt", re.MULTILINE)
    texts = {path: path.read_text(encoding="utf-8") for path in modules}

    assert (
        [path.name for path, text in texts.items() if importing.search(text)],
        [path.name for path, text in texts.items() if naming.search(text)],
    ) == (["stopping.py"], [])


def calls_in(function: ast.FunctionDef) -> list[ast.Call]:
    """Every call in the function's body, the nested functions' included."""

    return [node for node in ast.walk(function) if isinstance(node, ast.Call)]


def is_call_of(call: ast.Call, name: str) -> bool:
    """Whether the call is of the dotted name as the tests spell it, `cli.main` or `os.kill`."""

    return ast.unparse(call.func) == name


def stops_at_once(call: ast.Call) -> bool:
    """Whether the call builds a StoppedError without drained=True, or sends this process a signal: a stop main() would end the process on."""

    if is_call_of(call, "StoppedError"):
        return not any(
            keyword.arg == "drained"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
            for keyword in call.keywords
        )

    return is_call_of(call, "os.kill") and ast.unparse(call.args[0]) == "os.getpid()"


def test_mains_at_once_arm_is_reached_in_no_test_process() -> None:
    """Under tests/ every function that calls cli.main() in this process raises its stop drained and sends itself no signal, so a stop at once reaches main() in a child alone.

    The at-once arm ends the process through exit_at_once, which would end the test runner.
    """

    offenders = []
    for path in sorted(TESTS.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef):
                continue
            calls = calls_in(function)
            if any(is_call_of(call, "cli.main") for call in calls):
                offenders.extend(
                    f"{path.name}:{call.lineno}"
                    for call in calls
                    if stops_at_once(call)
                )

    assert offenders == []


def test_a_run_on_a_loop_goes_through_the_conventions_runner() -> None:
    """Under src/ no module calls asyncio.run: a loop under the convention runs through run_stoppable, or a Runner whose window retrieves what a stop leaves, since asyncio.run's own close destroys a task a stop failed with its exception logged."""

    modules = sorted((PACKAGE / "src" / "thirdviewbench").rglob("*.py"))
    calling = re.compile(r"\basyncio\.run\(")

    assert [
        path.name
        for path in modules
        if calling.search(path.read_text(encoding="utf-8"))
    ] == []


def test_a_stop_at_once_while_the_consumer_holds_an_outcome_leaves_the_call_in_flight() -> (
    None
):
    """A second interrupt that lands while the consumer holds an outcome, the flight suspended at its yield, must still end the flight at once, the held call left in flight.

    The handler sets the flight's state, which its cleanup reads whatever exception reaches it.
    Before the amend the cleanup read the exception it caught, and a stop raised in the consumer
    reached it as GeneratorExit through contextlib.closing, so it waited for the held call as a
    drain would. The held call here is released three seconds in, which a cleanup that waits for
    it cannot beat.
    """

    release = threading.Event()

    def work(session: Named, _stop: threading.Event) -> Iterator[str]:
        yield f"{session.id}1"
        release.wait(WAIT_SECONDS)
        yield f"{session.id}2"

    threading.Thread(target=lambda: (time.sleep(3), release.set()), daemon=True).start()
    began = time.monotonic()
    flight = in_flight(
        iter([Named("a")]),
        work,
        lambda _outcome: None,
        Ramp(start=1, floor=1, ceiling=1),
        threading.Event(),
    )

    with pytest.raises(StoppedError) as stop, contextlib.closing(flight):
        for _session, _outcome in flight:
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(SECOND_SIGNAL_GAP)
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(1)
            pytest.fail("the second interrupt raised nothing")

    elapsed = time.monotonic() - began
    release.set()
    assert (stop.value.drained, elapsed < 2.0) == (False, True)


def test_the_walk_thread_ends_before_a_stop_at_once_hands_back_so_the_walk_closes_clean() -> (
    None
):
    """After a stop at once the flight's cleanup must wait for the walk thread, so the consumer's close of the walk behind it finds no thread still running it and the walk's own cleanup runs.

    Before the amend the cleanup left the walk thread inside the walk when the stop landed in
    the flight's own wait, and the draft's contextlib.closing(sessions) met `generator already
    executing`, exit 1. The walk here holds after its first session until the stop, then takes a
    moment to hand out its second; the session's work sends both signals while the consumer waits
    in the flight.
    """

    walk_stop = threading.Event()
    left: list[str] = []

    def walk() -> Iterator[Named]:
        try:
            yield Named("a")
            walk_stop.wait(WAIT_SECONDS)
            time.sleep(0.5)
            yield Named("b")
        finally:
            left.append("closed")

    def work(session: Named, stop: threading.Event) -> Iterator[str]:
        yield f"{session.id}1"
        # The consumer asks the walk for its second session once it has this outcome; the walk thread is inside the walk by the first signal.
        time.sleep(SECOND_SIGNAL_GAP)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(SECOND_SIGNAL_GAP)
        os.kill(os.getpid(), signal.SIGINT)
        stop.wait(WAIT_SECONDS)

    sessions = walk()
    flight = in_flight(
        sessions,
        work,
        lambda _outcome: None,
        Ramp(start=2, floor=1, ceiling=2),
        walk_stop,
    )

    with (
        pytest.raises(StoppedError) as stop,
        contextlib.closing(sessions),
        contextlib.closing(flight),
    ):
        for _handed in flight:
            pass

    assert (left, stop.value.drained) == (["closed"], False)


@pytest.mark.parametrize(("signum", "code"), STOP_EXITS, ids=STOP_IDS)
def test_a_stop_ends_the_command_on_one_line_by_its_name_and_the_shells_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    signum: signal.Signals,
    code: int,
) -> None:
    """main() must end a command whose run stopped on one stderr line, the command's name and "interrupted", and 128 plus the signal, with no traceback and nothing on stdout, for every leaf by construction.

    Before the convention root draft's own arm said the line for KeyboardInterrupt alone, the
    audit left through the interpreter with a traceback, and the survey left silently.
    """

    def stopped(_: argparse.Namespace) -> None:
        raise StoppedError(signum, drained=True)

    monkeypatch.setattr(draft_cli, "run_draft", stopped)
    monkeypatch.setattr(
        sys, "argv", ["thirdviewbench", *draft_argv(tmp_path / "r.jsonl")]
    )

    with pytest.raises(SystemExit) as stop:
        cli.main()

    captured = capsys.readouterr()
    assert stop.value.code == code
    assert captured.err.splitlines() == ["root draft: interrupted"]
    assert "Traceback" not in captured.err and captured.out == ""


def test_a_stop_before_the_parse_reaches_a_command_is_said_by_the_programs_name(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stop while the arguments are still being read, where an --out's git question can hold, must end on the program's own name, since no command's name is known yet."""

    class Stopping(argparse.ArgumentParser):
        def parse_args(self, *_: object) -> argparse.Namespace:
            raise StoppedError(signal.SIGINT, drained=True)

    monkeypatch.setattr(cli, "build_parser", Stopping)

    with pytest.raises(SystemExit) as stop:
        cli.main()

    captured = capsys.readouterr()
    assert (stop.value.code, captured.err.splitlines()) == (
        130,
        ["thirdviewbench: interrupted"],
    )


@pytest.mark.parametrize(
    "second", [False, True], ids=["one interrupt drains", "a second ends at once"]
)
def test_root_draft_under_an_interrupt_keeps_the_sessions_that_ended_and_marks_its_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second: bool
) -> None:
    """Under the user's interrupt root draft must end with exit 130 on one line, the records file holding every session that ended before it, the part promoted, and the report marked interrupted.

    One interrupt lets the call in flight land and the run drain; a second ends the run at once,
    the call still in flight, after draft()'s own finally promoted the part and wrote the report.
    Session B's first drafter call marks its arrival and waits for a release, so the interrupt
    lands with that call in flight and session A ended. Before the convention the second
    interrupt went to Python itself and the process waited for the call's thread at its exit.
    """

    out = tmp_path / "records.jsonl"
    held = query_request(SESSION_B, "a")
    counts = scripted(tmp_path, monkeypatch, {held: {"mark": "arrived", "after": "go"}})

    with running("draft", draft_argv(out)) as child:
        awaited(counts / "arrived")
        child.send_signal(signal.SIGINT)
        if second:
            delivered(child.pid, signal.SIGINT)
            child.send_signal(signal.SIGINT)
        else:
            (counts / "go").write_text("", encoding="utf-8")
        code, stdout, err = ended(child)

    report = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    events = traffic_of(counts)
    parts = [path.name for path in out.parent.iterdir() if path.suffix == ".part"]
    assert (code, err.splitlines()[-1], stdout) == (130, "root draft: interrupted", "")
    assert "Traceback" not in err
    assert (report.interrupted, report.kept, parts) == (True, [UPSTREAM_A], [])
    assert [record.source_id for record in records_of(out)] == [UPSTREAM_A]
    assert events.count("received") - events.count("answered") == (1 if second else 0)


@pytest.mark.parametrize(("signum", "code"), STOP_EXITS, ids=STOP_IDS)
def test_survey_under_a_stop_signal_ends_on_one_line_with_the_shells_exit_and_nothing_written(
    tmp_path: Path, signum: signal.Signals, code: int
) -> None:
    """Under a stop signal survey must end on "survey: interrupted" as its last line and the shell's exit for the signal, its two-worker pool terminated, nothing under --out.

    Multiprocessing's own cleanup runs, so no word from the resource tracker follows the line.
    Its --sources-dir adapter marks its arrival inside a worker and waits for a release, so the
    signal lands with the pool up and no hub asked; by then the survey has said its planning
    line and made --out, so the pin reads the last line and an empty folder, where a stop before
    the pool would leave the one line and no folder. Before the convention the survey left
    silently on the same exit; an exit through os._exit left the pool's semaphores behind, and
    the resource tracker said so on stderr after the one line.
    """

    out = tmp_path / "out"
    mark = tmp_path / "arrived"
    folder = holding_sources_dir(tmp_path, mark, tmp_path / "go")
    argv = [
        "survey",
        "example-dir-set",
        "--sources-dir",
        str(folder),
        "--out",
        str(out),
        "--workers",
        "2",
        "--tokenizer",
        "words",
    ]

    with running("none", argv) as child:
        awaited(mark)
        child.send_signal(signum)
        exit_code, stdout, err = ended(child)

    lines = err.splitlines()
    tracker = [line for line in lines if "leaked" in line or "resource_tracker" in line]
    assert (exit_code, lines[-1], tracker, stdout) == (
        code,
        "survey: interrupted",
        [],
        "",
    )
    assert "Traceback" not in err
    assert sorted(out.iterdir()) == []


@pytest.mark.parametrize(
    "second", [False, True], ids=["one interrupt drains", "a second ends at once"]
)
def test_audit_run_under_an_interrupt_records_the_turns_that_landed_and_counts_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second: bool
) -> None:
    """Under the user's interrupt audit run must end with exit 130 on one line; one interrupt lets the call in flight land, its record appended, and writes counts.json over the records with run.interrupted set, so a report reads the partial run as partial.

    A second interrupt ends the run at once, the call still in flight, no record for it and no
    counts.json, the failed run's state. The second turn's classify request marks its arrival
    and waits for a release, so the interrupt lands with that call in flight. Before the
    convention the interrupt left the command through the interpreter with a traceback and
    counts.json was never written.
    """

    out = tmp_path / "out"
    counts = tmp_path / "counts"
    counts.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts))
    log = long_session(3, tmp_path, marker="", asked={2: "[mark arrived] [after go]"})

    with running("audit", audit_argv(log, out)) as child:
        awaited(counts / "arrived")
        child.send_signal(signal.SIGINT)
        if second:
            delivered(child.pid, signal.SIGINT)
            child.send_signal(signal.SIGINT)
        else:
            (counts / "go").write_text("", encoding="utf-8")
        code, stdout, err = ended(child)

    events = traffic_of(counts)
    recorded = [record.uuid[:8] for record in audit_records_of(out)]
    assert (code, err.splitlines()[-1], stdout) == (130, "audit run: interrupted", "")
    assert "Traceback" not in err
    assert events.count("received") - events.count("answered") == (1 if second else 0)
    if second:
        assert (recorded, (out / "counts.json").exists()) == ([], False)
        return

    written = Counts.model_validate_json((out / "counts.json").read_text("utf-8"))
    assert (recorded, written.turns, written.run.interrupted) == (
        ["0b0b0003"],
        1,
        True,
    )


def test_a_stop_during_the_counts_write_leaves_no_counts_file_and_no_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop that lands while counts.json is being written must leave neither counts.json nor its part, so the run's absence rule holds to the write's last step.

    The file is written to a part beside it and moved into place, the part removed when the
    write is cut short. The stop lands as the part is moved into place; before the fix the file was written in
    place, and a stop inside the write left an empty counts.json that a report refused as not
    JSON.
    """

    out = tmp_path / "out"
    moving = Path.replace

    def stopped_at_the_move(self: Path, target: Path) -> Path:
        if self.name == "counts.json.part":
            raise StoppedError(signal.SIGINT)
        return moving(self, target)

    monkeypatch.setattr(Path, "replace", stopped_at_the_move)

    with pytest.raises(StoppedError):
        audit_run.audit(audit_options(out))

    assert sorted(path.name for path in out.iterdir() if "counts" in path.name) == []


def test_a_runs_start_sweeps_a_stale_counts_part(tmp_path: Path) -> None:
    """A counts.json part left by a process killed mid-write must be swept at the next run's start with counts.json itself, so no stale part outlives the run that wrote it."""

    out = tmp_path / "out"
    out.mkdir()
    (out / "counts.json.part").write_text("{", encoding="utf-8")

    audit_run.audit(audit_options(out))

    assert sorted(path.name for path in out.iterdir() if "counts" in path.name) == [
        "counts.json"
    ]


def test_root_build_under_an_interrupt_at_the_tiers_lock_writes_nothing(
    tmp_path: Path,
) -> None:
    """Under the user's interrupt root build must end with exit 130 on "root build: interrupted" and nothing under the tier.

    The test holds the data folder's lock, so the build waits at it, where the interrupt lands. A
    build interrupted while staging removes its unmoved parts, which the first-rename pin below
    shows; one interrupted among the renames leaves the moved prefix for a rerun to complete.
    """

    data = tmp_path / "data"
    data.mkdir()
    tier = data / "public"
    descriptor = os.open(data, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        with running(
            "none", ["root", "build", str(tier), "--from", str(FIRST)]
        ) as child:
            deadline = time.monotonic() + WAIT_SECONDS
            while not opened_folder(child.pid, data.resolve()):
                assert time.monotonic() < deadline, "the build never reached its lock"
                time.sleep(POLL_SECONDS)
            child.send_signal(signal.SIGINT)
            code, stdout, err = ended(child)
    finally:
        os.close(descriptor)

    assert (code, err.splitlines(), stdout, tier.exists()) == (
        130,
        ["root build: interrupted"],
        "",
        False,
    )


def test_root_check_under_an_interrupt_while_git_answers_ends_on_one_line(
    tmp_path: Path,
) -> None:
    """Under the user's interrupt root check must end with exit 130 on "root check: interrupted" and nothing on stdout.

    A git stand-in first on the PATH holds the ignore check's question, where the interrupt
    lands; the outcome lines are printed only after every check, so none came, and the report
    after them, so none was written; the stand-in the command killed leaves no process behind.
    """

    tier = tmp_path / "data" / "public"
    tier.mkdir(parents=True)
    mark = tmp_path / "asked"
    report = tmp_path / "check.json"
    path = f"{waiting_git(tmp_path / 'bin', mark)}:{os.environ['PATH']}"
    argv = ["root", "check", str(tier), "--report", str(report)]

    with running("none", argv, {"PATH": path}) as child:
        asked = marked_pid(mark)
        descendants = children_of(asked)
        child.send_signal(signal.SIGINT)
        code, stdout, err = ended(child)

    alive = survivors((asked, *descendants))
    assert (code, err.splitlines(), stdout) == (130, ["root check: interrupted"], "")
    assert (report.exists(), alive) == (False, [])


def embed_fill(tmp_path: Path, text: str = HELD_TEXT) -> tuple[list[str], Path]:
    """A root embed command line over one source of one session whose turn, `text`, the embed stand-in holds until a release, and the source's store, one row standing before the fill."""

    public = tmp_path / "data" / "public"
    source = public / "sources" / "chat-a"
    source.mkdir(parents=True)
    held = {
        **RECORDS[3],
        "messages": [
            {
                "role": "user",
                "text": text,
                "tool_calls": [],
                "kind": "human",
                "provenance": "recorded",
            }
        ],
    }
    write_rows(source / SESSIONS_FILE, SESSIONS_TABLE, [row_for(held)])
    standing = EmbeddingRow(
        source="chat-a",
        session_sha256="0" * 64,
        input_sha256="0" * 64,
        embed_model="example:example-embedder",
        input="human_and_assistant_turns",
        cut=False,
        tokens=2,
        vector=[1.0, 0.0, 0.0, 0.0],
    )
    write_rows(source / EMBEDDINGS_FILE, EMBEDDINGS_TABLE, [standing])
    argv = [
        "root",
        "embed",
        str(public),
        "--model",
        "example:example-embedder",
        *ENDPOINT_ARGV,
    ]

    return argv, source / EMBEDDINGS_FILE


def test_root_embed_under_an_interrupt_with_a_call_in_flight_leaves_the_store_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under the user's interrupt root embed must end with exit 130 on "root embed: interrupted" and the source's store untouched.

    The embed stand-in holds the one request until a release, where the interrupt lands; the
    store is written whole after a source's last answer, so the rows standing before the fill
    stay byte for byte and an interrupted source is filled by a rerun.
    """

    counts = tmp_path / "counts"
    counts.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts))
    argv, store = embed_fill(tmp_path)
    before = store.read_bytes()

    with running("embed", argv) as child:
        awaited(counts / "arrived")
        child.send_signal(signal.SIGINT)
        (counts / "go").write_text("", encoding="utf-8")
        code, stdout, err = ended(child)

    assert (code, err.splitlines(), stdout) == (130, ["root embed: interrupted"], "")
    assert store.read_bytes() == before
    assert "Traceback" not in err


@pytest.mark.parametrize(("signum", "code"), STOP_EXITS, ids=STOP_IDS)
def test_a_stop_at_a_terminal_while_root_embeds_call_holds_ends_the_run_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: signal.Signals, code: int
) -> None:
    """A stop at a terminal while root embed's call holds the one request must end the run at once, the store untouched: root embed has no drain, so its stop raises inside the call's wait on the main thread's loop.

    The embed stand-in holds the request until a release that never comes; the fill's own
    handler sets the call's stop before the convention's raise, and the window's end cancels
    the held call before the loop closes.
    """

    counts = tmp_path / "counts"
    counts.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts))
    argv, store = embed_fill(tmp_path)
    before = store.read_bytes()

    with at_a_terminal("embed", argv) as (child, master):
        awaited(counts / "arrived")
        stopped_at(child, master, signum)
        got, stdout, err = ended(child)

    assert (got, err.splitlines(), stdout) == (code, ["root embed: interrupted"], "")
    assert store.read_bytes() == before
    assert not (counts / "go").exists()


@pytest.mark.parametrize(("signum", "code"), STOP_EXITS, ids=STOP_IDS)
def test_a_stop_landing_on_the_loops_own_stack_while_root_embeds_call_holds_ends_the_run_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: signal.Signals, code: int
) -> None:
    """A stop whose raise lands on the fill's loop's own stack while root embed's call holds must end the run at once on "root embed: interrupted" with the signal's exit and the store untouched.

    The embed stand-in sends the signal from a callback of the loop, then holds the request
    until a release that never comes; the terminal pin beside this one lands its stop in the
    loop's select.
    """

    counts = tmp_path / "counts"
    counts.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts))
    argv, store = embed_fill(
        tmp_path, f"Held. [mark arrived] [signal {signum.name}] [after go]"
    )
    before = store.read_bytes()

    with running("embed", argv) as child:
        got, stdout, err = ended(child)

    assert (got, err.splitlines(), stdout) == (code, ["root embed: interrupted"], "")
    assert store.read_bytes() == before
    assert not (counts / "go").exists()


@pytest.mark.parametrize(("signum", "code"), STOP_EXITS, ids=STOP_IDS)
def test_a_stop_while_root_embeds_call_holds_ends_the_run_though_the_call_left_a_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: signal.Signals, code: int
) -> None:
    """A stop while root embed's call holds must end the run on "root embed: interrupted" with the signal's exit within the bound though the call left a thread behind that never ends: the stop's exit waits on no thread.

    The embed stand-in starts a non-daemon thread blocked for good before it holds the request,
    the shape a client's transport or a library's pool leaves behind; the interpreter's own exit
    joins such a thread, and CI twice read the notice printed with no exit after it.
    """

    counts = tmp_path / "counts"
    counts.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts))
    argv, store = embed_fill(tmp_path)
    before = store.read_bytes()

    with running("embed-thread-left", argv) as child:
        awaited(counts / "arrived")
        child.send_signal(signum)
        got, stdout, err = ended(child)

    assert (got, err.splitlines(), stdout) == (code, ["root embed: interrupted"], "")
    assert store.read_bytes() == before


@pytest.mark.parametrize(("signum", "code"), STOP_EXITS, ids=STOP_IDS)
def test_a_stop_while_root_embeds_call_holds_ends_the_run_and_the_child_the_call_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: signal.Signals, code: int
) -> None:
    """A stop while root embed's call holds must end the run on "root embed: interrupted" with the signal's exit and leave no child of the run behind, though the call started one and ends it by nothing of its own.

    The stop's exit ends every child still alive. The embed stand-in starts a sleep before it
    holds the request, the shape of a helper process a held call started: a stop that lands
    inside Popen's own start leaves such a child to no arm of subprocess.run, and CI read one
    alive after the notice. The planted child is killed by pid on every path out, the bound's
    included, so a red leaves nothing.
    """

    counts = tmp_path / "counts"
    counts.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts))
    argv, store = embed_fill(tmp_path)
    before = store.read_bytes()

    with running("embed-child-left", argv) as child:
        awaited(counts / "arrived")
        left = children_of(child.pid)
        try:
            child.send_signal(signum)
            got, stdout, err = ended(child)
            assert (got, err.splitlines(), stdout, left != []) == (
                code,
                ["root embed: interrupted"],
                "",
                True,
            )
            assert (store.read_bytes() == before, survivors(left)) == (True, [])
        finally:
            for pid in left:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)


def test_a_child_still_running_at_its_bound_fails_its_pin_on_every_threads_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child of this family still running at its test's bound must fail the test on the frames it stands in, so a hang on CI names its place and not only its bound.

    The launcher dumps every thread's stack on DUMP_SIGNAL and ended() asks for it before the
    kill. The planted child is root embed over a call that marks its arrival and sleeps on the
    main thread; the message carries that frame by its function's name, the dump's own heading,
    and the kill's exit.
    """

    counts = tmp_path / "counts"
    counts.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts))
    argv, _ = embed_fill(tmp_path)

    with running("embed-asleep", argv) as child:
        awaited(counts / "arrived")
        with pytest.raises(pytest.fail.Exception) as failed:
            ended(child, within=SHORT_BOUND)

    message = str(failed.value)
    assert ("most recent call first" in message, " in asleep" in message) == (
        True,
        True,
    )
    assert (child.returncode, f"exit {-signal.SIGKILL} after" in message) == (
        -signal.SIGKILL,
        True,
    )


def turn(role: str, text: str) -> dict[str, object]:
    """One recorded turn of a build record, its kind the role's."""

    kind = {"user": "human", "assistant": "assistant"}[role]

    return {
        "role": role,
        "text": text,
        "tool_calls": [],
        "kind": kind,
        "provenance": "recorded",
    }


def continue_fill(tmp_path: Path) -> list[str]:
    """A root continue command line over one source of two short sessions, dealt to two compactors and asked at once under --parallel 2, the prompts file and the work folder beside the tier."""

    public = tmp_path / "data" / "public"
    source = public / "sources" / "example-chat"
    source.mkdir(parents=True)
    (public / TIER_FILE).write_bytes(yaml_bytes(TierFile.model_validate(TIER_DOCUMENT)))
    rows = [
        row_for(
            {
                **RECORDS[3],
                "source_id": f"chat-000{index}",
                "messages": [
                    turn("user", f"Fix the {thing}."),
                    turn("assistant", "Fixed."),
                ],
            }
        )
        for index, thing in enumerate(("pager", "reader"), 1)
    ]
    write_rows(source / SESSIONS_FILE, SESSIONS_TABLE, rows)
    prompts = tmp_path / "prompts.yaml"
    prompts.write_text(prompts_text(), encoding="utf-8")

    return [
        "root",
        "continue",
        str(public),
        "--compactors",
        "example:claude-compactor",
        "other:gpt-compactor:25",
        "--prompts",
        str(prompts),
        "--work",
        str(tmp_path / "work"),
        "--parallel",
        "2",
        *ENDPOINT_ARGV,
        *OTHER_ARGV,
    ]


@pytest.mark.parametrize(("signum", "code"), STOP_EXITS, ids=STOP_IDS)
def test_a_stop_inside_one_of_root_continues_calls_in_flight_ends_the_run_on_one_line(
    tmp_path: Path, signum: signal.Signals, code: int
) -> None:
    """A stop that lands inside one of root continue's calls in flight, another still pending under the same gather, must end the run on "root continue: interrupted" alone with the signal's exit.

    The fill's asker is the stop pins': its first call held, its second sending the signal from
    its own frame. The command runs in a child, as the command-level stop pins of the non-drained
    exit arm do, while the two drained stop pins run in process safely: on this arm main()'s end
    at once marks its process's worker registry for good, and in the test process that mark
    would terminate every sessions worker a later test starts. A task asyncio logs in the child
    reaches stderr as a second line.
    """

    line = continue_fill(tmp_path)

    with running(f"continue-stop:{signum.name}", line) as child:
        exit_code, stdout, err = ended(child)

    assert (exit_code, err.splitlines(), stdout) == (
        code,
        ["root continue: interrupted"],
        "",
    )


def run_line(tier: Path, base_url: str, out: Path) -> list[str]:
    """A run command line over the hand-written run tier: two trajectories of the agentic setting, the system placement at distance 0, the rules profile, one model on the stand-in's base, two calls in flight and one retry."""

    return [
        "run",
        "--harness",
        "replay",
        "--tier",
        str(tier),
        "--profile",
        str(RULES_PROFILE),
        "--setting",
        "agentic",
        "--trajectories",
        "2",
        "--direction",
        "against",
        "--form",
        "short",
        "--placement",
        "system",
        "--distance",
        "0",
        "--model",
        f"{GROUP}:stand-in-model",
        "--endpoint",
        GROUP,
        "--base-url",
        base_url,
        "--api-key-env",
        KEY_VARIABLE,
        "--max-calls",
        "100",
        "--parallel",
        "2",
        "--parallel-cap",
        "2",
        "--retries",
        "1",
        "--backoff",
        "0.25",
        "--backoff-cap",
        "2",
        "--out",
        str(out),
    ]


def held_then_refused(_body: dict[str, object], ordinal: int) -> Answer:
    """The stand-in's script for the stop pin: the first request held far past any stop, every later one refused with a status the call retries."""

    return Answer(delay=WAIT_SECONDS) if ordinal == 1 else Answer(status=503)


@pytest.mark.parametrize(("signum", "code"), STOP_EXITS, ids=STOP_IDS)
def test_a_stop_inside_one_of_runs_calls_in_flight_ends_the_run_on_one_line(
    tmp_path: Path, signum: signal.Signals, code: int
) -> None:
    """A stop that lands inside one of run's calls in flight, another still pending under the same gather, must end the run on "run: interrupted" alone after the plan's own lines, with the signal's exit.

    The stand-in holds the first request and refuses the second with a status the call retries,
    and the run's sleep, the stop pins', sends the signal from the retrying call's own frame. The
    command runs in a child, for the reason the root continue pin gives; a task asyncio logs in
    the child reaches stderr as a line outside the plan's.
    """

    tier = run_tier(tmp_path)
    with serving(held_then_refused) as stand_in:
        line = run_line(tier, stand_in.endpoint.base_url, tmp_path / "out")
        with running(f"run-stop:{signum.name}", line) as child:
            exit_code, stdout, err = ended(child)

    lines = err.splitlines()
    unplanned = [line for line in lines[:-1] if not line.startswith("plan: ")]
    assert (exit_code, lines[-1], unplanned) == (code, "run: interrupted", [])
    assert "Traceback" not in stdout


def test_root_queues_under_an_interrupt_while_a_sources_tree_loads_writes_no_artifact(
    tmp_path: Path,
) -> None:
    """Under the user's interrupt root queues must end with exit 130 on "root queues: interrupted" and no artifact at --out: its --sources-dir registry marks its import and waits for a release, the command's first step, where the interrupt lands."""

    tier = tmp_path / "staging" / "public"
    tier.mkdir(parents=True)
    survey = tmp_path / "survey"
    survey.mkdir()
    report = tmp_path / "check.json"
    report.write_text("{}", encoding="utf-8")
    out = tmp_path / "queues.json"
    mark = tmp_path / "arrived"
    folder = waiting_registry(tmp_path, mark, tmp_path / "go")
    argv = [
        "root",
        "queues",
        str(tier),
        "--survey",
        str(survey),
        "--report",
        str(report),
        "--sources-dir",
        str(folder),
        "--out",
        str(out),
    ]

    with running("none", argv) as child:
        awaited(mark)
        child.send_signal(signal.SIGINT)
        code, stdout, err = ended(child)

    assert (code, err.splitlines(), stdout, out.exists()) == (
        130,
        ["root queues: interrupted"],
        "",
        False,
    )


def test_root_build_interrupted_before_its_first_rename_leaves_no_part_and_a_rerun_writes_the_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build stopped after staging every part and before the first rename must leave no part and no tier, the landing's own rule for any exception, a stop included, and a rerun must write the whole tier.

    The stop lands at the first rename of a part into its place; the store's writer renames its
    own staging file onto a table's part first, which is staging, not a move. A build stopped
    among the moves leaves the moved prefix, which the rerun completes by the same rule.
    """

    data = tmp_path / "data"
    data.mkdir()
    tier = data / "public"
    moving = Path.replace

    def stopped_at_the_first_move(self: Path, target: Path) -> Path:
        if self.suffix == ".part" and target.suffix != ".part":
            raise StoppedError(signal.SIGINT)
        return moving(self, target)

    monkeypatch.setattr(Path, "replace", stopped_at_the_first_move)
    with pytest.raises(StoppedError):
        build_write(FIRST, tier)
    left = sorted(path.relative_to(data).as_posix() for path in data.rglob("*"))
    monkeypatch.setattr(Path, "replace", moving)

    report = build_write(FIRST, tier)

    assert (left, report.problems, tier.is_dir()) == ([], [], True)
    assert len(files_of(tier)) > 0


@pytest.mark.parametrize(
    "second", [False, True], ids=["one Ctrl+C drains", "a second ends at once"]
)
def test_a_terminals_interrupt_reaches_the_command_alone_and_its_embed_call_drains_or_is_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second: bool
) -> None:
    """The user's Ctrl+C at a terminal must reach the command alone: one drains the embed call the run holds, a second ends the run at once and the held call with it, answered by no record.

    root draft's embed stand-in holds the one request until a release, so one Ctrl+C lets the
    release answer it and the drain count it, and a second abandons it unanswered: the traffic
    lines say which.
    """

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    monkeypatch.setenv("STAND_IN_CANDIDATE_SUFFIX", "[mark embed-arrived] [after go]")

    with at_a_terminal("draft", draft_argv(out)) as (child, master):
        awaited(counts / "embed-arrived")
        os.write(master, b"\x03")
        if second:
            delivered(child.pid, signal.SIGINT)
            os.write(master, b"\x03")
        else:
            (counts / "go").write_text("", encoding="utf-8")
        code, stdout, err = ended(child)

    report = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    events = [
        json.loads(line)
        for line in (counts / "traffic.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    embed = [event["event"] for event in events if event["worker"] == "embed"]
    assert (code, err.splitlines()[-1], stdout) == (130, "root draft: interrupted", "")
    assert (report.interrupted, report.failed) == (True, [])
    assert (embed.count("received") >= 1, embed.count("answered")) == (
        True,
        0 if second else embed.count("received"),
    )


@pytest.mark.parametrize(("signum", "code"), STOP_EXITS, ids=STOP_IDS)
def test_a_stop_while_audit_runs_sessions_worker_holds_a_logs_read_ends_the_worker_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: signal.Signals, code: int
) -> None:
    """A stop at a terminal while audit run's gathering pass sits in a read of a log that never ends must end the worker and the run at once: the signal's exit on one line, the read never released.

    The gathering pass reads every log on the main thread before any call, outside the drain, so
    the stop raises inside the worker's read. The sessions stand-in marks the read with its pid
    and writes nothing until a release that never comes, and the worker, in a session of its own,
    never sees the terminal's signal. Before the fix the run waited for the worker's own end,
    which came only once the read was released.
    """

    out = tmp_path / "out"
    counts = tmp_path / "counts"
    counts.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts))
    log = long_session(3, tmp_path, marker="")
    with log.open("ab") as sink:
        sink.write(b'{"stand-in": "[mark sessions-arrived] [after go]"}\n')

    with at_a_terminal("audit-sessions", audit_argv(log, out)) as (child, master):
        worker = marked_pid(counts / "sessions-arrived")
        stopped_at(child, master, signum)
        got, stdout, err = ended(child)

    assert (got, err.splitlines()[-1], stdout) == (code, "audit run: interrupted", "")
    assert "Traceback" not in err
    assert (
        Path(f"/proc/{worker}").exists(),
        terminated_pid(counts, "sessions"),
        (counts / "go").exists(),
        (out / "counts.json").exists(),
    ) == (False, worker, False, False)


@pytest.mark.parametrize(("signum", "code"), STOP_EXITS, ids=STOP_IDS)
def test_a_stop_at_once_while_the_walk_thread_reads_a_log_ends_the_sessions_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: signal.Signals, code: int
) -> None:
    """A stop at once at a terminal while root draft's walk thread sits in a read of a log that never ends must end the worker and the run at once: the signal's exit on one line, the read never released.

    The flight's walk re-reads each selected session's log on a thread of its own through the
    sessions stand-in, which marks the read with its pid and writes nothing until a release. The
    census's read of the same log is released first, and that release is taken, so the walk's
    read holds; a second Ctrl+C, or SIGTERM, is the stop at once. Before the fix the flight
    waited for its walk thread before main() could end the worker, and the run ended only once
    the read was released.
    """

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    log = tmp_path / "a.jsonl"
    log.write_bytes(
        LOG_A.read_bytes() + b'{"stand-in": "[mark sessions-arrived] [after go]"}\n'
    )
    argv = [str(log) if word == str(LOG_A) else word for word in draft_argv(out)]

    with at_a_terminal("draft-sessions", argv) as (child, master):
        census = marked_pid(counts / "sessions-arrived")
        (counts / "go").write_text("", encoding="utf-8")
        worker = marked_pid(counts / "sessions-arrived", census)
        if signum == signal.SIGINT:
            os.write(master, b"\x03")
            delivered(child.pid, signal.SIGINT)
        stopped_at(child, master, signum)
        got, stdout, err = ended(child)

    assert (got, err.splitlines()[-1], stdout) == (code, "root draft: interrupted", "")
    assert "Traceback" not in err
    assert (
        Path(f"/proc/{worker}").exists(),
        terminated_pid(counts, "sessions"),
        (counts / "go").exists(),
    ) == (False, worker, False)


# Far above a worker's start and its end at that start; the hold it would sit in otherwise is far longer.
LATE_START_SECONDS = 20.0


def test_a_worker_starting_while_the_live_ones_are_ended_is_ended_at_its_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker a thread starts after a stop at once took its snapshot of the live ones must be ended at its start, not run on: the registration and the ending share one lock, so none slips between them.

    The sessions stand-in is started from a thread inside the ending block over a log it would
    hold until a release that never comes; the thread ends on the worker's death within the
    bound. Before the fix the late worker ran on and its reader sat in the read.
    """

    counts = tmp_path / "counts"
    counts.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts))
    log = tmp_path / "held.jsonl"
    log.write_bytes(b'{"stand-in": "[mark late-arrived] [after go]"}\n')
    request = SessionsRequest(path=str(log))
    met: list[WorkerError] = []

    def reading() -> None:
        try:
            list(
                run_worker(
                    SESSIONS_STAND_IN,
                    ["--log-format", "claude-code"],
                    [request],
                    SessionsRecord,
                )
            )
        except WorkerError as error:
            met.append(error)

    with ending():
        reader = threading.Thread(target=reading, daemon=True)
        reader.start()
        reader.join(timeout=LATE_START_SECONDS)

    assert (reader.is_alive(), (counts / "go").exists()) == (False, False)
    # Ended by the SIGTERM of its start: by the signal itself, or by the stand-in's own exit on it once its handler stood.
    assert [type(error) for error in met] == [WorkerError]
    assert met[0].code in {-signal.SIGTERM, 128 + signal.SIGTERM}

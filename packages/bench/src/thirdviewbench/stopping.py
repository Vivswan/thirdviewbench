"""One stop convention across the commands: SIGINT and SIGTERM end a command on one stderr line, "<command>: interrupted", and the shell's exit for the signal, 130 or 143, never a traceback.

The command module runs every command under stopping_on_signal(), where either signal raises
StoppedError in the main thread at once, and maps the error to the line and the exit, 128 plus
the signal's number: a SystemExit after a drained stop, exit_at_once() after a stop at once. A
run with units in flight, the audit's and the draft's sessions, stands under draining() inside
it: the first SIGINT ends new starts and lets the units in flight end, and the block's own end
raises the same error; a second SIGINT, or SIGTERM, tells the run to abandon the units in flight
and raises it at once. A run on an asyncio loop goes through run_stoppable(), asyncio.run's
shape, which on a stop cancels and retrieves every task the unwound loop left, the main task's
exception read, so the exit logs no task's traceback. exit_at_once() sends SIGTERM to every
child the kernel lists for the process, runs the exit hooks, flushes the streams and ends the
process through os._exit. Whatever the abandoned calls left behind, a thread, a client's
transport, a library's pool, is joined by nothing between the notice and the exit, and a child
process they left is ended, not orphaned.

The guarantee the three give together: every stop, under either signal, landing in any phase of
the loop or in any held call, ends the run within the bound and leaves no child of its own. The
landings, each pinned: the loop idle in its selector's wait; a callback the loop runs; a task's
step; a call's first step, before the window's run awaited it; one of several calls gathered
under a run's main coroutine; a held call awaiting its route, or sleeping on a thread under a
retry; the call's own thread or transport left behind at the exit; and a child process the call
started and nothing of its own ended, a stop landing inside Popen's own start among the ways.
The mechanism has three parts. The handler raises a KeyboardInterrupt, which the loop re-raises
from its own stack instead of logging it. The tasks left are cancelled and retrieved, here or
at the window's end. The at-once arm of the command module ends the process waiting on no
thread, its listed children sent SIGTERM first. A child is inside it when it is a direct child
of the process that answers SIGTERM; a child that ignores the signal, a grandchild, and a kernel
without the per-thread children file stay outside. Outside the guarantee too: a command that
catches KeyboardInterrupt, replaces the handler, blocks in its own cleanup, leaves an executor's
sleep no stop wakes, registers an exit hook that blocks, or leaves a multiprocessing child
running, which the exit hooks join.
"""

import asyncio
import atexit
import contextlib
import os
import signal
import sys
import threading
from collections.abc import (
    Callable,
    Collection,
    Coroutine,
    Generator,
    Iterable,
    Mapping,
)
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any, NoReturn

# The signals that stop a run: the terminal's interrupt and a kill's default.
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)

# What signal.signal takes for one signal and gives back as the handler found.
type Handler = Callable[[int, FrameType | None], object] | int | signal.Handlers | None


class StoppedError(KeyboardInterrupt):
    """SIGINT or SIGTERM reached the process: a KeyboardInterrupt, outside Exception, so a reader's broad catch of Exception around a read lets it through and the command keeps its signal exit.

    A KeyboardInterrupt and not a plain BaseException, since the handler's raise can land on an
    asyncio loop's own stack on the main thread, between two steps of a held call: the loop
    re-raises KeyboardInterrupt and SystemExit from a callback or a task step, and logs every
    other BaseException as "Exception in callback" while the run goes on.

    Attributes:
        signum: the signal's number.
        drained: whether the units in flight ended before the raise, so a run's record may count their outcomes.
    """

    def __init__(self, signum: int, drained: bool = False) -> None:
        self.signum = signum
        self.drained = drained
        super().__init__(f"stopped by signal {signum}")


def raise_stopped(signum: int, frame: FrameType | None) -> NoReturn:
    """The handler STOP_SIGNALS get, in the shape signal.signal wants: the signal as a StoppedError in the main thread, at once."""

    del frame
    raise StoppedError(signum)


@contextmanager
def handling(handlers: Mapping[int, Handler]) -> Generator[None]:
    """The handlers in place while the block runs, the ones found put back on exit.

    On the main thread alone, the one the interpreter runs a handler on: off it the block runs
    under the main thread's handlers, since signal.signal refuses any other thread.
    """

    if threading.current_thread() is not threading.main_thread():
        yield
        return

    found = {
        signum: signal.signal(signum, handler) for signum, handler in handlers.items()
    }
    try:
        yield
    finally:
        for signum, handler in found.items():
            signal.signal(signum, handler)


@contextmanager
def stopping_on_signal() -> Generator[None]:
    """Inside the block SIGINT and SIGTERM raise StoppedError in the main thread at once, so a `with worker_pool(...)` block unwinds and terminates its workers, and a command ends through the command module's arm."""

    with handling(dict.fromkeys(STOP_SIGNALS, raise_stopped)):
        yield


@contextmanager
def draining(drain: Callable[[], None], abandon: Callable[[], None]) -> Generator[None]:
    """Inside the block the first SIGINT calls `drain`, which ends new starts, and the block runs to its end, which then raises StoppedError with drained set; a second SIGINT, or SIGTERM, calls `abandon` and raises it at once, drained unset.

    The handlers set the run's own state, so a run whose generator stands suspended at its yield
    when the signal lands, its consumer holding an outcome, reads the decision in its cleanup
    whatever exception reaches it there. A block left by an exception of its own, a session's
    error or the consumer's leaving, meets no raise of this one.
    """

    stopped: list[int] = []

    def at_once(signum: int, frame: FrameType | None) -> NoReturn:
        abandon()
        raise_stopped(signum, frame)

    def first(signum: int, frame: FrameType | None) -> None:
        del frame
        stopped.append(signum)
        drain()
        signal.signal(signal.SIGINT, at_once)

    with handling({signal.SIGINT: first, signal.SIGTERM: at_once}):
        yield

    if stopped:
        raise StoppedError(stopped[0], drained=True)


async def settled_all(tasks: Iterable[asyncio.Task[Any]]) -> None:
    """Every task settled and its exception retrieved, so no task is destroyed with an exception the loop would log, a traceback naming a request's stored path among them."""

    await asyncio.gather(*tasks, return_exceptions=True)


def retrieved(
    loop: asyncio.AbstractEventLoop, tasks: Collection[asyncio.Task[Any]]
) -> None:
    """Every task of `tasks` cancelled, then settled and its exception retrieved on `loop`.

    The cancels come before the loop runs again: a task whose wakeup already stands in the
    loop's queue, a run's own task awaiting a call a stop failed among them, would else fail
    with that stop in the next run, and nothing would retrieve it.
    """

    for task in tasks:
        task.cancel()

    if tasks:
        loop.run_until_complete(settled_all(tasks))


def run_stoppable[T](main: Coroutine[Any, Any, T]) -> T:
    """`main` run to completion on a loop of its own, as asyncio.run has it, a stop that unwinds the loop leaving no task destroyed with its exception logged.

    A stop raised inside one of several calls gathered under `main` fails that call's task and
    unwinds the loop before `main` has read it: the tasks left are cancelled and retrieved, and
    `main`'s own exception, the stop as it reached it, is read before the loop closes. The scope
    of the guarantee, with the window runner's retrieval and the command module's arm: a stop
    under either signal, landing in any phase of this loop (its selector's wait, a callback, a
    task's step, a gathered call's first step) or in any held call (awaiting its route, sleeping
    on a thread under a retry), ends the run within the bound and leaves no child of its own.
    The loop re-raises the stop as a KeyboardInterrupt. Whatever it left is retrieved here. The
    exit at once waits on no thread the call left behind and sends SIGTERM to every child still
    alive, a direct child that answers it the one the guarantee covers. Outside the guarantee: a
    child that ignores SIGTERM, a grandchild, a kernel without the children file, a catch of
    KeyboardInterrupt, a handler
    replaced, a cleanup that blocks, an executor's sleep no stop wakes, an exit hook that
    blocks, a multiprocessing child left running.

    Raises:
        BaseException: whatever ended `main`, the stop included.
    """

    with asyncio.Runner() as runner:
        loop = runner.get_loop()
        task = loop.create_task(main)
        try:
            return loop.run_until_complete(task)
        except BaseException:
            try:
                retrieved(loop, asyncio.all_tasks(loop))
            finally:
                if task.done() and not task.cancelled():
                    task.exception()
            raise


def listed_children() -> list[int]:
    """The child pids /proc's per-thread children files list for this process, whichever thread started each, a child exited and not yet reaped among them; none where the kernel offers no such file."""

    found: list[int] = []
    try:
        tasks = list(Path("/proc/self/task").iterdir())
    except OSError:
        return found

    for task in tasks:
        with contextlib.suppress(OSError):
            found.extend(int(word) for word in (task / "children").read_text().split())

    return found


def exit_at_once(code: int) -> NoReturn:
    """The process's end with `code`, waiting on no thread and leaving no child: SIGTERM to every child the kernel lists, then the exit hooks, the two standard streams flushed, and os._exit, as multiprocessing ends a forked child.

    The interpreter's own exit first joins every non-daemon thread and every executor thread,
    then runs the module teardown and the C level's destructors, where a library joins its
    workers; a call a stop abandoned can leave any of those behind, a client's transport, a
    retry's sleep on a thread, a pool's workers, and one join holds the exit past the notice for
    good. A child a call started and nothing of the call's ended, as when the stop lands inside
    Popen's own start before subprocess.run's arms are in force, is sent SIGTERM and not waited
    for: the kernel reparents and reaps whatever is left once this process is gone, and a child
    already exited and still listed takes the signal without harm. The exit hooks still run,
    since multiprocessing unlinks a pool's semaphores and logging flushes its handlers there; a
    hook that blocks would hold this exit too. Called in a process that is ending for good,
    never in one that goes on: a test of the at-once arm runs the command in a child, since
    this end would take the test runner with it.
    """

    for pid in listed_children():
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGTERM)
    # atexit's own runner of its registry, as multiprocessing/popen_fork.py ends a forked child before os._exit.
    atexit._run_exitfuncs()
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(OSError):
            stream.flush()
    os._exit(code)

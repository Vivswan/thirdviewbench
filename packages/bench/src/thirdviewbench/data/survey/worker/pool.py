"""The worker pool that dies with its parent, and the one-worker form that is this process.

Every worker starts before any work is submitted. Each watches the parent's sentinel and exits the
moment it goes. The parent, told to stop under the stop convention (stopping.py) or failing, terminates
the pool's own workers, the ones still starting included, from the executor's own table and no other child. A worker lost mid-task breaks the
pool loudly instead of stalling it. One worker needs no pool and no spawn: the groups are read in this
process through InProcess, the survey keeping the process's holds as it found them (sources/holds.py).
"""

import multiprocessing
import os
import threading
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing.connection import wait
from multiprocessing.synchronize import Barrier
from pathlib import Path
from typing import ClassVar

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.data.survey.sources.loader import (
    RegistryError,
    load_pinned,
    pins_of,
)
from thirdviewbench.data.survey.sources.records import PinnedDir

# Workers start fresh: a forked worker would share its parent's open hub connections.
CONTEXT = multiprocessing.get_context("spawn")

# The exit code of a worker whose parent went away.
ORPHANED = 1

# How long the pool gets to come up whole, far above the seconds spawning its workers takes: the bound on a start that cannot complete, which then fails by name instead of waiting on.
START_SECONDS = 120.0


class Worker:
    """What a worker process keeps of its pool: the gate every worker passes together, set at the worker's start, and the refusal its --sources-dir load met, which `present` raises into the parent's hands.

    An exception out of the initializer itself would be printed by the executor in the worker, the
    traceback naming the directory's path on the terminal.
    """

    gate: ClassVar[Barrier | None] = None
    refusal: ClassVar[RegistryError | None] = None


class StartError(RuntimeError):
    """The pool's workers did not all start within START_SECONDS: a spawn that failed or stalled, ended by name instead of waited on."""


def started_worker(
    gate: Barrier, sources_dirs: Sequence[Path], pins: Sequence[PinnedDir]
) -> None:
    """Runs in each worker at its start.

    Each --sources-dir is held to the parent's pin and loaded under its package before any Work
    unpickles, a directory refused, moved or gone since the parent loaded it, kept for `present`
    to raise; the pool's gate is kept for `present`; and a daemon thread waits for the parent
    process to end, then exits the worker at once, whatever it was doing.
    """

    try:
        load_pinned(sources_dirs, pins)
    except RegistryError as error:
        Worker.refusal = error
    Worker.gate = gate
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch() -> None:
        wait([parent.sentinel])
        os._exit(ORPHANED)

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()


def present() -> int:
    """A task that holds its worker at the pool's gate until every worker of the pool stands there, so no worker is idle to be handed a second one and each submission starts a process of its own, then says which worker ran it.

    Raises:
        RuntimeError: run outside a worker of this pool.
        BrokenBarrierError: the pool did not come up whole within START_SECONDS.
        RegistryError: the worker's --sources-dir load was refused, by position and kind, once every worker stands at the gate.
    """

    if Worker.gate is None:
        raise RuntimeError("present ran outside a worker of the pool")

    Worker.gate.wait(START_SECONDS)
    if Worker.refusal is not None:
        raise Worker.refusal

    return os.getpid()


def terminate_own(executor: ProcessPoolExecutor) -> None:
    """Terminate every worker process of the executor, the ones still starting included, and no other child of this process: over the executor's own table of processes, what a later Python's terminate_workers does.

    Every worker must go, not the started ones alone: a worker killed while it holds the call queue's
    lock leaves the lock held, so a sibling left alive would block on it for good, and the parent,
    joining it at exit, with it.
    """

    # The table is the executor's own, private to it in this Python and public as terminate_workers in the next.
    for process in list(executor._processes.values()):
        process.terminate()


@contextmanager
def worker_pool(
    workers: int, sources_dirs: Sequence[Path] = ()
) -> Generator[ProcessPoolExecutor]:
    """A pool of `workers` spawned processes, each started, the --sources-dir registries held to this process's pins and loaded, and exiting with this one before the block runs.

    Leaving the block by an exception terminates the pool's own workers at once, the ones still
    starting included, no other child of this process, and waits on none. Leaving it whole lets the
    idle workers exit. A worker that dies mid-task surfaces as BrokenProcessPool from the result that
    needed it, never as a wait with no end.

    Raises:
        StartError: the workers did not all start within START_SECONDS.
        BrokenProcessPool: a worker failed while starting.
        RegistryError: a worker's --sources-dir load was refused, the directory moved or gone since the parent loaded it, by position and kind.
    """

    gate = CONTEXT.Barrier(workers)
    executor = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=CONTEXT,
        initializer=started_worker,
        initargs=(gate, tuple(sources_dirs), pins_of(sources_dirs)),
    )
    try:
        # One `present` per worker, each held at the gate until all are there, so each submission
        # starts a process of its own and a stop finds every worker in the executor's table, and
        # each result is waited for with a bound, so a start that fails or stalls ends by name,
        # whether the parent's wait or a worker's at the gate ran out.
        futures = [executor.submit(present) for _ in range(workers)]
        try:
            for future in futures:
                future.result(timeout=START_SECONDS)
        except TimeoutError, threading.BrokenBarrierError:
            refuse(
                StartError(
                    f"{workers} worker(s) did not all start within {START_SECONDS:.0f} s"
                )
            )

        yield executor
    except BaseException:
        terminate_own(executor)
        executor.shutdown(wait=False, cancel_futures=True)
        raise

    executor.shutdown(wait=True)


class InProcess(Executor):
    """The executor of one worker, this process: a call runs on submit and its future already holds the result or the failure, so in_order reads the same shape as from the pool; after shutdown a submit is refused, as the standard executors refuse one."""

    def __init__(self) -> None:
        self.stopped = False
        self.running = 0
        self.idle = threading.Condition()

    def submit[**Arguments, Result](
        self,
        fn: Callable[Arguments, Result],
        /,
        *args: Arguments.args,
        **kwargs: Arguments.kwargs,
    ) -> Future[Result]:
        """The call run now, its result or its failure in a finished future, the way a pool's worker hands either over.

        Raises:
            RuntimeError: shutdown was called; the standard executors' refusal, in their words.
        """

        # The future first, so a stop arriving while it is built finds no count to leave behind.
        future: Future[Result] = Future()
        with self.idle:
            if self.stopped:
                raise RuntimeError("cannot schedule new futures after shutdown")
            self.running += 1
        try:
            future.set_result(fn(*args, **kwargs))
        # Every failure rides the future, a stop signal included, as from a pool's worker; the caller meets it at result().
        except BaseException as failure:  # noqa: BLE001
            future.set_exception(failure)
        finally:
            with self.idle:
                self.running -= 1
                self.idle.notify_all()

        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """From here a submit is refused; with `wait`, the return waits for the calls other threads have running; nothing is ever pending, so there is nothing to cancel."""

        del cancel_futures
        with self.idle:
            self.stopped = True
            if wait:
                self.idle.wait_for(lambda: self.running == 0)

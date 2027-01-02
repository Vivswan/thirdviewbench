"""The worker pool and the workers' lifetime: a failure beside an unrelated child, the start gate, a lost worker and no worker outliving its parent."""

import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing.synchronize import Barrier
from pathlib import Path
from typing import IO

import pytest
from helpers.survey import START_SECONDS

from thirdviewbench.data.survey.worker.pool import worker_pool
from thirdviewbench.workers import PACKAGE

# The parent script the orphan tests run, so its pool's workers have a parent that can end.
PARENT = PACKAGE / "tests" / "helpers" / "survey_parent.py"

# How long a worker may outlive its parent: the watcher thread wakes on the sentinel and exits at once, and the bound leaves room for a loaded box to schedule it, which a one-second bound did not.
GRACE_SECONDS = 10.0


def linger_forever(seconds: float) -> None:
    """A task an unrelated child runs while the pool fails."""

    time.sleep(seconds)


def linger_after_a_mark(mark: str, seconds: float) -> None:
    """A worker's task that says it started by writing the mark, then lingers, so a test can fail its pool while the worker is busy for certain."""

    Path(mark).write_text("started", encoding="utf-8")
    time.sleep(seconds)


def alive(pid: int) -> bool:
    """Whether the process is still there and not yet reaped, by its entry under /proc: gone when the entry vanished, any other failure to read it raised, never read as death."""

    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError, ProcessLookupError:
        return False

    return "State:\tZ" not in status


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="reads /proc")
def test_a_pool_failure_leaves_an_unrelated_child_alone(tmp_path: Path) -> None:
    """A failure inside the block must terminate the pool's own worker, busy on a task and gone within the grace, and no other child, one started before the block or inside it alike."""

    from thirdviewbench.data.survey.worker.pool import CONTEXT

    before = CONTEXT.Process(target=linger_forever, args=(30.0,))
    before.start()
    inside = None
    worker = 0
    try:
        with pytest.raises(RuntimeError, match="simulated"), worker_pool(1) as pool:
            inside = CONTEXT.Process(target=linger_forever, args=(30.0,))
            inside.start()
            worker = pool.submit(os.getpid).result(timeout=START_SECONDS)
            # The worker is busy when the block fails, and has said so, so only its termination can
            # end it in time: a cancelled task would prove nothing.
            mark = tmp_path / "started"
            pool.submit(linger_after_a_mark, str(mark), 30.0)
            deadline = time.monotonic() + START_SECONDS
            while time.monotonic() < deadline and not mark.exists():
                time.sleep(0.02)
            assert mark.exists()
            raise RuntimeError("simulated")

        deadline = time.monotonic() + GRACE_SECONDS
        while time.monotonic() < deadline and alive(worker):
            time.sleep(0.02)
        assert not alive(worker)
        assert before.is_alive()
        assert inside is not None and inside.is_alive()
    finally:
        before.terminate()
        before.join(5)
        if inside is not None:
            inside.terminate()
            inside.join(5)


class SlowSecondSubmit(ProcessPoolExecutor):
    """The executor that submits its second task only once the first has ended or, under the gate, after a bound: the ordering in which a first worker idle again is handed the second task and no second worker ever starts."""

    def submit(
        self, fn: Callable[..., object], /, *args: object, **kwargs: object
    ) -> Future[object]:
        """The submission, the second one after the first task's end, or after SECOND_SUBMIT_SECONDS when the first task holds at the gate."""

        if self._first is not None and len(self._processes) == 1:
            try:
                self._first.result(timeout=SECOND_SUBMIT_SECONDS)
            except TimeoutError:
                pass

        future = super().submit(fn, *args, **kwargs)
        if self._first is None:
            self._first = future

        return future

    _first: Future[object] | None = None


# How long the delayed executor waits for the first task before its second submission: a task that does not wait at the gate ends well within it, one that does never does.
SECOND_SUBMIT_SECONDS = 2.0


def test_every_worker_is_started_before_the_block_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pool of two must hold two live workers when the block starts even when the second submission waits for the first task to end: each `present` holds at the gate for the other, so the executor never hands one idle worker both tasks."""

    from thirdviewbench.data.survey.worker import pool

    monkeypatch.setattr(pool, "ProcessPoolExecutor", SlowSecondSubmit)

    with worker_pool(2) as executor:
        children = {child.pid for child in multiprocessing.active_children()}
        pids = {
            executor.submit(os.getpid).result(timeout=START_SECONDS) for _ in range(4)
        }

    assert len(children) == 2
    assert pids <= children


def test_a_gate_broken_on_the_worker_side_ends_by_the_same_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker whose wait at the gate ran out breaks the gate for the rest, and its task then raises the barrier's own error: the pool must end as the same StartError the parent's bound gives, never as a bare barrier error the command cannot name."""

    from thirdviewbench.data.survey.worker import pool

    intact = pool.CONTEXT.Barrier

    def broken_barrier(parties: int) -> Barrier:
        """A gate already broken when the workers reach it: what one worker's wait running out leaves for the rest."""

        barrier = intact(parties)
        barrier.abort()

        return barrier

    monkeypatch.setattr(pool.CONTEXT, "Barrier", broken_barrier)

    with pytest.raises(pool.StartError, match=r"did not all start"), worker_pool(2):
        pass

    deadline = time.monotonic() + GRACE_SECONDS
    while time.monotonic() < deadline and multiprocessing.active_children():
        time.sleep(0.02)
    assert multiprocessing.active_children() == []


def test_a_start_that_cannot_complete_ends_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pool whose workers do not all stand at the gate within the bound must end as a RuntimeError naming the bound, its workers terminated, never a wait with no end."""

    from thirdviewbench.data.survey.worker import pool

    monkeypatch.setattr(pool, "START_SECONDS", 0.001)

    with (
        pytest.raises(pool.StartError, match=r"did not all start within 0 s"),
        worker_pool(2),
    ):
        pass

    deadline = time.monotonic() + GRACE_SECONDS
    while time.monotonic() < deadline and multiprocessing.active_children():
        time.sleep(0.02)
    assert multiprocessing.active_children() == []


def exit_abruptly(code: int) -> None:
    """A worker's task that ends the worker without a word."""

    os._exit(code)


def test_a_worker_lost_mid_task_breaks_the_pool_instead_of_stalling_it() -> None:
    """A worker that dies mid-task must surface from the result that needed it, as BrokenProcessPool, not leave the ordered map waiting."""

    with pytest.raises(BrokenProcessPool), worker_pool(1) as pool:
        list(pool.map(exit_abruptly, [3], timeout=START_SECONDS))


def lines_of(stream: IO[str], count: int, timeout: float) -> list[str]:
    """The next `count` lines of the stream, read on a thread so a stream that never fills fails the test instead of hanging it."""

    lines: list[str] = []

    def read() -> None:
        lines.extend(stream.readline() for _ in range(count))

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(timeout)
    assert len(lines) == count, f"{len(lines)} line(s) within {timeout} s"

    return lines


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="reads /proc")
@pytest.mark.parametrize(
    ("signum", "exit_code"),
    [(signal.SIGKILL, -signal.SIGKILL), (signal.SIGTERM, 128 + signal.SIGTERM)],
    ids=["killed", "terminated"],
)
def test_no_worker_outlives_the_parent(signum: int, exit_code: int) -> None:
    """The parent killed outright or told to stop, every worker is gone within the grace, and the parent that was told to stop says so by its exit code."""

    parent = subprocess.Popen(
        [sys.executable, str(PARENT)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert parent.stdout is not None
        workers = [int(line) for line in lines_of(parent.stdout, 2, START_SECONDS)]
        assert all(alive(pid) for pid in workers)

        parent.send_signal(signum)
        code = parent.wait(timeout=START_SECONDS)
    finally:
        parent.kill()
        parent.wait(timeout=START_SECONDS)

    deadline = time.monotonic() + GRACE_SECONDS
    while time.monotonic() < deadline and any(alive(pid) for pid in workers):
        time.sleep(0.02)

    assert [alive(pid) for pid in workers] == [False, False]
    assert code == exit_code

"""The run's budget hold across threads: the pause every session that posts to the gateway waits out, on clocks that wait for nothing, in the orders that each broke a version of it and under a randomised net.

The ordered cases stay beside the net. Replayed against broken holds, the net alone passes a stop
checked only after the sleep, which the stop case catches every time, and detects a take joining
an expired deadline only intermittently, where the ordered expired-deadline cases catch it every
time. A take outside the lock is detected by the net alone, and intermittently. A wait that
returns at once and a waiter that sleeps once on one reading fail under both.
"""

import math
import random
import sys
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from helpers.audit import FakeClock

from thirdviewbench.audit.retry import (
    RETRY_AFTER_GRAIN,
    Clock,
    Held,
    RunHold,
    begun,
    pause,
)
from thirdviewbench.contracts.classify import Hold

# The gated clock's start, and a hold of the gateway's kind resetting far past any cap from there.
START = 100.0
LONG = Hold(reset_at=START + 2000.0, budget=None)


def resetting(instant: float) -> Hold:
    """A hold naming `instant` as its reset, as the worker stamps it from its clock and the route's Retry-After."""

    return Hold(reset_at=instant, budget=None)


class GatedClock:
    """A clock whose sleeps block until the test opens its gate, so threads can be caught inside one pause: the time stands still until then, and each sleep that ends moves it to that sleep's end, never back, unless the run was stopped."""

    def __init__(self) -> None:
        self.time = START
        self.waits: list[float] = []
        self.arrived = threading.Semaphore(0)
        self.gate = threading.Event()
        self.lock = threading.Lock()
        self.local = threading.local()

    def now(self) -> float:
        """The time, which no reading moves, kept as the thread's last reading."""

        self.local.last = self.time
        return self.time

    def sleep(self, seconds: float, stop: threading.Event) -> None:
        """Keep the wait, count the arrival, hold until the gate opens, then move the time to the sleep's end, measured from the thread's last reading."""

        with self.lock:
            end = self.local.last + seconds
            self.waits.append(seconds)

        self.arrived.release()
        assert self.gate.wait(5)
        if stop.is_set():
            return

        with self.lock:
            self.time = max(self.time, end)

    def sleeping(self, count: int) -> bool:
        """Whether `count` more sleeps have begun, each waited for up to five seconds."""

        return all(self.arrived.acquire(timeout=5) for _ in range(count))

    def clock(self) -> Clock:
        """This clock as the run takes it."""

        return Clock(now=self.now, sleep=self.sleep)


class JumpingClock:
    """A clock for many threads at once with no real wait: a sleep jumps the time to its end unless the run was stopped, and every reading is logged with the hold the thread is taking, so a test replays what each take saw, in lock order."""

    def __init__(self) -> None:
        self.time = 0.0
        self.lock = threading.Lock()
        self.log: list[tuple[str, str, float | None, float]] = []
        self.local = threading.local()

    def now(self) -> float:
        """The time, logged under the session's name with the reset instant of the hold it is taking, if any."""

        with self.lock:
            self.log.append((self.local.name, "read", self.local.taking, self.time))
            self.local.last = self.time
            return self.time

    def peek(self) -> float:
        """The time as the worker reads its own clock, unlogged, which a hold's reset instant counts from."""

        with self.lock:
            return self.time

    def sleep(self, seconds: float, stop: threading.Event) -> None:
        """Jump the time to the end of the sleep, measured from the session's last reading, unless the run was stopped."""

        if stop.is_set():
            return

        with self.lock:
            self.time = max(self.time, self.local.last + seconds)

    def note(self, kind: str) -> None:
        """Log a moment of the session's own: a wait returned, or the stop."""

        with self.lock:
            self.log.append((self.local.name, kind, None, self.time))

    def advance(self, seconds: float) -> None:
        """Let time pass, as between two requests."""

        with self.lock:
            self.time += seconds

    def clock(self) -> Clock:
        """This clock as the run takes it."""

        return Clock(now=self.now, sleep=self.sleep)


def replayed(
    log: Sequence[tuple[str, str, float | None, float]],
) -> tuple[dict[str, list[bool]], list[str]]:
    """The run hold's rule replayed over the readings in lock order, each take's reading beside the reset instant it took: which take began a pause, and the waits that returned with no reading of their own or with the deadline ahead and no stop yet.

    Every wait reads the clock against the deadline at least once, its last reading the one it
    returned on, so a return with no reading since the session's last is a wait that did nothing.

    A hold whose reset has passed by the take's reading begins nothing, and one within the grain
    of a pause in effect joins it.

    Returns:
        Per session, whether each of its holds began a pause, and the faults.
    """

    deadline = -math.inf
    stopped = False
    began: dict[str, list[bool]] = {}
    last_read: dict[str, tuple[float, float]] = {}
    faults: list[str] = []
    for name, kind, taking, time in log:
        if kind == "stop":
            stopped = True
        elif kind == "returned":
            if name not in last_read:
                faults.append(f"{name} returned at {time} with no reading")
                continue

            read, ahead = last_read.pop(name)
            if not stopped and read < ahead:
                faults.append(f"{name} returned at {read} with the deadline at {ahead}")
        elif taking is None:
            last_read[name] = (time, deadline)
        else:
            stale = taking <= time
            joined = stale or (
                time < deadline and taking <= deadline + RETRY_AFTER_GRAIN
            )
            began.setdefault(name, []).append(not joined)
            if not joined:
                deadline = taking

    return began, faults


def test_one_pause_serves_a_sleeper_a_sender_and_a_hold_mid_pause_and_a_later_deadline_begins_another() -> (
    None
):
    """One pause serves every arrival: its beginner and a sender with no hold of its own both sleep to the deadline, a hold for the same reset joins with no second pause, all are free at the deadline and not before, and only a later end begins another.

    A pause that let a deadline go while in effect would let the next hold for the same reset begin
    a second pause, printed after the reset.
    """

    clock = GatedClock()
    run_hold = RunHold()
    stop = threading.Event()

    def sleeper() -> float | None:
        began = run_hold.take(LONG, clock.clock())
        run_hold.wait(clock.clock(), stop)
        return began

    def sender() -> float:
        run_hold.wait(clock.clock(), stop)
        return clock.now()

    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(sleeper)
        assert clock.sleeping(1)
        two = pool.submit(sender)
        assert clock.sleeping(1)
        joined = run_hold.take(resetting(START + 1985), clock.clock())
        clock.gate.set()
        freed = (one.result(timeout=5), two.result(timeout=5))

    later = run_hold.take(resetting(clock.time + 1800), clock.clock())

    assert (freed, joined, later) == ((2000.0, 2100.0), None, 1800.0)
    assert (clock.waits, clock.time) == ([2000.0, 2000.0], 2100.0)


def test_identical_holds_a_few_ticks_apart_join_one_pause_and_one_past_the_grain_begins_another() -> (
    None
):
    """Two responses with one Retry-After a few ticks apart name one reset: the second joins with no second hold and no extra sleep, while one resetting more than a second past the deadline begins another, slept out by the same waiter.

    Retry-After counts whole seconds, so reset instants within a second of each other are one
    reset. Read to the millisecond, the later arrival would be a second hold in counts and a sleep
    of a few ticks after the first.
    """

    clock = GatedClock()
    run_hold = RunHold()
    stop = threading.Event()

    def sleeper() -> float | None:
        began = run_hold.take(LONG, clock.clock())
        run_hold.wait(clock.clock(), stop)
        return began

    with ThreadPoolExecutor(max_workers=1) as pool:
        one = pool.submit(sleeper)
        assert clock.sleeping(1)
        clock.time += 0.025
        joined = run_hold.take(resetting(clock.time + 2000), clock.clock())
        clock.time += 1.0
        later = run_hold.take(resetting(clock.time + 2000), clock.clock())
        clock.gate.set()
        began = one.result(timeout=5)

    assert (began, joined, later) == (2000.0, None, 2000.0)
    assert clock.waits == pytest.approx([2000.0, 1.025])


@pytest.mark.parametrize(
    "seconds", [0.5, 1.5], ids=["within the grain of the expired deadline", "past it"]
)
def test_a_hold_after_the_pause_ended_begins_its_own_whatever_the_expired_deadline(
    seconds: float,
) -> None:
    """A hold answered to a request sent once a pause ended must begin a pause of its own, with a sleep of its own, though its reset falls within a second of the expired deadline: the grain joins holds to a pause in effect alone.

    Under a quarter-second cap, two consecutive 429s asking half a second each, the second to a
    request sent after the first pause ended, were one hold and one sleep: the second joined the
    expired deadline and its resend went out at once against a route still asking to wait. Asking
    a second and a half each, the control, they were two of each already.
    """

    clock = GatedClock()
    clock.gate.set()
    run_hold = RunHold()
    stop = threading.Event()

    began = []
    for _response in range(2):
        began.append(run_hold.take(resetting(clock.time + seconds), clock.clock()))
        run_hold.wait(clock.clock(), stop)
        clock.time += 0.02

    assert (began, clock.waits) == ([seconds, seconds], [seconds, seconds])


def test_a_hold_after_the_deadline_passed_with_no_reading_to_let_it_go_begins_its_own() -> (
    None
):
    """A hold taken after the deadline passed but before any wait read it, every session mid-request at the reset, must begin its own pause though its reset is within the grain of the stale deadline: the clock tells the pause in effect.

    Told by the kept deadline alone, the hold would join a pause long over, and the resend would
    go out at once.
    """

    clock = GatedClock()
    clock.gate.set()
    run_hold = RunHold()

    first = run_hold.take(resetting(clock.time + 0.5), clock.clock())
    clock.time += 0.52
    second = run_hold.take(resetting(clock.time + 0.5), clock.clock())

    assert (first, second, run_hold.deadline) == (
        0.5,
        pytest.approx(0.5),
        pytest.approx(101.02),
    )


def test_a_hold_whose_reset_has_passed_begins_nothing_and_leaves_the_deadline() -> None:
    """A hold read after its reset instant begins no pause and records nothing, where one naming a reset ahead begins its own.

    Delivered behind a slow sibling or read after the pause it named ended, the reset is over: there
    is nothing to wait, and the request goes out again at once. Taken as a pause of its own, the
    stale hold would be said and counted a second time for one reset, with nothing left to sleep.
    """

    clock = GatedClock()
    clock.gate.set()
    run_hold = RunHold()
    stop = threading.Event()

    stale = run_hold.take(resetting(clock.time - 0.5), clock.clock())
    run_hold.wait(clock.clock(), stop)
    began = run_hold.take(resetting(clock.time + 2), clock.clock())
    run_hold.wait(clock.clock(), stop)
    late = run_hold.take(resetting(clock.time - 0.1), clock.clock())
    ahead = run_hold.take(resetting(clock.time + 0.5), clock.clock())

    assert (stale, began, late, ahead) == (None, 2.0, None, 0.5)
    assert (clock.waits, run_hold.deadline) == ([2.0], pytest.approx(START + 2.5))


def test_the_pause_said_is_the_one_begun_from_the_reading_that_began_it() -> None:
    """The seconds a Held carries come from the reading that began the pause, never a later one: on a clock that moves between readings, a reset ten seconds ahead is said as ten.

    Said from a reading of its own after the take, on a clock moving thirty seconds per reading, the
    same hold came out as twenty seconds past.
    """

    hold = resetting(10.0)

    said = list(begun(RunHold(), hold, FakeClock().clock(), Path("classify.mts")))

    assert said == [Held(hold, 10.0)]


def test_a_later_hold_taken_while_the_waiters_sleep_keeps_every_one_to_the_new_deadline() -> (
    None
):
    """A hold with a later reset taken while the waiters sleep must hold the pause to the new deadline for every one of them: each wakes at the old deadline, reads the new one and sleeps the rest, freed at the new deadline and never at the old.

    A waiter that took its first reading for the whole pause would be out against a live deadline
    moved under its feet.
    """

    clock = GatedClock()
    run_hold = RunHold()
    stop = threading.Event()

    def sleeper() -> float | None:
        began = run_hold.take(LONG, clock.clock())
        run_hold.wait(clock.clock(), stop)
        return began

    def sender() -> float:
        run_hold.wait(clock.clock(), stop)
        return clock.now()

    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(sleeper)
        assert clock.sleeping(1)
        two = pool.submit(sender)
        assert clock.sleeping(1)
        moved = run_hold.take(resetting(clock.time + 3900), clock.clock())
        clock.gate.set()
        freed = (one.result(timeout=5), two.result(timeout=5))

    # Both sleep the first pause, and whichever wakes first sleeps the rest, which the jump spares the other.
    assert (freed, moved) == ((2000.0, 4000.0), 3900.0)
    assert (clock.waits[:2], set(clock.waits[2:])) == ([2000.0, 2000.0], {1900.0})


def test_a_stop_during_a_pause_frees_every_waiter_and_no_later_wait_sleeps() -> None:
    """A stop during a pause ends it for every session at once: each waiter's clock sleep returns, the time stands where it was, and a later arrival sleeps nothing.

    A real clock's sleep returns on stop. The gated one returns when the test opens its gate after
    setting stop, and leaves the time where it was.
    """

    clock = GatedClock()
    run_hold = RunHold()
    stop = threading.Event()

    def sleeper() -> float:
        run_hold.take(LONG, clock.clock())
        run_hold.wait(clock.clock(), stop)
        return clock.now()

    def waiter() -> float:
        run_hold.wait(clock.clock(), stop)
        return clock.now()

    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(sleeper)
        assert clock.sleeping(1)
        two = pool.submit(waiter)
        assert clock.sleeping(1)
        stop.set()
        clock.gate.set()
        freed = (one.result(timeout=5), two.result(timeout=5))

    run_hold.wait(clock.clock(), stop)

    assert (freed, clock.waits) == ((100.0, 100.0), [2000.0, 2000.0])


def test_a_hold_past_the_longest_event_wait_is_slept_in_pieces_none_past_it() -> None:
    """A finite Retry-After past the longest an Event can wait must be slept in pieces no longer than that, the rest read again after each, where one sleep of the whole would raise OverflowError inside the waiter.

    The bound is the one the real sleep takes: an Event not yet set refuses a longer wait before
    it waits at all.
    """

    clock = GatedClock()
    clock.gate.set()
    run_hold = RunHold()
    stop = threading.Event()
    longest = threading.TIMEOUT_MAX

    run_hold.take(resetting(clock.time + 1e10), clock.clock())
    run_hold.wait(clock.clock(), stop)

    assert clock.waits == [longest, 1e10 - longest]
    with pytest.raises(OverflowError):
        pause(longest + 1, stop)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_holds_senders_moves_and_a_stop_across_threads_keep_every_rule(
    seed: int,
) -> None:
    """Many threads taking random holds, sending, letting time pass and stopping, in any interleaving: every wait returns at the deadline as it then stood or after the stop, every thread finishes, and each hold begins or joins a pause as the rule says.

    Each ordered case so far caught one race and missed the next: a seat left taken, a deadline
    let go while in effect, an event cleared under a waiter. A structure with one deadline under
    one lock has no such step, and this is the net under it.
    """

    clock = JumpingClock()
    run_hold = RunHold()
    stop = threading.Event()
    sessions = 6
    steps = 25
    stop_at = random.Random(seed).randrange(steps)
    actual: dict[str, list[bool]] = {}
    interval = sys.getswitchinterval()

    def session(index: int) -> None:
        rng = random.Random(seed * 100 + index)
        name = f"s{index}"
        clock.local.name = name
        clock.local.taking = None
        actual[name] = []
        for step in range(steps):
            if index == 0 and step == stop_at:
                clock.note("stop")
                stop.set()

            op = rng.choice(["hold", "hold", "send", "advance"])
            if op == "advance":
                clock.advance(rng.uniform(0, 3))
                continue

            if op == "hold":
                # The reset instant as the worker stamps it: its own reading of the clock, before the take's, plus the route's ask.
                reset = clock.peek() + rng.choice([0.5, 1.0, 2.0, 2.5, 5.0, 60.0])
                clock.local.taking = reset
                began = run_hold.take(resetting(reset), clock.clock())
                clock.local.taking = None
                actual[name].append(began is not None)

            run_hold.wait(clock.clock(), stop)
            clock.note("returned")

    # Threads switched often, so the interleavings a long interval would hide come up too.
    sys.setswitchinterval(1e-5)
    try:
        with ThreadPoolExecutor(max_workers=sessions) as pool:
            futures = [pool.submit(session, index) for index in range(sessions)]
            for future in futures:
                future.result(timeout=20)
    finally:
        sys.setswitchinterval(interval)

    expected, faults = replayed(clock.log)
    assert faults == []
    assert actual == expected
    assert stop.is_set()

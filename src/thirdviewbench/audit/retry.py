"""The retry settings classify runs under, and the audit's seams around a worker: what its exit means, its run resumed from the group it died on after a doubling wait, and a call the route holds past the cap, which pauses the whole run once."""

import math
import random
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple, Protocol, runtime_checkable

from pydantic import BaseModel

from thirdviewbench.contracts.audit import WorkerFailureKind
from thirdviewbench.contracts.classify import Hold
from thirdviewbench.workers import WorkerError, run_worker

# The exit a worker takes for a command line or an environment it cannot run under, which no rerun of it mends.
EXIT_USAGE = 2

# The doubling stops here: 2 to this power already dwarfs any cap, so the exponent never grows toward a float's limit.
DOUBLINGS = 60

# Retry-After counts whole seconds, so two holds for one reset end up to a second apart, and a hold ending within this of the kept deadline joins it.
RETRY_AFTER_GRAIN = 1.0


def pause(seconds: float, stop: threading.Event) -> None:
    """Wait for `seconds`, or until `stop` is set, whichever comes first."""

    stop.wait(seconds)


def plain(seconds: float) -> str:
    """The seconds as a plain decimal, never in exponent form, which the worker's grammar refuses, and with every digit of the float's shortest spelling: 1e-05 is 0.00001, 60.0 is 60.0."""

    return format(Decimal(repr(seconds)), "f")


class Clock(NamedTuple):
    """Where the run reads time and waits. A test's advances on its own, so no test sleeps."""

    now: Callable[[], float] = time.monotonic
    sleep: Callable[[float, threading.Event], None] = pause


@dataclass(frozen=True)
class Retry:
    """The retry settings, passed through to classify as its flags and applied here to a worker that dies.

    Attributes:
        retries: the retries after the first attempt.
        backoff: the first wait's base, in seconds, doubled per retry.
        cap: the cap on any one wait, in seconds.
        uniform: the pick behind the full jitter, a test's deterministic.
    """

    retries: int = 5
    backoff: float = 1.0
    cap: float = 60.0
    uniform: Callable[[float, float], float] = random.uniform

    def args(self) -> list[str]:
        """The classify flags, as the worker spells them, the seconds as plain decimals."""

        return [
            "--retries",
            str(self.retries),
            "--backoff",
            plain(self.backoff),
            "--backoff-cap",
            plain(self.cap),
        ]

    def wait(self, retry: int) -> float:
        """The wait before retry number `retry`, from 1: a uniform pick from zero to the base doubled per retry before it, within the cap."""

        doubled = self.backoff * 2 ** min(retry - 1, DOUBLINGS)

        return self.uniform(0, min(self.cap, doubled))


@dataclass(frozen=True)
class Answered[Record: BaseModel]:
    """A request group answered whole, with the records any earlier run answered for it before dying, one list per run."""

    index: int
    records: list[Record]
    earlier: list[list[Record]] = field(default_factory=list)


@dataclass(frozen=True)
class Death[Record: BaseModel]:
    """A request group the worker never finished: it died or timed out on it on every run allowed, or refused it, with the records each run answered for it, one list per run, and the calls made before a hold that no record of it carries."""

    index: int
    runs: int
    error: WorkerError
    answered: list[Record] = field(default_factory=list)
    earlier: list[list[Record]] = field(default_factory=list)
    carried: int = 0


@dataclass(frozen=True)
class Notice:
    """A line for stderr from inside a session's work or the walk: a worker that died or timed out and the wait before its next run."""

    text: str


@runtime_checkable
class Holdable(Protocol):
    """A record of a worker that posts to the gateway: the hold the route asked for, None when answered or spent, and the calls made."""

    hold: Hold | None
    attempts: int


@dataclass(frozen=True)
class Held:
    """A hold the route asked for that began the run's pause, said and recorded once. A hold that joined a pause in effect yields nothing."""

    hold: Hold


@dataclass
class RunHold:
    """The run's budget hold: one deadline under one lock, which every session that posts to the gateway waits out through the clock.

    The route's Retry-After counts down to one reset instant in whole seconds, so a hold whose end
    is within a second past the deadline of a pause in effect joins it, and any other hold moves
    the deadline to its end and begins a pause. A waiter reads the clock against the deadline
    under the lock, once per request, and sleeps the rest through the clock outside it, again when
    a later hold moved the deadline meanwhile, until the clock reads the deadline or `stop` ends
    the sleep. Nothing else is kept, no seat, no flag, no event, so no step can leave a waiter
    behind.

    Attributes:
        lock: over the deadline alone, never held across a sleep.
        deadline: the clock reading the latest pause ends at, long passed before the first hold.
    """

    lock: threading.Lock = field(default_factory=threading.Lock)
    deadline: float = -math.inf

    def take(self, hold: Hold, clock: Clock) -> bool:
        """Take a hold the route asked for now. Returns whether it began a pause, False when it joined the one in effect."""

        with self.lock:
            now = clock.now()
            end = now + hold.seconds
            if now < self.deadline and end <= self.deadline + RETRY_AFTER_GRAIN:
                return False

            self.deadline = end
            return True

    def left(self, clock: Clock) -> float:
        """The seconds to the deadline as it stands, read against the clock under the lock."""

        with self.lock:
            return self.deadline - clock.now()

    def wait(self, clock: Clock, stop: threading.Event) -> None:
        """Wait out the pause in effect, if any: sleep the rest through `clock`, again while a later hold moves the deadline, until the clock reads the deadline or `stop` is set.

        Each sleep is clamped to the longest an Event can wait, past which it would raise, and the
        loop reads the rest again after it.
        """

        left = self.left(clock)
        while left > 0 and not stop.is_set():
            clock.sleep(min(left, threading.TIMEOUT_MAX), stop)
            left = self.left(clock)


@dataclass
class Outgoing:
    """The requests of the groups from `start` on, one at a time, each behind the run's hold when the worker posts to the gateway, and a held one sent again after the pause.

    run_worker reads one record before it pulls the next request, so `again()`, called on a held
    record, puts that request out once more before the next one.

    Attributes:
        groups: every request group of the worker run.
        start: the group the run starts at.
        run_hold: the run's hold, waited out before each request, None for a worker that posts nothing to the gateway.
        clock: where the wait reads time and sleeps.
        stop: set once the consumer is gone, after which no request goes out.
        held: whether the last request's record was a hold, so it goes out again.
    """

    groups: Sequence[Sequence[BaseModel]]
    start: int
    run_hold: RunHold | None
    clock: Clock
    stop: threading.Event
    held: bool = False

    def again(self) -> None:
        """Send the last request once more, after the pause: its record was a hold."""

        self.held = True

    def __iter__(self) -> Iterator[BaseModel]:
        """The requests, in order, until `stop` is set."""

        for asked in self.groups[self.start :]:
            for request in asked:
                yield from self.sent(request)

    def sent(self, request: BaseModel) -> Iterator[BaseModel]:
        """The request behind the run's hold, and again after each hold its record reports, until `stop` is set."""

        while True:
            if self.run_hold is not None:
                self.run_hold.wait(self.clock, self.stop)

            if self.stop.is_set():
                return

            yield request
            if not self.held:
                return

            self.held = False


@dataclass
class Carry:
    """The calls made before a hold, kept per request, by its group and its place in the group, until the request's record comes or its group is lost, so the turn's cost and the ramp's pressure count them once."""

    attempts: dict[tuple[int, int], int] = field(default_factory=dict)

    def held(self, record: Holdable, place: tuple[int, int]) -> None:
        """Keep the calls a held record reports before the held one for the request at `place`."""

        self.attempts[place] = self.attempts.get(place, 0) + record.attempts - 1

    def onto[Record: BaseModel](self, record: Record, place: tuple[int, int]) -> Record:
        """The record of the request at `place` with the calls kept for it added to its own, which are then kept no longer."""

        kept = self.attempts.pop(place, 0)
        if kept == 0 or not isinstance(record, Holdable):
            return record

        return record.model_copy(update={"attempts": record.attempts + kept})

    def lost(self, index: int) -> int:
        """The calls kept for the requests of group `index`, which is lost, kept no longer."""

        places = [place for place in self.attempts if place[0] == index]

        return sum(self.attempts.pop(place) for place in places)


def fatal(error: WorkerError) -> bool:
    """Whether the worker's failure ends the run, which no rerun mends: an exit on its usage, or a failure line naming no request."""

    return error.code == EXIT_USAGE or (
        error.report is not None and not error.on_request
    )


def failure_of(error: WorkerError) -> WorkerFailureKind:
    """How the worker failed on a request, as its exit said: a death wrote no failure line, a timeout or a refusal named its kind."""

    if error.report is None:
        return "death"

    if error.report.kind == "timeout":
        return "timeout"

    return "refusal"


def rerun_wait(
    script: Path,
    failure: WorkerFailureKind,
    error: WorkerError,
    deaths: int,
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
) -> Iterator[Notice]:
    """The wait before run number `deaths + 1` of the worker: said first, as a Notice, then slept on `clock` unless `stop` is set."""

    wait = retry.wait(deaths)
    how = "timed out" if failure == "timeout" else "died"
    yield Notice(f"{script.name} {how} ({error}), run {deaths + 1} in {wait:.1f} s")
    clock.sleep(wait, stop)


def begun(
    run_hold: RunHold | None, hold: Hold, clock: Clock, script: Path
) -> Iterator[Held]:
    """The Held to hand on when `hold` begins the run's pause, nothing when it joins the one in effect.

    Raises:
        ValueError: the worker run has no run_hold, so its held record has no pause to wait on.
    """

    if run_hold is None:
        raise ValueError(f"{script.name} wrote a held record with no hold to wait on")

    if run_hold.take(hold, clock):
        yield Held(hold)


def resumed[Record: BaseModel](
    script: Path,
    args: Sequence[str],
    groups: Sequence[Sequence[BaseModel]],
    record: type[Record],
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
    run_hold: RunHold | None,
) -> Iterator[Answered[Record] | Death[Record] | Held | Notice]:
    """Every group's records, in group order, through as many runs of the worker as it takes, until `stop` is set.

    A worker that refuses a group (exit 1, its one JSON line naming the request, kind refused)
    loses that group alone, and the next run starts at the group after it. One that dies any
    other way, a timeout on a request included (the line naming it, kind timeout), is run again
    from the group it died on after `retry.wait`, up to `retry.retries` times in a row on one
    group, and then loses it. Every group is the same size, so a run's records fall into groups by
    count. The records a run answered for the group it then died on ride with that group's final
    outcome, so every record every run answered is handed back exactly once. Once `stop` is set no
    further request goes to the worker, and the run ends on the answers it has.

    A record with its hold set is no answer: the route asked for more than the cap, so the hold
    goes to `run_hold`, which pauses every session until that time, and the same request goes to
    the worker again after. A held record never falls into a group, and the calls it reports
    before the held one ride with the request, onto its record when it comes or onto the group's
    Death, so they are counted once.

    Yields:
        Each group answered, a Death for a group lost, a Held for each hold that began a pause, a
        Notice for each run that died.

    Raises:
        WorkerError: the worker exited EXIT_USAGE or failed outside any request, which no rerun mends.
        ValueError: the worker answered more records than it was asked, or a worker run with no
            run_hold wrote a held record.
    """

    size = len(groups[0]) if groups else 0
    start = 0
    deaths = 0
    earlier: list[list[Record]] = []
    carry = Carry()
    while start < len(groups) and not stop.is_set():
        group: list[Record] = []
        try:
            requests = Outgoing(groups, start, run_hold, clock, stop)
            for answered in run_worker(script, args, requests, record):
                if start == len(groups):
                    raise ValueError(f"{script.name} answered more records than asked")

                place = (start, len(group))
                if isinstance(answered, Holdable) and answered.hold is not None:
                    carry.held(answered, place)
                    yield from begun(run_hold, answered.hold, clock, script)
                    requests.again()
                    continue

                group.append(carry.onto(answered, place))
                if len(group) < size:
                    continue

                yield Answered(start, group, earlier)
                group = []
                earlier = []
                start += 1
                deaths = 0

            return
        except WorkerError as error:
            if fatal(error):
                raise

            if start == len(groups):
                yield Notice(f"{script.name} died after its last answer ({error})")
                return

            failure = failure_of(error)
            if failure == "refusal":
                yield Death(start, deaths + 1, error, group, earlier, carry.lost(start))
                start += 1
                deaths = 0
                earlier = []
                continue

            deaths += 1
            if deaths > retry.retries:
                yield Death(start, deaths, error, group, earlier, carry.lost(start))
                start += 1
                deaths = 0
                earlier = []
                continue

            if group:
                earlier = [*earlier, group]

            yield from rerun_wait(script, failure, error, deaths, retry, clock, stop)

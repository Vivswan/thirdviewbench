"""The retry settings classify runs under, and the audit's seams around a worker: what its exit means, its run resumed from the group it died on after a doubling wait, and a call the route holds past the cap, which pauses the whole run once."""

import math
import random
import threading
import time
from collections import deque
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

# Retry-After counts whole seconds, so the holds for one reset carry instants up to a second apart, and an instant within this past the deadline names the same reset.
RETRY_AFTER_GRAIN = 1.0


def pause(seconds: float, stop: threading.Event) -> None:
    """Wait for `seconds`, or until `stop` is set, whichever comes first."""

    stop.wait(seconds)


def plain(seconds: float) -> str:
    """The seconds as a plain decimal, never in exponent form, which the worker's grammar refuses, and with every digit of the float's shortest spelling: 1e-05 is 0.00001, 60.0 is 60.0."""

    return format(Decimal(repr(seconds)), "f")


class Clock(NamedTuple):
    """Where the run reads the wall clock, against which the workers' reset instants stand, and waits. A test's advances on its own, so no test sleeps."""

    now: Callable[[], float] = time.time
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
    """A request group answered whole, with the records any earlier run answered for it before dying, one list per run, each by place with None where the run left the place unanswered."""

    index: int
    records: list[Record]
    earlier: list[list[Record | None]] = field(default_factory=list)


@dataclass(frozen=True)
class Death[Record: BaseModel]:
    """A request group the worker never finished: it died or timed out on it on every run allowed, or refused it, with the records each run answered for it, one list per run, and the calls made before a hold that no record of it carries."""

    index: int
    runs: int
    error: WorkerError
    answered: list[Record | None] = field(default_factory=list)
    earlier: list[list[Record | None]] = field(default_factory=list)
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
    """A hold the route asked for that began the run's pause, said and recorded once, with the seconds to its reset from the reading that began the pause. A hold that joined a pause in effect yields nothing."""

    hold: Hold
    left: float


@dataclass
class RunHold:
    """The run's budget hold: one deadline under one lock, which every session that posts to the gateway waits out through the clock.

    A hold names the instant the route's budget resets, as the worker read it when the route
    answered, so the holds for one reset carry one instant whenever each is read. Retry-After
    counts whole seconds, so those instants fall within a second of each other: a hold whose
    instant is within the grain past the deadline of a pause in effect, or before it, is that
    reset and joins, a hold whose instant has passed begins nothing, its reset being over, and any
    other hold moves the deadline to its instant and begins a pause. A waiter reads the clock against the deadline
    under the lock, once per request, and sleeps the rest through the clock outside it, again when
    a later hold moved the deadline meanwhile, until the clock reads the deadline or `stop` ends
    the sleep. Nothing else is kept, no seat, no flag, no event, so no step can leave a waiter
    behind.

    Attributes:
        lock: over the deadline alone, never held across a sleep.
        deadline: the reset instant the latest pause ends at, long passed before the first hold.
    """

    lock: threading.Lock = field(default_factory=threading.Lock)
    deadline: float = -math.inf

    def take(self, hold: Hold, clock: Clock) -> float | None:
        """Take a hold the route asked for. Returns the seconds to its reset when it began a pause, None when it began nothing.

        The seconds come from the reading that decided it. A hold whose reset has passed begins
        nothing, leaving the deadline as it is and the request to go out again at once, and so
        does one whose reset is the pause's in effect.
        """

        with self.lock:
            now = clock.now()
            if hold.reset_at <= now:
                return None

            if (
                now < self.deadline
                and hold.reset_at <= self.deadline + RETRY_AFTER_GRAIN
            ):
                return None

            self.deadline = hold.reset_at
            return hold.reset_at - now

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


# A request's place: its group and its position in the group.
type Place = tuple[int, int]


@dataclass(frozen=True)
class Pacing:
    """What paces a worker's requests: how many are unanswered at once, the worker's own --window, and the run's hold they wait behind, None for a worker that posts nothing to the gateway."""

    window: int = 1
    run_hold: RunHold | None = None


@dataclass
class Outgoing:
    """The requests of the groups without an outcome yet, in order, each behind the run's hold when the worker posts to the gateway, a held one sent again after the pause, and each place kept in the order sent, so each record read is laid at its place.

    Attributes:
        groups: every request group of the worker run.
        run_hold: the run's hold, waited out before each request, None for a worker that posts nothing to the gateway.
        clock: where the wait reads time and sleeps.
        stop: set once the consumer is gone, after which no request goes out.
        queue: the places still to send, a held one put back at the front.
        sent: the places sent whose records are still to come, in the order sent.
        log: every place sent this run, in order, so a failure line's request number names its place.
    """

    groups: Sequence[Sequence[BaseModel]]
    run_hold: RunHold | None
    clock: Clock
    stop: threading.Event
    queue: deque[Place] = field(default_factory=deque)
    sent: deque[Place] = field(default_factory=deque)
    log: list[Place] = field(default_factory=list)

    def again(self, place: Place) -> None:
        """Send the request at `place` once more, next, after the pause: its record was a hold."""

        self.queue.appendleft(place)

    def __iter__(self) -> Iterator[BaseModel]:
        """This source, asked again after each answer while any is outstanding."""

        return self

    def __next__(self) -> BaseModel:
        """The next request, in order, behind the run's hold.

        Raises:
            StopIteration: nothing now: the queue is empty, `stop` is set, or a pause is in effect while answers are outstanding. Those are read first, so no thread sleeps with a hold unread behind it, and a hold among them joins the pause.
        """

        if not self.queue or self.stop.is_set():
            raise StopIteration

        if self.run_hold is not None:
            if self.sent:
                # One reading while answers are outstanding: a pause in effect means they are read first, none means this request goes now, and no sleep either way.
                if self.run_hold.left(self.clock) > 0:
                    raise StopIteration
            else:
                self.run_hold.wait(self.clock, self.stop)
                if self.stop.is_set():
                    raise StopIteration

        place = self.queue.popleft()
        self.sent.append(place)
        self.log.append(place)
        return self.groups[place[0]][place[1]]


def outgoing(
    groups: Sequence[Sequence[BaseModel]],
    start: int,
    settled: set[int],
    run_hold: RunHold | None,
    clock: Clock,
    stop: threading.Event,
) -> Outgoing:
    """The requests of one worker run: every group from `start` on without an outcome, in order."""

    places = [
        (index, position)
        for index in range(start, len(groups))
        if index not in settled
        for position in range(len(groups[index]))
    ]

    return Outgoing(groups, run_hold, clock, stop, deque(places))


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


@dataclass
class Progress[Record: BaseModel]:
    """Where the runs of one worker stand: the first group without an outcome, the deaths in a row since it last moved, each group's runs, what earlier runs answered for an open group, the outcomes waiting their turn, and the calls carried past a hold.

    Attributes:
        groups: every request group of the worker.
        start: the first group without an outcome handed on.
        deaths: the runs in a row that died while `start` stood.
        runs: per group, the worker runs that sent it, a run that died on a group ahead of it included.
        earlier: per group still open, the records each earlier run answered for it, one list per run.
        outcomes: the groups answered or lost, waiting for every group before them.
        carry: the calls made before a hold, per request.
    """

    groups: Sequence[Sequence[BaseModel]]
    start: int = 0
    deaths: int = 0
    runs: dict[int, int] = field(default_factory=dict)
    earlier: dict[int, list[list[Record | None]]] = field(default_factory=dict)
    outcomes: dict[int, Answered[Record] | Death[Record]] = field(default_factory=dict)
    carry: Carry = field(default_factory=Carry)

    @property
    def pending(self) -> bool:
        """Whether a group is still without an outcome handed on."""

        return self.start < len(self.groups)

    def requests(
        self, run_hold: RunHold | None, clock: Clock, stop: threading.Event
    ) -> Outgoing:
        """The requests of the next worker run: every group from `start` on without an outcome, in order."""

        return outgoing(
            self.groups, self.start, set(self.outcomes), run_hold, clock, stop
        )

    def answered(self, index: int, records: list[Record]) -> None:
        """Keep group `index` as answered whole by this run, with what earlier runs answered for it."""

        self.outcomes[index] = Answered(index, records, self.earlier.pop(index, []))

    def lost(
        self, index: int, error: WorkerError, partial: list[Record | None]
    ) -> None:
        """Keep group `index` as lost to `error`, with the records this run and earlier runs answered for it and the calls carried past a hold."""

        self.outcomes[index] = Death(
            index,
            self.runs.get(index, 1),
            error,
            partial,
            self.earlier.pop(index, []),
            self.carry.lost(index),
        )

    def refused(self, error: WorkerError, log: Sequence[Place]) -> int:
        """The group the worker refused: the one holding the request its failure line names by number, else the first without an outcome."""

        line = error.report.line if error.report is not None else None
        if line is None or not 1 <= line <= len(log):
            return self.start

        return log[line - 1][0]

    def died(
        self,
        error: WorkerError,
        failure: WorkerFailureKind,
        log: Sequence[Place],
        partials: dict[int, list[Record | None]],
        retries: int,
    ) -> bool:
        """Take a worker exit on a request: a refusal loses the request's group, a death counts against the first group and loses it past `retries`, and every other group's records this run ride to its next run. Returns whether the next run waits first."""

        for index in {place[0] for place in log}:
            self.runs[index] = self.runs.get(index, 0) + 1

        if failure == "refusal":
            index = self.refused(error, log)
            self.lost(index, error, partials.pop(index, []))
        else:
            self.deaths += 1
            if self.deaths > retries:
                self.lost(self.start, error, partials.pop(self.start, []))

        for index, partial in partials.items():
            self.earlier.setdefault(index, []).append(partial)

        return failure != "refusal" and self.deaths <= retries

    def interrupted(self) -> Iterator[Answered[Record] | Death[Record]]:
        """Every outcome waiting its turn, in group order, the groups still open skipped, for a run that stops here: each record stands for the resume, which reads turns by uuid, and the open groups are asked again."""

        for index in sorted(self.outcomes):
            yield self.outcomes.pop(index)

    def handed(self) -> Iterator[Answered[Record] | Death[Record]]:
        """The outcomes in group order as far as they go, the first group without one moved past them and the deaths in a row reset."""

        while self.start in self.outcomes:
            yield self.outcomes.pop(self.start)
            self.start += 1
            self.deaths = 0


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
    """The Held to hand on when `hold` begins the run's pause, with the seconds to the reset as the take read them, nothing when it joins the one in effect or names a reset that has passed.

    Raises:
        ValueError: the worker run has no run_hold, so its held record has no pause to wait on.
    """

    if run_hold is None:
        raise ValueError(f"{script.name} wrote a held record with no hold to wait on")

    left = run_hold.take(hold, clock)
    if left is not None:
        yield Held(hold, left)


def in_order[Record: BaseModel](records: dict[int, Record]) -> list[Record]:
    """A whole group's records this run, by their places."""

    return [records[position] for position in sorted(records)]


def positioned[Record: BaseModel](
    records: dict[int, Record], size: int
) -> list[Record | None]:
    """A group's records this run at their places among `size`, None where the run left a place unanswered, so a later view's record never stands for an earlier view's."""

    return [records.get(position) for position in range(size)]


def resumed[Record: BaseModel](
    script: Path,
    args: Sequence[str],
    groups: Sequence[Sequence[BaseModel]],
    record: type[Record],
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
    pacing: Pacing,
) -> Iterator[Answered[Record] | Death[Record] | Held | Notice]:
    """Every group's records, in group order, through as many runs of the worker as it takes, until `stop` is set.

    Up to `pacing.window` requests are unanswered at once, so groups complete in any order and each is
    handed on in its turn, after every group before it. A worker that refuses a request (exit 1,
    its one JSON line naming the request, kind refused) loses that request's group alone, and the
    next run sends every other group without an outcome again. One that dies any other way, a
    timeout on a request included (the line naming it, kind timeout), is run again over those
    groups after `retry.wait`, up to `retry.retries` times in a row while the first of them stands
    unanswered, and then loses that first group. The records a run answered for a group it then
    died on ride with that group's final outcome, so every record every run answered is handed back
    exactly once. Once `stop` is set no further request goes to the worker, and the run ends on the
    answers it has, every group answered handed on in group order, past any group still open,
    whether the worker ran on or the same interrupt reached it.

    A record with its hold set is no answer: the route asked for more than the cap, so the hold
    goes to `pacing.run_hold`, which pauses every session until the reset instant it names, and the
    same request goes to the worker again after. Every answer outstanding is read before a request
    waits on a pause, so a hold among them joins it. A held record never falls into a group, and the
    calls it reports before the held one ride with the request, onto its record when it comes or
    onto the group's Death, so they are counted once.

    Yields:
        Each group answered, a Death for a group lost, a Held for each hold that began a pause, a
        Notice for each run that died.

    Raises:
        WorkerError: the worker exited EXIT_USAGE or failed outside any request, which no rerun mends.
        ValueError: the worker answered more records than it was asked, or a worker run with no
            run hold wrote a held record.
    """

    progress: Progress[Record] = Progress(groups)
    while progress.pending and not stop.is_set():
        answered: dict[int, dict[int, Record]] = {}
        requests = progress.requests(pacing.run_hold, clock, stop)
        try:
            for got in run_worker(script, args, requests, record, pacing.window):
                if not requests.sent:
                    raise ValueError(f"{script.name} answered more records than asked")

                place = requests.sent.popleft()
                if isinstance(got, Holdable) and got.hold is not None:
                    progress.carry.held(got, place)
                    yield from begun(pacing.run_hold, got.hold, clock, script)
                    requests.again(place)
                    continue

                index = place[0]
                answered.setdefault(index, {})[place[1]] = progress.carry.onto(
                    got, place
                )
                if len(answered[index]) < len(groups[index]):
                    continue

                progress.answered(index, in_order(answered.pop(index)))
                yield from progress.handed()

            break
        except WorkerError as error:
            if fatal(error):
                raise

            if not progress.pending:
                yield Notice(f"{script.name} died after its last answer ({error})")
                return

            failure = failure_of(error)
            partials = {
                index: positioned(records, len(groups[index]))
                for index, records in answered.items()
            }
            waits = progress.died(error, failure, requests.log, partials, retry.retries)
            yield from progress.handed()
            if waits:
                yield from rerun_wait(
                    script, failure, error, progress.deaths, retry, clock, stop
                )

    # A run that stops here hands on every group answered past any group still open, whether the worker ran on or died of the same interrupt.
    yield from progress.interrupted()

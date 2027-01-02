"""The audit's seams around a worker: what its exit means, its run resumed from the group it died on after a doubling wait, and a call the route holds past the cap, which pauses the whole run once.

A worker is a runner: requests in, its records out in request order, up to a window of them at
once. A bun worker runs as a subprocess through worker_runner(); the classify call is a runner
of its own in thirdviewbench.data.audit.call.classify.
"""

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from typing import NamedTuple, Protocol, runtime_checkable

from pydantic import BaseModel

from thirdviewbench.contracts.audit import WorkerFailureKind
from thirdviewbench.contracts.classify import Hold
from thirdviewbench.data.audit.call.parallel import Pressure
from thirdviewbench.retry import RETRY_AFTER_GRAIN, Retry
from thirdviewbench.workers import ProtocolError, WorkerError, exit_words, run_worker

# The exit a worker takes for a command line or an environment it cannot run under, which no rerun of it mends.
EXIT_USAGE = 2

# What answers a run's requests: the records in request order, up to `window` at once, a source that has nothing now asked again after each answer while any is outstanding;
# None in a request's turn when the run's stop, or the halt a refusal puts on its window, left it unanswered.
type Runner[Record: BaseModel] = Callable[
    [Iterable[BaseModel], int], Iterator[Record | None]
]


def pause(seconds: float, stop: threading.Event) -> None:
    """Wait for `seconds`, or until `stop` is set, whichever comes first."""

    stop.wait(seconds)


class Clock(NamedTuple):
    """Where the run reads the wall clock, against which the workers' reset instants stand, and waits. A test's advances on its own, so no test sleeps."""

    now: Callable[[], float] = time.time
    sleep: Callable[[float, threading.Event], None] = pause


@dataclass(frozen=True)
class Answered[Record: BaseModel]:
    """A request group answered whole, with the records any earlier run answered for it before dying, one list per run, each by place with None where the run left the place unanswered."""

    index: int
    records: list[Record]
    earlier: list[list[Record | None]] = field(default_factory=list)


class RunnerRefusalError(Exception):
    """A refusal a call raises for one request, which ends its run: resumed() hands on every group answered before it, so a paid call reaches its record, then lets it propagate to the caller, which names the request's place."""


@dataclass(frozen=True)
class Death[Record: BaseModel]:
    """A request group the worker never finished: dead or timed out on every run allowed, or refused as one it could not read, with the records each run answered for it, one list per run, and the calls made before a hold no record of it carries."""

    index: int
    runs: int
    error: WorkerError
    answered: list[Record | None] = field(default_factory=list)
    earlier: list[list[Record | None]] = field(default_factory=list)
    carried: int = 0


@dataclass(frozen=True)
class Carried:
    """The calls made before a hold for a request group the run stopped on: no record will carry them now, so they are handed back once, for the tally alone."""

    index: int
    calls: int


@dataclass(frozen=True)
class Notice:
    """A line said once on stderr from a session's work or the walk: a worker's exit by the worker, the kind and the exit code, never its stderr, which may quote a reply, the wait before its next run when one follows, or a turn the walk kept."""

    said: str


@dataclass(frozen=True)
class Called:
    """One call the route answered or held, handed up as its record is read, so the flight's ramp counts it in the window it fell in.

    What the route said of it: answered first time, answered after a retry or with another
    failure, refused with a 429, or held past the cap.
    """

    pressure: Pressure


@runtime_checkable
class Statused(Protocol):
    """A failure the route answered with, read for its status alone."""

    @property
    def status(self) -> int | None: ...


@runtime_checkable
class Routed(Protocol):
    """A record of a worker that posts to the endpoint, read for what the route said of the call: the attempts it took and the failure it ended in, None when answered."""

    @property
    def attempts(self) -> int: ...

    @property
    def failure(self) -> Statused | None: ...


def heard(record: Routed) -> Pressure:
    """What one record said of the route: a rate limit for a failure on 429, a retry for any other failure or more than one attempt, else nothing."""

    failure = record.failure
    if failure is not None and failure.status == HTTPStatus.TOO_MANY_REQUESTS:
        return "rate_limited"

    if failure is not None or record.attempts > 1:
        return "retried"

    return "none"


@runtime_checkable
class Holdable(Protocol):
    """A record of a worker that posts to the endpoint: the hold the route asked for, None when answered or spent, and the calls made."""

    hold: Hold | None
    attempts: int


@dataclass(frozen=True)
class Held:
    """A hold the route asked for that began the run's pause, said and recorded once, with the seconds to its reset from the reading that began the pause. A hold that joined a pause in effect yields nothing."""

    hold: Hold
    left: float


@dataclass
class RunHold:
    """The run's budget hold: one deadline under one lock, which every session that posts to the endpoint waits out through the clock.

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


def every_send(place: Place) -> bool:
    """The send hook when nothing is budgeted: every request goes out."""

    del place
    return True


def no_resolution(place: Place, record: object) -> None:
    """The record hook when nothing is budgeted: a record read resolves nothing."""

    del place, record


def no_run_end() -> None:
    """The run hook when nothing is budgeted: a run's end settles nothing."""


@dataclass(frozen=True)
class Pacing[Record: BaseModel]:
    """What paces a worker's requests and its answers: how many requests are unanswered at once, the worker's own --window; the run's hold they wait behind, None for a worker that posts nothing to the endpoint; and where each record goes as it is read.

    Attributes:
        window: the requests unanswered at once.
        run_hold: the run's hold, waited out before each request.
        arrived: called with each record's place and the record the moment it is read, a held record excepted, before its group's turn among the outcomes; None when the outcomes' order serves.
        before_send: asked with each request's place before it goes out, a rerun's and a re-send after a hold included, whether it may; always yes when nothing is budgeted.
            A caller that budgets its calls authorizes each send here, and a no ends the run's sends: the replies outstanding are drained and the groups still open handed back as an interrupt hands them.
        resolved: called with each record's place and the record the moment it is read, a held record included and before anything else is done with it, so a caller that budgets its calls resolves the send it answers; nothing when nothing is budgeted.
        run_ended: called when each worker run ends, whole or dead, before any rerun sends, so a caller that budgets its calls resolves the run's sends that got no record as lost; nothing when nothing is budgeted.
    """

    window: int = 1
    run_hold: RunHold | None = None
    arrived: Callable[[Place, Record], None] | None = None
    before_send: Callable[[Place], bool] = every_send
    resolved: Callable[[Place, Record], None] = no_resolution
    run_ended: Callable[[], None] = no_run_end

    def arrive(self, place: Place, record: Record) -> None:
        """Hand the record read at `place` to `arrived`, when the caller set one, before its group's turn."""

        if self.arrived is not None:
            self.arrived(place, record)


@dataclass
class Outgoing:
    """The requests of the groups without an outcome yet, in order, each behind the run's hold when the worker posts to the endpoint, a held one sent again after the pause, and each place kept in the order sent, so each record read is laid at its place.

    Attributes:
        groups: every request group of the worker run.
        run_hold: the run's hold, waited out before each request, None for a worker that posts nothing to the endpoint.
        clock: where the wait reads time and sleeps.
        stop: set once the consumer is gone, after which no request goes out.
        before_send: asked with each request's place before it goes out, whether it may; always yes when nothing is budgeted.
        queue: the places still to send, a held one put back at the front.
        sent: the places sent whose records are still to come, in the order sent.
        log: every place sent this run, in order, so a failure line's request number names its place.
        refused: set once before_send said no: nothing more goes out this run or after, whatever the queue holds.
    """

    groups: Sequence[Sequence[BaseModel]]
    run_hold: RunHold | None
    clock: Clock
    stop: threading.Event
    before_send: Callable[[Place], bool] = every_send
    queue: deque[Place] = field(default_factory=deque)
    sent: deque[Place] = field(default_factory=deque)
    log: list[Place] = field(default_factory=list)
    refused: bool = False

    def taken(self, name: str) -> Place:
        """The place of the next record read, the earliest request sent and unanswered.

        Raises:
            ProtocolError: the worker named `name` answered more records than it was asked.
        """

        if not self.sent:
            raise ProtocolError(f"{name} answered more records than asked")

        return self.sent.popleft()

    def again(self, place: Place) -> None:
        """Send the request at `place` once more, next, after the pause: its record was a hold."""

        self.queue.appendleft(place)

    def __iter__(self) -> Iterator[BaseModel]:
        """This source, asked again after each answer while any is outstanding."""

        return self

    def __next__(self) -> BaseModel:
        """The next request, in order, behind the run's hold, once `before_send` says it may go when set.

        Raises:
            StopIteration: nothing now: the queue is empty, `stop` is set, a send was refused, or a pause is in effect while answers are outstanding.
                Those are read first, so no thread sleeps with a hold unread behind it, and a hold among them joins the pause.
        """

        if not self.queue or self.stop.is_set() or self.refused:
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

        if not self.before_send(self.queue[0]):
            self.refused = True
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
    before_send: Callable[[Place], bool],
) -> Outgoing:
    """The requests of one worker run: every group from `start` on without an outcome, in order, `before_send` asked before each goes out when set."""

    places = [
        (index, position)
        for index in range(start, len(groups))
        if index not in settled
        for position in range(len(groups[index]))
    ]

    return Outgoing(groups, run_hold, clock, stop, before_send, deque(places))


@dataclass
class Carry:
    """The calls made before a hold, kept per request, by its group and its place in the group, until the request's record comes or its group is lost, so the turn's cost and the ramp's pressure count them once."""

    attempts: dict[tuple[int, int], int] = field(default_factory=dict)

    def held(self, record: Holdable, place: tuple[int, int]) -> None:
        """Keep the calls a held record reports before the held one for the request at `place`; a hold on a first attempt keeps nothing, so no zero is carried."""

        kept = self.attempts.get(place, 0) + record.attempts - 1
        if kept:
            self.attempts[place] = kept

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
        self,
        run_hold: RunHold | None,
        clock: Clock,
        stop: threading.Event,
        before_send: Callable[[Place], bool],
    ) -> Outgoing:
        """The requests of the next worker run: every group from `start` on without an outcome, in order, `before_send` asked before each goes out when set."""

        return outgoing(
            self.groups,
            self.start,
            set(self.outcomes),
            run_hold,
            clock,
            stop,
            before_send,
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

    def interrupted(self) -> Iterator[Answered[Record] | Death[Record] | Carried]:
        """Every outcome waiting its turn, in group order, the groups still open skipped, for a run that stops here, and last the calls carried past a hold for any open group.

        Each record stands for the resume, which reads turns by uuid, and the open groups are
        asked again.
        """

        for index in sorted(self.outcomes):
            yield self.outcomes.pop(index)

        for index in sorted({place[0] for place in self.carry.attempts}):
            yield Carried(index, self.carry.lost(index))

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


def worker_runner[Record: BaseModel](
    script: Path, args: Sequence[str | Path], record: type[Record]
) -> Runner[Record]:
    """The bun worker at `script` as a runner: each run of it a process under `args`, the requests to its stdin and its records of `record` back, up to the window at once."""

    def run(requests: Iterable[BaseModel], window: int) -> Iterator[Record]:
        return run_worker(script, args, requests, record, window)

    return run


def rerun_wait(
    name: str,
    failure: WorkerFailureKind,
    error: WorkerError,
    deaths: int,
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
) -> Iterator[Notice]:
    """The wait before run number `deaths + 1` of the worker named `name`: said first, as a Notice, then slept on `clock` unless `stop` is set."""

    wait = retry.wait(deaths)
    words = exit_words(name, failure, error.code)
    yield Notice(said=f"{words}, run {deaths + 1} in {wait:.1f} s")
    clock.sleep(wait, stop)


def begun(
    run_hold: RunHold | None, hold: Hold, clock: Clock, name: str
) -> Iterator[Held]:
    """The Held to hand on when `hold` begins the run's pause, with the seconds to the reset as the take read them, nothing when it joins the one in effect or names a reset that has passed.

    Raises:
        ProtocolError: the run of the worker named `name` has no run_hold, so its held record has no pause to wait on.
    """

    if run_hold is None:
        raise ProtocolError(f"{name} wrote a held record with no hold to wait on")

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
    runner: Runner[Record],
    name: str,
    groups: Sequence[Sequence[BaseModel]],
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
    pacing: Pacing[Record],
) -> Iterator[Answered[Record] | Death[Record] | Carried | Held | Notice | Called]:
    """Every group's records, in group order, through as many runs of `runner`, the worker named `name`, as it takes, until `stop` is set.

    Up to `pacing.window` requests are unanswered at once, so groups complete in any order and each is
    handed on in its turn, after every group before it. A worker that refuses a request it cannot
    read (exit 1, its one JSON line naming the request, kind refused) loses that request's group
    alone, and the next run sends every other group without an outcome again; a reply the worker
    cannot use is no refusal but the request's own failed record, handed on with its group. One
    that dies any other way, a timeout on a request included (the line naming it, kind timeout),
    is run again over those groups after `retry.wait`, up to `retry.retries` times in a row while
    the first of them stands unanswered, and then loses that first group. The records a run answered for a group it then
    died on ride with that group's final outcome, so every record every run answered is handed back
    exactly once. Once `stop` is set no further request goes to the worker, and the run ends on the
    answers it has, every group answered handed on in group order, past any group still open,
    whether the worker ran on or the same interrupt reached it.

    A record with its hold set is no answer: the route asked for more than the cap, so the hold
    goes to `pacing.run_hold`, which pauses every session until the reset instant it names, and the
    same request goes to the worker again after. Every answer outstanding is read before a request
    waits on a pause, so a hold among them joins it. A held record never falls into a group, and the
    calls it reports before the held one ride with the request, onto its record when it comes or
    onto the group's Death, so they are counted once. Every record of a worker that posts to the
    endpoint is handed up as a Called the moment it is read, a held one as "held" whether or not
    it began the pause, so the ramp counts calls as they end and never twice.

    Each record goes to `pacing.arrived`, when set, the moment it is read and before its group's
    turn, so a caller that keeps answers as they come has every one the worker wrote before any
    wait or any death ahead of it in the order; the outcomes handed on are the same as without it.

    Yields:
        A Called for each record read of a worker that posts, each group answered, a Death for a
        group lost, a Held for each hold that began a pause, a Notice for each run that died, and
        when the run stops a Carried for each open group's calls made before a hold.

    Raises:
        WorkerError: the worker exited EXIT_USAGE or failed outside any request, which no rerun mends.
        ProtocolError: the worker answered more records than it was asked, or a worker run with no
            run hold wrote a held record.
    """

    progress: Progress[Record] = Progress(groups)
    refused = False
    while progress.pending and not stop.is_set() and not refused:
        answered: dict[int, dict[int, Record]] = {}
        requests = progress.requests(pacing.run_hold, clock, stop, pacing.before_send)
        try:
            for got in runner(requests, pacing.window):
                place = requests.taken(name)
                if got is None:
                    # The run's stop left the request unanswered: it stays the rerun's, and the answers behind it stand; its send stays open until the run's end resolves it as lost.
                    requests.again(place)
                    continue

                pacing.resolved(place, got)
                if isinstance(got, Holdable) and got.hold is not None:
                    progress.carry.held(got, place)
                    yield Called("held")
                    yield from begun(pacing.run_hold, got.hold, clock, name)
                    requests.again(place)
                    continue

                if isinstance(got, Routed):
                    yield Called(heard(got))
                answer = progress.carry.onto(got, place)
                # Before its group's turn, so a caller that keeps answers has this one whatever stands ahead of it.
                pacing.arrive(place, answer)
                index = place[0]
                answered.setdefault(index, {})[place[1]] = answer
                if len(answered[index]) < len(groups[index]):
                    continue

                progress.answered(index, in_order(answered.pop(index)))
                yield from progress.handed()

            refused = requests.refused
            break
        except RunnerRefusalError:
            # The call refused a request: every group answered so far is handed on past the open ones, so no paid call is lost, and the refusal goes to the caller.
            yield from progress.interrupted()
            raise
        except WorkerError as error:
            pacing.run_ended()
            if fatal(error):
                raise

            if not progress.pending:
                words = exit_words(name, error.failure, error.code)
                yield Notice(said=f"{words}, after its last answer")
                return

            failure = error.failure
            partials = {
                index: positioned(records, len(groups[index]))
                for index, records in answered.items()
            }
            waits = progress.died(error, failure, requests.log, partials, retry.retries)
            yield from progress.handed()
            if waits:
                yield from rerun_wait(
                    name, failure, error, progress.deaths, retry, clock, stop
                )

    # A run that stops here hands on every group answered past any group still open, whether the worker ran on or died of the same interrupt.
    pacing.run_ended()
    yield from progress.interrupted()

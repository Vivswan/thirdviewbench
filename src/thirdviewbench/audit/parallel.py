"""The sessions worked several at a time, each in a thread of its own, their outcomes and what the walk hands back on the way handed to one consumer as they come, the number in flight ramped by what the route answers."""

import signal
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from queue import Queue
from types import FrameType
from typing import Literal

from thirdviewbench.audit.walk import Session

# What an outcome says of the route: nothing, a call that needed a retry, or a call that failed on a rate limit.
Pressure = Literal["none", "retried", "rate_limited"]


@dataclass
class Ramp:
    """The sessions in flight at once, ramped by the route's answers.

    Raised by one at each session that ends having seen no pressure of its own, halved when a call
    fails on a rate limit, never past the cap.

    Attributes:
        target: the sessions to have in flight now.
        cap: the most the target reaches.
        pressed: the sessions in flight, by key, that saw a retry or a rate limit.
        peak: the most sessions in flight at once so far.
    """

    target: int
    cap: int
    pressed: set[object] = field(default_factory=set)
    peak: int = 0

    def __post_init__(self) -> None:
        """Refuse a target below one or above the cap, which would start more sessions than the pool has threads for."""

        if not 1 <= self.target <= self.cap:
            raise ValueError(
                f"a ramp runs from 1 to its cap, not {self.target} to {self.cap}"
            )

    def pressed_by(self, key: object, pressure: Pressure) -> str | None:
        """Take one outcome's pressure for the session under `key`. Returns the line to say when the target changed."""

        if pressure == "none":
            return None

        self.pressed.add(key)
        if pressure == "retried":
            return None

        halved = max(1, self.target // 2)
        if halved == self.target:
            return None

        self.target = halved
        return f"parallel {self.target}: halved, a call failed on a rate limit"

    def session_ended(self, key: object) -> str | None:
        """Take the end of the session under `key`. Returns the line to say when the target changed."""

        if key in self.pressed:
            self.pressed.discard(key)
            return None

        if self.target >= self.cap:
            return None

        self.target += 1
        return f"parallel {self.target}: raised, a session ended with no retry"


@dataclass(frozen=True)
class Ended:
    """A session's end, with the error that ended it early when one did."""

    error: BaseException | None


@dataclass(frozen=True)
class Walked:
    """The walk's answer to one demand: the next session, or None once the walk is spent."""

    session: Session | None


@dataclass(frozen=True)
class Said[Aside]:
    """What the walk handed back on the way to its next session, passed to the consumer as it comes."""

    aside: Aside


@dataclass(frozen=True)
class WalkFailed:
    """The walk's end on an error, kept for the raise."""

    error: Exception


# The mark a session's thread leaves on the queue once its work is over, however it ended.
OVER = Ended(None)

# What reaches the consumer's queue: a session's outcome or end, or the walk's answer or aside.
type Event[Outcome, Aside] = (
    tuple[Session, Outcome | Ended] | Walked | Said[Aside] | WalkFailed
)

# What a session's work takes: the session, and the event set once the consumer is gone.
type Work[Outcome] = Callable[[Session, threading.Event], Iterator[Outcome]]


def say(text: str) -> None:
    """One line on stderr, written from the consuming thread alone."""

    print(text, file=sys.stderr)


def worked[Outcome, Aside](
    session: Session,
    work: Work[Outcome],
    events: Queue[Event[Outcome, Aside]],
    stop: threading.Event,
) -> None:
    """One session's work on its own thread: every outcome onto the queue, then the mark that it is over. An error stays with the thread's future.

    The work ends on its own once `stop` is set, asking its workers for nothing more and handing on
    what they answered, so an answer already received is never dropped.
    """

    try:
        for outcome in work(session, stop):
            events.put((session, outcome))
    finally:
        events.put((session, OVER))


def next_session[Outcome, Aside](
    sessions: Iterator[Session | Aside], events: Queue[Event[Outcome, Aside]]
) -> Session | None:
    """The walk's next session, or None once it is spent, every aside before it put on the queue as it comes."""

    for handed in sessions:
        if isinstance(handed, Session):
            return handed

        events.put(Said(handed))

    return None


def walked[Outcome, Aside](
    sessions: Iterator[Session | Aside],
    demand: Queue[bool],
    events: Queue[Event[Outcome, Aside]],
) -> None:
    """The walk on a thread of its own: one session per True demand, so the consumer keeps draining while a log is read. A False demand ends it."""

    # Whatever ends the walk ends new starts alone, so the sessions in flight keep their records.
    while demand.get():
        try:
            session = next_session(sessions, events)
        except Exception as error:
            events.put(WalkFailed(error))
            return

        events.put(Walked(session))
        if session is None:
            return


@dataclass
class Flight[Outcome, Aside]:
    """The sessions in flight: the walk they are pulled from, the work each runs, and the first error, which stops new starts.

    Attributes:
        sessions: the walk, pulled one session at a time, on its own thread, only when there is room, with what it hands back on the way.
        work: one session's outcomes, run on a thread of its own.
        pressure: what one outcome says of the route, which moves the ramp.
        ramp: the sessions in flight, read for its target and written for its peak.
        walk_stop: set on the first error, the interrupt, or the consumer's leaving, so the walk ends with the run, a wait of its own included.
        events: every session's outcomes and ends and the walk's answers and asides, in the order they came.
        demand: the walk's orders, one True per session wanted, a False to end it.
        futures: the thread of each session in flight, by the session object's id.
        stop: set once the consumer is gone or interrupted, so the threads ask their workers for nothing more. After an error the sessions in flight end on their own.
        parked: a session the walk handed out while the ramp had no room for it yet.
        asked: whether a demand is out that the walk has not answered.
        exhausted: whether the walk is spent.
        interrupted: whether the user interrupted the run, which ends it once the queue is drained.
        halted: the first error a session or the walk ended on.
    """

    sessions: Iterator[Session | Aside]
    work: Work[Outcome]
    pressure: Callable[[Outcome], Pressure]
    ramp: Ramp
    walk_stop: threading.Event
    events: Queue[Event[Outcome, Aside]] = field(default_factory=Queue)
    demand: Queue[bool] = field(default_factory=Queue)
    futures: dict[int, Future[None]] = field(default_factory=dict)
    stop: threading.Event = field(default_factory=threading.Event)
    parked: Session | None = None
    asked: bool = False
    exhausted: bool = False
    interrupted: bool = False
    halted: BaseException | None = None

    @property
    def running(self) -> int:
        """The sessions in flight now."""

        return len(self.futures)

    @property
    def room(self) -> bool:
        """Whether another session may start: nothing has halted or interrupted the run and the ramp's target is not reached."""

        return (
            self.halted is None
            and not self.interrupted
            and self.running < self.ramp.target
        )

    @property
    def pending(self) -> bool:
        """Whether anything is still to come: a session in flight, a demand out, or a session parked that may still start."""

        return self.running > 0 or self.asked or (self.parked is not None and self.room)

    # The signal module fixes a handler's two arguments, which the interrupt has no use for.
    def interrupt(self, _signum: int, _frame: FrameType | None) -> None:
        """Take the user's interrupt: no new start, no further request, the queue drained, and then the run ends on KeyboardInterrupt. A second interrupt goes to Python itself."""

        self.interrupted = True
        self.stop.set()
        self.walk_stop.set()
        signal.signal(signal.SIGINT, signal.default_int_handler)

    def fill(self, pool: ThreadPoolExecutor) -> None:
        """Start the parked session when there is room, and ask the walk for the next one while there is room for it too."""

        if self.parked is not None and self.room:
            self.start(pool, self.parked)
            self.parked = None

        if self.parked is None and self.room and not self.exhausted and not self.asked:
            self.demand.put(True)
            self.asked = True

    def start(self, pool: ThreadPoolExecutor, session: Session) -> None:
        """Run the session's work on a thread of the pool."""

        self.futures[id(session)] = pool.submit(
            worked, session, self.work, self.events, self.stop
        )
        self.ramp.peak = max(self.ramp.peak, self.running)

    def take(self) -> tuple[Session, Outcome | Ended] | Aside | None:
        """The next event: a session's outcome or end, handed back with the ramp moved and its line said, the walk's aside handed back as it came, or the walk's answer taken in and None."""

        event = self.events.get()
        if isinstance(event, Walked):
            self.asked = False
            self.parked = event.session
            self.exhausted = event.session is None
            return None

        if isinstance(event, Said):
            return event.aside

        if isinstance(event, WalkFailed):
            self.asked = False
            self.exhausted = True
            if self.halted is None:
                self.halted = event.error
            say(f"the walk failed: {event.error}, finishing the sessions in flight")
            return None

        session, outcome = event
        if isinstance(outcome, Ended):
            outcome = Ended(self.futures.pop(id(session)).exception())
            said = self.ended(session, outcome)
        else:
            said = self.ramp.pressed_by(id(session), self.pressure(outcome))

        if said is not None:
            say(said)

        return session, outcome

    def ended(self, session: Session, end: Ended) -> str | None:
        """Take a session's end: the ramp's move after a clean one, the first error kept and said, and the walk told to end with the run."""

        if end.error is None:
            return self.ramp.session_ended(id(session))

        self.walk_stop.set()
        self.ramp.pressed.discard(id(session))
        if self.halted is not None:
            return None

        self.halted = end.error
        return f"session {session.id[:8]} failed: {end.error}, finishing the sessions in flight"


def in_flight[Outcome, Aside](
    sessions: Iterator[Session | Aside],
    work: Work[Outcome],
    pressure: Callable[[Outcome], Pressure],
    ramp: Ramp,
    walk_stop: threading.Event,
) -> Iterator[tuple[Session, Outcome | Ended] | Aside]:
    """Every session's outcomes and its end, and what the walk hands back on the way, as they come, with `ramp.target` sessions in flight.

    The walk runs on a thread of its own, so an outcome is handed back the moment it comes, while
    a log is still being read, and so is an aside of the walk's. An error in one session, or in
    the walk, stops new sessions from starting: the ones in flight end on their own, every outcome
    of theirs is handed back, and the first error is raised after the last of them. A consumer
    that leaves early stops every thread before its next request, so no worker is asked for a call
    whose answer no one writes. On the main thread the user's first interrupt is taken the same
    way, wherever it lands: nothing more starts, every outcome already answered is handed back,
    and the run ends on KeyboardInterrupt after the last of them.

    Args:
        sessions: the walk, pulled one session at a time, only when there is room, so a lazy walk stays lazy, with what it hands back besides a session.
        work: one session's outcomes, run on a thread of its own, given the event set once the consumer is gone or interrupted.
        pressure: what one outcome says of the route, which moves the ramp.
        ramp: the sessions in flight, read for its target and written for its peak.
        walk_stop: set here on the first error, the interrupt, or the consumer's leaving, so the walk ends with the run, a wait of its own included, while the sessions in flight end on their own.

    Raises:
        KeyboardInterrupt: the user interrupted the run, once every outcome answered before it was handed back.
        BaseException: the first error a session or the walk ended on, once every session in flight ended.
    """

    flight = Flight(sessions, work, pressure, ramp, walk_stop)
    on_main_thread = threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGINT)
    if on_main_thread:
        signal.signal(signal.SIGINT, flight.interrupt)

    with ThreadPoolExecutor(max_workers=ramp.cap + 1) as pool:
        try:
            pool.submit(walked, sessions, flight.demand, flight.events)
            flight.fill(pool)
            while flight.pending:
                handed = flight.take()
                if handed is not None:
                    yield handed

                flight.fill(pool)
        finally:
            flight.stop.set()
            flight.walk_stop.set()
            flight.demand.put(False)
            if on_main_thread:
                signal.signal(signal.SIGINT, previous)

    if flight.interrupted:
        raise KeyboardInterrupt

    if flight.halted is not None:
        raise flight.halted

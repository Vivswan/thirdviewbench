"""The sessions worked several at a time, each in a thread of its own, their outcomes and what the walk hands back on the way handed to one consumer as they come, the number in flight ramped by what the route answers.

A session is whatever the walk hands out with an id: the audit's, the drafting pipeline's.
"""

import sys
import threading
import time
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from typing import Literal, Protocol, TypeIs, assert_never, runtime_checkable

from thirdviewbench.readers.refused import one_line, os_words
from thirdviewbench.stopping import draining
from thirdviewbench.workers import ending

# What an outcome says of one call to the route: answered first time, answered after a retry, refused with a 429, or held past the cap.
Pressure = Literal["none", "retried", "rate_limited", "held"]

# The share of a window's calls refused or held above which the width halves.
PRESSED_LINE = 0.02

# A window's length: the ramp moves once per window.
WINDOW_SECONDS = 60.0


@runtime_checkable
class Identified(Protocol):
    """What the flight asks of a session, whichever walk hands it out: an id, which names it on stderr and tells it from an aside, since no aside carries one."""

    @property
    def id(self) -> str: ...


@dataclass(frozen=True)
class CapChange:
    """One move of the live cap, read from the cap file at a window's boundary: the window closed there, the cap before and after."""

    window: int
    before: int
    after: int


@dataclass
class Window:
    """One window of the ramp: when it opened and what the route answered in it.

    Attributes:
        number: the window's number, from one.
        opened: the instant it opened.
        calls: the calls heard in it.
        refused: of them, the calls refused with a 429.
        held: of them, the calls held past the cap.
    """

    number: int
    opened: float
    calls: int = 0
    refused: int = 0
    held: int = 0

    @property
    def pressed(self) -> int:
        """The calls the route pressed: refused or held."""

        return self.refused + self.held

    @property
    def over_the_line(self) -> bool:
        """Whether the pressed share of the window's calls passes the line."""

        return self.calls > 0 and self.pressed / self.calls > PRESSED_LINE


def unread_words(error: OSError | ValueError) -> str:
    """An unread cap file's kind: the OS error's words, or a NUL byte in its path, which Python refuses before any system call, with no errno to word it by."""

    if isinstance(error, OSError):
        return os_words(error)

    return "a NUL byte in its path"


@dataclass
class Ramp:
    """The sessions in flight at once, moved once per window by the share of the window's calls the route pressed.

    The width doubles per clean window until the first window with a pressed call, then grows
    by two per clean window; a window whose pressed share passes the line halves it; a window
    with no call, or pressed at or under the line, leaves it. It never leaves the floor to the
    live cap: the cap file's integer, held to the floor and the ceiling, read when the flight
    begins and at each boundary; no file is no cap. The cap file is the operator's: the lines
    say the effective cap, never the raw figure it asked for, its text or its path.

    Attributes:
        start: the width at the first window.
        floor: the least width, which no halving passes.
        ceiling: the most width, which no cap passes.
        now: the clock, in seconds, that opens the first window, times the wake at a boundary and stamps the flight's events; a monotonic clock by default.
        cap_file: the live cap's file, None for none.
        seconds: a window's length.
        width: the sessions to have in flight now.
        cap: the live cap, the ceiling until the cap file lowers it.
        peak: the most sessions in flight at once so far.
        window: the window open now.
        doubling: whether no window has heard a pressed call yet.
        windows: the windows closed so far, the silent ones included.
        halved: of them, the windows pressed over the line, each halving the width or holding it at the floor.
        at_floor: of them, the windows closed with the width at the floor, the silent ones included.
        calls: the calls heard in the windows closed.
        pressed: of them, the calls refused or held.
        cap_changes: every move of the live cap, in order.
    """

    start: int
    floor: int
    ceiling: int
    now: Callable[[], float] = time.monotonic
    cap_file: Path | None = None
    seconds: float = WINDOW_SECONDS
    width: int = field(init=False)
    cap: int = field(init=False)
    peak: int = 0
    window: Window = field(init=False)
    doubling: bool = True
    windows: int = 0
    halved: int = 0
    at_floor: int = 0
    calls: int = 0
    pressed: int = 0
    cap_changes: list[CapChange] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Open the first window at the start width, refusing a start outside the floor to the ceiling or a floor below one, which would start more sessions than the ceiling allows, or none."""

        if not 1 <= self.floor <= self.start <= self.ceiling:
            raise ValueError(
                f"a ramp runs from {self.floor} to its ceiling, "
                f"not {self.start} to {self.ceiling}"
            )

        if self.seconds <= 0:
            raise ValueError("a window lasts longer than nothing")

        self.width = self.start
        self.cap = self.ceiling
        self.window = Window(1, self.now())

    def due(self) -> float:
        """The seconds to the open window's end, none once the clock has passed it."""

        return max(0.0, self.window.opened + self.seconds - self.now())

    def heard(self, pressure: Pressure) -> None:
        """Count one call of the open window by what its outcome said of the route."""

        self.window.calls += 1
        match pressure:
            case "rate_limited":
                self.window.refused += 1
            case "held":
                self.window.held += 1
            case "none" | "retried":
                pass
            case _:
                assert_never(pressure)

    def capped(self) -> str | None:
        """Read the live cap from the cap file and apply it. Returns the line to say when the cap moved, its figure was held to a bound, or the file was refused; None otherwise.

        No file is no cap, the ceiling. A figure outside the floor to the ceiling is held to
        them, said every time it is read. A file holding no integer, bytes that are no text
        among them, one the system will not read, or one whose path holds a NUL byte, is
        refused by kind and the cap stands.
        """

        if self.cap_file is None:
            return None

        number = self.window.number
        try:
            raw = self.cap_file.read_bytes()
        except FileNotFoundError:
            asked = self.ceiling
        except (OSError, ValueError) as error:
            return f"ramp: the cap file is unread at window {number}, {unread_words(error)}; cap {self.cap} stands"
        else:
            # A UnicodeDecodeError is a ValueError: bytes that are no text are no integer either.
            try:
                asked = int(raw.decode("utf-8").strip())
            except ValueError:
                return f"ramp: the cap file holds no integer at window {number}; cap {self.cap} stands"

        after = max(self.floor, min(self.ceiling, asked))
        held_to = None
        if after != asked:
            held_to = "floor" if asked < self.floor else "ceiling"

        if after == self.cap:
            if held_to is None:
                return None

            return f"ramp: the cap file's figure is held to the {held_to} at window {number}; cap {self.cap} stands"

        self.cap_changes.append(CapChange(number, self.cap, after))
        said = f"ramp: cap {self.cap} -> {after} from the cap file at window {number}"
        if held_to is not None:
            said = f"{said}, its figure held to the {held_to}"
        self.cap = after
        self.width = min(self.width, after)

        return said

    def closed(self, through: float) -> Iterator[str]:
        """Close every window whose end the instant `through` passed, each moving the width once. Yields the cap's line when the file moved it and the window's line when it heard a call.

        The flight passes each event's own instant before counting it, and the clock when the
        queue was idle and at the run's end, so a call is counted in the window it ended in,
        however late it was taken.
        """

        while through >= self.window.opened + self.seconds:
            said = self.capped()
            if said is not None:
                yield said

            said = self.moved()
            if said is not None:
                yield said

            self.window = Window(
                self.window.number + 1, self.window.opened + self.seconds
            )

    def moved(self) -> str | None:
        """Move the width by the open window and count the window closed. Returns the window's line, None for a window that heard no call."""

        window = self.window
        self.windows += 1
        self.calls += window.calls
        self.pressed += window.pressed
        before = self.width
        if window.pressed:
            self.doubling = False

        if window.calls == 0:
            why = "no call, the width stands"
        elif window.over_the_line:
            self.width = max(self.floor, self.width // 2)
            self.halved += 1
            why = "halved, pressed over the line"
        elif window.pressed:
            why = "pressed at or under the line, the width stands"
        elif self.doubling:
            self.width = min(self.cap, self.width * 2)
            why = "doubled, a clean window"
        else:
            self.width = min(self.cap, self.width + 2)
            why = "raised by two, a clean window"

        if self.width == before and window.calls and not window.pressed:
            why = "at the cap, a clean window"

        if self.width == self.floor:
            self.at_floor += 1

        if window.calls == 0:
            return None

        return (
            f"ramp: window {window.number}, {window.calls} calls, {window.refused} "
            f"refused on 429, {window.held} held, width {before} -> {self.width}, {why}"
        )


@dataclass(frozen=True)
class Ended:
    """A session's end, with the error that ended it early when one did."""

    error: BaseException | None


@dataclass(frozen=True)
class Walked[Item]:
    """The walk's answer to one demand: the next session, or None once the walk is spent."""

    session: Item | None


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
type Event[Item, Outcome, Aside] = (
    tuple[Item, Outcome | Ended] | Walked[Item] | Said[Aside] | WalkFailed
)

# What a session's work takes: the session, and the event set once the consumer is gone.
type Work[Item, Outcome] = Callable[[Item, threading.Event], Iterator[Outcome]]


@dataclass(frozen=True)
class Queued[Item, Outcome, Aside]:
    """One event as it reached the consumer's queue, with the ramp's clock as the thread put it, so the ramp counts a call in the window it ended in, however late the consumer takes it."""

    event: Event[Item, Outcome, Aside]
    at: float


@dataclass(frozen=True)
class Idle:
    """The queue read empty under its lock at `at`, so no stamp before that instant is outstanding and the ramp may advance through it."""

    at: float


@dataclass
class EventQueue[Item, Outcome, Aside]:
    """The consumer's queue: every event stamped with the ramp's clock and published under one lock, and the queue read idle under the same lock.

    So the stamps come in queue order, and an idle read follows every put that stamped before
    it: the ramp never advances past a stamp still in a producer's hands.

    Attributes:
        now: the ramp's clock.
    """

    now: Callable[[], float]
    _lock: threading.Lock = field(init=False, default_factory=threading.Lock)
    _queue: Queue[Queued[Item, Outcome, Aside]] = field(
        init=False, default_factory=Queue
    )

    def put(self, event: Event[Item, Outcome, Aside]) -> None:
        """Queue the event, stamped with the clock now, under the lock."""

        with self._lock:
            self._queue.put(Queued(event, self.now()))

    def get(self, timeout: float) -> Queued[Item, Outcome, Aside] | Idle:
        """The next event, or once `timeout` seconds passed with none, the queue idle at the clock read under the lock."""

        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            pass

        with self._lock:
            if self._queue.empty():
                return Idle(self.now())

            return self._queue.get_nowait()


def say(text: str) -> None:
    """One line on stderr, written from the consuming thread alone."""

    print(text, file=sys.stderr)


def on_thread(
    name: str, target: Callable[..., None], *args: object
) -> tuple[threading.Thread, Future[None]]:
    """`target(*args)` on a daemon thread of its own, started, with the future that holds its end.

    Daemon, so a stop at once leaves the interpreter free to exit while a call is still in
    flight: an executor's worker thread is joined at the interpreter's exit, which would then
    wait for the route's answer.
    """

    future: Future[None] = Future()

    def run() -> None:
        try:
            target(*args)
        # The thread's end rides its future, as from an executor's worker; the consumer reads it at the session's end.
        except BaseException as failure:
            future.set_exception(failure)
        else:
            future.set_result(None)

    thread = threading.Thread(target=run, name=name, daemon=True)
    thread.start()

    return thread, future


def worked[Item: Identified, Outcome, Aside](
    session: Item,
    work: Work[Item, Outcome],
    events: EventQueue[Item, Outcome, Aside],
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


def is_session[Item: Identified, Aside](handed: Item | Aside) -> TypeIs[Item]:
    """Whether the walk handed a session: the one kind that carries an id, which no aside does."""

    return isinstance(handed, Identified)


def next_session[Item: Identified, Outcome, Aside](
    sessions: Iterator[Item | Aside], events: EventQueue[Item, Outcome, Aside]
) -> Item | None:
    """The walk's next session, or None once it is spent, every aside before it put on the queue as it comes."""

    for handed in sessions:
        if is_session(handed):
            return handed

        events.put(Said(handed))

    return None


def walked[Item: Identified, Outcome, Aside](
    sessions: Iterator[Item | Aside],
    demand: Queue[bool],
    events: EventQueue[Item, Outcome, Aside],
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
class Flight[Item: Identified, Outcome, Aside]:
    """The sessions in flight: the walk they are pulled from, the work each runs, and the first error, which stops new starts.

    Attributes:
        sessions: the walk, pulled one session at a time, on its own thread, only when there is room, with what it hands back on the way.
        work: one session's outcomes, run on a thread of its own.
        pressure: what one outcome says of one call to the route, None for an outcome that is no call, which the ramp counts in its window.
        ramp: the sessions in flight, read for its width and written for its peak.
        walk_stop: set on the first error, the interrupt, or the consumer's leaving, so the walk ends with the run, a wait of its own included.
        events: every session's outcomes and ends and the walk's answers and asides, in the order they came, each stamped by the ramp's clock as it was put.
        demand: the walk's orders, one True per session wanted, a False to end it.
        futures: the end of each session's thread while in flight, by the session object's id.
        threads: the thread of each session in flight, by the session object's id, waited for at the end unless a stop abandoned them; a session's end drops its thread.
        stop: set once the consumer is gone or interrupted, so the threads ask their workers for nothing more. After an error the sessions in flight end on their own.
        parked: a session the walk handed out while the ramp had no room for it yet.
        asked: whether a demand is out that the walk has not answered.
        exhausted: whether the walk is spent.
        interrupted: whether the user interrupted the run, which ends it once the queue is drained.
        abandoned: whether a stop at once left the threads of the calls in flight to end on their own, the live workers ended while the walk is waited for.
        halted: the first error a session or the walk ended on.
    """

    sessions: Iterator[Item | Aside]
    work: Work[Item, Outcome]
    pressure: Callable[[Outcome], Pressure | None]
    ramp: Ramp
    walk_stop: threading.Event
    events: EventQueue[Item, Outcome, Aside] = field(init=False)
    demand: Queue[bool] = field(default_factory=Queue)
    futures: dict[int, Future[None]] = field(default_factory=dict)
    threads: dict[int, threading.Thread] = field(default_factory=dict)
    stop: threading.Event = field(default_factory=threading.Event)
    parked: Item | None = None
    asked: bool = False
    exhausted: bool = False
    interrupted: bool = False
    abandoned: bool = False
    halted: BaseException | None = None

    def __post_init__(self) -> None:
        """Open the queue on the ramp's clock, so an event's stamp and the windows read one clock."""

        self.events = EventQueue(self.ramp.now)

    @property
    def running(self) -> int:
        """The sessions in flight now."""

        return len(self.futures)

    @property
    def room(self) -> bool:
        """Whether another session may start: nothing has halted or interrupted the run and the ramp's width is not reached."""

        return (
            self.halted is None
            and not self.interrupted
            and self.running < self.ramp.width
        )

    @property
    def pending(self) -> bool:
        """Whether anything is still to come: a session in flight, a demand out, or a session parked that may still start."""

        return self.running > 0 or self.asked or (self.parked is not None and self.room)

    def interrupt(self) -> None:
        """Take the user's first interrupt, the drain the stop convention calls: no new start, no further request, the queue drained, and then the run ends on StoppedError."""

        self.interrupted = True
        self.stop.set()
        self.walk_stop.set()

    def abandon(self) -> None:
        """Take a stop at once, the abandon the stop convention calls: no further request, the live workers ended while the walk is waited for, and the threads of the calls in flight left to end on their own.

        The process leaves without those threads; the cleanup reads the decision whatever
        exception reaches it.
        """

        self.abandoned = True
        self.stop.set()
        self.walk_stop.set()

    def fill(self) -> None:
        """Start the parked session when there is room, and ask the walk for the next one while there is room for it too."""

        if self.parked is not None and self.room:
            self.start(self.parked)
            self.parked = None

        if self.parked is None and self.room and not self.exhausted and not self.asked:
            self.demand.put(True)
            self.asked = True

    def start(self, session: Item) -> None:
        """Run the session's work on a daemon thread of its own."""

        thread, future = on_thread(
            f"session-{session.id[:8]}",
            worked,
            session,
            self.work,
            self.events,
            self.stop,
        )
        self.threads[id(session)] = thread
        self.futures[id(session)] = future
        self.ramp.peak = max(self.ramp.peak, self.running)

    def tick(self, through: float) -> None:
        """Close the ramp's windows the instant `through` passed, each line said."""

        for line in self.ramp.closed(through):
            say(line)

    def take(self) -> tuple[Item, Outcome | Ended] | Aside | None:
        """The next event: a session's outcome or end, its call counted in the ramp's window, the walk's aside as it came, or None.

        None stands for the walk's answer, taken in, and for the queue read idle at a window's
        end. The ramp advances through the instant the queue handed back, an event's stamp or
        the idle read, before anything is counted.
        """

        got = self.events.get(timeout=self.ramp.due())
        self.tick(got.at)
        if isinstance(got, Idle):
            return None

        event = got.event
        if isinstance(event, Walked):
            self.asked = False
            self.parked = event.session
            self.exhausted = event.session is None
            return None

        if isinstance(event, Said):
            return event.aside

        if isinstance(event, WalkFailed):
            failed: WalkFailed = event
            self.asked = False
            self.exhausted = True
            if self.halted is None:
                self.halted = failed.error
            say(
                f"the walk failed: {one_line(failed.error)}, finishing the sessions in flight"
            )
            return None

        session, outcome = event
        if isinstance(outcome, Ended):
            self.threads.pop(id(session))
            outcome = Ended(self.futures.pop(id(session)).exception())
            said = self.ended(session, outcome)
            if said is not None:
                say(said)
            return session, outcome

        word = self.pressure(outcome)
        if word is not None:
            self.ramp.heard(word)

        return session, outcome

    def ended(self, session: Item, end: Ended) -> str | None:
        """Take a session's end: the first error kept and said, and the walk told to end with the run."""

        if end.error is None:
            return None

        self.walk_stop.set()
        if self.halted is not None:
            return None

        self.halted = end.error
        return (
            f"session {session.id[:8]} failed: {one_line(end.error)}, finishing the "
            "sessions in flight"
        )


def in_flight[Item: Identified, Outcome, Aside](
    sessions: Iterator[Item | Aside],
    work: Work[Item, Outcome],
    pressure: Callable[[Outcome], Pressure | None],
    ramp: Ramp,
    walk_stop: threading.Event,
) -> Generator[tuple[Item, Outcome | Ended] | Aside]:
    """Every session's outcomes and its end, and what the walk hands back on the way, as they come, with `ramp.width` sessions in flight, the ramp moved once per window and its lines said.

    The walk runs on a thread of its own, so an outcome is handed back the moment it comes, while
    a log is still being read, and so is an aside of the walk's. An error in one session, or in
    the walk, stops new sessions from starting: the ones in flight end on their own, every outcome
    of theirs is handed back, and the first error is raised after the last of them. A consumer
    that leaves early stops every thread before its next request, so no worker is asked for a call
    whose answer no one writes. On the main thread the user's first interrupt is taken the same
    way, wherever it lands: nothing more starts, every outcome already answered is handed back,
    and the run ends on StoppedError after the last of them; a second interrupt, or SIGTERM, ends
    it at once: every live worker is ended first, and one the walk starts meanwhile at its start,
    so a walk sitting in a read of its worker, which no terminal's signal reaches, returns, and
    the threads of the calls in flight are left to end on their own, since the process leaves
    without them. The walk thread is waited for on every path, so the consumer closes no walk a
    thread still runs and the walk's own cleanup runs.

    Args:
        sessions: the walk, pulled one session at a time, only when there is room, so a lazy walk stays lazy, with what it hands back besides a session.
        work: one session's outcomes, run on a thread of its own, given the event set once the consumer is gone or interrupted.
        pressure: what one outcome says of one call to the route, None for an outcome that is no call; the ramp counts each call in its window.
        ramp: the sessions in flight, read for its width and written for its peak; its cap file is read first.
        walk_stop: set here on the first error, the interrupt, or the consumer's leaving, so the walk ends with the run, a wait of its own included, while the sessions in flight end on their own.

    Raises:
        StoppedError: the user interrupted the run, drained once every outcome answered before the first interrupt was handed back, at once on a second interrupt or a SIGTERM.
        BaseException: the first error a session or the walk ended on, once every session in flight ended.
    """

    flight: Flight[Item, Outcome, Aside] = Flight(
        sessions, work, pressure, ramp, walk_stop
    )
    walk, _ = on_thread("walk", walked, sessions, flight.demand, flight.events)
    try:
        with draining(flight.interrupt, flight.abandon):
            capped = ramp.capped()
            if capped is not None:
                say(capped)
            flight.fill()
            while flight.pending:
                handed = flight.take()
                if handed is not None:
                    yield handed

                flight.fill()

            # The last event's stamp may predate a boundary the clock has passed since: the window closes here, so the report and stderr carry it.
            flight.tick(ramp.now())
    finally:
        flight.stop.set()
        flight.walk_stop.set()
        flight.demand.put(False)
        if flight.abandoned:
            with ending():
                walk.join()
        else:
            walk.join()
            for thread in flight.threads.values():
                thread.join()

    if flight.halted is not None:
        raise flight.halted

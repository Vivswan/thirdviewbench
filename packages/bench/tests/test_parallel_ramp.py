"""The ramp the flights share: the width moved once per window by the share of the window's calls the route pressed.

The width is held between the floor and the live cap, the cap file is read at each boundary, and
the flight wakes at a boundary that comes with no event.
"""

import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import BaseModel

from thirdviewbench.contracts.classify import Hold
from thirdviewbench.data.audit.call.parallel import (
    CapChange,
    Ended,
    Flight,
    Pressure,
    Ramp,
    in_flight,
)
from thirdviewbench.data.audit.call.retry import (
    Called,
    Clock,
    Held,
    Pacing,
    RunHold,
    resumed,
)
from thirdviewbench.retry import Retry


@dataclass
class At:
    """A clock the test sets: the ramp reads it at each boundary and nothing moves it on its own."""

    time: float = 0.0

    def now(self) -> float:
        """The time as set."""

        return self.time


@dataclass(frozen=True)
class Named:
    """A session of the flight: an id and nothing else."""

    id: str


def closed(
    ramp: Ramp, at: At, calls: int = 0, refused: int = 0, held: int = 0
) -> list[str]:
    """One window: the calls heard as said, the clock moved to the window's end, and the lines the close said."""

    for _ in range(refused):
        ramp.heard("rate_limited")
    for _ in range(held):
        ramp.heard("held")
    for _ in range(calls - refused - held):
        ramp.heard("retried" if calls % 2 else "none")
    at.time += ramp.seconds

    return list(ramp.closed(at.time))


def test_the_width_doubles_per_clean_window_until_a_pressed_one_then_grows_by_two() -> (
    None
):
    """From 8 the width goes 16 then 32 over two clean windows; one call refused among sixty, under the two percent line, holds the width and ends the doubling, so the next clean windows give 34 and 36.

    A retried call that was answered is clean. A ramp that kept doubling past the first
    pressed window, or halved under the line, would run into the route's limit or crawl.
    """

    at = At()
    ramp = Ramp(start=8, floor=4, ceiling=64, now=at.now)

    said = [
        closed(ramp, at, calls=10),
        closed(ramp, at, calls=10),
        closed(ramp, at, calls=60, refused=1),
        closed(ramp, at, calls=5),
        closed(ramp, at, calls=5),
    ]

    assert said == [
        [
            "ramp: window 1, 10 calls, 0 refused on 429, 0 held, width 8 -> 16, doubled, a clean window"
        ],
        [
            "ramp: window 2, 10 calls, 0 refused on 429, 0 held, width 16 -> 32, doubled, a clean window"
        ],
        [
            "ramp: window 3, 60 calls, 1 refused on 429, 0 held, width 32 -> 32, pressed at or under the line, the width stands"
        ],
        [
            "ramp: window 4, 5 calls, 0 refused on 429, 0 held, width 32 -> 34, raised by two, a clean window"
        ],
        [
            "ramp: window 5, 5 calls, 0 refused on 429, 0 held, width 34 -> 36, raised by two, a clean window"
        ],
    ]
    assert (
        ramp.width,
        ramp.peak,
        ramp.windows,
        ramp.calls,
        ramp.pressed,
        ramp.halved,
    ) == (
        36,
        0,
        5,
        90,
        1,
        0,
    )


def test_a_window_over_the_line_halves_down_to_the_floor_and_a_clean_one_stops_at_the_cap() -> (
    None
):
    """Over the line the width halves, 32 to 16 to 8 to the floor of 4 and no further, a held call counting like a refused one; at the ceiling a clean window moves nothing and says so.

    The figures count the windows over the line and the windows closed at the floor.
    """

    at = At()
    ramp = Ramp(start=8, floor=4, ceiling=32, now=at.now)

    said = [
        closed(ramp, at, calls=10),
        closed(ramp, at, calls=10),
        closed(ramp, at, calls=10),
        closed(ramp, at, calls=10, refused=1),
        closed(ramp, at, calls=2, held=1),
        closed(ramp, at, calls=4, refused=1, held=1),
        closed(ramp, at, calls=1, refused=1),
    ]

    assert said == [
        [
            "ramp: window 1, 10 calls, 0 refused on 429, 0 held, width 8 -> 16, doubled, a clean window"
        ],
        [
            "ramp: window 2, 10 calls, 0 refused on 429, 0 held, width 16 -> 32, doubled, a clean window"
        ],
        [
            "ramp: window 3, 10 calls, 0 refused on 429, 0 held, width 32 -> 32, at the cap, a clean window"
        ],
        [
            "ramp: window 4, 10 calls, 1 refused on 429, 0 held, width 32 -> 16, halved, pressed over the line"
        ],
        [
            "ramp: window 5, 2 calls, 0 refused on 429, 1 held, width 16 -> 8, halved, pressed over the line"
        ],
        [
            "ramp: window 6, 4 calls, 1 refused on 429, 1 held, width 8 -> 4, halved, pressed over the line"
        ],
        [
            "ramp: window 7, 1 calls, 1 refused on 429, 0 held, width 4 -> 4, halved, pressed over the line"
        ],
    ]
    assert (ramp.width, ramp.windows, ramp.halved, ramp.at_floor, ramp.pressed) == (
        4,
        7,
        4,
        2,
        5,
    )


def test_a_window_with_no_call_moves_nothing_and_says_nothing() -> None:
    """A pause with no call answered, a budget hold among them, is no evidence of a clean route: the width stands through five silent windows, each counted and none said, and the window after them moves as the first clean one."""

    at = At()
    ramp = Ramp(start=8, floor=4, ceiling=32, now=at.now)
    at.time += 5 * ramp.seconds

    silent = list(ramp.closed(at.time))
    spoken = closed(ramp, at, calls=1)

    assert (silent, ramp.windows, spoken) == (
        [],
        6,
        [
            "ramp: window 6, 1 calls, 0 refused on 429, 0 held, width 8 -> 16, doubled, a clean window"
        ],
    )


def test_the_cap_file_lowers_and_raises_the_width_at_each_boundary_and_no_file_is_no_cap(
    tmp_path: Path,
) -> None:
    """The operator's cap file is read when the flight begins and at each window's end, so a cap read once at the start, which no restart could lower, would drift.

    99 over a cap already at the ceiling moves nothing and still says it was held; 6 holds the
    width at 6 through a clean window, 20 lets it double to 12, the file removed lets it climb
    toward the ceiling, 2 is held to the floor and 99 to the ceiling, each move said by the window
    and never by the file's figure or path.
    """

    cap_file = tmp_path / "set.cap"
    at = At()
    ramp = Ramp(start=8, floor=4, ceiling=32, now=at.now, cap_file=cap_file)

    cap_file.write_text("99", encoding="utf-8")
    over = ramp.capped()
    cap_file.write_text("6\n", encoding="utf-8")
    begun = ramp.capped()
    first = closed(ramp, at, calls=10)
    cap_file.write_text("20", encoding="utf-8")
    second = closed(ramp, at, calls=10)
    cap_file.unlink()
    third = closed(ramp, at, calls=10)
    cap_file.write_text("2", encoding="utf-8")
    fourth = closed(ramp, at, calls=10)
    cap_file.write_text("99", encoding="utf-8")
    fifth = closed(ramp, at, calls=10)

    assert (
        over
        == "ramp: the cap file's figure is held to the ceiling at window 1; cap 32 stands"
    )
    assert begun == "ramp: cap 32 -> 6 from the cap file at window 1"
    assert first == [
        "ramp: window 1, 10 calls, 0 refused on 429, 0 held, width 6 -> 6, at the cap, a clean window"
    ]
    assert second == [
        "ramp: cap 6 -> 20 from the cap file at window 2",
        "ramp: window 2, 10 calls, 0 refused on 429, 0 held, width 6 -> 12, doubled, a clean window",
    ]
    assert third == [
        "ramp: cap 20 -> 32 from the cap file at window 3",
        "ramp: window 3, 10 calls, 0 refused on 429, 0 held, width 12 -> 24, doubled, a clean window",
    ]
    assert fourth == [
        "ramp: cap 32 -> 4 from the cap file at window 4, its figure held to the floor",
        "ramp: window 4, 10 calls, 0 refused on 429, 0 held, width 4 -> 4, at the cap, a clean window",
    ]
    assert fifth == [
        "ramp: cap 4 -> 32 from the cap file at window 5, its figure held to the ceiling",
        "ramp: window 5, 10 calls, 0 refused on 429, 0 held, width 4 -> 8, doubled, a clean window",
    ]
    assert ramp.cap_changes == [
        CapChange(1, 32, 6),
        CapChange(2, 6, 20),
        CapChange(3, 20, 32),
        CapChange(4, 32, 4),
        CapChange(5, 4, 32),
    ]
    assert all(
        str(tmp_path) not in line for lines in (second, fourth, fifth) for line in lines
    )
    assert "99" not in fifth[0] and "99" not in over and "2," not in fourth[0]


def test_a_cap_file_holding_no_integer_or_unread_is_refused_by_kind_and_the_cap_stands(
    tmp_path: Path,
) -> None:
    """A cap file holding a word or bytes that are no text, one the system will not read, or one whose path holds a NUL byte, is refused by its window and its kind, the cap and the width as they were and no move recorded.

    A slip in the operator's file or flag then never stalls or floods the route, and the line
    names neither the path nor the text. The control: the same file holding 6 moves the cap.
    """

    cap_file = tmp_path / "set.cap"
    at = At()
    ramp = Ramp(start=8, floor=4, ceiling=32, now=at.now, cap_file=cap_file)

    cap_file.write_text("many\n", encoding="utf-8")
    worded = ramp.capped()
    cap_file.write_bytes(b"\xff")
    no_text = ramp.capped()
    cap_file.unlink()
    cap_file.mkdir()
    unread = ramp.capped()
    cap_file.rmdir()
    nul_in_path = Ramp(
        start=8, floor=4, ceiling=32, now=at.now, cap_file=tmp_path / "a\x00b.cap"
    ).capped()
    cap_file.write_text("6", encoding="utf-8")
    control = ramp.capped()

    assert worded == "ramp: the cap file holds no integer at window 1; cap 32 stands"
    assert no_text == worded
    assert unread is not None
    assert unread.startswith("ramp: the cap file is unread at window 1, ")
    assert unread.endswith("; cap 32 stands")
    assert str(tmp_path) not in unread and "many" not in unread
    assert (
        nul_in_path
        == "ramp: the cap file is unread at window 1, a NUL byte in its path; cap 32 stands"
    )
    assert (control, ramp.cap, ramp.width, ramp.cap_changes) == (
        "ramp: cap 32 -> 6 from the cap file at window 1",
        6,
        6,
        [CapChange(1, 32, 6)],
    )


@pytest.mark.parametrize(
    ("floor", "start", "ceiling"),
    [(1, 0, 4), (4, 3, 8), (1, 5, 4), (0, 0, 4)],
    ids=[
        "start below one",
        "start below the floor",
        "start above the ceiling",
        "floor below one",
    ],
)
def test_a_ramp_outside_its_floor_to_its_ceiling_is_refused_where_it_is_built(
    floor: int, start: int, ceiling: int
) -> None:
    """A start below the floor or above the ceiling, or a floor below one, is refused by the type itself, so no caller past the command line starts more sessions than the pool has threads for, or none."""

    with pytest.raises(ValueError, match="runs from"):
        Ramp(start=start, floor=floor, ceiling=ceiling)


def test_the_flight_starts_a_second_session_when_a_window_doubles_the_width_with_no_event() -> (
    None
):
    """A second session must start when the window's end doubles the width from one, though no event arrives meanwhile: the walk is asked for it only then.

    The first session answers one call and then waits at a barrier for the second, which only
    the boundary's wake lets through. A flight that slept on its queue alone would hold the
    barrier until its timeout.
    """

    together = threading.Barrier(2, timeout=5)

    def work(session: Named, stop: threading.Event) -> Iterator[str]:
        yield "call"
        together.wait()
        if not stop.is_set():
            yield session.id

    ramp = Ramp(start=1, floor=1, ceiling=2, seconds=0.05)
    outcomes = [
        outcome
        for _session, outcome in in_flight(
            iter([Named("a"), Named("b")]),
            work,
            lambda outcome: "none" if outcome == "call" else None,
            ramp,
            threading.Event(),
        )
        if outcome in {"a", "b"}
    ]

    assert (sorted(outcomes), ramp.peak, ramp.width) == (["a", "b"], 2, 2)


@pytest.mark.parametrize(
    "delayed", [False, True], ids=["taken at once", "taken after the boundary"]
)
def test_a_call_counts_in_the_window_it_ended_in_however_late_the_consumer_takes_it(
    delayed: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two calls end at seconds 58 and 59 of window one, the second refused with a 429: window one closes with 2 calls and 1 refused and halves the width, whether the consumer takes the second call at second 59 or at 61, past the boundary.

    A flight that closed the windows its own wake had passed before counting a call already
    queued put the refusal in window two and doubled the width on a window it read as clean.
    """

    at = At()
    queued = threading.Event()
    taken = threading.Event()

    def work(session: Named, stop: threading.Event) -> Iterator[Pressure]:
        del session, stop
        at.time = 58.0
        yield "none"
        at.time = 59.0
        yield "rate_limited"
        queued.set()
        taken.wait(timeout=5)

    ramp = Ramp(start=8, floor=4, ceiling=64, now=at.now)
    flight = in_flight(
        iter([Named("a")]), work, lambda word: word, ramp, threading.Event()
    )
    first = next(flight)
    assert queued.wait(timeout=5)
    if delayed:
        at.time = 61.0
    second = next(flight)
    counted = (ramp.window.number, ramp.window.calls, ramp.window.refused)
    at.time = 61.0
    taken.set()
    rest = list(flight)

    assert (first, second, counted) == (
        (Named("a"), "none"),
        (Named("a"), "rate_limited"),
        (1, 2, 1),
    )
    assert (ramp.width, ramp.windows, ramp.halved, rest) == (
        4,
        1,
        1,
        [(Named("a"), Ended(None))],
    )
    assert (
        "ramp: window 1, 2 calls, 1 refused on 429, 0 held, width 8 -> 4, halved, pressed over the line"
        in capsys.readouterr().err
    )


def test_a_wake_on_an_empty_queue_waits_for_a_call_stamped_before_it_that_a_producer_has_not_put_yet(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A producer reads the clock at 59 for a refused call and pauses before its put; the consumer, waking at 61 on an empty queue, takes that call and counts it in window one, which the next wake closes halved.

    A queue that stamped outside its lock let the wake close window one clean first and counted
    the call in window two. The control: the second take, with nothing outstanding, reads the
    queue idle at 61 and closes the window.
    """

    at = At()
    pausing = threading.Event()
    stamped = threading.Event()
    released = threading.Event()

    def now() -> float:
        time = at.time
        if pausing.is_set():
            pausing.clear()
            stamped.set()
            released.wait(timeout=5)
        return time

    def work(session: Named, stop: threading.Event) -> Iterator[Pressure]:
        del session, stop
        yield from ()

    ramp = Ramp(start=8, floor=4, ceiling=64, now=now)
    flight: Flight[Named, Pressure, Named] = Flight(
        iter(()), work, lambda word: word, ramp, threading.Event()
    )
    at.time = 59.0
    pausing.set()
    producer = threading.Thread(
        target=flight.events.put, args=((Named("a"), "rate_limited"),)
    )
    producer.start()
    assert stamped.wait(timeout=5)
    at.time = 61.0
    threading.Timer(0.5, released.set).start()
    first = flight.take()
    counted = (ramp.window.number, ramp.window.calls, ramp.window.refused)
    second = flight.take()
    producer.join(timeout=5)

    assert (first, counted, second) == ((Named("a"), "rate_limited"), (1, 1, 1), None)
    assert (ramp.windows, ramp.halved, ramp.width) == (1, 1, 4)
    assert (
        "ramp: window 1, 1 calls, 1 refused on 429, 0 held, width 8 -> 4, halved, pressed over the line"
        in capsys.readouterr().err
    )


def test_the_window_the_clock_passed_closes_when_the_run_ends_though_its_last_event_came_before_the_boundary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two calls end at 58 and 59 and the session's end is queued at 59, the second call refused with a 429; the consumer drains at 61: the run's end closes window one with 2 calls and 1 refused and halves the width, so the report carries the minute.

    The walk answers that it is spent before the first call, so every event is queued and taken
    before the drain, which takes nothing. A flight that advanced the ramp through the last
    event's stamp alone ended with the window open: windows 0, the width 8, no line said.
    """

    at = At()
    spent = threading.Event()

    def sessions() -> Iterator[Named]:
        yield Named("a")
        spent.set()

    def work(session: Named, stop: threading.Event) -> Iterator[Pressure]:
        del session, stop
        assert spent.wait(timeout=5)
        at.time = 58.0
        yield "none"
        at.time = 59.0
        yield "rate_limited"

    ramp = Ramp(start=8, floor=4, ceiling=64, now=at.now)
    flight = in_flight(sessions(), work, lambda word: word, ramp, threading.Event())
    handed = [next(flight) for _ in range(3)]
    at.time = 61.0
    rest = list(flight)

    assert handed == [
        (Named("a"), "none"),
        (Named("a"), "rate_limited"),
        (Named("a"), Ended(None)),
    ]
    assert (rest, ramp.windows, ramp.halved, ramp.width) == ([], 1, 1, 4)
    assert (
        "ramp: window 1, 2 calls, 1 refused on 429, 0 held, width 8 -> 4, halved, pressed over the line"
        in capsys.readouterr().err
    )


class Ask(BaseModel):
    """One request to a route stand-in, by number."""

    number: int


class Fail(BaseModel):
    """A failure the stand-in answered with, its status alone."""

    status: int | None


class Answer(BaseModel):
    """The stand-in's record of one ask: the attempts, a failure, or a hold."""

    number: int
    attempts: int = 1
    failure: Fail | None = None
    hold: Hold | None = None


def test_every_record_the_runner_reads_is_handed_up_as_one_call_a_held_one_too() -> (
    None
):
    """Sixty asks, two of them held on one reset before they are answered and one refused with a 429: the run hands up a Called per record read, 62 in all, two "held" though one pause began, one "rate_limited", the rest clean.

    A window over them reads 62 calls and 3 pressed. A ramp fed turns or sessions, or one held
    request per pause, would read another share.
    """

    held_once: set[int] = set()

    def runner(asks: Iterable[BaseModel], window: int) -> Iterator[Answer | None]:
        del window
        for ask in asks:
            assert isinstance(ask, Ask)
            if ask.number in {1, 2} and ask.number not in held_once:
                held_once.add(ask.number)
                yield Answer(number=ask.number, hold=Hold(reset_at=90.0))
            elif ask.number == 7:
                yield Answer(number=ask.number, failure=Fail(status=429))
            else:
                yield Answer(number=ask.number)

    time = [0.0]

    def sleep(seconds: float, stop: threading.Event) -> None:
        del stop
        time[0] += seconds

    clock = Clock(now=lambda: time[0], sleep=sleep)
    outcomes = list(
        resumed(
            runner,
            "stand-in",
            [[Ask(number=n)] for n in range(1, 61)],
            Retry(retries=0),
            clock,
            threading.Event(),
            Pacing(window=4, run_hold=RunHold()),
        )
    )

    words = [outcome.pressure for outcome in outcomes if isinstance(outcome, Called)]
    pauses = [outcome for outcome in outcomes if isinstance(outcome, Held)]
    at = At()
    ramp = Ramp(start=8, floor=4, ceiling=32, now=at.now)
    for word in words:
        ramp.heard(word)
    at.time += ramp.seconds

    assert (
        len(words),
        words.count("held"),
        words.count("rate_limited"),
        words.count("none"),
    ) == (62, 2, 1, 59)
    assert len(pauses) == 1
    assert list(ramp.closed(at.time)) == [
        "ramp: window 1, 62 calls, 1 refused on 429, 2 held, width 8 -> 4, halved, pressed over the line"
    ]

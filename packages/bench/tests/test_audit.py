"""The audit over the hand-written logs under tests/data/audit, with a stand-in for the classify worker: no network but tiktoken's one fetch of o200k_base into its cache when the cache is cold."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from helpers.audit import (
    AGENT_LOG,
    DATA,
    DIED,
    DIVERGENT,
    ECHO,
    EMPTY_SHA256,
    EXPECTED_LINES,
    EXPECTED_RECORDS,
    EXPECTED_RUN,
    FORBIDDEN_CLASSIFY,
    HELD,
    LOGS,
    ONE,
    PROMPTS,
    QUESTIONS,
    QUESTIONS_FILE,
    READING,
    RETRY,
    RUN_LINE,
    SESSION_ONE,
    SESSION_STUB,
    SESSIONS_STAND_IN,
    TICK,
    TWO,
    UNREADABLE,
    WORDS,
    WORKERS,
    Echoed,
    FakeClock,
    InterruptingClock,
    Line,
    PausingClock,
    StillClock,
    a_turn,
    a_unit,
    by_session,
    copies,
    copy_name,
    expected_counts,
    long_session,
    lost,
    marked,
    no_encoding,
    options,
    peaks,
    records_of,
    records_text,
    run_under,
    store_of,
    turn_uuid,
)
from helpers.endpoint import AUDIT_ARGV, ENDPOINT
from pydantic import BaseModel

import thirdviewbench.data.audit.walk.walk as walk_module
from thirdviewbench.arguments import main_checkout, output_folder
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.audit import (
    AuditRecord,
    Counts,
    FailedTurn,
    Plan,
    Recall,
    RefusedLog,
    RouteFailure,
    Run,
    WorkerFailure,
)
from thirdviewbench.contracts.classify import (
    Classification,
    ClassifyRequest,
    Failure,
    Hold,
    PredicateQuestion,
)
from thirdviewbench.contracts.refusal import Given, RefusalError, log_place
from thirdviewbench.contracts.sessions import Turn
from thirdviewbench.data.audit.call.chat import Posting
from thirdviewbench.data.audit.call.parallel import (
    OVER,
    Event,
    EventQueue,
    Queued,
    Ramp,
    in_flight,
    worked,
)
from thirdviewbench.data.audit.call.retry import (
    Answered,
    Clock,
    Death,
    Pacing,
    RunHold,
    resumed,
    worker_runner,
)
from thirdviewbench.data.audit.call.tokens import Tokenizer, reference_tokenizer
from thirdviewbench.data.audit.cli import default_out
from thirdviewbench.data.audit.records.cover import Store
from thirdviewbench.data.audit.run import (
    Audited,
    Workers,
    answered_runs,
    audit,
    lost_turn,
    plan,
    turn_of,
)
from thirdviewbench.data.audit.walk.known import read_known
from thirdviewbench.data.audit.walk.units import read_units
from thirdviewbench.data.audit.walk.walk import (
    Log,
    Session,
    reply_before,
    session_files,
)
from thirdviewbench.stopping import StoppedError
from thirdviewbench.workers import PACKAGE, ROOT, WorkerError

# The most a session's work waits for the stop after sending the interrupt, in seconds, so that the stop and not the clock puts its third outcome after the interrupt on a loaded machine; alone the handler sets it at once.
INTERRUPT_PATIENCE = 60.0


def test_a_run_writes_the_records_the_counts_and_the_flagged_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The record per turn, the counts over them, the run's own line, and the byte-identical copy of a flagged log drift silently without this pin.

    The refusal turn, the leaf without an overall, the reply one turn back, the recall check, the
    run's settings and its throughput under the test clock all sit in the expected files.
    """

    out = tmp_path / "out"

    counts = audit(options(out))

    assert records_text(out) == EXPECTED_RECORDS
    assert (out / "counts.json").read_text(encoding="utf-8") == expected_counts(out)
    assert counts == Counts.model_validate_json(expected_counts(out))
    assert copies(store_of(out)) == [copy_name(ONE)]
    assert (store_of(out) / copy_name(ONE)).read_bytes() == ONE
    assert capsys.readouterr().err.splitlines()[-1] == RUN_LINE


def test_sessions_in_flight_together_write_whole_records_in_order_per_session(
    tmp_path: Path,
) -> None:
    """Two sessions audited at once must leave every record whole and each session's turns in order, with the counts the sequential run gives.

    A writer that interleaved partial lines, or reordered a session's turns, would drift silently,
    since the lines across sessions may come in any order. The end of the ramp pins that the cap
    held. Whether both were in flight at once depends on the walk's timing, which the flight's own
    test pins with a barrier.
    """

    out = tmp_path / "out"

    counts = audit(replace(options(out), parallel=2, parallel_cap=2))

    lines = records_text(out).splitlines(keepends=True)
    assert sorted(lines) == sorted(EXPECTED_LINES)
    assert by_session(lines) == by_session(EXPECTED_LINES)
    assert counts.run.model_dump(exclude={"parallel_peak"}) == run_under(
        2, 2, parallel_end=2
    ).model_dump(exclude={"parallel_peak"})
    assert copies(store_of(out)) == [copy_name(ONE)]


def zombie_children() -> list[int]:
    """The pids of this process's children that exited and were never waited for, as Linux lists them under /proc. Empty where there is no /proc."""

    zombies = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, ppid = stat.read_text().rsplit(")", 1)[1].split()[:2]
        except OSError, ValueError:
            continue

        if state == "Z" and int(ppid) == os.getpid():
            zombies.append(int(stat.parent.name))

    return zombies


def test_an_early_exit_closes_the_walk_with_its_worker_reaped_and_its_requests_folder_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that ends early, on the first classify call failing here, leaves no sessions worker unwaited and no requests folder behind: the walk, done whole before the first call, is closed with its worker reaped before any session starts.

    The exception keeps the run's frame alive, as a caller's handler would, so a walk left to the
    collector would still hold both here. The requests folder is read off the worker's command line.
    """

    folders: list[Path] = []
    run = walk_module.run_worker

    def noted(
        script: Path,
        args: Sequence[str],
        requests: Iterable[BaseModel],
        record: type[Turn],
    ) -> Iterator[Turn]:
        folders.append(Path(args[-1]).parent)
        return run(script, args, requests, record)

    monkeypatch.setattr(walk_module, "run_worker", noted)
    forbidden = Workers(classify=FORBIDDEN_CLASSIFY)

    with pytest.raises(AssertionError, match="a classify call was made"):
        audit(options(tmp_path / "out", paths=(LOGS,), workers=forbidden))

    assert ([folder.exists() for folder in folders], zombie_children()) == ([False], [])


def test_a_turn_failed_past_the_retries_is_listed_and_audited_again_on_the_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call the route failed past classify's retries loses its turn alone: listed with its status and the turn's whole cost, it halves the ramp, the session's other turns stand, and the rerun audits it.

    The failed find call's three attempts, with no view sent after it, pin the pass-through of
    --retries to the worker and the count of answered calls, the empty waits that the audit itself
    never slept for it, and the second run, answered, pins the per-turn resume.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    out = tmp_path / "out"
    log = marked("[429 x1]", tmp_path)
    clock = FakeClock()

    counts = audit(
        replace(options(out, paths=(log,), clock=clock), parallel=2, parallel_cap=4)
    )

    assert [record.uuid[:8] for record in records_of(out)] == [
        "0a0a0003",
        "0a0a0007",
        "0a0a0009",
    ]
    assert counts.run == run_under(
        2,
        4,
        parallel_peak=1,
        parallel_end=2,
        calls=4,
        attempts=7,
        seconds=6 * TICK,
        calls_per_minute=4 * 60 / (6 * TICK),
        failed=[
            FailedTurn(
                **lost(SESSION_ONE, log, 2, "0a0a0005-0000-4000-8000-000000000000", 3),
                failures=[
                    RouteFailure(
                        kind="route",
                        failure=Failure(
                            kind="status",
                            status=429,
                            retry_after=None,
                            message="the route answered with an HTTP status",
                        ),
                    )
                ],
            )
        ],
    )
    assert clock.waits == []
    assert plan(options(out, paths=(log,))) == Plan(
        sessions=1,
        done=0,
        selected=1,
        turns=5,
        units=1,
        grown=0,
        growth=0,
        gaps=1,
        calls=1,
    )

    rerun = audit(options(out, paths=(log,)))

    assert rerun.run.failed == []
    assert sorted(record.uuid[:8] for record in records_of(out)) == [
        "0a0a0003",
        "0a0a0005",
        "0a0a0007",
        "0a0a0009",
    ]


def test_a_retry_after_past_the_cap_pauses_the_run_once_and_the_held_call_goes_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A call the route holds past --backoff-cap pauses the run once for the hold's length, charges no attempt, lists one hold in counts.json, says so on stderr, and is answered after the pause with no turn lost and the ramp unmoved.

    The incident: the route answered 429 with a Retry-After far past any backoff cap, counting
    down to one reset for every call in flight. Retried every cap seconds,
    that spends the retries and loses turns by the hundred for the hold's length. The 429 test
    above is the control: a 429 without a Retry-After fails past the retries and halves the ramp.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    monkeypatch.setenv("STAND_IN_NOW", "0")
    out = tmp_path / "out"
    log = marked("[hold 2000 x1]", tmp_path)
    clock = StillClock()

    counts = audit(
        replace(options(out, paths=(log,), clock=clock), parallel=2, parallel_cap=4)
    )

    # The stand-in's clock stands at 0, so the reset is at 2000, and the pause is the run's only passage of time.
    held = Hold(reset_at=2000)
    seconds = 2000.0
    hold_lines = [
        line for line in capsys.readouterr().err.splitlines() if line.startswith("hold")
    ]
    assert [record.uuid[:8] for record in records_of(out)] == [
        "0a0a0003",
        "0a0a0005",
        "0a0a0007",
        "0a0a0009",
    ]
    assert counts.run == run_under(
        2,
        4,
        parallel_peak=1,
        parallel_end=2,
        calls=5,
        attempts=5,
        seconds=seconds,
        calls_per_minute=5 * 60 / seconds,
        failed=[],
        holds=[held],
    )
    assert clock.waits == [2000.0]
    assert hold_lines == [
        (
            "hold: 2000 s (33.3 min) to the reset at 2000, "
            "every session paused until then"
        )
    ]


@pytest.mark.parametrize(
    ("marker", "recorded", "find_attempts", "attempts", "lost_attempts", "waits"),
    [
        (
            "[retried x1] [hold 2000 x1]",
            ["0a0a0003", "0a0a0005", "0a0a0007", "0a0a0009"],
            [2],
            6,
            None,
            [2000.0],
        ),
    ],
    ids=["answered after the hold"],
)
def test_the_calls_before_a_hold_ride_with_the_request_and_count_once(
    marker: str,
    recorded: list[str],
    find_attempts: list[int],
    attempts: int,
    lost_attempts: int | None,
    waits: list[float],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call retried once and then held reports attempts 2: the call before the hold must reach the resumed call's record, the run's attempts and the ramp as retry pressure, each once.

    The resumed answer takes one attempt of its own, so the record's two and the ramp's retry
    pressure come from the carried call alone. Charged nowhere, Run.attempts and the turn's record
    would disagree and the ramp would rise after a retry. Charged at the hold and again on the
    record, they would count twice.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    monkeypatch.setenv("STAND_IN_NOW", "0")
    out = tmp_path / "out"
    log = marked(marker, tmp_path)
    clock = StillClock()

    counts = audit(
        replace(options(out, paths=(log,), clock=clock), parallel=2, parallel_cap=4)
    )

    records = records_of(out)
    failed = []
    if lost_attempts is not None:
        failed = [
            FailedTurn(
                **lost(
                    SESSION_ONE,
                    log,
                    2,
                    "0a0a0005-0000-4000-8000-000000000000",
                    lost_attempts,
                ),
                failures=[
                    WorkerFailure(kind="worker", failure="death", exit_code=3, run=3)
                ],
            )
        ]
    assert [record.uuid[:8] for record in records] == recorded
    assert [
        r.find.attempts for r in records if r.uuid[:8] == "0a0a0005"
    ] == find_attempts
    assert (counts.run.attempts, counts.run.parallel_end, counts.run.failed) == (
        attempts,
        2,
        failed,
    )
    assert (counts.run.holds, clock.waits) == (
        [Hold(reset_at=2000)],
        waits,
    )


def test_a_window_of_four_runs_four_calls_at_once_within_a_session_and_keeps_the_records_in_request_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One session of twelve turns under a classify window of four must put four calls in flight at once, every record in request order though each answer takes a random time, and the sequential run's counts, the control, whose peak is one.

    A window that waited for each record before the next request would leave the tail session
    at one call at a time, and one that wrote records as they came would break the resume, which
    reads turns in order.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    # Thirteen human turns, the first with no reply before it, so twelve are audited.
    log = long_session(13, tmp_path)
    expected = [f"0b0b{2 * index + 1:04x}" for index in range(1, 13)]

    windowed = audit(
        replace(options(tmp_path / "four", paths=(log,)), classify_window=4)
    )
    four = peaks(counts_folder)
    (counts_folder / "peak").unlink()
    sequential = audit(options(tmp_path / "one", paths=(log,)))
    one = peaks(counts_folder)

    wall = {"run": {"seconds", "calls_per_minute", "classify_window"}}
    assert [record.uuid[:8] for record in records_of(tmp_path / "four")] == expected
    assert records_text(tmp_path / "four") == records_text(tmp_path / "one")
    assert (max(four), max(one)) == (4, 1)
    assert windowed.model_dump(exclude=wall) == sequential.model_dump(exclude=wall)
    assert windowed.run.classify_window == 4


def test_a_worker_killed_mid_window_has_the_resume_send_only_the_unanswered_turns_once_each() -> (
    None
):
    """A worker that dies with four requests in flight must have the next run send exactly the groups without a record, by their place, none twice: the echo worker's line numbers show what each run received.

    Under a window of four over six groups of one, the second request quits the worker on every
    run, so the first group is answered on run one, the second is lost on run three, and the
    last four are answered on run four as its lines one to four, every group with one outcome.
    """

    clock = FakeClock()
    groups = [[Line({"name": "a"})], [Line({"quit": True})]] + [
        [Line({"name": name})] for name in ["c", "d", "e", "f"]
    ]

    handed = list(
        resumed(
            worker_runner(ECHO, [], Echoed),
            ECHO.name,
            groups,
            RETRY,
            clock.clock(),
            threading.Event(),
            Pacing(window=4),
        )
    )

    answered = [
        (outcome.index, [record.line for record in outcome.records], outcome.earlier)
        for outcome in handed
        if isinstance(outcome, Answered)
    ]
    deaths = [
        (outcome.index, outcome.runs, outcome.answered, outcome.earlier)
        for outcome in handed
        if isinstance(outcome, Death)
    ]
    assert answered == [
        (0, [1], []),
        (2, [1], []),
        (3, [2], []),
        (4, [3], []),
        (5, [4], []),
    ]
    assert deaths == [(1, 3, [], [])]
    assert clock.waits == [1.0, 2.0]


def test_a_hold_on_one_call_of_a_window_pauses_once_resends_it_and_moves_the_ramp_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Retry-After past the cap on one call of a window of four must pause the run once, charge no attempt, resend the held call after the pause, keep the other calls' answers, record every turn, and move the ramp not at all before its window ends.

    The hold counts against the ramp's window, which its end alone judges; a run shorter than
    the window ends at the width it started at.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    monkeypatch.setenv("STAND_IN_NOW", "0")
    out = tmp_path / "out"
    log = marked("[hold 2000 x1]", tmp_path)
    clock = StillClock()

    counts = audit(
        replace(
            options(out, paths=(log,), clock=clock),
            parallel=2,
            parallel_cap=4,
            classify_window=4,
        )
    )

    assert [record.uuid[:8] for record in records_of(out)] == [
        "0a0a0003",
        "0a0a0005",
        "0a0a0007",
        "0a0a0009",
    ]
    assert (counts.run.calls, counts.run.attempts, counts.run.parallel_end) == (
        5,
        5,
        2,
    )
    assert (counts.run.holds, counts.run.failed) == (
        [Hold(reset_at=2000)],
        [],
    )
    assert clock.waits == [2000.0]


def test_two_holds_read_in_one_window_are_one_pause_with_every_held_call_resent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two calls of one window held for the same reset must be one pause: both held records are read before the first resend goes out, so the second joins the first's deadline, one hold is recorded, one sleep taken, and both calls are answered after it.

    A resend that waited out the pause before the other held record was read would take that
    record afterwards, past the deadline, and begin a second pause of the same length. The clock
    stands still between sleeps, so the two takes read one instant, as a real clock reads them
    milliseconds apart.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    monkeypatch.setenv("STAND_IN_NOW", "0")
    out = tmp_path / "out"
    log = tmp_path / "one.jsonl"
    log.write_bytes(
        ONE.replace(
            b'"Too long. Halve it.', b'"Too long. Halve it. [hold 2000 x1]'
        ).replace(b'"Thanks.', b'"Thanks. [hold 2000 x1]')
    )
    clock = StillClock()

    counts = audit(replace(options(out, paths=(log,), clock=clock), classify_window=4))

    assert [record.uuid[:8] for record in records_of(out)] == [
        "0a0a0003",
        "0a0a0005",
        "0a0a0007",
        "0a0a0009",
    ]
    assert (counts.run.calls, counts.run.attempts, counts.run.failed) == (5, 5, [])
    assert counts.run.holds == [Hold(reset_at=2000)]
    assert clock.waits == [2000.0]


@pytest.mark.parametrize(
    "driven",
    ["pausing", "still", "real"],
    ids=[
        "on a clock whose sleeps hold a moment",
        "on a still clock, the pause over before the second hold is read",
        "on the real clock",
    ],
)
def test_a_hold_in_one_session_and_a_later_one_in_another_are_one_pause_whatever_each_has_in_flight(
    driven: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hold in one session and a later one in another are one pause, whatever each session has in flight.

    The other session's own hold comes behind its earlier answers, and must still join: a session
    reads every answer outstanding before it waits, so its hold meets the pause in effect and joins
    it by the reset instant both carry, one pause and one recorded hold. On the still clock the
    first session's sleep is over before the second's hold is read, so that hold names a reset
    that has passed, begins nothing, and its request goes out again at once.

    A session that pulled its next request on reading a success would sleep the other's pause
    with its own hold unread behind it, and begin a second pause for the same reset after. The
    second session's first answers come at 300 ms and its hold at 600 ms, so the pull falls in
    the gap, and the pausing clock holds each sleep for a real moment, as a real pause is long
    beside a delivery. The first session's hold is answered once the second session's first
    audited turn has arrived at its stand-in, so the two resets sit within the grain on the real
    clock however late the second session starts, and the overlap the test claims is the one it
    makes.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    if driven != "real":
        monkeypatch.setenv("STAND_IN_NOW", "0")
    out = tmp_path / "out"
    first = marked("[hold 2 x1] [after second-arrived]", tmp_path)
    second = long_session(
        6,
        tmp_path,
        marker="",
        asked={
            2: "[mark second-arrived] [delay 300]",
            3: "[delay 300]",
            4: "[hold 2 x1] [delay 600]",
        },
    )
    clock: PausingClock | StillClock | None = None
    if driven == "pausing":
        clock = PausingClock()
    elif driven == "still":
        clock = StillClock()
    started = time.monotonic()

    counts = audit(
        replace(
            options(
                out,
                paths=(first, second),
                clock=Clock() if clock is None else clock,
            ),
            parallel=2,
            parallel_cap=2,
            classify_window=4,
        )
    )

    elapsed = time.monotonic() - started
    assert (counts.turns, counts.run.calls, counts.run.attempts, counts.run.failed) == (
        9,
        10,
        10,
        [],
    )
    if clock is None:
        assert elapsed >= 2.0
    else:
        assert (counts.run.holds, clock.waits) == (
            [Hold(reset_at=2)],
            [2.0, 2.0] if driven == "pausing" else [2.0],
        )


@pytest.mark.parametrize(
    "real", [False, True], ids=["on a clock the test drives", "on the real clock"]
)
def test_two_holds_for_one_reset_around_a_slow_answer_are_one_pause_of_what_is_left(
    real: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two holds of one window for one reset around a slow answer are one pause of what is left.

    The second hold is delivered behind a slow sibling, and must still be the first's: each hold
    carries the reset instant the worker read as the route answered, so the second names the
    first's reset however late it is read, one pause and one recorded hold, slept for what is left.

    A hold measured from its delivery would reset a second and a half after the first, past the
    grain, and begin a second pause of the whole length once the first ended.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    if not real:
        monkeypatch.setenv("STAND_IN_NOW", "0")
    out = tmp_path / "out"
    log = long_session(
        5,
        tmp_path,
        marker="",
        asked={2: "[hold 3 x1]", 3: "[delay 1500]", 4: "[hold 3 x1]"},
    )
    clock = StillClock()
    started = time.monotonic()

    counts = audit(
        replace(
            options(out, paths=(log,), clock=Clock() if real else clock),
            classify_window=4,
        )
    )

    elapsed = time.monotonic() - started
    assert (counts.turns, counts.run.calls, counts.run.attempts, counts.run.failed) == (
        4,
        4,
        4,
        [],
    )
    if real:
        assert elapsed >= 3.0
    else:
        assert (counts.run.holds, clock.waits) == (
            [Hold(reset_at=3)],
            [3.0],
        )


def test_an_interrupt_during_a_pause_keeps_the_turns_answered_behind_the_held_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupt during a budget pause must write every turn answered behind the held one, so the rerun asks the held turn alone.

    Four turns under a window of four, the first held and the other three answered before the
    pause: the interrupt as the pause begins ends the run with those three recorded, in group
    order past the open one, and the rerun makes one call. A run that handed on nothing past the
    open group lost all three, and the rerun paid for them again.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    monkeypatch.setenv("STAND_IN_NOW", "0")
    out = tmp_path / "out"
    log = long_session(5, tmp_path, marker="", asked={2: "[hold 2000 x1]"})
    clock = InterruptingClock()
    run = replace(options(out, paths=(log,), clock=clock), classify_window=4)

    with pytest.raises(StoppedError) as stop:
        audit(run)
    assert (stop.value.signum, stop.value.drained) == (signal.SIGINT, True)
    interrupted = [record.uuid[:8] for record in records_of(out)]
    counts = audit(replace(run, clock=StillClock().clock()))

    assert (interrupted, clock.waits) == (
        ["0b0b0005", "0b0b0007", "0b0b0009"],
        [2000.0],
    )
    assert (counts.run.calls, counts.run.holds, counts.turns) == (1, [], 4)
    assert [record.uuid[:8] for record in records_of(out)] == [
        "0b0b0005",
        "0b0b0007",
        "0b0b0009",
        "0b0b0003",
    ]


def test_a_hold_in_the_last_partial_window_is_resent_and_every_group_handed_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hold on a request of the last, partial window must still be resent after the pause and every group handed on: three requests under a window of four, the first held, give the held call, the hold, a call per record and all three answered.

    A source closed as soon as its queue emptied would leave the resend nowhere to go, and the
    groups behind it waiting for the first forever.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    monkeypatch.setenv("STAND_IN_NOW", "0")
    question = PredicateQuestion(type="predicate", name="pushback", instructions="x")
    groups = [
        [
            ClassifyRequest(
                state={"reply": f"Reply {index}. {marker}"}, questions=[question]
            )
        ]
        for index, marker in enumerate(["[hold 2000 x1]", "", ""])
    ]
    clock = StillClock()

    stop = threading.Event()
    posting = Posting("m", ENDPOINT, RETRY, clock.clock(), stop)

    handed = list(
        resumed(
            partial(WORKERS.classify, posting, PROMPTS.texts),
            "classify",
            groups,
            RETRY,
            clock.clock(),
            stop,
            Pacing(4, RunHold()),
        )
    )

    assert [type(outcome).__name__ for outcome in handed] == [
        "Called",
        "Held",
        "Called",
        "Called",
        "Called",
        "Answered",
        "Answered",
        "Answered",
    ]
    assert [outcome.index for outcome in handed if isinstance(outcome, Answered)] == [
        0,
        1,
        2,
    ]
    assert all(
        record.hold is None and record.attempts == 1
        for outcome in handed
        if isinstance(outcome, Answered)
        for record in outcome.records
    )
    assert clock.waits == [2000.0]


def test_a_turn_lost_on_a_spent_find_call_lists_that_failure_alone(
    tmp_path: Path,
) -> None:
    """A turn whose find call spent its retries is lost there, the spent call's attempts counted and the rate limit heard, and the turns around it stand.

    A run that counted the spent call as answered would overstate the calls.
    """

    out = tmp_path / "out"
    log = tmp_path / "one.jsonl"
    log.write_bytes(ONE.replace(b'"Thanks.', b'"Thanks. [429]'))

    counts = audit(replace(options(out, paths=(log,)), parallel=2, parallel_cap=4))

    assert [record.uuid[:8] for record in records_of(out)] == [
        "0a0a0003",
        "0a0a0007",
        "0a0a0009",
    ]
    assert counts.run.failed == [
        FailedTurn(
            **lost(SESSION_ONE, log, 2, "0a0a0005-0000-4000-8000-000000000000", 3),
            failures=[
                RouteFailure(
                    kind="route",
                    failure=Failure(
                        kind="status",
                        status=429,
                        retry_after=None,
                        message="the route answered with an HTTP status",
                    ),
                )
            ],
        ),
    ]
    assert (counts.run.calls, counts.run.attempts, counts.run.parallel_end) == (
        4,
        7,
        2,
    )


@pytest.mark.parametrize(
    ("second_log", "turns", "positives", "kept"),
    [
        (ONE, 4, 1, [ONE]),
        (DIVERGENT, 5, 2, [ONE, DIVERGENT]),
    ],
    ids=["identical copies", "divergent copies"],
)
def test_two_copies_of_one_log_in_flight_at_once_audit_each_turn_once(
    second_log: bytes,
    turns: int,
    positives: int,
    kept: list[bytes],
    tmp_path: Path,
) -> None:
    """A second copy of a session reached while the first is in flight must audit none of the turns the first holds, and divergent copies in flight together must each be kept.

    The turns are claimed when the session starts, not when its records land, so the copy sees
    them taken. Under two sessions in flight both copies would otherwise be sent whole.
    """

    out = tmp_path / "out"
    first = tmp_path / "a" / "one.jsonl"
    second = tmp_path / "b" / "one.jsonl"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(ONE)
    second.write_bytes(second_log)

    counts = audit(
        replace(options(out, paths=(first, second)), parallel=2, parallel_cap=2)
    )

    assert (counts.turns, counts.positives) == (turns, positives)
    assert copies(store_of(out)) == sorted(copy_name(content) for content in kept)


def classification(**fields: object) -> Classification:
    """One stand-in classification as the real contract takes it: answered under the given fields, or spent when they say so."""

    answered = {
        "requested_model": "m",
        "model": "m-1",
        "backend": "chat",
        "calibrated": False,
        "input_tokens": 10,
        "output_tokens": 11,
        "attempts": 1,
        "failure": None,
        "hold": None,
        "answers": {
            wire: {"type": "predicate", "probability": 0.1, "confidence": None}
            for wire in QUESTIONS.wires.values()
        },
    }

    return Classification.model_validate({**answered, **fields})


def test_a_spent_classification_fails_the_turn_with_every_failure_listed_and_the_rate_limit_heard() -> (
    None
):
    """A spent record of the real contract, model None, tokens None, answers empty, must never reach the record's Call, whose model is a string.

    The turn fails with every failed request listed, its answered requests and every attempt
    counted, and a 429 anywhere in the turn heard as a rate limit. A path that built the record
    first would raise on the spent request, and one that read the first failure alone would miss
    the rate limit behind a 500.
    """

    unit = a_unit(["x"])
    spent = {"model": None, "input_tokens": None, "output_tokens": None, "answers": {}}
    requests = [
        classification(
            **spent,
            attempts=3,
            failure={
                "kind": "status",
                "status": 500,
                "retry_after": None,
                "message": "the route answered with an HTTP status",
            },
        ),
        classification(
            **spent,
            attempts=6,
            failure={
                "kind": "status",
                "status": 429,
                "retry_after": None,
                "message": "the route answered with an HTTP status",
            },
        ),
    ]

    turn = turn_of(unit, requests, [], options(Path("unused")))

    assert turn == Audited(
        result=FailedTurn(
            **lost(SESSION_STUB, Path("s.jsonl"), 1, turn_uuid(1), 9),
            failures=[
                RouteFailure(
                    kind="route",
                    failure=Failure(
                        kind="status",
                        status=500,
                        retry_after=None,
                        message="the route answered with an HTTP status",
                    ),
                ),
                RouteFailure(
                    kind="route",
                    failure=Failure(
                        kind="status",
                        status=429,
                        retry_after=None,
                        message="the route answered with an HTTP status",
                    ),
                ),
            ],
        ),
        calls=0,
        attempts=9,
        window=unit.after_span,
        supersedes=None,
    )


def a_session(name: str) -> Session:
    """A session with nothing in it but its name, for the flight alone."""

    return Session(
        id=name,
        log=Log(
            Path(f"{name}.jsonl"),
            1,
            f"{name}.jsonl",
            Given(f"{name}.jsonl"),
            1,
            log_place(1, 1),
        ),
        sha256=EMPTY_SHA256,
        turns=[],
        units=[],
    )


def test_a_turn_answered_whole_but_failed_keeps_the_earlier_runs_failures_and_cost() -> (
    None
):
    """A turn whose last run answered its first request but spent its block request, after an earlier run spent the first and died, is lost with both failures listed and every attempt of every run counted.

    The refusal path keeps the earlier runs. This path, the group answered whole, would otherwise
    read the last run alone: three attempts and the 503, the 429 and its two attempts gone while
    the run's totals held them.
    """

    unit = a_unit(["x"])
    spent = {"model": None, "input_tokens": None, "output_tokens": None, "answers": {}}
    earlier = classification(
        **spent,
        attempts=2,
        failure={
            "kind": "status",
            "status": 429,
            "retry_after": None,
            "message": "the route answered with an HTTP status",
        },
    )
    final = [
        classification(),
        classification(
            **spent,
            attempts=2,
            failure={
                "kind": "status",
                "status": 503,
                "retry_after": None,
                "message": "the route answered with an HTTP status",
            },
        ),
    ]

    turn = turn_of(unit, final, [[earlier]], options(Path("unused")))

    assert turn == Audited(
        result=FailedTurn(
            **lost(SESSION_STUB, Path("s.jsonl"), 1, turn_uuid(1), 5),
            failures=[
                RouteFailure(
                    kind="route",
                    failure=Failure(
                        kind="status",
                        status=429,
                        retry_after=None,
                        message="the route answered with an HTTP status",
                    ),
                ),
                RouteFailure(
                    kind="route",
                    failure=Failure(
                        kind="status",
                        status=503,
                        retry_after=None,
                        message="the route answered with an HTTP status",
                    ),
                ),
            ],
        ),
        calls=1,
        attempts=5,
        window=unit.after_span,
        supersedes=None,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"parallel": 5},
        {"parallel_peak": 4},
        {"parallel_end": 0},
        {"classify_window": 0},
        {"calls": -1},
        {"attempts": -1},
        {"seconds": -1.0},
    ],
    ids=[
        "a start past the cap",
        "a peak past the cap",
        "an end below one",
        "a classify window of nothing",
        "calls below zero",
        "attempts below zero",
        "seconds below zero",
    ],
)
def test_the_run_record_refuses_numbers_outside_its_bounds(
    changes: dict[str, object],
) -> None:
    """counts.json's run must refuse what no run can produce, as the lost turn's record already does, so a writer's slip never lands as a plausible number. Each case breaks one bound of the expected run, whose cap is three."""

    with pytest.raises(RefusalError):
        Run.model_validate({**EXPECTED_RUN.model_dump(), **changes})


def test_a_turn_lost_after_a_restart_keeps_the_failures_and_cost_of_the_earlier_runs() -> (
    None
):
    """A worker that spent a call, died, and on its next run refused the turn's first request loses the turn with the spent call's failure listed and its attempts counted, once, beside the refusal.

    A lost turn that read the last run alone would drop the 429 and cost nothing, while the run's
    totals had already counted them.
    """

    unit = a_unit(["x"])
    spent = classification(
        model=None,
        input_tokens=None,
        output_tokens=None,
        answers={},
        attempts=2,
        failure={
            "kind": "status",
            "status": 429,
            "retry_after": None,
            "message": "the route answered with an HTTP status",
        },
    )
    refusal = WorkerError(
        Path("classify.mts"),
        1,
        '{"error": "line 1: refused", "path": "-", "kind": "refused", "line": 1}',
    )

    turn = lost_turn(unit, [[spent], []], 2, refusal, 0)

    assert turn == Audited(
        result=FailedTurn(
            **lost(SESSION_STUB, Path("s.jsonl"), 1, turn_uuid(1), 2),
            failures=[
                RouteFailure(
                    kind="route",
                    failure=Failure(
                        kind="status",
                        status=429,
                        retry_after=None,
                        message="the route answered with an HTTP status",
                    ),
                ),
                WorkerFailure(kind="worker", failure="refusal", exit_code=1, run=2),
            ],
        ),
        calls=0,
        attempts=2,
        window=unit.after_span,
        supersedes=None,
    )


def test_a_resumed_run_hands_every_earlier_partial_to_the_group_that_loses_them() -> (
    None
):
    """A group a worker dies on run after run must reach its loss with every record each run answered, one list per run, so nothing a run answered is counted twice or lost.

    The echo worker answers the first request and quits on the second, every run alike, so under
    two retries the group is lost on the third run with two earlier partials and the last run's own.
    """

    clock = FakeClock()
    groups = [[Line({"name": "a"}), Line({"quit": True})]]

    handed = [
        outcome
        for outcome in resumed(
            worker_runner(ECHO, [], Echoed),
            ECHO.name,
            groups,
            RETRY,
            clock.clock(),
            threading.Event(),
            Pacing(),
        )
        if isinstance(outcome, Death)
    ]

    # Each run's partial stands by place: the first request answered, the second, which quit the worker, unanswered.
    partial = [Echoed(line=1, request={"name": "a"}), None]
    assert [
        (death.index, death.runs, death.answered, death.earlier) for death in handed
    ] == [(0, 3, partial, [partial, partial])]
    assert answered_runs([*handed[0].earlier, handed[0].answered]) == [
        [partial[0]],
        [partial[0]],
        [partial[0]],
    ]
    assert clock.waits == [1.0, 2.0]


def test_the_flight_runs_sessions_at_once_up_to_the_target() -> None:
    """Two sessions under a target of two must run at the same time, which the recorded peak alone cannot prove: each session's work waits at a barrier for the other, and gives up after five seconds."""

    together = threading.Barrier(2, timeout=5)

    def work(session: Session, stop: threading.Event) -> Iterator[str]:
        together.wait()
        if not stop.is_set():
            yield session.id

    ramp = Ramp(start=2, floor=1, ceiling=2)
    outcomes = [
        outcome
        for _session, outcome in in_flight(
            iter([a_session("a"), a_session("b")]),
            work,
            lambda _outcome: "none",
            ramp,
            threading.Event(),
        )
        if isinstance(outcome, str)
    ]

    assert (sorted(outcomes), ramp.peak) == (["a", "b"], 2)


def test_an_interrupt_lets_every_answered_outcome_through_before_the_run_ends() -> None:
    """The user's interrupt, wherever it lands, must end the run on StoppedError, drained, only after every outcome already answered reached the consumer, and must start nothing new.

    One session's work interrupts the process after its second outcome and waits for the stop
    before its third, which still reaches the consumer. The second session, parked behind a target
    of one, never starts.
    """

    outcomes: list[str] = []
    # The flight puts back what it found, so the assertion reads it first: pytest's own handler, which the conftest keeps in place under a backgrounded shell too, or a caller's.
    found = signal.getsignal(signal.SIGINT)

    def work(session: Session, stop: threading.Event) -> Iterator[str]:
        yield f"{session.id}1"
        yield f"{session.id}2"
        os.kill(os.getpid(), signal.SIGINT)
        stop.wait(INTERRUPT_PATIENCE)
        yield f"{session.id}3"

    with pytest.raises(StoppedError) as stop:
        for _session, outcome in in_flight(
            iter([a_session("a"), a_session("b")]),
            work,
            lambda _outcome: "none",
            Ramp(start=1, floor=1, ceiling=2),
            threading.Event(),
        ):
            if isinstance(outcome, str):
                outcomes.append(outcome)

    assert outcomes == ["a1", "a2", "a3"]
    assert (stop.value.signum, stop.value.drained) == (signal.SIGINT, True)
    assert signal.getsignal(signal.SIGINT) is found


def test_an_interrupt_keeps_the_answers_already_received_in_the_window() -> None:
    """A stop set while a window's answers sit received but not yet handed on must lose none of them: the session's work asks for nothing more and hands on every group answered, so a resume pays for none of them again.

    Under a window of four the echo worker answers four single groups at once. The work sets the
    stop on its first outcome, as an interrupt would, and the three behind it still reach the
    queue before the mark that the work is over. A thread that left the work on the stop abandoned
    them.
    """

    events: EventQueue[Session, object, object] = EventQueue(now=lambda: 0.0)
    stop = threading.Event()
    groups = [[Line({"name": name})] for name in ["a", "b", "c", "d"]]

    def work(_session: Session, stop: threading.Event) -> Iterator[object]:
        for outcome in resumed(
            worker_runner(ECHO, [], Echoed),
            ECHO.name,
            groups,
            RETRY,
            FakeClock().clock(),
            stop,
            Pacing(window=4),
        ):
            stop.set()
            yield outcome

    worked(a_session("a"), work, events, stop)

    handed: list[Event[Session, object, object]] = []
    got = events.get(timeout=0)
    while isinstance(got, Queued):
        handed.append(got.event)
        got = events.get(timeout=0)
    answered = [
        outcome.index for _session, outcome in handed if isinstance(outcome, Answered)
    ]
    assert (answered, handed[-1][1] is OVER) == ([0, 1, 2, 3], True)


def test_the_flight_hands_back_outcomes_while_the_walk_is_still_reading() -> None:
    """A session's outcomes must reach the consumer while the walk is still reading the next log, so an interrupt during a long walk loses nothing already answered.

    The walk here blocks after its first session until the consumer has seen three outcomes, and
    gives up after five seconds. A flight that walked before draining would wait out those five
    seconds and hand the outcomes back only after the walk failed.
    """

    seen = threading.Event()
    walk: list[str] = []

    def sessions() -> Iterator[Session]:
        yield a_session("a")
        if not seen.wait(5):
            raise RuntimeError("the consumer never saw the outcomes")
        walk.append("released")

    def work(session: Session, stop: threading.Event) -> Iterator[str]:
        for number in range(3):
            if stop.is_set():
                return
            yield f"{session.id}{number}"

    outcomes: list[str] = []
    for _session, outcome in in_flight(
        sessions(),
        work,
        lambda _outcome: "none",
        Ramp(start=2, floor=1, ceiling=2),
        threading.Event(),
    ):
        if isinstance(outcome, str):
            outcomes.append(outcome)
        if len(outcomes) == 3:
            seen.set()

    assert (outcomes, walk) == (["a0", "a1", "a2"], ["released"])


def test_a_resumed_run_sends_no_request_once_stopped() -> None:
    """Once the consumer is gone no further request may reach the worker, whose answer no one would write. The echo worker answers what it is sent, so a second group echoed would be a request sent after the stop."""

    stop = threading.Event()
    groups = [
        [Line({"name": "a"}), Line({"name": "b"})],
        [Line({"name": "c"}), Line({"name": "d"})],
    ]

    handed = []
    for outcome in resumed(
        worker_runner(ECHO, [], Echoed),
        ECHO.name,
        groups,
        RETRY,
        FakeClock().clock(),
        stop,
        Pacing(),
    ):
        handed.append(outcome)
        stop.set()

    assert handed == [
        Answered(
            0,
            [
                Echoed(line=1, request={"name": "a"}),
                Echoed(line=2, request={"name": "b"}),
            ],
            [],
        )
    ]


@pytest.mark.parametrize(
    ("parallel", "cap"), [(0, 4), (5, 4)], ids=["below one", "above the cap"]
)
def test_a_ramp_outside_one_to_its_cap_is_refused_where_it_is_built(
    parallel: int, cap: int
) -> None:
    """The command line refuses a parallel outside one to its cap, and so must the ramp and the options themselves, or a caller past the command line would start more sessions than the pool has threads for."""

    with pytest.raises(ValueError, match="runs from 1 to"):
        Ramp(start=parallel, floor=1, ceiling=cap)

    with pytest.raises(ValueError, match="runs from 1 to"):
        replace(options(Path("unused")), parallel=parallel, parallel_cap=cap)


def test_the_reference_tokenizer_counts_alike_from_every_thread() -> None:
    """Every session's thread counts reply tokens through the one encoding the main thread loaded. A count that differed or failed off the main thread would drift silently into the records."""

    tokenizer = reference_tokenizer()
    tokenizer.load()
    texts = [
        "Here is the folder, file by file.",
        "a.txt, b.txt.",
        "Done. <|endoftext|>",
    ] * 20
    expected = [tokenizer.count(text) for text in texts]

    with ThreadPoolExecutor(max_workers=8) as pool:
        counted = list(pool.map(tokenizer.count, texts))

    assert counted == expected


def test_overlapping_paths_audit_each_turn_once(tmp_path: Path) -> None:
    """A folder and a log inside it name that log twice. A walk that read it twice would double the records and the calls silently."""

    out = tmp_path / "out"

    audit(options(out, paths=(LOGS, LOGS / "one.jsonl")))

    assert records_text(out) == EXPECTED_RECORDS


@pytest.mark.parametrize(
    ("limit", "paths", "expected"),
    [
        (
            None,
            (LOGS,),
            Plan(
                sessions=2,
                done=0,
                selected=2,
                turns=8,
                units=6,
                grown=0,
                growth=0,
                gaps=6,
                calls=6,
            ),
        ),
        (
            1,
            (LOGS,),
            Plan(
                sessions=2,
                done=0,
                selected=1,
                turns=5,
                units=4,
                grown=0,
                growth=0,
                gaps=4,
                calls=4,
            ),
        ),
        (
            None,
            (LOGS / "one.jsonl", LOGS),
            Plan(
                sessions=2,
                done=0,
                selected=2,
                turns=8,
                units=6,
                grown=0,
                growth=0,
                gaps=6,
                calls=6,
            ),
        ),
    ],
    ids=["every session", "the first session", "overlapping paths"],
)
def test_a_dry_run_counts_the_walk_and_calls_and_writes_nothing(
    limit: int | None, paths: tuple[Path, ...], expected: Plan, tmp_path: Path
) -> None:
    """A dry run that sent a call or created the out folder would drift silently: with the classify worker forbidden, it must count the walk alone."""

    out = tmp_path / "never-made"
    forbidden = Workers(classify=FORBIDDEN_CLASSIFY)

    assert plan(options(out, limit=limit, paths=paths, workers=forbidden)) == expected
    assert not out.exists()


def test_a_limited_run_then_a_rerun_resume_where_the_records_end(
    tmp_path: Path,
) -> None:
    """A rerun that audited a recorded session again, or skipped a pending one, would drift silently: the first session under --limit 1, then the rest, is the whole file once."""

    out = tmp_path / "out"

    audit(options(out, limit=1))

    assert records_text(out) == "".join(EXPECTED_LINES[:4])
    assert plan(options(out)) == Plan(
        sessions=2,
        done=1,
        selected=1,
        turns=3,
        units=2,
        grown=0,
        growth=0,
        gaps=2,
        calls=2,
    )

    audit(options(out))

    assert records_text(out) == EXPECTED_RECORDS


def test_a_rerun_finishes_a_session_recorded_in_part_and_copies_its_log(
    tmp_path: Path,
) -> None:
    """A run that failed inside a session leaves its first turns recorded and, when the copy failed too, no copy in the store. A rerun that skipped the session, or copied only what it classified itself, would drift silently."""

    out = tmp_path / "out"
    out.mkdir()
    (out / "records.jsonl").write_text(EXPECTED_LINES[0], encoding="utf-8")

    audit(options(out))

    assert records_text(out) == EXPECTED_RECORDS
    assert (store_of(out) / copy_name(ONE)).read_bytes() == ONE


def test_a_run_asks_one_request_per_turn_and_a_block_request_above_the_gate_and_a_rerun_finds_nothing_left(
    tmp_path: Path,
) -> None:
    """Each turn is the find call alone, a block request more above the block gate: the plan counts one call per unit, the run one more for the positive turn, only the records, the counts and the copies are written, and a rerun finds nothing left."""

    out = tmp_path / "out"

    planned = plan(options(out))
    counts = audit(options(out))
    rerun = plan(options(out))

    assert records_of(out) == [
        AuditRecord.model_validate_json(line) for line in EXPECTED_LINES
    ]
    assert (planned.units, planned.calls, counts.calls, rerun.units) == (6, 6, 7, 0)
    assert sorted(path.name for path in out.iterdir()) == [
        "counts.json",
        "records.jsonl",
    ]


def test_the_threshold_gates_the_positives_the_leaves_and_the_copy(
    tmp_path: Path,
) -> None:
    """A positive, a leaf hit, a recall hit, or a flagged copy under a threshold the overall answer never reaches would drift silently."""

    out = tmp_path / "out"

    counts = audit(options(out, threshold=0.95))

    expected = Counts.model_validate_json(expected_counts(out))
    unreached = expected.model_copy(
        update={
            "positives": 0,
            "leaves": dict.fromkeys(expected.leaves, 0),
            "choices": {
                name: dict.fromkeys(classes, 0)
                for name, classes in expected.choices.items()
            },
            "recall": Recall(known=5, seen=4, positive=0),
            "threshold": 0.95,
            "copies": [],
        }
    )
    assert counts == unreached
    assert [record.positive for record in records_of(out)] == [False] * 6
    assert copies(store_of(out)) == []


@pytest.mark.parametrize(
    ("threshold", "tokenizer", "reason", "planned"),
    [
        (
            0.6,
            WORDS,
            "records.jsonl:1: written under another --threshold: a new --out",
            True,
        ),
        (
            0.5,
            Tokenizer("other", WORDS.count),
            "records.jsonl:1: written under another tokenizer: a new --out",
            False,
        ),
    ],
    ids=["another threshold", "another tokenizer"],
)
def test_a_rerun_under_another_threshold_or_tokenizer_is_refused(
    threshold: float, tokenizer: Tokenizer, reason: str, planned: bool, tmp_path: Path
) -> None:
    """A rerun under another threshold or tokenizer is refused by name, a window is no such change.

    Records read under one threshold or counted with one tokenizer, extended under another, would
    leave records.jsonl and counts.json disagreeing silently. The records are the same whatever
    ran at once, so a window is no such change. The plan, the report mode's over the folder's own
    records, reads them under the threshold they carry and refuses the tokenizer alone.
    """

    out = tmp_path / "out"
    audit(options(out, limit=1))
    changed = options(out, threshold=threshold, tokenizer=tokenizer)

    with pytest.raises(ValueError, match=reason):
        audit(changed)

    if planned:
        assert plan(changed).done == 1
    else:
        with pytest.raises(ValueError, match=reason):
            plan(changed)

    assert plan(replace(options(out), classify_window=4)).done == 1


@pytest.mark.parametrize(
    ("listed", "first", "recorded"),
    [
        (
            False,
            Plan(
                sessions=1,
                done=0,
                selected=1,
                turns=5,
                units=4,
                grown=0,
                growth=0,
                gaps=4,
                calls=4,
            ),
            4,
        ),
        (
            True,
            Plan(
                sessions=1,
                done=0,
                selected=1,
                turns=5,
                units=1,
                grown=0,
                growth=0,
                gaps=1,
                calls=1,
            ),
            1,
        ),
    ],
    ids=["every turn", "one listed turn"],
)
def test_two_copies_of_one_log_are_one_session_counted_and_audited_once(
    listed: bool, first: Plan, recorded: int, tmp_path: Path
) -> None:
    """A synced projects folder holds a session twice under two paths. A plan that counted the id twice, or a run that audited the copy again, with or without --units, would drift silently.

    The incident: under --units the one walk collected both copies before any turn was claimed,
    so the listed turn was rendered and classified twice and the report refused the record twice
    over.
    """

    out = tmp_path / "out"
    copies = []
    for name in ("first", "second"):
        copy = tmp_path / name / "one.jsonl"
        copy.parent.mkdir()
        copy.write_bytes((LOGS / "one.jsonl").read_bytes())
        copies.append(copy)
    units = None
    if listed:
        path = tmp_path / "units.jsonl"
        unit = {**HELD, "label": "negative", "leaves": []}
        path.write_text(json.dumps(unit) + "\n", encoding="utf-8")
        units = read_units(path)
    run = replace(options(out, paths=tuple(copies)), units=units)

    assert plan(run) == first

    audit(run)

    assert len(records_of(out)) == recorded
    assert plan(run) == Plan(
        sessions=1,
        done=1,
        selected=0,
        turns=0,
        units=0,
        grown=0,
        growth=0,
        gaps=0,
        calls=0,
    )


def refusing_copy(store: Store, *_: object) -> None:
    """A copy that fails as a full disk would, once the records are flushed."""

    raise OSError(f"copy into {store.given} refused")


def test_a_grown_log_moved_after_a_failed_copy_still_gets_its_positives_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every recorded positive turn ends a run inside a saved copy, whatever path its log sits at by then.

    The short log is audited and copied, grown with a second positive and audited again with the copy
    failing after the records flush, then moved to another input path with the short log back at the
    first. The retry has nothing left to audit and must still save a copy holding the second positive.
    """

    out = tmp_path / "out"
    first = tmp_path / "a" / "one.jsonl"
    second = tmp_path / "b" / "one.jsonl"
    first.parent.mkdir()
    second.parent.mkdir()
    lines = ONE.splitlines(keepends=True)
    short = b"".join(lines[:3])
    grown = b"".join(lines).replace(b'"Thanks."', b'"Thanks. [object=reply]"')

    first.write_bytes(short)
    audit(options(out, paths=(first,)))

    assert copies(store_of(out)) == [copy_name(short)]

    first.write_bytes(grown)
    monkeypatch.setattr(
        "thirdviewbench.data.audit.records.cover.publish", refusing_copy
    )
    with pytest.raises(OSError, match="refused"):
        audit(options(out, paths=(first,)))

    assert (len(records_of(out)), copies(store_of(out))) == (5, [copy_name(short)])

    monkeypatch.undo()
    second.write_bytes(grown)
    first.write_bytes(short)
    counts = audit(options(out, paths=(first, second)))

    assert (counts.positives, counts.uncovered) == (2, [])
    assert copies(store_of(out)) == sorted([copy_name(short), copy_name(grown)])
    assert (store_of(out) / copy_name(grown)).read_bytes() == grown


def test_a_log_renamed_after_its_audit_resumes_without_error(tmp_path: Path) -> None:
    """A log that moved since its turns were recorded is no error when a saved copy holds its positives.

    The resume selects the new log's turns alone, appends them, and writes counts.json.
    """

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(ONE)
    audit(options(out, paths=(log,)))

    renamed = log.with_name("renamed.jsonl")
    log.rename(renamed)
    paths = (renamed, LOGS / "two.jsonl")

    assert plan(options(out, paths=paths)) == Plan(
        sessions=2,
        done=1,
        selected=1,
        turns=3,
        units=2,
        grown=0,
        growth=0,
        gaps=2,
        calls=2,
    )

    counts = audit(options(out, paths=paths))

    assert (counts.turns, counts.positives, counts.uncovered) == (6, 1, [])
    assert copies(store_of(out)) == [copy_name(ONE)]
    assert (out / "counts.json").exists()


def test_divergent_copies_of_a_session_count_once_and_are_each_kept(
    tmp_path: Path,
) -> None:
    """Two logs share a session id and its first turn and diverge after it.

    A plan counting one copy's turns would hide the other's, and a copy replacing the other's would
    lose a positive, so the turns count by uuid across both and each flagged file is kept.
    """

    out = tmp_path / "out"
    first = tmp_path / "a" / "one.jsonl"
    second = tmp_path / "b" / "one.jsonl"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(ONE)
    second.write_bytes(DIVERGENT)

    assert plan(options(out, paths=(first, second))) == Plan(
        sessions=1,
        done=0,
        selected=1,
        turns=6,
        units=5,
        grown=0,
        growth=0,
        gaps=5,
        calls=5,
    )

    counts = audit(options(out, paths=(first, second)))

    assert (counts.turns, counts.positives) == (5, 2)
    assert copies(store_of(out)) == sorted([copy_name(ONE), copy_name(DIVERGENT)])
    assert (store_of(out) / copy_name(ONE)).read_bytes() == ONE
    assert (store_of(out) / copy_name(DIVERGENT)).read_bytes() == DIVERGENT


def test_a_copy_with_a_cut_last_line_still_covers_its_positives(tmp_path: Path) -> None:
    """A live log's last line can end midway through a UTF-8 character.

    The sessions worker skips that line, so the saved copy carries it, and a resume that read the copy
    as text would fail before counts.json is written. Each line decodes on its own instead, and the
    resume runs against another log, so the copy alone must hold the positive.
    """

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    cut = ONE + b"\xe2\x80"
    log.write_bytes(cut)
    audit(options(out, paths=(log,)))

    assert (len(records_of(out)), copies(store_of(out))) == (4, [copy_name(cut)])

    counts = audit(options(out, paths=(LOGS / "two.jsonl",)))

    assert (counts.turns, counts.uncovered) == (6, [])


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (
            (LOGS,),
            [
                Log(
                    LOGS / "one.jsonl",
                    1,
                    "one.jsonl",
                    Given(str(LOGS / "one.jsonl")),
                    1,
                    log_place(1, 1),
                ),
                Log(
                    LOGS / "two.jsonl",
                    1,
                    "two.jsonl",
                    Given(str(LOGS / "two.jsonl")),
                    2,
                    log_place(2, 1),
                ),
            ],
        ),
        (
            (AGENT_LOG,),
            [
                Log(
                    AGENT_LOG,
                    1,
                    "agent-0a0a0a0a.jsonl",
                    Given(str(AGENT_LOG)),
                    1,
                    log_place(1, 1),
                )
            ],
        ),
        (
            (LOGS, AGENT_LOG),
            [
                Log(
                    LOGS / "one.jsonl",
                    1,
                    "one.jsonl",
                    Given(str(LOGS / "one.jsonl")),
                    1,
                    log_place(1, 1),
                ),
                Log(
                    LOGS / "two.jsonl",
                    1,
                    "two.jsonl",
                    Given(str(LOGS / "two.jsonl")),
                    2,
                    log_place(2, 1),
                ),
                Log(
                    AGENT_LOG,
                    2,
                    "agent-0a0a0a0a.jsonl",
                    Given(str(AGENT_LOG)),
                    3,
                    log_place(3, 2),
                ),
            ],
        ),
    ],
    ids=["a folder walk", "an explicit path", "a folder and the log named outright"],
)
def test_a_folder_walk_skips_the_subagent_logs_and_an_explicit_path_reads_one(
    paths: tuple[Path, ...], expected: list[Log]
) -> None:
    """The sessions worker reads a subagent transcript's agent-*.jsonl records as sidechain and yields no turn for them.

    A walk that handed them to the sessions worker would spend the run on them, and one that refused
    a log named outright would hide what the reader asked for. Each log carries what the counts say
    it by: its path under the folder walked, or its own name when named outright, and that path's
    place among those given; and its place among every log of the walk, which a collision line names.
    """

    assert list(session_files(paths, READING)) == expected


def test_the_walk_runs_one_sessions_worker_over_every_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker process per log would pass every other test and cost each log a process start, minutes over a projects folder: two logs must be one run over a requests file, gone once the run is over."""

    requests_files: list[Path] = []
    run = walk_module.run_worker

    def counted(
        script: Path,
        args: Sequence[str],
        requests: Iterable[BaseModel],
        record: type[Turn],
    ) -> Iterator[Turn]:
        requests_files.append(Path(args[-1]))
        return run(script, args, requests, record)

    monkeypatch.setattr(walk_module, "run_worker", counted)

    counts = plan(options(tmp_path / "out"))

    assert counts.sessions == 2
    assert [path.exists() for path in requests_files] == [False]


@pytest.mark.parametrize(
    "content",
    [
        None,
        ONE.replace(b'"Thanks."', b'"Thanks. \\ud800"'),
        ONE.replace(SESSION_ONE.encode(), b"\\ud800"),
    ],
    ids=[
        "a log that is not there",
        "a log with a lone surrogate in a turn",
        "a log whose session id is a lone surrogate, which reaches the line's words",
    ],
)
def test_a_log_the_real_worker_refuses_is_listed_by_its_position_and_the_logs_beside_it_audited(
    content: bytes | None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The real sessions worker's refusal names the log and its request, not the requests file the walk wrote and removed: the walk reads it as that log's own, lists the log by its position and the worker's exit code, and audits the logs beside it whole.

    The incident: one such refusal ended a corpus audit, the error naming the log and no plan. The
    refused log sits between the two served, so a walk that stopped at it would lose the third. A
    session id spelt as a lone surrogate reaches the worker's line, which the walk must still
    read, and a dry run says the refusal too.
    """

    broken = tmp_path / "broken.jsonl"
    if content is not None:
        broken.write_bytes(content)
    out = tmp_path / "out"
    paths = (LOGS / "one.jsonl", broken, LOGS / "two.jsonl")
    refused = RefusedLog(log=2, under=2, exit_code=1)

    counts = audit(options(out, paths=paths))

    written = Counts.model_validate_json((out / "counts.json").read_text("utf-8"))
    assert records_text(out) == EXPECTED_RECORDS
    assert (counts.run.refused, written.run.refused) == ([refused], [refused])

    capsys.readouterr()

    assert plan(options(out, paths=paths)) == Plan(
        sessions=2,
        done=2,
        selected=0,
        turns=0,
        units=0,
        grown=0,
        growth=0,
        gaps=0,
        calls=0,
    )
    assert capsys.readouterr().err.splitlines() == [
        "log 2 under path 2: the sessions worker refused, exit 1"
    ]


@pytest.mark.parametrize(
    ("layout", "refused"),
    [
        (
            {"a.jsonl": ONE, "b/unreadable.jsonl": UNREADABLE, "c.jsonl": TWO},
            [2],
        ),
        ({"a.jsonl": UNREADABLE, "b.jsonl": ONE, "c.jsonl": TWO}, [1]),
        ({"a.jsonl": ONE, "b.jsonl": TWO, "c.jsonl": UNREADABLE}, [3]),
        (
            {
                "a.jsonl": ONE,
                "b.jsonl": UNREADABLE,
                "c.jsonl": UNREADABLE,
                "d.jsonl": TWO,
            },
            [2, 3],
        ),
    ],
    ids=["between the two served", "first", "last", "two in a row"],
)
def test_a_log_the_worker_refuses_is_listed_under_the_folder_walked_and_the_walk_goes_on(
    layout: dict[str, bytes],
    refused: list[int],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A log the sessions worker cannot read costs the run that log alone, wherever it sits: the logs beside it are audited whole, each refused one is listed by its position among the logs walked and the worker's exit code, and the run's line counts them.

    A walk that stopped at a refusal, started the next run over, or lost the log in hand at one
    would show in the records or the list.
    """

    logs = tmp_path / "logs"
    for name, content in layout.items():
        (logs / name).parent.mkdir(parents=True, exist_ok=True)
        (logs / name).write_bytes(content)
    out = tmp_path / "out"
    workers = replace(WORKERS, sessions=SESSIONS_STAND_IN)

    counts = audit(options(out, paths=(logs,), workers=workers))

    said = capsys.readouterr().err.splitlines()
    assert (counts.sessions, counts.turns, counts.run.failed) == (2, 6, [])
    assert [record.uuid[:8] for record in records_of(out)] == [
        json.loads(line)["uuid"][:8] for line in EXPECTED_LINES
    ]
    assert counts.run.refused == [
        RefusedLog(log=position, under=1, exit_code=1) for position in refused
    ]
    assert [line for line in said if line.startswith("log ")] == [
        f"log {position} under path 1: the sessions worker refused, exit 1"
        for position in refused
    ]
    assert said[-1] == RUN_LINE.replace(
        "0 log(s) refused", f"{len(refused)} log(s) refused"
    )


@pytest.mark.parametrize(
    ("marker", "code"),
    [
        ("[dies x1]", 3),
        ("[dies after 1 x1]", 3),
        ("[cut x1]", -9),
    ],
    ids=[
        "dies before the second log's first turn",
        "dies after it",
        "killed inside it, half a line written",
    ],
)
def test_a_sessions_worker_that_dies_runs_again_from_the_log_in_hand_after_a_doubling_wait(
    marker: str,
    code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A sessions worker that dies with no failure line names no log to go past, so it is run again after the doubling wait, from the log whose turns were in hand, and every turn is audited once.

    The stand-in dies on the second log on its first run alone: before its first turn, after it,
    or inside its line. A walk that read the death as a refusal would lose that log, one that took
    the log in hand as whole would lose the turns the worker never wrote, and one that read half
    a line as a record would end the run on it.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "a.jsonl").write_bytes(ONE)
    (logs / "b.jsonl").write_bytes(b'{"stand-in": "' + marker.encode() + b'"}\n' + TWO)
    out = tmp_path / "out"
    clock = FakeClock()
    workers = replace(WORKERS, sessions=SESSIONS_STAND_IN)

    counts = audit(options(out, paths=(logs,), clock=clock, workers=workers))

    notices = [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("sessions.mts died")
    ]
    assert (counts.turns, counts.run.failed, counts.run.refused) == (6, [], [])
    assert [record.uuid[:8] for record in records_of(out)] == [
        json.loads(line)["uuid"][:8] for line in EXPECTED_LINES
    ]
    assert clock.waits == [1.0]
    assert notices == [f"sessions.mts died, exit {code}, run 2 in 1.0 s"]


def test_a_sessions_worker_that_dies_on_every_run_ends_the_run_past_the_retries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A sessions worker that dies on every run is given --retries runs again, each after the doubling wait, and then ends the run on its error as before this seam: nothing recorded, no counts.json, no log listed as refused for a death."""

    log = tmp_path / "one.jsonl"
    log.write_bytes(b'{"stand-in": "[dies]"}\n' + ONE)
    out = tmp_path / "out"
    clock = FakeClock()
    workers = replace(WORKERS, sessions=SESSIONS_STAND_IN)

    with pytest.raises(WorkerError, match=re.escape(DIED)):
        audit(options(out, paths=(log,), clock=clock, workers=workers))

    notices = [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("sessions.mts died")
    ]
    assert (records_text(out), (out / "counts.json").exists()) == ("", False)
    assert clock.waits == [1.0, 2.0]
    assert notices == [
        f"sessions.mts died, exit 3, run {run} in {wait:.1f} s"
        for run, wait in enumerate([1.0, 2.0], 2)
    ]


@pytest.mark.parametrize(
    ("marker", "error"),
    [
        ("[usage]", "sessions.mts died, exit 2"),
        ("[own failure]", "sessions.mts refused, exit 1"),
        ("[bad request]", "sessions.mts refused, exit 1"),
    ],
    ids=[
        "a usage exit",
        "a failure line naming no request",
        "a failure line naming the requests file and a request",
    ],
)
def test_a_sessions_worker_failure_that_no_rerun_mends_ends_the_run(
    marker: str, error: str, tmp_path: Path
) -> None:
    """A usage exit, a failure line naming no request, and one naming the requests file in place of a log are the worker's own failures: the run ends on the error and leaves no counts.json.

    A walk that looked the requests file up among its logs would end on a KeyError instead. The
    walk comes before any call, so no session is audited before the end, the log written whole
    before the failure line included, and the rerun audits them all.
    """

    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "a.jsonl").write_bytes(ONE)
    (logs / "b.jsonl").write_bytes(b'{"stand-in": "' + marker.encode() + b'"}\n' + TWO)
    out = tmp_path / "out"
    workers = replace(WORKERS, sessions=SESSIONS_STAND_IN)

    with pytest.raises(WorkerError, match=re.escape(error)):
        audit(options(out, paths=(logs,), workers=workers))

    assert (len(records_of(out)), (out / "counts.json").exists()) == (0, False)


def test_the_tokenizer_loads_before_the_first_paid_call(tmp_path: Path) -> None:
    """An encoding that loads on the first count, after the classifications, would lose them when the load fails. With every call forbidden, the load's own error must be the one raised, before any record."""

    out = tmp_path / "out"
    unloadable = Tokenizer("unloadable", no_encoding)

    with pytest.raises(RuntimeError, match="no encoding"):
        audit(
            options(
                out, tokenizer=unloadable, workers=Workers(classify=FORBIDDEN_CLASSIFY)
            )
        )

    assert records_text(out) == ""


@pytest.mark.parametrize(
    ("index", "expected"),
    [(0, None), (1, (["x", "y"], "hi", 0)), (3, (["x", "y"], "hi", 2))],
    ids=["nothing before", "its own replies", "two turns back"],
)
def test_reply_before_walks_back_to_the_latest_turn_with_a_reply(
    index: int, expected: tuple[list[str], str, int] | None
) -> None:
    """A turn that follows an error alone has no reply of its own. A search that stopped at it would audit nothing for the reply the reader last saw, and the reader turn that reply answered comes with it."""

    turns = [a_turn(0, []), a_turn(1, ["x", "y"]), a_turn(2, []), a_turn(3, [])]

    found = reply_before(turns, index)
    seen = found and ([i.text for i in found[0]], found[1], len(found[2]))

    assert seen == expected


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("session\tturn_idx\n11111111\t1\n", "have no turn_uuid8 column"),
        (
            "session\tturn_idx\tturn_uuid8\n\t1\t0a0a0003\n",
            ":2: a known pair needs session",
        ),
        (
            "session\tturn_idx\tturn_uuid8\n11111111\t\t\n",
            ":2: a known pair needs session",
        ),
        (
            "session\tturn_idx\tturn_uuid8\n11111111\n",
            ":2: a known pair needs session",
        ),
        (
            "session\tturn_idx\tturn_uuid8\n11111111\tone\t\n",
            ":2: turn_idx is not an integer",
        ),
    ],
    ids=[
        "a column missing",
        "no session prefix",
        "no turn field",
        "a short row",
        "a turn index that is no integer",
    ],
)
def test_known_pairs_outside_the_shape_are_refused_by_line(
    text: str, reason: str, tmp_path: Path
) -> None:
    """A pair with no session or no turn would match nothing or everything and skew the recall check silently. A short or misspelt row must name its line, not crash."""

    path = tmp_path / "known.tsv"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=reason):
        read_known(path)


@pytest.mark.parametrize(
    "flags",
    [
        ["--threshold", "nan"],
        ["--threshold", "1.5"],
        ["--threshold", "-0.1"],
        ["--limit", "-1"],
        ["--out", str(PACKAGE / "src" / "audit-out")],
        ["--known", str(DATA / "missing.tsv")],
        ["--units", str(DATA / "missing.jsonl")],
        ["--parallel", "0"],
        ["--parallel-cap", "0"],
        ["--parallel", "4", "--parallel-cap", "2"],
        ["--classify-window", "0"],
        ["--retries", "-1"],
        ["--backoff", "nan"],
        ["--backoff", "inf"],
        ["--backoff", "-0"],
        ["--backoff-cap", "-1"],
        ["--retries", "101"],
    ],
    ids=[
        "threshold nan",
        "threshold above one",
        "threshold below zero",
        "limit below zero",
        "out inside the repository",
        "known file missing",
        "units file missing",
        "parallel zero",
        "parallel cap zero",
        "parallel cap below parallel",
        "classify window zero",
        "retries below zero",
        "backoff nan",
        "backoff infinite",
        "backoff negative zero",
        "backoff cap below zero",
        "retries past the bound",
    ],
)
def test_the_command_line_refuses_what_the_run_cannot_take(
    flags: list[str], tmp_path: Path
) -> None:
    """Each flag the run cannot take is refused at the command line with exit 2, before any work.

    A NaN threshold reads as no positives and a null threshold the contract rejects, a negative limit
    plans one session and then raises, an --out inside the repository lands measured data beside the
    code, a missing --known would surface after the paid calls, a parallel of zero never starts a
    session, a cap below the start never raises, a NaN, infinite, negative or negative zero
    wait is no wait, the last a spelling the worker's grammar refuses, and retries past the bound
    would spend hours on one request. The dry run keeps the boundary free of any paid worker,
    should a refusal ever fail to fire.
    """

    given = {"--out": str(tmp_path / "out")}
    given.update(zip(flags[::2], flags[1::2], strict=True))
    flat = [part for pair in given.items() for part in pair]
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        *AUDIT_ARGV,
        *flat,
        "--dry-run",
    ]

    with pytest.raises(SystemExit) as refusal:
        args = build_parser().parse_args(argv)
        args.run(args)

    assert refusal.value.code == 2
    assert not (tmp_path / "out").exists()


def test_from_a_linked_worktree_a_bare_out_sits_under_the_main_checkout_and_its_tracked_paths_are_refused(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run from a pinned worktree must write beside the runs before it, under the main checkout, and the guard must still refuse a tracked path there.

    git's common dir points at the main checkout, and git is asked about whichever checkout holds
    the path, not the one the code runs from. A guard that only asked about paths under the code's
    own root let any main-checkout path through from a worktree. The parse leaves the default
    unresolved, so building a parser asks git nothing, and a folder with no git falls back to the
    code's own root.
    """

    subprocess.run(
        [
            "git",
            "-c",
            "user.email=a@example.com",
            "-c",
            "user.name=a",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "root",
        ],
        cwd=checkout,
        check=True,
    )
    tree = tmp_path / "tree"
    subprocess.run(
        ["git", "worktree", "add", "-q", "--detach", str(tree)],
        cwd=checkout,
        check=True,
    )
    monkeypatch.setattr("thirdviewbench.arguments.ROOT", tree)
    main = checkout.resolve()

    assert main_checkout() == main
    assert (
        build_parser()
        .parse_args(
            ["audit", "run", "--questions", str(QUESTIONS_FILE), str(LOGS), *AUDIT_ARGV]
        )
        .out
        is None
    )
    assert default_out() == main / "work" / "audit"
    assert output_folder(str(main / "work" / "audit")) == main / "work" / "audit"
    with pytest.raises(argparse.ArgumentTypeError, match="where git would track it"):
        output_folder(str(main / "src" / "audit-out"))

    subprocess.run(
        ["git", "worktree", "remove", "--force", str(tree)],
        cwd=checkout,
        check=True,
    )

    monkeypatch.setattr("thirdviewbench.arguments.ROOT", tmp_path / "no-git")

    assert main_checkout() == tmp_path / "no-git"
    assert (
        output_folder(str(tmp_path / "no-git" / "out")) == tmp_path / "no-git" / "out"
    )


def test_the_command_line_takes_an_out_under_work_without_creating_it() -> None:
    """The layout keeps the audit's output inside the checkout under work/, which git ignores. A guard that refused every path under the root would refuse it, and the parse creates nothing."""

    out = ROOT / "work" / "audit-out"
    existed = out.exists()

    args = build_parser().parse_args(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            str(LOGS),
            *AUDIT_ARGV,
            "--out",
            str(out),
        ]
    )

    assert args.out == out.resolve()
    assert out.exists() == existed


@pytest.mark.parametrize(
    ("folder", "present"),
    [
        ("work/audit", False),
        ("work/audit", True),
        ("work", False),
        ("work", True),
        ("work/", False),
        ("generated", False),
    ],
    ids=[
        "work/audit absent",
        "work/audit present",
        "work absent",
        "work present",
        "work with a slash",
        "generated absent",
    ],
)
def test_out_under_an_ignored_folder_is_taken_before_and_after_the_folder_exists(
    checkout: Path,
    folder: str,
    present: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folder-only rule such as generated/ is, to git, no match for a bare name that does not exist yet. When /work/ was one, a guard that asked about the bare folder refused --out work until the first run had made it."""

    monkeypatch.setattr("thirdviewbench.arguments.ROOT", checkout)
    if present:
        (checkout / folder).mkdir(parents=True)

    assert output_folder(f"{checkout}/{folder}") == (checkout / folder).resolve()


@pytest.mark.parametrize(
    ("folder", "present"),
    [
        ("profiles/public", False),
        ("profiles/public", True),
        ("profiles/public/", False),
        ("profiles/public/x", False),
        ("src/audit-out", False),
    ],
    ids=[
        "profiles/public absent",
        "profiles/public present",
        "profiles/public with a slash",
        "nested under profiles/public",
        "src",
    ],
)
def test_out_where_git_would_track_it_is_refused_naming_the_rule(
    checkout: Path,
    folder: str,
    present: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folder git would track is refused absent, present, with a slash and nested. The public tier's re-include rule was once folder-only, so asked about the bare absent name git called the tier ignored, and the audit copied session logs into it."""

    monkeypatch.setattr("thirdviewbench.arguments.ROOT", checkout)
    if present:
        (checkout / folder).mkdir(parents=True)

    with pytest.raises(argparse.ArgumentTypeError, match="where git would track it"):
        output_folder(f"{checkout}/{folder}")


def test_out_is_judged_as_a_folder_and_not_by_one_file_the_run_writes(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rule over the one name records.jsonl, here in .git/info/exclude, would admit a folder in the tracked tier to a guard that asked about that file, while the run writes counts.json, renders/ and whole session copies beside it."""

    info = checkout / ".git" / "info"
    info.mkdir(exist_ok=True)
    (info / "exclude").write_text("records.jsonl\n", encoding="utf-8")
    monkeypatch.setattr("thirdviewbench.arguments.ROOT", checkout)

    with pytest.raises(argparse.ArgumentTypeError, match="where git would track it"):
        output_folder(f"{checkout}/profiles/public/audit")


def test_out_at_a_file_is_refused_as_one_inside_the_repository_and_outside(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked with a trailing slash, git answers for a folder of the file's name, ignored under work/, and a file outside the repository met the outside return before any check.

    A folder asked for beneath a file would pass git too. Either way the run's own mkdir would
    fail later with less to say.
    """

    monkeypatch.setattr("thirdviewbench.arguments.ROOT", checkout)
    notes = checkout / "work" / "notes.txt"
    notes.parent.mkdir()
    notes.write_text("kept\n", encoding="utf-8")

    with pytest.raises(argparse.ArgumentTypeError, match=r"^a file, not a folder$"):
        output_folder(str(notes))

    with pytest.raises(
        argparse.ArgumentTypeError,
        match=r"^under a file, so nothing can be made there$",
    ):
        output_folder(str(notes / "deeper" / "audit"))

    outside = tmp_path / "outside.txt"
    outside.write_text("", encoding="utf-8")
    with pytest.raises(argparse.ArgumentTypeError, match=r"^a file, not a folder$"):
        output_folder(str(outside))


def test_out_is_refused_by_name_when_git_cannot_answer(checkout: Path) -> None:
    """A checkout whose git cannot answer at all, as with a broken config, exits 128 like a folder outside any checkout. Read as outside, the guard would let a tracked path through, so only git's own "not a git repository" reads as outside."""

    (checkout / ".git" / "config").write_text("[core\n", encoding="utf-8")

    with pytest.raises(
        argparse.ArgumentTypeError,
        match=r"^git could not say which checkout holds it: git exited 128$",
    ):
        output_folder(str(checkout / "work" / "audit"))


def test_the_reference_tokenizer_counts_a_special_token_spelling_as_text() -> None:
    """A reply that spells a special token makes tiktoken's encode raise, and read as a special token it would count as one.

    Read as text it is seven o200k_base tokens.
    """

    tokenizer = reference_tokenizer()

    assert tokenizer.name == "o200k_base"
    assert tokenizer.count("<|endoftext|>") == 7
    assert tokenizer.count("Done. <|endoftext|> Nothing more.") == 12


def test_the_audit_tests_collect_alike_under_the_importlib_import_mode() -> None:
    """The tests' helper module imports under pytest's importlib mode as under the default: tests/ is on the path by configuration, not by the import mode, so both modes collect the same tests of this file."""

    collected = []
    for mode in ["prepend", "importlib"]:
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                f"--import-mode={mode}",
                "--collect-only",
                "-q",
                str(PACKAGE / "tests" / "test_audit.py"),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        summary = re.search(r"(\d+) tests? collected.*", done.stdout)
        collected.append(
            (
                done.returncode,
                summary and summary.group(1),
                summary is not None and "error" in summary.group(0),
            )
        )

    assert collected[0] == collected[1]
    assert (collected[0][0], collected[0][2]) == (0, False)
    assert collected[0][1] is not None

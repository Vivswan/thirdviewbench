"""The audit over the hand-written logs under tests/data/audit, with stand-ins for the classify and render workers: no browser, and no network but tiktoken's one fetch of o200k_base into its cache when the cache is cold."""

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
from hashlib import sha256
from pathlib import Path
from queue import Queue

import pytest
from helpers.audit import (
    AGENT_LOG,
    CRASHED,
    DATA,
    DIED,
    DIVERGENT,
    ECHO,
    EXPECTED_COUNTS,
    EXPECTED_LINES,
    EXPECTED_RECORDS,
    EXPECTED_RUN,
    FAILING,
    FORBIDDEN,
    HELD,
    LOGS,
    ONE,
    REFUSED,
    RETRY,
    RUN_LINE,
    SESSION_ONE,
    SESSION_THREE,
    SESSION_TWO,
    SESSIONS_STAND_IN,
    TICK,
    TWO,
    UNREADABLE,
    WORDS,
    WORKERS,
    FakeClock,
    InterruptingClock,
    PausingClock,
    StillClock,
    a_turn,
    by_session,
    copies,
    copy_name,
    long_session,
    lost,
    marked,
    no_encoding,
    options,
    peaks,
    records_of,
    records_text,
    renders,
    run_under,
)
from pydantic import BaseModel, RootModel, ValidationError

import thirdviewbench.audit.walk as walk_module
from thirdviewbench.audit.known import read_known
from thirdviewbench.audit.parallel import OVER, Event, Ramp, in_flight, worked
from thirdviewbench.audit.questions import LEAVES, RESTATED
from thirdviewbench.audit.retry import (
    Answered,
    Clock,
    Death,
    Held,
    Pacing,
    Retry,
    RunHold,
    resumed,
)
from thirdviewbench.audit.run import (
    Audited,
    Views,
    Workers,
    audit,
    lost_turn,
    plan,
    turn_of,
)
from thirdviewbench.audit.tokens import Tokenizer, reference_tokenizer
from thirdviewbench.audit.walk import Log, Session, Unit, reply_before, session_files
from thirdviewbench.calibration.units import read_units
from thirdviewbench.cli import build_parser, default_out, main_checkout, output_folder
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
    Hold,
    PredicateQuestion,
)
from thirdviewbench.contracts.sessions import Turn
from thirdviewbench.workers import ROOT, WorkerError


def test_a_run_writes_the_records_the_counts_and_the_flagged_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The record per turn, the counts over them, the run's own line, and the byte-identical copy of a flagged log drift silently without this pin.

    The refusal turn, the leaf without an overall, the reply one turn back, the full-page rule,
    the recall check, the run's settings and its throughput under the test clock all sit in the
    expected files. Each log renders in a folder of its own.
    """

    out = tmp_path / "out"

    counts = audit(options(out))

    assert records_text(out) == EXPECTED_RECORDS
    assert (out / "counts.json").read_text(encoding="utf-8") == EXPECTED_COUNTS
    assert counts == Counts.model_validate_json(EXPECTED_COUNTS)
    assert copies(out) == [copy_name(ONE)]
    assert (out / "sessions" / copy_name(ONE)).read_bytes() == ONE
    assert [name[:36] for name in renders(out)] == [SESSION_ONE, SESSION_TWO]
    assert all(re.fullmatch(r".{36}-[0-9a-f]{8}", name) for name in renders(out))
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
    assert copies(out) == [copy_name(ONE)]


@pytest.mark.parametrize("parallel", [1, 3], ids=["one at a time", "three in flight"])
def test_a_session_whose_turn_is_refused_loses_that_turn_and_the_others_stand(
    parallel: int, tmp_path: Path
) -> None:
    """A request the worker refuses is one turn lost, listed for the rerun, and never the run's end: the other sessions, in flight beside it or not, finish whole.

    The refusal's text reaches the list, and a dry run afterwards finds the lost turn pending.
    """

    out = tmp_path / "out"
    paths = (LOGS, DATA / "failing.jsonl")

    counts = audit(replace(options(out, paths=paths), parallel=parallel))

    assert counts.turns == 7
    assert counts.run.failed == [
        FailedTurn(
            **lost(
                SESSION_THREE,
                DATA / "failing.jsonl",
                2,
                "0c0c0005-0000-4000-8000-000000000000",
                0,
            ),
            failures=[
                WorkerFailure(
                    kind="worker",
                    call="classify",
                    failure="refusal",
                    error=REFUSED,
                    run=1,
                )
            ],
        )
    ]
    grouped = by_session(records_text(out).splitlines(keepends=True))
    assert [json.loads(line)["uuid"][:8] for line in grouped.pop(SESSION_THREE)] == [
        "0c0c0003"
    ]
    assert grouped == by_session(EXPECTED_LINES)
    assert plan(options(out, paths=paths)) == Plan(
        sessions=3, done=2, selected=1, turns=3, units=1, calls=3
    )


def zombie_children() -> list[int]:
    """The pids of this process's children that exited and were never waited for, as Linux lists them under /proc. Empty where there is no /proc."""

    zombies = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, ppid = stat.read_text().rsplit(")", 1)[1].split()[:2]
        except (OSError, ValueError):
            continue

        if state == "Z" and int(ppid) == os.getpid():
            zombies.append(int(stat.parent.name))

    return zombies


def test_an_early_exit_closes_the_walk_with_its_worker_reaped_and_its_requests_folder_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that ends early, on a usage exit here, must close the walk it left suspended, so the sessions worker is waited for and its requests folder removed at once, not at garbage collection.

    The exception keeps the run's frame alive, as a caller's handler would, so a walk left to the
    collector still holds both here. The requests folder is read off the worker's own command line.
    """

    folders: list[Path] = []
    run = walk_module.run_worker

    def noted(
        script: Path,
        args: Sequence[str],
        requests: Iterable[BaseModel],
        record: type[Turn],
    ) -> Iterator[Turn]:
        folders.append(Path(args[0]).parent)
        return run(script, args, requests, record)

    monkeypatch.setattr(walk_module, "run_worker", noted)
    log = tmp_path / "usage.jsonl"
    log.write_bytes(FAILING.replace(b"[fail]", b"[usage]"))

    with pytest.raises(WorkerError, match=re.escape("classify.mts exited 2: usage")):
        audit(options(tmp_path / "out", paths=(log, LOGS)))

    assert ([folder.exists() for folder in folders], zombie_children()) == ([False], [])


@pytest.mark.parametrize(
    ("parallel", "failing_first", "whole", "left"),
    [(3, False, [SESSION_ONE, SESSION_TWO], 1), (1, True, [], 7)],
    ids=["three in flight", "one at a time, the failing log first"],
)
def test_a_worker_that_exits_on_its_usage_ends_the_run_after_the_sessions_in_flight(
    parallel: int, failing_first: bool, whole: list[str], left: int, tmp_path: Path
) -> None:
    """A usage exit is nothing a rerun of the worker mends, so the run ends on it: no session starts after it, the ones in flight beside it write their records, and the error is raised last.

    The error is the worker's, the failed session's records before the exit stand, no counts.json
    is left, and once the log is mended a rerun resumes with what is left.
    """

    out = tmp_path / "out"
    out.mkdir()
    (out / "counts.json").write_text("{}", encoding="utf-8")
    log = tmp_path / "usage.jsonl"
    log.write_bytes(FAILING.replace(b"[fail]", b"[usage]"))
    paths = (log, LOGS) if failing_first else (LOGS, log)

    with pytest.raises(WorkerError, match=re.escape("classify.mts exited 2: usage")):
        audit(replace(options(out, paths=paths), parallel=parallel))

    grouped = by_session(records_text(out).splitlines(keepends=True))
    assert [json.loads(line)["uuid"][:8] for line in grouped.pop(SESSION_THREE)] == [
        "0c0c0003"
    ]
    assert grouped == {
        session_id: lines
        for session_id, lines in by_session(EXPECTED_LINES).items()
        if session_id in whole
    }
    assert not (out / "counts.json").exists()

    log.write_bytes(FAILING.replace(b" [fail]", b""))

    assert plan(options(out, paths=paths)).units == left
    assert audit(replace(options(out, paths=paths), parallel=3)).turns == 8


def test_a_turn_failed_past_the_retries_is_listed_and_audited_again_on_the_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call the route failed past classify's retries loses its turn alone: listed with its status and the turn's whole cost, it halves the ramp, the session's other turns stand, and the rerun audits it.

    The failed call's three attempts beside the turn's two answered calls pin the pass-through of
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
        parallel_end=1,
        calls=11,
        attempts=14,
        seconds=13 * TICK,
        calls_per_minute=11 * 60 / (13 * TICK),
        failed=[
            FailedTurn(
                **lost(SESSION_ONE, log, 2, "0a0a0005-0000-4000-8000-000000000000", 5),
                failures=[
                    RouteFailure(
                        kind="route",
                        call="find",
                        status=429,
                        error="POST /v1/decisions: 429 status code (no body)",
                    )
                ],
            )
        ],
    )
    assert clock.waits == []
    assert plan(options(out, paths=(log,))) == Plan(
        sessions=1, done=0, selected=1, turns=5, units=1, calls=3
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

    The incident: the gateway answered 429 on a per-user budget with a Retry-After far past any
    backoff cap, counting down to one reset for every call in flight. Retried every cap seconds,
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
    held = Hold(reset_at=2000, budget="example-budget")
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
        parallel_end=3,
        calls=12,
        attempts=12,
        seconds=seconds,
        calls_per_minute=12 * 60 / seconds,
        failed=[],
        holds=[held],
    )
    assert clock.waits == [2000.0]
    assert hold_lines == [
        (
            "hold: 2000 s (33.3 min) to the reset of the example-budget budget, "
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
            13,
            None,
            [2000.0],
        ),
        (
            "[retried x1] [hold 2000 x1] [crash]",
            ["0a0a0003", "0a0a0007", "0a0a0009"],
            [],
            10,
            1,
            [2000.0, 1.0, 2.0],
        ),
    ],
    ids=["answered after the hold", "lost to a worker death after the hold"],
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
    """A call retried once and then held reports attempts 2: the call before the hold must reach the resumed call's record, the run's attempts, the ramp as retry pressure, and a turn lost to a worker death after the hold, each once.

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
                    WorkerFailure(
                        kind="worker",
                        call="classify",
                        failure="death",
                        error=CRASHED,
                        run=3,
                    )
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
        [Hold(reset_at=2000, budget="example-budget")],
        waits,
    )


def test_a_window_of_four_runs_four_calls_at_once_within_a_session_and_keeps_the_records_in_request_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One session of twelve turns under a classify window of four must put four calls in flight at once, every record in request order though each answer takes a random time, and the sequential run's counts, the control, whose peak is one.

    A window that waited for each record before the next request would leave the tail session
    at one call at a time, and one that wrote records as they came would break the resume, which
    reads turns in order. The text views alone, since the third view's state names the images
    and not the reply, so the stand-in answers it at once and it would overlap nothing.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    # Thirteen human turns, the first with no reply before it, so twelve are audited.
    log = long_session(13, tmp_path)
    expected = [f"0b0b{2 * index + 1:04x}" for index in range(1, 13)]

    windowed = audit(
        replace(
            options(tmp_path / "four", paths=(log,), views="text"),
            classify_window=4,
            render_window=4,
        )
    )
    four = peaks(counts_folder)
    (counts_folder / "peak").unlink()
    sequential = audit(options(tmp_path / "one", paths=(log,), views="text"))
    one = peaks(counts_folder)

    wall = {"run": {"seconds", "calls_per_minute", "classify_window", "render_window"}}
    assert [record.uuid[:8] for record in records_of(tmp_path / "four")] == expected
    assert records_text(tmp_path / "four") == records_text(tmp_path / "one")
    assert (max(four), max(one)) == (4, 1)
    assert windowed.model_dump(exclude=wall) == sequential.model_dump(exclude=wall)
    assert (windowed.run.classify_window, windowed.run.render_window) == (4, 4)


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
            ECHO,
            [],
            groups,
            Echoed,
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


def test_a_crash_mid_window_in_the_audit_records_every_turn_once_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A classify worker that dies on one request while another is in flight, which the stand-in waits for before it crashes and counts, must leave every turn recorded exactly once, in order, after the resume, with no turn lost."""

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    out = tmp_path / "out"
    log = long_session(6, tmp_path, asked={3: "[crash x1]"})

    counts = audit(
        replace(options(out, paths=(log,)), classify_window=4, render_window=4)
    )

    in_flight = [
        int(line) for line in (counts_folder / "crash-in-flight").read_text().split()
    ]
    assert [record.uuid[:8] for record in records_of(out)] == [
        f"0b0b{2 * index + 1:04x}" for index in range(1, 6)
    ]
    assert (counts.turns, counts.run.failed) == (5, [])
    assert len(in_flight) == 1
    assert in_flight[0] >= 2


def test_a_hold_on_one_call_of_a_window_pauses_once_resends_it_and_moves_the_ramp_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Retry-After past the cap on one call of a window of four must pause the run once, charge no attempt, resend the held call after the pause, keep the other calls' answers, record every turn, and leave the ramp to rise as without pressure.

    The hold is the route's budget, not the session's load, so it halves nothing; a spent 429 does.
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
            render_window=4,
        )
    )

    assert [record.uuid[:8] for record in records_of(out)] == [
        "0a0a0003",
        "0a0a0005",
        "0a0a0007",
        "0a0a0009",
    ]
    assert (counts.run.calls, counts.run.attempts, counts.run.parallel_end) == (
        12,
        12,
        3,
    )
    assert (counts.run.holds, counts.run.failed) == (
        [Hold(reset_at=2000, budget="example-budget")],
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

    counts = audit(
        replace(
            options(out, paths=(log,), views="text", clock=clock),
            classify_window=4,
            render_window=4,
        )
    )

    assert [record.uuid[:8] for record in records_of(out)] == [
        "0a0a0003",
        "0a0a0005",
        "0a0a0007",
        "0a0a0009",
    ]
    assert (counts.run.calls, counts.run.attempts, counts.run.failed) == (8, 8, [])
    assert counts.run.holds == [Hold(reset_at=2000, budget="example-budget")]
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
                views="find",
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
        9,
        9,
        [],
    )
    assert [hold.budget for hold in counts.run.holds] == ["example-budget"]
    if clock is None:
        assert elapsed >= 2.0
    else:
        assert (counts.run.holds, clock.waits) == (
            [Hold(reset_at=2, budget="example-budget")],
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
            options(out, paths=(log,), views="find", clock=Clock() if real else clock),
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
    assert [hold.budget for hold in counts.run.holds] == ["example-budget"]
    if real:
        assert elapsed >= 3.0
    else:
        assert (counts.run.holds, clock.waits) == (
            [Hold(reset_at=3, budget="example-budget")],
            [3.0],
        )


@pytest.mark.parametrize(
    "worker_too",
    [False, True],
    ids=[
        "reaching this process alone",
        "reaching the worker too, as a terminal's does",
    ],
)
def test_an_interrupt_during_a_pause_keeps_the_turns_answered_behind_the_held_one(
    worker_too: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An interrupt during a budget pause must write every turn answered behind the held one, so the rerun asks the held turn alone.

    Four turns under a window of four, the first held and the other three answered before the
    pause: the interrupt as the pause begins ends the run with those three recorded, in group
    order past the open one, and the rerun makes one call. A terminal delivers Ctrl-C to the whole
    process group, so the worker dies with it, and the run, leaving the worker loop on that death,
    must hand the three on all the same. A run that handed on nothing past the open group, or
    nothing on the death, lost all three, and the rerun paid for them again.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    monkeypatch.setenv("STAND_IN_NOW", "0")
    out = tmp_path / "out"
    log = long_session(5, tmp_path, marker="", asked={2: "[hold 2000 x1]"})
    clock = InterruptingClock(counts_folder / "pid" if worker_too else None)
    run = replace(
        options(out, paths=(log,), views="find", clock=clock), classify_window=4
    )

    with pytest.raises(KeyboardInterrupt):
        audit(run)
    interrupted = [record.uuid[:8] for record in records_of(out)]
    died = "classify.mts died" in capsys.readouterr().err
    counts = audit(replace(run, clock=StillClock().clock()))

    assert (interrupted, clock.waits, died) == (
        ["0b0b0005", "0b0b0007", "0b0b0009"],
        [2000.0],
        worker_too,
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
    """A hold on a request of the last, partial window must still be resent after the pause and every group handed on: three single requests under a window of four, the first held, give the hold and then all three answered.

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

    handed = list(
        resumed(
            WORKERS.classify,
            ["--model", "m", "--window", "4", *RETRY.args()],
            groups,
            Classification,
            RETRY,
            clock.clock(),
            threading.Event(),
            Pacing(4, RunHold()),
        )
    )

    assert [type(outcome).__name__ for outcome in handed] == [
        "Held",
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


def test_a_turn_lost_after_a_spent_call_lists_that_failure_beside_the_refusal(
    tmp_path: Path,
) -> None:
    """A turn whose find call spent its retries and whose second view the worker then refused is lost with both failures listed, the spent call's attempts counted, and the rate limit heard.

    A run that kept the refusal alone would hide the 429, and one that counted the spent call as
    answered would overstate the calls. The reply's marker reaches the next turn too, whose find
    call is refused outright.
    """

    out = tmp_path / "out"
    log = tmp_path / "one.jsonl"
    log.write_bytes(
        ONE.replace(b'"Thanks.', b'"Thanks. [429]').replace(
            b'"a.txt, b.txt."', b'"a.txt, b.txt. [fail]"'
        )
    )

    counts = audit(replace(options(out, paths=(log,)), parallel=2, parallel_cap=4))

    assert [record.uuid[:8] for record in records_of(out)] == ["0a0a0003", "0a0a0009"]
    assert counts.run.failed == [
        FailedTurn(
            **lost(SESSION_ONE, log, 2, "0a0a0005-0000-4000-8000-000000000000", 3),
            failures=[
                RouteFailure(
                    kind="route",
                    call="find",
                    status=429,
                    error="POST /v1/decisions: 429 status code (no body)",
                ),
                WorkerFailure(
                    kind="worker",
                    call="classify",
                    failure="refusal",
                    error=REFUSED,
                    run=1,
                ),
            ],
        ),
        FailedTurn(
            **lost(SESSION_ONE, log, 3, "0a0a0007-0000-4000-8000-000000000000", 0),
            failures=[
                WorkerFailure(
                    kind="worker",
                    call="classify",
                    failure="refusal",
                    error=REFUSED,
                    run=1,
                )
            ],
        ),
    ]
    assert (counts.run.calls, counts.run.attempts, counts.run.parallel_end) == (6, 9, 1)


def test_the_calls_a_worker_answered_before_it_died_are_counted_and_the_turn_comes_again_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker that dies between a turn's calls has answered paid calls no record will hold: they count in the run's calls and attempts, and the turn is asked again from its first call.

    The marker sits in the first turn's reply, so the find call dies on the first run and the second
    view on the next, each answered call before a death a route call the run would otherwise
    count short.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    out = tmp_path / "out"
    log = marked("[crash x1]", tmp_path, after=b"Here is the folder, file by file.")
    clock = FakeClock()

    counts = audit(options(out, paths=(log,), clock=clock))

    assert clock.waits == [1.0, 2.0]
    assert (len(records_of(out)), counts.run.failed) == (4, [])
    assert (counts.run.calls, counts.run.attempts) == (13, 13)


@pytest.mark.parametrize(
    ("marker", "waits", "recorded", "lost_on_run"),
    [
        ("[timeout x1]", [1.0], ["0a0a0003", "0a0a0005", "0a0a0007", "0a0a0009"], None),
        ("[timeout]", [1.0, 2.0], ["0a0a0005", "0a0a0007", "0a0a0009"], 3),
    ],
    ids=["times out once, then renders", "times out on every run"],
)
def test_a_reply_whose_screenshot_times_out_is_rendered_again_and_lost_only_past_the_retries(
    marker: str,
    waits: list[float],
    recorded: list[str],
    lost_on_run: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A reply whose screenshot times out is asked again after the doubling wait, recorded whole once it renders, and lost on the run past --retries with the other turns standing.

    The incident: one 30 s screenshot timeout ended the calibration run, the pre-parallel audit from
    its pinned worktree. The landed code read that line as a refusal and lost the reply at once,
    though it rendered on the next try.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    out = tmp_path / "out"
    log = marked(marker, tmp_path, after=b"Here is the folder, file by file.")
    reply = f"Here is the folder, file by file. {marker}\n\n- a.txt\n- b.txt"
    text_hash = sha256(reply.encode("utf-8")).hexdigest()
    timed_out = (
        f"render.mts exited 1: reply {text_hash}: "
        "page.screenshot: Timeout 30000ms exceeded."
    )
    clock = FakeClock()

    counts = audit(options(out, paths=(log,), clock=clock))

    records = records_of(out)
    rendered = [
        record.third_view.rendered.text_hash
        for record in records
        if record.uuid[:8] == "0a0a0003" and record.third_view is not None
    ]
    kept = [text_hash]
    failed = []
    if lost_on_run is not None:
        kept = []
        failed = [
            FailedTurn(
                **lost(SESSION_ONE, log, 1, "0a0a0003-0000-4000-8000-000000000000", 0),
                failures=[
                    WorkerFailure(
                        kind="worker",
                        call="render",
                        failure="timeout",
                        error=timed_out,
                        run=lost_on_run,
                    )
                ],
            )
        ]
    notices = [
        line for line in capsys.readouterr().err.splitlines() if "timed out" in line
    ]

    assert clock.waits == waits
    assert [record.uuid[:8] for record in records] == recorded
    assert rendered == kept
    assert counts.run.failed == failed
    assert notices == [
        f"render.mts timed out ({timed_out}), run {run} in {wait:.1f} s"
        for run, wait in enumerate(waits, 2)
    ]


def test_a_worker_that_fails_outside_any_request_ends_the_run(tmp_path: Path) -> None:
    """A render worker that cannot make its --out folder fails before any reply, which no rerun on the next turn mends: the run ends on it, with no turn marked lost and no counts.json written.

    A run that read it as a refusal of each turn would finish clean with nothing rendered.
    """

    out = tmp_path / "out"
    out.mkdir()
    (out / "renders").write_text("not a folder", encoding="utf-8")

    with pytest.raises(WorkerError, match=re.escape("cannot write under --out")):
        audit(options(out))

    assert (records_text(out), (out / "counts.json").exists()) == ("", False)


@pytest.mark.parametrize(
    ("second_log", "turns", "positives", "kept", "folders"),
    [
        (ONE, 4, 1, [ONE], 1),
        (DIVERGENT, 5, 2, [ONE, DIVERGENT], 2),
    ],
    ids=["identical copies", "divergent copies"],
)
def test_two_copies_of_one_log_in_flight_at_once_audit_each_turn_once(
    second_log: bytes,
    turns: int,
    positives: int,
    kept: list[bytes],
    folders: int,
    tmp_path: Path,
) -> None:
    """A second copy of a session reached while the first is in flight must audit none of the turns the first holds, and divergent copies in flight together must each render in a folder of their own and each be kept.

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
    assert copies(out) == sorted(copy_name(content) for content in kept)
    assert [name[:36] for name in renders(out)] == [SESSION_ONE] * folders


def classification(**fields: object) -> Classification:
    """One stand-in classification as the real contract takes it: answered under the given fields, or spent when they say so."""

    answered = {
        "requested_model": "m",
        "model": "m-1",
        "backend": "decisions",
        "calibrated": True,
        "input_tokens": 10,
        "output_tokens": 11,
        "attempts": 1,
        "failure": None,
        "hold": None,
        "answers": {
            name: {"type": "predicate", "probability": 0.1, "confidence": None}
            for name in ["pushback", *LEAVES, RESTATED]
        },
    }

    return Classification.model_validate({**answered, **fields})


def test_a_partial_run_keeps_each_view_at_its_place_when_the_turn_is_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that held the find call, spent the second view on a 429 and was then refused on the third must list the 429 against the second view, not the find, whose place the hold left empty.

    The turn's three requests go through resumed with the stand-in: the held record puts the find
    back, the spent record lands at the second view's place, and the refusal on line 3 loses the
    group with its partial laid by place. A partial read as a prefix would lay the spent record at
    the find's place.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    monkeypatch.setenv("STAND_IN_NOW", "0")
    question = PredicateQuestion(type="predicate", name="pushback", instructions="x")
    state = {"reply": "x [hold 2000 x1] [429 x1] [fail]"}
    group = [ClassifyRequest(state=state, questions=[question]) for _view in range(3)]
    unit = Unit(turn=a_turn(1, ["x"]), reply="x", turns_back=0)
    clock = StillClock()

    handed = list(
        resumed(
            WORKERS.classify,
            ["--model", "m", "--window", "4", *RETRY.args()],
            [group],
            Classification,
            RETRY,
            clock.clock(),
            threading.Event(),
            Pacing(4, RunHold()),
        )
    )

    held, death = handed
    assert isinstance(held, Held)
    assert isinstance(death, Death)
    assert (held.hold, held.left) == (
        Hold(reset_at=2000, budget="example-budget"),
        2000.0,
    )
    assert [record is not None for record in death.answered] == [False, True, False]
    assert (death.runs, death.earlier, death.carried, clock.waits) == (1, [], 0, [])
    turn = lost_turn(
        unit,
        "classify",
        [*death.earlier, death.answered],
        death.runs,
        death.error,
        ["find", "second_view", "third_view"],
        death.carried,
    )
    assert turn == Audited(
        result=FailedTurn(
            session_id="s",
            path="s.jsonl",
            turn_index=1,
            uuid="u1",
            attempts=3,
            failures=[
                RouteFailure(
                    kind="route",
                    call="second_view",
                    status=429,
                    error="POST /v1/decisions: 429 status code (no body)",
                ),
                WorkerFailure(
                    kind="worker",
                    call="classify",
                    failure="refusal",
                    error=REFUSED,
                    run=1,
                ),
            ],
        ),
        calls=0,
        attempts=3,
        pressure="rate_limited",
    )


@pytest.mark.parametrize(
    ("markers", "waits", "recorded", "failed"),
    [
        ([("[crash x2]", b'"Thanks.')], [1.0, 2.0], 4, 0),
        ([("[crash]", b'"Thanks.')], [1.0, 2.0], 3, 1),
        (
            [("[crash x2]", b'"Thanks.'), ("[crash x1]", b'"Try again.')],
            [1.0, 2.0, 1.0],
            4,
            0,
        ),
    ],
    ids=[
        "dies twice, then answers",
        "dies on every run",
        "dies twice on one turn, once on the next, and answers both",
    ],
)
def test_a_worker_that_dies_runs_again_after_a_doubling_wait_and_then_loses_the_turn(
    markers: list[tuple[str, bytes]],
    waits: list[float],
    recorded: int,
    failed: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that dies is run again from the turn it died on, after a wait that doubles from --backoff, and past --retries runs in a row on one turn that turn is lost and the next one audited.

    A fixed wait, a wait that did not double, a run that started over from the session's first
    turn, a death that ended the session, or a turn's deaths charged to the next turn's budget
    would drift silently. The clock is the test's, so nothing sleeps.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    out = tmp_path / "out"
    log = ONE
    for marker, after in markers:
        log = log.replace(after, after + b" " + marker.encode())
    path = tmp_path / "one.jsonl"
    path.write_bytes(log)
    clock = FakeClock()

    counts = audit(options(out, paths=(path,), clock=clock))

    assert clock.waits == waits
    assert len(records_of(out)) == recorded
    assert [turn.attempts for turn in counts.run.failed] == [0] * failed
    assert [turn.failures for turn in counts.run.failed] == [
        [
            WorkerFailure(
                kind="worker",
                call="classify",
                failure="death",
                error=CRASHED,
                run=3,
            )
        ]
    ] * failed


@pytest.mark.parametrize(
    ("window", "run"), [(4, 3), (1, 1)], ids=["under a window of four", "one at a time"]
)
def test_the_run_a_refusal_is_charged_to_counts_every_run_that_sent_the_group(
    window: int, run: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WorkerFailure.run counts the worker runs that sent the lost group, the one that lost it included.

    A turn refused on the run after two deaths of the turn before it reads run 3 under a window
    of four, which sent it on every run, and run 1 one at a time, where it first went out on the
    run that refused it.

    One meaning under either window, pinned here, since a count of the runs the group was answered
    or lost on alone would read 1 under both and hide the sends a window spends.
    """

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    out = tmp_path / "out"
    log = tmp_path / "one.jsonl"
    log.write_bytes(
        ONE.replace(b'"Thanks.', b'"Thanks. [crash x2]').replace(
            b'"Try again.', b'"Try again. [fail]'
        )
    )
    clock = FakeClock()

    counts = audit(
        replace(
            options(out, paths=(log,), views="find", clock=clock),
            classify_window=window,
        )
    )

    assert [record.uuid[:8] for record in records_of(out)] == [
        "0a0a0003",
        "0a0a0005",
        "0a0a0009",
    ]
    assert clock.waits == [1.0, 2.0]
    assert [turn.failures for turn in counts.run.failed] == [
        [
            WorkerFailure(
                kind="worker",
                call="classify",
                failure="refusal",
                error=REFUSED,
                run=run,
            )
        ]
    ]


def test_a_spent_classification_fails_the_turn_with_every_failure_listed_and_the_rate_limit_heard() -> (
    None
):
    """A spent record of the real contract, model None, tokens None, answers empty, must never reach the record's Call, whose model is a string.

    The turn fails with every failed call listed, its answered calls and every attempt counted,
    and a 429 anywhere in the turn heard as a rate limit. A path that built the record first would
    raise on the spent call, and one that read the first failure alone would miss the rate limit
    behind a 500.
    """

    unit = Unit(
        turn=a_turn(1, ["x"]),
        reply="x",
        turns_back=0,
    )
    spent = {"model": None, "input_tokens": None, "output_tokens": None, "answers": {}}
    calls = {
        "find": classification(
            **spent,
            attempts=3,
            failure={
                "kind": "status",
                "status": 500,
                "message": "POST /v1/decisions: 500",
            },
        ),
        "second_view": classification(attempts=2),
        "third_view": classification(
            **spent,
            attempts=6,
            failure={
                "kind": "status",
                "status": 429,
                "message": "POST /v1/decisions: 429",
            },
        ),
    }

    views = list(calls)
    turn = turn_of(
        unit, None, Answered(0, list(calls.values())), views, options(Path("unused"))
    )

    assert turn == Audited(
        result=FailedTurn(
            session_id="s",
            path="s.jsonl",
            turn_index=1,
            uuid="u1",
            attempts=11,
            failures=[
                RouteFailure(
                    kind="route",
                    call="find",
                    status=500,
                    error="POST /v1/decisions: 500",
                ),
                RouteFailure(
                    kind="route",
                    call="third_view",
                    status=429,
                    error="POST /v1/decisions: 429",
                ),
            ],
        ),
        calls=1,
        attempts=11,
        pressure="rate_limited",
    )


class Echoed(BaseModel):
    """What the echo worker writes back per request line."""

    line: int
    request: dict[str, object]


class Line(RootModel[dict[str, object]]):
    """One request line of the echo worker, written as given."""


def a_session(name: str) -> Session:
    """A session with nothing in it but its name, for the flight alone."""

    return Session(id=name, path=Path(f"{name}.jsonl"), turns=[], units=[])


def test_a_turn_answered_whole_but_failed_keeps_the_earlier_runs_failures_and_cost() -> (
    None
):
    """A turn whose last run answered every call but with one spent, after an earlier run spent another and died, is lost with both failures listed and every attempt of every run counted.

    The refusal path keeps the earlier runs. This path, the group answered whole, would otherwise
    read the last run alone: three attempts and the 503, the 429 and its two attempts gone while
    the run's totals held them.
    """

    unit = Unit(turn=a_turn(1, ["x"]), reply="x", turns_back=0)
    spent = {"model": None, "input_tokens": None, "output_tokens": None, "answers": {}}
    earlier = classification(
        **spent,
        attempts=2,
        failure={"kind": "status", "status": 429, "message": "POST /v1/decisions: 429"},
    )
    final = [
        classification(),
        classification(
            **spent,
            attempts=2,
            failure={
                "kind": "status",
                "status": 503,
                "message": "POST /v1/decisions: 503",
            },
        ),
        classification(),
    ]
    views = ["find", "second_view", "third_view"]

    turn = turn_of(
        unit, None, Answered(0, final, [[earlier]]), views, options(Path("unused"))
    )

    assert turn == Audited(
        result=FailedTurn(
            session_id="s",
            path="s.jsonl",
            turn_index=1,
            uuid="u1",
            attempts=6,
            failures=[
                RouteFailure(
                    kind="route",
                    call="find",
                    status=429,
                    error="POST /v1/decisions: 429",
                ),
                RouteFailure(
                    kind="route",
                    call="second_view",
                    status=503,
                    error="POST /v1/decisions: 503",
                ),
            ],
        ),
        calls=2,
        attempts=6,
        pressure="rate_limited",
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"parallel": 5},
        {"parallel_peak": 4},
        {"parallel_end": 0},
        {"classify_window": 0},
        {"render_window": 0},
        {"calls": -1},
        {"attempts": -1},
        {"seconds": -1.0},
    ],
    ids=[
        "a start past the cap",
        "a peak past the cap",
        "an end below one",
        "a classify window of nothing",
        "a render window of nothing",
        "calls below zero",
        "attempts below zero",
        "seconds below zero",
    ],
)
def test_the_run_record_refuses_numbers_outside_its_bounds(
    changes: dict[str, object],
) -> None:
    """counts.json's run must refuse what no run can produce, as the lost turn's record already does, so a writer's slip never lands as a plausible number. Each case breaks one bound of the expected run, whose cap is three."""

    with pytest.raises(ValidationError):
        Run.model_validate({**EXPECTED_RUN.model_dump(), **changes})


def test_a_turn_lost_after_a_restart_keeps_the_failures_and_cost_of_the_earlier_runs() -> (
    None
):
    """A worker that spent a call, died, and on its next run refused the turn's first request loses the turn with the spent call's failure listed and its attempts counted, once, beside the refusal.

    A lost turn that read the last run alone would drop the 429 and cost nothing, while the run's
    totals had already counted them.
    """

    unit = Unit(turn=a_turn(1, ["x"]), reply="x", turns_back=0)
    spent = classification(
        model=None,
        input_tokens=None,
        output_tokens=None,
        answers={},
        attempts=2,
        failure={"kind": "status", "status": 429, "message": "POST /v1/decisions: 429"},
    )
    refusal = WorkerError(
        Path("classify.mts"),
        1,
        '{"error": "line 1: refused", "path": "-", "kind": "refused", "line": 1}',
    )

    turn = lost_turn(
        unit,
        "classify",
        [[spent], []],
        2,
        refusal,
        ["find", "second_view", "third_view"],
        0,
    )

    assert turn == Audited(
        result=FailedTurn(
            session_id="s",
            path="s.jsonl",
            turn_index=1,
            uuid="u1",
            attempts=2,
            failures=[
                RouteFailure(
                    kind="route",
                    call="find",
                    status=429,
                    error="POST /v1/decisions: 429",
                ),
                WorkerFailure(
                    kind="worker",
                    call="classify",
                    failure="refusal",
                    error="classify.mts exited 1: line 1: refused",
                    run=2,
                ),
            ],
        ),
        calls=0,
        attempts=2,
        pressure="rate_limited",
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
            ECHO, [], groups, Echoed, RETRY, clock.clock(), threading.Event(), Pacing()
        )
        if isinstance(outcome, Death)
    ]

    # Each run's partial stands by place: the first request answered, the second, which quit the worker, unanswered.
    partial = [Echoed(line=1, request={"name": "a"}), None]
    assert [
        (death.index, death.runs, death.answered, death.earlier) for death in handed
    ] == [(0, 3, partial, [partial, partial])]
    assert clock.waits == [1.0, 2.0]


def test_the_flight_runs_sessions_at_once_up_to_the_target() -> None:
    """Two sessions under a target of two must run at the same time, which the recorded peak alone cannot prove: each session's work waits at a barrier for the other, and gives up after five seconds."""

    together = threading.Barrier(2, timeout=5)

    def work(session: Session, stop: threading.Event) -> Iterator[str]:
        together.wait()
        if not stop.is_set():
            yield session.id

    ramp = Ramp(target=2, cap=2)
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
    """The user's interrupt, wherever it lands, must end the run on KeyboardInterrupt only after every outcome already answered reached the consumer, and must start nothing new.

    One session's work interrupts the process after its second outcome and waits for the stop
    before its third, which still reaches the consumer. The second session, parked behind a target
    of one, never starts.
    """

    outcomes: list[str] = []

    def work(session: Session, stop: threading.Event) -> Iterator[str]:
        yield f"{session.id}1"
        yield f"{session.id}2"
        os.kill(os.getpid(), signal.SIGINT)
        stop.wait(5)
        yield f"{session.id}3"

    with pytest.raises(KeyboardInterrupt):
        for _session, outcome in in_flight(
            iter([a_session("a"), a_session("b")]),
            work,
            lambda _outcome: "none",
            Ramp(target=1, cap=2),
            threading.Event(),
        ):
            if isinstance(outcome, str):
                outcomes.append(outcome)

    assert outcomes == ["a1", "a2", "a3"]
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_an_interrupt_keeps_the_answers_already_received_in_the_window() -> None:
    """A stop set while a window's answers sit received but not yet handed on must lose none of them: the session's work asks for nothing more and hands on every group answered, so a resume pays for none of them again.

    Under a window of four the echo worker answers four single groups at once. The work sets the
    stop on its first outcome, as an interrupt would, and the three behind it still reach the
    queue before the mark that the work is over. A thread that left the work on the stop abandoned
    them.
    """

    events: Queue[Event[object, object]] = Queue()
    stop = threading.Event()
    groups = [[Line({"name": name})] for name in ["a", "b", "c", "d"]]

    def work(_session: Session, stop: threading.Event) -> Iterator[object]:
        for outcome in resumed(
            ECHO, [], groups, Echoed, RETRY, FakeClock().clock(), stop, Pacing(window=4)
        ):
            stop.set()
            yield outcome

    worked(a_session("a"), work, events, stop)

    handed = [events.get_nowait() for _ in range(events.qsize())]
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
        Ramp(target=2, cap=2),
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
        ECHO, [], groups, Echoed, RETRY, FakeClock().clock(), stop, Pacing()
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


def test_the_retry_flags_reach_the_worker_as_plain_decimals() -> None:
    """The worker's grammar takes plain decimals: a small backoff that Python would print in exponent form must go through with every digit of its shortest spelling and no rounding, and the doubling must stop before a float overflows."""

    retry = Retry(retries=5, backoff=0.00001, cap=60.0, uniform=max)

    assert retry.args() == [
        "--retries",
        "5",
        "--backoff",
        "0.00001",
        "--backoff-cap",
        "60.0",
    ]
    assert Retry(backoff=1.23456789).args()[3] == "1.23456789"
    assert retry.wait(2000) == 60.0


@pytest.mark.parametrize(
    ("parallel", "cap"), [(0, 4), (5, 4)], ids=["below one", "above the cap"]
)
def test_a_ramp_outside_one_to_its_cap_is_refused_where_it_is_built(
    parallel: int, cap: int
) -> None:
    """The command line refuses a parallel outside one to its cap, and so must the ramp and the options themselves, or a caller past the command line would start more sessions than the pool has threads for."""

    with pytest.raises(ValueError, match="runs from 1 to"):
        Ramp(target=parallel, cap=cap)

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


def test_the_ramp_raises_per_clean_session_holds_on_a_retry_and_halves_on_a_rate_limit() -> (
    None
):
    """The sessions in flight must grow while the route answers first time, stand still at the end of a session that needed a retry while a clean one beside it still raises, and halve when it rate-limits, never past the cap or below one.

    A ramp that grew under pressure, charged one session's retry to another, or never shrank,
    would drift silently into the route's limit.
    """

    ramp = Ramp(target=4, cap=6)
    said = [
        ramp.pressed_by("d", "retried"),
        ramp.pressed_by("e", "retried"),
        ramp.session_ended("f"),
        ramp.session_ended("d"),
        ramp.session_ended("e"),
        ramp.session_ended("a"),
        ramp.session_ended("b"),
        ramp.pressed_by("g", "rate_limited"),
        ramp.pressed_by("g", "rate_limited"),
        ramp.pressed_by("h", "rate_limited"),
        ramp.session_ended("g"),
        ramp.session_ended("h"),
        ramp.session_ended("i"),
    ]

    assert said == [
        None,
        None,
        "parallel 5: raised, a session ended with no retry",
        None,
        None,
        "parallel 6: raised, a session ended with no retry",
        None,
        "parallel 3: halved, a call failed on a rate limit",
        "parallel 1: halved, a call failed on a rate limit",
        None,
        None,
        None,
        "parallel 2: raised, a session ended with no retry",
    ]
    assert (ramp.target, ramp.pressed) == (2, set())


def test_overlapping_paths_audit_each_turn_once(tmp_path: Path) -> None:
    """A folder and a log inside it name that log twice. A walk that read it twice would double the records and the calls silently."""

    out = tmp_path / "out"

    audit(options(out, paths=(LOGS, LOGS / "one.jsonl")))

    assert records_text(out) == EXPECTED_RECORDS


@pytest.mark.parametrize(
    ("views", "limit", "paths", "expected"),
    [
        (
            "both",
            None,
            (LOGS,),
            Plan(sessions=2, done=0, selected=2, turns=8, units=6, calls=18),
        ),
        (
            "both",
            1,
            (LOGS,),
            Plan(sessions=2, done=0, selected=1, turns=5, units=4, calls=12),
        ),
        (
            "text",
            None,
            (LOGS,),
            Plan(sessions=2, done=0, selected=2, turns=8, units=6, calls=12),
        ),
        (
            "both",
            None,
            (LOGS / "one.jsonl", LOGS),
            Plan(sessions=2, done=0, selected=2, turns=8, units=6, calls=18),
        ),
    ],
    ids=["both views", "the first session", "text views", "overlapping paths"],
)
def test_a_dry_run_counts_the_walk_and_calls_and_writes_nothing(
    views: Views,
    limit: int | None,
    paths: tuple[Path, ...],
    expected: Plan,
    tmp_path: Path,
) -> None:
    """A dry run that sent a call or created the out folder would drift silently: with every worker but sessions forbidden, it must count the walk alone."""

    out = tmp_path / "never-made"
    forbidden = Workers(classify=FORBIDDEN, render=FORBIDDEN)

    assert (
        plan(options(out, views=views, limit=limit, paths=paths, workers=forbidden))
        == expected
    )
    assert not out.exists()


def test_a_limited_run_then_a_rerun_resume_where_the_records_end(
    tmp_path: Path,
) -> None:
    """A rerun that audited a recorded session again, or skipped a pending one, would drift silently: the first session under --limit 1, then the rest, is the whole file once."""

    out = tmp_path / "out"

    audit(options(out, limit=1))

    assert records_text(out) == "".join(EXPECTED_LINES[:4])
    assert plan(options(out)) == Plan(
        sessions=2, done=1, selected=1, turns=3, units=2, calls=6
    )

    audit(options(out))

    assert records_text(out) == EXPECTED_RECORDS


def test_a_rerun_finishes_a_session_recorded_in_part_and_copies_its_log(
    tmp_path: Path,
) -> None:
    """A run that failed inside a session leaves its first turns recorded and, when the copy failed too, no log under sessions/. A rerun that skipped the session, or copied only what it classified itself, would drift silently."""

    out = tmp_path / "out"
    out.mkdir()
    (out / "records.jsonl").write_text(EXPECTED_LINES[0], encoding="utf-8")

    audit(options(out))

    assert records_text(out) == EXPECTED_RECORDS
    assert (out / "sessions" / copy_name(ONE)).read_bytes() == ONE


def test_text_views_ask_two_calls_and_render_nothing(tmp_path: Path) -> None:
    """Under --views text the third call and the render must go, and nothing else may change. The render stand-in is forbidden, so a render would fail the run."""

    out = tmp_path / "out"

    counts = audit(
        options(
            out,
            views="text",
            workers=Workers(classify=WORKERS.classify, render=FORBIDDEN),
        )
    )

    expected = [
        AuditRecord.model_validate_json(line).model_copy(update={"third_view": None})
        for line in EXPECTED_LINES
    ]
    assert records_of(out) == expected
    assert counts.calls == 12


def test_find_views_ask_one_call_per_turn_render_nothing_and_resume_right(
    tmp_path: Path,
) -> None:
    """Under --views find each turn is one classify request, the find call alone: the records carry no second or third view, no render folder is made, the plan counts one call per unit, and a rerun finds nothing left.

    The render stand-in is forbidden, so a render would fail the run.
    """

    out = tmp_path / "out"
    workers = Workers(classify=WORKERS.classify, render=FORBIDDEN)

    planned = plan(options(out, views="find", workers=workers))
    counts = audit(options(out, views="find", workers=workers))
    rerun = plan(options(out, views="find", workers=workers))

    expected = [
        AuditRecord.model_validate_json(line).model_copy(
            update={"second_view": None, "third_view": None}
        )
        for line in EXPECTED_LINES
    ]
    assert records_of(out) == expected
    assert (planned.units, planned.calls, counts.calls, rerun.units) == (6, 6, 6, 0)
    assert not (out / "renders").exists()


def test_the_threshold_gates_the_positives_the_leaves_and_the_copy(
    tmp_path: Path,
) -> None:
    """A positive, a leaf hit, a recall hit, or a flagged copy under a threshold the overall answer never reaches would drift silently."""

    out = tmp_path / "out"

    counts = audit(options(out, threshold=0.95))

    expected = Counts.model_validate_json(EXPECTED_COUNTS)
    unreached = expected.model_copy(
        update={
            "positives": 0,
            "leaves": dict.fromkeys(expected.leaves, 0),
            "restated_rule": 0,
            "recall": Recall(known=5, seen=4, positive=0),
            "threshold": 0.95,
        }
    )
    assert counts == unreached
    assert [record.positive for record in records_of(out)] == [False] * 6
    assert not (out / "sessions").exists()


@pytest.mark.parametrize(
    ("written", "threshold", "tokenizer", "views", "reason"),
    [
        (
            "both",
            0.6,
            WORDS,
            "both",
            "under the threshold 0.5 and --views both, not words under 0.6",
        ),
        (
            "both",
            0.5,
            Tokenizer("other", WORDS.count),
            "both",
            "with the tokenizer words under the threshold 0.5 and --views both, not other",
        ),
        (
            "find",
            0.5,
            WORDS,
            "text",
            "and --views find, not words under 0.5 and --views text",
        ),
        (
            "text",
            0.5,
            WORDS,
            "find",
            "and --views text, not words under 0.5 and --views find",
        ),
    ],
    ids=["another threshold", "another tokenizer", "find then text", "text then find"],
)
def test_a_rerun_under_another_threshold_tokenizer_or_views_is_refused(
    written: Views,
    threshold: float,
    tokenizer: Tokenizer,
    views: Views,
    reason: str,
    tmp_path: Path,
) -> None:
    """A rerun under another threshold, tokenizer or --views is refused by name, a window is no such change.

    Records read under one threshold, counted with one tokenizer or asked one set of views, extended
    under another, would leave records.jsonl and counts.json disagreeing silently: find-only records
    read under text would plan as sessions done with nothing left, and the reverse. The records are
    the same whatever ran at once, so a window is no such change.
    """

    out = tmp_path / "out"
    audit(options(out, limit=1, views=written))

    with pytest.raises(ValueError, match=reason):
        audit(options(out, threshold=threshold, tokenizer=tokenizer, views=views))

    with pytest.raises(ValueError, match=reason):
        plan(options(out, threshold=threshold, tokenizer=tokenizer, views=views))

    assert plan(replace(options(out, views=written), classify_window=4)).done == 1


@pytest.mark.parametrize(
    ("listed", "first", "recorded"),
    [
        (False, Plan(sessions=1, done=0, selected=1, turns=5, units=4, calls=12), 4),
        (True, Plan(sessions=1, done=0, selected=1, turns=5, units=1, calls=3), 1),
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
    assert plan(run) == Plan(sessions=1, done=1, selected=0, turns=0, units=0, calls=0)


def refusing_copy(path: Path, session_id: str, out: Path) -> None:
    """A copy that fails as a full disk would, once the records are flushed."""

    raise OSError(f"copy of {path.name} for {session_id} under {out.name} refused")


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
    grown = b"".join(lines).replace(b'"Thanks."', b'"Thanks. [pushback]"')

    first.write_bytes(short)
    audit(options(out, paths=(first,)))

    assert copies(out) == [copy_name(short)]

    first.write_bytes(grown)
    monkeypatch.setattr("thirdviewbench.audit.run.ensure_copy", refusing_copy)
    with pytest.raises(OSError, match="refused"):
        audit(options(out, paths=(first,)))

    assert (len(records_of(out)), copies(out)) == (4, [copy_name(short)])

    monkeypatch.undo()
    second.write_bytes(grown)
    first.write_bytes(short)
    counts = audit(options(out, paths=(first, second)))

    assert (counts.positives, counts.uncovered) == (2, [])
    assert copies(out) == sorted([copy_name(short), copy_name(grown)])
    assert (out / "sessions" / copy_name(grown)).read_bytes() == grown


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
        sessions=2, done=1, selected=1, turns=3, units=2, calls=6
    )

    counts = audit(options(out, paths=paths))

    assert (counts.turns, counts.positives, counts.uncovered) == (6, 1, [])
    assert copies(out) == [copy_name(ONE)]
    assert (out / "counts.json").exists()


def test_a_positive_no_log_and_no_copy_holds_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A positive whose log is gone before its copy was made cannot be covered. Passing it silently would hide a missing raw file from the reader."""

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(ONE)
    audit(options(out, paths=(log,)))
    (out / "sessions" / copy_name(ONE)).unlink()
    log.unlink()

    counts = audit(options(out, paths=(LOGS / "two.jsonl",)))

    assert counts.uncovered == ["0a0a0003-0000-4000-8000-000000000000"]
    assert (
        "1 positive turn(s) with no saved copy: 0a0a0003-0000-4000-8000-000000000000"
        in capsys.readouterr().err
    )
    assert copies(out) == []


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
        sessions=1, done=0, selected=1, turns=6, units=5, calls=15
    )

    counts = audit(options(out, paths=(first, second)))

    assert (counts.turns, counts.positives) == (5, 2)
    assert copies(out) == sorted([copy_name(ONE), copy_name(DIVERGENT)])
    assert (out / "sessions" / copy_name(ONE)).read_bytes() == ONE
    assert (out / "sessions" / copy_name(DIVERGENT)).read_bytes() == DIVERGENT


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

    assert (len(records_of(out)), copies(out)) == (4, [copy_name(cut)])

    counts = audit(options(out, paths=(LOGS / "two.jsonl",)))

    assert (counts.turns, counts.uncovered) == (6, [])


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (
            (LOGS,),
            [
                Log(LOGS / "one.jsonl", 1, "one.jsonl"),
                Log(LOGS / "two.jsonl", 1, "two.jsonl"),
            ],
        ),
        ((AGENT_LOG,), [Log(AGENT_LOG, 1, "agent-0a0a0a0a.jsonl")]),
        (
            (LOGS, AGENT_LOG),
            [
                Log(LOGS / "one.jsonl", 1, "one.jsonl"),
                Log(LOGS / "two.jsonl", 1, "two.jsonl"),
                Log(AGENT_LOG, 2, "agent-0a0a0a0a.jsonl"),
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
    place among those given.
    """

    assert list(session_files(paths)) == expected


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
        requests_files.append(Path(args[0]))
        return run(script, args, requests, record)

    monkeypatch.setattr(walk_module, "run_worker", counted)

    counts = plan(options(tmp_path / "out"))

    assert counts.sessions == 2
    assert [path.exists() for path in requests_files] == [False]


@pytest.mark.parametrize(
    ("content", "error"),
    [
        (None, "ENOENT: cannot read the log"),
        (
            ONE.replace(b'"Thanks."', b'"Thanks. \\ud800"'),
            f"turn 2 of session {SESSION_ONE}: the record carries an ill-formed string, a lone surrogate",
        ),
        (
            ONE.replace(SESSION_ONE.encode(), b"\\ud800"),
            "turn 0 of session \ufffd: the record carries an ill-formed string, a lone surrogate",
        ),
    ],
    ids=[
        "a log that is not there",
        "a log with a lone surrogate in a turn",
        "a log whose session id is a lone surrogate, which reaches the line's words",
    ],
)
def test_a_log_the_real_worker_refuses_is_listed_by_its_name_and_the_logs_beside_it_audited(
    content: bytes | None,
    error: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The real sessions worker's refusal names the log and its request, not the requests file the walk wrote and removed: the walk reads it as that log's own refusal, lists the log by its name with the worker's words, and audits the logs beside it whole.

    The incident: one such refusal ended a corpus audit, the error naming the log and no plan. The
    refused log sits between the two served, so a walk that stopped at it would lose the third. A
    session id spelt as a lone surrogate reaches the line's words, which counts.json must still
    take, and a dry run says the refusal too.
    """

    broken = tmp_path / "broken.jsonl"
    if content is not None:
        broken.write_bytes(content)
    out = tmp_path / "out"
    paths = (LOGS / "one.jsonl", broken, LOGS / "two.jsonl")
    refused = RefusedLog(path="broken.jsonl", under=2, error=error)

    counts = audit(options(out, paths=paths))

    written = Counts.model_validate_json((out / "counts.json").read_text("utf-8"))
    assert records_text(out) == EXPECTED_RECORDS
    assert (counts.run.refused, written.run.refused) == ([refused], [refused])

    capsys.readouterr()

    assert plan(options(out, paths=paths)) == Plan(
        sessions=2, done=2, selected=0, turns=0, units=0, calls=0
    )
    assert capsys.readouterr().err.splitlines() == [
        f"log broken.jsonl under path 2 refused: {error}"
    ]


@pytest.mark.parametrize(
    ("layout", "refused"),
    [
        (
            {"a.jsonl": ONE, "b/unreadable.jsonl": UNREADABLE, "c.jsonl": TWO},
            ["b/unreadable.jsonl"],
        ),
        ({"a.jsonl": UNREADABLE, "b.jsonl": ONE, "c.jsonl": TWO}, ["a.jsonl"]),
        ({"a.jsonl": ONE, "b.jsonl": TWO, "c.jsonl": UNREADABLE}, ["c.jsonl"]),
        (
            {
                "a.jsonl": ONE,
                "b.jsonl": UNREADABLE,
                "c.jsonl": UNREADABLE,
                "d.jsonl": TWO,
            },
            ["b.jsonl", "c.jsonl"],
        ),
    ],
    ids=["between the two served", "first", "last", "two in a row"],
)
def test_a_log_the_worker_refuses_is_listed_under_the_folder_walked_and_the_walk_goes_on(
    layout: dict[str, bytes],
    refused: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A log the sessions worker cannot read costs the run that log alone, wherever it sits: the logs beside it are audited whole, each refused one is listed by its path under the folder walked with the worker's words, and the run's line counts them.

    A walk that stopped at a refusal, started the next run over, or lost the log in hand at one
    would show in the records or the list.
    """

    logs = tmp_path / "logs"
    for name, content in layout.items():
        (logs / name).parent.mkdir(parents=True, exist_ok=True)
        (logs / name).write_bytes(content)
    out = tmp_path / "out"
    workers = replace(WORKERS, sessions=SESSIONS_STAND_IN)
    error = "the stand-in cannot read the log"

    counts = audit(options(out, paths=(logs,), workers=workers))

    said = capsys.readouterr().err.splitlines()
    assert (counts.sessions, counts.turns, counts.run.failed) == (2, 6, [])
    assert [record.uuid[:8] for record in records_of(out)] == [
        json.loads(line)["uuid"][:8] for line in EXPECTED_LINES
    ]
    assert counts.run.refused == [
        RefusedLog(path=name, under=1, error=error) for name in refused
    ]
    assert [line for line in said if line.startswith("log ")] == [
        f"log {name} under path 1 refused: {error}" for name in refused
    ]
    assert said[-1] == RUN_LINE.replace(
        "0 log(s) refused", f"{len(refused)} log(s) refused"
    )


@pytest.mark.parametrize(
    ("marker", "died"),
    [
        ("[dies x1]", DIED),
        ("[dies after 1 x1]", DIED),
        ("[cut x1]", "sessions.mts exited -9: stdout ended inside record 6"),
    ],
    ids=[
        "dies before the second log's first turn",
        "dies after it",
        "killed inside it, half a line written",
    ],
)
def test_a_sessions_worker_that_dies_runs_again_from_the_log_in_hand_after_a_doubling_wait(
    marker: str,
    died: str,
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
    assert notices == [f"sessions.mts died ({died}), run 2 in 1.0 s"]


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
        f"sessions.mts died ({DIED}), run {run} in {wait:.1f} s"
        for run, wait in enumerate([1.0, 2.0], 2)
    ]


@pytest.mark.parametrize(
    ("marker", "error", "recorded"),
    [
        (
            "[usage]",
            "sessions.mts exited 2: usage: the stand-in was asked for its usage",
            0,
        ),
        ("[own failure]", "the stand-in cannot read the requests", 4),
        ("[bad request]", "line 2 is not a request", 4),
    ],
    ids=[
        "a usage exit",
        "a failure line naming no request",
        "a failure line naming the requests file and a request",
    ],
)
def test_a_sessions_worker_failure_that_no_rerun_mends_ends_the_run(
    marker: str, error: str, recorded: int, tmp_path: Path
) -> None:
    """A usage exit, a failure line naming no request, and one naming the requests file in place of a log are the worker's own failures: the run ends on the error and leaves no counts.json.

    A walk that looked the requests file up among its logs would end on a KeyError instead. A
    failure line comes once the log in hand was written whole, so the session of that log is
    audited before the end, where a usage exit, with no line, leaves it for the rerun.
    """

    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "a.jsonl").write_bytes(ONE)
    (logs / "b.jsonl").write_bytes(b'{"stand-in": "' + marker.encode() + b'"}\n' + TWO)
    out = tmp_path / "out"
    workers = replace(WORKERS, sessions=SESSIONS_STAND_IN)

    with pytest.raises(WorkerError, match=re.escape(error)):
        audit(options(out, paths=(logs,), workers=workers))

    assert (len(records_of(out)), (out / "counts.json").exists()) == (recorded, False)


def test_a_session_that_fails_for_good_ends_the_walks_wait_with_the_run(
    tmp_path: Path,
) -> None:
    """A session's error that no rerun mends stops new starts, and must end a wait the walk is in too, or the run holds through every remaining wait of the walk's before the error is raised.

    The sessions worker dies on the third log on every run, so the walk is in its first wait when
    the first session fails on a usage exit. The wait ends by the event, not by its ten seconds,
    which a run that left the walk to time out would spend twice.
    """

    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "a.jsonl").write_bytes(FAILING.replace(b"[fail]", b"[usage]"))
    (logs / "b.jsonl").write_bytes(ONE)
    (logs / "c.jsonl").write_bytes(b'{"stand-in": "[dies]"}\n' + TWO)
    out = tmp_path / "out"
    freed: list[bool] = []

    def waited(_seconds: float, stop: threading.Event) -> None:
        freed.append(stop.wait(10))

    workers = replace(WORKERS, sessions=SESSIONS_STAND_IN)
    run = replace(
        options(out, paths=(logs,), workers=workers),
        parallel=3,
        clock=Clock(now=FakeClock().now, sleep=waited),
    )

    with pytest.raises(WorkerError, match=re.escape("classify.mts exited 2: usage")):
        audit(run)

    assert freed == [True]


def test_a_sessions_folder_that_cannot_be_listed_is_refused(tmp_path: Path) -> None:
    """A sessions/ the run cannot list would otherwise read as no saved copies and report every positive uncovered. A file where the folder should be is one such."""

    out = tmp_path / "out"
    out.mkdir()
    (out / "sessions").write_text("not a folder", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        audit(options(out))


def test_the_tokenizer_loads_before_the_first_paid_call(tmp_path: Path) -> None:
    """An encoding that loads on the first count, after the classifications, would lose them when the load fails. With every call forbidden, the load's own error must be the one raised, before any record."""

    out = tmp_path / "out"
    unloadable = Tokenizer("unloadable", no_encoding)

    with pytest.raises(RuntimeError, match="no encoding"):
        audit(
            options(
                out,
                tokenizer=unloadable,
                workers=Workers(classify=FORBIDDEN, render=FORBIDDEN),
            )
        )

    assert records_text(out) == ""


@pytest.mark.parametrize(
    ("index", "expected"),
    [(0, None), (1, ("x\n\ny", 0)), (3, ("x\n\ny", 2))],
    ids=["nothing before", "its own replies", "two turns back"],
)
def test_reply_before_walks_back_to_the_latest_turn_with_a_reply(
    index: int, expected: tuple[str, int] | None
) -> None:
    """A turn that follows an error alone has no reply of its own. A search that stopped at it would audit nothing for the reply the reader last saw."""

    turns = [a_turn(0, []), a_turn(1, ["x", "y"]), a_turn(2, []), a_turn(3, [])]

    assert reply_before(turns, index) == expected


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("session8\tturn_idx\n11111111\t1\n", "have no turn_uuid8 column"),
        (
            "session8\tturn_idx\tturn_uuid8\n\t1\t0a0a0003\n",
            ":2: a known pair needs session8",
        ),
        (
            "session8\tturn_idx\tturn_uuid8\n11111111\t\t\n",
            ":2: a known pair needs session8",
        ),
        (
            "session8\tturn_idx\tturn_uuid8\n11111111\n",
            ":2: a known pair needs session8",
        ),
        (
            "session8\tturn_idx\tturn_uuid8\n11111111\tone\t\n",
            ":2: turn_idx 'one' is not an integer",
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
        ["--out", str(ROOT / "src" / "audit-out")],
        ["--known", str(DATA / "missing.tsv")],
        ["--units", str(DATA / "missing.jsonl")],
        ["--parallel", "0"],
        ["--parallel-cap", "0"],
        ["--parallel", "4", "--parallel-cap", "2"],
        ["--classify-window", "0"],
        ["--render-window", "0"],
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
        "render window zero",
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
    argv = ["audit", str(LOGS), *flat, "--dry-run"]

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
    monkeypatch.setattr("thirdviewbench.cli.ROOT", tree)
    main = checkout.resolve()

    assert main_checkout() == main
    assert build_parser().parse_args(["audit", str(LOGS)]).out is None
    assert default_out() == main / "private" / "audit"
    assert output_folder(str(main / "work" / "audit")) == main / "work" / "audit"
    with pytest.raises(argparse.ArgumentTypeError, match="where git would track it"):
        output_folder(str(main / "src" / "audit-out"))

    subprocess.run(
        ["git", "worktree", "remove", "--force", str(tree)],
        cwd=checkout,
        check=True,
    )

    monkeypatch.setattr("thirdviewbench.cli.ROOT", tmp_path / "no-git")

    assert main_checkout() == tmp_path / "no-git"
    assert (
        output_folder(str(tmp_path / "no-git" / "out")) == tmp_path / "no-git" / "out"
    )


def test_the_command_line_takes_an_out_under_work_without_creating_it() -> None:
    """The layout keeps the audit's output inside the checkout under work/, which git ignores. A guard that refused every path under the root would refuse it, and the parse creates nothing."""

    out = ROOT / "work" / "audit-out"
    existed = out.exists()

    args = build_parser().parse_args(["audit", str(LOGS), "--out", str(out)])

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
        ("private", False),
        ("private", True),
        ("generated", False),
    ],
    ids=[
        "work/audit absent",
        "work/audit present",
        "work absent",
        "work present",
        "work with a slash",
        "private absent",
        "private present",
        "generated absent",
    ],
)
def test_out_under_an_ignored_folder_is_taken_before_and_after_the_folder_exists(
    checkout: Path,
    folder: str,
    present: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folder-only rule such as /work/ is, to git, no match for a bare name that does not exist yet. A guard that asked about the bare folder refused --out work until the first run had made it."""

    monkeypatch.setattr("thirdviewbench.cli.ROOT", checkout)
    if present:
        (checkout / folder).mkdir(parents=True)

    assert output_folder(f"{checkout}/{folder}") == (checkout / folder).resolve()


@pytest.mark.parametrize(
    ("folder", "present"),
    [
        ("data/public", False),
        ("data/public", True),
        ("data/public/", False),
        ("data/public/x", False),
        ("src/audit-out", False),
    ],
    ids=[
        "data/public absent",
        "data/public present",
        "data/public with a slash",
        "nested under data/public",
        "src",
    ],
)
def test_out_where_git_would_track_it_is_refused_naming_the_rule(
    checkout: Path,
    folder: str,
    present: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The re-include !/data/public/ is folder-only too, so asked about the bare absent name git calls data/public ignored. A guard that asked that way let the audit copy whole session logs into the tracked tier."""

    monkeypatch.setattr("thirdviewbench.cli.ROOT", checkout)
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
    monkeypatch.setattr("thirdviewbench.cli.ROOT", checkout)

    with pytest.raises(argparse.ArgumentTypeError, match="where git would track it"):
        output_folder(f"{checkout}/data/public/audit")


def test_out_at_a_file_is_refused_as_one_inside_the_repository_and_outside(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked with a trailing slash, git answers for a folder of the file's name, ignored under work/, and a file outside the repository met the outside return before any check.

    A folder asked for beneath a file would pass git too. Either way the run's own mkdir would
    fail later with less to say.
    """

    monkeypatch.setattr("thirdviewbench.cli.ROOT", checkout)
    notes = checkout / "work" / "notes.txt"
    notes.parent.mkdir()
    notes.write_text("kept\n", encoding="utf-8")

    with pytest.raises(argparse.ArgumentTypeError, match="is a file, not a folder"):
        output_folder(str(notes))

    with pytest.raises(
        argparse.ArgumentTypeError,
        match="is a file, so nothing can be made under it",
    ):
        output_folder(str(notes / "deeper" / "audit"))

    outside = tmp_path / "outside.txt"
    outside.write_text("", encoding="utf-8")
    with pytest.raises(argparse.ArgumentTypeError, match="is a file, not a folder"):
        output_folder(str(outside))


def test_out_is_refused_by_name_when_git_cannot_answer(checkout: Path) -> None:
    """A checkout whose git cannot answer at all, as with a broken config, exits 128 like a folder outside any checkout. Read as outside, the guard would let a tracked path through, so only git's own "not a git repository" reads as outside."""

    (checkout / ".git" / "config").write_text("[core\n", encoding="utf-8")

    with pytest.raises(argparse.ArgumentTypeError, match="git could not say"):
        output_folder(str(checkout / "work" / "audit"))


def test_the_reference_tokenizer_counts_a_special_token_spelling_as_text() -> None:
    """A reply that spells a special token makes tiktoken's encode raise, and read as a special token it would count as one.

    Read as text it is seven o200k_base tokens.
    """

    tokenizer = reference_tokenizer()

    assert tokenizer.name == "tiktoken o200k_base"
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
                str(ROOT / "tests" / "test_audit.py"),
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

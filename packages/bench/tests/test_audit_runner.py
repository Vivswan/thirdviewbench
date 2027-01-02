"""The audit's worker runner handing each record on arrival, beside the outcomes in group order, and a request the route failed leaving the answers behind it standing.

Pinned: with `pacing.arrived` set, each record reaches it the moment it is read, by its place and
before its group's turn among the outcomes, every record once; the outcomes handed on are those
of the same run without it, so the audit's own path, which sets none, is unchanged; and a request
the route refused with a status the policy does not retry is its turn's failed record, by the
status, with every answer completed behind it recorded and bought once.
"""

import io
import json
import threading
from collections import Counter
from collections.abc import Callable
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.audit import (
    ECHO,
    LOGS,
    ONE,
    RETRY,
    SESSION_ONE,
    Echoed,
    FakeClock,
    Line,
    lost,
    options,
    records_of,
)

from thirdviewbench.contracts.audit import FailedTurn, RouteFailure
from thirdviewbench.contracts.classify import Failure
from thirdviewbench.data.audit.call.retry import (
    Answered,
    Pacing,
    Place,
    resumed,
    worker_runner,
)
from thirdviewbench.data.audit.run import audit

# Two groups of two, which the echo worker answers in order under a window of four.
GROUPS = [
    [Line({"name": "a"}), Line({"name": "b"})],
    [Line({"name": "c"}), Line({"name": "d"})],
]

# The outcomes of one run over GROUPS: each group answered whole, nothing earlier.
EXPECTED = [
    Answered(
        0,
        [Echoed(line=1, request={"name": "a"}), Echoed(line=2, request={"name": "b"})],
        [],
    ),
    Answered(
        1,
        [Echoed(line=3, request={"name": "c"}), Echoed(line=4, request={"name": "d"})],
        [],
    ),
]

# The "Thanks." turn of session one, whose find request the route fails, and the words the stand-in fails it with.
THANKS_UUID = "0a0a0005-0000-4000-8000-000000000000"
THANKS_TURN = "Thanks. [404 x1] [after later-arrived]"
NOT_FOUND = "the route answered with an HTTP status"


def run(pacing: Pacing[Echoed], handed: Callable[[object], None]) -> None:
    """One run of the echo worker over GROUPS on a fake clock, each outcome given to `handed` as it comes."""

    for outcome in resumed(
        worker_runner(ECHO, [], Echoed),
        ECHO.name,
        GROUPS,
        RETRY,
        FakeClock().clock(),
        threading.Event(),
        pacing,
    ):
        handed(outcome)


def ledger(counts_folder: Path) -> list[str]:
    """Every classify request the stand-in read, as written, across the worker runs under `counts_folder`."""

    text = (counts_folder / "requests.jsonl").read_text(encoding="utf-8")

    return text.splitlines()


def test_each_record_reaches_the_arrival_hook_by_place_before_its_groups_turn() -> None:
    """A caller that keeps answers as they come must have each one before the runner waits on anything ahead of it: the hook sees the four records by place, each before its group's turn, and each group is handed on once both its records arrived."""

    arrivals: list[tuple[Place, int, int]] = []
    turns: list[int] = []

    def arrived(place: Place, record: Echoed) -> None:
        arrivals.append((place, record.line, len(turns)))

    run(Pacing(window=4, arrived=arrived), lambda _outcome: turns.append(len(arrivals)))

    assert (arrivals, turns) == (
        [((0, 0), 1, 0), ((0, 1), 2, 0), ((1, 0), 3, 1), ((1, 1), 4, 1)],
        [2, 4],
    )


def test_the_outcomes_with_the_hook_are_those_without_it() -> None:
    """The audit keeps answers by the outcomes and sets no hook, so the outcomes of a run with one must be those of the run without it, record for record."""

    with_hook: list[object] = []
    without: list[object] = []

    run(Pacing(window=4, arrived=lambda _place, _record: None), with_hook.append)
    run(Pacing(window=4), without.append)

    assert (with_hook, without) == (EXPECTED, EXPECTED)


def test_a_request_the_route_failed_leaves_the_answer_behind_it_bought_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A status the policy does not retry ended the worker, and the answer of a later request, completed behind it under a window of two, was never written and was bought again on the rerun.

    The "Thanks." turn's find request waits for the "Try again." turn's to arrive and answer, then
    fails on a 404: its turn is listed as failed by the status, the answer behind it is recorded,
    every request went to the route once, and the rerun buys the failed find alone.
    """

    # The normal run first, with no ledger folder, so the ledger below holds the marked runs alone.
    monkeypatch.delenv("STAND_IN_COUNTS", raising=False)
    normal = audit(options(tmp_path / "normal", paths=(LOGS / "one.jsonl",)))
    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    log = tmp_path / "one.jsonl"
    log.write_bytes(
        ONE.replace(b'"Thanks.', b'"Thanks. [404 x1] [after later-arrived]').replace(
            b'"Try again.', b'"Try again. [mark later-arrived]'
        )
    )
    out = tmp_path / "out"
    clock = FakeClock()

    stderr = io.StringIO()
    with redirect_stderr(stderr):
        counts = audit(
            replace(options(out, paths=(log,), clock=clock), classify_window=2)
        )
    bought = Counter(ledger(counts_folder))

    failed_lines = [
        line
        for line in stderr.getvalue().splitlines()
        if line.startswith("turn 2 of session")
    ]
    assert [record.uuid[:8] for record in records_of(out)] == [
        "0a0a0003",
        "0a0a0007",
        "0a0a0009",
    ]
    assert counts.run.failed == [
        FailedTurn(
            **lost(SESSION_ONE, log, 2, THANKS_UUID, 1),
            failures=[
                RouteFailure(
                    kind="route",
                    failure=Failure(
                        kind="status", status=404, retry_after=None, message=NOT_FOUND
                    ),
                )
            ],
        )
    ]
    assert failed_lines == [
        f"turn 2 of session {SESSION_ONE[:8]} failed, status 404, HTTP 404"
    ]
    assert (
        clock.waits,
        set(bought.values()),
        len(bought),
        counts.run.calls,
        counts.run.attempts,
    ) == ([], {1}, normal.run.calls, normal.run.calls - 1, normal.run.attempts)

    rerun = audit(replace(options(out, paths=(log,)), classify_window=2))
    grown = Counter(ledger(counts_folder))

    assert rerun.run.failed == []
    assert sorted(record.uuid[:8] for record in records_of(out)) == [
        "0a0a0003",
        "0a0a0005",
        "0a0a0007",
        "0a0a0009",
    ]
    assert [
        json.loads(line)["state"]["reader_turn"] for line in (grown - bought).elements()
    ] == [THANKS_TURN]

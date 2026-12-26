"""The retry settings classify runs under, and the audit's own seam for a worker process that dies or times out on a request: what its exit means, read in one place, and its run resumed from the request group it died on, after a wait that doubles."""

import random
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

from thirdviewbench.contracts.audit import WorkerFailureKind
from thirdviewbench.workers import WorkerError, run_worker

# The exit a worker takes for a command line or an environment it cannot run under, which no rerun of it mends.
EXIT_USAGE = 2

# The doubling stops here: 2 to this power already dwarfs any cap, so the exponent never grows toward a float's limit.
DOUBLINGS = 60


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
        uniform: the draw behind the full jitter, a test's deterministic.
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
        """The wait before retry number `retry`, from 1: a uniform draw up to the base doubled per retry before it, within the cap."""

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
    """A request group the worker never finished: it died or timed out on it on every run allowed, or refused it, with the records its last run answered for the group before that, and any earlier run's, one list per run."""

    index: int
    runs: int
    error: WorkerError
    answered: list[Record] = field(default_factory=list)
    earlier: list[list[Record]] = field(default_factory=list)


@dataclass(frozen=True)
class Notice:
    """A line for stderr from inside a session's work or the walk: a worker that died or timed out and the wait before its next run."""

    text: str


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


def resumed[Record: BaseModel](
    script: Path,
    args: Sequence[str],
    groups: Sequence[Sequence[BaseModel]],
    record: type[Record],
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
) -> Iterator[Answered[Record] | Death[Record] | Notice]:
    """Every group's records, in group order, through as many runs of the worker as it takes, until `stop` is set.

    A worker that refuses a group (exit 1, its one JSON line naming the request, kind refused)
    loses that group alone, and the next run starts at the group after it. One that dies any
    other way, a timeout on a request included (the line naming it, kind timeout), is run again
    from the group it died on after `retry.wait`, up to `retry.retries` times in a row on one
    group, and then loses it. Every group is the same size, so a run's records fall into groups by
    count. The records a run answered for the group it then died on ride with that group's final
    outcome, so every record every run answered is handed back exactly once. Once `stop` is set no
    further request goes to the worker, and the run ends on the answers it has.

    Yields:
        Each group answered, a Death for a group lost, a Notice for each run that died.

    Raises:
        WorkerError: the worker exited EXIT_USAGE or failed outside any request, which no rerun mends.
        ValueError: the worker answered more records than it was asked.
    """

    size = len(groups[0]) if groups else 0
    start = 0
    deaths = 0
    earlier: list[list[Record]] = []
    while start < len(groups) and not stop.is_set():
        group: list[Record] = []
        try:
            requests = (
                request
                for asked in groups[start:]
                for request in asked
                if not stop.is_set()
            )
            for answered in run_worker(script, args, requests, record):
                if start == len(groups):
                    raise ValueError(f"{script.name} answered more records than asked")

                group.append(answered)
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
                yield Death(start, deaths + 1, error, group, earlier)
                start += 1
                deaths = 0
                earlier = []
                continue

            deaths += 1
            if deaths > retry.retries:
                yield Death(start, deaths, error, group, earlier)
                start += 1
                deaths = 0
                earlier = []
                continue

            if group:
                earlier = [*earlier, group]

            yield from rerun_wait(script, failure, error, deaths, retry, clock, stop)

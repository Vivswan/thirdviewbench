"""The retry settings every command that calls a model takes as --retries, --backoff and --backoff-cap, on tenacity.

The stop after the retries is tenacity's own, and the schedule of the wait before a retry is a
tenacity wait of the house's own form, FullJitter; beside them a route's Retry-After as seconds,
and the grain the holds for one reset share. The written case for the wait by hand: tenacity's `wait_exponential` reads the cap through
logarithms before it multiplies, so for a base and cap whose doubling lands one floating-point
step under the cap (4.5 doubled four times under 72.00000000000001) it returns the cap a step
early where the audit's schedule gives 72.0, it doubles on to the cap where the audit stopped at
the sixtieth doubling, and its full-jitter form picks through the random module alone, which no
test can pin; the audit's worker reruns and the run's calls read the same schedule.
"""

import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC
from email.utils import parsedate_to_datetime

from tenacity import RetryCallState, stop_after_attempt
from tenacity.stop import stop_base
from tenacity.wait import wait_base

# The doubling stops here: 2 to this power already dwarfs any cap, so the schedule is one for every accepted input and the exponent never grows toward a float's limit.
DOUBLINGS = 60

# Retry-After counts whole seconds, so the holds for one reset carry instants up to a second apart, and an instant within this past the deadline names the same reset.
RETRY_AFTER_GRAIN = 1.0


class FullJitter(wait_base):
    """The audit's schedule as a tenacity wait: the base doubled per attempt, at most DOUBLINGS times, capped, under a uniform pick from zero to it, the pick a test can pin.

    Attributes:
        backoff: the first wait's base, in seconds.
        cap: the cap on any one wait, in seconds.
        uniform: the pick from zero to the capped doubling.
    """

    def __init__(
        self, backoff: float, cap: float, uniform: Callable[[float, float], float]
    ) -> None:
        self.backoff = backoff
        self.cap = cap
        self.uniform = uniform

    def __call__(self, retry_state: RetryCallState) -> float:
        """The wait before the attempt after `retry_state`'s: a pick from zero to the base doubled per attempt before it, within the cap."""

        doubled = self.backoff * 2 ** min(retry_state.attempt_number - 1, DOUBLINGS)

        return self.uniform(0, min(self.cap, doubled))


@dataclass(frozen=True)
class Retry:
    """The retry settings of a command that calls a model: read as tenacity's schedule and stop by the run around each call and by the audit around a worker that dies.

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

    def schedule(self) -> FullJitter:
        """The wait under these settings for tenacity's loop: the base doubled per retry within the cap, with full jitter."""

        return FullJitter(self.backoff, self.cap, self.uniform)

    def stop(self) -> stop_base:
        """Tenacity's stop under these settings: after the retries, the first attempt counted."""

        return stop_after_attempt(self.retries + 1)

    def wait(self, retry: int) -> float:
        """The wait before retry number `retry`, from 1, as the schedule gives it for that attempt."""

        state = RetryCallState(None, None, (), {})
        state.attempt_number = retry

        return self.schedule()(state)


def number_of(text: str) -> float | None:
    """`text` as a finite number zero or more, None for anything else."""

    try:
        value = float(text)
    except ValueError:
        return None

    return value if math.isfinite(value) and value >= 0 else None


def retry_after_seconds(headers: Mapping[str, str], now: float) -> float | None:
    """The seconds a route asks a call to wait, from `now`, None when neither header reads as a wait.

    retry-after-ms as milliseconds when it reads as a number, else retry-after as whole seconds or
    as an HTTP-date, a date passed counting as zero; the names are read in any spelling of their
    case.
    """

    lowered = {name.lower(): value for name, value in headers.items()}
    milliseconds = number_of(lowered.get("retry-after-ms", ""))
    if milliseconds is not None:
        return milliseconds / 1000

    value = lowered.get("retry-after")
    if value is None:
        return None

    seconds = number_of(value)
    if seconds is not None:
        return seconds

    try:
        instant = parsedate_to_datetime(value)
    except TypeError, ValueError:
        return None

    # Every HTTP-date is UTC (RFC 9110, 5.6.7); the asctime form writes no zone, which the parser leaves naive.
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=UTC)

    return max(0.0, instant.timestamp() - now)


# The defaults every command's --retries, --backoff and --backoff-cap read: one instance, below the class it is of and the module's functions.
RETRY = Retry()

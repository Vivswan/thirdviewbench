"""The retry settings every command that calls a model takes: the schedule, the stop and a route's Retry-After.

The schedule is tenacity's exponential wait under the flags with the pick pinned and the doubling
bounded, the stop allows the retries after the first attempt, and a Retry-After reads as seconds
from now.
"""

import random
import time
from datetime import UTC, datetime
from email.utils import format_datetime

import pytest
from tenacity import RetryCallState, Retrying

from thirdviewbench.retry import Retry, retry_after_seconds

# The instant the Retry-After dates stand against, and a date a minute and a half past it as a route writes one.
NOW = 1_700_000_000.0
LATER = format_datetime(datetime.fromtimestamp(NOW + 90, tz=UTC), usegmt=True)
EARLIER = format_datetime(datetime.fromtimestamp(NOW - 90, tz=UTC), usegmt=True)


def test_the_doubling_stops_before_a_float_overflows() -> None:
    """The base doubled per attempt must stop growing once it dwarfs any cap: the wait before retry two thousand is the cap, not an overflow."""

    retry = Retry(retries=5, backoff=0.00001, cap=60.0, uniform=max)

    assert retry.wait(2000) == 60.0


def test_the_schedule_is_the_base_doubled_per_retry_within_the_cap_under_a_pick_from_zero() -> (
    None
):
    """Under backoff 1 and cap 5 the waits before retries 1 to 4 top out at 1, 2, 4 and the cap, and bottom out at zero, tenacity's exponential wait with full jitter under the flags; the stop allows the retries after the first attempt and no more."""

    top = Retry(retries=2, backoff=1.0, cap=5.0, uniform=max)
    bottom = Retry(retries=2, backoff=1.0, cap=5.0, uniform=min)

    assert [top.wait(retry) for retry in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 5.0]
    assert [bottom.wait(retry) for retry in (1, 2, 3, 4)] == [0.0, 0.0, 0.0, 0.0]
    stop = top.stop()
    stopped = []
    for attempt in (1, 2, 3):
        state = RetryCallState(Retrying(), None, (), {})
        state.attempt_number = attempt
        stopped.append(stop(state))
    assert stopped == [False, False, True]


@pytest.mark.parametrize(
    ("headers", "seconds"),
    [
        ({"retry-after": "1"}, 1.0),
        ({"retry-after": "0"}, 0.0),
        ({"retry-after": "2.5"}, 2.5),
        ({"retry-after": LATER}, 90.0),
        ({"retry-after": EARLIER}, 0.0),
        ({"retry-after": "soon"}, None),
        ({"retry-after": "-1"}, None),
        ({"retry-after": "inf"}, None),
        ({"retry-after-ms": "1500"}, 1.5),
        ({"retry-after-ms": "1500", "retry-after": "9"}, 1.5),
        ({"retry-after-ms": "later", "retry-after": "9"}, 9.0),
        ({"Retry-After": "2"}, 2.0),
        ({"Retry-After-Ms": "250"}, 0.25),
        ({}, None),
    ],
    ids=[
        "seconds",
        "zero",
        "a fraction",
        "a date ahead",
        "a date passed",
        "words",
        "negative",
        "infinite",
        "milliseconds",
        "milliseconds over seconds",
        "unreadable milliseconds then seconds",
        "capitals",
        "capital milliseconds",
        "no header",
    ],
)
def test_a_retry_after_reads_as_seconds_from_now_or_as_nothing(
    headers: dict[str, str], seconds: float | None
) -> None:
    """A route's Retry-After, in either header and either form, is the seconds to wait from now, a date passed is no wait, and what reads as no wait is None, never a negative or an infinite sleep."""

    assert retry_after_seconds(headers, NOW) == seconds


def http_dates(instant: float) -> list[str]:
    """The three HTTP-date forms of `instant`: IMF-fixdate, RFC 850 and asctime, the last carrying no zone."""

    stamp = time.gmtime(instant)

    return [
        time.strftime("%a, %d %b %Y %H:%M:%S GMT", stamp),
        time.strftime("%A, %d-%b-%y %H:%M:%S GMT", stamp),
        time.strftime("%a %b %e %H:%M:%S %Y", stamp),
    ]


def test_every_http_date_form_counts_from_now_in_utc_whatever_the_local_zone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RFC 9110 reads every HTTP-date as UTC, the asctime form carrying no zone of its own: under TZ=America/New_York the three forms of an instant 90 s ahead each read as 90 s, never hours off, and the three forms of one passed read as zero."""

    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    try:
        ahead = [
            retry_after_seconds({"retry-after": d}, NOW) for d in http_dates(NOW + 90)
        ]
        passed = [
            retry_after_seconds({"retry-after": d}, NOW) for d in http_dates(NOW - 90)
        ]
    finally:
        monkeypatch.undo()
        time.tzset()

    assert ahead == [90.0, 90.0, 90.0]
    assert passed == [0.0, 0.0, 0.0]


def test_the_doubling_stops_at_the_sixtieth_so_the_schedule_is_the_audits_for_every_accepted_input() -> (
    None
):
    """Under --backoff 1e-20 --backoff-cap 1 the base doubled sixty times is still under the cap, where the audit's schedule stopped doubling.

    Retries 61, 62 and 2000 wait the same base of 2**60, never one of 2**61, and a base of zero
    waits nothing however many retries.
    """

    tiny = Retry(retries=62, backoff=1e-20, cap=1.0, uniform=max)

    assert [tiny.wait(retry) for retry in (61, 62, 2000)] == [1e-20 * 2**60] * 3
    assert Retry(retries=100, backoff=0.0, cap=1.0, uniform=max).wait(2000) == 0.0


def test_the_schedule_multiplies_and_caps_as_the_audit_did_never_a_step_early() -> None:
    """A base of 4.5 doubled four times is 72.0, one floating-point step under a cap of 72.00000000000001: the wait is 72.0, never the cap.

    A seeded pick is the audit's over that range too; a wait that reads the cap through logarithms
    returns the cap a step early.
    """

    cap = 72.00000000000001

    assert Retry(retries=5, backoff=4.5, cap=cap, uniform=max).wait(5) == 72.0
    assert Retry(
        retries=5, backoff=4.5, cap=cap, uniform=random.Random(3).uniform
    ).wait(5) == random.Random(3).uniform(0, 72.0)

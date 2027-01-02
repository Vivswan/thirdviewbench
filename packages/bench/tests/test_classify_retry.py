"""The retry policy around every classify call, through the SDK client's own transport with a clock that waits for nothing.

Pinned: which statuses are retried, the jittered window doubled per failed call under the cap,
the route's own Retry-After in the window's place in the forms the shared reading takes, a
Retry-After past the cap as a hold whatever the status, the attempts counted over every call,
and the retried calls counted by kind on the loop's own outcome.

The route's wire pins live in test_classify.py.
"""

import asyncio
import threading
from dataclasses import replace
from email.utils import formatdate

import httpx2
import pytest
from helpers.chat_route import HALF, NOW, RETRY, TOP, Answer, Canned, Route, StillClock
from helpers.classify_route import (
    CHAT,
    ENDPOINT,
    ENV,
    EXPECTED,
    RESPONSES,
    chat_reply,
    exchanged,
    unanswered,
)
from openai.types.chat import ChatCompletionUserMessageParam

from thirdviewbench.client import client_of
from thirdviewbench.contracts.classify import Classification, Failure, Hold
from thirdviewbench.data.audit.chat import (
    ErrorLine,
    Failed,
    Held,
    Outcome,
    Posting,
    Replied,
    Request,
    posted,
)
from thirdviewbench.retry import Retry

OK = Canned("chat.json")
UNAVAILABLE = Canned("unavailable.json", 503)
RATE_LIMITED = Canned("rate-limited.json", 429)
ANSWERED = EXPECTED[0]
SPENT = EXPECTED[2]
HELD = EXPECTED[3]
STATUS_WORDS = "the route answered with an HTTP status"
RETRIED_STATUSES = [408, 429, 500, 502, 503]
REFUSED_STATUSES = [400, 401, 403, 404, 422]

# Two more statuses the policy leaves alone, named by no list of the loop: any status below 500 outside the retried two takes the same path.
UNLISTED_STATUSES = [409, 413]


def http_date(instant: float) -> str:
    """The IMF-fixdate form of `instant`, as a route writes Retry-After as a date."""

    return formatdate(instant, usegmt=True)


# The ask in every form against a 429, each with the hold it is past the cap, None within it, and the sleeps made.
HOLD_FORMS = [
    ("delay-seconds under the cap", 429, {"retry-after": "59"}, None, [59.0]),
    ("delay-seconds at the cap", 429, {"retry-after": "60"}, None, [60.0]),
    (
        "delay-seconds past the cap",
        429,
        {"retry-after": "61"},
        Hold(reset_at=NOW + 61),
        [],
    ),
    (
        "a 503 past the cap, held like a 429",
        503,
        {"retry-after": "61"},
        Hold(reset_at=NOW + 61),
        [],
    ),
    (
        "a 403 past the cap, held where the status alone is refused",
        403,
        {"retry-after": "61"},
        Hold(reset_at=NOW + 61),
        [],
    ),
    (
        "retry-after-ms past the cap, the seconds fractional",
        429,
        {"retry-after-ms": "60500"},
        Hold(reset_at=NOW + 60.5),
        [],
    ),
    (
        "the IMF-fixdate under the cap",
        429,
        {"retry-after": http_date(NOW + 59)},
        None,
        [59.0],
    ),
    (
        "the IMF-fixdate at the cap",
        429,
        {"retry-after": http_date(NOW + 60)},
        None,
        [60.0],
    ),
    (
        "the IMF-fixdate past the cap",
        429,
        {"retry-after": http_date(NOW + 61)},
        Hold(reset_at=NOW + 61),
        [],
    ),
    (
        "the RFC 850 form past the cap",
        429,
        {"retry-after": "Saturday, 03-Jan-26 09:01:01 GMT"},
        Hold(reset_at=NOW + 61),
        [],
    ),
    (
        "the asctime form past the cap",
        429,
        {"retry-after": "Sat Jan  3 09:01:01 2026"},
        Hold(reset_at=NOW + 61),
        [],
    ),
]

# The forms of the route's own delay against a 503, and the values passed over for the next header or the window, each with the one sleep made before the answer.
RETRY_AFTER_FORMS = [
    ("delay-seconds", {"retry-after": "3"}, 3.0),
    ("an HTTP-date ahead of the clock", {"retry-after": http_date(NOW + 30)}, 30.0),
    ("a past HTTP-date, read as now", {"retry-after": http_date(NOW - 30)}, 0.0),
    ("retry-after-ms", {"retry-after-ms": "250"}, 0.25),
    (
        "retry-after-ms over retry-after",
        {"retry-after-ms": "250", "retry-after": "3"},
        0.25,
    ),
    ("an explicit 0, kept", {"retry-after": "0"}, 0.0),
    ("a negative delay, passed over for the window", {"retry-after": "-5"}, 1.0),
    ("an empty delay, passed over", {"retry-after": ""}, 1.0),
    ("a blank delay, passed over", {"retry-after": "   "}, 1.0),
    (
        "digits with trailing text, passed over rather than read as a year",
        {"retry-after": "1junk"},
        1.0,
    ),
    ("an exponent form, read as the number it spells", {"retry-after": "1e1"}, 10.0),
    (
        "digits enough to read as infinite, passed over rather than held forever",
        {"retry-after": "9" * 400},
        1.0,
    ),
    (
        "a date without its zone, read as UTC",
        {"retry-after": "Sat, 03 Jan 2026 09:00:30"},
        30.0,
    ),
    ("text that is no delay, passed over", {"retry-after": "abc"}, 1.0),
    (
        "an empty retry-after-ms, passed over for Retry-After",
        {"retry-after-ms": "", "retry-after": "3"},
        3.0,
    ),
    (
        "a blank retry-after-ms, passed over for Retry-After",
        {"retry-after-ms": "   ", "retry-after": "3"},
        3.0,
    ),
    (
        "a negative retry-after-ms, passed over for Retry-After",
        {"retry-after-ms": "-5", "retry-after": "3"},
        3.0,
    ),
    (
        "an exponent retry-after-ms, read as the milliseconds it spells",
        {"retry-after-ms": "1e1", "retry-after": "3"},
        0.01,
    ),
    ("the asctime form, valid", {"retry-after": "Sat Jan  3 09:00:30 2026"}, 30.0),
    (
        "the RFC 850 form, valid",
        {"retry-after": "Saturday, 03-Jan-26 09:00:30 GMT"},
        30.0,
    ),
    (
        "an hour of sixty minutes, no date, passed over",
        {"retry-after": "Sat Jan  3 08:60:30 2026"},
        1.0,
    ),
    (
        "a 31st of February, no date, passed over",
        {"retry-after": "Sat, 31 Feb 2026 09:00:30 GMT"},
        1.0,
    ),
    (
        "a weekday that disagrees with the date, which the reading passes over",
        {"retry-after": "Fri, 03 Jan 2026 09:00:30 GMT"},
        30.0,
    ),
    (
        "a month that is none, passed over",
        {"retry-after": "Sat, 03 Jxn 2026 09:00:30 GMT"},
        1.0,
    ),
]


def answered_after(attempts: int) -> Classification:
    """The answered record after `attempts` calls."""

    return ANSWERED.model_copy(update={"attempts": attempts})


def failed_on(status: int, attempts: int = 1) -> Classification:
    """The record of the text request the route declined with `status`: the status beside its kind and nothing of the body."""

    return unanswered(
        CHAT,
        Failure(kind="status", status=status, retry_after=None, message=STATUS_WORDS),
        attempts,
    )


def spent_after(attempts: int, failure: Failure) -> Classification:
    """The spent record after `attempts` calls, with `failure`."""

    return SPENT.model_copy(update={"attempts": attempts, "failure": failure})


def held_at(reset_at: float, attempts: int = 1) -> Classification:
    """The held record resetting at `reset_at` after `attempts` calls."""

    return HELD.model_copy(
        update={"attempts": attempts, "hold": Hold(reset_at=reset_at)}
    )


def test_a_429_with_retry_after_then_a_200_is_one_retry_after_the_routes_own_delay_not_the_jitter() -> (
    None
):
    """A policy that slept its own window over the route's ask would hammer a route that said when to come back."""

    exchange = exchanged([Canned("rate-limited.json", 429, {"retry-after": "3"}), OK])

    assert (exchange.records, len(exchange.sent), exchange.sleeps) == (
        [answered_after(2)],
        2,
        [3.0],
    )


def test_under_zero_retries_a_429_within_the_cap_is_the_spent_record_carrying_the_routes_ask_and_one_past_the_cap_is_a_hold() -> (
    None
):
    """A caller that retries by sends of its own, the draft's stages, posts under zero retries: a 429 asking three seconds is the spent record after one call with retry_after 3.0, and a 429 asking past the cap is the held record after one call.

    A 429 asking nothing carries None. The hold is decided as the failed call is read, in the
    predicate, so it stands under one attempt whatever order tenacity asks the wait and the
    stop in.
    """

    once = replace(RETRY, retries=0)
    asked = exchanged(
        [Canned("rate-limited.json", 429, {"retry-after": "3"})], retry=once
    )
    bare = exchanged([RATE_LIMITED], retry=once)
    held = exchanged(
        [Canned("rate-limited.json", 429, {"retry-after": "2000"})], retry=once
    )

    assert (asked.records, len(asked.sent), asked.sleeps) == (
        [
            spent_after(
                1,
                Failure(
                    kind="status", status=429, retry_after=3.0, message=STATUS_WORDS
                ),
            )
        ],
        1,
        [],
    )
    assert bare.records == [
        spent_after(
            1,
            Failure(kind="status", status=429, retry_after=None, message=STATUS_WORDS),
        )
    ]
    assert (held.records, len(held.sent), held.sleeps) == ([HELD], 1, [])


def test_a_429_whose_retry_after_is_past_the_cap_is_a_hold_not_a_sleep_or_a_spent_request_whatever_other_headers_the_answer_carries() -> (
    None
):
    """One call, the held record with the reset instant alone: a budget header's value is a stored value and reaches no record."""

    held = Canned(
        "rate-limited.json",
        429,
        {"retry-after": "2000", "x-example-budget": "example-budget:u-0001"},
    )

    exchange = exchanged([held, OK])

    assert (exchange.records, len(exchange.sent), exchange.sleeps) == ([HELD], 1, [])
    assert "example-budget" not in exchange.records[0].model_dump_json()


@pytest.mark.parametrize(
    ("status", "headers", "hold", "sleeps"),
    [row[1:] for row in HOLD_FORMS],
    ids=[row[0] for row in HOLD_FORMS],
)
def test_what_is_a_hold_the_ask_in_every_form_a_sleep_up_to_the_cap_and_a_hold_past_it_whatever_the_status(
    status: int,
    headers: dict[str, str],
    hold: Hold | None,
    sleeps: list[float],
) -> None:
    """A hold read off the seconds form alone would sleep a minute-long date form out, and one keyed on the 429 alone would miss a 503 whose route named its reset."""

    exchange = exchanged([Canned("unavailable.json", status, headers), OK])

    assert (exchange.records[0].hold, exchange.sleeps) == (hold, sleeps)


def test_a_403_within_the_cap_fails_at_once_a_hold_on_the_last_allowed_call_stands_over_a_spent_record_and_a_hold_after_an_ordinary_attempt_counts_it() -> (
    None
):
    """The hold's precedence over the status, the retries and the window, pinned at its three edges."""

    declined = exchanged([Canned("declined.json", 403, {"retry-after": "5"}), OK])
    held_61 = Canned("rate-limited.json", 429, {"retry-after": "61"})
    last = exchanged([held_61], retry=Retry(retries=0, uniform=TOP))
    after_one = exchanged([UNAVAILABLE, held_61])

    assert (declined.records, len(declined.sent), declined.sleeps) == (
        [failed_on(403)],
        1,
        [],
    )
    assert (last.records, len(last.sent)) == ([held_at(NOW + 61)], 1)
    assert (after_one.records, len(after_one.sent), after_one.sleeps) == (
        [held_at(NOW + 61, 2)],
        2,
        [1.0],
    )


def test_a_retry_after_ms_equal_to_a_decimal_cap_sleeps_rather_than_holds() -> None:
    """The route's own 1001 ms against a cap of 1.001 s is the cap itself, a wait and never a hold: the two are compared as the seconds they both spell."""

    exchange = exchanged(
        [Canned("rate-limited.json", 429, {"retry-after-ms": "1001"}), OK],
        retry=Retry(backoff=0.1, cap=1.001, uniform=TOP),
    )

    assert (exchange.records, exchange.sleeps) == ([answered_after(2)], [1.001])


def test_a_503_with_no_retry_after_sleeps_a_random_share_of_a_window_that_is_the_base_itself_after_the_first_failed_call() -> (
    None
):
    """The jitter's pick is the retry settings' own: at the bottom of the window no sleep, at the top the whole base."""

    bottom = exchanged([UNAVAILABLE, OK], retry=Retry(uniform=lambda low, _high: low))
    top = exchanged([UNAVAILABLE, OK], retry=Retry(uniform=TOP))

    assert (bottom.sleeps, top.sleeps) == ([0.0], [1.0])


def test_six_503s_spend_the_attempts_five_sleeps_over_a_window_doubling_from_one_second_then_the_spent_record() -> (
    None
):
    """The record carries the failure, attempts 6, no answers and no model: the pinned spent line byte for byte."""

    exchange = exchanged([UNAVAILABLE] * 6)

    assert (exchange.records, len(exchange.sent), exchange.sleeps) == (
        [SPENT],
        6,
        [1.0, 2.0, 4.0, 8.0, 16.0],
    )


def test_the_cap_bounds_the_window_before_the_random_share_not_the_sleep_after_it() -> (
    None
):
    """With no header, a 1.5 s cap and the pick at the middle, six 503s sleep 0.5 then 0.75 four times: a cap applied to the sleep would read 0.5, 1.0, 1.5, 1.5, 1.5."""

    exchange = exchanged([UNAVAILABLE] * 6, retry=Retry(cap=1.5, uniform=HALF))

    assert (exchange.records, exchange.sleeps) == (
        [SPENT],
        [0.5, 0.75, 0.75, 0.75, 0.75],
    )


def test_which_statuses_the_policy_retries_408_429_and_every_5xx_once_more_while_a_400_401_403_404_or_422_fails_at_once() -> (
    None
):
    """A retry on a 4xx that would fail every attempt alike spends the attempts for nothing; a 408 or a 429 not retried loses a request the route asked to see again."""

    retried = [
        exchanged([Canned("declined.json", status), OK]) for status in RETRIED_STATUSES
    ]
    refused = [
        exchanged([Canned("declined.json", status), OK]) for status in REFUSED_STATUSES
    ]

    assert [(exchange.records, len(exchange.sent)) for exchange in retried] == [
        ([answered_after(2)], 2)
    ] * len(RETRIED_STATUSES)
    assert [(exchange.records, len(exchange.sent)) for exchange in refused] == [
        ([failed_on(status)], 1) for status in REFUSED_STATUSES
    ]


def test_a_connection_error_and_a_timeout_are_retried_like_a_status_and_spent_they_name_their_kind_and_no_status() -> (
    None
):
    """The transport's own failures are the policy's: retried, they succeed at attempts 2; spent with no retries left, each names its kind with no status figure."""

    connection = httpx2.ConnectError("planted connection words")
    timeout = httpx2.ReadTimeout("planted timeout words")
    once = Retry(retries=0, uniform=TOP)

    assert exchanged([connection, OK]).records == [answered_after(2)]
    assert exchanged([timeout, OK]).records == [answered_after(2)]
    assert exchanged([connection], retry=once).records == [
        spent_after(
            1,
            Failure(
                kind="connection",
                status=None,
                retry_after=None,
                message="the connection failed",
            ),
        )
    ]
    assert exchanged([timeout], retry=once).records == [
        spent_after(
            1,
            Failure(
                kind="timeout",
                status=None,
                retry_after=None,
                message="the call timed out",
            ),
        )
    ]


def test_a_crlf_in_the_routes_body_leaves_nothing_of_it_in_the_record() -> None:
    """A status body spanning lines, which a line-oriented sink would split, reaches the record as the fixed words and the status alone."""

    exchange = exchanged(
        [Canned("unavailable-crlf.json", 503)], retry=Retry(retries=0, uniform=TOP)
    )

    assert exchange.records == [
        spent_after(
            1,
            Failure(kind="status", status=503, retry_after=None, message=STATUS_WORDS),
        )
    ]
    assert "Details follow" not in exchange.records[0].model_dump_json()


@pytest.mark.parametrize(
    ("headers", "sleep"),
    [row[1:] for row in RETRY_AFTER_FORMS],
    ids=[row[0] for row in RETRY_AFTER_FORMS],
)
def test_the_forms_of_the_routes_own_delay_and_the_values_passed_over_for_the_next_header_or_the_window(
    headers: dict[str, str], sleep: float
) -> None:
    """A route's own delay, in every form the shared reading takes, is slept as given, and a value that reads as no wait is passed over for the window; a negative or an infinite one would otherwise sleep forever or not at all."""

    exchange = exchanged([Canned("unavailable.json", 503, headers), OK])

    assert (exchange.sleeps, exchange.records) == ([sleep], [answered_after(2)])


def test_the_three_http_date_forms_read_as_utc_whatever_the_machines_zone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under TZ America/New_York the asctime form too, where a naive parse would read it five hours off; the clock is UTC by construction, so a zone leaking into the date would show as a five-hour sleep."""

    monkeypatch.setenv("TZ", "America/New_York")
    import time

    time.tzset()
    try:
        forms = [
            "Sat Jan  3 09:00:30 2026",
            "Sat, 03 Jan 2026 09:00:30 GMT",
            "Saturday, 03-Jan-26 09:00:30 GMT",
        ]

        sleeps = [
            exchanged(
                [Canned("unavailable.json", 503, {"retry-after": form}), OK]
            ).sleeps
            for form in forms
        ]

        assert (time.timezone, sleeps) == (18000, [[30.0]] * 3)
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()


def test_a_default_sdk_client_is_not_the_endpoints_the_policy_is_the_one_retrying() -> (
    None
):
    """With no retries left a 429 is one call and attempts 1: the client is built with the SDK's own retries off, where its default two would have made three calls under the policy's one.

    The route asked for a Retry-After of 0, so the spent record carries 0.0, not the None of a
    route that named none.
    """

    exchange = exchanged(
        [Canned("rate-limited.json", 429, {"retry-after": "0"}), OK],
        retry=Retry(retries=0, uniform=TOP),
    )

    assert (exchange.records, len(exchange.sent), exchange.sleeps) == (
        [
            spent_after(
                1,
                Failure(
                    kind="status", status=429, retry_after=0.0, message=STATUS_WORDS
                ),
            )
        ],
        1,
        [],
    )


def test_the_attempts_count_every_call_before_a_status_the_policy_does_not_retry_and_before_a_reply_the_route_cannot_use() -> (
    None
):
    """A 503 then a 404, and a 503 then a class not offered, each attempts 2 over two calls: a count that started over at the unretried status would understate what the route was asked."""

    reply = chat_reply()
    choices = reply["choices"]
    assert isinstance(choices, list)
    message = {
        **choices[0]["message"],
        "content": '{"is_length":{"probability":0.95},"kind":{"choice":"unlisted","probabilities":{"length":1}}}',
    }
    unlisted = httpx2.Response(
        200, json={**reply, "choices": [{**choices[0], "message": message}]}
    )

    declined = exchanged([UNAVAILABLE, Canned("declined.json", 404)])
    unoffered = exchanged([UNAVAILABLE, unlisted])

    assert (declined.records, len(declined.sent)) == ([failed_on(404, 2)], 2)
    assert (unoffered.records, len(unoffered.sent)) == (
        [
            unanswered(
                CHAT,
                Failure(
                    kind="outside_schema",
                    status=None,
                    retry_after=None,
                    message="the reply is outside its schema",
                ),
                2,
            )
        ],
        2,
    )


def test_the_reset_instant_is_read_off_the_clock_as_the_route_answered_so_the_holds_for_one_reset_agree() -> (
    None
):
    """Two holds for one Retry-After read within the same second carry the same instant, as the pinned held record has it off a still clock: an instant read when the record is written would drift with the reading."""

    clock = StillClock()

    first = exchanged(
        [Canned("rate-limited.json", 429, {"retry-after": "2000"})], clock=clock
    )
    second = exchanged(
        [Canned("rate-limited.json", 429, {"retry-after": "2000"})], clock=clock
    )

    assert first.records == second.records == [HELD]
    assert HELD.hold is not None
    assert HELD.hold.reset_at == 1767432800


class TickingClock(StillClock):
    """A clock each reading moves on by a second, so two readings of one failed call would decide a hold two ways."""

    def __init__(self) -> None:
        super().__init__()
        self.readings = 0

    def now(self) -> float:
        """The time, a second later at each reading."""

        self.readings += 1

        return NOW + (self.readings - 1)


def test_each_failed_call_reads_the_clock_once_so_a_hold_is_decided_once() -> None:
    """A 403 whose HTTP-date Retry-After is 61 s past the clock at its one reading is a hold; read again a second later it would be 60 s, within the cap, and a 403 the policy refuses.

    Six 503s read the clock six times, once per failed call, the waits off those readings.
    """

    held = exchanged(
        [Canned("declined.json", 403, {"retry-after": http_date(NOW + 61)}), OK],
        clock=(clock := TickingClock()),
    )
    spent = exchanged([UNAVAILABLE] * 6, clock=(ticking := TickingClock()))

    assert (held.records, clock.readings, held.sleeps) == ([held_at(NOW + 61)], 1, [])
    assert (spent.records, ticking.readings, spent.sleeps) == (
        [SPENT],
        6,
        [1.0, 2.0, 4.0, 8.0, 16.0],
    )


def outcome_after(answers: list[Answer], retry: Retry = RETRY) -> Outcome:
    """The retry loop's own outcome for one request answered through the route under `retry`: what every caller's record is read from."""

    route = Route(list(answers), RESPONSES)
    posting = Posting(
        CHAT,
        ENDPOINT,
        retry,
        StillClock().clock(),
        threading.Event(),
        credentials=frozenset(),
    )
    client = client_of(ENDPOINT, ENV, route.client())
    request = Request(
        CHAT, [ChatCompletionUserMessageParam(role="user", content="planted")]
    )

    return asyncio.run(posted(request, client, posting))


def test_the_outcome_counts_the_calls_made_again_by_kind_in_the_flags_order_and_never_the_call_that_ended_the_request() -> (
    None
):
    """The loop's outcome counts the calls made again by kind, in the flags' order, and never the call that ended the request.

    Two 429s before a reply count 429 twice and a lone reply nothing; a 503 before a 429 past
    the cap is held with the 503 counted and the held call not; two 503s under one retry are
    spent with one counted, the spent call being the failure; a 503 before a 404 fails on the
    404 with the 503 counted; a timeout, a failed connection and a 408 count under their own
    names in the flags' order however they came. A count read off the last failure alone would
    put every retried 429 down as the kind that ended the request, and one taken at every
    failed call would count the spent call as a retry.
    """

    timeout = httpx2.ReadTimeout("planted timeout words")
    connection = httpx2.ConnectError("planted connection words")
    held_61 = Canned("rate-limited.json", 429, {"retry-after": "61"})

    replied = outcome_after([RATE_LIMITED, RATE_LIMITED, OK])
    alone = outcome_after([OK])
    held = outcome_after([UNAVAILABLE, held_61])
    spent = outcome_after([UNAVAILABLE, UNAVAILABLE], Retry(retries=1, uniform=TOP))
    declined = outcome_after([UNAVAILABLE, Canned("declined.json", 404)])
    transport = outcome_after([timeout, connection, Canned("declined.json", 408), OK])

    assert isinstance(replied, Replied)
    assert isinstance(alone, Replied)
    assert (replied.attempts, replied.retried_by_kind, alone.retried_by_kind) == (
        3,
        {"429": 2},
        {},
    )
    assert isinstance(held, Held)
    assert (held.attempts, held.retried_by_kind) == (2, {"5xx": 1})
    assert isinstance(spent, Failed)
    assert (spent.failure.by_kind, spent.attempts, spent.retried_by_kind) == (
        "status 503",
        2,
        {"5xx": 1},
    )
    assert isinstance(declined, Failed)
    assert (declined.failure.by_kind, declined.attempts, declined.retried_by_kind) == (
        "status 404",
        2,
        {"5xx": 1},
    )
    assert isinstance(transport, Replied)
    assert (transport.attempts, list(transport.retried_by_kind.items())) == (
        4,
        [("408", 1), ("connection", 1), ("timeout", 1)],
    )


@pytest.mark.parametrize("status", [*REFUSED_STATUSES, *UNLISTED_STATUSES])
def test_a_status_the_policy_leaves_alone_hands_back_what_the_route_said_beside_the_status(
    status: int,
) -> None:
    """Every status the policy does not retry, the listed ones and two no list names, reaches the one except over the loop, so the outcome carries the first line of the route's error object beside the status and no retried call.

    The classify record keeps the status and the fixed words alone.

    What would drift silently: a status read pointwise would leave the next status's held
    record as bare as the 400s were.
    """

    outcome = outcome_after([Canned("declined.json", status)])
    exchange = exchanged([Canned("declined.json", status)])

    assert outcome == Failed(
        Failure(kind="status", status=status, retry_after=None, message=STATUS_WORDS),
        1,
        {},
        ErrorLine("The route declined."),
    )
    assert (exchange.records, len(exchange.sent)) == ([failed_on(status)], 1)


def test_a_spent_status_hands_back_its_last_answers_first_line_and_no_message_hands_back_none() -> (
    None
):
    """The spent outcome carries the first line of the last answer's error message, a body spanning lines cut at its first; a status with no body, and an error object with no message, carry none."""

    spent = outcome_after(
        [Canned("unavailable-crlf.json", 503)], Retry(retries=0, uniform=TOP)
    )
    bare = outcome_after([httpx2.Response(400, content=b"")])
    wordless = outcome_after(
        [httpx2.Response(503, json={"error": {"type": "overloaded"}})],
        Retry(retries=0, uniform=TOP),
    )

    assert spent == Failed(
        Failure(kind="status", status=503, retry_after=None, message=STATUS_WORDS),
        1,
        {},
        ErrorLine("Service Unavailable"),
    )
    assert bare == Failed(
        Failure(kind="status", status=400, retry_after=None, message=STATUS_WORDS),
        1,
        {},
        None,
    )
    assert wordless == Failed(
        Failure(kind="status", status=503, retry_after=None, message=STATUS_WORDS),
        1,
        {},
        None,
    )

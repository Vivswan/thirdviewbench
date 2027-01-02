"""The run's calls under the rate policy's flags against the loopback stand-in.

The client built from the group's flags with the SDK retrying nothing itself, the schedule the
flags set, a Retry-After within the cap in the wait's place, one past it a hold every call waits
out once, the pause's rules among the calls of one run, and the calls in flight grown toward the
cap as answers arrive and halved on a 429.
"""

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path

import openai
import pytest
from helpers.chat_route import responses_document
from helpers.endpoint import KEY_VARIABLE
from helpers.replay import Answer, Received, Script, always, first_units, serving

from thirdviewbench.contracts.run import PlainFailure, RatePolicy, StatusFailure
from thirdviewbench.retry import Retry
from thirdviewbench.run.replay.calls import Ramp, client_of
from thirdviewbench.run.replay.generate import (
    HELD,
    Calling,
    Pause,
    generated,
    waited_out,
)
from thirdviewbench.workers import Endpoint

# The headers variable a test points --headers-env at, and what it holds.
HEADERS_VARIABLE = "EXAMPLE_HEADERS"
HEADERS = {"X-Example-Header": "example-value"}


class FakeTime:
    """A clock and a sleep the test drives: each wait a call asks for is kept and moved past at once, the sleep yielding to the other calls first, so no test waits and every wait is pinned."""

    def __init__(self) -> None:
        self.time = 1_700_000_000.0
        self.waits: list[float] = []

    def now(self) -> float:
        """The time as it stands."""

        return self.time

    async def sleep(self, seconds: float) -> None:
        """Keep the wait, let the other calls run, then move the time past it."""

        self.waits.append(seconds)
        await asyncio.sleep(0)
        self.time += seconds


def calling_of(fake: FakeTime, retries: int, backoff: float, cap: float) -> Calling:
    """The flags as the run reads them, on the test's clock, the jitter's pick at the top of its range."""

    retry = Retry(retries=retries, backoff=backoff, cap=cap, uniform=max)

    return Calling(retry, sleep=fake.sleep, pause=Pause(now=fake.now))


def test_the_client_is_built_from_the_groups_flags_and_retries_nothing_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client posts under the base URL as given, its path kept, with the key the named variable holds when it is built and the extra headers from their variable, and no retry and no timeout of the SDK's own.

    The attempt's deadline is the policy's around the whole call.
    """

    monkeypatch.setenv(KEY_VARIABLE, "rotated-token")
    monkeypatch.setenv(HEADERS_VARIABLE, json.dumps(HEADERS))
    with_headers = client_of(
        Endpoint("http://127.0.0.1:9/api/v1", KEY_VARIABLE, HEADERS_VARIABLE)
    )
    plain = client_of(Endpoint("http://127.0.0.1:9/v1", KEY_VARIABLE))
    try:
        assert str(with_headers.base_url) == "http://127.0.0.1:9/api/v1/"
        assert with_headers.api_key == "rotated-token"
        assert with_headers.max_retries == 0
        assert with_headers.timeout is None
        assert with_headers.default_headers["X-Example-Header"] == "example-value"
        assert plain.timeout is None
        assert "X-Example-Header" not in plain.default_headers
    finally:
        asyncio.run(with_headers.close())
        asyncio.run(plain.close())


def test_the_flags_schedule_the_waits_and_the_sdk_itself_retries_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--retries 3 --backoff 0.01 --backoff-cap 0.015 against a stand-in answering 429 twice, then 200: the waits are the base, then the cap.

    Three requests arrive, one per attempt, the one SDK client of the run is built with
    max_retries=0, and the generation counts one call of three attempts; the loop is the policy's,
    not the SDK's fixed one, which would send its own retries unseen.
    """

    built: list[object] = []
    original = openai.AsyncOpenAI.__init__

    def recording(self: openai.AsyncOpenAI, *args: object, **kwargs: object) -> None:
        built.append(kwargs.get("max_retries"))
        original(self, *args, **kwargs)

    monkeypatch.setattr(openai.AsyncOpenAI, "__init__", recording)

    def script(_body: dict[str, object], ordinal: int) -> Answer:
        return Answer(status=429) if ordinal <= 2 else Answer()

    fake = FakeTime()
    with serving(script) as stand_in:
        units, setup = first_units(tmp_path / "out", stand_in.endpoint)
        made = generated(
            units, setup, calling_of(fake, retries=3, backoff=0.01, cap=0.015)
        )
        received = stand_in.received()

    assert len(received) == 3
    assert fake.waits == [0.01, 0.015]
    assert built == [0]
    assert (
        made[0].generation.calls,
        made[0].generation.attempts,
        made[0].generation.failure,
    ) == (1, 3, None)


def test_a_retry_after_within_the_cap_is_waited_in_the_schedules_place_and_counts_as_a_retry(
    tmp_path: Path,
) -> None:
    """Two 429s carrying Retry-After 1 under --backoff 0.01 --backoff-cap 1.5 --retries 1: the one wait is the route's second.

    Not the schedule's hundredth; and the second 429 ends the call as a status failure of two
    attempts, the retry spent.
    """

    def script(_body: dict[str, object], ordinal: int) -> Answer:
        if ordinal <= 2:
            return Answer(status=429, headers={"Retry-After": "1"})
        return Answer()

    fake = FakeTime()
    with serving(script) as stand_in:
        units, setup = first_units(tmp_path / "out", stand_in.endpoint)
        made = generated(
            units, setup, calling_of(fake, retries=1, backoff=0.01, cap=1.5)
        )
        received = stand_in.received()

    assert len(received) == 2
    assert fake.waits == [1.0]
    assert (made[0].generation.attempts, made[0].generation.failure) == (
        2,
        StatusFailure(kind="status", status=429),
    )


def test_a_retry_after_past_the_cap_holds_the_call_charged_to_no_retry_and_is_said_once(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """A 429 carrying Retry-After 2 under --backoff-cap 1.5 --retries 0: the call is held rather than failed.

    The pause is said once on stderr with the seconds alone, waited out through the sleep, and the
    same request goes again and answers, two attempts and no retry spent.
    """

    def script(_body: dict[str, object], ordinal: int) -> Answer:
        if ordinal == 1:
            return Answer(status=429, headers={"Retry-After": "2"})
        return Answer()

    fake = FakeTime()
    with serving(script) as stand_in:
        units, setup = first_units(tmp_path / "out", stand_in.endpoint)
        made = generated(
            units, setup, calling_of(fake, retries=0, backoff=0.01, cap=1.5)
        )
        received = stand_in.received()

    assert len(received) == 2
    assert received[1].body == received[0].body
    assert fake.waits == [2.0]
    assert (made[0].generation.attempts, made[0].generation.failure) == (2, None)
    printed = capfd.readouterr()
    assert printed.err.count(HELD.format(seconds=2.0)) == 1
    assert "Retry-After" not in printed.out + printed.err


def test_every_call_waits_a_pause_out_once_a_hold_within_the_grain_joins_it_and_a_later_one_moves_it() -> (
    None
):
    """Among the calls of one run, no call sends before the latest reset.

    The call that took a hold and a call that reached the pause in effect both wait it out, a hold
    whose reset is within the grain of the deadline joins the pause and begins none, a hold whose
    reset has passed begins nothing, and a hold that moves the deadline while a call sleeps has it
    sleep the rest.
    """

    fake = FakeTime()
    calling = Calling(Retry(), sleep=fake.sleep, pause=Pause(now=fake.now))
    began = fake.now()
    order: list[object] = []

    async def holder() -> None:
        order.append(("began", calling.pause.take(began + 2)))
        await waited_out(calling)
        order.append(("sent", fake.now() - began))

    async def joiner() -> None:
        order.append(("joined", calling.pause.take(began + 2.5)))
        await waited_out(calling)
        order.append(("sent", fake.now() - began))

    async def sleeper() -> None:
        order.append(("began", calling.pause.take(fake.now() + 3)))
        await waited_out(calling)
        order.append(("sent", fake.now() - began))

    async def mover() -> None:
        # Gathered after the sleeper, which runs to its sleep first, so this take lands while it sleeps.
        order.append(("moved", calling.pause.take(fake.now() + 10)))

    async def scenario() -> None:
        await asyncio.gather(holder(), joiner())
        order.append(("passed", calling.pause.take(fake.now() - 1)))
        await asyncio.gather(sleeper(), mover())

    asyncio.run(scenario())

    assert order == [
        ("began", 2.0),
        ("joined", None),
        ("sent", 2.0),
        ("sent", 4.0),
        ("passed", None),
        ("began", 3.0),
        ("moved", 10.0),
        ("sent", 14.0),
    ]
    assert fake.waits == [2.0, 2.0, 3.0, 7.0]


def hold_first(retry_after: str) -> Script:
    """The first request held with `retry_after`, the second a plain 429, the rest answered."""

    def script(_body: dict[str, object], ordinal: int) -> Answer:
        if ordinal == 1:
            return Answer(status=429, headers={"Retry-After": retry_after})
        if ordinal == 2:
            return Answer(status=429)
        return Answer()

    return script


def retry_first(retry_after: str) -> Script:
    """The first request a plain 429, the second held with `retry_after` after 0.15 s, so the first's backoff runs into the pause, the rest answered."""

    def script(_body: dict[str, object], ordinal: int) -> Answer:
        if ordinal == 1:
            return Answer(status=429)
        if ordinal == 2:
            return Answer(status=429, headers={"Retry-After": retry_after}, delay=0.15)
        return Answer()

    return script


@pytest.mark.parametrize(
    ("order", "backoff", "cap", "retry_after", "held", "delay"),
    [(hold_first, 0.05, 0.1, 1, 0, 0.0), (retry_first, 0.9, 0.9, 2, 1, 0.15)],
    ids=["hold first", "retry first"],
)
def test_a_call_between_attempts_when_another_call_is_held_sends_nothing_before_the_reset(
    tmp_path: Path,
    order: Callable[[str], Script],
    backoff: float,
    cap: float,
    retry_after: int,
    held: int,
    delay: float,
) -> None:
    """Two units in flight under --parallel 2, one held by a Retry-After past the cap while the other is between attempts: every retry sent after the hold's answer arrives no sooner than the reset.

    In either order, the other unit's backoff within the cap, and both units answer.
    """

    with serving(order(str(retry_after))) as stand_in:
        units, setup = first_units(tmp_path / "out", stand_in.endpoint, 2)
        calling = Calling(Retry(retries=1, backoff=backoff, cap=cap, uniform=max))
        made = generated(units, setup, calling)
        received: list[Received] = stand_in.received()

    answered = received[held].at + delay
    retries = [
        sent
        for sent in received
        if sent.at > answered
        and any(first.body == sent.body and first.at < sent.at for first in received)
    ]
    arrivals = [round(sent.at - answered, 3) for sent in received]
    assert len(received) == 4, arrivals
    assert retries, arrivals
    assert all(sent.at >= answered + retry_after - 0.05 for sent in retries), arrivals
    assert [one.generation.failure for one in made] == [None, None]
    assert sorted(one.generation.attempts for one in made) == [2, 2]


@pytest.mark.parametrize("status", [403, 429, 503])
def test_a_retry_after_past_the_cap_holds_whatever_the_status(
    tmp_path: Path, status: int, capfd: pytest.CaptureFixture[str]
) -> None:
    """A Retry-After 9 under --backoff-cap 8 is a hold on a 403 as on a 429 or a 503, the worker's rule: the pause is waited out, said once, and the same request answers on its second attempt."""

    def script(_body: dict[str, object], ordinal: int) -> Answer:
        if ordinal == 1:
            return Answer(status=status, headers={"Retry-After": "9"})
        return Answer()

    fake = FakeTime()
    with serving(script) as stand_in:
        units, setup = first_units(tmp_path / "out", stand_in.endpoint)
        made = generated(units, setup, calling_of(fake, retries=0, backoff=0.01, cap=8))
        received = stand_in.received()

    assert len(received) == 2
    assert fake.waits == [9.0]
    assert (made[0].generation.attempts, made[0].generation.failure) == (2, None)
    assert capfd.readouterr().err.count(HELD.format(seconds=9.0)) == 1


def test_a_400_refusing_tool_choice_under_a_retry_after_past_the_cap_holds_first(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """A 400 naming tool_choice under a Retry-After 9 past --backoff-cap 8 holds the run as any status does, said once, and the request after the pause leaves tool_choice out with the tools still declared, charged to no retry."""

    def script(body: dict[str, object], _ordinal: int) -> Answer:
        if "tool_choice" in body:
            return Answer(
                status=400,
                error="tool_choice: 'none' is not a supported value",
                headers={"Retry-After": "9"},
            )
        return Answer()

    fake = FakeTime()
    with serving(script) as stand_in:
        units, setup = first_units(tmp_path / "out", stand_in.endpoint)
        made = generated(units, setup, calling_of(fake, retries=0, backoff=0.01, cap=8))
        received = stand_in.received()

    assert [("tool_choice" in r.body, "tools" in r.body) for r in received] == [
        (True, True),
        (False, True),
    ]
    assert fake.waits == [9.0]
    assert (made[0].generation.attempts, made[0].generation.failure) == (2, None)
    assert capfd.readouterr().err.count(HELD.format(seconds=9.0)) == 1


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_the_tool_choice_resend_keeps_the_retries_consumed_and_the_backoff_position(
    tmp_path: Path, api: str
) -> None:
    """Under --retries 1 the sequence 429, a 400 naming tool_choice, 429 stops as the 429 after three requests on either API.

    The resend without tool_choice is charged to no retry and grants none: the 429 before it spent
    the one retry, the 429 after it ends the call, and the one wait is the schedule's first.
    """

    def script(body: dict[str, object], ordinal: int) -> Answer:
        if ordinal == 2:
            assert "tool_choice" in body
            return Answer(
                status=400, error="tool_choice: 'none' is not a supported value"
            )
        if ordinal in (1, 3):
            return Answer(status=429)
        return Answer()

    fake = FakeTime()
    with serving(script) as stand_in:
        endpoint = Endpoint(
            stand_in.endpoint.base_url, stand_in.endpoint.api_key_env, api=api
        )
        units, setup = first_units(tmp_path / "out", endpoint)
        made = generated(units, setup, calling_of(fake, retries=1, backoff=0.01, cap=8))
        received = stand_in.received()

    assert ["tool_choice" in r.body for r in received] == [True, True, False]
    assert fake.waits == [0.01]
    assert (made[0].generation.attempts, made[0].generation.failure) == (
        3,
        StatusFailure(kind="status", status=429),
    )


def test_a_tool_choice_resend_that_meets_a_429_spends_the_retry_on_the_429_alone(
    tmp_path: Path,
) -> None:
    """Under --retries 1 the sequence a 400 naming tool_choice, 429, 200 answers on the third request: the resend is no retry, so the one retry is still there for the 429 behind it, after the schedule's first wait."""

    def script(body: dict[str, object], ordinal: int) -> Answer:
        if ordinal == 1:
            assert "tool_choice" in body
            return Answer(
                status=400, error="tool_choice: 'none' is not a supported value"
            )
        if ordinal == 2:
            return Answer(status=429)
        return Answer()

    fake = FakeTime()
    with serving(script) as stand_in:
        units, setup = first_units(tmp_path / "out", stand_in.endpoint)
        made = generated(units, setup, calling_of(fake, retries=1, backoff=0.01, cap=8))
        received = stand_in.received()

    assert ["tool_choice" in r.body for r in received] == [True, False, False]
    assert fake.waits == [0.01]
    assert (made[0].generation.attempts, made[0].generation.failure) == (3, None)


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_a_tool_choice_resend_waits_out_a_hold_another_call_began(
    tmp_path: Path, api: str
) -> None:
    """Two units in flight under --parallel 2: the first request answered is a 429 with a Retry-After 1 past --backoff-cap 0.1, the run's hold, and the other is a 400 naming tool_choice.

    The stand-in writes the 400 only once the run's pause stands on the client, so under no
    scheduling does the 400 land before the hold; the resend without tool_choice then leaves no
    sooner than the reset, as the held call's retry does, on either API, and both units answer.
    """

    answered = responses_document("a b", "stand-in-model-2026-01", 11, 3)
    calling = Calling(Retry(retries=1, backoff=0.05, cap=0.1, uniform=max))

    def script(body: dict[str, object], ordinal: int) -> Answer:
        if ordinal == 1:
            return Answer(status=429, headers={"Retry-After": "1"})
        if ordinal == 2:
            assert "tool_choice" in body
            give_up = time.monotonic() + 5
            while calling.pause.left() <= 0:
                assert time.monotonic() < give_up, "the hold never began"
                time.sleep(0.005)
            return Answer(
                status=400, error="tool_choice: 'none' is not a supported value"
            )
        return Answer(document=answered) if api == "responses" else Answer()

    with serving(script) as stand_in:
        endpoint = Endpoint(
            stand_in.endpoint.base_url, stand_in.endpoint.api_key_env, api=api
        )
        units, setup = first_units(tmp_path / "out", endpoint, 2)
        made = generated(units, setup, calling)
        received = stand_in.received()

    held_at = received[0].at
    arrivals = [round(sent.at - held_at, 3) for sent in received]
    assert ["tool_choice" in r.body for r in received] == [True, True, False, False], (
        arrivals
    )
    assert all(sent.at >= held_at + 1 - 0.05 for sent in received[2:]), arrivals
    assert [one.generation.failure for one in made] == [None, None]
    assert sorted(one.generation.attempts for one in made) == [2, 2]


def test_a_403_with_a_retry_after_within_the_cap_fails_at_once(tmp_path: Path) -> None:
    """A 403 is no status a retry mends: with a Retry-After within the cap it is stored as its status failure after the one attempt, nothing waited."""

    def script(_body: dict[str, object], ordinal: int) -> Answer:
        if ordinal == 1:
            return Answer(status=403, headers={"Retry-After": "1"})
        return Answer()

    fake = FakeTime()
    with serving(script) as stand_in:
        units, setup = first_units(tmp_path / "out", stand_in.endpoint)
        made = generated(units, setup, calling_of(fake, retries=2, backoff=0.01, cap=8))
        received = stand_in.received()

    assert len(received) == 1
    assert fake.waits == []
    assert (made[0].generation.attempts, made[0].generation.failure) == (
        1,
        StatusFailure(kind="status", status=403),
    )


def test_a_request_queued_for_a_token_when_a_pause_begins_waits_it_out_at_dispatch(
    tmp_path: Path,
) -> None:
    """Three units under --parallel 1, the first held by a 403 with Retry-After 2 past the cap while the other two queue for the one token: no request leaves after the hold's answer before the reset.

    The held call's retry and the queued first requests alike wait at dispatch, and every unit
    answers.
    """

    def script(_body: dict[str, object], ordinal: int) -> Answer:
        if ordinal == 1:
            return Answer(status=403, headers={"Retry-After": "2"})
        return Answer()

    one = RatePolicy(
        parallel=1,
        parallel_cap=1,
        retries=1,
        timeout_seconds=None,
        backoff_seconds=0.01,
        backoff_cap_seconds=0.1,
    )
    with serving(script) as stand_in:
        units, setup = first_units(tmp_path / "out", stand_in.endpoint, 3, rate=one)
        calling = Calling(Retry(retries=1, backoff=0.01, cap=0.1, uniform=max))
        made = generated(units, setup, calling)
        received = stand_in.received()

    answered = received[0].at
    arrivals = [round(sent.at - answered, 3) for sent in received]
    assert len(received) == 4, arrivals
    assert all(sent.at >= answered + 2 - 0.05 for sent in received[1:]), arrivals
    assert [one.generation.failure for one in made] == [None, None, None]


def test_each_answer_grows_the_calls_in_flight_by_one_toward_the_cap_and_a_429_halves_them() -> (
    None
):
    """The ramp under --parallel 2 --parallel-cap 5: four answers take the tokens to the cap and no further, three 429s halve them to one and no lower, and the next answer grows them again."""

    async def scenario() -> list[float]:
        ramp = Ramp(2, 5)
        tokens = [ramp.limiter.total_tokens]
        for _ in range(4):
            ramp.answered()
            tokens.append(ramp.limiter.total_tokens)
        for _ in range(3):
            ramp.limited()
            tokens.append(ramp.limiter.total_tokens)
        ramp.answered()
        tokens.append(ramp.limiter.total_tokens)
        return tokens

    assert asyncio.run(scenario()) == [2, 3, 4, 5, 5, 2, 1, 1, 2]


def test_the_calls_in_flight_grow_from_the_start_as_answers_arrive(
    tmp_path: Path,
) -> None:
    """Three units under --parallel 1 --parallel-cap 2 against a stand-in answering after half a second: the first request goes alone, and once it answers the other two leave together, under the second token the answer earned."""

    delay = 0.5
    two = RatePolicy(
        parallel=1,
        parallel_cap=2,
        retries=0,
        timeout_seconds=None,
        backoff_seconds=0.01,
        backoff_cap_seconds=0.1,
    )
    with serving(lambda _body, _ordinal: Answer(delay=delay)) as stand_in:
        units, setup = first_units(tmp_path / "out", stand_in.endpoint, 3, rate=two)
        made = generated(units, setup, Calling(Retry(retries=0)))
        received = stand_in.received()

    arrivals = [round(sent.at - received[0].at, 3) for sent in received]
    assert len(received) == 3, arrivals
    assert arrivals[1] >= delay - 0.05, arrivals
    assert arrivals[2] - arrivals[1] < delay / 2, arrivals
    assert [one.generation.failure for one in made] == [None, None, None]


def test_the_timeout_bounds_the_whole_attempt_not_each_read(tmp_path: Path) -> None:
    """--timeout 0.4 against a stand-in writing its 200 in four pieces 0.18 s apart, every gap within a read's patience and the whole past it: the attempt ends as the timeout kind at the deadline and is retried, two attempts and the failure stored.

    Under --timeout 2 the same answer arrives whole on the first attempt.
    """

    chunked = Answer(chunks=4, gap=0.18)
    bounded = RatePolicy(
        parallel=1,
        parallel_cap=1,
        retries=1,
        timeout_seconds=0.4,
        backoff_seconds=0.01,
        backoff_cap_seconds=0.1,
    )
    with serving(always(chunked)) as stand_in:
        units, setup = first_units(tmp_path / "out", stand_in.endpoint, rate=bounded)
        timed_out = generated(units, setup, Calling(Retry(retries=1, backoff=0.01)))
        received = len(stand_in.received())
        patient = bounded.model_copy(update={"timeout_seconds": 2.0})
        units, setup = first_units(tmp_path / "out", stand_in.endpoint, rate=patient)
        answered = generated(units, setup, Calling(Retry(retries=1, backoff=0.01)))

    assert received == 2
    assert (timed_out[0].generation.failure, timed_out[0].generation.attempts) == (
        PlainFailure(kind="timeout"),
        2,
    )
    assert (answered[0].generation.failure, answered[0].generation.attempts) == (
        None,
        1,
    )

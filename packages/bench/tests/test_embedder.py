"""The embed call against the hand-written data under tests/data/embed, without a network.

Each canned reply as its record byte for byte, the body the route receives byte for byte, the
vectors laid by the reply's indices and never its order, a whole number kept whole, a reply the
route shaped wrongly as the failed record in fixed words, a status the policy does not retry as
the failed record by the status, and nothing of a reply, a key or a base URL in any record.
"""

import asyncio
import json
import threading
from collections import Counter
from collections.abc import Iterable, Sequence

import httpx2
import pytest
from helpers.chat_route import (
    RETRY,
    Answer,
    Canned,
    Exchange,
    Route,
    StillClock,
    body_of,
    response_of,
)
from helpers.endpoint import BASE_URL, ENDPOINT, KEY_VARIABLE, PLANTED, TOKEN

from thirdviewbench.client import client_of
from thirdviewbench.contracts.classify import Failure
from thirdviewbench.contracts.embed import Embedding, EmbedRequest
from thirdviewbench.data.audit.call.chat import (
    BODY_NOT_JSON,
    EMPTY_BODY,
    OUTSIDE_SHAPE,
    Posting,
)
from thirdviewbench.data.build.embed.embedder import ROUTE, embedded
from thirdviewbench.workers import PACKAGE

DATA = PACKAGE / "tests" / "data" / "embed"
RESPONSES = DATA / "responses"
BODIES = DATA / "bodies"

# The model the posting names, which a request without its own goes to.
MODEL = "example-embedding-model"

# The three hand-written requests: one text, one text with its own model and a width, and three texts.
PLAIN_LINE, SIZED_LINE, THREE_LINE = (
    (DATA / "requests.jsonl").read_text(encoding="utf-8").splitlines()
)
PLAIN_REQUEST = EmbedRequest.model_validate_json(PLAIN_LINE)
SIZED_REQUEST = EmbedRequest.model_validate_json(SIZED_LINE)
THREE_REQUEST = EmbedRequest.model_validate_json(THREE_LINE)

# The records the canned replies must become, in the order of expected.jsonl: plain, sized, spent, held, three.
EXPECTED_LINES = (DATA / "expected.jsonl").read_text(encoding="utf-8").splitlines()
EXPECTED = [Embedding.model_validate_json(line) for line in EXPECTED_LINES]
PLAIN, SIZED, SPENT, HELD, THREE = EXPECTED

# The environment the client reads the key from.
ENV = {KEY_VARIABLE: TOKEN}

VECTOR = Canned("vector.json")
VECTOR_4 = Canned("vector-4.json")
SHUFFLED = Canned("three-shuffled.json")
NO_WAIT = {"retry-after": "0"}
RATE_LIMITED = Canned("rate-limited.json", 429, NO_WAIT)
UNAVAILABLE = Canned("unavailable.json", 503, NO_WAIT)
# An HTTP-date, so the record's reset instant is the date itself, the same on every clock.
HELD_429 = Canned(
    "rate-limited.json", 429, {"retry-after": "Fri, 01 Jan 2100 00:00:00 GMT"}
)
SIX_FAILURES = [UNAVAILABLE] * 6
PLANTED_REPLY = "the reply said: the vault code is 4242 and b.txt is 3 KB"

# The five exchanges expected.jsonl pins, in its order: the requests sent and the route's answers.
PINNED = [
    ([PLAIN_REQUEST], [VECTOR]),
    ([SIZED_REQUEST], [VECTOR_4]),
    ([PLAIN_REQUEST], SIX_FAILURES),
    ([PLAIN_REQUEST, PLAIN_REQUEST], [HELD_429, VECTOR]),
    ([THREE_REQUEST], [SHUFFLED]),
]


def outside(expected: Embedding) -> Embedding:
    """The failed record of the request `expected` answers, the route having answered outside its shape: no vector, no count, one call."""

    failure = Failure(
        kind="outside_schema", status=None, retry_after=None, message=OUTSIDE_SHAPE
    )

    return expected.model_copy(
        update={"vectors": [], "input_tokens": None, "attempts": 1, "failure": failure}
    )


def reply_in(file: str) -> dict[str, object]:
    """The canned reply `file` holds, parsed."""

    parsed: dict[str, object] = json.loads(
        (RESPONSES / file).read_text(encoding="utf-8")
    )
    return parsed


def answering(document: object) -> httpx2.Response:
    """A 200 whose body is `document` as JSON."""

    return httpx2.Response(200, json=document)


def with_usage(file: str, count: object) -> httpx2.Response:
    """The canned reply `file` holds with `count` as its usage's prompt_tokens."""

    reply = reply_in(file)
    usage = reply["usage"]
    assert isinstance(usage, dict)

    return answering({**reply, "usage": {**usage, "prompt_tokens": count}})


def with_indices(file: str, indices: Sequence[object]) -> httpx2.Response:
    """The canned reply `file` holds with each datum's index replaced, in the data list's order."""

    reply = reply_in(file)
    data = reply["data"]
    assert isinstance(data, list)
    replaced = [
        {**datum, "index": index} for datum, index in zip(data, indices, strict=True)
    ]

    return answering({**reply, "data": replaced})


# Each 200 the call reads by the route's shape: the data list's count, an index not each text's once, a bool or a fraction as an index, a value the record refuses, a width not the one asked, no data at all; and the replies that pass beside them.
ENVELOPES = [
    (PLAIN_REQUEST, Canned("data-two.json"), outside(PLAIN)),
    (THREE_REQUEST, Canned("three-gap.json"), outside(THREE)),
    (THREE_REQUEST, with_indices("three-shuffled.json", [2, 0, True]), outside(THREE)),
    (THREE_REQUEST, with_indices("three-shuffled.json", [2, 0, 0.5]), outside(THREE)),
    (THREE_REQUEST, with_indices("three-shuffled.json", [2, 0, 3]), outside(THREE)),
    (PLAIN_REQUEST, Canned("embedding-strings.json"), outside(PLAIN)),
    (PLAIN_REQUEST, Canned("usage-fraction.json"), outside(PLAIN)),
    (PLAIN_REQUEST, Canned("usage-negative.json"), outside(PLAIN)),
    (PLAIN_REQUEST, with_usage("vector.json", True), outside(PLAIN)),
    (PLAIN_REQUEST, with_usage("vector.json", False), outside(PLAIN)),
    (PLAIN_REQUEST, with_usage("vector.json", "8"), outside(PLAIN)),
    (PLAIN_REQUEST, with_usage("vector.json", "8.0"), outside(PLAIN)),
    (PLAIN_REQUEST, with_usage("vector.json", [8]), outside(PLAIN)),
    (SIZED_REQUEST, VECTOR, outside(SIZED)),
    (PLAIN_REQUEST, Canned("declined.json"), outside(PLAIN)),
    (PLAIN_REQUEST, answering([]), outside(PLAIN)),
    (PLAIN_REQUEST, Canned("empty-model.json"), PLAIN),
    (
        PLAIN_REQUEST,
        Canned("no-usage.json"),
        PLAIN.model_copy(update={"input_tokens": None}),
    ),
    (THREE_REQUEST, with_indices("three-shuffled.json", [2.0, 0.0, 1.0]), THREE),
    (PLAIN_REQUEST, with_usage("vector.json", 8.0), PLAIN),
    (SIZED_REQUEST, VECTOR_4, SIZED),
]
ENVELOPE_IDS = [
    "two embeddings where one text was sent",
    "an index twice, so one text has no embedding",
    "a bool as an index",
    "a fraction as an index",
    "an index past the texts",
    "an embedding of strings",
    "a fractional token count",
    "a negative token count",
    "true for a token count",
    "false for a token count",
    "a string for a token count",
    "a decimal string for a token count",
    "a list for a token count",
    "two numbers where four were asked",
    "an error object under a 200",
    "a list for a body",
    "an empty model field",
    "no usage",
    "whole-number indices spelt with a fraction",
    "a whole token count spelt with a fraction",
    "four numbers where four were asked",
]


def exchanged(
    answers: Iterable[Answer],
    requests: Sequence[EmbedRequest] = (PLAIN_REQUEST,),
    *,
    window: int = 1,
    stop: threading.Event | None = None,
) -> Exchange[Embedding | None]:
    """The requests answered through the route under the tests' model, retry settings and endpoint on a clock that waits for nothing, up to `window` at once, stopped when `stop` is set."""

    route = Route(list(answers), RESPONSES)
    still = StillClock()
    posting = Posting(
        MODEL,
        ENDPOINT,
        RETRY,
        still.clock(),
        stop or threading.Event(),
    )
    client = client_of(ENDPOINT, ENV, route.client())

    records = list(embedded(client, posting, requests, window, credentials=frozenset()))

    return Exchange(route.sent, records, still.sleeps)


def written(exchange: Exchange[Embedding | None]) -> str:
    """Every record of the exchange as the call writes it, one JSON line each."""

    return "\n".join(
        record.model_dump_json() for record in exchange.records if record is not None
    )


def test_each_canned_exchange_becomes_its_expected_record_byte_for_byte() -> None:
    """The five records expected.jsonl pins, hand-written as the bun worker wrote them, are the call's own bytes.

    The keys in the contract's order, the vectors laid by the reply's indices where the route
    listed them shuffled, a whole number written whole, the failure or the hold in the vectors'
    place, and the held instant whole.
    """

    records = [
        record.model_dump_json()
        for requests, answers in PINNED
        for record in exchanged(answers, requests).records
        if record is not None
    ]

    assert records == [
        EXPECTED_LINES[0],
        EXPECTED_LINES[1],
        EXPECTED_LINES[2],
        EXPECTED_LINES[3],
        EXPECTED_LINES[0],
        EXPECTED_LINES[4],
    ]
    assert [record.model_dump_json() for record in EXPECTED] == EXPECTED_LINES


@pytest.mark.parametrize(
    ("asked", "file", "answer", "expected"),
    [
        (PLAIN_REQUEST, "plain.json", VECTOR, PLAIN),
        (SIZED_REQUEST, "sized.json", VECTOR_4, SIZED),
        (THREE_REQUEST, "three.json", SHUFFLED, THREE),
    ],
    ids=["plain", "sized", "three"],
)
def test_the_body_the_route_receives_is_the_pinned_one_byte_for_byte_and_carries_no_encoding_format(
    asked: EmbedRequest, file: str, answer: Canned, expected: Embedding
) -> None:
    """The body the bun worker posted for each pinned request, hand-written under bodies/, is what the call posts to /embeddings under the base URL as given, byte for byte in its compact form.

    The texts as the input list, the posting's model or the request's own, the width as
    dimensions when asked, in the worker's key order, which the compact bytes pin, and nothing
    else: no encoding_format, so the route answers floats.
    """

    exchange = exchanged([answer], [asked])

    (sent,) = exchange.sent
    pinned = json.loads((BODIES / file).read_text(encoding="utf-8"))
    assert sent.method == "POST"
    assert str(sent.url) == f"{BASE_URL}{ROUTE}"
    assert sent.headers["authorization"] == f"Bearer {TOKEN}"
    assert body_of(sent) == pinned
    assert sent.content == json.dumps(pinned, separators=(",", ":")).encode()
    assert "encoding_format" not in body_of(sent)
    assert exchange.records == [expected]


@pytest.mark.parametrize(("asked", "answer", "expected"), ENVELOPES, ids=ENVELOPE_IDS)
def test_a_200_outside_the_route_shape_is_the_failed_record_in_fixed_words_and_the_lenient_shapes_pass(
    asked: EmbedRequest, answer: Answer, expected: Embedding
) -> None:
    """Each 200 outside the route's shape is the failed record in fixed words after one call: another count of data than texts, an index wrong in any way, strings for numbers, a count no whole number of zero or more, or a width not the one asked.

    A bool, a string or a list for the count is refused too, where a coercing read would count
    it. An empty model field, no usage and a whole index or count spelt with a fraction answer
    as the bun worker answered them, and the width asked passes.
    """

    exchange = exchanged([answer], [asked])

    assert exchange.records == [expected]
    assert len(exchange.sent) == 1


def test_a_status_the_policy_does_not_retry_is_the_failed_record_by_its_status_alone_with_nothing_of_the_route_text() -> (
    None
):
    """A 401 echoing the key and the base URL is the request's failed record by the status after one call.

    The bearer the route saw is the positive control, so the key was there to leak, and neither
    it, the base nor the planted text reaches the record.
    """

    denial = httpx2.Response(
        401,
        json={
            "error": {"message": f"invalid key {TOKEN} for {BASE_URL}: {PLANTED_REPLY}"}
        },
    )

    exchange = exchanged([denial])

    (record,) = exchange.records
    assert record is not None
    assert record.failure == Failure(
        kind="status",
        status=401,
        retry_after=None,
        message="the route answered with an HTTP status",
    )
    assert (record.vectors, record.input_tokens, record.attempts) == ([], None, 1)
    assert len(exchange.sent) == 1
    assert exchange.sent[0].headers["authorization"] == f"Bearer {TOKEN}"
    leaked = [text in written(exchange) for text in (PLANTED_REPLY, TOKEN, BASE_URL)]
    assert leaked == [False] * 3


def test_a_200_whose_body_is_not_json_or_is_empty_is_the_failed_record_in_fixed_words_nothing_of_the_body_in_it() -> (
    None
):
    """A 200 whose body is not JSON, the planted text inside it, and one with an empty body are each the request's failed record by the kind and the fixed words: nothing of the body reaches the record, and the run goes on to the next request."""

    not_json = httpx2.Response(
        200,
        content=f"nonsense {PLANTED_REPLY} {PLANTED}".encode(),
        headers={"content-type": "application/json"},
    )
    empty = httpx2.Response(
        200, content=b"", headers={"content-type": "application/json"}
    )

    exchange = exchanged(
        [not_json, empty, VECTOR], [PLAIN_REQUEST, PLAIN_REQUEST, PLAIN_REQUEST]
    )

    assert [
        (record.failure.kind, record.failure.message)
        for record in exchange.records[:2]
        if record is not None and record.failure is not None
    ] == [("not_json", BODY_NOT_JSON), ("empty_content", EMPTY_BODY)]
    assert exchange.records[2] == PLAIN
    assert [text in written(exchange) for text in (PLANTED_REPLY, PLANTED)] == [
        False,
        False,
    ]


def test_a_retried_status_then_an_answer_counts_two_attempts_and_six_spend_them_in_request_order() -> (
    None
):
    """A 429 then a 200 is the answered record after two calls; six 503s are the spent record; and a spent request in the middle keeps the order of the records around it, each under its own model."""

    retried = exchanged([RATE_LIMITED, VECTOR])
    around = exchanged(
        [VECTOR, *SIX_FAILURES, VECTOR], [PLAIN_REQUEST, SIZED_REQUEST, PLAIN_REQUEST]
    )

    assert retried.records == [PLAIN.model_copy(update={"attempts": 2})]
    assert around.records == [
        PLAIN,
        SPENT.model_copy(
            update={"id": "e-2", "requested_model": SIZED.requested_model}
        ),
        PLAIN,
    ]
    assert (len(retried.sent), len(around.sent)) == (2, 8)


def test_the_held_record_carries_the_reset_instant_whole_and_the_request_after_it_is_answered() -> (
    None
):
    """A Retry-After past the cap is the held record after one call, its reset the HTTP-date's instant written whole, and the next request is answered without a sleep."""

    exchange = exchanged([HELD_429, VECTOR], [PLAIN_REQUEST, PLAIN_REQUEST])

    assert exchange.records == [HELD, PLAIN]
    assert '"reset_at":4102444800}' in HELD.model_dump_json()
    assert exchange.sleeps == []


def first_text(request: httpx2.Request) -> str:
    """The first text of the request's input list, which names the request among three in flight."""

    body = json.loads(request.content)
    text: str = body["input"][0]

    return text


class DelayedRoute:
    """A route answering each of the three pinned requests by its first text after a short wait, the calls in flight at once counted, so a window's width shows as the peak."""

    def __init__(self) -> None:
        self.by_text = {
            PLAIN_REQUEST.texts[0]: VECTOR,
            SIZED_REQUEST.texts[0]: VECTOR_4,
            THREE_REQUEST.texts[0]: SHUFFLED,
        }
        self.sent: list[httpx2.Request] = []
        self.in_flight = 0
        self.peak = 0

    async def answer(self, request: httpx2.Request) -> httpx2.Response:
        """The canned answer for the request after the wait, the peak read while it waits."""

        self.sent.append(request)
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(0.02)
        finally:
            self.in_flight -= 1

        return response_of(self.by_text[first_text(request)], RESPONSES)

    def client(self) -> httpx2.AsyncClient:
        """The transport's client, for the SDK client to post through."""

        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.answer))


def test_requests_go_out_up_to_the_window_at_once_and_the_records_come_back_in_request_order() -> (
    None
):
    """Three requests under a window of two and under a window of one: the route sees two calls in flight at once under two and one under one, and every record comes in request order whatever the route's pace, each the record of its own request.

    The route answers each request by its first text, since two calls in flight post in either
    order; the models sent are read as a multiset for the same reason.
    """

    requests = [PLAIN_REQUEST, SIZED_REQUEST, THREE_REQUEST]
    peaks = []
    for window in (2, 1):
        route = DelayedRoute()
        posting = Posting(
            MODEL,
            ENDPOINT,
            RETRY,
            StillClock().clock(),
            threading.Event(),
        )
        client = client_of(ENDPOINT, ENV, route.client())

        records = list(
            embedded(client, posting, requests, window, credentials=frozenset())
        )

        assert records == [PLAIN, SIZED, THREE]
        assert Counter(
            json.loads(request.content)["model"] for request in route.sent
        ) == Counter([MODEL, MODEL, SIZED.requested_model])
        peaks.append(route.peak)

    assert peaks == [2, 1]


def test_a_stop_set_before_the_first_call_leaves_none_in_the_request_turn_and_posts_nothing() -> (
    None
):
    """Under a stop already set no request leaves the client: None stands in each request's turn, and the route saw no call."""

    stop = threading.Event()
    stop.set()

    exchange = exchanged([VECTOR, VECTOR], [PLAIN_REQUEST, SIZED_REQUEST], stop=stop)

    assert exchange.records == [None, None]
    assert exchange.sent == []

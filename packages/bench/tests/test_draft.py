"""The draft call against the hand-written data under tests/data/draft, without a network.

Each canned reply as its record byte for byte, the body the route receives byte for byte, each
kind of reply the model shaped wrongly as a shape failure in fixed words, the one fence shape
unwrapped before the parse, and the replies the call refuses by place and kind, nothing of a reply,
a key or a schema in any of them.
"""

import asyncio
import gc
import json
import logging
import threading
import traceback
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable

import httpx2
import pytest
from helpers.chat_route import RETRY, Canned, StillClock, body_of, response_of
from helpers.draft_route import (
    BODIES,
    ENV,
    EXPECTED,
    EXPECTED_LINES,
    FACTS_DRAFT,
    FACTS_LINE,
    FACTS_REQUEST,
    HELD,
    MODEL,
    NOT_JSON,
    REASONED,
    REASONED_REQUEST,
    REFUSED,
    RESPONSES,
    SPENT,
    TEXT_DRAFT,
    TEXT_REQUEST,
    exchanged,
    reply_in,
    saying,
    shaped,
    with_message,
)
from helpers.endpoint import BASE_URL, ENDPOINT, PLANTED, TOKEN
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from thirdviewbench.client import client_of
from thirdviewbench.contracts.draft import DraftFailure, DraftRequest
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.data.audit.chat import ROUTE, Posting, in_windows
from thirdviewbench.data.build.draft.draft import (
    OUTSIDE_SHAPE,
    UNRESOLVED_REFERENCE,
    RefusedRequestError,
    drafted,
)

TEXT = Canned("text.json")
FACTS = Canned("facts.json")
NO_WAIT = {"retry-after": "0"}
RATE_LIMITED = Canned("rate-limited.json", 429, NO_WAIT)
UNAVAILABLE = Canned("unavailable.json", 503)
# An HTTP-date, so the record's reset instant is the date itself, the same on every clock.
HELD_429 = Canned(
    "rate-limited.json", 429, {"retry-after": "Fri, 01 Jan 2100 00:00:00 GMT"}
)
SIX_FAILURES = [UNAVAILABLE] * 6
FENCE = "```"
ILL_FORMED = "the reply carries an ill-formed string, a lone surrogate"
NO_TEXT = "the reply has no text"
REFUSAL_WORDS = "the reply is a refusal"
REPLY_NOT_JSON = "the reply is not JSON"
OUTSIDE_SCHEMA = "the reply is outside its schema"
PLANTED_REPLY = "the reply said: the vault code is 4242 and b.txt is 3 KB"
FACTS_SCHEMA = {
    "$id": "urn:example:facts",
    "type": "object",
    "properties": {"facts": {"type": "array", "items": {"type": "string"}}},
    "required": ["facts"],
    "additionalProperties": False,
}

# The eight exchanges expected.jsonl pins, in its order: the requests sent and the route's answers.
PINNED = [
    ([TEXT_REQUEST], [TEXT]),
    ([FACTS_REQUEST], [FACTS]),
    ([FACTS_REQUEST], [Canned("not-json.json")]),
    ([FACTS_REQUEST], [Canned("wrong-shape.json")]),
    ([TEXT_REQUEST], [Canned("refusal.json")]),
    ([TEXT_REQUEST], SIX_FAILURES),
    ([REASONED_REQUEST], [TEXT]),
    ([TEXT_REQUEST, TEXT_REQUEST], [HELD_429, TEXT]),
]

# Each kind of reply the model shaped wrongly, and what the record says of it: the fixed words, the canned text's UTF-8 bytes counted by hand and what it opens with, nothing of the reply in it; and the replies that pass beside them.
SHAPES = [
    (
        "lone-surrogate-json.json",
        FACTS_REQUEST,
        shaped(NOT_JSON, ILL_FORMED, 21, "a brace"),
    ),
    (
        "paired-surrogate-json.json",
        FACTS_REQUEST,
        FACTS_DRAFT.model_copy(
            update={
                "text": '{"facts": ["\\ud83d\\ude00"]}',
                "parsed": {"facts": ["\U0001f600"]},
                "output_tokens": 6,
            }
        ),
    ),
    (
        "lone-surrogate-text.json",
        TEXT_REQUEST,
        shaped(REFUSED, ILL_FORMED, 8, "a letter"),
    ),
    (
        "lone-surrogate-key.json",
        FACTS_REQUEST,
        shaped(NOT_JSON, ILL_FORMED, 26, "a brace"),
    ),
    (
        "lone-surrogate-refusal.json",
        TEXT_REQUEST,
        shaped(REFUSED, ILL_FORMED, 0, "nothing"),
    ),
    ("refusal-lines.json", TEXT_REQUEST, REFUSED),
    ("refusal-cr.json", TEXT_REQUEST, REFUSED),
    ("empty-refusal.json", TEXT_REQUEST, TEXT_DRAFT),
    ("content-null.json", TEXT_REQUEST, shaped(REFUSED, NO_TEXT, 0, "nothing")),
    ("content-empty.json", TEXT_REQUEST, shaped(REFUSED, NO_TEXT, 0, "nothing")),
    # Seventy-nine letters, a four-byte emoji and a letter: 81 characters, 84 bytes.
    (
        "long-not-json.json",
        FACTS_REQUEST,
        shaped(NOT_JSON, REPLY_NOT_JSON, 84, "a letter"),
    ),
]

# Each 200 outside the route's own shape, which no record carries, by its canned file and the words the refusal says.
ENVELOPES = [
    ("message-string.json", OUTSIDE_SHAPE),
    ("content-array.json", OUTSIDE_SHAPE),
    ("no-choices.json", "the reply has no choices"),
    ("no-model.json", OUTSIDE_SHAPE),
    ("message-array.json", OUTSIDE_SHAPE),
    ("choices-object.json", OUTSIDE_SHAPE),
]


def with_schema(schema: object, request_id: str = "c-1") -> DraftRequest:
    """The facts request with `schema` in place of its own, under `request_id`."""

    return DraftRequest.model_validate(
        {**json.loads(FACTS_LINE), "id": request_id, "schema": schema}
    )


def no_unretrieved(caplog: pytest.LogCaptureFixture) -> None:
    """Assert that no task left the window with an exception unretrieved, which asyncio logs as an error at collection with the traceback and whatever it quotes."""

    gc.collect()
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == "asyncio" and record.levelno >= logging.ERROR
    ] == []


def test_each_canned_exchange_becomes_its_expected_record_byte_for_byte() -> None:
    """The eight records expected.jsonl pins, hand-written as the bun worker wrote them, are the call's own bytes.

    The keys in the contract's order, the parsed JSON beside the text, the failure or the hold in
    the answer's place, and the held instant whole.
    """

    written = [
        record.model_dump_json()
        for requests, answers in PINNED
        for record in exchanged(answers, requests).records
        if record is not None
    ]

    assert written == [
        EXPECTED_LINES[0],
        EXPECTED_LINES[1],
        EXPECTED_LINES[2],
        EXPECTED_LINES[3],
        EXPECTED_LINES[4],
        EXPECTED_LINES[5],
        EXPECTED_LINES[6],
        EXPECTED_LINES[7],
        EXPECTED_LINES[0],
    ]
    assert [record.model_dump_json() for record in EXPECTED] == EXPECTED_LINES


@pytest.mark.parametrize(
    ("asked", "file", "answer", "expected"),
    [
        (TEXT_REQUEST, "text.json", TEXT, TEXT_DRAFT),
        (FACTS_REQUEST, "facts.json", FACTS, FACTS_DRAFT),
        (REASONED_REQUEST, "reasoned.json", TEXT, REASONED),
    ],
    ids=["text", "facts", "reasoned"],
)
def test_the_body_the_route_receives_is_the_pinned_one_byte_for_byte_and_carries_no_seed_or_response_format(
    asked: DraftRequest, file: str, answer: Canned, expected: object
) -> None:
    """The body the bun worker posted for each pinned request, captured under bodies/, is what the call posts.

    The messages as given, the posting's model or the request's own, the cap as
    max_completion_tokens and reasoning_effort when named, in the worker's key order, and
    nothing else: no temperature, since every call samples at the model's default.
    """

    exchange = exchanged([answer], [asked])

    (sent,) = exchange.sent
    pinned = (BODIES / file).read_text(encoding="utf-8")
    assert sent.method == "POST"
    assert str(sent.url) == f"{BASE_URL}{ROUTE}"
    assert sent.headers["authorization"] == f"Bearer {TOKEN}"
    assert json.dumps(body_of(sent), indent=2) + "\n" == pinned
    assert (
        sent.content == json.dumps(json.loads(pinned), separators=(",", ":")).encode()
    )
    assert exchange.records == [expected]


@pytest.mark.parametrize(
    ("file", "asked", "expected"), SHAPES, ids=[s[0] for s in SHAPES]
)
def test_each_reply_the_model_shaped_wrongly_is_a_shape_failure_in_fixed_words_and_the_rest_pass(
    file: str, asked: DraftRequest, expected: object
) -> None:
    """A lone surrogate in the content, a key, the refusal or the JSON, a refusal of any lines, and a null or empty content with no refusal are each the failed record of kind shape in fixed words.

    A paired surrogate is answered with the character whole, and an empty refusal beside a
    content is no refusal.
    """

    assert exchanged([Canned(file)], [asked]).records == [expected]


def test_a_retried_status_then_an_answer_counts_two_attempts_and_six_spend_them_in_request_order() -> (
    None
):
    """A 429 then a 200 is the answered record after two calls; six 503s are the spent record; and a spent request in the middle keeps the order of the records around it."""

    retried = exchanged([RATE_LIMITED, TEXT])
    around = exchanged(
        [TEXT, *SIX_FAILURES, TEXT], [TEXT_REQUEST, FACTS_REQUEST, TEXT_REQUEST]
    )

    assert retried.records == [TEXT_DRAFT.model_copy(update={"attempts": 2})]
    assert around.records == [
        TEXT_DRAFT,
        SPENT.model_copy(update={"id": "c-1"}),
        TEXT_DRAFT,
    ]
    assert (len(retried.sent), len(around.sent)) == (2, 8)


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
    written = record.model_dump_json()
    assert record.failure == DraftFailure(
        kind="status",
        status=401,
        retry_after=None,
        message="the route answered with an HTTP status",
        reply_bytes=None,
        opening=None,
    )
    assert (record.attempts, len(exchange.sent)) == (1, 1)
    assert exchange.sent[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert [text in written for text in (PLANTED_REPLY, TOKEN, BASE_URL)] == [False] * 3


def test_a_refusal_and_a_non_json_reply_are_recorded_in_fixed_words_never_the_reply_text() -> (
    None
):
    """A refusal and a text echoing the key and the base URL leave neither in the record: the refusal is the shape failure in its words, the non-JSON text under a schema the not-JSON one.

    A refusal beside a content counts the content's figures, nothing of the refusal's text.
    """

    echo = f"invalid key {TOKEN} for {BASE_URL}: {PLANTED_REPLY}"
    refusing = with_message(
        "text.json", {"role": "assistant", "content": None, "refusal": echo}
    )
    refusing_beside = with_message(
        "text.json", {"role": "assistant", "content": "yes", "refusal": echo}
    )

    exchange = exchanged(
        [refusing, saying("facts.json", echo), refusing_beside],
        [TEXT_REQUEST, FACTS_REQUEST, TEXT_REQUEST],
    )

    written = "\n".join(
        record.model_dump_json() for record in exchange.records if record is not None
    )
    assert exchange.records == [
        REFUSED,
        shaped(NOT_JSON, REPLY_NOT_JSON, len(echo.encode()), "a letter"),
        shaped(REFUSED, REFUSAL_WORDS, 3, "a letter"),
    ]
    assert [text in written for text in (PLANTED_REPLY, TOKEN, BASE_URL)] == [False] * 3


def test_a_reply_fenced_whole_under_a_schema_is_parsed_as_its_bare_json_the_text_kept_while_a_sentence_before_the_fence_is_not_json() -> (
    None
):
    """The one repair the chat route makes, shared with the classify call: a whole-reply fence is unwrapped before the parse and the text stays as it came; a sentence before the fence leaves the reply not JSON."""

    bare = FACTS_DRAFT.text
    fenced = f"{FENCE}json\n{bare}\n{FENCE}\n"
    prefaced = f"Here is my answer.\n{FENCE}json\n{bare}\n{FENCE}"

    exchange = exchanged(
        [saying("facts.json", fenced), saying("facts.json", prefaced)],
        [FACTS_REQUEST, FACTS_REQUEST],
    )

    assert exchange.records == [
        FACTS_DRAFT.model_copy(update={"text": fenced}),
        shaped(NOT_JSON, REPLY_NOT_JSON, len(prefaced.encode()), "a letter"),
    ]


def test_a_reply_outside_its_schema_names_no_pointer_into_it_and_an_empty_object_satisfies_no_required_key() -> (
    None
):
    """A fenced reply whose planted key is a property name under additionalProperties is the shape failure in fixed words, nothing of the key in the record.

    Under a schema requiring a key named constructor an empty object is outside it, judged by
    its own keys.
    """

    planted = f'{FENCE}json\n{{"facts": [], "{PLANTED}": 1}}\n{FENCE}'
    requiring = with_schema(
        {
            "type": "object",
            "properties": {"constructor": {"type": "string"}},
            "required": ["constructor"],
        }
    )

    exchange = exchanged(
        [saying("facts.json", planted), Canned("empty-object.json")],
        [with_schema(FACTS_SCHEMA), requiring],
    )

    written = "\n".join(
        record.model_dump_json() for record in exchange.records if record is not None
    )
    assert exchange.records == [
        shaped(NOT_JSON, OUTSIDE_SCHEMA, len(planted.encode()), "a fence"),
        shaped(NOT_JSON, OUTSIDE_SCHEMA, 2, "a brace"),
    ]
    assert PLANTED not in written


@pytest.mark.parametrize(("file", "words"), ENVELOPES, ids=[e[0] for e in ENVELOPES])
def test_a_200_outside_the_route_shape_is_refused_by_the_request_position_and_fixed_words_the_records_before_it_yielded(
    file: str, words: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A message that is a string or an array, a content that is an array of parts, no choices, no model name and choices as an object are each outside the route's own shape.

    The record has no kind for the route's fault: the call refuses the request by its position
    and the fixed words, after the records before it, and leaves nothing unretrieved in the window.
    """

    caplog.set_level(logging.ERROR, logger="asyncio")

    with pytest.raises(RefusedRequestError) as refused:
        list(exchanged([TEXT, Canned(file)], [TEXT_REQUEST, TEXT_REQUEST]).records)

    assert str(refused.value) == f"request 2: {words}"
    assert (refused.value.line, refused.value.words) == (2, words)
    del refused
    no_unretrieved(caplog)


def test_a_200_whose_body_is_not_json_or_is_empty_is_refused_in_fixed_words_nothing_of_the_body_in_them() -> (
    None
):
    """A 200 whose body is not JSON, the planted text inside it, and one with an empty body are each refused by the position and the fixed words: nothing of the body, which the parser's error would quote, reaches the refusal or its cause."""

    not_json = httpx2.Response(
        200,
        content=f"nonsense {PLANTED_REPLY}".encode(),
        headers={"content-type": "application/json"},
    )
    empty = httpx2.Response(
        200, content=b"", headers={"content-type": "application/json"}
    )

    said = []
    for answer in (not_json, empty):
        with pytest.raises(RefusedRequestError) as refused:
            list(exchanged([answer]).records)
        printed = "".join(traceback.format_exception(refused.value))
        said.append((str(refused.value), PLANTED_REPLY in printed))

    assert said == [
        ("request 1: the route answered with a body that is not JSON", False),
        ("request 1: the route answered with an empty body", False),
    ]


def test_a_reply_schema_that_does_not_compile_is_refused_by_the_request_contract_before_any_call_without_its_text() -> (
    None
):
    """A reply schema that is no draft 2020-12 schema fails the request's contract, so no call is paid for a reply nothing could check.

    The fault names the field and the fixed words; the schema's own text, the planted key in
    it, is not in the message.
    """

    with pytest.raises(RefusalError) as refused:
        with_schema({"type": PLANTED})

    (problem,) = refused.value.error.errors()
    assert (problem["loc"], problem["msg"]) == (
        ("schema",),
        "Value error, the schema does not compile",
    )
    assert PLANTED not in problem["msg"]


def test_a_schema_reference_within_the_schema_resolves_while_one_to_a_schema_nothing_provides_is_refused_after_the_call() -> (
    None
):
    """A $ref into the schema's own $defs validates the reply; a $ref to an id another request's schema declared resolves for neither, since each validates on its own.

    That one is refused by the position and the fixed words once the reply is read, the call
    made: the schema check cannot see an unresolved reference.
    """

    own = with_schema(
        {
            "$defs": {"facts": FACTS_SCHEMA["properties"]},
            "type": "object",
            "properties": {"facts": {"$ref": "#/$defs/facts/facts"}},
            "required": ["facts"],
            "additionalProperties": False,
        }
    )
    foreign = with_schema({"$ref": FACTS_SCHEMA["$id"]}, "c-3")

    resolved = exchanged([FACTS], [own])
    with pytest.raises(RefusedRequestError) as refused:
        list(exchanged([FACTS, FACTS], [with_schema(FACTS_SCHEMA), foreign]).records)

    assert resolved.records == [FACTS_DRAFT]
    assert str(refused.value) == f"request 2: {UNRESOLVED_REFERENCE}"


def test_a_reply_nested_past_the_depth_a_record_writes_is_refused_by_the_request_position_once_the_schema_passed() -> (
    None
):
    """A reply 254 containers deep under a schema that accepts anything passes the loader's bound and the schema, and fails the record's own bound at construction: the route's fault, refused by the request's position and the fixed words.

    Nothing of the reply or the record's refusal is in the words, and one container shallower
    is the answered record. The record's construction had left the reading's handler once, so
    its refusal escaped with its own text in place of the position.
    """

    anything = with_schema({})
    within = "[" * 253 + "]" * 253

    shallow = exchanged([saying("facts.json", within)], [anything])
    with pytest.raises(RefusedRequestError) as refused:
        list(exchanged([saying("facts.json", f"[{within}]")], [anything]).records)

    (record,) = shallow.records
    assert record is not None
    assert (record.text, record.failure) == (within, None)
    assert str(refused.value) == f"request 1: {OUTSIDE_SHAPE}"


def test_requests_go_out_up_to_the_window_at_once_and_the_records_come_back_in_request_order() -> (
    None
):
    """Three requests under a window of two: every record in request order whatever the route's pace, each the record of its own request.

    The route answers each request by its content, since two calls in flight post in either
    order; the models sent are read as a multiset for the same reason.
    """

    route = NamedRoute({"a": [TEXT], "b": [FACTS], "c": [TEXT]})
    requests = [TEXT_REQUEST, FACTS_REQUEST, REASONED_REQUEST]
    posting = Posting(
        MODEL,
        ENDPOINT,
        RETRY,
        StillClock().clock(),
        threading.Event(),
        credentials=frozenset(),
    )
    client = client_of(ENDPOINT, ENV, route.client())

    records = list(drafted(client, posting, requests, 2))

    assert records == [TEXT_DRAFT, FACTS_DRAFT, REASONED]
    assert Counter(json.loads(sent.content)["model"] for sent in route.sent) == Counter(
        [MODEL, MODEL, "example-reasoner"]
    )


def test_the_held_record_carries_the_reset_instant_whole_and_the_request_after_it_is_answered() -> (
    None
):
    """A Retry-After past the cap is the held record after one call, its reset the HTTP-date's instant written whole, and the next request is answered."""

    exchange = exchanged([HELD_429, TEXT], [TEXT_REQUEST, TEXT_REQUEST])

    assert exchange.records == [HELD, TEXT_DRAFT]
    assert '"reset_at":4102444800}' in HELD.model_dump_json()
    assert exchange.sleeps == []


def test_the_reply_model_and_usage_reach_the_record_as_the_route_reports_them() -> None:
    """The record's model is the reply's, not the posting's, and the usage its counts; the canned reply's, read back."""

    reply = reply_in("text.json")

    (record,) = exchanged([TEXT]).records

    assert record is not None
    assert (record.model, record.input_tokens, record.output_tokens) == (
        reply["model"],
        30,
        12,
    )
    assert record.requested_model == MODEL


def test_a_reply_schema_refusal_shows_no_input_value_in_its_text_or_its_traceback() -> (
    None
):
    """The contract hides a refused request's input, so the schema's own text, long and the caller's, reaches neither str() of the refusal nor its formatted traceback: the field and the fixed words alone."""

    with pytest.raises(RefusalError) as refused:
        with_schema({"type": PLANTED, "properties": {PLANTED: {}}})

    said = str(refused.value)
    printed = "".join(traceback.format_exception(refused.value))
    assert said == "schema: value_error"
    assert "the schema does not compile" in refused.value.error.errors()[0]["msg"]
    assert PLANTED not in said
    assert PLANTED not in printed


def test_a_foreign_schema_reference_is_refused_without_a_retrieval_over_the_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A $ref to an https id another party could serve is refused by the position and the fixed words after the call, and nothing is fetched.

    The validator's registry retrieves nothing, where the library's default registry would fetch
    the id over the network and a reachable schema would answer the request. The control:
    urllib's opener, which that default registry calls, counts its calls and sees none.
    """

    import urllib.request

    fetched: list[str] = []

    def fetching(url: object, *_args: object, **_kwargs: object) -> object:
        fetched.append(str(url))
        raise AssertionError("a retrieval was attempted")

    monkeypatch.setattr(urllib.request, "urlopen", fetching)
    foreign = with_schema({"$ref": "https://schemas.example/facts"}, "c-4")

    with pytest.raises(RefusedRequestError) as refused:
        list(exchanged([FACTS], [foreign]).records)

    assert str(refused.value) == f"request 1: {UNRESOLVED_REFERENCE}"
    assert fetched == []


def test_a_model_name_with_a_lone_surrogate_is_the_ill_formed_shape_failure_not_a_record_no_sink_takes() -> (
    None
):
    """A reply naming its model with a lone surrogate would pass into a record whose JSON no UTF-8 sink takes; the reading holds the model's name to the same rule as the text and the refusal."""

    reply = reply_in("text.json")
    naming = httpx2.Response(
        200,
        content=json.dumps({**reply, "model": "example-model-\ud800"}).encode(),
        headers={"content-type": "application/json"},
    )

    exchange = exchanged([naming])

    assert exchange.records == [shaped(REFUSED, ILL_FORMED, 51, "a letter")]


@pytest.mark.parametrize(
    ("code_point", "schema_takes", "contract_takes"),
    [("\u0085", False, False), ("\u001c", False, True), ("\ufeff", True, True)],
    ids=["U+0085", "U+001C", "U+FEFF"],
)
def test_the_three_code_points_the_regex_engines_part_on_read_as_the_schema_and_the_contract_each_say(
    code_point: str, schema_takes: bool, contract_takes: bool
) -> None:
    """Python's re, which jsonschema reads a pattern with, pydantic's engine behind the contract's NonEmpty, and ECMAScript's class the retired worker read, part at U+0085, U+001C and U+FEFF.

    A reply whose string is one of them alone passes or fails the pipeline's non-blank pattern as
    Python's re says, and the contract's is_blank() reads NonEmpty's own verdict, so a boundary
    and the contract never differ on a candidate.
    """

    from thirdviewbench.contracts.root import NON_EMPTY, is_blank
    from thirdviewbench.data.build.draft.prompts import NON_BLANK_TEXT

    schema = Draft202012Validator(NON_BLANK_TEXT)
    try:
        NON_EMPTY.validate_python(code_point)
        accepted = True
    except ValidationError:
        accepted = False

    assert schema.is_valid(code_point) is schema_takes
    assert (accepted, not is_blank(code_point)) == (contract_takes, contract_takes)


def test_a_refusal_with_others_in_flight_drains_the_window_so_every_answer_paid_for_comes_in_its_turn() -> (
    None
):
    """Three requests in flight, the second refused by the route's shape once the two others have posted: the first's record comes, None stands in the refused one's turn, the third's record comes in its own, and the refusal is raised after them.

    Before, the window's cleanup discarded the third's finished record.
    """

    route = NamedRoute(
        {"a": [TEXT], "b": [Canned("message-string.json")], "c": [TEXT]}, held="b"
    )
    requests = [TEXT_REQUEST, FACTS_REQUEST, REASONED_REQUEST]
    still = StillClock()
    posting = Posting(
        MODEL,
        ENDPOINT,
        RETRY,
        still.clock(),
        threading.Event(),
        credentials=frozenset(),
    )
    client = client_of(ENDPOINT, ENV, route.client())
    records: list[object] = []
    drafting = drafted(client, posting, requests, 3)

    with pytest.raises(RefusedRequestError) as refused:
        while True:
            records.append(next(drafting))

    assert records == [TEXT_DRAFT, None, REASONED]
    assert str(refused.value) == f"request 2: {OUTSIDE_SHAPE}"
    assert refused.value.request is requests[1]
    assert sorted(route.posts) == ["a", "b", "c"]


def test_a_refusal_behind_a_pending_head_stops_the_window_from_pulling_more_while_the_head_still_drains() -> (
    None
):
    """Four requests under a window of three, the first answered at once, the second sleeping and the third refused at once while the fourth waits to be pulled: the fourth is never sent.

    The records come as [the first's, the second's, None] in request order and the refusal is
    raised after them, since the window stops pulling the moment a call in flight has refused.

    Before, the window read a refusal only when its request reached the head, so a request
    behind a sleeping head was posted after another had already refused.
    """

    events: list[str] = []

    async def handle(request: str, line: int) -> str:
        events.append(f"sent {request}")
        if request == "b":
            await asyncio.sleep(0.05)
        if request == "c":
            events.append("refused c")
            raise RefusedRequestError(TEXT_REQUEST, line, OUTSIDE_SHAPE)
        return request

    requests = ["a", "b", "c", "d"]
    records: list[str | None] = []
    windowed_records = in_windows(requests, handle, 3)

    with pytest.raises(RefusedRequestError) as refused:
        while True:
            records.append(next(windowed_records))

    assert records == ["a", "b", None]
    assert refused.value.line == 3
    assert events == ["sent a", "sent b", "sent c", "refused c"]


def request_name(request: httpx2.Request) -> str:
    """Which of three requests in flight `request` posts, a, b and c in request order: the reply's cap marks the text request, the reasoner's model the reasoned one, the facts request is the plain third."""

    body = json.loads(request.content)
    if "max_completion_tokens" in body:
        return "a"

    return "c" if body["model"] == "example-reasoner" else "b"


def noting(refused: threading.Event) -> type[RefusedRequestError]:
    """A RefusedRequestError that sets `refused` the moment it is raised, put in the module's place by a pin that orders another call's step after a refusal."""

    class NotedError(RefusedRequestError):
        def __init__(self, request: DraftRequest, line: int, words: str) -> None:
            super().__init__(request, line, words)
            refused.set()

    return NotedError


class NamedRoute:
    """A route for the three requests TEXT_REQUEST, FACTS_REQUEST and REASONED_REQUEST in flight at once, answering each by the request rather than by arrival, since a fresh client's first calls post in no fixed order.

    The answer named `held` waits until the two other requests have posted and every event in
    `until` is set, so the order a pin needs between the calls is the route's doing, never the
    loop's luck.
    """

    def __init__(
        self,
        answers: dict[str, list[Canned]],
        held: str | None = None,
        until: Iterable[threading.Event] = (),
    ) -> None:
        self.answers = answers
        self.held = held
        self.until = list(until)
        self.posts: list[str] = []
        self.sent: list[httpx2.Request] = []
        self.posted = {name: threading.Event() for name in "abc"}

    def others_ready(self, name: str) -> bool:
        """Whether the two other requests have posted and every event waited for is set, waited for off the loop."""

        waited = [event for other, event in self.posted.items() if other != name]
        return all(event.wait(5) for event in [*waited, *self.until])

    async def answer(self, request: httpx2.Request) -> httpx2.Response:
        """The next canned answer for the request, the held one once the others are ready."""

        name = request_name(request)
        self.posts.append(name)
        self.sent.append(request)
        self.posted[name].set()
        if name == self.held and not await asyncio.to_thread(self.others_ready, name):
            return httpx2.Response(400, text="the other requests never came")

        return response_of(self.answers[name].pop(0), RESPONSES)

    def client(
        self, before_send: Callable[[httpx2.Request], Awaitable[None]] | None = None
    ) -> httpx2.AsyncClient:
        """The transport's client, for the SDK client to post through, `before_send` among its request hooks when given, ahead of the hook the client's home adds."""

        hooks = {"request": [before_send]} if before_send is not None else {}
        return httpx2.AsyncClient(
            transport=httpx2.MockTransport(self.answer), event_hooks=hooks
        )


def test_a_settled_refusal_halts_the_retries_pending_in_flight_and_keeps_every_answer_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three requests under a window of three: the first answered, the second answered 503 and its retry's sleep held until the third's refusal is raised, the third's answer held until the second sleeps: the second is posted once, never again.

    The records come as [the first's, None, None], the refusal is raised after them, and the
    route saw three calls, one per request. The refusal is noted the moment it is raised, which
    settles the third's call in the same step of the loop. The control beside this test answers
    the third at once, and the second's retry posts.

    Before, a settled refusal stopped new pulls alone, and the second's retry posted after it.
    """

    sleeping = threading.Event()
    refused = threading.Event()

    def until_refused(_stop: threading.Event) -> None:
        sleeping.set()
        refused.wait(5)

    monkeypatch.setattr(
        "thirdviewbench.data.build.draft.draft.RefusedRequestError", noting(refused)
    )
    route = NamedRoute(
        {"a": [TEXT], "b": [UNAVAILABLE, FACTS], "c": [Canned("message-string.json")]},
        held="c",
        until=[sleeping],
    )
    still = StillClock(until_refused)
    posting = Posting(
        MODEL,
        ENDPOINT,
        RETRY,
        still.clock(),
        threading.Event(),
        credentials=frozenset(),
    )
    client = client_of(ENDPOINT, ENV, route.client())
    requests = [TEXT_REQUEST, FACTS_REQUEST, REASONED_REQUEST]
    records: list[object] = []
    drafting = drafted(client, posting, requests, 3)

    with pytest.raises(RefusedRequestError) as refusal:
        while True:
            records.append(next(drafting))

    assert records == [TEXT_DRAFT, None, None]
    assert str(refusal.value) == f"request 3: {OUTSIDE_SHAPE}"
    assert sorted(route.posts) == ["a", "b", "c"]
    assert len(still.sleeps) == 1


def test_a_retry_pending_in_flight_posts_while_no_call_in_the_window_has_refused() -> (
    None
):
    """The control beside the halted retry: the same three requests under a window of three, the third answered at once: the second's retry posts, four calls in all, and the three records come in request order."""

    route = NamedRoute({"a": [TEXT], "b": [UNAVAILABLE, FACTS], "c": [TEXT]})
    still = StillClock()
    posting = Posting(
        MODEL,
        ENDPOINT,
        RETRY,
        still.clock(),
        threading.Event(),
        credentials=frozenset(),
    )
    client = client_of(ENDPOINT, ENV, route.client())
    requests = [TEXT_REQUEST, FACTS_REQUEST, REASONED_REQUEST]

    records = list(drafted(client, posting, requests, 3))

    assert records == [
        TEXT_DRAFT,
        FACTS_DRAFT.model_copy(update={"attempts": 2}),
        REASONED,
    ]
    assert sorted(route.posts) == ["a", "b", "b", "c"]
    assert len(still.sleeps) == 1


def test_a_request_not_yet_sent_when_a_refusal_settles_never_leaves_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three requests under a window of three, the first refused at once, the two others held at the client's door, past the SDK's entry and before their send, until the refusal is raised: neither reaches the transport.

    The records are [None, None, None], the refusal is raised after them, and the route saw one
    call. The hold is a request hook of the test's own, registered ahead of the client's: it
    stands for the SDK's wait for its platform header, a thread hop a fresh client makes before
    its first sends, after which a settled refusal found the sends still to come.

    Before, the halt was read at the SDK's entry alone, and both sends reached the transport
    after the refusal.
    """

    refused = threading.Event()

    async def at_the_door(request: httpx2.Request) -> None:
        if request_name(request) != "a":
            await asyncio.to_thread(refused.wait, 5)

    monkeypatch.setattr(
        "thirdviewbench.data.build.draft.draft.RefusedRequestError", noting(refused)
    )
    route = NamedRoute(
        {"a": [Canned("message-string.json")], "b": [FACTS], "c": [TEXT]}
    )
    posting = Posting(
        MODEL,
        ENDPOINT,
        RETRY,
        StillClock().clock(),
        threading.Event(),
        credentials=frozenset(),
    )
    client = client_of(ENDPOINT, ENV, route.client(at_the_door))
    requests = [TEXT_REQUEST, FACTS_REQUEST, REASONED_REQUEST]
    records: list[object] = []
    drafting = drafted(client, posting, requests, 3)

    with pytest.raises(RefusedRequestError) as refusal:
        while True:
            records.append(next(drafting))

    assert records == [None, None, None]
    assert str(refusal.value) == f"request 1: {OUTSIDE_SHAPE}"
    assert route.posts == ["a"]


def test_a_handler_that_refuses_before_it_awaits_halts_and_drains_the_window_like_one_refusing_in_flight() -> (
    None
):
    """Four requests under a window of three, a answered at once, b sleeping, c answered at once and d refused by a plain function in the handler's place, before any awaitable is handed back: the records come as [a, b, c, None], the refusal after them.

    Before, the handler ran outside the guarded call, so a refusal raised before the await
    escaped the window at the pull, past the halt and the drain, and c's completed answer was
    lost.
    """

    events: list[str] = []

    async def answering(request: str) -> str:
        events.append(f"sent {request}")
        if request == "b":
            await asyncio.sleep(0.05)

        return request

    def handle(request: str, line: int) -> Awaitable[str]:
        if request == "d":
            events.append("refused d")
            raise RefusedRequestError(TEXT_REQUEST, line, OUTSIDE_SHAPE)

        return answering(request)

    records: list[str | None] = []
    windowed_records = in_windows(["a", "b", "c", "d"], handle, 3)

    with pytest.raises(RefusedRequestError) as refused:
        while True:
            records.append(next(windowed_records))

    assert records == ["a", "b", "c", None]
    assert refused.value.line == 4
    assert events == ["sent a", "sent b", "sent c", "refused d"]

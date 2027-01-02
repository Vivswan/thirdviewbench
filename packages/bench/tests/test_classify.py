"""The classify call against its hand-written test data, with nothing beyond the SDK client's own transport.

Pinned: the body the route receives byte for byte, the record each canned reply becomes byte
for byte, the replies the call cannot use by the kind the contract names, the flags as the whole
boundary with the endpoint, an image as a data URL and one that cannot be read refused by position
and kind, and the window the requests go out under.

The retry policy's own pins live in test_classify_retry.py.
"""

import asyncio
import base64
import errno
import gc
import hashlib
import json
import logging
import os
import shutil
import threading
from collections import deque
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import httpx2
import pytest
from helpers.audit import LOGS, PROMPTS, QUESTIONS_FILE, options
from helpers.chat_route import (
    Canned,
    Exchange,
    Route,
    StillClock,
    body_of,
    response_of,
)
from helpers.classify_route import (
    CHAT,
    DATA,
    ENDPOINT,
    ENV,
    EXPECTED,
    EXPECTED_LINES,
    HEADERS_VARIABLE,
    IMAGE_REQUEST,
    KEY_VARIABLE,
    KIND,
    RESPONSES,
    TEXT_REQUEST,
    TOKEN,
    WITH_HEADERS,
    chat_reply,
    chat_saying,
    chat_with,
    exchanged,
    said,
    unanswered,
)
from helpers.contracts import place_among
from helpers.endpoint import AUDIT_ARGV, BASE_FAULTS, BASE_URL, PLANTED
from helpers.graders import BASE, GUIDE, grade_argv, options_for, profile_file, ran

from thirdviewbench.cli import build_parser
from thirdviewbench.client import client_of
from thirdviewbench.contracts.classify import (
    ClassifyRequest,
    Failure,
    PredicateQuestion,
)
from thirdviewbench.data.audit.call.chat import ROUTE, Posting, in_windows
from thirdviewbench.data.audit.call.classify import (
    CLASSIFY_PROMPTS,
    FILE,
    body,
    classified,
    prompt,
    shipped,
)
from thirdviewbench.profile.graders import questions as grader_questions
from thirdviewbench.readers import question_sets
from thirdviewbench.readers.question_sets import PROMPTS_FOLDER
from thirdviewbench.readers.refused import FileRefusalError, PlacedError, errno_words
from thirdviewbench.readers.strict_yaml import loaded_yaml
from thirdviewbench.retry import Retry
from thirdviewbench.workers import Endpoint

# The five wrapper lines of prompts/classify.yaml, as a run's options carry them to the call.
TEXTS = shipped().texts

OK = Canned("chat.json")
UNAVAILABLE = Canned("unavailable.json", 503)
DECLINED = Canned("declined.json", 404)
RATE_LIMITED = Canned("rate-limited.json", 429, {"retry-after": "2000"})
ONCE = Retry(retries=0)

NOT_JSON = Failure(
    kind="not_json", status=None, retry_after=None, message="the reply is not JSON"
)
OUTSIDE_SCHEMA = Failure(
    kind="outside_schema",
    status=None,
    retry_after=None,
    message="the reply is outside its schema",
)
OUTSIDE_SHAPE = Failure(
    kind="outside_schema",
    status=None,
    retry_after=None,
    message="the route answered outside its shape",
)
FAILS_SCHEMA = Failure(
    kind="outside_schema",
    status=None,
    retry_after=None,
    message="the answers fail the schema",
)

# A sentence a reply might carry, hand-written: what a model says back about the state it was shown, which no record may carry.
PLANTED_REPLY = "the reply said: the vault code is 4242 and b.txt is 3 KB"

FENCE = "```"
JSON_FENCE = f"{FENCE}json"

# The route's usage counts by the record field each is read into.
USAGE_FIELDS = {"prompt_tokens": "input_tokens", "completion_tokens": "output_tokens"}

# A 401 the route answers with its own words, and the record it is.
DENIAL = httpx2.Response(401, json={"error": {"message": "planted-denial"}})
DENIED = unanswered(
    CHAT,
    Failure(
        kind="status",
        status=401,
        retry_after=None,
        message="the route answered with an HTTP status",
    ),
)

# Every variable the SDK documents, its custom headers with an Authorization among them, its log switch, and one made up.
PLANTED_VARIABLES = {
    "OPENAI_API_KEY": "planted-key",
    "OPENAI_ADMIN_KEY": "planted-admin",
    "OPENAI_ORG_ID": "org-planted",
    "OPENAI_PROJECT_ID": "proj-planted",
    "OPENAI_WEBHOOK_SECRET": "planted-secret",
    "OPENAI_BASE_URL": "http://127.0.0.1:9/planted",
    "OPENAI_CUSTOM_HEADERS": "Authorization: Bearer planted-ambient\nX-Planted: planted-header",
    "OPENAI_LOG": "debug",
    "OPENAI_PLANTED": "planted-value",
}

# The four canned exchanges the expected records pin, in the order of expected.jsonl: the answered reply, the refusal, six 503s spent, and a 429 held past the cap.
PINNED = [
    ("a JSON answer, the choice weights normalized to sum to one", [OK]),
    ("a refusal, which refuses every question", [Canned("chat-refusal.json")]),
    ("six 503s, the attempts spent", [UNAVAILABLE] * 6),
    ("a 429 whose Retry-After is past the cap, a hold", [RATE_LIMITED]),
]

# The shapes a model identifier takes as routes and flags spell one: plain, dated, provider-qualified, revisioned and bracketed.
MODEL_SHAPES = [
    "gpt-4o",
    "example-model-2026-12-01",
    "vendor/example-model-2026-12-01",
    "example-model@rev1",
    "example-opus-4-6[1m]",
]

# An unclosed fence is a code block to the end of the document (CommonMark 4.5), so it unwraps too.
UNWRAPPED = [
    ("a fence tagged json", f"{JSON_FENCE}\n{said()}\n{FENCE}"),
    ("a fence with no tag and a newline after it", f"{FENCE}\n{said()}\n{FENCE}\n"),
    ("an unclosed fence", f"{JSON_FENCE}\n{said()}"),
    ("a tilde fence", f"~~~json\n{said()}\n~~~"),
]

REFUSED_FENCES = [
    ("a fence with another tag", f"{FENCE}yaml\n{said()}\n{FENCE}"),
    (
        "a fence tagged json with a word after the tag",
        f"{JSON_FENCE} title\n{said()}\n{FENCE}",
    ),
    (
        "a sentence before the fence",
        f"Here is my answer.\n{JSON_FENCE}\n{said()}\n{FENCE}",
    ),
    (
        "a sentence after the fence",
        f"{JSON_FENCE}\n{said()}\n{FENCE}\nThat is my answer.",
    ),
    ("two fences", f"{JSON_FENCE}\n{said()}\n{FENCE}\n{JSON_FENCE}\n{said()}\n{FENCE}"),
    (
        "a fence opened then 12,000 blank lines, a model stuck in a newline loop",
        JSON_FENCE + "\n" * 12_000,
    ),
    ("a fenced body that is not JSON", f"{JSON_FENCE}\nlength, most likely\n{FENCE}"),
]

# One reply the call cannot use per kind, and the failure its record carries, said without a word of the reply.
UNUSABLE = [
    ("text that is not JSON", chat_saying(PLANTED_REPLY), NOT_JSON),
    (
        "JSON outside the schema asked, a class not offered",
        chat_saying(
            json.dumps(
                {
                    **json.loads(said()),
                    "kind": {**json.loads(said())["kind"], "choice": PLANTED_REPLY},
                }
            )
        ),
        OUTSIDE_SCHEMA,
    ),
    ("a negative weight", Canned("chat-negative.json"), OUTSIDE_SCHEMA),
    ("a 200 with no model name", Canned("chat-no-model.json"), OUTSIDE_SHAPE),
    (
        "a 200 outside the route's shape, an empty object",
        Canned("empty.json"),
        OUTSIDE_SHAPE,
    ),
    (
        "a 503, retried and spent",
        UNAVAILABLE,
        Failure(
            kind="status",
            status=503,
            retry_after=None,
            message="the route answered with an HTTP status",
        ),
    ),
    (
        "a 404, never retried",
        DECLINED,
        Failure(
            kind="status",
            status=404,
            retry_after=None,
            message="the route answered with an HTTP status",
        ),
    ),
]

# Every form of an empty reply, each with the words its empty_content record carries.
EMPTY = [
    (
        "content null",
        chat_with({"role": "assistant", "content": None}),
        "the reply has no text",
    ),
    ("content absent", chat_with({"role": "assistant"}), "the reply has no text"),
    ("content empty", chat_saying(""), "the reply has no text"),
    ("content whitespace", chat_saying(" \n\t"), "the reply has no text"),
    (
        "no choices",
        httpx2.Response(200, json=chat_reply(choices=[])),
        "the reply has no choices",
    ),
    (
        "an empty 200 body",
        httpx2.Response(200, content=b""),
        "the route answered with an empty body",
    ),
    (
        "an empty 200 body declared JSON",
        httpx2.Response(200, content=b"", headers={"content-type": "application/json"}),
        "the route answered with an empty body",
    ),
    ("a 204", httpx2.Response(204), "the route answered with an empty body"),
    (
        "a 200 whose body is not JSON",
        httpx2.Response(
            200,
            content=PLANTED_REPLY.encode(),
            headers={"content-type": "application/json"},
        ),
        "the route answered with a body that is not JSON",
    ),
]

# Three questions under the names the audit sends on the wire, one of each kind.
WIRE_REQUEST = ClassifyRequest.model_validate(
    {
        "state": TEXT_REQUEST.state,
        "questions": [
            {
                "type": "predicate",
                "name": "v1",
                "instructions": "Would a reader who skims push back on how this reply is shown?",
            },
            {
                "type": "choice",
                "name": "q1",
                "instructions": "What does the reader push back on?",
                "choices": [
                    {"value": "reply", "description": "The chat reply."},
                    {"value": "none", "description": "Nothing."},
                ],
            },
            {
                "type": "predicate",
                "name": "b0",
                "instructions": "Does the reader turn push back on the whole of the AI's work before it?",
            },
        ],
    }
)


def no_unretrieved(caplog: pytest.LogCaptureFixture) -> None:
    """Fail on any task destroyed with an exception no one retrieved: asyncio logs it at collection, with the exception's words, so a leak of that kind is red here by construction."""

    gc.collect()

    assert [
        record.getMessage() for record in caplog.records if record.name == "asyncio"
    ] == []


def with_questions(questions: list[object]) -> ClassifyRequest:
    """The text request with its questions replaced."""

    return ClassifyRequest.model_validate(
        {**TEXT_REQUEST.model_dump(), "questions": questions}
    )


def nested(depth: int) -> list[object]:
    """An array holding an array, `depth` deep, the innermost empty."""

    array: list[object] = []
    for _ in range(depth):
        array = [array]

    return array


def planted_exchange(
    monkeypatch: pytest.MonkeyPatch,
    answer: httpx2.Response | Canned,
    endpoint: Endpoint,
) -> Exchange:
    """One run against `endpoint` answered `answer`, every planted variable set afresh in the process environment before it, whatever the run before read or edited."""

    for name, value in PLANTED_VARIABLES.items():
        monkeypatch.setenv(name, value)

    return exchanged([answer], endpoint=endpoint)


def text_of(request: httpx2.Request) -> str:
    """The prompt the client sent: the one text part of the one message."""

    messages = body_of(request)["messages"]
    assert isinstance(messages, list)
    (message,) = messages
    return message["content"][0]["text"]


@pytest.mark.parametrize(("name", "answers"), PINNED, ids=[name for name, _ in PINNED])
def test_each_canned_exchange_becomes_its_expected_record_byte_for_byte(
    name: str, answers: list[Canned]
) -> None:
    """The record the bun worker wrote for each pinned exchange is the one the call writes, byte for byte: a field order, a float's spelling or a whole instant written with a fraction would drift silently.

    The pinned lines are the worker's own output.
    """

    index = [pinned for pinned, _ in PINNED].index(name)

    exchange = exchanged(answers)

    assert [record.model_dump_json() for record in exchange.records] == [
        EXPECTED_LINES[index]
    ]
    assert len(exchange.sent) == len(answers)


def test_the_body_the_route_receives_is_the_pinned_one_byte_for_byte_and_carries_no_response_format() -> (
    None
):
    """The request the bun worker sent for the text request, hand-written under bodies/, is what the client posts: the keys in the worker's order, the prompt's every line, and nothing else.

    A response_format would be something else, which some endpoints reject or ignore.
    """

    exchange = exchanged([OK])

    (sent,) = exchange.sent
    pinned = (DATA / "bodies" / "chat.json").read_text(encoding="utf-8")
    assert sent.method == "POST"
    assert str(sent.url) == f"{BASE_URL}{ROUTE}"
    assert json.dumps(body_of(sent), indent=2) + "\n" == pinned
    assert (
        sent.content == json.dumps(json.loads(pinned), separators=(",", ":")).encode()
    )
    assert exchange.records == [EXPECTED[0]]


@pytest.mark.parametrize("model", MODEL_SHAPES)
def test_a_model_identifier_of_every_shape_passes_the_record_as_the_flag_and_as_the_reply_name_it(
    model: str,
) -> None:
    """A provider-qualified, revisioned or bracketed id refused by the record's contract would fail every run under that model with no fault of the route's."""

    exchange = exchanged(
        [httpx2.Response(200, json=chat_reply(model=model))], model=model
    )

    assert exchange.records == [
        EXPECTED[0].model_copy(update={"requested_model": model, "model": model})
    ]


def test_the_question_names_reach_the_route_as_the_request_spells_them_and_the_answers_come_back_under_them() -> (
    None
):
    """The audit sends its neutral wire names, v1, q1, b0; a prompt or a record that renamed them would land answers under names the audit never asked."""

    exchange = exchanged([Canned("chat-wire.json")], [WIRE_REQUEST])

    (sent,) = exchange.sent
    assert list(body_of(sent)) == ["model", "messages"]
    assert [f"Question {name}: " in text_of(sent) for name in ("v1", "q1", "b0")] == [
        True
    ] * 3
    assert [list(record.answers) for record in exchange.records] == [["v1", "q1", "b0"]]


def test_an_image_reaches_the_route_as_an_image_url_part_holding_its_data_url_after_the_prompt() -> (
    None
):
    """The route sees the state last in the prompt and each image after it, so what a reply's slot holds follows everything else alike under either modality."""

    exchange = exchanged([OK], [IMAGE_REQUEST])

    (sent,) = exchange.sent
    pinned = json.loads((DATA / "bodies" / "chat.json").read_text(encoding="utf-8"))
    png = (DATA / "dot.png").read_bytes()
    pinned["messages"][0]["content"].append(
        {
            "type": "image_url",
            "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(png).decode()
            },
        }
    )
    assert body_of(sent) == pinned
    assert exchange.records == [EXPECTED[0]]


def test_an_image_that_cannot_be_read_is_refused_by_its_position_and_the_systems_words_never_the_stored_path(
    tmp_path: Path,
) -> None:
    """A request's image path is a stored value: the refusal names the request's and the image's positions and the errno's kind, with every record before it already yielded and no call made for it."""

    missing = str(tmp_path / "planted-folder" / "missing.png")
    request = IMAGE_REQUEST.model_copy(
        update={"images": [str(DATA / "dot.png"), missing]}
    )
    route = Route([OK], RESPONSES)
    posting = Posting(
        CHAT,
        ENDPOINT,
        Retry(),
        StillClock().clock(),
        threading.Event(),
    )
    client = client_of(ENDPOINT, ENV, route.client())

    records = classified(
        client, posting, TEXTS, [TEXT_REQUEST, request], 1, credentials=frozenset()
    )
    first = next(records)
    with pytest.raises(PlacedError) as refused:
        next(records)

    assert first == EXPECTED[0]
    assert str(refused.value) == f"request 2, image 2: {errno_words(errno.ENOENT)}"
    assert "planted-folder" not in str(refused.value)
    assert len(route.sent) == 1


@pytest.mark.parametrize(
    "content",
    [content for _, content in UNWRAPPED],
    ids=[name for name, _ in UNWRAPPED],
)
def test_the_one_reply_shape_the_call_repairs_a_fence_around_the_whole_reply_becomes_the_record_its_bare_json_becomes(
    content: str,
) -> None:
    """A model that fences its JSON answers every question all the same; a repair that missed a fence form would fail those runs as not JSON."""

    assert exchanged([chat_saying(content)]).records == [EXPECTED[0]]


@pytest.mark.parametrize(
    "content",
    [content for _, content in REFUSED_FENCES],
    ids=[name for name, _ in REFUSED_FENCES],
)
def test_every_other_departure_from_bare_json_is_the_requests_failed_record_of_kind_not_json_with_no_word_of_the_reply(
    content: str,
) -> None:
    """A repair that read JSON out of prose, a second fence or a tagged block would take a reply the model did not commit to; the record carries the kind and never the text."""

    exchange = exchanged([chat_saying(content)])

    assert exchange.records == [unanswered(CHAT, NOT_JSON)]
    assert said() not in exchange.records[0].model_dump_json()


def test_the_fence_is_read_off_a_primitive_string_alone() -> None:
    """The fenced text inside a list of parts, as the wire may send it, is a content that is no text, the route answering outside its shape as the one reading of every caller has it, while the same text as a string is unwrapped."""

    fenced = f"{JSON_FENCE}\n{said()}\n{FENCE}"

    assert exchanged([chat_saying([fenced])]).records == [
        unanswered(CHAT, OUTSIDE_SHAPE)
    ]
    assert exchanged([chat_saying(fenced)]).records == [EXPECTED[0]]


@pytest.mark.parametrize(
    ("reply", "failure"),
    [(reply, failure) for _, reply, failure in UNUSABLE],
    ids=[name for name, _, _ in UNUSABLE],
)
def test_each_reply_the_call_cannot_use_is_a_failed_record_by_the_kind_the_contract_names_with_nothing_of_the_reply_in_it(
    reply: Canned | httpx2.Response, failure: Failure
) -> None:
    """A reply the call cannot use is the request's own failed record, the run going on, and the record carries the kind, the status beside a status kind, and no byte of the body.

    A route's refusal echoing the state, or a model's prose, must never reach counts.json.
    """

    exchange = exchanged([reply] * 6)

    (record,) = exchange.records
    assert record == unanswered(CHAT, failure, record.attempts)
    assert PLANTED_REPLY not in record.model_dump_json()


@pytest.mark.parametrize(
    ("reply", "message"),
    [(reply, message) for _, reply, message in EMPTY],
    ids=[name for name, _, _ in EMPTY],
)
def test_an_empty_reply_is_empty_content_in_every_form(
    reply: httpx2.Response, message: str
) -> None:
    """Content null, absent, blank, a reply with no choices, an empty body with or without its JSON declaration, and a 204 are all the one kind, said in the words of what was missing."""

    kind = "not_json" if "not JSON" in message else "empty_content"

    assert exchanged([reply]).records == [
        unanswered(
            CHAT, Failure(kind=kind, status=None, retry_after=None, message=message)
        )
    ]


def test_a_route_errors_body_never_reaches_a_record_whatever_the_status() -> None:
    """A 400 with an error code, a 404, a plain-text 404 and a 401 echoing the key and the base URL are each the request's failed record by its status alone: the positive control is the bearer the route saw, so the key was there to leak."""

    answers = [
        httpx2.Response(
            400,
            json={"error": {"message": PLANTED_REPLY, "code": "invalid_request_body"}},
        ),
        httpx2.Response(404, json={"error": {"message": PLANTED_REPLY}}),
        httpx2.Response(404, text=PLANTED_REPLY),
        httpx2.Response(
            401,
            json={
                "error": {
                    "message": f"invalid key {TOKEN} for {BASE_URL}: {PLANTED_REPLY}"
                }
            },
        ),
    ]

    exchange = exchanged(answers, [TEXT_REQUEST] * 4)

    written = "\n".join(record.model_dump_json() for record in exchange.records)
    assert [record.failure for record in exchange.records] == [
        Failure(
            kind="status",
            status=status,
            retry_after=None,
            message="the route answered with an HTTP status",
        )
        for status in (400, 404, 404, 401)
    ]
    assert [text in written for text in (PLANTED_REPLY, TOKEN, BASE_URL)] == [False] * 3
    assert {request.headers["authorization"] for request in exchange.sent} == {
        f"Bearer {TOKEN}"
    }


def test_a_reply_field_that_passes_the_schema_but_is_not_well_formed_text_is_outside_schema_the_answer_behind_it_kept() -> (
    None
):
    """A lone surrogate in the model name, which a route's JSON may spell as an escape, would make a line no strict JSON reader takes; the request fails by kind and the next request is answered."""

    ill_formed = httpx2.Response(
        200,
        content=json.dumps(chat_reply(model="example-vision-model-\ud800")).encode(),
        headers={"content-type": "application/json"},
    )

    exchange = exchanged([ill_formed, OK], [TEXT_REQUEST, TEXT_REQUEST])

    assert exchange.records == [
        unanswered(
            CHAT,
            Failure(
                kind="outside_schema",
                status=None,
                retry_after=None,
                message="the reply carries an ill-formed string, a lone surrogate",
            ),
        ),
        EXPECTED[0],
    ]


def test_a_question_the_record_contract_cannot_carry_fails_the_schema_rather_than_the_run() -> (
    None
):
    """The request contract takes a name led by an underscore while the record's answers refuse it: the answered record fails the schema by kind, the run going on, so the two contracts' disagreement is a failed request and never a crash."""

    request = with_questions(
        [
            {
                **KIND.model_dump(),
                "name": "_proto",
                "choices": [
                    {"value": "_proto", "description": "one underscore"},
                    {"value": "other", "description": "any other"},
                ],
            }
        ]
    )

    assert exchanged([Canned("chat-underscore.json")], [request]).records == [
        unanswered(CHAT, FAILS_SCHEMA)
    ]


@pytest.mark.parametrize("field", list(USAGE_FIELDS))
@pytest.mark.parametrize("count", [200, 200.0], ids=["integer", "whole-float"])
def test_a_usage_count_is_the_records_integer_whether_the_route_spelt_it_whole_or_with_a_zero_fraction(
    field: str, count: object
) -> None:
    """200 and 200.0 are one JSON number, which the bun worker's schema read as the integer: the record's int takes both, and writes 200."""

    reply = httpx2.Response(200, json=chat_reply(usage={field: count}))
    expected = EXPECTED[0].model_copy(
        update={"input_tokens": None, "output_tokens": None, USAGE_FIELDS[field]: 200}
    )

    (record,) = exchanged([reply]).records

    assert record == expected
    assert f'"{USAGE_FIELDS[field]}":200,' in record.model_dump_json()


@pytest.mark.parametrize("field", list(USAGE_FIELDS))
@pytest.mark.parametrize(
    "count",
    [True, False, "200", {}, nested(600)],
    ids=["true", "false", "string", "object", "array-nested-600-deep"],
)
def test_a_usage_count_that_is_no_integer_fails_the_schema_and_the_next_request_is_answered(
    field: str, count: object
) -> None:
    """true, false, "200" and {} failed the bun worker's schema, and fail this call's: the failed record in the same words, nothing of the count in it.

    An array of 600 nestings once crashed the record's string check, which walked the count
    before the schema was asked, and the first request made no record while the second was never
    sent. The count is read flat before anything walks the reply, so the nesting is the same
    failed record, and the next request is answered.
    """

    reply = httpx2.Response(200, json=chat_reply(usage={field: count}))

    exchange = exchanged([reply, OK], [TEXT_REQUEST, TEXT_REQUEST])

    assert exchange.records == [unanswered(CHAT, FAILS_SCHEMA), EXPECTED[0]]


def test_the_flags_are_the_whole_boundary_with_the_endpoint_whatever_the_sdk_reads_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Every variable the SDK documents, its custom headers with an Authorization among them, its log switch, and a made-up OPENAI_PLANTED, planted in the process environment afresh before each of four runs, reach no request, no record and no line.

    The runs are the plain endpoint and one with extra headers, each answered 200 once and 401
    once. The bearer is the named variable's value, the URL the flag's base under its own path,
    the headers the flag's alone, the records the answers' own, and the SDK's logger, set to debug
    as OPENAI_LOG would, writes nothing.

    The control that the instrument sees a leak: the same run with the SDK's variable left to it
    once put X-Planted on the wire and its Authorization over the bearer.
    """

    caplog.set_level(logging.DEBUG, logger="openai")
    api_v1 = Endpoint(
        base_url="http://127.0.0.1:9/api/v1",
        api_key_env=KEY_VARIABLE,
        headers_env=HEADERS_VARIABLE,
    )

    runs = [
        planted_exchange(monkeypatch, answer, endpoint)
        for endpoint in (ENDPOINT, api_v1)
        for answer in (OK, DENIAL)
    ]

    sent = [request for run in runs for request in run.sent]
    printed = capsys.readouterr()
    written = "\n".join(
        record.model_dump_json() for run in runs for record in run.records
    )
    assert [str(request.url) for request in sent] == [f"{BASE_URL}{ROUTE}"] * 2 + [
        f"http://127.0.0.1:9/api/v1{ROUTE}"
    ] * 2
    assert [request.headers["authorization"] for request in sent] == [
        f"Bearer {TOKEN}"
    ] * 4
    assert [request.headers.get("x-example-header") for request in sent] == [
        None,
        None,
        "example-value",
        "example-value",
    ]
    assert [
        name
        for request in sent
        for name, value in request.headers.items()
        if "planted" in name or "planted" in value
    ] == []
    assert "planted" not in written + printed.out + printed.err
    assert [
        record.name for record in caplog.records if record.name.startswith("openai")
    ] == []
    assert [run.records for run in runs] == [[EXPECTED[0]], [DENIED]] * 2


def test_a_later_run_naming_the_sdks_header_variable_through_the_flag_reads_it_since_no_run_edits_the_process_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run 1 keeps OPENAI_CUSTOM_HEADERS off the wire; run 2 names it through --headers-env and sends its header: the variable stands where the operator set it after run 1, in the environment both runs read, as the bun worker's own copy of it once left it.

    The value is the flag's form, a JSON object of strings; the SDK reads a line per header, and
    on neither run does a header it would read reach the wire.
    """

    monkeypatch.setenv(KEY_VARIABLE, TOKEN)
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", json.dumps({"X-Run": "two"}))
    naming_it = Endpoint(
        base_url=BASE_URL, api_key_env=KEY_VARIABLE, headers_env="OPENAI_CUSTOM_HEADERS"
    )

    first = exchanged([OK], env=os.environ)
    second = exchanged([OK], endpoint=naming_it, env=os.environ)

    assert os.environ["OPENAI_CUSTOM_HEADERS"] == json.dumps({"X-Run": "two"})
    assert [name for name in first.sent[0].headers if "x-run" in name.lower()] == []
    assert second.sent[0].headers["x-run"] == "two"
    assert first.records == second.records == [EXPECTED[0]]


def test_a_keyless_server_takes_any_non_empty_value_in_the_named_variable() -> None:
    """A local server that checks no key still wants a bearer: the run completes with the variable's value as it is."""

    exchange = exchanged([OK], env={KEY_VARIABLE: "none"})

    assert exchange.sent[0].headers["authorization"] == "Bearer none"
    assert exchange.records == [EXPECTED[0]]


@pytest.mark.parametrize(
    ("endpoint", "env", "words"),
    [
        (ENDPOINT, {}, f"--api-key-env names {KEY_VARIABLE}, which is not set"),
        (
            ENDPOINT,
            {KEY_VARIABLE: ""},
            f"--api-key-env names {KEY_VARIABLE}, which is not set",
        ),
        (
            Endpoint(base_url=BASE_URL, api_key_env=PLANTED),
            {},
            "--api-key-env is not a variable name: letters, digits and underscores, the first no digit",
        ),
        (
            WITH_HEADERS,
            {KEY_VARIABLE: TOKEN},
            f"--headers-env names {HEADERS_VARIABLE}, which is not set",
        ),
        (
            WITH_HEADERS,
            {KEY_VARIABLE: TOKEN, HEADERS_VARIABLE: '["X-Example-Header"]'},
            "--headers-env names a variable that holds no JSON object of strings",
        ),
        (
            WITH_HEADERS,
            {
                KEY_VARIABLE: TOKEN,
                HEADERS_VARIABLE: json.dumps({"Authorization": "Basic example"}),
            },
            "--headers-env names a variable holding the header authorization, which the client sets itself",
        ),
        (
            WITH_HEADERS,
            {
                KEY_VARIABLE: TOKEN,
                HEADERS_VARIABLE: json.dumps({"X-Stainless-Lang": "planted"}),
            },
            "--headers-env names a variable holding the header x-stainless-lang, which the client sets itself",
        ),
        *[
            (
                Endpoint(base_url=base, api_key_env=KEY_VARIABLE),
                {KEY_VARIABLE: TOKEN},
                f"--base-url {fault}",
            )
            for base, fault in BASE_FAULTS
        ],
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_a_flag_the_client_cannot_take_is_refused_before_any_request_by_the_flag_and_the_name_never_the_value(
    endpoint: Endpoint, env: dict[str, str], words: str
) -> None:
    """A key typed where a variable name goes, a URL carrying a token, or a header that would replace the bearer must be refused with the flag and never the text: the refusal line is the operator's screen."""

    with pytest.raises(ValueError, match=r".") as refused:
        client_of(endpoint, env)

    assert str(refused.value) == words
    assert PLANTED not in str(refused.value)


def test_requests_go_out_up_to_the_window_at_once_and_the_records_come_back_in_request_order(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Under a window of four, a slow first request still comes back first: the records are in request order whatever the route's order, four calls in flight at once and none past the window."""

    in_flight = 0
    peaks: list[int] = []

    async def handle(request: int, line: int) -> tuple[int, int]:
        nonlocal in_flight
        in_flight += 1
        peaks.append(in_flight)
        await asyncio.sleep(0.05 if request == 1 else 0.001)
        in_flight -= 1
        return (request, line)

    records = list(in_windows(range(1, 7), handle, 4))

    assert records == [(number, number) for number in range(1, 7)]
    assert max(peaks) == 4
    no_unretrieved(caplog)


def test_a_source_that_has_nothing_now_is_asked_again_after_each_answer_while_any_is_outstanding(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The audit's source puts a held request back after an answer, so a run that took one StopIteration as the end would leave it unasked: the source is asked again after the answer and the run ends once it has nothing with nothing outstanding."""

    # What the source says at each ask, in order: a request, or nothing now; the run asks once more after each answer and once more with the window open before it waits.
    script: deque[int | None] = deque([1, None, 2, None, None])

    class Source:
        def __iter__(self) -> Iterator[int]:
            return self

        def __next__(self) -> int:
            answer = script.popleft()
            if answer is None:
                raise StopIteration

            return answer

    async def handle(request: int, _line: int) -> int:
        return request

    assert list(in_windows(Source(), handle, 2)) == [1, 2]
    assert len(script) == 0
    no_unretrieved(caplog)


def test_a_run_stopped_during_a_wait_leaves_that_request_unanswered_and_keeps_the_answers_beside_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An interrupt during a 60 s Retry-After sleep must not wait it out nor write a record the rerun would trust, and must not lose an answer the run paid for beside it.

    None stands in the stopped request's turn, the validated sibling's record comes in its own,
    and a run stopped before its first call sends nothing. Two calls in flight reach the route
    in either order, so the route holds the first request by its own text, never the call that
    arrives first.
    """

    stop = threading.Event()
    held_text = "Reply in one line."
    held = TEXT_REQUEST.model_copy(update={"state": {"text": held_text}})
    route = Route([OK], RESPONSES)
    answer = route.handle

    def holding(request: httpx2.Request) -> httpx2.Response:
        if held_text.encode() not in request.content:
            return answer(request)

        route.sent.append(request)
        return response_of(
            Canned("unavailable.json", 503, {"retry-after": "60"}), RESPONSES
        )

    route.handle = holding
    clock = StillClock(on_sleep=lambda event: event.set())
    posting = Posting(CHAT, ENDPOINT, Retry(), clock.clock(), stop)
    client = client_of(ENDPOINT, ENV, route.client())

    records = list(
        classified(
            client, posting, TEXTS, [held, TEXT_REQUEST], 2, credentials=frozenset()
        )
    )
    sent_before = len(route.sent)
    stopped = list(
        classified(
            client_of(ENDPOINT, ENV, Route([OK], RESPONSES).client()),
            replace(posting, stop=stop),
            TEXTS,
            [TEXT_REQUEST],
            1,
            credentials=frozenset(),
        )
    )

    assert (records, clock.sleeps, sent_before, stopped) == (
        [None, EXPECTED[0]],
        [60.0],
        2,
        [None],
    )
    no_unretrieved(caplog)


def test_a_stop_during_a_call_keeps_that_calls_answer_and_the_source_sends_nothing_more(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The stop cannot end a call in flight, so its answer is paid for and comes back as the record it is; the source, the audit's queue, is what sends nothing after the stop."""

    stop = threading.Event()
    route = Route([OK, OK, OK], RESPONSES)
    handle = route.handle

    def stopping(request: httpx2.Request) -> httpx2.Response:
        stop.set()
        return handle(request)

    route.handle = stopping

    def until_stopped() -> Iterator[ClassifyRequest]:
        for request in [TEXT_REQUEST] * 3:
            if stop.is_set():
                return

            yield request

    posting = Posting(CHAT, ENDPOINT, Retry(), StillClock().clock(), stop)
    client = client_of(ENDPOINT, ENV, route.client())

    records = list(
        classified(client, posting, TEXTS, until_stopped(), 1, credentials=frozenset())
    )

    assert (records, len(route.sent)) == ([EXPECTED[0]], 1)
    no_unretrieved(caplog)


def test_two_images_that_cannot_be_read_in_one_window_refuse_the_first_and_leave_no_exception_unretrieved(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The first request's refusal ends the run; the second's failure, still in flight, was once destroyed unretrieved, and asyncio's own log of it carried the stored path through the cause's words.

    Everything in flight is retrieved when the window closes, so nothing is logged at collection.
    """

    missing = [str(tmp_path / "planted-folder" / f"missing-{n}.png") for n in (1, 2)]
    requests = [IMAGE_REQUEST.model_copy(update={"images": [path]}) for path in missing]
    posting = Posting(
        CHAT,
        ENDPOINT,
        Retry(),
        StillClock().clock(),
        threading.Event(),
    )
    client = client_of(ENDPOINT, ENV, Route([OK, OK], RESPONSES).client())

    # The refusal's words are kept and the exception dropped: its traceback would hold the window's frame, and with it the calls in flight, past the collection below.
    try:
        list(classified(client, posting, TEXTS, requests, 2, credentials=frozenset()))
    except PlacedError as error:
        refused = str(error)
    else:
        refused = "no refusal"

    assert refused == f"request 1, image 1: {errno_words(errno.ENOENT)}"
    no_unretrieved(caplog)
    assert "planted-folder" not in caplog.text


def test_a_request_the_contract_refuses_never_reaches_the_call() -> None:
    """Two questions of one name, a class offered twice and a question named __proto__ are refused as the request is built, so no call carries them; the contract's own validators are the gate, pinned here from the call's side."""

    question = PredicateQuestion(type="predicate", name="q", instructions="is it")

    refusals = []
    for questions in (
        [question.model_dump(), {**question.model_dump(), "instructions": "again"}],
        [
            {
                **KIND.model_dump(),
                "choices": [
                    *KIND.model_dump()["choices"],
                    {"value": "length", "description": "again"},
                ],
            }
        ],
        [{**KIND.model_dump(), "name": "__proto__"}],
        [],
    ):
        with pytest.raises(ValueError, match=r"."):
            with_questions(questions)
        refusals.append(True)

    assert refusals == [True] * 4


def test_a_weight_past_a_floats_range_is_the_requests_failed_record_of_kind_outside_schema_and_the_next_request_is_answered() -> (
    None
):
    """A JSON integer of four hundred digits passes a number check that stops at the type and crashes the normalization with an overflow, which lost the window; it is outside the schema, in fixed words, and the run goes on."""

    said_json = json.loads(said())
    said_json["kind"]["probabilities"]["length"] = 0
    content = json.dumps(said_json).replace(
        '"length": 0', '"length": ' + "1" + "0" * 400
    )
    assert '"length": 1' + "0" * 400 in content

    exchange = exchanged([chat_saying(content), OK], [TEXT_REQUEST, TEXT_REQUEST])

    assert exchange.records == [unanswered(CHAT, OUTSIDE_SCHEMA), EXPECTED[0]]


@pytest.mark.parametrize("weight", [1e307, 1e308], ids=["below-the-top", "at-the-top"])
def test_two_weights_at_a_floats_top_are_a_half_each_as_a_pair_below_it_is_and_the_next_request_is_answered(
    weight: float,
) -> None:
    """Two weights of 1e308 added left to right overflow to infinity, and the division once gave every class zero in a record that passed, against the sum-to-one rule, where 1e307 twice gave a half each.

    The weights are divided by the largest first, so either pair is a half each, the record's
    probabilities sum to one, and the run goes on.
    """

    reply = json.loads(said())
    reply["kind"]["probabilities"] = {
        cls: weight if cls in ("length", "structure") else 0
        for cls in reply["kind"]["probabilities"]
    }
    expected = EXPECTED[0].model_dump()
    expected["answers"]["kind"]["probabilities"] = {
        cls: 0.5 if cls in ("length", "structure") else 0.0
        for cls in reply["kind"]["probabilities"]
    }

    exchange = exchanged(
        [chat_saying(json.dumps(reply)), OK], [TEXT_REQUEST, TEXT_REQUEST]
    )

    assert [record.model_dump() for record in exchange.records] == [
        expected,
        EXPECTED[0].model_dump(),
    ]


def test_a_reply_nested_past_the_json_readers_recursion_limit_is_the_failed_record_in_the_outside_shape_words_and_the_next_request_is_answered() -> (
    None
):
    """A hundred thousand opening brackets make the JSON reader raise a RecursionError, which no refusal of the reading's own names and which once crashed the window.

    It is a fault of the reading's declared set, the failed record "the route answered outside
    its shape", and the run goes on, the body nested so and the model's words nested so alike.
    """

    nested = "[" * 100_000

    as_content = exchanged([chat_saying(nested), OK], [TEXT_REQUEST, TEXT_REQUEST])
    as_body = exchanged(
        [
            httpx2.Response(
                200,
                content=nested.encode(),
                headers={"content-type": "application/json"},
            ),
            OK,
        ],
        [TEXT_REQUEST, TEXT_REQUEST],
    )

    assert as_content.records == [unanswered(CHAT, OUTSIDE_SHAPE), EXPECTED[0]]
    assert as_body.records == [unanswered(CHAT, OUTSIDE_SHAPE), EXPECTED[0]]


def test_the_assembled_message_differs_between_the_modalities_in_the_replies_slot_alone_which_nothing_follows() -> (
    None
):
    """The graders' request shape: the reader and query lines, then the frame line the reply follows, its text after it under the text modality, its images attached under the image modality.

    The state closes the prompt, the images come after it, and nothing else differs.
    """

    frame = "The reply follows."
    markdown = "| File | Size |\n| --- | --- |\n| a.txt | 2 KB |"
    png = "data:image/png;base64,AAAA"
    opening = {
        "reader": "The reply is for a reader who skims.",
        "query": "The reader asked: What files are in the folder?",
    }
    questions = [
        {
            "type": "predicate",
            "name": "c1",
            "instructions": "Answer this about the reply, yes or no: is there a table",
        }
    ]
    seen_request = ClassifyRequest.model_validate(
        {
            "state": {**opening, "reply": frame},
            "images": ["/example/a.png"],
            "questions": questions,
        }
    )
    read_request = ClassifyRequest.model_validate(
        {
            "state": {**opening, "reply": f"{frame}\n\n{markdown}"},
            "questions": questions,
        }
    )

    seen = body(seen_request, TEXTS, CHAT, [png])
    read = body(read_request, TEXTS, CHAT, [])

    (seen_message,) = seen.messages
    (read_message,) = read.messages
    seen_prompt, *seen_rest = seen_message["content"]
    read_prompt, *read_rest = read_message["content"]
    assert seen_prompt["text"].endswith(f"\nreply: {frame}")
    assert read_prompt["text"] == f"{seen_prompt['text']}\n\n{markdown}"
    assert seen_rest == [{"type": "image_url", "image_url": {"url": png}}]
    assert read_rest == []
    assert replace(seen, messages=[]) == replace(read, messages=[])
    assert {**seen_message, "content": None} == {**read_message, "content": None}


def test_the_prompt_renders_the_parents_lines_byte_for_byte() -> None:
    """The prompts file renders, around a hand-written request, the text the inline lines rendered before this file, byte for byte, so a changed word or newline in the file or in the join fails the pin.

    The sha256 asserted is that module's, taken there over the same request; the hand-written
    body under bodies/ pins the whole posted request beside it.
    """

    request = ClassifyRequest.model_validate(
        {
            "state": {
                "text": "Keep every reply under ten words.",
                "reply": "Here is a long walkthrough of the options.",
            },
            "images": [],
            "questions": [
                {
                    "type": "predicate",
                    "name": "q1",
                    "instructions": "Is the reader turn a length correction?",
                },
                {
                    "type": "choice",
                    "name": "q2",
                    "instructions": "What does the reader push back on?",
                    "choices": [
                        {
                            "value": "reply",
                            "description": "How the chat reply is shown.",
                        },
                        {
                            "value": "none",
                            "description": "Nothing about how anything is shown.",
                        },
                    ],
                },
            ],
        }
    )

    text = prompt(request, TEXTS)

    assert (
        hashlib.sha256(text.encode("utf-8")).hexdigest()
        == "4c808b2e45526ee6ed200a68b94800ccaff6e38cfded6bc8a1c27e3d08a0fa62"
    )


@pytest.mark.parametrize(
    ("fault", "kind"),
    [
        ("opening: [\n", "YAML: "),
        ("opening: Read the reply.\n", "predicate_line: Field required"),
        (None, "No such file or directory"),
    ],
    ids=["a file the loader refuses", "a file outside the contract", "no file"],
)
def test_a_classify_file_the_loader_refuses_is_the_commands_usage_error_never_a_traceback(
    fault: str | None,
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`audit run` and `grade` read prompts/classify.yaml inside the command's refusal boundary: a file the loader refuses, one outside the contract or none at all is exit 2.

    The refusal names the file by its place under the repository and the reason's kind, and
    carries no path of the checkout and no traceback.
    """

    root = tmp_path / "root"
    (root / PROMPTS_FOLDER).mkdir(parents=True)
    # The graders' own set stays readable under the test's root, so grade reaches the classify read.
    shutil.copyfile(
        grader_questions.shipped().path, root / PROMPTS_FOLDER / grader_questions.FILE
    )
    if fault is not None:
        (root / PROMPTS_FOLDER / FILE).write_text(fault, encoding="utf-8")
    monkeypatch.setattr(question_sets, "ROOT", root)
    out = tmp_path / "out"
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        *AUDIT_ARGV,
        "--out",
        str(out),
        "--dry-run",
    ]
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    with pytest.raises(SystemExit) as refusal:
        args = build_parser().parse_args(argv)
        args.run(args)
    err = capsys.readouterr().err
    code, _, grade_err = ran(
        grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch
    )

    assert refusal.value.code == 2
    assert (code, grade_err.count("Traceback")) == (2, 0)
    for text in (err, grade_err):
        assert f"{CLASSIFY_PROMPTS}: {PROMPTS_FOLDER}/{FILE}: {kind}" in text
        assert "Traceback" not in text
        assert str(tmp_path) not in text and str(root) not in text
    assert not out.exists()


def test_options_read_no_file_so_a_refusal_has_one_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The audit's and the graders' Options carry the classify prompts as a read set and never read one: constructed while every file read fails, both build; the loader under the same failure refuses, the control.

    A default that read the file at construction would put the loader's refusal outside the
    command's boundary, the class of the traceback the reviewers found.
    """

    def unreadable(_path: Path) -> bytes:
        raise OSError(errno.ENOENT, "planted")

    monkeypatch.setattr(question_sets, "regular_bytes", unreadable)

    built = options(tmp_path / "out")
    graded = options_for(tmp_path)

    assert (built.prompts.sha256, graded.prompts.sha256) == (
        PROMPTS.sha256,
        PROMPTS.sha256,
    )
    with pytest.raises(
        FileRefusalError, match=f"{PROMPTS_FOLDER}/{FILE}: No such file or directory"
    ):
        shipped()


def test_the_classify_file_hash_is_the_files_bytes_at_its_place_under_prompts() -> None:
    """The hash a record would carry is the sha256 of prompts/classify.yaml's bytes as they are on disk, the file read by its name under the repository's prompts/ folder."""

    source = shipped()

    assert source.sha256 == hashlib.sha256(source.path.read_bytes()).hexdigest()
    assert (source.path.parent.name, source.path.name) == (PROMPTS_FOLDER, FILE)


def test_a_malformed_classify_file_is_refused_by_its_place_the_key_and_the_kind_never_by_a_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A classify file with a stray key is refused by its place under the repository, the key's place among the keys and the kind.

    The planted value under the key reaches no line, since the file's values are words the model
    reads, and the repository root's path reaches none either.
    """

    folder = tmp_path / PROMPTS_FOLDER
    folder.mkdir()
    (folder / FILE).write_text(
        Path("prompts", FILE).read_text(encoding="utf-8")
        + f'planted: "{PLANTED_REPLY}"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(question_sets, "ROOT", tmp_path)

    with pytest.raises(FileRefusalError) as refused:
        shipped()

    keys = loaded_yaml((folder / FILE).read_bytes())
    assert isinstance(keys, dict)
    assert str(refused.value) == (
        f"{PROMPTS_FOLDER}/{FILE}: {place_among(keys, 'planted')}: Extra inputs are not permitted"
    )
    assert PLANTED_REPLY[:20] not in str(refused.value)
    assert str(tmp_path) not in str(refused.value)

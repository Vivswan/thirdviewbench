"""What the classify call's tests share: the hand-written test data under tests/data/classify, read once, the canned replies answered through the route stand-in, and the exchange one run is."""

import json
import threading
from collections.abc import Iterable, Mapping, Sequence

import httpx2
from helpers.chat_route import RETRY, Answer, Exchange, Route, StillClock
from helpers.endpoint import BASE_URL, KEY_VARIABLE, TOKEN

from thirdviewbench.client import client_of
from thirdviewbench.contracts.classify import (
    ChoiceQuestion,
    Classification,
    ClassifyRequest,
    Failure,
)
from thirdviewbench.data.audit.call.chat import Posting
from thirdviewbench.data.audit.call.classify import classified, shipped
from thirdviewbench.retry import Retry
from thirdviewbench.workers import PACKAGE, Endpoint

# The five wrapper lines of prompts/classify.yaml, which the exchange posts under as a run's options would.
PROMPTS = shipped().texts

DATA = PACKAGE / "tests" / "data" / "classify"


RESPONSES = DATA / "responses"


# A made-up chat model id, and the model the canned replies name.
CHAT = "example-vision-model"


REPLIED_MODEL = "example-vision-model-2026-01-01"


# The two hand-written requests: the text one, and the one with an image, the dot under the test data in place of the contract's example path, which no run here could open.
TEXT_LINE, IMAGE_LINE = (
    (DATA / "requests.jsonl").read_text(encoding="utf-8").splitlines()
)


TEXT_REQUEST = ClassifyRequest.model_validate_json(TEXT_LINE)


IMAGE_REQUEST = ClassifyRequest.model_validate(
    {**json.loads(IMAGE_LINE), "images": [str(DATA / "dot.png")]}
)


# The text request's one choice question, its last.
KIND = TEXT_REQUEST.questions[-1]


assert isinstance(KIND, ChoiceQuestion)


# The records the canned replies must become, in the order of expected.jsonl: answered, refused, spent, held.
EXPECTED_LINES = (DATA / "expected.jsonl").read_text(encoding="utf-8").splitlines()


EXPECTED = [Classification.model_validate_json(line) for line in EXPECTED_LINES]


# The variable holding the extra headers, and the headers it holds, as a route receives them lower-cased.
HEADERS_VARIABLE = "EXAMPLE_HEADERS"


HEADERS = {"X-Example-Header": "example-value"}


ENV = {KEY_VARIABLE: TOKEN, HEADERS_VARIABLE: json.dumps(HEADERS)}


ENDPOINT = Endpoint(base_url=BASE_URL, api_key_env=KEY_VARIABLE)


WITH_HEADERS = Endpoint(
    base_url=BASE_URL,
    api_key_env=KEY_VARIABLE,
    headers_env=HEADERS_VARIABLE,
)


def chat_reply(**changes: object) -> dict[str, object]:
    """The reply chat.json holds with top-level fields changed."""

    reply: dict[str, object] = json.loads(
        (RESPONSES / "chat.json").read_text(encoding="utf-8")
    )

    return {**reply, **changes}


def chat_with(message: dict[str, object]) -> httpx2.Response:
    """The reply chat.json holds with its message replaced."""

    reply = chat_reply()
    choices = reply["choices"]
    assert isinstance(choices, list)
    choice = {**choices[0], "message": message}

    return httpx2.Response(200, json={**reply, "choices": [choice]})


def chat_saying(content: object) -> httpx2.Response:
    """The reply chat.json holds with `content` as the model's words, a string or whatever a route may send in its place."""

    return chat_with({"role": "assistant", "content": content})


def said() -> str:
    """The model's words in chat.json: the JSON text the answered record is read from."""

    reply = json.loads((RESPONSES / "chat.json").read_text(encoding="utf-8"))

    return reply["choices"][0]["message"]["content"]


def unanswered(model: str, failure: Failure, attempts: int = 1) -> Classification:
    """The record of a request the route failed for `model`: no model, tokens or answers, `failure` and the `attempts` made."""

    return Classification(
        requested_model=model,
        model=None,
        backend="chat",
        calibrated=False,
        input_tokens=None,
        output_tokens=None,
        attempts=attempts,
        failure=failure,
        hold=None,
        answers={},
    )


def exchanged(
    answers: Iterable[Answer],
    requests: Sequence[ClassifyRequest] = (TEXT_REQUEST,),
    *,
    model: str = CHAT,
    retry: Retry = RETRY,
    clock: StillClock | None = None,
    window: int = 1,
    endpoint: Endpoint = ENDPOINT,
    env: Mapping[str, str] = ENV,
) -> Exchange:
    """The requests answered through the route under `model`, the retry settings and the clock, up to `window` at once, the client built from `endpoint` against `env`."""

    route = Route(list(answers), RESPONSES)
    still = clock if clock is not None else StillClock()
    posting = Posting(
        model,
        endpoint,
        retry,
        still.clock(),
        threading.Event(),
    )
    client = client_of(endpoint, env, route.client())

    records = list(
        classified(client, posting, PROMPTS, requests, window, credentials=frozenset())
    )

    return Exchange(route.sent, records, still.sleeps)

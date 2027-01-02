"""What the draft call's tests share: the hand-written test data under tests/data/draft, read once, the canned replies answered through the route stand-in, and the exchange one run is."""

import json
import threading
from collections.abc import Iterable, Mapping, Sequence

import httpx2
from helpers.chat_route import RETRY, Answer, Exchange, Route, StillClock
from helpers.endpoint import ENDPOINT, KEY_VARIABLE, TOKEN

from thirdviewbench.client import client_of
from thirdviewbench.contracts.draft import Draft, DraftFailure, DraftRequest, Opening
from thirdviewbench.data.audit.chat import Posting
from thirdviewbench.data.build.draft.draft import drafted
from thirdviewbench.retry import Retry
from thirdviewbench.workers import PACKAGE, Endpoint

DATA = PACKAGE / "tests" / "data" / "draft"
RESPONSES = DATA / "responses"
BODIES = DATA / "bodies"

# The model the posting names, which a request without its own goes to, and the model the canned replies name.
MODEL = "example-chat-model"
REPLIED_MODEL = "example-chat-model-2026-01-01"

# The three hand-written requests: free text with a cap, a JSON reply under a schema, and one naming its own model and a reasoning effort.
TEXT_LINE, FACTS_LINE, REASONED_LINE = (
    (DATA / "requests.jsonl").read_text(encoding="utf-8").splitlines()
)
TEXT_REQUEST = DraftRequest.model_validate_json(TEXT_LINE)
FACTS_REQUEST = DraftRequest.model_validate_json(FACTS_LINE)
REASONED_REQUEST = DraftRequest.model_validate_json(REASONED_LINE)

# The records the canned replies must become, in the order of expected.jsonl: text, facts, not JSON, outside its schema, refused, spent, reasoned, held.
EXPECTED_LINES = (DATA / "expected.jsonl").read_text(encoding="utf-8").splitlines()
EXPECTED = [Draft.model_validate_json(line) for line in EXPECTED_LINES]
TEXT_DRAFT, FACTS_DRAFT, NOT_JSON, WRONG_SHAPE, REFUSED, SPENT, REASONED, HELD = (
    EXPECTED
)

# The environment the client reads the key from.
ENV = {KEY_VARIABLE: TOKEN}


def exchanged(
    answers: Iterable[Answer],
    requests: Sequence[DraftRequest] = (TEXT_REQUEST,),
    *,
    model: str = MODEL,
    retry: Retry = RETRY,
    clock: StillClock | None = None,
    window: int = 1,
    endpoint: Endpoint = ENDPOINT,
    env: Mapping[str, str] = ENV,
) -> Exchange[Draft | None]:
    """The requests answered through the route under `model`, the retry settings and the clock, up to `window` at once, the client built from `endpoint` against `env`."""

    route = Route(list(answers), RESPONSES)
    still = clock if clock is not None else StillClock()
    posting = Posting(
        model,
        endpoint,
        retry,
        still.clock(),
        threading.Event(),
        credentials=frozenset(),
    )
    client = client_of(endpoint, env, route.client())

    records = list(drafted(client, posting, requests, window))

    return Exchange(route.sent, records, still.sleeps)


def shaped(expected: Draft, words: str, reply_bytes: int, opening: Opening) -> Draft:
    """The failed record `expected` with a shape failure in `words` in its failure's place, the reply's figures as the test counted them off the canned text by hand: its UTF-8 bytes and what it opens with."""

    failure = DraftFailure(
        kind="shape",
        status=None,
        retry_after=None,
        message=words,
        reply_bytes=reply_bytes,
        opening=opening,
    )

    return expected.model_copy(update={"failure": failure})


def reply_in(file: str) -> dict[str, object]:
    """The canned reply `file` holds, parsed."""

    parsed: dict[str, object] = json.loads(
        (RESPONSES / file).read_text(encoding="utf-8")
    )
    return parsed


def with_message(file: str, message: dict[str, object]) -> httpx2.Response:
    """The canned reply `file` holds with its first choice's message replaced."""

    reply = reply_in(file)
    choices = reply["choices"]
    assert isinstance(choices, list)
    choice = {**choices[0], "message": message}

    return httpx2.Response(200, json={**reply, "choices": [choice]})


def saying(file: str, content: object) -> httpx2.Response:
    """The canned reply `file` holds with `content` as the model's words, a string or whatever a route may send in its place, and no refusal."""

    return with_message(
        file, {"role": "assistant", "content": content, "refusal": None}
    )

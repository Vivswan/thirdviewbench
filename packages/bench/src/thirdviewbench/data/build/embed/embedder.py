"""The embed call: one record per request through POST /embeddings of the endpoint group the caller names, under the retry settings, which the fill and the draft stage share.

The request's texts go as the route's input list, the model from the posting or the request's
own, and the width as dimensions when the request asks one, nothing else: no encoding_format, so
the route answers floats. The reply's data list is read by each datum's index, never by the order
the route lists them in, one vector per text, and the usage's prompt_tokens as the texts' count
together, a whole JSON number as the chat route's reading takes one, None when the reply carries
none; the reply's model field is never read, so a gateway that leaves it empty answers all the
same. The request and the record are the pydantic models of
thirdviewbench.contracts.embed.

The body is posted through the client's own post, not its embeddings.create: that call puts
encoding_format base64 into the body unless the caller names a format (openai 3.77.0,
lib/_parsing/_embeddings.py, prepare_embedding_request), names one when given, and decodes a
base64 reply into float32 values, where the pinned body carries no format and the record carries
the route's own numbers, a whole one whole.

A status the policy does not retry is the request's failed record by the status; a Retry-After
past the cap is its held record, for the caller to wait out and ask again; a reply the call cannot
use, an empty body, one that is not JSON, or one outside the route's shape (a data list of
another count than the texts, an index not each text's once, a vector of another width than
asked, a value the record refuses), is its failed record by the kind and the fixed words, nothing
of the reply in it. The contract's failure has a kind for the route's fault, as the classify
call's does, so a reply the route shaped wrongly costs the request alone, never the run.
"""

import os
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import partial

import httpx2
from openai import AsyncOpenAI

from thirdviewbench.client import opened
from thirdviewbench.contracts.classify import Failure, Hold
from thirdviewbench.contracts.embed import Embedding, EmbedRequest
from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.data.audit.call.chat import (
    OUTSIDE_SHAPE,
    READING_FAULTS,
    Failed,
    Held,
    Outcome,
    Posting,
    UnusableReplyError,
    failure,
    loaded,
    tokens_of,
    with_client,
    with_retries,
)

# The embeddings route, posted by its path under the base URL as given, whatever the group's --api.
ROUTE = "/embeddings"

# What embeds requests, up to `window` at once, the records in request order: the call below, or a test's stand-in.
type Embed = Callable[
    [Posting, Iterable[EmbedRequest], int], Iterator[Embedding | None]
]


@dataclass(frozen=True)
class Answered:
    """What the route answered for one request, before the record's contract reads it: one embedding per text in the texts' order, laid by the reply's indices, as given, and the prompt token count, a whole number, None when the reply carries none."""

    vectors: list[object]
    input_tokens: int | None


def body_of(request: EmbedRequest, model: str) -> dict[str, object]:
    """The body posted for `request` to `model`: the texts as the route's input list, and the width as dimensions when the request asks one, nothing else."""

    body: dict[str, object] = {"model": model, "input": request.texts}
    if request.dimensions is not None:
        body["dimensions"] = request.dimensions

    return body


def placed(datum: object, count: int) -> tuple[int, object] | None:
    """The text one datum answers for, by its index, with the embedding it carries as given: the index a whole number below `count`, a JSON number with no fraction included, never a bool; None for anything else."""

    if not isinstance(datum, dict):
        return None

    index = datum.get("index")
    if isinstance(index, bool):
        return None

    if isinstance(index, float) and index.is_integer():
        index = int(index)

    if not isinstance(index, int) or not 0 <= index < count:
        return None

    return index, datum.get("embedding")


def vectors_of(reply: dict[str, object], request: EmbedRequest) -> list[object]:
    """The reply's embeddings in the texts' order, each read off the datum whose index names the text, as the route gave them.

    Raises:
        UnusableReplyError: the data list is no list of one datum per text, or the indices are not each text's once, in fixed words.
    """

    data = reply.get("data")
    count = len(request.texts)
    if not isinstance(data, list) or len(data) != count:
        raise UnusableReplyError("outside_schema", OUTSIDE_SHAPE)

    embeddings: dict[int, object] = {}
    for datum in data:
        laid = placed(datum, count)
        if laid is None or laid[0] in embeddings:
            raise UnusableReplyError("outside_schema", OUTSIDE_SHAPE)

        index, embedding = laid
        embeddings[index] = embedding

    # As many data as texts, every index in range and none twice: each text has its datum.
    return [embeddings[position] for position in range(count)]


def read(reply: object, request: EmbedRequest) -> Answered:
    """The reply read into what the record needs, its envelope checked where the record relies on it: the vectors by index, and the count as the chat route reads one, a whole JSON number or none, a bool, a string or a fraction outside the shape.

    Raises:
        UnusableReplyError: the reply is no object, its data list is outside the route's shape, or its count is no whole number, in fixed words.
    """

    if not isinstance(reply, dict):
        raise UnusableReplyError("outside_schema", OUTSIDE_SHAPE)

    vectors = vectors_of(reply, request)
    try:
        counted = tokens_of(reply, "prompt_tokens")
    except UnusableReplyError:
        refuse(UnusableReplyError("outside_schema", OUTSIDE_SHAPE))

    return Answered(vectors, counted)


def unanswered_record(
    request: EmbedRequest,
    model: str,
    attempts: int,
    failed: Failure | None,
    hold: Hold | None,
) -> Embedding:
    """The record of a request that answered nothing, the failure or the hold in the vectors' place, with no vector and no token count."""

    return Embedding(
        id=request.id,
        requested_model=model,
        vectors=[],
        input_tokens=None,
        attempts=attempts,
        failure=failed,
        hold=hold,
    )


def answered_record(
    request: EmbedRequest, model: str, answered: Answered, attempts: int
) -> Embedding:
    """The record of a request the route answered after `attempts` calls, or the failed record of a reply the contract refuses, a vector of strings or a fractional count among them, or whose vectors are not the width the request asked."""

    document = {
        "id": request.id,
        "requested_model": model,
        "vectors": answered.vectors,
        "input_tokens": answered.input_tokens,
        "attempts": attempts,
        "failure": None,
        "hold": None,
    }
    outside = failure("outside_schema", OUTSIDE_SHAPE)
    try:
        record = Embedding.model_validate(document)
    except RefusalError:
        return unanswered_record(request, model, attempts, outside, None)

    asked = request.dimensions
    if asked is not None and any(len(vector) != asked for vector in record.vectors):
        return unanswered_record(request, model, attempts, outside, None)

    return record


async def posted(
    body: dict[str, object],
    client: AsyncOpenAI,
    posting: Posting,
    *,
    credentials: frozenset[str],
) -> Outcome:
    """`body` posted to ROUTE under the client's base URL as given, through the retry policy: the raw answer, the spent failure or the hold, as with_retries() has them.

    Raises:
        RunStoppedError: the run stopped before the first call or during a wait, or the window halted on a refusal before an attempt left the client.
    """

    send = partial(client.post, ROUTE, body=body, cast_to=httpx2.Response)

    return await with_retries(send, posting=posting, credentials=credentials)


async def replied(
    request: EmbedRequest,
    _line: int,
    client: AsyncOpenAI,
    posting: Posting,
    credentials: frozenset[str],
) -> Embedding:
    """The record for one request: its vectors, or the failure or the hold in their place.

    The reply's reading raises READING_FAULTS alone past its own refusals, each the failed record
    in the fixed outside-shape words: the error's text can quote the reply.

    Raises:
        RunStoppedError: the run stopped before the first call or during a wait, or the window halted on a refusal before an attempt left the client.
    """

    model = request.model or posting.model
    outcome = await posted(
        body_of(request, model), client, posting, credentials=credentials
    )
    if isinstance(outcome, Held):
        return unanswered_record(request, model, outcome.attempts, None, outcome.hold)

    if isinstance(outcome, Failed):
        return unanswered_record(
            request, model, outcome.attempts, outcome.failure, None
        )

    try:
        answered = read(loaded(outcome.reply), request)
    except UnusableReplyError as unusable:
        return unanswered_record(
            request,
            model,
            outcome.attempts,
            failure(unusable.kind, unusable.words),
            None,
        )
    except READING_FAULTS:
        return unanswered_record(
            request,
            model,
            outcome.attempts,
            failure("outside_schema", OUTSIDE_SHAPE),
            None,
        )

    return answered_record(request, model, answered, outcome.attempts)


def embedded(
    client: AsyncOpenAI,
    posting: Posting,
    requests: Iterable[EmbedRequest],
    window: int,
    *,
    credentials: frozenset[str],
) -> Iterator[Embedding | None]:
    """Every request answered in order through `client` under `posting`, up to `window` calls at once, the client closed with the run; `credentials` the set opened() read with the client.

    Yields:
        One record per request, in request order, each as soon as the route answers: with failure set and no vector once its attempts are spent,
            its status is one the policy does not retry or the route answered outside its shape; with hold set and no vector when the route holds it;
            None for a request the run's stop left unanswered.
    """

    yield from with_client(
        client,
        requests,
        partial(replied, client=client, posting=posting, credentials=credentials),
        window,
    )


def embed(
    posting: Posting, requests: Iterable[EmbedRequest], window: int
) -> Iterator[Embedding | None]:
    """Every request answered in order by the model `posting` names through its endpoint group, or the request's own model, the key and the headers read from this process's environment, up to `window` calls at once.

    Raises:
        ValueError: the endpoint's flags cannot be posted under, as opened() refuses them, before any request is read.
    """

    sent = opened(posting.endpoint, os.environ)

    yield from embedded(
        sent.client, posting, requests, window, credentials=sent.credentials
    )

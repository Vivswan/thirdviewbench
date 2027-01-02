"""The draft call: one reply per request, written by a chat model on the chat route the calls share, POST /chat/completions or POST /responses by the group's --api, of the endpoint group the caller names, under the retry settings.

The messages go as given, the model from the posting or the request's own, and max_tokens as
max_completion_tokens and the reasoning effort when the request names them, never a temperature:
every call samples at the model's own default. The
reply's text comes back and, when the request carries a JSON Schema, its parsed JSON once it
satisfies the schema, a whole-reply fence unwrapped first. The request and the record are the
pydantic models of thirdviewbench.contracts.draft. A refusal, no text, a reply that is not JSON or
is outside its schema, or an ill-formed string is the request's failed record of kind shape, the
model's own doing, with the reply's byte count and what it opens with in place of its text; a status the policy does not retry is its failed record by the status; a
Retry-After past the cap is its held record, for the caller to wait out and ask again. A reply
outside the route's own shape is refused by the request's position and the fixed words, since the
record has no kind for the route's fault, and the caller ends the session on it.
"""

import os
from collections.abc import Callable, Iterable, Iterator
from functools import cache, partial
from typing import Any

from jsonschema import Draft202012Validator
from openai import AsyncOpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)
from referencing import Registry
from referencing.exceptions import Unresolvable

from thirdviewbench.client import opened
from thirdviewbench.contracts.classify import WORDS_BY_KIND, FailureWords, Hold
from thirdviewbench.contracts.draft import (
    Draft,
    DraftFailure,
    DraftRequest,
    Message,
    opening_of,
)
from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.data.audit.call.chat import (
    ILL_FORMED,
    NO_TEXT,
    OUTSIDE_SCHEMA,
    OUTSIDE_SHAPE,
    READING_FAULTS,
    REPLY_NOT_JSON,
    Failed,
    Held,
    Posting,
    Reply,
    Request,
    UnusableReplyError,
    content_bounds,
    posted,
    reply_of,
    unfenced,
    well_formed,
    with_client,
)
from thirdviewbench.data.audit.call.retry import RunnerRefusalError
from thirdviewbench.readers.json_text import (
    JSONDecodeError,
    JSONTextError,
    dumps,
    json_value,
)
from thirdviewbench.workers import LONE_SURROGATE

# The fixed words of this call's own refusals: a refusal the model wrote, and a reply schema whose reference nothing resolves, which the schema check cannot see and the reply's check meets.
REFUSAL: FailureWords = "the reply is a refusal"
UNRESOLVED_REFERENCE = "the reply schema refers to a schema nothing provides"

# The words of a failure the model brought on itself, the contract's shape kind: any other words of a reply's reading are the route's fault, which the record cannot carry.
SHAPE_WORDS = WORDS_BY_KIND["shape"]

# What drafts requests, up to `window` at once, the records in request order: the call below, or a test's stand-in.
type Drafting = Callable[[Posting, Iterable[DraftRequest], int], Iterator[Draft | None]]


class RefusedRequestError(RunnerRefusalError):
    """A request the call refuses, by its 1-based position among the run's requests and the fixed words: the route answered outside its shape for it, or its reply schema refers to a schema nothing provides, neither of which the record has a kind for.

    Attributes:
        request: the request refused, for a caller that names its place among its own.
        line: the request's position among the run's requests, a request sent again after a hold a new one.
        words: the fixed words, which quote nothing of the reply or the schema.
    """

    def __init__(self, request: DraftRequest, line: int, words: str) -> None:
        super().__init__(f"request {line}: {words}")
        self.request = request
        self.line = line
        self.words = words


@cache
def validator_of(schema_text: str) -> Draft202012Validator:
    """The validator of the schema `schema_text` spells, built once per distinct schema with no format checking, as the contract reads the schema, over a registry that retrieves nothing.

    A reference nothing provides is unresolvable, never fetched over the network as the library's
    default registry would fetch an https id.
    """

    return Draft202012Validator(json_value(schema_text), registry=Registry())


def message_param(message: Message) -> ChatCompletionMessageParam:
    """A request's message as the SDK's chat completions param, by its role."""

    if message.role == "system":
        return ChatCompletionSystemMessageParam(role="system", content=message.content)

    if message.role == "assistant":
        return ChatCompletionAssistantMessageParam(
            role="assistant", content=message.content
        )

    return ChatCompletionUserMessageParam(role="user", content=message.content)


def body_of(request: DraftRequest, model: str) -> Request:
    """The request posted for `request` to `model`: the messages as given, then the reply's cap and the reasoning effort when the request names them, nothing else, no temperature."""

    return Request(
        model,
        [message_param(message) for message in request.messages],
        max_completion_tokens=request.max_tokens,
        reasoning_effort=request.reasoning,
    )


def shape_failure(words: FailureWords, text: str) -> DraftFailure:
    """The failure of a reply the model shaped wrongly, in the shape kind's fixed words with the figures of `text`, the reply's: its UTF-8 bytes, a lone surrogate counted as its three, and what it opens with."""

    return DraftFailure(
        kind="shape",
        status=None,
        retry_after=None,
        message=words,
        reply_bytes=len(text.encode("utf-8", "surrogatepass")),
        opening=opening_of(text),
    )


def shaped_wrongly(reply: Reply) -> FailureWords | None:
    """How the reply is shaped wrongly before any parse, in the shape kind's words, or None: an ill-formed string in the content, the refusal or the model's name, a refusal, or no text."""

    # Asked first, whatever the reply's shape: a lone surrogate in the text, the refusal or the model's name would reach the record as an escape no UTF-8 sink takes.
    ill_formed = any(
        LONE_SURROGATE.search(field) is not None
        for field in (reply.text, reply.refusal or "", reply.model)
    )
    if ill_formed:
        return ILL_FORMED

    if reply.refusal is not None:
        return REFUSAL

    if reply.text == "":
        return NO_TEXT

    return None


def under_schema(
    text: str, schema: dict[str, Any]
) -> tuple[object, FailureWords | None]:
    """The JSON `text` holds under `schema`, a whole-reply fence unwrapped first, with None beside it; or None with the shape kind's words for a text that is not JSON, spells a lone surrogate as an escape, or is outside the schema.

    Raises:
        UnusableReplyError: text past the loader's bounds, the route's fault.
        Unresolvable: the schema refers to a schema nothing provides, which the schema check could not see.
    """

    try:
        parsed = json_value(unfenced(text))
    except JSONTextError as error:
        kind, words = content_bounds(error.kind)
        if words not in SHAPE_WORDS:
            refuse(UnusableReplyError(kind, words))

        return None, words
    except JSONDecodeError:
        return None, REPLY_NOT_JSON

    # A lone surrogate the content spelt as a JSON escape appears only once parsed, so the parsed value is checked the same way, its keys included.
    if not well_formed(parsed):
        return None, ILL_FORMED

    # The fault's place and rule stay out: a pointer into the reply would carry a property name the reply chose.
    validator = validator_of(dumps(schema, sort_keys=True))
    if not validator.is_valid(parsed):
        return None, OUTSIDE_SCHEMA

    return parsed, None


def read(reply: Reply, request: DraftRequest) -> tuple[str, object] | DraftFailure:
    """The reply's text as it came and, under the request's schema, its JSON, None in the JSON's place for free text; or the shape failure of a reply the model shaped wrongly, with the reply's figures.

    Raises:
        UnusableReplyError: text past the loader's bounds, the route's fault.
        Unresolvable: the schema refers to a schema nothing provides, which the schema check could not see.
    """

    words = shaped_wrongly(reply)
    if words is not None:
        return shape_failure(words, reply.text)

    if request.reply_schema is None:
        return reply.text, None

    parsed, words = under_schema(reply.text, request.reply_schema)
    if words is not None:
        return shape_failure(words, reply.text)

    return reply.text, parsed


def unanswered_record(
    request: DraftRequest,
    model: str,
    attempts: int,
    failure: DraftFailure | None,
    hold: Hold | None,
) -> Draft:
    """The record of a request that answered nothing, the failure or the hold in the reply's place, with no model, text, JSON or tokens."""

    return Draft(
        id=request.id,
        requested_model=model,
        reasoning=request.reasoning,
        model=None,
        text="",
        parsed=None,
        input_tokens=None,
        output_tokens=None,
        attempts=attempts,
        failure=failure,
        hold=hold,
    )


def answered_record(
    request: DraftRequest,
    model: str,
    reply: Reply,
    text: str,
    parsed: object,
    attempts: int,
) -> Draft:
    """The record of a request the route answered after `attempts` calls: the reply's model, its text, its JSON under a schema, and its usage."""

    return Draft(
        id=request.id,
        requested_model=model,
        reasoning=request.reasoning,
        model=reply.model,
        text=text,
        parsed=parsed,
        input_tokens=reply.input_tokens,
        output_tokens=reply.output_tokens,
        attempts=attempts,
        failure=None,
        hold=None,
    )


async def replied(
    request: DraftRequest,
    line: int,
    client: AsyncOpenAI,
    posting: Posting,
    credentials: frozenset[str],
) -> Draft:
    """The record for the request at 1-based `line`: its reply, or the failure or the hold in its place.

    The reply's reading raises READING_FAULTS alone past its own refusals; those are the route's
    fault, refused by the line, where a reply the model shaped wrongly is its failed record.

    Raises:
        RefusedRequestError: the route answered outside its shape, or the reply schema refers to a schema nothing provides, by the request's position and the fixed words, nothing of the reply or the schema in it.
        RunStoppedError: the run stopped before the first call or during a wait, or the window halted on a refusal before an attempt left the client.
    """

    model = request.model or posting.model
    outcome = await posted(
        body_of(request, model), client, posting, credentials=credentials
    )
    if isinstance(outcome, Held):
        return unanswered_record(request, model, outcome.attempts, None, outcome.hold)

    if isinstance(outcome, Failed):
        spent = outcome.failure
        failure = DraftFailure(
            kind=spent.kind,
            status=spent.status,
            retry_after=spent.retry_after,
            message=spent.message,
            reply_bytes=None,
            opening=None,
        )
        return unanswered_record(request, model, outcome.attempts, failure, None)

    try:
        reply = reply_of(
            outcome.reply,
            posting.endpoint.api,
            needles=posting.needles,
            credentials=credentials,
        )
        got = read(reply, request)
        if isinstance(got, DraftFailure):
            return unanswered_record(request, model, outcome.attempts, got, None)

        text, parsed = got
        return answered_record(request, model, reply, text, parsed, outcome.attempts)
    except UnusableReplyError as unusable:
        refuse(RefusedRequestError(request, line, unusable.words))
    except Unresolvable:
        refuse(RefusedRequestError(request, line, UNRESOLVED_REFERENCE))
    except READING_FAULTS:
        # A fault of the reading's own steps on a reply the checks did not foresee, the record's own bounds included: the error's text can quote the reply, so the chain is cut.
        refuse(RefusedRequestError(request, line, OUTSIDE_SHAPE))


def drafted(
    client: AsyncOpenAI,
    posting: Posting,
    requests: Iterable[DraftRequest],
    window: int,
    *,
    credentials: frozenset[str],
) -> Iterator[Draft | None]:
    """Every request answered in order through `client` under `posting`, up to `window` calls at once, the client closed with the run; `credentials` the set opened() read with the client.

    Yields:
        One record per request, in request order, each as soon as the route answers: with failure set and no text once its attempts are spent, its status is one the policy does not retry
            or the model shaped its reply wrongly; with hold set and no text when the route holds it; None for a request left unanswered: by the run's stop, by the refusal the call
            raised for it, or by the halt that refusal put on a request of its window not yet sent, a first attempt or a retry, while an answer whose request left comes in its turn.

    Raises:
        RefusedRequestError: a request the call refuses, as replied() raises it, once every record before it and every one in flight beside it has been yielded.
    """

    yield from with_client(
        client,
        requests,
        partial(replied, client=client, posting=posting, credentials=credentials),
        window,
    )


def draft(
    posting: Posting, requests: Iterable[DraftRequest], window: int
) -> Iterator[Draft | None]:
    """Every request answered in order by the model `posting` names through its endpoint group, or the request's own model, the key and the headers read from this process's environment, up to `window` calls at once.

    Raises:
        ValueError: the endpoint's flags cannot be posted under, as opened() refuses them, before any request is read.
        RefusedRequestError: a request the call refuses, as drafted() raises it.
    """

    sent = opened(posting.endpoint, os.environ)

    yield from drafted(
        sent.client, posting, requests, window, credentials=sent.credentials
    )

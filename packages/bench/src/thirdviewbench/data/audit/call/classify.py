"""The classify call: one state and its questions answered in one call on the chat route the calls share, POST /chat/completions or POST /responses by the group's --api, of the group the caller names, by the model it names, under the retry settings.

A choice question is answered with a probability per class, a yes-or-no with the probability of
yes, each the model's own words parsed from its JSON reply. The request and the record are the
pydantic models of thirdviewbench.contracts.classify. A reply the call cannot use, or a status the
policy does not retry, is the request's failed record in its turn, by the kind the contract names;
a Retry-After past the cap is the request's held record, for the caller to wait out and ask again.
An image the request names that cannot be read is refused by its position and the system's words
for the kind, never by its path, which the request stored. The lines around the questions and the
state are prompts/classify.yaml at the repository root, read once by the run that posts and
handed to every call; the record field that names it by hash is the audit's.
"""

import base64
import math
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final, cast

from openai import AsyncOpenAI
from openai.types.chat import (
    ChatCompletionContentPartParam,
    ChatCompletionUserMessageParam,
)

from thirdviewbench.client import opened
from thirdviewbench.contracts.classify import (
    ChoiceQuestion,
    Classification,
    ClassifyPrompts,
    ClassifyRequest,
    Failure,
    FailureWords,
    Hold,
    PredicateQuestion,
)
from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.data.audit.call.chat import (
    FAILS_SCHEMA,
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
    failure,
    posted,
    reply_of,
    unfenced,
    well_formed,
    with_client,
)
from thirdviewbench.readers import question_sets
from thirdviewbench.readers.json_text import JSONDecodeError, JSONTextError, json_value
from thirdviewbench.readers.question_sets import SetSource
from thirdviewbench.readers.refused import PlacedError

# What the record says of its route: the chat route, with the model's own words as the probabilities.
BACKEND = "chat"
CALIBRATED = False

# The repository's classify file, by its name under prompts/: the lines every call puts around the questions and the state.
FILE: Final = "classify.yaml"

# What a command's usage error names the classify prompts under, the file's refusal after it; the repository's file has no flag of its own.
CLASSIFY_PROMPTS: Final = "the classify prompts"

# The fixed words of the answers' reading, this call's own beside the route's.
ALL_ZERO: FailureWords = "the reply gives every class a probability of zero"


# What answers classify requests under the lines around them, up to `window` at once, the records in request order: the call below, or a test's stand-in.
type Classify = Callable[
    [Posting, ClassifyPrompts, Iterable[ClassifyRequest], int],
    Iterator[Classification | None],
]


@dataclass(frozen=True)
class Answers:
    """What the route answered, before the request's own fields complete the record."""

    model: object
    answers: dict[str, dict[str, object]]
    input_tokens: int | None
    output_tokens: int | None


def shipped() -> SetSource[ClassifyPrompts]:
    """The repository's classify file, prompts/classify.yaml, the lines around a request's questions and state, read through the shared loader: the sha256 of the file's bytes is the hash a record asked under it carries.

    Raises:
        ValueError: the file is missing, refused by the loader or outside the contract, named by its place under the repository.
    """

    return question_sets.shipped(FILE, ClassifyPrompts)


def question_lines(
    texts: ClassifyPrompts, question: ChoiceQuestion | PredicateQuestion
) -> list[str]:
    """The prompt's lines for one question: its name and instructions, then how it is answered."""

    lines = [f"Question {question.name}: {question.instructions}"]
    if isinstance(question, PredicateQuestion):
        lines.append(texts.predicate_line)
        return lines

    lines.append(texts.classes_line)
    lines.extend(
        f"- {choice.value}: {choice.description}" for choice in question.choices
    )
    return lines


def prompt(request: ClassifyRequest, texts: ClassifyPrompts) -> str:
    """The one prompt: the questions, the reply's shape in words, and the state last, so what a reply's slot holds, its images or its text, follows everything else alike under either modality."""

    lines = [texts.opening, ""]
    for question in request.questions:
        lines.extend(question_lines(texts, question))
        lines.append("")

    lines.extend([texts.reply_line, "", texts.state_line])
    lines.extend(f"{name}: {value}" for name, value in request.state.items())

    return "\n".join(lines)


def data_url(path: str, position: int, line: int) -> str:
    """The PNG at `path`, the image at 1-based `position` of the request at 1-based `line`, as a data URL.

    Raises:
        PlacedError: the image cannot be read, placed by the request's and the image's positions with the errno's kind, never by the path, which the request stored.
    """

    try:
        image = Path(path).read_bytes()
    except OSError as error:
        refuse(PlacedError(f"request {line}, image {position}", error))

    return f"data:image/png;base64,{base64.b64encode(image).decode('ascii')}"


def body(
    request: ClassifyRequest, texts: ClassifyPrompts, model: str, images: Sequence[str]
) -> Request:
    """The request posted for `request` to `model`: the prompt as one text part and each image as an image_url part, nothing else."""

    content: list[ChatCompletionContentPartParam] = [
        {"type": "text", "text": prompt(request, texts)}
    ]
    content.extend({"type": "image_url", "image_url": {"url": url}} for url in images)

    return Request(
        model, [ChatCompletionUserMessageParam(role="user", content=content)]
    )


def is_number(value: object) -> bool:
    """Whether `value` is a JSON number a probability can be read from: an int or a float, never a bool, which Python counts among the ints, and within a float's range, past which an integer a reply spells cannot be divided."""

    if not isinstance(value, int | float) or isinstance(value, bool):
        return False

    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def checked_choice(entry: dict[str, object], question: ChoiceQuestion) -> None:
    """Hold a choice question's entry to its reply schema: the choice one of the classes, a non-negative number for every class, nothing else.

    Raises:
        UnusableReplyError: the entry is outside the schema.
    """

    classes = [choice.value for choice in question.choices]
    probabilities = entry.get("probabilities")
    if (
        set(entry) != {"choice", "probabilities"}
        or entry["choice"] not in classes
        or not isinstance(probabilities, dict)
        or set(probabilities) != set(classes)
        or any(not is_number(p) or p < 0 for p in probabilities.values())
    ):
        raise UnusableReplyError("outside_schema", OUTSIDE_SCHEMA)


def checked_predicate(entry: dict[str, object]) -> None:
    """Hold a yes-or-no question's entry to its reply schema: the probability of yes in [0, 1], nothing else.

    Raises:
        UnusableReplyError: the entry is outside the schema.
    """

    probability = entry.get("probability")
    if (
        set(entry) != {"probability"}
        or not is_number(probability)
        or not 0 <= probability <= 1
    ):
        raise UnusableReplyError("outside_schema", OUTSIDE_SCHEMA)


def checked_reply(
    parsed: object, request: ClassifyRequest
) -> dict[str, dict[str, object]]:
    """The reply's object held to the schema the prompt asked for: one entry per question name, nothing else, each entry its question's shape.

    Raises:
        UnusableReplyError: the reply is outside its schema, said without a word of the text, since a pointer into the reply would carry a property name the reply chose.
    """

    names = {question.name for question in request.questions}
    if not isinstance(parsed, dict) or set(parsed) != names:
        raise UnusableReplyError("outside_schema", OUTSIDE_SCHEMA)

    for question in request.questions:
        entry = parsed[question.name]
        if not isinstance(entry, dict):
            raise UnusableReplyError("outside_schema", OUTSIDE_SCHEMA)

        if isinstance(question, ChoiceQuestion):
            checked_choice(entry, question)
        else:
            checked_predicate(entry)

    return parsed


def entries_of(content: str, request: ClassifyRequest) -> dict[str, dict[str, object]]:
    """The reply's JSON object, a whole-reply fence unwrapped first.

    Raises:
        UnusableReplyError: the content is no JSON, or does not fit the schema the prompt asked for, said without a word of the text.
    """

    try:
        parsed = json_value(unfenced(content))
    except JSONTextError as error:
        refuse(UnusableReplyError(*content_bounds(error.kind)))
    except JSONDecodeError:
        refuse(UnusableReplyError("not_json", REPLY_NOT_JSON))

    return checked_reply(parsed, request)


def normalized(probabilities: dict[str, float]) -> dict[str, float]:
    """The probabilities scaled to sum to one, since a chat model's figures are its own words.

    Each weight is divided by the largest first, so weights at a float's top still total a finite
    figure where their plain sum is infinity and the division gave every class zero; the total is
    then added left to right, never compensated as sum() sums floats, and the pinned records'
    figures are that division's, byte for byte.

    Raises:
        UnusableReplyError: every class has a probability of zero.
    """

    largest = max(probabilities.values())
    if largest == 0:
        raise UnusableReplyError("outside_schema", ALL_ZERO)

    shares = {cls: probability / largest for cls, probability in probabilities.items()}
    total = 0.0
    for share in shares.values():
        total = total + share

    return {cls: share / total for cls, share in shares.items()}


def answer_of(
    entry: dict[str, object], question: ChoiceQuestion | PredicateQuestion
) -> dict[str, object]:
    """One answer as the record carries it: the probability of yes, or the class chosen with one probability per class in the order offered, the route reporting no confidence."""

    if isinstance(question, PredicateQuestion):
        return {
            "type": "predicate",
            "probability": entry["probability"],
            "confidence": None,
        }

    listed = cast(dict[str, float], entry["probabilities"])
    probabilities = {choice.value: listed[choice.value] for choice in question.choices}

    return {
        "type": "choice",
        "choice": entry["choice"],
        "probabilities": normalized(probabilities),
        "confidence": None,
    }


def answers(reply: Reply, request: ClassifyRequest) -> Answers:
    """The reply read into one answer per question of `request`: a refusal refuses every question, and a reply the call cannot use names by its kind what it lacks.

    Raises:
        UnusableReplyError: the reply has no text, is not JSON, or is outside the schema asked.
    """

    if reply.refusal is not None:
        refused = {question.name: {"type": "refusal"} for question in request.questions}
        return Answers(reply.model, refused, reply.input_tokens, reply.output_tokens)

    if reply.text.strip() == "":
        raise UnusableReplyError("empty_content", NO_TEXT)

    entries = entries_of(reply.text, request)
    answered = {
        question.name: answer_of(entries[question.name], question)
        for question in request.questions
    }

    return Answers(reply.model, answered, reply.input_tokens, reply.output_tokens)


def unanswered_record(
    attempts: int, model: str, failed: Failure | None, hold: Hold | None
) -> Classification:
    """The record of a request that answered nothing, the failure or the hold in the answers' place, with no model, tokens or answers."""

    return Classification(
        requested_model=model,
        model=None,
        backend=BACKEND,
        calibrated=CALIBRATED,
        input_tokens=None,
        output_tokens=None,
        attempts=attempts,
        failure=failed,
        hold=hold,
        answers={},
    )


def answered_record(answered: Answers, attempts: int, model: str) -> Classification:
    """The record of a request the route answered after `attempts` calls, or, when that record cannot be written as it is, the record of that failure.

    A string of the reply that is not well formed is said before the contract would refuse it as
    a pattern's miss; answers outside the contract fail the schema.
    """

    record = {
        "requested_model": model,
        "model": answered.model,
        "backend": BACKEND,
        "calibrated": CALIBRATED,
        "input_tokens": answered.input_tokens,
        "output_tokens": answered.output_tokens,
        "attempts": attempts,
        "failure": None,
        "hold": None,
        "answers": answered.answers,
    }
    if not well_formed(record):
        return unanswered_record(
            attempts, model, failure("outside_schema", ILL_FORMED), None
        )

    try:
        return Classification.model_validate(record)
    except RefusalError:
        return unanswered_record(
            attempts, model, failure("outside_schema", FAILS_SCHEMA), None
        )


async def answered(
    request: ClassifyRequest,
    line: int,
    client: AsyncOpenAI,
    posting: Posting,
    texts: ClassifyPrompts,
    credentials: frozenset[str],
) -> Classification:
    """The record for the request at 1-based `line`: its answers, or the failure or the hold in their place.

    The reply's reading, reply_of() and answers(), and the record's making from what it read
    raise READING_FAULTS alone past their own refusals, each the failed record in the fixed
    outside-shape words.

    Raises:
        PlacedError: an image the request names cannot be read, by the request's and the image's positions and the errno's kind.
        RunStoppedError: the run stopped before the first call or during a wait, or the window halted on a refusal before an attempt left the client.
    """

    images = [
        data_url(path, position, line)
        for position, path in enumerate(request.images, 1)
    ]
    outcome = await posted(
        body(request, texts, posting.model, images),
        client,
        posting,
        credentials=credentials,
    )
    if isinstance(outcome, Held):
        return unanswered_record(outcome.attempts, posting.model, None, outcome.hold)

    if isinstance(outcome, Failed):
        return unanswered_record(outcome.attempts, posting.model, outcome.failure, None)

    try:
        reply = reply_of(
            outcome.reply,
            posting.endpoint.api,
            needles=posting.needles,
            credentials=credentials,
        )
        return answered_record(answers(reply, request), outcome.attempts, posting.model)
    except UnusableReplyError as unusable:
        return unanswered_record(
            outcome.attempts,
            posting.model,
            failure(unusable.kind, unusable.words),
            None,
        )
    except READING_FAULTS:
        # A fault of the reading's own steps on a reply the checks did not foresee is a reply outside the route's shape, in fixed words: the error's text can quote the reply.
        return unanswered_record(
            outcome.attempts,
            posting.model,
            failure("outside_schema", OUTSIDE_SHAPE),
            None,
        )


def classified(
    client: AsyncOpenAI,
    posting: Posting,
    texts: ClassifyPrompts,
    requests: Iterable[ClassifyRequest],
    window: int,
    *,
    credentials: frozenset[str],
) -> Iterator[Classification | None]:
    """Every request answered in order through `client` under `posting`, the lines of `texts` around it, up to `window` calls at once, the client closed with the run; `credentials` the set opened() read with the client.

    Yields:
        One record per request, in request order, each as soon as the route answers: with failure set, its kind and no answers once its attempts are spent,
            its status is one the policy does not retry or its reply cannot be used; with hold set and no answers when the route holds it; None for a request the run's stop left unanswered.

    Raises:
        PlacedError: an image a request names cannot be read, by the request's and the image's positions and the errno's kind, with every record before it already yielded.
    """

    yield from with_client(
        client,
        requests,
        partial(
            answered,
            client=client,
            posting=posting,
            texts=texts,
            credentials=credentials,
        ),
        window,
    )


def classify(
    posting: Posting,
    texts: ClassifyPrompts,
    requests: Iterable[ClassifyRequest],
    window: int,
) -> Iterator[Classification | None]:
    """Every request answered in order by the model `posting` names through its endpoint group, the lines of `texts` around it, the key and the headers read from this process's environment, up to `window` calls at once.

    Raises:
        ValueError: the endpoint's flags cannot be posted under, as opened() refuses them, before any request is read.
        PlacedError: an image a request names cannot be read, as classified() raises it.
    """

    sent = opened(posting.endpoint, os.environ)

    yield from classified(
        sent.client, posting, texts, requests, window, credentials=sent.credentials
    )

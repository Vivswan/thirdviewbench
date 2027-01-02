"""The records the classify call reads and writes: one state with its questions in, one answer per question out."""

from collections import Counter
from collections.abc import Iterable
from typing import Annotated, ClassVar, Literal, Self

from pydantic import ConfigDict, Field, field_validator, model_validator

from thirdviewbench.contracts.questions import ClassName, Name
from thirdviewbench.contracts.refusal import TEXT_RULE, Contract, SetContract, Text
from thirdviewbench.contracts.root import NonEmpty, WorkerPath
from thirdviewbench.contracts.sessions import ModelId

# Python's re and JavaScript read this alike: (?![\s\S]) is the end of input, [\s\S] any character.
NAME_PATTERN = r"^(?!__proto__(?![\s\S]))[\s\S]+(?![\s\S])"

# Why a request failed, as its record names it: an HTTP status, retried and spent or never retried; a connection error or a timeout spent; or a reply the call could not use, text that is not JSON, JSON outside the schema asked, or empty content.
FailureKind = Literal[
    "status",
    "connection",
    "timeout",
    "not_json",
    "outside_schema",
    "empty_content",
]

# The closed set of words a failure record carries, the contract's own type and every call's: a member of this set, never a byte of a reply's body or headers, a key, a URL, a model identifier or a path; the status figure rides in its own field.
FailureWords = Literal[
    "the route answered with an HTTP status",
    "the connection failed",
    "the call timed out",
    "the route answered with an empty body",
    "the route answered with a body that is not JSON",
    "the route answered outside its shape",
    "the reply is a refusal",
    "the reply has no text",
    "the reply has no choices",
    "the reply is not JSON",
    "the reply is outside its schema",
    "the reply carries an ill-formed string, a lone surrogate",
    "the reply answers no question asked",
    "the reply gives no probability for a question",
    "the reply gives no choice for a question",
    "the reply gives every class a probability of zero",
    "the reply lists no probability for a class offered",
    "the answers fail the schema",
]

# Each kind's words, the classify and embed kinds and the draft's one shape kind: a record's words are among its kind's.
WORDS_BY_KIND: dict[str, frozenset[FailureWords]] = {
    "status": frozenset({"the route answered with an HTTP status"}),
    "connection": frozenset({"the connection failed"}),
    "timeout": frozenset({"the call timed out"}),
    "empty_content": frozenset(
        {
            "the route answered with an empty body",
            "the reply has no text",
            "the reply has no choices",
        }
    ),
    "not_json": frozenset(
        {"the route answered with a body that is not JSON", "the reply is not JSON"}
    ),
    "outside_schema": frozenset(
        {
            "the route answered outside its shape",
            "the reply is outside its schema",
            "the reply carries an ill-formed string, a lone surrogate",
            "the reply answers no question asked",
            "the reply gives no probability for a question",
            "the reply gives no choice for a question",
            "the reply gives every class a probability of zero",
            "the reply lists no probability for a class offered",
            "the answers fail the schema",
        }
    ),
    "shape": frozenset(
        {
            "the reply is a refusal",
            "the reply has no text",
            "the reply is not JSON",
            "the reply is outside its schema",
            "the reply carries an ill-formed string, a lone surrogate",
        }
    ),
}


# The route's Retry-After a failure carries, in seconds: a whole count a whole number and a fraction a float, both strict, so a record reads back byte for byte as the call wrote one.
RetryAfter = (
    Annotated[int, Field(strict=True, ge=0)]
    | Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
)


def failure_words(status: int | None, message: str) -> str:
    """The failure as a line says it: HTTP and the status figure for a status, the record's fixed words otherwise."""

    if status is not None:
        return f"HTTP {status}"

    return message


def words_of_kind(kind: str, message: str) -> None:
    """Refuse a record whose words are another kind's, which the schema's one enum cannot say.

    Raises:
        ValueError: the words are not among the kind's.
    """

    if message not in WORDS_BY_KIND[kind]:
        raise ValueError(f"the words are not the {kind} kind's")


class Choice(Contract):
    """One class a choice question offers and the criterion it is chosen on."""

    model_config = ConfigDict(extra="forbid", regex_engine="python-re")

    value: Annotated[str, Field(pattern=NAME_PATTERN), TEXT_RULE] = Field(
        description="The class name, never __proto__, which a JSON Schema validator drops from declared keys."
    )
    description: Text = Field(description="The criterion the class is chosen on.")


class ChoiceQuestion(Contract):
    """A question answered with one of its classes and a probability per class."""

    model_config = ConfigDict(extra="forbid", regex_engine="python-re")

    type: Literal["choice"]
    name: Annotated[str, Field(pattern=NAME_PATTERN), TEXT_RULE] = Field(
        description="The question's name, the key of its answer, never __proto__, which a JSON Schema validator drops from declared keys."
    )
    instructions: Text = Field(
        description="What the model is asked to decide about the state."
    )
    choices: list[Choice] = Field(
        min_length=2,
        description="The classes offered, at least two, in order, each value distinct.",
    )

    @field_validator("choices")
    @classmethod
    def distinct_values(cls, choices: list[Choice]) -> list[Choice]:
        """Refuse a class offered twice, which the schema cannot say of objects."""

        twice = repeated(choice.value for choice in choices)
        if twice:
            raise ValueError(f"choices offer {', '.join(twice)} more than once")

        return choices


class PredicateQuestion(Contract):
    """A yes-or-no question, answered with the probability of yes."""

    model_config = ConfigDict(extra="forbid", regex_engine="python-re")

    type: Literal["predicate"]
    name: Annotated[str, Field(pattern=NAME_PATTERN), TEXT_RULE] = Field(
        description="The question's name, the key of its answer, never __proto__, which a JSON Schema validator drops from declared keys."
    )
    instructions: Text = Field(
        description="What the model is asked to decide about the state, as a yes-or-no question."
    )


Question = Annotated[ChoiceQuestion | PredicateQuestion, Field(discriminator="type")]


class ClassifyPrompts(SetContract):
    """The classify call's lines around a question set's questions and the state: prompts/classify.yaml at the repository root, which every record asked under it names by the sha256 of its bytes."""

    model_config = ConfigDict(extra="forbid")

    what: ClassVar[str] = "a classify prompts file"

    opening: NonEmpty = Field(
        description="The prompt's first line: what the model does with the questions and the state below them."
    )
    predicate_line: NonEmpty = Field(
        description="The line after a yes-or-no question: how it is answered."
    )
    classes_line: NonEmpty = Field(
        description="The line a choice question's classes follow, one per line."
    )
    reply_line: NonEmpty = Field(
        description="The reply's shape in words, after the questions."
    )
    state_line: NonEmpty = Field(
        description="The line the state's name-value pairs follow, one per line."
    )


class ClassifyRequest(Contract):
    """One state and the questions asked about it in one call."""

    model_config = ConfigDict(extra="forbid")

    state: dict[Text, Text] = Field(
        description="Named text fields, sent as 'name: value' lines of the prompt."
    )
    images: list[WorkerPath] = Field(
        default_factory=list,
        description="PNG paths, absolute, each sent as a data URL.",
    )
    questions: list[Question] = Field(
        min_length=1,
        description="The questions, at least one, each name distinct.",
    )

    @field_validator("questions")
    @classmethod
    def distinct_names(
        cls, questions: list[ChoiceQuestion | PredicateQuestion]
    ) -> list[ChoiceQuestion | PredicateQuestion]:
        """Refuse two questions of one name, which the schema cannot say of objects."""

        twice = repeated(question.name for question in questions)
        if twice:
            raise ValueError(f"questions repeat the name(s) {', '.join(twice)}")

        return questions


class ChoiceAnswer(Contract):
    """The answer to a choice question."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"]
    choice: ClassName = Field(description="The class chosen.")
    probabilities: dict[ClassName, Annotated[float, Field(ge=0, le=1)]] = Field(
        description="One probability per class of the question, each in [0, 1]."
    )
    confidence: float | None = Field(
        description="The route's confidence in the choice, None where the route reports none."
    )


class PredicateAnswer(Contract):
    """The answer to a yes-or-no question."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["predicate"]
    probability: Annotated[float, Field(ge=0, le=1)] = Field(
        description="The probability of yes."
    )
    confidence: float | None = Field(
        description="The route's confidence in the answer, None where the route reports none."
    )


class Refusal(Contract):
    """The route declined to answer this question."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["refusal"]


Answer = Annotated[
    ChoiceAnswer | PredicateAnswer | Refusal, Field(discriminator="type")
]


def kind_with_its_fields(
    kind: str, status: int | None, retry_after: float | None
) -> None:
    """Refuse a status failure without its status, another kind with one, or a Retry-After on any kind but a status, which the schema cannot say: the one rule the classify and the draft failure shapes share.

    Raises:
        ValueError: the fields disagree with the kind.
    """

    if (status is None) == (kind == "status"):
        raise ValueError("a status failure carries its status, every other kind none")
    if retry_after is not None and kind != "status":
        raise ValueError("a Retry-After rides on a status failure alone")


class Failure(Contract):
    """Why a request failed: its kind, the HTTP status beside a status kind, and its fixed words, a member of the closed set FailureWords lists and of its kind's, so nothing of a reply reaches the record."""

    model_config = ConfigDict(extra="forbid")

    kind: FailureKind = Field(
        description="An HTTP status, a connection error or a timeout, as the last attempt met it, or a reply the call could not use: text that is not JSON, JSON outside the schema asked, or empty content."
    )
    status: int | None = Field(
        description="The HTTP status for a status failure, None for every other kind."
    )
    retry_after: RetryAfter | None = Field(
        description=(
            "The route's Retry-After on the last attempt of a status failure, in seconds as the "
            "call read it and within its cap, since a longer ask is a hold: the caller's retry "
            "waits it out, a whole count written whole. None when the route named none, and for "
            "every other kind."
        ),
    )
    message: FailureWords = Field(
        description="The failure in fixed words, one of the closed set FailureWords lists and among its kind's: never the route's or a reply's text, a key, a URL or a path; the status figure is the status field's."
    )

    @property
    def by_kind(self) -> str:
        """The failure by kind alone, as a line says it: status <n> for a status, the kind's name otherwise, never the message."""

        if self.status is not None:
            return f"status {self.status}"

        return self.kind

    @property
    def words(self) -> str:
        """The failure as a line says it: HTTP and the status figure for a status, the fixed words otherwise."""

        return failure_words(self.status, self.message)

    @model_validator(mode="after")
    def status_with_its_kind(self) -> Self:
        """Refuse fields that disagree with the kind, by the rule the two failure shapes share."""

        kind_with_its_fields(self.kind, self.status, self.retry_after)

        return self

    @model_validator(mode="after")
    def words_with_their_kind(self) -> Self:
        """Refuse words that are another kind's."""

        words_of_kind(self.kind, self.message)

        return self


class Hold(Contract):
    """A budget hold the route asked for: a Retry-After past the cap, as the instant the budget resets, which the caller waits out as a whole before asking the call again."""

    model_config = ConfigDict(extra="forbid")

    reset_at: (
        Annotated[int, Field(gt=0, strict=True)]
        | Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)]
    ) = Field(
        description=(
            "The instant the route's budget resets, in seconds since the Unix epoch: the "
            "clock as the route answered plus its Retry-After, or the HTTP-date it named. A "
            "whole instant is a JSON number with no fraction, as the call writes one, so "
            "a record reads back byte for byte. The holds for one reset carry one instant, "
            "however late each is read."
        ),
    )


class Classification(Contract):
    """One record per request: the recorded backend and one answer per question, the failure that left the request unanswered, or the hold the route asked for."""

    model_config = ConfigDict(extra="forbid")

    requested_model: ModelId = Field(description="The --model flag as given.")
    model: ModelId | None = Field(
        description="The model as the response reports it, None when no attempt was answered."
    )
    backend: Literal["chat"] = Field(
        description="The recorded backend is chat for both chat completions and the Responses API, regardless of --api."
    )
    calibrated: Literal[False] = Field(
        description="False: the probabilities are the model's own words, choice weights normalized to sum to one."
    )
    input_tokens: int | None = Field(
        description="The response's input token count, None when it reports none."
    )
    output_tokens: int | None = Field(
        description="The response's output token count, None when it reports none."
    )
    attempts: int = Field(
        ge=1,
        description="The calls made to the route for this request, 1 when the first was answered.",
    )
    failure: Failure | None = Field(
        description="The failure when no attempt was answered or the reply could not be used, None when answered or held."
    )
    hold: Hold | None = Field(
        description="The hold the route asked for, a Retry-After past the cap, None when answered or failed. The caller asks a held request again after the hold."
    )
    answers: dict[Name, Answer] = Field(
        description="One answer per question, keyed by the question's name, empty when the request failed or was held."
    )

    @model_validator(mode="after")
    def one_shape(self) -> Self:
        """Refuse a record between the three shapes, answered, failed or held: a field's type alone cannot say which fields go together."""

        if self.failure is not None and self.hold is not None:
            raise ValueError("a request fails or is held, never both")

        unanswered = self.failure is not None or self.hold is not None
        answered = self.model is not None and len(self.answers) > 0
        if not unanswered and not answered:
            raise ValueError(
                "an answered request names its model and answers its questions"
            )

        if unanswered and len(self.answers) > 0:
            raise ValueError("a failed or held request answers no question")

        counted = self.input_tokens is not None or self.output_tokens is not None
        if unanswered and (self.model is not None or counted):
            raise ValueError(
                "a failed or held request names no model and counts no tokens"
            )

        return self


def repeated(values: Iterable[str]) -> list[str]:
    """The values seen more than once, sorted."""

    return sorted(value for value, count in Counter(values).items() if count > 1)

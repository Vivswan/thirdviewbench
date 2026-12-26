"""The records the classify script reads and writes: one state with its questions in, one answer per question out."""

from collections import Counter
from collections.abc import Iterable
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from thirdviewbench.contracts.shapes import (
    NO_KEYS,
    NULL,
    SOME_KEYS,
    STRING,
    three_shapes,
)

# Python's re and JavaScript read this alike: (?![\s\S]) is the end of input, [\s\S] any character.
NAME_PATTERN = r"^(?!__proto__(?![\s\S]))[\s\S]+(?![\s\S])"


class Choice(BaseModel):
    """One class a choice question offers and the criterion it is chosen on."""

    model_config = ConfigDict(extra="forbid", regex_engine="python-re")

    value: str = Field(
        pattern=NAME_PATTERN,
        description="The class name, never __proto__, which a JSON Schema validator drops from declared keys.",
    )
    description: str = Field(description="The criterion the class is chosen on.")


class ChoiceQuestion(BaseModel):
    """A question answered with one of its classes and a probability per class."""

    model_config = ConfigDict(extra="forbid", regex_engine="python-re")

    type: Literal["choice"]
    name: str = Field(
        pattern=NAME_PATTERN,
        description="The question's name, the key of its answer, never __proto__, which a JSON Schema validator drops from declared keys.",
    )
    instructions: str = Field(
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


class PredicateQuestion(BaseModel):
    """A yes-or-no question, answered with the probability of yes."""

    model_config = ConfigDict(extra="forbid", regex_engine="python-re")

    type: Literal["predicate"]
    name: str = Field(
        pattern=NAME_PATTERN,
        description="The question's name, the key of its answer, never __proto__, which a JSON Schema validator drops from declared keys.",
    )
    instructions: str = Field(
        description="What the model is asked to decide about the state, as a yes-or-no question."
    )


Question = Annotated[ChoiceQuestion | PredicateQuestion, Field(discriminator="type")]


class ClassifyRequest(BaseModel):
    """One state and the questions asked about it in one call."""

    model_config = ConfigDict(extra="forbid")

    state: dict[str, str] = Field(
        description="Named text fields: one decisions input_json part, 'name: value' lines for chat."
    )
    images: list[str] = Field(
        default_factory=list,
        description="PNG paths, each sent as a data URL.",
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


class ChoiceAnswer(BaseModel):
    """The answer to a choice question."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"]
    choice: str = Field(description="The class chosen.")
    probabilities: dict[str, Annotated[float, Field(ge=0, le=1)]] = Field(
        description="One probability per class of the question, each in [0, 1]."
    )
    confidence: float | None = Field(
        description="The route's confidence in the choice, None where the route reports none."
    )


class PredicateAnswer(BaseModel):
    """The answer to a yes-or-no question."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["predicate"]
    probability: Annotated[float, Field(ge=0, le=1)] = Field(
        description="The probability of yes."
    )
    confidence: float | None = Field(
        description="The route's confidence in the answer, None where the route reports none."
    )


class Refusal(BaseModel):
    """The route declined to answer this question."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["refusal"]


Answer = Annotated[
    ChoiceAnswer | PredicateAnswer | Refusal, Field(discriminator="type")
]


class Failure(BaseModel):
    """Why a request failed: the last error, as the route or the connection reported it."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["status", "connection", "timeout"] = Field(
        description="An HTTP status the policy retries, a connection error, or a timeout."
    )
    status: int | None = Field(
        description="The HTTP status, None for a connection error or a timeout."
    )
    message: str = Field(
        description="The route's one-line message on the last attempt."
    )

    @model_validator(mode="after")
    def status_with_its_kind(self) -> Self:
        """Refuse a status failure without its status, or a connection or timeout failure with one, which the schema cannot say."""

        if (self.status is None) == (self.kind == "status"):
            raise ValueError(
                "a status failure carries its status, a connection or timeout failure none"
            )

        return self


class Hold(BaseModel):
    """A budget hold the route asked for: a Retry-After past the cap, as the instant the budget resets, which the caller waits out as a whole before asking the call again."""

    model_config = ConfigDict(extra="forbid")

    reset_at: float = Field(
        gt=0,
        strict=True,
        allow_inf_nan=False,
        description="The instant the route's budget resets, in seconds since the Unix epoch: the worker's clock as the route answered plus its Retry-After, or the HTTP-date it named. The holds for one reset carry one instant, however late each is read.",
    )
    budget: str | None = Field(
        description="The budget class the route named in x-ratelimit-exceeded, everything before its last colon, None when it named none. The per-user part after the last colon is never kept."
    )


class Classification(BaseModel):
    """One record per request: the route that answered and one answer per question, the error that failed every attempt, or the hold the route asked for."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=three_shapes(
            {"model": STRING, "answers": SOME_KEYS},
            {
                "model": NULL,
                "input_tokens": NULL,
                "output_tokens": NULL,
                "answers": NO_KEYS,
            },
        ),
    )

    requested_model: str = Field(description="The --model flag as given.")
    model: str | None = Field(
        description="The model as the response reports it, None when no attempt was answered."
    )
    backend: Literal["decisions", "chat"] = Field(
        description="The route that answered."
    )
    calibrated: bool = Field(
        description="True for a decision model, false for chat, whose probabilities are the model's own words, choice weights normalized to sum to one."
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
        description="The last error when every attempt failed, None when answered or held."
    )
    hold: Hold | None = Field(
        description="The hold the route asked for, a Retry-After past the cap, None when answered or failed. The caller asks a held request again after the hold."
    )
    answers: dict[str, Answer] = Field(
        description="One answer per question, keyed by the question's name, empty when the request failed or was held."
    )

    @model_validator(mode="after")
    def one_shape(self) -> Self:
        """Refuse a record between the three shapes, answered, failed or held, as the schema's oneOf refuses it under Ajv: pydantic reads the fields, not the oneOf."""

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

"""The records the draft script reads and writes: a chat model's reply to a list of messages in, its text and, under a schema, its parsed JSON out."""

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from thirdviewbench.contracts.classify import Hold
from thirdviewbench.contracts.shapes import (
    NO_TEXT,
    NULL,
    SOME_TEXT,
    STRING,
    three_shapes,
)


class Message(BaseModel):
    """One message of the conversation sent to the route, as chat completions take it."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, description="The message's text.")


class DraftRequest(BaseModel):
    """One drafting call: the messages, and what the reply must be. A seed is not taken: the SDK calls it best effort, and the route showed no reproduction at one seed and no system_fingerprint."""

    model_config = ConfigDict(
        extra="forbid", serialize_by_alias=True, validate_by_name=True
    )

    id: str = Field(
        min_length=1,
        description="The caller's handle for the request, echoed on the record.",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        description="The model for this request alone, None for the --model flag's, so one worker serves an ensemble's models in turn.",
    )
    messages: list[Message] = Field(
        min_length=1, description="The conversation, sent as given."
    )
    reply_schema: dict[str, Any] | None = Field(
        default=None,
        alias="schema",
        description="A JSON Schema the reply's text must parse into and satisfy, draft 2020-12 as Ajv reads it in strict mode with no format keyword, None for free text.",
    )
    temperature: float | None = Field(
        default=None,
        ge=0,
        le=2,
        description="The sampling temperature, None for the model's default.",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        description="The cap on the reply's tokens, None for the route's default.",
    )
    reasoning: Literal["low", "medium", "high"] | None = Field(
        default=None,
        description="The reasoning effort asked of a reasoning model, None to ask none.",
    )


class DraftFailure(BaseModel):
    """Why a request failed: the last transport error, or the shape of the reply."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["status", "connection", "timeout", "shape"] = Field(
        description="An HTTP status the policy retries, a connection error, a timeout, or a reply refused, not JSON or outside its schema, which is not retried."
    )
    status: int | None = Field(description="The HTTP status, None for the other kinds.")
    message: str = Field(
        description="The route's one-line message on the last attempt, the refusal's text, or the first fault of the reply's shape."
    )

    @model_validator(mode="after")
    def status_with_its_kind(self) -> Self:
        """Refuse a status failure without its status, or another kind with one, which the schema cannot say."""

        if (self.status is None) == (self.kind == "status"):
            raise ValueError(
                "a status failure carries its status, the other kinds carry none"
            )

        return self


class Draft(BaseModel):
    """One record per request: the model's reply, the failure that ended the request, or the hold the route asked for."""

    model_config = ConfigDict(
        extra="forbid",
        serialize_by_alias=True,
        validate_by_name=True,
        json_schema_extra=three_shapes(
            {"model": STRING, "text": SOME_TEXT},
            {
                "model": NULL,
                "text": NO_TEXT,
                "json": NULL,
                "input_tokens": NULL,
                "output_tokens": NULL,
            },
        ),
    )

    id: str = Field(description="The request's id, as given.")
    requested_model: str = Field(
        description="The model asked for: the request's own, else the --model flag's."
    )
    reasoning: Literal["low", "medium", "high"] | None = Field(
        description="The reasoning effort asked, as the request gave it, None when none was."
    )
    model: str | None = Field(
        description="The model as the response reports it, None when the request failed or was held."
    )
    text: str = Field(
        description="The reply's text, empty when the request failed or was held."
    )
    parsed: Any = Field(
        alias="json",
        description="The reply parsed as JSON when the request carried a schema the reply satisfied, None otherwise.",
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
    failure: DraftFailure | None = Field(
        description="The last error when the request failed, None when answered or held."
    )
    hold: Hold | None = Field(
        description="The hold the route asked for, a Retry-After past the cap, None when answered or failed. The caller asks a held request again after the hold."
    )

    @model_validator(mode="after")
    def one_shape(self) -> Self:
        """Refuse a record between the three shapes, answered, failed or held, as the schema's oneOf refuses it under Ajv: pydantic reads the fields, not the oneOf."""

        if self.failure is not None and self.hold is not None:
            raise ValueError("a request fails or is held, never both")

        unanswered = self.failure is not None or self.hold is not None
        if not unanswered and (self.model is None or self.text == ""):
            raise ValueError("an answered request names its model and carries its text")

        emptied = self.model is None and self.text == "" and self.parsed is None
        counted = self.input_tokens is not None or self.output_tokens is not None
        if unanswered and (not emptied or counted):
            raise ValueError(
                "a failed or held request names no model, carries no text or JSON and counts no tokens"
            )

        return self

"""The records the embed script reads and writes: one text in, its vector out."""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from thirdviewbench.contracts.classify import Failure


class EmbedRequest(BaseModel):
    """One embedding call: a text, and the model and width when not the flag's and the route's."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(
        min_length=1,
        description="The caller's handle for the request, echoed on the record.",
    )
    text: str = Field(
        min_length=1,
        description="The text to embed, cut to the model's limit by the caller.",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        description="The model for this request alone, None for the --model flag's.",
    )
    dimensions: int | None = Field(
        default=None,
        ge=1,
        description="The vector's width asked of the route, None for the model's own.",
    )


class Embedding(BaseModel):
    """One record per request: the vector, or the failure that spent the attempts. The route names no model of its own, so the record carries the one asked for."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="The request's id, as given.")
    requested_model: str = Field(
        description="The model asked for: the request's own, else the --model flag's."
    )
    vector: list[Annotated[float, Field(allow_inf_nan=False)]] = Field(
        description="The embedding, finite floats of unit norm as the route returns it, empty when the request failed."
    )
    input_tokens: int | None = Field(
        ge=0,
        description="The usage's prompt_tokens, the text's own count, None when the request failed.",
    )
    attempts: int = Field(
        ge=1,
        description="The calls made to the route for this request, 1 when the first was answered.",
    )
    failure: Failure | None = Field(
        description="The last error when the attempts were spent, None when answered."
    )

    @model_validator(mode="after")
    def answered_or_failed(self) -> Self:
        """Refuse a record between the two shapes, which the schema cannot say."""

        if self.failure is None and (
            len(self.vector) == 0 or self.input_tokens is None
        ):
            raise ValueError(
                "an answered request carries its vector and its token count"
            )

        if self.failure is not None and (
            len(self.vector) > 0 or self.input_tokens is not None
        ):
            raise ValueError("a failed request carries no vector and no token count")

        return self

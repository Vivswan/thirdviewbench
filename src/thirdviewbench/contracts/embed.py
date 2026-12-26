"""The records the embed script reads and writes: one text in, its vector out."""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from thirdviewbench.contracts.classify import Failure, Hold
from thirdviewbench.contracts.shapes import (
    INTEGER,
    NO_ITEMS,
    NULL,
    SOME_ITEMS,
    three_shapes,
)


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
    """One record per request: the vector, the failure that spent the attempts, or the hold the route asked for. The route names no model of its own, so the record carries the one asked for."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=three_shapes(
            {"vector": SOME_ITEMS, "input_tokens": INTEGER},
            {"vector": NO_ITEMS, "input_tokens": NULL},
        ),
    )

    id: str = Field(description="The request's id, as given.")
    requested_model: str = Field(
        description="The model asked for: the request's own, else the --model flag's."
    )
    vector: list[Annotated[float, Field(allow_inf_nan=False)]] = Field(
        description="The embedding, finite floats of unit norm as the route returns it, empty when the request failed or was held."
    )
    input_tokens: int | None = Field(
        ge=0,
        description="The usage's prompt_tokens, the text's own count, None when the request failed or was held.",
    )
    attempts: int = Field(
        ge=1,
        description="The calls made to the route for this request, 1 when the first was answered.",
    )
    failure: Failure | None = Field(
        description="The last error when the attempts were spent, None when answered or held."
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
        if not unanswered and (len(self.vector) == 0 or self.input_tokens is None):
            raise ValueError(
                "an answered request carries its vector and its token count"
            )

        if unanswered and (len(self.vector) > 0 or self.input_tokens is not None):
            raise ValueError(
                "a failed or held request carries no vector and no token count"
            )

        return self

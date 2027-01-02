"""The records the embed call reads and writes: the texts of one request in, one vector per text out."""

from typing import Annotated, Self

from pydantic import ConfigDict, Field, model_validator

from thirdviewbench.contracts.classify import Failure, Hold
from thirdviewbench.contracts.refusal import TEXT_RULE, Contract, Text
from thirdviewbench.contracts.root import ModelId, NonEmpty

# One number of an embedding as the route wrote it: a whole number kept whole and a float kept a float, both strict, so a record reads back byte for byte and a bool or a string is refused.
Number = (
    Annotated[int, Field(strict=True)]
    | Annotated[float, Field(strict=True, allow_inf_nan=False)]
)

# One embedding as the route returns it: finite numbers of unit norm, never empty.
Vector = Annotated[list[Number], Field(min_length=1)]


class EmbedRequest(Contract):
    """One embedding call: the texts, one vector each in one request of the route, and the model and width when not the flag's and the route's."""

    model_config = ConfigDict(extra="forbid")

    id: Annotated[str, Field(min_length=1), TEXT_RULE] = Field(
        description="The caller's handle for the request, echoed on the record."
    )
    texts: list[NonEmpty] = Field(
        min_length=1,
        description="The texts to embed, each cut to a known model's token limit by the caller and whole for a model its table does not know, posted as the route's input list in this order.",
    )
    model: ModelId | None = Field(
        default=None,
        description="The model for this request alone, None for the --model flag's.",
    )
    dimensions: int | None = Field(
        default=None,
        ge=1,
        description="The width asked of the route for every vector, None for the model's own.",
    )


class Embedding(Contract):
    """One record per request: a vector per text, the failure that spent the attempts, or the hold the route asked for. The record carries the model asked for, whatever the reply names."""

    model_config = ConfigDict(extra="forbid")

    id: Text = Field(description="The request's id, as given.")
    requested_model: ModelId = Field(
        description="The model asked for: the request's own, else the --model flag's."
    )
    vectors: list[Vector] = Field(
        description="One embedding per text of the request, in the texts' order, each laid by the index the route gave it; empty when the request failed or was held."
    )
    input_tokens: Annotated[int, Field(strict=True, ge=0)] | None = Field(
        description="The usage's prompt_tokens, the texts' count together, a whole number and never a coerced one, None when the reply carries no usage or the request failed or was held."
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
        """Refuse a record between the three shapes, answered, failed or held: a field's type alone cannot say which fields go together."""

        if self.failure is not None and self.hold is not None:
            raise ValueError("a request fails or is held, never both")

        unanswered = self.failure is not None or self.hold is not None
        if not unanswered and len(self.vectors) == 0:
            raise ValueError("an answered request carries its vectors")

        if unanswered and (len(self.vectors) > 0 or self.input_tokens is not None):
            raise ValueError(
                "a failed or held request carries no vector and no token count"
            )

        return self

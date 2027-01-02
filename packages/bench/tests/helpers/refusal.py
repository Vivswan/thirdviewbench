"""What the refusal renderer's test modules share: the sentence planted where a key, a value or a tag is written, which no line of a refusal may carry, and a contract whose validator raises pydantic's own error types with planted words."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator
from pydantic_core import PydanticCustomError, PydanticKnownError

# A sentence planted where a key, a value or a tag is written, which no line of a refusal may carry.
SENTINEL = "could this reader take the answer from the first screen"


class Spoof(BaseModel):
    """A contract whose validator raises pydantic's own error types with planted words: a custom error under an allowed type with a planted template and context, and a known error with planted expected values."""

    model_config = ConfigDict(extra="forbid")

    text: str = "t"
    one_of: Literal["a", "b"] = "a"
    custom: bool = False
    known: bool = False

    @model_validator(mode="after")
    def spoof(self) -> Spoof:
        """Raise the planted error the document asks for."""

        if self.custom:
            raise PydanticCustomError(
                "string_type", "unknown name {name}", {"name": SENTINEL}
            )

        if self.known:
            raise PydanticKnownError("literal_error", {"expected": SENTINEL})

        return self

"""The one JSON line a worker writes on stderr when it fails, which the audit reads to tell a request's own failure from the worker's, and a timeout from a refusal."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FailureLine(BaseModel):
    """What a worker says of its failure: what failed, on which input and request, and whether a run again may get past it."""

    model_config = ConfigDict(extra="forbid")

    error: str = Field(description="The failure as the worker worded it.")
    path: str = Field(
        description='The input the failure is about: the requests file, "-" for stdin, or for sessions the log.'
    )
    kind: Literal["timeout", "refused"] = Field(
        description="A timeout, which a run again may get past, or a refusal, final for its request. A line naming no request is the worker's own failure, whatever its kind."
    )
    line: int | None = Field(
        default=None,
        description="The 1-based line of the request the failure is about, None before or outside any request; render names it beside text_hash.",
    )
    request: int | None = Field(
        default=None,
        description="sessions: the 1-based request the failure is about, None before or outside any request.",
    )
    text_hash: str | None = Field(
        default=None,
        description="render: the reply the failure is about, by its text_hash, None before or outside any reply.",
    )
    id: str | None = Field(
        default=None,
        description="draft and embed: the id of the request the failure is about, None when it had none.",
    )

    @property
    def on_request(self) -> bool:
        """Whether the line names the request it failed on, which a rerun of the others can get past. A line naming none is the worker's own failure."""

        return (self.line, self.request, self.text_hash) != (None, None, None)

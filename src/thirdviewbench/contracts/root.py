"""The files of one data tier, data/<tier>: a source's source.yaml, a trajectory's task.json, a release file, and a profile."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, Strict, StrictStr

# 64 lowercase hex digits, as hexdigest writes them: the one spelling of a hash a release file may hold.
Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

RowKind = Literal["dev", "ranked", "unranked"]

# A sequence alone: in lax mode a YAML !!set would pass as a list in an order that changes per process.
LineOnes = Annotated[list[str], Strict()]


class Source(BaseModel):
    """sources/<source>/source.yaml: where the source's sessions come from, and under what terms."""

    model_config = ConfigDict(extra="forbid")

    setting: str = Field(description="The setting the sessions were recorded in.")
    upstream_url: str = Field(description="Where the source is published.")
    license: str = Field(
        description="The license the sessions come under, its text in LICENSE.md beside this file."
    )


class Task(BaseModel):
    """sources/<source>/trajectories/<id>/task.json: what the benchmark asks on the trajectory, and how a reply is judged."""

    model_config = ConfigDict(extra="forbid")

    queries: list[str] = Field(description="The queries asked, in order.")
    rubric: list[str] = Field(
        description="The criteria a reply is judged against, one per entry."
    )


class Release(BaseModel):
    """releases/<name>.yaml: what one release of the benchmark is built from, by reference, so no session is copied per release."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="The release's name, the file's stem.")
    seed: int = Field(
        strict=True,
        description="The seed the run slices and stacks the sessions under.",
    )
    tokenizer: str = Field(description="The tokenizer the run measures lengths with.")
    trajectories: dict[StrictStr, Hash] = Field(
        description="Per trajectory id, sha256 of the trajectory's session.jsonl, 64 lowercase hex digits as hexdigest writes them."
    )
    rewordings: dict[StrictStr, LineOnes] = Field(
        description=(
            "Per profile name, the alternative phrasings of the rule's line one the release used, each a full "
            "reworded line one, in the order used. Empty when the release used the profiles' own line one everywhere."
        ),
    )
    row_kind: RowKind = Field(
        description="What the release's rows are: dev, ranked, or unranked."
    )
    profile_hash: Hash | None = Field(
        description="sha256 of the profile file the release uses, lowercase hex, None when the tier has none."
    )
    calibration_hash: Hash | None = Field(
        description=(
            "The calibration folder's hash, lowercase hex: sha256 over its files in sorted relative-path order, "
            "each as its POSIX path, a NUL, its byte length in decimal, a NUL, then its bytes. None when the tier has none."
        )
    )


class Profile(RootModel[dict[str, object]]):
    """profiles/<kind>/<name>.yaml: a mapping, its fields a later command's."""

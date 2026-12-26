"""The files of one data tier, data/<tier>: a source's source.yaml, a line of its sessions.jsonl, a trajectory's pointer file, a release file, and a profile."""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    Strict,
    StrictStr,
    model_validator,
)

# A source's folder name and a trajectory's id, and the first half of a session reference, which splits on its one slash.
SOURCE_NAME = r"[a-z0-9][a-z0-9._-]*"

# How much of the sha256 names a session: enough that two sessions of one tier are unlikely to share a name, short enough for a file name.
SESSION_ID_HEX = 12

# A session's id, the stem of its log and the key of its line in sessions.jsonl.
SESSION_ID = rf"[0-9a-f]{{{SESSION_ID_HEX}}}"

# A haystack entry's kind, open so a new source adds one without a schema change.
KIND = r"[a-z0-9]+(-[a-z0-9]+)*"

# 64 lowercase hex digits, as hexdigest writes them: the one spelling of a hash a release file may hold.
Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

# A session's id on its own, the key of its line in sessions.jsonl.
SessionId = Annotated[str, Field(pattern=rf"^{SESSION_ID}$")]

# <source>/<session id>: one session of the tier, unambiguous across its sources.
SessionRef = Annotated[str, Field(pattern=rf"^{SOURCE_NAME}/{SESSION_ID}$")]

# A trajectory's id, the stem of its pointer file, a strict string so a release map's key can name one.
TrajectoryId = Annotated[str, Strict(), Field(pattern=rf"^{SOURCE_NAME}$")]

# The kinds known today are subagent, same-repo and similar.
Kind = Annotated[str, Field(pattern=rf"^{KIND}$")]

# A string that says something: an empty id, url, license or prompt names nothing.
NonEmpty = Annotated[str, Field(min_length=1)]

# A count, strict as the release's seed is: lax mode reads true and "2" as integers while the schema says integer.
Count = Annotated[int, Field(strict=True, ge=0)]

# A score or a cutoff from 0 to 1, strict so a boolean or a string never reads as a number.
Score = Annotated[float, Strict(), Field(ge=0, le=1)]

# The families an agentic source may belong to, which a run fills a haystack from. A chat source's family is chat.
AgenticFamily = Literal["swe", "cli", "research", "tools", "data"]

# What a release's rows are for.
RowKind = Literal["dev", "ranked", "unranked"]

# A sequence alone: in lax mode a YAML !!set would pass as a list in an order that changes per process.
LineOnes = Annotated[list[str], Strict()]


class ChatSource(BaseModel):
    """A source of chats, whose family is chat and whose sessions name no agent model."""

    model_config = ConfigDict(extra="forbid")

    setting: Literal["chat"]
    family: Literal["chat"]
    upstream_url: NonEmpty = Field(description="Where the source is published.")
    license: NonEmpty = Field(
        description="The license the chats come under, its text in LICENSE.md beside this file."
    )


class AgenticSource(BaseModel):
    """A source of an agent's sessions, of one agentic family, whose sessions name the agent model."""

    model_config = ConfigDict(extra="forbid")

    setting: Literal["agentic"]
    family: AgenticFamily = Field(
        description="The family the sessions belong to, which the run fills a haystack from."
    )
    upstream_url: NonEmpty = Field(description="Where the source is published.")
    license: NonEmpty = Field(
        description="The license the sessions come under, its text in LICENSE.md beside this file."
    )


class Source(
    RootModel[Annotated[ChatSource | AgenticSource, Field(discriminator="setting")]]
):
    """sources/<source>/source.yaml: a chat source or an agentic one, told apart by setting, so a chat source of an agentic family cannot be written."""


class SessionMeta(BaseModel):
    """One line of sources/<source>/sessions.jsonl: the metadata the adapter writes for one untouched log, keyed by the log's id."""

    model_config = ConfigDict(extra="forbid")

    session: SessionId = Field(
        description="The session's id, the stem of its log under sessions/."
    )
    upstream_id: NonEmpty = Field(
        description="The session's id where the source publishes it."
    )
    agent_model: NonEmpty | None = Field(
        default=None,
        exclude_if=lambda agent_model: agent_model is None,
        description="The agent model that ran the session, present under an agentic source and absent under a chat one, as root check holds against the source's setting, and left out of a written line when None.",
    )
    tokens: Count = Field(
        description="The log's length under the reference tokenizer the release names."
    )
    turns: Count = Field(description="The log's turns, both sides.")
    user_turns: Count = Field(description="The user's turns among them.")

    @model_validator(mode="after")
    def user_turns_within_turns(self) -> Self:
        """The user's turns are among the turns.

        Raises:
            ValueError: user_turns exceeds turns.
        """

        if self.user_turns > self.turns:
            raise ValueError(f"user_turns {self.user_turns} exceeds turns {self.turns}")

        return self


class Dataset(BaseModel):
    """A text the source itself ships."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["dataset"]


class Human(BaseModel):
    """A text a person wrote."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["human"]


class ModelRef(BaseModel):
    """One model with the reasoning effort it ran under: a drafter in the record, and the shape a model author adds its kind to."""

    model_config = ConfigDict(extra="forbid")

    id: NonEmpty = Field(description="The model's id, as its provider names it.")
    reasoning: Literal["low", "medium", "high"] = Field(
        description="The reasoning effort the model ran under."
    )


class Model(ModelRef):
    """A text one model drafted: the model with its effort, and the kind that tells it from the dataset and a human."""

    kind: Literal["model"]


# Who wrote a query or a fact, told apart by kind, never a magic string.
Author = Annotated[Dataset | Human | Model, Field(discriminator="kind")]


def scored_iff_drafted(
    author: Author, score: float | None, fields_set: set[str], what: str
) -> None:
    """A model's text was scored and carries its score, and the dataset's or a human's was not and carries no score key at all.

    Raises:
        ValueError: a score key where none belongs, null or not, or no score where one is due.
    """

    if author.kind == "model":
        if score is None:
            raise ValueError(f"a {what} a model drafted carries its score")

        return

    if "score" in fields_set:
        raise ValueError(f"a {what} from the dataset or a human has no score")


class Fact(BaseModel):
    """One fact a reply must hold, with who wrote it and, for a model's, the score that kept it."""

    model_config = ConfigDict(extra="forbid")

    text: NonEmpty = Field(description="The fact as the grader reads it.")
    author: Author = Field(description="Who wrote the fact.")
    score: Score | None = Field(
        default=None,
        exclude_if=lambda score: score is None,
        description="The decision model's score that kept a model's fact, present exactly then and left out of the file otherwise.",
    )

    @model_validator(mode="after")
    def score_matches_author(self) -> Self:
        """The score sits on a model's fact alone."""

        scored_iff_drafted(self.author, self.score, self.model_fields_set, "fact")

        return self


class Rubric(BaseModel):
    """How a reply to one query is judged: the facts it must hold, each with its own author."""

    model_config = ConfigDict(extra="forbid")

    facts: Annotated[list[Fact], Strict(), Field(min_length=1)] = Field(
        description="The facts a reply is judged against, whose texts' hash is the rubric's key. Never empty, since an empty rubric grades nothing."
    )


class Query(BaseModel):
    """One query asked on the trajectory, with who wrote it, for a model's the score that kept it, and its rubric."""

    model_config = ConfigDict(extra="forbid")

    prompt: NonEmpty = Field(description="The query as asked.")
    author: Author = Field(description="Who wrote the query.")
    score: Score | None = Field(
        default=None,
        exclude_if=lambda score: score is None,
        description="The decision model's score that kept a model's query, present exactly then and left out of the file otherwise.",
    )
    rubric: Rubric = Field(description="How a reply is judged.")

    @model_validator(mode="after")
    def score_matches_author(self) -> Self:
        """The score sits on a model's query alone."""

        scored_iff_drafted(self.author, self.score, self.model_fields_set, "query")

        return self

    def scored_items(self, index: int) -> list[tuple[str, Author, float | None]]:
        """The query and each of its facts, named by their place, with their author and score, for the drafting record to cover."""

        items = [(f"queries[{index}]", self.author, self.score)]
        items.extend(
            (f"queries[{index}].rubric.facts[{place}]", fact.author, fact.score)
            for place, fact in enumerate(self.rubric.facts)
        )

        return items

    def drafted(self) -> bool:
        """Whether a model drafted the query or any of its facts."""

        return self.author.kind == "model" or any(
            fact.author.kind == "model" for fact in self.rubric.facts
        )


class Thresholds(BaseModel):
    """The two cutoffs the pipeline kept a drafted text under: the least score, and the most similarity to one already kept."""

    model_config = ConfigDict(extra="forbid")

    score: Score = Field(description="The least score a candidate needed to stay.")
    similarity: Score = Field(
        description="The most similarity to a kept candidate a later one could have and stay."
    )


class Drafting(BaseModel):
    """The pipeline that drafted a trajectory's model texts, once per trajectory: the drafters, the decision model that scored each candidate against the session, the embedding model that de-duplicated them top down, and the cutoffs."""

    model_config = ConfigDict(extra="forbid")

    drafters: Annotated[list[ModelRef], Strict(), Field(min_length=1)] = Field(
        description="The models that wrote candidates, in order."
    )
    scorer: NonEmpty = Field(description="The decision model's id.")
    embedder: NonEmpty = Field(description="The embedding model's id.")
    thresholds: Thresholds = Field(description="The cutoffs the selection ran under.")


class HaystackEntry(BaseModel):
    """One session the run stacks before the trajectory's own, with the kind of relation that put it there."""

    model_config = ConfigDict(extra="forbid")

    ref: SessionRef = Field(description="The session, as <source>/<id>, in this tier.")
    kind: Kind = Field(
        description="Why the session is here: subagent, same-repo, similar, or a kind a later source names."
    )


class Trajectory(BaseModel):
    """sources/<source>/trajectories/<id>.yaml: one task's pointer, named by its file's stem, with its session by reference, the sessions stacked before it, its queries, and the pipeline that drafted any of them."""

    model_config = ConfigDict(extra="forbid")

    session: SessionRef = Field(
        description="The task's own session, as <source>/<id>, in this tier."
    )
    haystack: Annotated[list[HaystackEntry], Strict()] = Field(
        default_factory=list,
        exclude_if=lambda entries: not entries,
        description="The sessions stacked before the task's own, in the order the run walks them. Empty, and left out of a written file, when the run fills from the family alone.",
    )
    queries: Annotated[list[Query], Strict(), Field(min_length=1)] = Field(
        description="The queries asked, in order, each with its rubric."
    )
    drafting: Drafting | None = Field(
        default=None,
        exclude_if=lambda drafting: drafting is None,
        description="The pipeline behind the model-drafted queries and facts, present exactly when one of them is a model's and left out of the file otherwise.",
    )

    @model_validator(mode="after")
    def drafting_iff_drafted(self) -> Self:
        """The drafting record sits on a trajectory with a model-drafted text alone, and no drafting key sits on one without.

        Raises:
            ValueError: a drafting key, null or not, where no text is a model's, or no record where one is.
        """

        drafted = any(query.drafted() for query in self.queries)
        if drafted and self.drafting is None:
            raise ValueError(
                "a trajectory with a model-drafted query or fact carries its drafting record"
            )

        if not drafted and "drafting" in self.model_fields_set:
            raise ValueError(
                "a trajectory with no model-drafted text has no drafting record"
            )

        return self

    @model_validator(mode="after")
    def drafting_covers_the_drafted(self) -> Self:
        """Every model author is one of the record's drafters, and every score clears the record's score threshold, since a kept item was selected at or above that floor.

        Raises:
            ValueError: a drafter the record lacks, or a score under its floor, named by the item's place.
        """

        if self.drafting is None:
            return self

        drafters = {drafter.id for drafter in self.drafting.drafters}
        floor = self.drafting.thresholds.score
        for index, query in enumerate(self.queries):
            for where, author, score in query.scored_items(index):
                if isinstance(author, Model) and author.id not in drafters:
                    raise ValueError(
                        f"{where} names the drafter {author.id}, which the drafting record lacks"
                    )

                if score is not None and score < floor:
                    raise ValueError(
                        f"{where} scores {score} under the drafting threshold {floor}"
                    )

        return self

    @model_validator(mode="after")
    def haystack_names_others_once(self) -> Self:
        """The haystack names no session twice, and never the trajectory's own.

        Raises:
            ValueError: a ref repeats, or is the session itself.
        """

        seen: set[str] = set()
        for entry in self.haystack:
            if entry.ref == self.session:
                raise ValueError(
                    f"haystack {entry.ref} is the trajectory's own session"
                )

            if entry.ref in seen:
                raise ValueError(f"haystack {entry.ref} is listed twice")

            seen.add(entry.ref)

        return self


class Release(BaseModel):
    """releases/<name>.yaml: what one release of the benchmark is built from, by reference, so no session is copied per release. The file's stem is the release's name."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(
        strict=True,
        description="The seed the run slices and stacks the sessions under.",
    )
    tokenizer: str = Field(description="The tokenizer the run measures lengths with.")
    trajectories: dict[TrajectoryId, Hash] = Field(
        # Ajv reads patternProperties as a shape for matching keys and lets any other key through, so the map is closed.
        json_schema_extra={"additionalProperties": False},
        description="Per trajectory id, sha256 of the pointer file trajectories/<id>.yaml, 64 lowercase hex digits as hexdigest writes them.",
    )
    rewordings: dict[StrictStr, LineOnes] = Field(
        description=(
            "Per profile name, the alternative phrasings of the rule's line one the release used, each a full "
            "reworded line one, in the order used. Empty when the release used the profiles' own line one everywhere."
        )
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

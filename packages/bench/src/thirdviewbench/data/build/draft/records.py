"""The records the drafting pipeline keeps and returns.

Every flag value of a run but the endpoint's, one kept session composed of the existing
contracts, which becomes the writer's record on its line, one scored candidate as the candidates
file holds it, and the run's report with its cost.
"""

import math
import typing
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    Strict,
    StrictBool,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)
from pydantic_core import CoreSchema, core_schema

from thirdviewbench.arguments import MOST_RETRIES
from thirdviewbench.contracts.audit import RefusedLog
from thirdviewbench.contracts.build import (
    BuildRecord,
    KeyedTrajectory,
    Name,
    NamedSource,
    Picked,
    SourceName,
    TierFacts,
)
from thirdviewbench.contracts.classify import Hold
from thirdviewbench.contracts.code import Code
from thirdviewbench.contracts.embed import Vector
from thirdviewbench.contracts.root import (
    Cosine,
    Count,
    GroupedId,
    GroupName,
    Hash,
    ModelId,
    ModelRef,
    NonEmpty,
    QueryKind,
    Reasoning,
    Score,
    SessionId,
    SourceId,
    Thresholds,
    Trajectory,
    Truncation,
)
from thirdviewbench.contracts.sessions import LogFormat, RelayPatterns
from thirdviewbench.contracts.survey.hub import Revision
from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.contracts.survey.shortlist import PickKind as ContractPickKind
from thirdviewbench.contracts.survey.shortlist import ShortlistCaps
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.readers.needles import NeedleId, NeedleKind, Needles
from thirdviewbench.workers import GroupedModel

# The settings a resume may change: how the calls are paced, what one run covers, and the cap a run plans under, which change no kept line.
PER_RUN = frozenset(
    {
        "workers",
        "ramp_start",
        "window",
        "retries",
        "backoff",
        "backoff_cap",
        "limit",
        "max_calls",
        "dry_run",
    }
)

# The picks settings a resume may change: the atif store the picks were read from, which writes the line the scan writes and which a re-survey replaces, the resume holding each line by its pick.
PER_RUN_PICKS = frozenset({"atif_index"})

# The list a pick stands in: a trajectory pick is drafted, a haystack pick written as a session with no trajectory, and under --sessions-only every pick is written so.
# The shortlist's two lists, the contract's own name, kept here for the report's readers.
PickKind = ContractPickKind

# A count of one or more, strict as Count is, so a boolean never reads as a number.
AtLeastOne = Annotated[int, Field(strict=True, ge=1)]

# The retries after the first attempt, from zero to the most the parser takes.
Retries = Annotated[int, Field(strict=True, ge=0, le=MOST_RETRIES)]

# A wait in seconds, zero or more and finite, strict so a string never reads as a number; the negative zero the worker's grammar refuses is refused on the field.
Seconds = Annotated[float, Strict(), Field(ge=0, allow_inf_nan=False)]


# The context the house's read-back of a file it wrote validates under: every identity in it passed the door when the line was written.
READ_BACK: dict[str, object] = {"identities": "read back"}


# What identity() alone holds and __new__ asks for, so no other code makes an Identity: a field behind the door then holds nothing the needle file was not asked about.
_MAKER = object()


class Identity(str):
    """An identity as a written line carries it, made by identity() alone: the str value is the written form, the text as given or its sha256 when a needle of the run's file is met in it.

    `given` is the text itself, which the census keys a session by in memory and which no line
    carries when the two differ. The constructor asks for the module's own marker, so a value
    made anywhere but identity() (or the door's read-back of a line identity() wrote) is refused
    before it can stand in a record.
    """

    given: str

    def __new__(cls, written: str, given: str, maker: object) -> Self:
        """The written form as the str value, the text it was made from beside it, under the module's marker alone.

        Raises:
            TypeError: a maker that is not the module's own.
        """

        if maker is not _MAKER:
            raise TypeError("an Identity is made by identity() alone")

        self = super().__new__(cls, written)
        self.given = given

        return self


@dataclass(frozen=True)
class IdentityRule:
    """An identity field's validation: `text`, the text's own rule, checked on the value; in Python mode the value is an Identity, identity()'s own, kept whole, or refused.

    In JSON mode, or under READ_BACK, the line's text becomes an Identity as written.
    """

    text: object

    def __get_pydantic_core_schema__(
        self, source: object, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        """The field's schema: the rule wrapped by the door; a value serializes as the str it is, the written form."""

        rule = handler.generate_schema(self.text)

        def through(
            value: object, check: ValidatorFunctionWrapHandler, info: ValidationInfo
        ) -> Identity:
            if (
                info.mode == "python"
                and info.context != READ_BACK
                and not isinstance(value, Identity)
            ):
                raise ValueError(
                    "an identity reaches a record through identity() alone"
                )

            written = check(value)
            if isinstance(value, Identity):
                return value

            return Identity(written, written, _MAKER)

        return core_schema.with_info_wrap_validator_function(through, rule)


# An identity field: the text's own rule behind the door, for a source's name, a source id, a registry name, and a refusal's id as the log spelt it.
SourceIdentity = Annotated[Identity, IdentityRule(SourceName)]
SourceIdIdentity = Annotated[Identity, IdentityRule(SourceId)]
NameIdentity = Annotated[Identity, IdentityRule(Name)]
TextIdentity = Annotated[Identity, IdentityRule(str)]


def identity(text: str, needles: Needles | None) -> Identity:
    """The identity a written line carries, the one way a source name or a source id reaches the report, the sidecar, the candidates log or a said line: the text as given when no needle of the run's file is met in it, else its sha256, lowercase hex.

    Fed by the needle file whole rather than by the gate's hits, so an identity the file names
    is hidden before the gate meets it: the first report, a door's refusal, a queue's unmatched
    item and a later run's refusal of a duplicate copy alike. The records file needs no such
    form: a record carrying a needle anywhere is dropped whole at the gate.
    """

    if needles is None or needles.met_in(text) is None:
        return Identity(text, text, _MAKER)

    return Identity(text_hash(text), text, _MAKER)


class PicksSettings(BaseModel):
    """What --picks binds every line to, which a resume holds equal: the source, the registries it was looked up in, the upstream the survey read, and the license text by its hash.

    Beside them the atif store the picks were read from, which a resume may change.
    """

    model_config = ConfigDict(extra="forbid")

    source: NameIdentity = Field(
        description="The source's registry name, the shortlist's, or its sha256 when a needle of the run's file is met in it."
    )
    revision: Revision = Field(
        description="The upstream the picks are re-read at, as funnel.json records it."
    )
    license: Hash = Field(
        description="The sha256 of --license's bytes, lowercase hex, so a resume compares the text and not a file name."
    )
    sources_dirs: list[str] = Field(
        description="--sources-dir, each as the operator typed it, in order: the sources trees whose registries the shortlist's source was looked up in after the public one, through the survey's own loader; empty for the public registry alone."
    )
    atif_index: Hash | None = Field(
        description=(
            "The survey's atif store the picks were read from, by its identity: the sha256 of its index.jsonl, "
            "which names every document by its own hash; None when there is no store and the picks were re-read "
            "from the source. The store writes the line the scan writes, so a resume may read from another store, "
            "or from the source."
        )
    )


class Settings(BaseModel):
    """Every flag value a run used but the endpoint's three, written in the report beside the records file; the endpoint names no setting of the records and never enters a file.

    The flags that shape a kept line, the seed, the models as NAME:model with the groups by
    name, the thresholds, the counts, the tokenizer, the scrub list, the log format, the relay
    patterns, the source, the picks, the prompts file by its hash, and the code the run ran under,
    a resume holds equal. The pacing flags, workers, ramp_start, window and the retries, the
    two that say what one run covers, limit and dry_run, and the cap, max_calls, sit apart:
    they change no line, so a resume may run under others. No URL, variable value or header
    enters the report: a group is named alone.
    """

    model_config = ConfigDict(extra="forbid")

    seed: Count = Field(description="--seed: the seed tier.yaml carries.")
    drafters: list[GroupedId] = Field(
        description="--drafters, each as NAME:model, the endpoint group's name and the id it knows, in order; empty under --sessions-only, which makes no call."
    )
    reasoning: Reasoning = Field(
        description="--reasoning: the one effort every drafter runs under, none for no effort sent."
    )
    candidates: AtLeastOne = Field(
        description="--candidates: the queries each drafter writes per call, and the facts per query."
    )
    scorers: list[GroupedId] = Field(
        description="--scorers, each as NAME:model, in order: the models that each score every candidate list in one call, their scores averaged; two or more, and none under --sessions-only, which makes no call.",
    )
    pilot_scorers: list[GroupedId] = Field(
        description="--pilot-scorers, each as NAME:model, in order: the models scoring every list beside the scorers, each score recorded under its id and never averaged; empty for none."
    )
    embedder: GroupedId | None = Field(
        description="--embedder: the embedding model behind the similarity, as NAME:model; None under --sessions-only, which makes no call."
    )
    endpoints: list[GroupName] = Field(
        description="The endpoint groups by name, sorted, so two orders of one command line are one setting; every one named by a model, and never a URL, a variable's value or a header.",
    )
    score: Score = Field(description="--score: the floor a candidate's score reaches.")
    similarity: Cosine = Field(
        description="--similarity: above it against a kept candidate, a candidate drops; above zero and at most one, as root check reads its own."
    )
    queries: AtLeastOne = Field(
        description="--queries: the queries kept per session, one of them asking for full detail."
    )
    facts: AtLeastOne = Field(description="--facts: the least facts kept per query.")
    redraft: Count = Field(
        description="--redraft: the rounds that ask for distinct candidates while a session or a query is short."
    )
    tokenizer: NonEmpty = Field(
        description="--tokenizer: the reference tokenizer behind every token count."
    )
    tool_output_truncation: Truncation = Field(
        description=(
            "The cut the drafters read every session's tool outputs under, the view: the three --tool-output flags "
            "filled from the reference cut; the record's tier facts name it as the drafted cut beside the "
            "reference cut the messages are stored under, and a resume under another cut is another --out."
        )
    )
    scrub_list: Hash | None = Field(
        description="The sha256 of --scrub-list's bytes, lowercase hex, so a resume compares the rules and not a file name; None for none."
    )
    needles: Hash | None = Field(
        default=None,
        exclude_if=lambda needles: needles is None,
        description="The sha256 of --needles's bytes, lowercase hex, the only thing of the file a report carries: a resume holds it equal, so no records file holds a line its needle file would refuse; None, and left out, for none.",
    )
    needle_kinds: list[NeedleKind] | None = Field(
        default=None,
        exclude_if=lambda kinds: kinds is None,
        description="--kinds: the kinds of needle the gate read from the file, in the file's order of kinds; a resume holds them equal, since another set of kinds is another gate; None, and left out, without a needle file.",
    )
    log_format: LogFormat | None = Field(
        description="--log-format: the format adapter every log was read through; None under the picks input, which reads no session log."
    )
    relay_patterns: RelayPatterns | None = Field(
        description="--relay-patterns: the file by its sha256, none when no file was given; None under the picks input."
    )
    source: SourceIdentity | None = Field(
        description=(
            "--source: the source every record of the logs door is under, the name of its folder under sources/ in the tier root build writes, or its sha256 when a needle of the run's file is met in it; "
            "None under the picks input and the staging format, whose sessions name their sources themselves."
        )
    )
    picks: PicksSettings | None = Field(
        description="Under --picks, the source, the --sources-dir folders as typed, the revision, the atif store's identity and the license text's hash; None under the logs input."
    )
    queues: Hash | None = Field(
        default=None,
        exclude_if=lambda queues: queues is None,
        description="The sha256 of --queues's bytes, lowercase hex, under the queues door, so a resume continues the same queues and another artifact is another --out; None under the other doors.",
    )
    prompts: Hash = Field(
        description="The sha256 of the prompts file's bytes, the drafters' words, the frame around them and the scorer's words and questions: prompts/draft.yaml's without --prompts."
    )
    workers: AtLeastOne = Field(
        description="--workers: the most sessions in flight at once, the ramp's ceiling."
    )
    ramp_start: AtLeastOne = Field(
        description="--ramp-start: the sessions in flight when the run starts, capped at --workers."
    )
    window: AtLeastOne = Field(
        description="--window: the requests in flight at once within one session, per worker."
    )
    retries: Retries = Field(description="--retries: the calls after the first.")
    backoff: Seconds = Field(description="--backoff, in seconds.")
    backoff_cap: Seconds = Field(description="--backoff-cap, in seconds.")
    limit: Count | None = Field(
        description="--limit: the sessions this run took on at most, None for all."
    )
    max_calls: AtLeastOne | None = Field(
        description="--max-calls: the most calls the estimate may plan before the run refuses; None for no cap."
    )
    dry_run: StrictBool = Field(description="--dry-run: whether the run sent nothing.")
    code: Code = Field(
        description="The code the run ran under, a clean clone by its tree id or an installed distribution by its version and hash, which a resume holds equal."
    )

    @field_validator("backoff", "backoff_cap")
    @classmethod
    def positive_zero(cls, seconds: float) -> float:
        """The seconds when they are not a negative zero, which the worker's grammar refuses.

        Raises:
            ValueError: a negative zero.
        """

        if seconds == 0 and math.copysign(1.0, seconds) < 0:
            raise ValueError("a negative zero is no wait")

        return seconds

    @model_validator(mode="after")
    def models_named_once(self) -> Self:
        """A drafter is named once, as the tier's drafting record has them, and a scorer's id once over the averaged and the pilot ones whatever their groups, since the author's scores and the drafting record key a scorer by its id alone.

        The roles are named together: the drafters, two or more scorers, the embedder and the
        endpoint groups for a run that calls, and none of them under --sessions-only, so a report
        edited by hand holds no mixed state.

        Raises:
            ValueError: a drafter named twice, a scorer id named twice, one scorer, or some roles named and others not.
        """

        if len(set(self.drafters)) < len(self.drafters):
            raise ValueError("--drafters names a model twice")

        roles = [
            bool(self.drafters),
            bool(self.scorers),
            self.embedder is not None,
            bool(self.endpoints),
        ]
        if (any(roles) or self.pilot_scorers) and not all(roles):
            raise ValueError(
                "drafters, scorers, embedder and endpoints: all named, or none under "
                "--sessions-only"
            )

        if self.scorers and len(self.scorers) < 2:
            raise ValueError("--scorers names one model: two or more are averaged")

        ids = [
            grouped.split(":", 1)[1] for grouped in [*self.scorers, *self.pilot_scorers]
        ]
        if len(set(ids)) < len(ids):
            raise ValueError("--scorers and --pilot-scorers name a model id twice")

        return self

    def shaping(self) -> dict[str, object]:
        """The settings that shape a kept line, every one but the per-run ones, which a resume holds equal."""

        return self.model_dump(
            exclude={**dict.fromkeys(PER_RUN, True), "picks": set(PER_RUN_PICKS)}
        )


class DraftedSession(BaseModel):
    """One kept session, composed of the existing contracts: the source it is under, its id, the run with its turns after the scrub, and its trajectory with the queries, their facts and their authors with the scores.

    Under the picks input it carries where it was picked from too.
    """

    model_config = ConfigDict(extra="forbid")

    source: NamedSource = Field(
        description="The source the session is under, as the writer's record names it."
    )
    session_sha256: SessionId = Field(
        description=(
            "The session's id as drafted, the hash of the messages after the scrub: a survey pick keeps "
            "its raw session hash here, and the build keys the task row by the hash of the messages as "
            "stored, the cut applied."
        )
    )
    run: Run = Field(
        description="The session as the survey's Run, after the scrub, its source id and session model on it."
    )
    trajectory: Trajectory = Field(
        description="The session by reference and the kept queries with their facts: the writer keys the queries by the session's own id."
    )
    boilerplate_lines: Count = Field(
        description="How many lines the read-time strip took from the session before the drafters read it; the run keeps every line."
    )
    picked: Picked | None = Field(
        default=None,
        description="Where the session was picked from under the picks input; None under the logs input.",
    )

    def build_record(self, tier: TierFacts) -> BuildRecord:
        """The line the writer takes: the session under its source with its session model, the survey's three facts and its messages, the trajectory's queries, which the writer keys by the session's id, the tier facts, and the provenance when picked.

        The writer counts the tokens and the turns itself, so the pipeline's own counts stay in
        its report.
        """

        return BuildRecord(
            source=self.source,
            source_id=self.run.source_id,
            session_model=self.run.session_model,
            domain=self.run.domain,
            task_kind=self.run.task_kind,
            language=self.run.language,
            messages=self.run.messages,
            trajectory=KeyedTrajectory(queries=self.trajectory.queries),
            tier=tier,
            boilerplate_lines=self.boilerplate_lines,
            picked=self.picked,
        )


class StackedSession(BaseModel):
    """One pick written as a session with no trajectory, a haystack pick's or any pick's under --sessions-only: the source, the id, the run after the scrub and where it was picked from, no trajectory and no call."""

    model_config = ConfigDict(extra="forbid")

    source: NamedSource = Field(
        description="The source the session is under, as the writer's record names it."
    )
    session_sha256: SessionId = Field(
        description="The session's id, the content hash after the scrub."
    )
    run: Run = Field(
        description="The session as the survey's Run, after the scrub, its source id and session model on it."
    )
    boilerplate_lines: Count = Field(
        description="How many lines the read-time strip would take from the session at a replay's read, counted at the draft's budget pass; the run keeps every line."
    )
    picked: Picked = Field(description="Where the session was picked from.")

    def build_record(self, tier: TierFacts) -> BuildRecord:
        """The line the writer takes: the session under its source with its session model, the survey's three facts and its messages, no trajectory, the tier facts and the provenance."""

        return BuildRecord(
            source=self.source,
            source_id=self.run.source_id,
            session_model=self.run.session_model,
            domain=self.run.domain,
            task_kind=self.run.task_kind,
            language=self.run.language,
            messages=self.run.messages,
            tier=tier,
            boilerplate_lines=self.boilerplate_lines,
            picked=self.picked,
        )


class CandidateRecord(BaseModel):
    """One candidate as the scorers and the embedder saw it, a line of the candidates file beside the records file: with every score and the vector in hand, --score and --similarity re-tune offline at no cost.

    The file is an append-only log a rerun appends to again for a session it drafts again, each
    run's lines under its own attempt token, so a reader takes a session's lines under the last
    attempt in the file as its current ones; two attempts' blocks side by side are told apart by
    the token, never by their count.
    """

    model_config = ConfigDict(extra="forbid")

    session_sha256: SessionId = Field(
        description="The session's id, the content hash after the scrub, the one its line carries."
    )
    source_id: SourceIdIdentity = Field(
        description="The session's source id, the writer's key, or its sha256 when a needle of the run's file is met in it."
    )
    attempt: str = Field(
        pattern=r"^[0-9a-f]{8}$",
        description="The run that wrote the line, eight hex digits minted at its start and the same on every line it writes: a session's current lines are those under the last attempt in the file.",
    )
    round: Count = Field(
        description="The round the candidate was drafted in: 0 the first, then each redraft."
    )
    slot: QueryKind | Literal["fact"] = Field(
        description="What the candidate is for: a normal query, the full-detail query, or a fact of a query."
    )
    query: NonEmpty | None = Field(
        description="The kept query a fact answers, as asked; None for a query."
    )
    text: NonEmpty = Field(description="The candidate as the drafter wrote it.")
    drafter: ModelRef = Field(description="The drafter, with its reasoning effort.")
    scores: dict[ModelId, Score | None] = Field(
        description="Per scorer, by its id, the least of its three probabilities, the pilot scorers' beside the averaged ones'; None where that scorer declined the candidate."
    )
    score: Score | None = Field(
        description="The mean over the averaged scorers, the one score the floor read, which the pilot scorers' scores never enter; None where one of the averaged scorers declined the candidate, which is never kept."
    )
    vector: Vector | None = Field(
        description="The embedding, as the route returned it, the embedder's own contract: at least one float, every one finite; None for a candidate under the floor, which is never embedded."
    )
    outcome: Literal["kept", "dropped"] = Field(
        description="kept: in the session's line; dropped: under the floor, declined, a near duplicate, a runner-up, or of a session that was dropped or failed."
    )
    thresholds: Thresholds = Field(
        description="The two cutoffs the run kept the candidate under, so another pair is tried against the scores and vectors here."
    )


class ModelCost(BaseModel):
    """What one model's calls come to: the route calls, the tokens in and out, and once measured, over how many of the calls each count was reported."""

    model_config = ConfigDict(extra="forbid")

    calls: Count = Field(
        description="The route calls: one per request in the estimate; once measured, the sends the ledger authorized, one worker line each, whatever became of them."
    )
    lost: Count | None = Field(
        description="Once measured, the sends whose record never came, a worker run having ended with them open: the endpoint may have answered any of them, so they count among the calls and stand here as the crash's uncertainty. None in the estimate."
    )
    input_tokens: Count = Field(
        description="The input tokens, summed over the calls whose reply reported an input count."
    )
    input_reported: Count | None = Field(
        description="Once measured, the calls whose reply reported an input count, which input_tokens is over; a reply without one adds nothing, never a zero. None in the estimate."
    )
    output_tokens: Count = Field(
        description="The output tokens, summed over the calls whose reply reported an output count; an embedding call reports none."
    )
    output_reported: Count | None = Field(
        description="Once measured, the calls whose reply reported an output count, which output_tokens is over. None in the estimate."
    )


class Cost(BaseModel):
    """Per model id, the calls and tokens: the estimate from the counts before the first paid call, or what the run's records reported."""

    model_config = ConfigDict(extra="forbid")

    models: dict[str, ModelCost] = Field(
        description="Per model id, in the order the pipeline calls them."
    )


# Why a session ended without a kept line, the closed set every sidecar line and every report count names: dropped is the outcome, these are its reasons.
DropReason = Literal["under-standard", "oversize", "provider-refused", "needle"]

# The two statuses that say the request was too long, the oversize drop's own at the provider.
OversizeStatus = Literal[400, 413]
OVERSIZE_STATUSES: frozenset[OversizeStatus] = frozenset(
    typing.get_args(OversizeStatus)
)

# The HTTP statuses a call is asked again on, beside every 5xx: the workers' own retried set, which no sidecar line names.
RETRIED_STATUSES = frozenset({408, 429})

# The first status of the client errors, the provider's refusals, and the first of the server errors, every one of which is asked again.
CLIENT_ERRORS = 400
SERVER_ERRORS = 500


class UnderStandard(BaseModel):
    """The session fell under the standard once every call was answered: too few queries kept after the redraft rounds, or a query short of facts with no runner-up left."""

    model_config = ConfigDict(extra="forbid")

    reason: Literal["under-standard"] = "under-standard"
    short: Literal["queries", "facts"] = Field(
        description="What fell short: queries, under --queries after the redraft rounds; facts, a query under --facts with no runner-up left to take its place."
    )

    @property
    def words(self) -> str:
        """The drop as a line says it: the flag it fell under."""

        return f"under --{self.short}"


class Oversize(BaseModel):
    """The session was too long to draft: caught at the budget before any call, or by the provider's 400 or 413 on a call."""

    model_config = ConfigDict(extra="forbid")

    reason: Literal["oversize"] = "oversize"
    caught: Literal["budget", "provider"] = Field(
        description="Where the size was caught: budget, the token budget before the first call; provider, the route's refusal of the request."
    )
    status: OversizeStatus | None = Field(
        description="The provider's status, 400 or 413, when it caught the size; None at the budget."
    )

    @model_validator(mode="after")
    def status_with_its_catch(self) -> Self:
        """Refuse a status at the budget, which makes no call, and none at the provider, whose refusal is its status.

        Raises:
            ValueError: the status and the catch disagree.
        """

        if (self.status is None) != (self.caught == "budget"):
            raise ValueError("a status comes with the provider's catch alone")

        return self

    @property
    def words(self) -> str:
        """The drop as a line says it: where it was caught, with the provider's status."""

        if self.status is None:
            return "oversize at the budget"

        return f"oversize at the provider, HTTP {self.status}"


class ProviderRefused(BaseModel):
    """The provider refused a call with a status the policy never retries, other than the two that say the request was too long."""

    model_config = ConfigDict(extra="forbid")

    reason: Literal["provider-refused"] = "provider-refused"
    status: Annotated[int, Field(strict=True, ge=CLIENT_ERRORS, lt=SERVER_ERRORS)] = (
        Field(
            description="The 4xx status the provider refused with for good: never 400 or 413, the oversize drop's, and never 408 or 429, which the policy asks again, as it asks every 5xx."
        )
    )

    @field_validator("status")
    @classmethod
    def final_refusal(cls, status: int) -> int:
        """Refuse a status the policy asks again or the oversize drop owns, so a stored line never settles a session the next run would have asked.

        Raises:
            ValueError: 400 or 413, or 408 or 429.
        """

        if status in OVERSIZE_STATUSES or status in RETRIED_STATUSES:
            raise ValueError(
                "a provider-refused status is a 4xx the policy never asks again, other than 400 and 413"
            )

        return status

    @property
    def words(self) -> str:
        """The drop as a line says it: the status."""

        return f"provider-refused, HTTP {self.status}"


class Needle(BaseModel):
    """The rendered record, or a line of its candidates, carried a needle of the run's file, so nothing of it reached the records file or the candidates log.

    The needle is named by its kind and id and the place it was met, the contract's declared
    names and positions, never by its value or the text.
    """

    model_config = ConfigDict(extra="forbid")

    reason: Literal["needle"] = "needle"
    kind: NeedleKind = Field(description="The kind of the needle met.")
    id: NeedleId = Field(
        description="The needle's id, the sha256 over its kind and value, by which the needle file names it."
    )
    place: str = Field(
        description=(
            "Where it was met: the field and position as the refusal renderer locates a value under the record's contract, declared names and indices alone, never a key or a text of the record; "
            "under the candidates log, candidates.<index>.<field>, the line's index among the session's lines."
        )
    )

    @property
    def words(self) -> str:
        """The drop as a line says it: the reason's name, the needle by kind and id, and the place."""

        return f"needle, {self.kind} {self.id} at {self.place}"


# The reason a sidecar line carries, one record per reason, told apart by the reason's name: a new reason is a record here and its name in DropReason above, which the sidecar module's pin holds equal.
Drop = Annotated[
    UnderStandard | Oversize | ProviderRefused | Needle, Field(discriminator="reason")
]


class Dropped(BaseModel):
    """One line of the dropped-sessions sidecar beside the records file: a session that ended without a kept line, by its identity and its reason, so a rerun asks it no more.

    The identity is the source and the session id, the records file's own, the source and the
    source id as identity() writes them, so a needle that is a session's identity reaches no
    line and the resume reads the line back by the same form. A session a call the route never
    answered is no drop: it is failed, listed in the report alone, and a rerun drafts it again.
    """

    model_config = ConfigDict(extra="forbid")

    source: SourceIdentity = Field(
        description="The source the session is under, as the records file names it, or its sha256 when a needle of the run's file is met in it; under the queues door the source the queue named the item under."
    )
    source_id: SourceIdIdentity = Field(
        description="The session's source id, the writer's key, or its sha256 when a needle of the run's file is met in it."
    )
    session_sha256: SessionId = Field(
        description="The session's id, the hash of its bytes."
    )
    drop: Drop = Field(
        description="Why, under its reason's name with the reason's own fields."
    )


class Failed(BaseModel):
    """A session a call the route never answered ended, or a worker that died on it past the retries: no line records it and no sidecar lists it, so a rerun drafts it again under every door."""

    model_config = ConfigDict(extra="forbid")

    source_id: SourceIdIdentity = Field(
        description="The session's source id, the writer's key, under the id's one rule, or its sha256 when a needle of the run's file is met in it."
    )
    session_sha256: SessionId = Field(
        description="The session's id, the hash of its bytes."
    )
    error: str = Field(
        description="The failure as the pipeline says it: a worker's exit by the worker, the kind and the exit code, a route's failure as the worker's record worded it, a scorer's by the scorer's name with the reply's figures."
    )
    scorers: dict[GroupedId, AtLeastOne] = Field(
        description=(
            "Per scorer, as NAME:model, the failed scorer replies received before the session ended: an "
            "empty, non-JSON, off-schema or refused reply, or a transport failure past the retries; a "
            "scorer the cap kept from being asked counts nothing; empty when no scorer's reply failed."
        )
    )


def scorer_failures_of(failed: Sequence[Failed]) -> dict[str, int]:
    """Per scorer, as NAME:model, the failed replies summed over the sessions `failed`; a scorer with none is absent."""

    counts: dict[str, int] = {}
    for session in failed:
        for scorer, count in session.scorers.items():
            counts[scorer] = counts.get(scorer, 0) + count

    return counts


# Why the door or the second walk refused a session, each one fixed sentence: the place a scrub left outside the contract, the ids of a session that changed, and a pick's run id ride in their own fields.
RefusalWords = Literal[
    "the session id is blank",
    "the session id holds a control character",
    "the opening turn is blank",
    "the last reply names a blank model",
    "the session holds no reply",
    "the last reply names no model",
    "the scrub left a field outside the contract",
    "a turn is outside the contract",
    "the same messages as an earlier session, which stands for it",
    "not found again after the census",
    "changed since the census",
    "not found at the revision",
    "changed since the survey",
    "the same run stands in the other list",
    "another pick stands under the same source id in its source",
]


class RefusedSession(BaseModel):
    """A session the run would not draft: one the input door refused before any call, a pick not re-read at the revision among them, or one selected that changed or was gone when the second walk reached it, the reason a member of a closed set."""

    model_config = ConfigDict(extra="forbid")

    source_id: TextIdentity = Field(
        description=(
            "The session's source id as the log spelt it, or as the summaries give a pick's run, outside the id's one rule: the rejected input kept for the report alone, blank or holding a control character under the two reasons that say so; "
            "its sha256 when a needle of the run's file is met in it."
        )
    )
    source: TextIdentity | None = Field(
        default=None,
        exclude_if=lambda source: source is None,
        description="Under the staging input, the source the session is under, by its folder name, since two of its sources may publish one source id; None, and left out of a written line, under the other inputs, whose sessions are one source's.",
    )
    reason: RefusalWords = Field(
        description="Why, in one fixed sentence, never a byte of session text or a contract's words."
    )
    place: str | None = Field(
        default=None,
        description="Under the scrub's reason, the place in the Run the scrub left outside the contract, the contract's own field names and positions; None under every other reason.",
    )
    before: SessionId | None = Field(
        default=None,
        description="Under the changed reason, the session's id at the census; None under every other reason.",
    )
    after: SessionId | None = Field(
        default=None,
        description="Under the changed reason, the session's id when the second walk reached it; None under every other reason.",
    )
    raw_session_sha256: SessionId | None = Field(
        default=None,
        description="Under the picks input, the pick's run id as the shortlist names it; None under the logs input.",
    )
    pick: PickKind | None = Field(
        default=None,
        description="Under the picks input, the list the pick stands in; None under the logs input.",
    )


class PickTally(BaseModel):
    """One list's figures after the run: its picks, the lines of its kind in the records file, earlier runs' among them, and the picks of it refused at the door this run."""

    model_config = ConfigDict(extra="forbid")

    picks: Count = Field(description="The shortlist's picks of this kind.")
    lines: Count | None = Field(
        description="The lines of this kind in the records file after the run, earlier runs' among them, read back from the file; None when the file could not be read back, the report's unread saying why."
    )
    problems: Count = Field(
        description="The picks of this kind the door refused this run, each in unfit by its run id."
    )


class PicksReport(BaseModel):
    """What the run did with the shortlist: the two lists' figures, which add up when the run was whole, and the caps the shortlist's picker applied, echoed for the data thread's own check."""

    model_config = ConfigDict(extra="forbid")

    trajectories: PickTally = Field(description="The trajectory picks' figures.")
    haystack: PickTally = Field(description="The haystack picks' figures.")
    caps: ShortlistCaps = Field(
        description="The caps the shortlist was picked under, as its file states them."
    )
    sessions_only: StrictBool = Field(
        description="--sessions-only: whether every pick of both lists was written as a session line with no trajectory and no call, the trajectories list's included; each list's lines are then the lines of its kind, by the provenance's kind."
    )
    redone: Count = Field(
        description="The lines of an earlier run dropped this run as of no current pick: a pick that changed in any field of its provenance, or left the shortlist; a current pick without a line is drafted."
    )
    unread: str | None = Field(
        description=(
            "The kind of the failure that kept the run from reading the records file whole, at the resume read, "
            "the count before the first write or the readback after the last: the errno's words or the reader's own "
            "sentence, never a path; None when the lines were read back."
        )
    )


class Unmatched(BaseModel):
    """A queued item no session under the input hashes to: the staged session the queue names, by its source and id, which the census never met."""

    model_config = ConfigDict(extra="forbid")

    source: SourceIdentity = Field(
        description="The source the queue names the session under, or its sha256 when a needle of the run's file is met in it."
    )
    session_sha256: SessionId = Field(
        description="The session's id in the staged tier, as the queue names it."
    )


class BucketRecord(BaseModel):
    """What the run did over one bucket's queue, and where a rerun resumes.

    The queue by its hash and length, the items earlier runs ended, the kept sessions in queue
    order, this run's drops, failures, refusals and unmatched items, the stop position and the
    shortfall.
    """

    model_config = ConfigDict(extra="forbid")

    id: NonEmpty = Field(
        description="The bucket's id as the artifact's queue names it: <tier>/<pillar>, the domain after a slash on a domain bucket."
    )
    quota: Count = Field(description="The sessions the bucket keeps.")
    queue_hash: Hash = Field(
        description="The sha256 over the queue's session ids in order, one per line, so a record names the queue it consumed."
    )
    length: Count = Field(description="The items in the queue.")
    done: Count = Field(
        description="The items an earlier run ended, skipped by this one: on a line of the records file, counted as kept, or dropped into the sidecar, uncounted."
    )
    kept: list[SessionId] = Field(
        description="The bucket's kept sessions over every run, by the queue's session id in queue order: at most the quota, the set tier.yaml takes."
    )
    dropped: dict[DropReason, Count] = Field(
        description="The sessions this run dropped, counted per reason, each having pulled the next item; the sidecar lists them."
    )
    failed: list[Failed] = Field(
        description="The sessions a call the route never answered ended this run, each pulling the next item; a rerun before the quota fills drafts them again."
    )
    refused: list[RefusedSession] = Field(
        description="The items this run refused when their log was read again, changed since the census or not found; each pulls the next item."
    )
    unmatched: list[Unmatched] = Field(
        description="The items no session under the input hashes to, skipped before any call; each pulls the next item."
    )
    position: Count = Field(
        description="The stop position: the items of the queue consumed over every run, ended by an earlier run, unmatched or pulled by this one; a rerun resumes at the first item neither kept nor dropped."
    )
    shortfall: Count = Field(
        description="The quota's room left once the queue ran out, never refilled; 0 while items are left or once the quota filled."
    )


class CapMove(BaseModel):
    """One move of the live cap on the sessions in flight, read from the cap file at a window's boundary."""

    model_config = ConfigDict(extra="forbid")

    window: AtLeastOne = Field(
        description="The window closed at the boundary the file was read at, from one; the first window stands for the run's start."
    )
    before: AtLeastOne = Field(description="The cap before the move.")
    after: AtLeastOne = Field(
        description="The cap after the move, held to the floor and --workers."
    )


class RampReport(BaseModel):
    """Where the ramp went: the sessions in flight at once, moved once per minute by the share of the minute's calls the route refused on a 429 or held."""

    model_config = ConfigDict(extra="forbid")

    start: AtLeastOne = Field(
        description="The width at the start, --ramp-start capped at --workers."
    )
    floor: AtLeastOne = Field(
        description="The least width, which no halving passed: 4, or --workers if lower."
    )
    ceiling: AtLeastOne = Field(
        description="The most width, --workers, which no cap passed."
    )
    end: AtLeastOne = Field(description="The width when the run ended.")
    peak: Count = Field(
        description="The most sessions in flight at once, the high-water mark."
    )
    windows: Count = Field(description="The windows closed over the run.")
    halved: Count = Field(
        description="Of them, the windows whose pressed share passed the line, each halving the width or holding it at the floor."
    )
    at_floor: Count = Field(
        description="Of them, the windows closed with the width at the floor."
    )
    calls: Count = Field(
        description="The calls heard over the run, the open window's included."
    )
    pressed: Count = Field(description="Of them, the calls refused on a 429 or held.")
    cap_changes: list[CapMove] = Field(
        description="Every move of the live cap from the cap file, in order; empty when the file never moved it."
    )


class Report(BaseModel):
    """What one run did, or under --dry-run would do: the counts over the input, the estimate before the first paid call, what the calls reported, and what the run let go.

    The report is root draft's own, written and read on the Python side alone, so no TypeScript
    module is emitted for it: the workers write their records under the contracts and never
    touch the report, and the only readers of it are this command's resume and the data thread.
    """

    model_config = ConfigDict(extra="forbid")

    settings: Settings = Field(
        description="Every flag value of the run but the endpoint's three, which never enter a file."
    )
    logs: Count = Field(
        description="The logs of the set, discovered once before the first call: the logs named outright, the list file's lines and the folder's files, each once; 0 under the picks door, the staging format and a queues line that names no log."
    )
    sessions: Count = Field(
        description="The sessions under the input the door let through, by source id: a reader turn, a usable reply after the scrub, a model on the last reply, and messages no earlier id holds."
    )
    done: Count = Field(
        description="Of them, the sessions ended already: a line in the records file, or a line in the dropped-sessions sidecar, which a rerun asks no more."
    )
    selected: list[SourceIdIdentity] = Field(
        description=(
            "The sessions this run drafted or wrote, or would, by source id in walk order: the rest, capped by --limit. For a run that ran to its end, kept, stacked, dropped, failed and refused_sessions partition this list; "
            "an id a needle of the run's file is met in stands as its sha256, here and in every list of the report. "
            "Under the queues door it is the first selection alone, every bucket's base path in the artifact's order, and a drop, a failure or a refusal pulls past it, so the outcomes may name sessions outside this list."
        )
    )
    kept: list[SourceIdIdentity] = Field(
        description="The sessions this run wrote a line for, by source id, in the order written. Per run: earlier runs' lines are the records file's, their count in done."
    )
    stacked: list[SourceIdIdentity] = Field(
        description="The picks this run wrote a session line for, with no call, by source id, in the order written: the haystack picks, and under --sessions-only the trajectories picks too; empty under the logs input."
    )
    dropped: dict[SourceIdentity, dict[DropReason, Count]] = Field(
        description="The sessions this run dropped, counted per source, by name or by its sha256 when a needle of the run's file is met in it, and per reason; the sidecar beside the records file is the list, this run's lines after the earlier runs'."
    )
    failed: list[Failed] = Field(
        description="The sessions a call the route never answered ended, in the order they ended."
    )
    scorer_failures: dict[GroupedId, AtLeastOne] = Field(
        description="By scorer, as NAME:model, its failed replies summed over failed: which scorer lost the sessions, beside the sessions themselves; a scorer with none is absent."
    )
    refused: list[RefusedLog] = Field(
        description="The logs the sessions worker refused, on either walk, in walk order."
    )
    refused_sessions: list[RefusedSession] = Field(
        description="The selected sessions the second walk found changed or gone, by source id."
    )
    unfit: list[RefusedSession] = Field(
        description=(
            "The sessions with a reader turn the input door refused before any call, never "
            "selected, one entry per source id under the logs input and per pick under the picks "
            "input, none for one that stands in sessions: an id with a control character, a blank "
            "opening turn, no usable reply, no model on the last reply, a scrub that left a field "
            "outside the contract, or the same messages as a session under an earlier id; under the "
            "picks input a pick not found at the revision, changed since the survey, or the other "
            "list's pick of a run written under its first, by its run id, so a run in both lists is "
            "counted on each side."
        )
    )
    buckets: list[BucketRecord] = Field(
        default_factory=list,
        exclude_if=lambda buckets: not buckets,
        description="Under the queues door, one record per bucket in the artifact's order: the queue by its hash and length, the kept over every run, this run's ends, the stop position and the shortfall; empty, and left out, under the other doors.",
    )
    interrupted: bool = Field(
        description="True when the run ended on the user's interrupt: the lists hold what ended before it, and the selected sessions not among them were not reached."
    )
    problems: dict[str, int] = Field(
        description="By name, what a model did short of a failure: a drafter's reply outside its schema, a candidate the scorer refused a question on."
    )
    estimate: Cost = Field(
        description="The cost from the counts before the first paid call, the base path with no redraft round."
    )
    measured: Cost = Field(
        description="What the run's records reported; no model under --dry-run."
    )
    holds: list[Hold] = Field(
        description="The budget holds the run waited out, in order."
    )
    ramp: RampReport | None = Field(
        description="Where the ramp went over the run's flight; None under --dry-run or before any session flew."
    )
    seconds: float = Field(ge=0, description="The run's wall time.")
    picks: PicksReport | None = Field(
        description="Under --picks, the lists' figures and the caps; None under the logs input."
    )

    def drops(self) -> int:
        """The sessions this run dropped, over every source and reason."""

        return sum(sum(reasons.values()) for reasons in self.dropped.values())


def drafter_records(
    drafters: Sequence[GroupedModel], reasoning: Reasoning
) -> list[ModelRef]:
    """The drafters as the tier's drafting record names them: each id once, in the flags' order, at the one effort --reasoning names; the groups the ids ran on are the run's flags, named by no record of the tier."""

    return [
        ModelRef(id=model_id, reasoning=reasoning)
        for model_id in dict.fromkeys(drafter.id for drafter in drafters)
    ]

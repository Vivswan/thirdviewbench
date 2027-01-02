"""The records of the benchmark runner's generation stage: what a run selects, assembles, sends and stores under --out, each keyed by position or by hash.

The generation record is the seam between the runner and the later stages, which read the
record and never the generator. A record names the endpoint group, never its URL or key, and
the code the run ran under, in the shape the other run records share.
"""

from typing import Annotated, ClassVar, Literal, Self, get_args

from pydantic import ConfigDict, Field, Strict, model_validator

from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.harness import SERVED, HarnessContext, Served
from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    Given,
    JsonObject,
    Reason,
    RuleError,
    SetContract,
    Text,
    listed,
)
from thirdviewbench.contracts.root import (
    PROFILE_NAME,
    SHA256_HEX,
    SOURCE_NAME,
    Count,
    GroupedId,
    GroupName,
    Hash,
    ModelId,
    NonEmpty,
    Reasoning,
    SessionId,
    SessionRef,
    Setting,
    Split,
    Truncation,
)
from thirdviewbench.contracts.sessions import TokenizerName

# The modes a generation is made under: replay, the recorded transcript as the bench assembles it with one final reply
# generated and no live tool; one of the four harnesses, the request that harness would send at the next turn, derived
# through verbatim from the same transcript, never a live run.
Harness = Literal["replay"] | Served
HARNESSES: tuple[Harness, ...] = ("replay", *SERVED)

# Where the rule sits in the context: the four text placements the bench assembles itself, and the five harness placements, each a file the harness reads, laid before verbatim derives the request.
Placement = Literal[
    "system",
    "first_user_turn",
    "random_user_turn",
    "every_user_turn",
    "project_file",
    "memory_index",
    "memory_body",
    "skill",
    "every_turn_hook",
]
PLACEMENTS: tuple[Placement, ...] = get_args(Placement)

# The placements verbatim derives: the rule in a file the harness reads, never in the messages the bench assembles.
HARNESS_PLACEMENTS: frozenset[Placement] = frozenset(
    {"project_file", "memory_index", "memory_body", "skill", "every_turn_hook"}
)

# The families a baseline context is shared by: the rule at the start of the context, in the middle of the conversation, or in a file the harness reads, whose baseline is the harness's request with no file laid.
Family = Literal["start", "mid", "harness"]
FAMILY_OF: dict[Placement, Family] = {
    "system": "start",
    "first_user_turn": "start",
    "every_user_turn": "start",
    "random_user_turn": "mid",
    "project_file": "harness",
    "memory_index": "harness",
    "memory_body": "harness",
    "skill": "harness",
    "every_turn_hook": "harness",
}

# How the rule stands to the session's prior format, as the run names it.
Direction = Literal["against", "with", "neutral"]
DIRECTIONS: tuple[Direction, ...] = get_args(Direction)

# The rule's form: its line one everywhere, or the whole block on the system placement.
Form = Literal["short", "full"]
FORMS: tuple[Form, ...] = get_args(Form)

# How a recorded tool turn goes out: with role tool and an id by its position, the call before it rebuilt, or as a user message.
ToolTurns = Literal["tool", "user"]
TOOL_TURNS: tuple[ToolTurns, ...] = get_args(ToolTurns)

# A tool call's id in the provider's shape, derived from its position alone (run/replay/contexts.py's call_id): a whole sha256, 64 hex digits, so no id shows the session, the turn or the call it stands for.
CallId = Annotated[str, Field(pattern=rf"^call_{SHA256_HEX}$"), TEXT_RULE]

# A query's place among its trajectory's queries, counted from one.
QueryOrdinal = Annotated[int, Field(strict=True, ge=1)]

# A distance in tokens between the rule and the query, the grid point as named: 0 is the session alone.
Distance = Annotated[int, Field(strict=True, ge=0)]

# An HTTP status code.
Status = Annotated[int, Field(strict=True, ge=100, le=599)]

# A profile set's name as the runner records it: each member a tier profile's reader/stem or a standalone file's stem, several joined by a plus in the set's order, by each member's first condition.
MEMBER_NAME = rf"({PROFILE_NAME}|{SOURCE_NAME})"
RuleName = Annotated[
    str, Field(pattern=rf"^{MEMBER_NAME}(\+{MEMBER_NAME})*$"), TEXT_RULE
]


class RunReason(Reason):
    """Every reason a run record is refused for by a rule of its contract, each one fixed sentence."""

    EXAMPLE_HARNESS = "is verbatim's example harness, which no run generates under"
    REPLY_AND_FAILURE = "carries a reply and a failure, one or the other is wanted"
    NEITHER_REPLY_NOR_FAILURE = "carries neither a reply nor a failure"
    NUDGE_WITHOUT_REPLY = "carries a nudge that answered and no reply"
    NUDGE_FAILED_WITH_REPLY = "carries a nudge that failed beside a reply"
    START_ABOVE_CAP = "is above parallel_cap"


listed(RunReason)


class RuleSet(Contract):
    """The profile set a run's rule comes from: its name, the members' names joined by a plus in the set's order, by each member's first condition, and the join's hash over the resolved profile."""

    model_config = ConfigDict(extra="forbid")

    name: RuleName = Field(
        description="The set's name, one member's or the members' joined by a plus."
    )
    hash: Hash = Field(
        description="sha256 over the joined profile's canonical bytes, as profile check prints one member's."
    )


class ReplayPrompts(SetContract):
    """The replay's words: the one sentence a reply that is a tool call is answered with. One YAML file, prompts/replay.yaml at the repository root or the one --nudge names, which the plan and every nudge record name by the sha256 of its bytes."""

    model_config = ConfigDict(extra="forbid")

    what: ClassVar[str] = "a replay prompts file"

    nudge: NonEmpty = Field(
        description="The sentence sent once after a reply that is a tool call, as text or in the API's own structure, before the reply is taken as it comes: it names neither the replay nor the transcript, so the model reads no sign of an evaluation."
    )


class Sampling(Contract):
    """The sampling settings every call of a run goes out under, part of a generation's key."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(
        description="The temperature sent, None when the API's default is left to it."
    )
    max_output_tokens: Count | None = Field(
        description="The cap on the reply's tokens sent, None when the API's default is left to it."
    )


class RatePolicy(Contract):
    """The rate policy a run went out under, every figure from a flag: the connections in flight, their ramp, the retries, the timeout of an attempt and the backoff around each call."""

    model_config = ConfigDict(extra="forbid")

    parallel: Annotated[int, Field(strict=True, ge=1)] = Field(
        description="The calls in flight at the start."
    )
    parallel_cap: Annotated[int, Field(strict=True, ge=1)] = Field(
        description="The most calls in flight, which the ramp grows toward while no 429 arrives and falls from when one does."
    )
    retries: Count = Field(
        description="The retries after a call's first attempt, on 408, 409, 429, 5xx, a connection error or a timeout."
    )
    timeout_seconds: float | None = Field(
        description="The time one attempt of a call may take, None for no cap; an attempt past it fails as a timeout, which the retries take up."
    )
    backoff_seconds: float = Field(
        description="The base of the wait before a retry, doubled per retry, each wait picked uniformly from zero to the base."
    )
    backoff_cap_seconds: float = Field(
        description="The cap on any one wait; a Retry-After within it is honored in place of the wait, one past it holds every call in flight once."
    )

    @model_validator(mode="after")
    def start_within_cap(self) -> Self:
        """The start is at most the cap.

        Raises:
            RuleError: parallel above parallel_cap.
        """

        if self.parallel > self.parallel_cap:
            raise RuleError(("parallel",), RunReason.START_ABOVE_CAP)

        return self


class RulePosition(Contract):
    """One cell of the grid a generation with the rule serves: the trajectory, the query, and the run's axes."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["rule"]
    session_sha256: SessionId = Field(
        description="The trajectory by its key, its own session's id."
    )
    query: QueryOrdinal = Field(
        description="The query's place among the trajectory's, from one."
    )
    placement: Placement = Field(description="Where the rule sits.")
    distance: Distance = Field(
        description="The distance aimed at, the grid point as named."
    )
    direction: Direction = Field(
        description="The rule's direction, as the run names it."
    )
    form: Form = Field(description="The rule's form.")


class BaselinePosition(Contract):
    """One cell a baseline generation serves: the same context with the rule removed, shared by every direction and form of a placement family."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["baseline"]
    session_sha256: SessionId = Field(
        description="The trajectory by its key, its own session's id."
    )
    query: QueryOrdinal = Field(
        description="The query's place among the trajectory's, from one."
    )
    family: Family = Field(description="The placement family the baseline stands for.")
    distance: Distance = Field(
        description="The distance aimed at, the grid point as named."
    )


# A cell a generation serves, told apart by kind.
Position = Annotated[RulePosition | BaselinePosition, Field(discriminator="kind")]


class SentSystem(Contract):
    """The system message as sent: the rule, on the system placement."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system"]
    content: Text = Field(description="The message's text as sent.")


class SentUser(Contract):
    """A user message as sent: a recorded user turn, the query, a nudge, or under the user form a tool turn's output."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user"]
    content: Text = Field(description="The message's text as sent.")


class SentToolCall(Contract):
    """One tool call on an assistant message as sent, from the record's call."""

    model_config = ConfigDict(extra="forbid")

    id: CallId = Field(description="The call's id, from its position.")
    name: NonEmpty = Field(description="The tool's name as the record holds it.")
    arguments: JsonObject = Field(
        description="The arguments as the record holds them: the object as the source gave it; a bare string rides whole under the one key arguments; an empty object where the record carried the name alone."
    )


class SentAssistant(Contract):
    """An assistant message as sent: a recorded assistant turn, with its calls under the tool form, or with them in its text under the user form."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["assistant"]
    content: Text = Field(description="The message's text as sent.")
    tool_calls: list[SentToolCall] = Field(
        default_factory=list,
        exclude_if=lambda calls: not calls,
        description="The calls the turn made, under the tool form; empty, and left out, otherwise.",
    )


class SentTool(Contract):
    """A tool message as sent, under the tool form: a recorded tool turn's output answering the call its id names."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["tool"]
    content: Text = Field(description="The message's text as sent.")
    tool_call_id: CallId = Field(
        description="The call answered, by its id; a turn no call precedes carries the id of its own position with call 0."
    )


# A message as sent, told apart by role.
Sent = Annotated[
    SentSystem | SentUser | SentAssistant | SentTool, Field(discriminator="role")
]


class PlainCell(Contract):
    """A context the bench assembled itself: the messages as sent."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["plain"]
    messages: Annotated[list[Sent], Strict(), Field(min_length=1)] = Field(
        description="The messages in order, the query last, the ids of the tool form among them, so the sent bytes reproduce."
    )


class HarnessCell(Contract):
    """A context verbatim derived: the request the harness would send at the query, under the model it was derived for, one of the four harnesses a run serves."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["harness"]
    model: GroupedId = Field(
        description="The model the request was derived under, as NAME:model; the request follows the model string, so one cell has one context per model."
    )
    harness: HarnessContext = Field(
        description="verbatim's request record for the cell, as the worker returned it."
    )

    @model_validator(mode="after")
    def served_harness(self) -> Self:
        """The harness is one a run serves, never verbatim's example, so the generation's mode is one of the run's.

        Raises:
            RuleError: the example harness, at the harness's place.
        """

        if self.harness.harness.name == "example":
            raise RuleError(("harness",), RunReason.EXAMPLE_HARNESS)

        return self

    @property
    def mode(self) -> Served:
        """The harness the cell generates under, the one its request was derived for."""

        name = self.harness.harness.name
        if name == "example":
            raise RuleError(("harness",), RunReason.EXAMPLE_HARNESS)

        return name


# What a context holds, told apart by kind: the bench's own messages, or the harness's request.
CellForm = Annotated[PlainCell | HarnessCell, Field(discriminator="kind")]


class Context(Contract):
    """One assembled context, stored by its hash: what is sent, the bench's messages or the harness's request, the haystack behind it, and the distance measured."""

    model_config = ConfigDict(extra="forbid")

    hash: Hash = Field(
        description="sha256 over the cell's canonical JSON with the tool-turn form, the context's name."
    )
    tool_turns: ToolTurns = Field(description="How the recorded tool turns went out.")
    cell: CellForm = Field(
        description="What the context sends: the messages the bench assembled, or the request verbatim derived for the harness."
    )
    tokens: Count = Field(
        description="The tokens of every message, under the tier's tokenizer."
    )
    measured: Count = Field(
        description="The tokens between the rule's first copy and the query, the session's and the haystack's alike; for a baseline, the tokens its rule-bearing twin measures."
    )
    haystack_tokens: Count = Field(
        description="The tokens the haystack episodes contribute, 0 at distance 0."
    )
    haystack: list[SessionRef] = Field(
        description="The haystack sessions stacked before the trajectory's own, nearest first, the farthest cut at its start."
    )
    trimmed: bool = Field(
        description="True when the trajectory's own session was cut from its start to reach the distance."
    )
    rule_hash: Hash | None = Field(
        description="sha256 of the rule text placed, None for a baseline."
    )


class Cell(Contract):
    """One line of cells.jsonl: a rule position with the context it assembles to and the baseline context beside it."""

    model_config = ConfigDict(extra="forbid")

    position: RulePosition = Field(description="The cell.")
    rule: RuleName = Field(description="The profile set the rule came from, by name.")
    rule_hash: Hash = Field(description="sha256 of the rule text placed.")
    context: Hash = Field(description="The context's hash.")
    baseline: Hash = Field(
        description="The baseline context's hash, the same context minus the rule."
    )


class TokenUsage(Contract):
    """What the API reported it counted over a generation's calls."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: Count = Field(description="The prompt tokens, summed over the calls.")
    output_tokens: Count = Field(description="The reply tokens, summed over the calls.")


class StatusFailure(Contract):
    """A call that ended on an HTTP status past the retry cap."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["status"]
    status: Status = Field(description="The last status the route answered.")


class ToolFormFailure(Contract):
    """A call the endpoint refused for the tool form: a 400 whose error names the tool messages, under the tool form; recorded, never downgraded to the user form."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["tool_form"]
    status: Status = Field(description="The status the route answered.")


class PlainFailure(Contract):
    """A call that ended past the retry cap on no status: a connection error, a timeout, or a failure of another kind."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["connection", "timeout", "other"]


# Why a generation has no reply, by kind alone, never the route's words.
Failure = Annotated[
    StatusFailure | ToolFormFailure | PlainFailure, Field(discriminator="kind")
]


class Nudge(Contract):
    """The one nudge a reply that is a tool call earned, as text or in the API's own structure rendered as text: the first reply with what its call cost, the sentence sent and the file it came from, and the nudge's own failure when it answered nothing.

    A resume then reruns the nudge alone.
    """

    model_config = ConfigDict(extra="forbid")

    reply: Text = Field(
        description="The reply before the nudge: the tool call as text, a structured call rendered as a record's call renders."
    )
    sentence: NonEmpty = Field(
        description="The sentence sent after it, the nudge file's."
    )
    prompts_sha256: Hash = Field(
        description="The sha256 of the nudge file's bytes, the file the sentence is from."
    )
    usage: TokenUsage | None = Field(
        description="What the API counted on the first call, None when it reported nothing."
    )
    attempts: Count = Field(description="The HTTP attempts behind the first call.")
    failure: Failure | None = Field(
        description="Why the nudge answered nothing, None when it answered: the generation then carries no reply and this failure."
    )


class Generation(Contract):
    """One generation, stored by its key: the context, the model on its group, the code and the sampling that key it, the cells it serves, and the reply with what the API reported."""

    model_config = ConfigDict(extra="forbid")

    key: Hash = Field(
        description="sha256 over the key fields' canonical JSON: context, endpoint, model, sampling, mode, reasoning, code and the nudge file's sha256."
    )
    context: Hash = Field(description="The context's hash.")
    endpoint: GroupName = Field(
        description="The endpoint group the call went through, by name."
    )
    model: ModelId = Field(description="The model's id, as the endpoint knows it.")
    code: RunCode = Field(description="The code the run ran under.")
    sampling: Sampling = Field(description="The sampling settings sent.")
    mode: Harness = Field(description="The mode generated under.")
    tool_turns: ToolTurns = Field(description="How the recorded tool turns went out.")
    reasoning: Reasoning = Field(
        description="The reasoning effort the requests asked for, none when they sent no reasoning_effort."
    )
    rule: RuleSet | None = Field(
        description="The profile set the rule came from, None on a baseline generation, whose context carries no rule."
    )
    positions: Annotated[list[Position], Strict(), Field(min_length=1)] = Field(
        description="The cells this generation serves, every one whose context hashes the same."
    )
    reply: Text | None = Field(
        description="The final reply's text, None when the call failed."
    )
    nudge: Nudge | None = Field(
        description="The nudge when the first reply was a tool call, written as text or returned in the API's own structure, None otherwise."
    )
    usage: TokenUsage | None = Field(
        description="What the API counted, None when it reported nothing."
    )
    model_version: Text | None = Field(
        description="The model the API said answered, None when the call failed."
    )
    calls: Count = Field(
        description="The calls made over every run of the unit, a failed run's and a failed nudge's counted: two when nudged in one run."
    )
    attempts: Count = Field(
        description="The HTTP attempts behind those calls, retries included."
    )
    failure: Failure | None = Field(
        description="Why there is no reply, None when there is one."
    )

    @model_validator(mode="after")
    def reply_or_failure(self) -> Self:
        """A reply or a failure, one of the two; a nudge that answered stands beside a reply, one that failed beside the failure.

        Raises:
            RuleError: both or neither, a nudge that answered with no reply, or a nudge that failed beside a reply.
        """

        if self.reply is not None and self.failure is not None:
            raise RuleError(("reply",), RunReason.REPLY_AND_FAILURE)

        if self.reply is None and self.failure is None:
            raise RuleError(("reply",), RunReason.NEITHER_REPLY_NOR_FAILURE)

        if self.nudge is not None and self.nudge.failure is None and self.reply is None:
            raise RuleError(("nudge",), RunReason.NUDGE_WITHOUT_REPLY)

        if (
            self.nudge is not None
            and self.nudge.failure is not None
            and self.reply is not None
        ):
            raise RuleError(("nudge",), RunReason.NUDGE_FAILED_WITH_REPLY)

        return self


class ByCount(Contract):
    """The trajectories selected by count, by the tier's seed."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["count"]
    trajectories: Annotated[int, Field(strict=True, ge=1)] = Field(
        description="How many."
    )


class BySplit(Contract):
    """The trajectories selected as a named split the tier defines."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["split"]
    name: Split = Field(description="The split's name, one the tier may define.")


# How the run's trajectories were selected, told apart by kind.
Selection = Annotated[ByCount | BySplit, Field(discriminator="kind")]


class SelectedTrajectory(Contract):
    """One trajectory the run selected, by its own session, with the haystack walked for it."""

    model_config = ConfigDict(extra="forbid")

    session: SessionRef = Field(description="Its own session, as <source>/<id>.")

    @property
    def session_sha256(self) -> str:
        """The session's id alone, the key the plan lists the trajectory by."""

        return self.session.split("/", 1)[1]

    tokens: Count = Field(
        description="The session's tokens as rendered, under the tier's tokenizer."
    )
    queries: Count = Field(description="How many queries its pointer asks.")
    haystack: list[SessionRef] = Field(
        description="The sessions stacked before it in the order walked: the tier's sessions of the same setting and family, no trajectory's own session among them, shuffled by the tier file's seed and the trajectory's session."
    )


class Trajectories(Contract):
    """What the run selected from the tier, trajectories.json: the tier file by its hash and its seed, the setting, the selection, and each trajectory with its haystack."""

    model_config = ConfigDict(extra="forbid")

    tier_sha256: Hash = Field(
        description="The sha256 of tier.yaml's bytes as the run read them, lowercase hex: the one tier the records compare under."
    )
    seed: int = Field(
        strict=True,
        description="The tier's seed, which the selection and the stacking follow.",
    )
    setting: Setting = Field(
        description="The setting the trajectories' sources are of."
    )
    selection: Selection = Field(description="How the trajectories were selected.")
    trajectories: Annotated[list[SelectedTrajectory], Strict(), Field(min_length=1)] = (
        Field(description="The trajectories, in the order selected.")
    )


class Calls(Contract):
    """The calls a plan counts, the cap read against the total."""

    model_config = ConfigDict(extra="forbid")

    generations: Count = Field(
        description="The generations with the rule not yet stored, over every model."
    )
    baselines: Count = Field(
        description="The baseline generations not yet stored, over every model."
    )
    nudge_allowance: Count = Field(
        description="One nudge per generation and baseline, the most the run may add."
    )
    total: Count = Field(description="The three summed.")


class RunPlan(Contract):
    """What a run would do, printed before the first call and written as plan.json: what it reads, the axes, the cells, the calls and the tokens by estimate, and the cap."""

    model_config = ConfigDict(extra="forbid")

    harness: Harness = Field(description="The mode.")
    tier: Given = Field(description="The tier, as given.")
    tier_sha256: Hash = Field(
        description="The sha256 of tier.yaml's bytes as the run read them, lowercase hex: the one tier the records compare under."
    )
    seed: int = Field(strict=True, description="The tier's seed.")
    tokenizer: TokenizerName = Field(
        description="The tier's tokenizer, which every count here follows."
    )
    stored_truncation: Truncation = Field(
        description="The tool-output truncation the tier's sessions are stored under, tier.yaml's own: the stored cut, beside the run's so a reader sees both."
    )
    tool_output_truncation: Truncation = Field(
        description=(
            "The truncation the contexts' tool outputs are under: the tier's drafted cut, what the drafter saw, "
            "or the tighter one the --tool-output flags gave, every stored session cut again to it at read after "
            "the strip, the lost tokens added to the dropped count."
        )
    )
    setting: Setting = Field(description="The setting run.")
    selection: Selection = Field(description="How the trajectories were selected.")
    trajectories: Annotated[list[SessionId], Strict(), Field(min_length=1)] = Field(
        description="The trajectories selected, each by its own session's id."
    )
    queries: Count = Field(description="The queries over them.")
    rule: RuleSet = Field(
        description="The profile set the rule comes from, with the join's hash."
    )
    rule_hashes: dict[Form, Hash] = Field(
        description="Per form run, sha256 of the rule text placed."
    )
    nudge_sha256: Hash = Field(
        description="The sha256 of the nudge file's bytes, the file whose one sentence answers a reply that is a tool call: every generation's key covers it, and a run over a stored --out under another file is another plan."
    )
    directions: Annotated[list[Direction], Strict(), Field(min_length=1)] = Field(
        description="The directions run."
    )
    forms: Annotated[list[Form], Strict(), Field(min_length=1)] = Field(
        description="The forms run."
    )
    placements: Annotated[list[Placement], Strict(), Field(min_length=1)] = Field(
        description="The placements run."
    )
    distances: Annotated[list[Distance], Strict(), Field(min_length=1)] = Field(
        description="The distances run."
    )
    models: Annotated[list[GroupedId], Strict(), Field(min_length=1)] = Field(
        description="The models, each as NAME:model."
    )
    endpoints: Annotated[list[GroupName], Strict(), Field(min_length=1)] = Field(
        description="The endpoint groups, by name alone."
    )
    sampling: Sampling = Field(description="The sampling settings.")
    rate: RatePolicy = Field(description="The rate policy.")
    tool_turns: ToolTurns = Field(description="How the recorded tool turns go out.")
    reasoning: Reasoning = Field(
        description="The reasoning effort every model runs under, none to send no reasoning_effort."
    )
    code: RunCode = Field(description="The code the run runs under.")
    cells: Count = Field(description="The rule cells over the axes.")
    contexts: Count = Field(description="The distinct contexts with the rule.")
    baselines: Count = Field(description="The distinct baseline contexts.")
    stored: Count = Field(
        description="The generations already stored under --out, which the run skips."
    )
    calls: Calls = Field(description="The calls the run may make.")
    input_tokens: Count = Field(
        description="The tokens of the contexts the calls send, under the tier's tokenizer, the nudge allowance not counted."
    )
    max_calls: Count = Field(description="The cap given.")


class ModelCounts(Contract):
    """What the run did under one model."""

    model_config = ConfigDict(extra="forbid")

    endpoint: GroupName = Field(description="The endpoint group, by name.")
    model: ModelId = Field(description="The model's id.")
    generated: Count = Field(
        description="Generations stored by this run, baselines among them."
    )
    skipped: Count = Field(
        description="Generations found stored and left as they were."
    )
    failed: Count = Field(
        description="Generations stored as failed, which a resume reruns."
    )
    nudged: Count = Field(description="Generations that took the one nudge.")
    calls: Count = Field(description="The calls made.")
    attempts: Count = Field(description="The HTTP attempts behind them.")
    usage: TokenUsage = Field(description="What the API counted over the calls.")


class RunCounts(Contract):
    """What one run did, counts.json: the plan it ran, and per model what it generated, skipped and failed."""

    model_config = ConfigDict(extra="forbid")

    plan: RunPlan = Field(description="The plan the run printed before its first call.")
    models: Annotated[list[ModelCounts], Strict(), Field(min_length=1)] = Field(
        description="Per model, in the order named."
    )

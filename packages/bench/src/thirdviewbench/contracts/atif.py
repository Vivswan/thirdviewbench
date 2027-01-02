"""ATIF v2.0, Harbor's trajectory interchange format, as the bench reads and writes it: the records of a trajectories document, one JSON line each, and the bench's own slot in their extensions maps.

The shapes are the spec's, https://atif.harborframework.com/spec/v2.0 (schema_version ATIF-v2.0,
final 2026-12-18), as its JSON schema closes them,
https://atif.harborframework.com/schema/v2.0/atif-record.schema.json with common-defs beside it:
every field a closed object lists is declared here, required where the schema requires it and
absent otherwise, read as None when omitted and refused when written null, since the spec has a
writer omit what it does not know and gives no optional property a null type. An object the
bench neither writes nor reads inside, a canonical action or a tool's input schema, stays the JSON
object the schema types it as. An events document is refused at its header, so the event record's
shapes are not modeled.

The bench's metadata rides in the extensions maps, the spec's one home for a tool's own data
("Extensions Model": a map keyed by reverse-DNS domain or RFC 3986 URI, present on every record
payload), under the one key NAMESPACE: the trajectory's slot carries the run's facts and who wrote
the document, a step's slot the turn's labels, an action's slot the tool result's labels and a
call's bare-string arguments. A reader that ignores extensions reads a valid trajectory; the
bench's own reader reads the run back. A later stage that hands a document to verbatim's `to` or
`request` strips this namespace first or passes `--drop-unsupported` and reads the dropped list:
verbatim refuses by default any field a harness's store cannot carry, naming it by path, a foreign
extensions key being its README's own example.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from thirdviewbench.contracts.code import TreeCode, WheelCode
from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    JsonObject,
    Reason,
    RuleError,
    Text,
    listed,
)
from thirdviewbench.contracts.root import (
    Count,
    Domain,
    Hash,
    NonEmpty,
    Pillar,
    SessionId,
    SourceId,
    Timestamp,
)
from thirdviewbench.contracts.survey.hub import Commit
from thirdviewbench.contracts.survey.run import (
    AnswerPlacement,
    EndKind,
    Figure,
    MessageRole,
    Provenance,
    RunDate,
    RunScore,
    TurnKind,
)

# The one schema version the bench reads and writes: the spec's wire version string, exactly.
SCHEMA_VERSION = "ATIF-v2.0"

# The one document type the bench holds: consolidated trajectories, never an events stream.
TRAJECTORIES = "trajectories"

# The bench's one key in an extensions map, the reverse-DNS form of the project's domain: the slot's models here and the reader know it, nothing else spells it.
NAMESPACE = "fyi.thirdviewbench"

# The spec's name for an action the environment or the system produced with no call of the agent's behind it: the type the v1 migration gives a null-source observation, and the one type the bench's writer sets.
INTERNAL = "internal"

# Which payload field a content part carries for each type, the spec's one-of rule.
PAYLOAD_OF = {
    "text": "text",
    "reasoning": "reasoning",
    "data": "data",
    "image": "source",
    "audio": "source",
    "video": "source",
    "document": "source",
    "action": "action_id",
}

# The closed vocabularies of the schema. Its open ones (a status, a stop reason, a lineage reason, an action type) are words of at least one character,
# its counts whole numbers from zero or from one, its amounts (a cost, a duration, a budget) numbers from zero, each strict: a numeral in quotes or a flag where a number is due is refused, as the schema's JSON types refuse them.
DocumentType = Literal["events", "trajectories"]
StepSource = Literal["system", "user", "agent"]
ContentPartType = Literal[
    "text", "reasoning", "data", "image", "audio", "video", "document", "action"
]
OutputContentPartType = Literal[
    "text", "reasoning", "data", "image", "audio", "video", "document"
]
ActionExecutor = Literal["client", "environment", "provider", "external"]
TruncationStrategy = Literal["head", "tail", "head_tail"]

Word = Annotated[str, Field(min_length=1), TEXT_RULE]
Positive = Annotated[int, Field(strict=True, ge=1)]
Amount = Annotated[float, Field(strict=True, ge=0)]
Number = Annotated[float, Field(strict=True)]
Whole = Annotated[int, Field(strict=True)]
Flag = Annotated[bool, Field(strict=True)]
Sha256Urn = Annotated[str, Field(pattern=r"^urn:sha256:[0-9a-f]{64}$"), TEXT_RULE]
Extensions = dict[Word, JsonObject]

# A version as npm names a release of verbatim, a semantic version with its prerelease and build parts, 0.0.1-main.155.20261230.g52332a2 one.
# The pattern is the regular expression semver.org publishes for a valid version, as published there:
# https://semver.org/#is-there-a-suggested-regular-expression-regex-to-check-a-semver-string
VerbatimVersion = Annotated[
    str,
    Field(
        pattern=r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$"
    ),
    TEXT_RULE,
]


def is_none(value: object) -> bool:
    """Whether the value is None, the test under which an optional field is left out of a written record."""

    return value is None


def absent(description: str) -> Any:  # noqa: ANN401 - as pydantic types Field: a checker reads the field's annotation, not the specifier
    """A field the schema leaves optional, pydantic's Field with the two settings every such field shares: None when the document omits it, and left out when written, as the spec has a writer omit what it does not know.

    The field's type carries no null: the schema has none for an optional property, so a null
    written in the field's place is refused by its place and kind, where an omission reads None.
    """

    return Field(default=None, exclude_if=is_none, description=description)


class PartReason(Reason):
    """Every reason a content part or a step is refused for by a rule of its contract beyond its fields' shapes, each one fixed sentence."""

    PAYLOAD_AGAINST_TYPE = "carries no payload of its type, or another type's"
    ACTION_ID_AGAIN = "names an action id twice"
    MARKER_WITHOUT_ACTION = "has an action marker naming no action of the step"
    PART_WITHOUT_ITS_WHOLE = "is a part count without the count it is part of"
    NEITHER_DIGEST_NOR_URI = "names neither a digest nor a uri"
    MODIFIES_NOTHING = "records no truncation, redaction or extension"


listed(PartReason)


class ProvenanceReason(Reason):
    """Every reason a companion read on the slot is refused for beyond its fields' shapes, each one fixed sentence."""

    NEITHER_READ = "has neither an opener read nor a field read"


listed(ProvenanceReason)

# The counts the schema makes dependent on the count they are part of (dependentRequired): a cache or reasoning count without its input or output count is refused.
DEPENDENT_COUNTS = {
    "cache_read_tokens": "input_tokens",
    "cache_write_tokens": "input_tokens",
    "reasoning_tokens": "output_tokens",
}
DEPENDENT_TOTALS = {
    "total_cache_read_tokens": "total_input_tokens",
    "total_cache_write_tokens": "total_input_tokens",
    "total_reasoning_tokens": "total_output_tokens",
}


def with_their_wholes(record: BaseModel, dependents: dict[str, str]) -> None:
    """Each part count present comes with the count it is part of.

    Raises:
        RuleError: a part count whose whole is absent, by the part's field.
    """

    for part, whole in dependents.items():
        if getattr(record, part) is not None and getattr(record, whole) is None:
            raise RuleError((part,), PartReason.PART_WITHOUT_ITS_WHOLE)


class Principal(Contract):
    """The caller or actor behind a session, a trajectory or an action."""

    model_config = ConfigDict(extra="forbid")

    identifier: Word = absent("The caller or actor's identifier.")
    extensions: Extensions = absent("Namespaced vendor or tenant attributes.")


class ErrorInfo(Contract):
    """A structured error on a trajectory, a step or an action."""

    model_config = ConfigDict(extra="forbid")

    code: Text = absent("A machine-readable error code.")
    message: Text = absent("A human-readable error message.")
    extensions: Extensions = absent("Namespaced details of the error.")


class BlobReference(Contract):
    """A content-addressed blob a document points at instead of inlining."""

    model_config = ConfigDict(extra="forbid")

    digest: Sha256Urn = absent("The content's sha256 as a urn.")
    uri: Word = absent("Where the content is, an RFC 3986 URI.")
    media_type: Word = Field(description="The content's IANA media type.")
    size_bytes: Count = absent("The content's size in bytes.")
    filename: Text = absent("The content's file name.")

    @model_validator(mode="after")
    def digest_or_uri(self) -> BlobReference:
        """The content is reachable by its digest or its uri, one at least, the schema's anyOf."""

        if self.digest is None and self.uri is None:
            raise RuleError(("digest",), PartReason.NEITHER_DIGEST_NOR_URI)

        return self


class MediaSource(BlobReference):
    """The source of an image, audio, video or document part: a blob reference with a duration for audio and video."""

    duration_sec: Amount = absent("The duration in seconds of audio or video.")


class ReasoningContent(Contract):
    """A reasoning part's content: the text, whether it is a summary, and a verification signature."""

    model_config = ConfigDict(extra="forbid")

    text: Text = absent(
        "The reasoning, verbatim or a summary; omitted when the provider redacted it."
    )
    summarized: Flag = absent("True when the text is a summary.")
    signature: Text = absent("A verification signature or encrypted payload.")


class TruncationInfo(Contract):
    """How an inline value was truncated and where the whole is."""

    model_config = ConfigDict(extra="forbid")

    original_bytes: Count = absent("The value's size before truncation.")
    strategy: TruncationStrategy = absent("Which end was kept.")
    blob: BlobReference = absent("The whole value as a blob.")
    extensions: Extensions = absent("Namespaced truncation details.")


class RedactionInfo(Contract):
    """One redaction applied to an inline value."""

    model_config = ConfigDict(extra="forbid")

    strategy: Word = absent("How the value was redacted: omitted, masked, hashed.")
    reason: Word = absent("Why: pii, secret, policy, other.")
    code: Text = absent("A machine-readable redaction code.")
    count: Positive = absent("How many spans were redacted.")
    extensions: Extensions = absent("Namespaced redaction details.")


class FieldModification(Contract):
    """What was done to one field of a record: a truncation, redactions, or both."""

    model_config = ConfigDict(extra="forbid")

    truncation: TruncationInfo = absent("The field's truncation.")
    redactions: Annotated[list[RedactionInfo], Field(min_length=1)] = absent(
        "The field's redactions."
    )
    extensions: Extensions = absent("Namespaced modification details.")

    @model_validator(mode="after")
    def modifies_something(self) -> FieldModification:
        """At least one of the three is recorded, the schema's minProperties."""

        if (
            self.truncation is None
            and self.redactions is None
            and self.extensions is None
        ):
            raise RuleError(("truncation",), PartReason.MODIFIES_NOTHING)

        return self


ModifiedFields = dict[Text, FieldModification]


def one_payload(part: BaseModel, kind: str) -> None:
    """The part carries the payload field of its type and no other, the spec's one-of rule over text, reasoning, data, source and action_id.

    Raises:
        RuleError: the type's payload is missing or another type's is present.
    """

    carried = {
        name
        for name in set(PAYLOAD_OF.values())
        if getattr(part, name, None) is not None
    }
    if carried != {PAYLOAD_OF[kind]}:
        raise RuleError(("type",), PartReason.PAYLOAD_AGAINST_TYPE)


class ContentPart(Contract):
    """One block of a step's content: text, reasoning, structured data, media, or the marker of an action the step invoked at that point."""

    model_config = ConfigDict(extra="forbid")

    type: ContentPartType = Field(
        description="The part's type, which names the one payload field it carries; required in a trajectories document."
    )
    text: Text = absent("The text of a text part.")
    reasoning: ReasoningContent = absent("The content of a reasoning part.")
    data: JsonObject = absent("The object of a data part.")
    source: MediaSource = absent("The source of a media part.")
    action_id: Word = absent(
        "The action an action marker stands for, one of the step's actions."
    )
    modified_fields: ModifiedFields = absent("What was done to the part's fields.")
    extensions: Extensions = absent("Namespaced part metadata.")

    @model_validator(mode="after")
    def payload_of_its_type(self) -> ContentPart:
        """Exactly the payload of the part's type is carried."""

        one_payload(self, self.type)

        return self


class OutputContentPart(Contract):
    """One block of an action's output: as a content part, with no action marker among the types."""

    model_config = ConfigDict(extra="forbid")

    type: OutputContentPartType = Field(
        description="The part's type, which names the one payload field it carries."
    )
    text: Text = absent("The text of a text part.")
    reasoning: ReasoningContent = absent("The content of a reasoning part.")
    data: JsonObject = absent("The object of a data part.")
    source: MediaSource = absent("The source of a media part.")
    modified_fields: ModifiedFields = absent("What was done to the part's fields.")
    extensions: Extensions = absent("Namespaced part metadata.")

    @model_validator(mode="after")
    def payload_of_its_type(self) -> OutputContentPart:
        """Exactly the payload of the part's type is carried."""

        one_payload(self, self.type)

        return self


class Citation(Contract):
    """A source a step cited."""

    model_config = ConfigDict(extra="forbid")

    uri: Text = absent("The cited source's URI.")
    title: Text = absent("The cited source's title.")
    cited_text: Text = absent("The text cited.")
    extensions: Extensions = absent("Namespaced citation details.")


class CompactionInfo(Contract):
    """A step that compacted, truncated or injected context, and what it replaced."""

    model_config = ConfigDict(extra="forbid")

    trigger: Word = absent("What triggered it: limit, manual, agent, and so on.")
    boundary: Word = absent("How it applies: replace, truncate, append.")
    event_id_start: Text = absent("The first event compacted.")
    event_id_end: Text = absent("The last event compacted.")
    step_id_start: Positive = absent("The first step compacted.")
    step_id_end: Positive = absent("The last step compacted.")
    summary: Text = absent("The summary or handoff prompt that replaced the range.")
    tokens_before: Count = absent("The context's tokens before.")
    tokens_after: Count = absent("The context's tokens after.")
    compaction_trajectory_id: Text = absent(
        "The child trajectory that produced the summary."
    )
    extensions: Extensions = absent("Namespaced compaction details.")


class GranularTokenUsage(Contract):
    """Token usage split by model and modality."""

    model_config = ConfigDict(extra="forbid")

    model_name: Text = absent("The model.")
    modality: Word = absent("The modality: text, image, audio, video, document.")
    input_tokens: Count = absent("Input tokens, cached ones included.")
    output_tokens: Count = absent("Output tokens, reasoning ones included.")
    cache_read_tokens: Count = absent("Input tokens read from a cache.")
    cache_write_tokens: Count = absent("Input tokens written to a cache.")
    reasoning_tokens: Count = absent("Output tokens spent reasoning.")
    cost_usd: Amount = absent("The cost in US dollars.")

    @model_validator(mode="after")
    def parts_with_their_wholes(self) -> GranularTokenUsage:
        """A cache or reasoning count comes with its input or output count."""

        with_their_wholes(self, DEPENDENT_COUNTS)

        return self


class StepMetrics(Contract):
    """What one inference cost: tokens, money, time, and the token-level data a training run keeps."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: Count = absent("Input tokens, cached ones included.")
    output_tokens: Count = absent("Output tokens, reasoning ones included.")
    cache_read_tokens: Count = absent("Input tokens read from a cache.")
    cache_write_tokens: Count = absent("Input tokens written to a cache.")
    reasoning_tokens: Count = absent("Output tokens spent reasoning.")
    cost_usd: Amount = absent("The cost in US dollars.")
    cost_source: Word = absent("Where the cost came from: reported, estimated.")
    retry_count: Count = absent("Transport retries within the step.")
    time_to_first_token_ms: Amount = absent("Milliseconds to the first token.")
    duration_ms: Amount = absent("The inference's wall time in milliseconds.")
    response_id: Text = absent("The provider's inference id.")
    prompt_token_ids: list[Whole] = absent("The prompt's token ids.")
    completion_token_ids: list[Whole] = absent("The completion's token ids.")
    logprobs: list[Number] = absent("The log probability of each generated token.")
    granular: list[GranularTokenUsage] = absent(
        "The usage split by model and modality."
    )
    extensions: Extensions = absent("Namespaced metrics.")

    @model_validator(mode="after")
    def parts_with_their_wholes(self) -> StepMetrics:
        """A cache or reasoning count comes with its input or output count."""

        with_their_wholes(self, DEPENDENT_COUNTS)

        return self


class FinalMetrics(Contract):
    """A trajectory's or a session's rollup over its steps."""

    model_config = ConfigDict(extra="forbid")

    total_input_tokens: Count = absent("Input tokens summed.")
    total_output_tokens: Count = absent("Output tokens summed.")
    total_cache_read_tokens: Count = absent("Cache reads summed.")
    total_cache_write_tokens: Count = absent("Cache writes summed.")
    total_reasoning_tokens: Count = absent("Reasoning tokens summed.")
    total_cost_usd: Amount = absent("The cost summed, when every call reported one.")
    cost_source: Word = absent("Where the costs came from, when they agree.")
    total_steps: Count = absent("The steps counted.")
    total_llm_calls: Count = absent("The inferences counted.")
    total_duration_ms: Amount = absent("End time less start time, in milliseconds.")
    granular: list[GranularTokenUsage] = absent(
        "The usage split by model and modality."
    )
    extensions: Extensions = absent("Namespaced metrics.")

    @model_validator(mode="after")
    def parts_with_their_wholes(self) -> FinalMetrics:
        """A cache or reasoning total comes with its input or output total."""

        with_their_wholes(self, DEPENDENT_TOTALS)

        return self


class ModelMetadata(Contract):
    """The model behind an agent, a step or an action: its name and how it was run."""

    model_config = ConfigDict(extra="forbid")

    name: Text = absent("The model's name as the provider spells it.")
    provider: Text = absent("The provider.")
    version: Text = absent("The model's version.")
    reasoning_effort: Text = absent(
        "The qualitative effort tier, a plain string in the schema."
    )
    reasoning_budget: Amount = absent("The numeric thinking budget or ratio.")
    context_window_tokens: Count = absent("The context window in tokens.")
    supported_modalities: list[Word] = absent("The modalities the model takes.")
    parameters: JsonObject = absent("The inference parameters.")
    identifier: Word = absent("The model's resource identifier.")
    extensions: Extensions = absent("Namespaced model metadata.")


class ToolDefinition(Contract):
    """A tool the agent could call, in the Model Context Protocol's shape."""

    model_config = ConfigDict(extra="forbid")

    name: Word = Field(description="The tool's name.")
    title: Text = absent("The tool's title.")
    description: Text = absent("The tool's description.")
    input_schema: JsonObject = absent("The arguments' JSON schema.")
    output_schema: JsonObject = absent("The output's JSON schema.")
    annotations: JsonObject = absent("The tool's annotations.")
    executor: ActionExecutor = absent("Where the tool runs by default.")
    mcp_server: Text = absent("The MCP server that serves it.")
    identifier: Word = absent("The tool's resource identifier.")
    extensions: Extensions = absent("Namespaced tool metadata.")


class SkillDefinition(Contract):
    """A skill available to the agent."""

    model_config = ConfigDict(extra="forbid")

    name: Word = Field(description="The skill's name.")
    description: Text = absent("The skill's description.")
    version: Text = absent("The skill's version.")
    uri: Text = absent("Where the skill is.")
    identifier: Word = absent("The skill's resource identifier.")
    type: Text = absent("The skill's type.")
    source: BlobReference = absent("The skill's source as a blob.")
    extensions: Extensions = absent("Namespaced skill metadata.")


class McpServerDefinition(Contract):
    """An MCP server the agent was connected to."""

    model_config = ConfigDict(extra="forbid")

    name: Word = Field(description="The server's name.")
    transport: Text = absent("The transport.")
    uri: Text = absent("The server's URI.")
    command: Text = absent("The command that starts it.")
    args: list[Text] = absent("The command's arguments.")
    version: Text = absent("The server's version.")
    identifier: Word = absent("The server's resource identifier.")
    tools: list[Text] = absent("The tools it serves.")
    extensions: Extensions = absent("Namespaced server metadata.")


class SubagentDefinition(Contract):
    """A subagent the agent could delegate to."""

    model_config = ConfigDict(extra="forbid")

    name: Word = Field(description="The subagent's name.")
    description: Text = absent("The subagent's description.")
    model_name: Text = absent("The subagent's model.")
    system_instructions: Text = absent("The subagent's system instructions.")
    allowed_tools: list[Text] = absent("The tools the subagent may call.")
    identifier: Word = absent("The subagent's resource identifier.")
    modified_fields: ModifiedFields = absent("What was done to the fields.")
    extensions: Extensions = absent("Namespaced subagent metadata.")


class AgentMetadataProperties(Contract):
    """The agent harness and model configuration as the header's preview carries it, every field optional."""

    model_config = ConfigDict(extra="forbid")

    name: Word = absent("The agent system's name: claude-code, terminus-2.")
    version: Text = absent("The agent system's version.")
    role: Text = absent("The agent's role in a multi-agent run.")
    identifier: Word = absent("The agent's resource identifier.")
    model: ModelMetadata = absent("The default model.")
    system_instructions: Text = absent("The system instructions.")
    skills: list[SkillDefinition] = absent("The skills available.")
    mcp_servers: list[McpServerDefinition] = absent("The MCP servers connected.")
    subagents: list[SubagentDefinition] = absent("The subagents available.")
    tools: list[ToolDefinition] = absent("The tools available.")
    modified_fields: ModifiedFields = absent("What was done to the fields.")
    extensions: Extensions = absent("Namespaced agent metadata.")


class AgentMetadata(AgentMetadataProperties):
    """The agent harness and model configuration on a trajectory body record, the name required."""

    name: Word = Field(description="The agent system's name: claude-code, terminus-2.")


class SandboxMetadata(Contract):
    """The sandbox an environment ran in."""

    model_config = ConfigDict(extra="forbid")

    type: Text = absent("The sandbox's kind.")
    image: Text = absent("The image.")
    network_restricted: Flag = absent("Whether the network was restricted.")
    filesystem_restricted: Flag = absent("Whether the file system was restricted.")
    writable_roots: list[Text] = absent("The roots the agent could write under.")
    approval_mode: Text = absent("The approval mode.")
    extensions: Extensions = absent("Namespaced sandbox metadata.")


class VcsMetadata(Contract):
    """The version control state of an environment."""

    model_config = ConfigDict(extra="forbid")

    system: Text = absent("The version control system.")
    repo_uri: Text = absent("The repository's URI.")
    root_dir: Text = absent("The repository's root.")
    branch: Text = absent("The branch.")
    commit: Text = absent("The commit.")
    dirty: Flag = absent("Whether the tree had uncommitted changes.")
    diff: BlobReference = absent("The uncommitted diff as a blob.")
    extensions: Extensions = absent("Namespaced version control metadata.")


class EnvironmentDefinition(Contract):
    """A runtime environment or sandbox a trajectory's actions ran in."""

    model_config = ConfigDict(extra="forbid")

    name: Word = absent("The environment's name, which an action targets.")
    os: Text = absent("The operating system.")
    os_version: Text = absent("Its version.")
    arch: Text = absent("The architecture.")
    cwd: Text = absent("The working directory.")
    shell: Text = absent("The shell.")
    identifier: Word = absent("The environment's resource identifier.")
    sandbox: SandboxMetadata = absent("The sandbox.")
    vcs: VcsMetadata = absent("The version control state.")
    extensions: Extensions = absent("Namespaced environment metadata.")


class ApprovalInfo(Contract):
    """The approval decision an action went through."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approved", "rejected", "timeout"] = Field(
        description="The decision, a closed word."
    )
    authority: Literal["user", "agent", "policy"] = Field(
        description="Who decided, a closed word."
    )
    reason: Text = absent("Why.")
    reviewer: Text = absent("Who reviewed.")
    decision_time: Timestamp = absent("When.")
    extensions: Extensions = absent("Namespaced approval details.")


class Action(Contract):
    """One action of a step: a tool call with its result, or an observation the environment produced, colocated as the spec colocates them.

    The name is required in a trajectories document; the type is an open word, which the spec gives
    "internal" or "system" for an observation with no call behind it, and which the bench's writer
    sets on that one kind alone.
    """

    model_config = ConfigDict(extra="forbid")

    action_id: Word = Field(
        description="The action's id, unique within its trajectory."
    )
    event_ids: list[Word] = absent("The events folded into the action.")
    type: Word = absent(
        "An open word: tool, system, user_interaction, policy, internal."
    )
    parent_action_id: Word = absent("The enclosing action.")
    executor: ActionExecutor = absent("Where it ran.")
    environment_name: Word = absent("The environment it targeted.")
    task_id: Text = absent("The background task it belongs to.")
    task_detached: Flag = absent("True when it spawned a task that outlives the step.")
    errored: Flag = absent("True on a tool error or a non-zero exit.")
    error: ErrorInfo = absent("The structured error.")
    name: Word = Field(description="The raw tool or action name the harness emitted.")
    uri: Word = absent("The tool's URI or resource identifier.")
    arguments: JsonObject = absent("The raw call arguments, an object.")
    approval: ApprovalInfo = absent("The approval decision.")
    output: list[OutputContentPart] = absent("The result's parts.")
    canonical: JsonObject = absent(
        "The harness-agnostic overlay of the Canonical Actions Catalog, not read here."
    )
    model: ModelMetadata = absent("The model of an internal inference.")
    metrics: StepMetrics = absent("The metrics of an internal inference.")
    start_time: Timestamp = absent("When it started.")
    end_time: Timestamp = absent("When it ended.")
    modified_fields: ModifiedFields = absent("What was done to the fields.")
    extensions: Extensions = absent("Namespaced action metadata.")


class Step(Contract):
    """One logical turn: a user message, a system instruction, or one agent inference with the actions it invoked."""

    model_config = ConfigDict(extra="forbid")

    step_id: Positive = Field(description="The 1-based index within the trajectory.")
    event_ids: list[Word] = absent("The events folded into the step.")
    original_trajectory_id: Word = absent("The trajectory a copied step came from.")
    original_trajectory_reason: Word = absent("Why it was copied.")
    source: StepSource = Field(
        description="Who produced the step: system, user or agent."
    )
    agent_name: Word = absent(
        "The subagent's name when it differs from the trajectory's."
    )
    start_time: Timestamp = absent("When the turn started.")
    end_time: Timestamp = absent("When the turn ended.")
    model: ModelMetadata = absent("The model when it differs from the trajectory's.")
    compaction: CompactionInfo = absent("The compaction the step performed.")
    content: list[ContentPart] = absent(
        "The blocks in generation order, an action marker where each action was invoked."
    )
    actions: list[Action] = absent("The actions executed during the step.")
    citations: list[Citation] = absent("The sources cited.")
    error: ErrorInfo = absent("The structured error when the step failed.")
    stop_reason: Word = absent(
        "Why the inference stopped: completed, tools, and so on."
    )
    metrics: StepMetrics = absent("The inference's metrics.")
    modified_fields: ModifiedFields = absent("What was done to the fields.")
    extensions: Extensions = absent("Namespaced step metadata.")

    @model_validator(mode="after")
    def markers_name_the_steps_actions(self) -> Step:
        """Each action id stands once in the step, and each action marker of the content names one of them.

        Raises:
            RuleError: an action id twice, by the later action's position; a marker naming no action, by the part's position.
        """

        ids: set[str] = set()
        for index, action in enumerate(self.actions or []):
            if action.action_id in ids:
                raise RuleError(("actions", index), PartReason.ACTION_ID_AGAIN)

            ids.add(action.action_id)

        for index, part in enumerate(self.content or []):
            if part.action_id is not None and part.action_id not in ids:
                raise RuleError(("content", index), PartReason.MARKER_WITHOUT_ACTION)

        return self


class Session(Contract):
    """A group of related trajectories under one session id."""

    model_config = ConfigDict(extra="forbid")

    title: Text = absent("The session's title.")
    principal: Principal = absent("The caller or actor.")
    start_time: Timestamp = absent("The earliest trajectory start.")
    end_time: Timestamp = absent("The latest trajectory end.")
    final_metrics: FinalMetrics = absent("The rollup over the session's native steps.")
    tags: list[Text] = absent("Free-form tags.")
    extensions: Extensions = absent("Namespaced session metadata.")


class TrajectoryProperties(Contract):
    """One linear execution path as the header's preview carries it, every field optional, the agent a patch."""

    model_config = ConfigDict(extra="forbid")

    parent_trajectory_id: Word = absent("The parent of a non-root trajectory.")
    parent_reason: Word = absent("The relationship to the parent.")
    parent_event_id: Word = absent("The parent's event where this branched.")
    parent_action_id: Word = absent("The parent's action that spawned this.")
    parent_step_id: Positive = absent("The parent's step holding the branch point.")
    parent_steps_excluded: Flag = absent("True when shared prefix steps are omitted.")
    ancestor_trajectory_ids: list[Word] = absent(
        "The ancestry from the root down; empty on a root."
    )
    child_trajectory_ids: list[Word] = absent("The direct children.")
    trajectory_depth: Count = absent("The 0-based depth; 0 on a root.")
    version: Text = absent("A revision of the record.")
    title: Text = absent("The trajectory's title.")
    principal: Principal = absent("The caller or actor.")
    status: Word = absent(
        "An open word: running, completed, failed, cancelled, max_steps, context_limit."
    )
    error: ErrorInfo = absent("The fatal error when the status says one.")
    start_time: Timestamp = absent("The earliest step start.")
    end_time: Timestamp = absent("The latest step or action time.")
    agent: AgentMetadataProperties = absent("The agent, as a preview carries it.")
    environments: list[EnvironmentDefinition] = absent("The environments.")
    step_count: Count = absent("The step records serialized for the trajectory.")
    first_step_id: Positive = absent(
        "The first step's id, 1 unless steps are excluded."
    )
    final_metrics: FinalMetrics = absent("The rollup over the trajectory's steps.")
    tags: list[Text] = absent("Free-form tags.")
    notes: Text = absent("Free-form remarks.")
    modified_fields: ModifiedFields = absent("What was done to the fields.")
    extensions: Extensions = absent(
        "Namespaced trajectory metadata; the bench's slot sits under NAMESPACE."
    )


class Trajectory(TrajectoryProperties):
    """One linear execution path on a trajectory body record, the agent required."""

    agent: AgentMetadata = Field(
        description="The agent harness and model configuration."
    )


class ExtensionPayload(Contract):
    """An out-of-band record of a tool's own, by its namespace."""

    model_config = ConfigDict(extra="forbid")

    namespace: Word = Field(description="A reverse-DNS domain or an RFC 3986 URI.")
    data: JsonObject = Field(description="The payload.")


class SessionRecord(Contract):
    """A session line."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["session"] = Field(description="The record's kind.")
    session_id: Word = Field(description="The session's id.")
    session: Session = Field(description="The session.")


class TrajectoryRecord(Contract):
    """A trajectory line."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["trajectory"] = Field(description="The record's kind.")
    session_id: Word = absent("The session the trajectory belongs to.")
    trajectory_id: Word = Field(
        description="The trajectory's id, unique within the file."
    )
    trajectory: Trajectory = Field(description="The trajectory.")


class PreviewTrajectoryRecord(Contract):
    """A trajectory line as the header's preview carries it, every inner field optional."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["trajectory"] = Field(description="The record's kind.")
    session_id: Word = absent("The session the trajectory belongs to.")
    trajectory_id: Word = Field(description="The trajectory's id.")
    trajectory: TrajectoryProperties = Field(description="The preview.")


class StepRecord(Contract):
    """A step line."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["step"] = Field(description="The record's kind.")
    session_id: Word = absent("The session, matching the trajectory's when present.")
    trajectory_id: Word = Field(description="The trajectory the step belongs to.")
    step: Step = Field(description="The step.")


class ExtensionRecord(Contract):
    """An extension line."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["extension"] = Field(description="The record's kind.")
    session_id: Word = absent("The session it belongs to.")
    trajectory_id: Word = absent("The trajectory it belongs to.")
    extension: ExtensionPayload = Field(description="The payload.")


class DocumentPreview(Contract):
    """The header's preview of the body: session and trajectory lines with every inner field optional."""

    model_config = ConfigDict(extra="forbid")

    sessions: list[SessionRecord] = absent("The sessions previewed.")
    trajectories: list[PreviewTrajectoryRecord] = absent("The trajectories previewed.")


class DocumentMeta(Contract):
    """Line 1 of every document: the wire version, the document type, and a preview."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[SCHEMA_VERSION] = Field(
        description="The wire version, exactly: the one constant a version bump moves."
    )
    document_type: DocumentType = Field(description="events or trajectories.")
    create_time: Timestamp = absent("When the document was written.")
    manifest: DocumentPreview = absent("The header's preview of the body.")
    extensions: Extensions = absent("Namespaced document metadata.")


class MetaRecord(Contract):
    """The header line, as the bench writes it: closed."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["meta"] = Field(description="The record's kind.")
    meta: DocumentMeta = Field(description="The header.")


class ReadDocumentMeta(DocumentMeta):
    """The header as a reader takes it: the spec has a reader ignore a header field it does not know (Universal Reader Requirements, rule 4), so a key outside the contract is dropped here, where the writer's DocumentMeta refuses it."""

    model_config = ConfigDict(extra="ignore")


class ReadMetaRecord(Contract):
    """The header line as a reader takes it, its unknown header fields dropped."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["meta"] = Field(description="The record's kind.")
    meta: ReadDocumentMeta = Field(description="The header, read leniently.")


# Every line of a trajectories document, by its type; an event record belongs to an events document and is refused where a trajectories document is read.
Record = Annotated[
    MetaRecord | SessionRecord | TrajectoryRecord | StepRecord | ExtensionRecord,
    Field(discriminator="type"),
]


class BenchWriter(Contract):
    """The document was written by the survey's adapter from the dataset's own record: the code it ran under, the same id the survey's funnel names."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["bench"] = Field(
        default="bench", description="The bench's own writer."
    )
    code: TreeCode | WheelCode = Field(
        discriminator="kind",
        description="The clone or the distribution the survey ran from, as every run record names it.",
    )


class VerbatimWriter(Contract):
    """The document was converted from a harness's own session by verbatim: the exact version that ran, so a converted document never arrives unversioned."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["verbatim"] = Field(
        default="verbatim", description="verbatim's writer."
    )
    version: VerbatimVersion = Field(
        description="verbatim's exact version as npm names the release, its prerelease part included."
    )


# Who wrote the document, one of two declared forms: never a blank, never None.
Writer = Annotated[BenchWriter | VerbatimWriter, Field(discriminator="kind")]


class TurnLabels(Contract):
    """What the bench knows of a turn beyond its text and calls, which ATIF's step has no field for: the slot it sat in, the benchmark's reading of it, and where its words came from.

    A step's slot, and the slot of the tool result an action's output carries.
    """

    model_config = ConfigDict(extra="forbid")

    role: MessageRole = Field(
        description="The slot the turn sat in, as the source wrote it."
    )
    kind: TurnKind = Field(description="What the turn is to the benchmark.")
    provenance: Provenance = Field(
        description="Where the words came from: recorded or rebuilt."
    )


class ActionSlot(Contract):
    """The bench's slot on an action: a call's arguments where the source gave a bare string in place of an object, which ATIF's arguments field cannot hold, and the labels of the tool-result turn the output carries."""

    model_config = ConfigDict(extra="forbid")

    arguments: Text = absent(
        "The bare command string the source gave as the call's arguments; absent when the arguments are an object or none."
    )
    result: TurnLabels = absent(
        "The labels of the tool-result turn the action's output carries; absent when no turn answered the call."
    )


class RepositoryOpened(Contract):
    """The opener part's provenance under a repository-hosted companion: the commit the opening human turn was rebuilt at."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["repository"] = Field(
        description="The opener part's host kind the turn was rebuilt by."
    )
    commit: Commit = Field(
        description="The companion repository's commit the opening turn was rebuilt from."
    )


class SiblingOpened(Contract):
    """The opener part's provenance under a sibling-hosted companion: the key fields' names the run was matched to its siblings by, and the sibling record's own document in the same store, by its hash.

    A reader of the documents alone follows the opener to the record it came from.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["sibling"] = Field(
        description="The opener part's host kind the turn was rebuilt by."
    )
    key_fields: tuple[NonEmpty, ...] = Field(
        min_length=1,
        description="The declared key fields' names in order, never their values.",
    )
    sibling: Hash = Field(
        description="The sha256 of the sibling record's document in the same store, the file's name; never the record's id or its text."
    )


# The opener part's provenance, by the host kind the turn was rebuilt by.
OpenerRead = Annotated[RepositoryOpened | SiblingOpened, Field(discriminator="kind")]


class FieldRead(Contract):
    """The field part's provenance: the table column the run's field came from and the table's text under the run's key."""

    model_config = ConfigDict(extra="forbid")

    column: NonEmpty = Field(
        description="The table's value column, the field part's declared value name."
    )
    text: NonEmpty = Field(
        description="The table's text under the run's key, the field as the adapter's rule received it."
    )


class CompanionRead(Contract):
    """What the companion gave the run, by the declaration's parts: the opener's provenance, the field's, or both; a run that had neither carries null on the slot instead.

    A reader of the documents alone tells a run opened from a repository, one opened from its
    siblings and one opened by no companion apart, and follows a sibling read to the record's
    document in the same store.
    """

    model_config = ConfigDict(extra="forbid")

    opener: OpenerRead | None = Field(
        description="The opener part's provenance, null for a run whose opening turn no companion part rebuilt."
    )
    field: FieldRead | None = Field(
        description="The field part's provenance, null for a run with no field read from a table."
    )

    @model_validator(mode="after")
    def a_read_at_least(self) -> CompanionRead:
        """A companion read carries an opener read, a field read or both: one with neither is the slot's null, never a record.

        Raises:
            RuleError: neither read, at the opener's slot.
        """

        if self.opener is None and self.field is None:
            raise RuleError(("opener",), ProvenanceReason.NEITHER_READ)

        return self


class TrajectorySlot(Contract):
    """The bench's slot on a trajectory: who wrote the document, and the run's facts as the survey's Run carries them, the messages aside, which the steps hold.

    Every Run field but the messages and the companion path has its field here under the same
    name, so the writer builds the slot from the Run and a Run field added tomorrow is refused by
    this model until it is declared, never dropped. The companion path stays out: the run's own
    path into the companion repository, read by the adapter and written by no record.
    """

    model_config = ConfigDict(extra="forbid")

    writer: Writer = Field(
        description="Who wrote the document: the bench's adapter under its code id, or verbatim at its exact version."
    )
    source: NonEmpty = Field(description="The source's name in the registry.")
    source_id: SourceId = Field(
        description="The run's id in the source, under the id's one rule."
    )
    pillar: Pillar = Field(description="The source's pillar.")
    domain: Domain | None = Field(
        description="The research run's domain, one of the survey's five words, null on a run of another pillar or of a source declaring no domain field."
    )
    session_model: NonEmpty | None = Field(
        description="The model that produced the run, null where the set records none."
    )
    repository: NonEmpty | None = Field(
        description="The repository the run worked in, null for a source without repositories."
    )
    task: NonEmpty = Field(description="The task instance the run attempted.")
    task_kind: NonEmpty = Field(description="What kind of task the run attempted.")
    language: NonEmpty = Field(description="The programming or natural language.")
    verifiable: bool = Field(
        description="True when the set ships tests or reference answers."
    )
    resolved: bool | None = Field(
        description="The source's own verdict under a pass_fail grading, null where it records none."
    )
    score: RunScore | None = Field(
        description="The source's score under a fractional grading, null under the other words."
    )
    ended: bool = Field(description="True when the run ended by its own closing step.")
    end_kind: EndKind = Field(description="The kind of end the adapter declared.")
    dated: RunDate | None = Field(
        description="When the run happened and where the adapter read it, null without a date."
    )
    answer_placement: AnswerPlacement | None = Field(
        description="How a rebuilt closing answer sits against the trace, null without one."
    )
    problems: tuple[Text, ...] = Field(
        description="The adapter's named problems with the row."
    )
    facts: dict[NonEmpty, int] = Field(description="The run's counted facts by name.")
    figures: dict[NonEmpty, Figure] = Field(description="The run's measures by name.")
    companion: CompanionRead | None = Field(
        description="What the companion gave the run, by its parts: the opener's provenance, a repository commit or the sibling record's document, and the field's column and text; null for a run opened and fielded by no companion."
    )


class IndexLine(Contract):
    """One line of the store's index, one per run in the survey's order: what joins a document to the survey's records without listing the folder."""

    model_config = ConfigDict(extra="forbid")

    hash: Hash = Field(
        description="The sha256 of the document's bytes, the file's name."
    )
    raw_session_sha256: SessionId = Field(
        description="The run's raw session hash, the summaries' key."
    )
    source_id: SourceId = Field(
        description="The run's id in the source, under the id's one rule."
    )
    source: NonEmpty = Field(description="The source's name in the registry.")
    pillar: Pillar = Field(description="The source's pillar.")
    position: int = Field(
        ge=1, description="The run's 1-based position in the survey's order."
    )

"""An ATIF v1 trajectory, Harbor's trajectory.json through v1.8, read as the v2.0 records the bench's reader reads, by the spec's own table: an upstream format's reader beside the others under formats/, never a migration of the bench's records.

The table: https://atif.harborframework.com/spec/v2.0/references/v1-migration.md.

Applied at the read boundary of the one source that declares its dataset ships v1,
deepswe-leaderboard's adapter, and nowhere by looking at a document: a v1 document anywhere else
is refused by the reader at its declared version. The day the dataset ships v2, the declaring call
and this module go together.

The guarantee, in one sentence: `forward` never sees the document, since it takes the parsed
V1Trajectory and `what` alone and `parsed` is the module's one function that turns a document into
the model, every v1 model refusing construction while no parse is open, whatever the entry (the
house `validated`, pydantic's own validate in each form, a TypeAdapter, a RootModel, an alias, an
async caller, model_construct); of the model's mapping-typed fields, an extra
(a trajectory's, a step's, a call's, a result's, an observation's, or an open extra's remainder
through `Open.rest`) is carried whole into the round-trip namespace when it holds a key and
omitted when empty, a call's arguments are carried whole, and a part's source is refused as a
media part; none is read by key. So a value of the wrong kind, an empty one included, is refused
by the contract's place and kind before any rule runs, and a field added to a model tomorrow is a
typed attribute or a refusal, never a silent read. packages/bench/tests/test_atif_v1.py pins exactly that
sentence: the two complete parameter lists, and each entry form refused at run time outside the
parse, so no census of call sites is needed.

Every v1 field with a v2 home in the table goes there; what the table sends to the round-trip
namespace goes there, under COMPAT; a field whose rule this forward does not build (an embedded
subagent, a continuation, a copied-context step, a context-management extra, a tool definition, a
subagent reference, a media part) is refused by its spec name, never dropped. A key outside v1's
schema, a writer's own, is refused by the contract by its place alone, since the key is the
file's. A step's timestamp is kept as spelled where it is RFC 3339 with an offset and under
COMPAT otherwise, never re-spelled: the table's normalization to UTC is a re-spelling the bench
does not do.

A v1 observation result with no call behind it becomes the action the table says, typed internal
and named observation, so the reader yields its output as a tool turn and no call; a result
naming a call joins that call's action, several results in order with their boundaries kept under
the round-trip namespace. Every action gets a marker in the step's content, the observations'
included, as the bench's own writer marks them. The observation's own extra and a result's extra
ride the round-trip namespace as observation_extra, the step's and the action's.
"""

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    JsonValue,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    Tag,
    model_validator,
)

from thirdviewbench.contracts.atif import INTERNAL, SCHEMA_VERSION, TRAJECTORIES
from thirdviewbench.contracts.refusal import RefusalError, RuleError, refuse
from thirdviewbench.contracts.root import aware_instant
from thirdviewbench.readers.strict_yaml import validated

# The spec's round-trip namespace for what v2 has no field for, and the keys the table names under it.
COMPAT = "com.harborframework.v1"

# The name the table gives an action the environment produced with no call behind it, typed INTERNAL as the spec types it.
OBSERVATION = "observation"

# A JSON number as v1 types a cost or a budget: an int or a float, never a bool, which the strict kinds keep out.
Number = StrictInt | StrictFloat

# A free-form object as v1 types an extra, a call's arguments or a media source.
Extra = dict[str, JsonValue]

type Document = dict[str, object]

# An extra's promoted fields: each v2 field with the values of the v1 aliases that land in it, read as the model's own attributes; two aliases of one field at once are refused.
type Promoted = tuple[tuple[str, tuple[JsonValue | None, ...]], ...]


class ForwardError(ValueError):
    """A refusal of the forward or its parse: a place in the document and a kind, never a value, which the caller places by its own position."""


class OutsideParseError(RuntimeError):
    """A v1 model built outside `parsed`: a bug in the caller, never a document's refusal, said by the kind alone with no value in the line."""


# Open by `parsed` around its one validation and closed after: the context every v1 model's construction reads, so a model is built inside the parse or refused.
PARSING: ContextVar[bool] = ContextVar("atif_v1_parsing", default=False)

OUTSIDE_PARSE = "a v1 model built outside the one parse"


class Guarded(BaseModel):
    """The construction guard every v1 model inherits: built inside `parsed` or refused, whatever the entry.

    A before-validator over PARSING meets every validating entry, pydantic's own included (a call,
    model_validate in each form, a TypeAdapter, a RootModel, an alias, the class's validator); the
    one way around validation, model_construct, is held to the same context.
    """

    @model_validator(mode="before")
    @classmethod
    def inside_the_one_parse(cls, data: object) -> object:
        """The data untouched when the parse is open, the refusal otherwise.

        Raises:
            OutsideParseError: no parse is open.
        """

        if not PARSING.get():
            raise OutsideParseError(OUTSIDE_PARSE)

        return data

    @classmethod
    def model_construct(
        cls, _fields_set: set[str] | None = None, **values: object
    ) -> Self:
        """Pydantic's construction without validation, held to the open parse like every other entry.

        Raises:
            OutsideParseError: no parse is open.
        """

        if not PARSING.get():
            raise OutsideParseError(OUTSIDE_PARSE)

        return super().model_construct(_fields_set, **values)


class Closed(Guarded):
    """A v1 shape as the spec closes it: a key outside it is refused by its place."""

    model_config = ConfigDict(extra="forbid")


class Open(Guarded):
    """A v1 extra: the keys the migration table promotes declared, every other key kept whole for the round-trip namespace."""

    model_config = ConfigDict(extra="allow")

    @property
    def rest(self) -> Extra:
        """The keys the table does not promote, as given."""

        return {} if self.model_extra is None else dict(self.model_extra)


class V1Part(Closed):
    """A content part of a message or a result: text, or a media part this forward does not carry."""

    type: Literal["text", "image", "audio"] | None = None
    text: StrictStr | None = None
    source: Extra | None = None


class V1Call(Closed):
    """A tool call: its id, its name and its arguments, an object."""

    tool_call_id: StrictStr
    function_name: StrictStr
    arguments: Extra
    extra: Extra | None = None


def content_shape(value: object) -> str | None:
    """The tag of a v1 message's or result content's shape, text for a string and parts for a list, so a refusal inside a part is placed under the branch's tag; None for any other shape, which the union refuses."""

    if isinstance(value, str):
        return "text"
    if isinstance(value, list):
        return "parts"

    return None


# A v1 message or result content: a string or a list of parts, told apart by shape before either is read.
V1Content = Annotated[
    Annotated[StrictStr, Tag("text")] | Annotated[list[V1Part], Tag("parts")],
    Discriminator(content_shape),
]


class V1Result(Closed):
    """An observation result: the call it answers, its content, a subagent reference this forward does not carry."""

    source_call_id: StrictStr | None = None
    content: V1Content | None = None
    subagent_trajectory_ref: list[JsonValue] | None = None
    extra: Extra | None = None


class V1Observation(Closed):
    """A step's observation: its results, and the extra the migration table maps beside a result's."""

    results: list[V1Result]
    extra: Extra | None = None


class V1MetricsExtra(Open):
    """A step's metrics extra, the promoted aliases declared."""

    cache_write_tokens: JsonValue | None = None
    cache_write_input_tokens: JsonValue | None = None
    cache_creation_input_tokens: JsonValue | None = None
    cache_creation_tokens: JsonValue | None = None
    reasoning_tokens: JsonValue | None = None
    reasoning_output_tokens: JsonValue | None = None
    thoughts_tokens: JsonValue | None = None
    thoughts: JsonValue | None = None
    cost_source: JsonValue | None = None


class V1Metrics(Closed):
    """A step's metrics as v1 names them."""

    prompt_tokens: StrictInt | None = None
    completion_tokens: StrictInt | None = None
    cached_tokens: StrictInt | None = None
    cost_usd: Number | None = None
    prompt_token_ids: list[StrictInt] | None = None
    completion_token_ids: list[StrictInt] | None = None
    logprobs: list[Number] | None = None
    extra: V1MetricsExtra | None = None


class V1FinalExtra(Open):
    """The trajectory's final metrics extra, the promoted keys declared."""

    total_cache_write_tokens: JsonValue | None = None
    total_reasoning_tokens: JsonValue | None = None
    total_duration_ms: JsonValue | None = None
    cost_source: JsonValue | None = None


class V1FinalMetrics(Closed):
    """The trajectory's final metrics as v1 names them."""

    total_prompt_tokens: StrictInt | None = None
    total_completion_tokens: StrictInt | None = None
    total_cached_tokens: StrictInt | None = None
    total_cost_usd: Number | None = None
    total_steps: StrictInt | None = None
    extra: V1FinalExtra | None = None


class V1StepExtra(Open):
    """A step's extra: the context-management entry this forward does not carry declared, the rest kept."""

    context_management: JsonValue | None = None


class V1Step(Closed):
    """One v1 step: the message key required and its null allowed, the author one of the three words."""

    step_id: StrictInt
    timestamp: StrictStr | None = None
    source: Literal["system", "user", "agent"]
    model_name: StrictStr | None = None
    reasoning_effort: StrictStr | Number | None = None
    message: V1Content | None
    reasoning_content: StrictStr | None = None
    tool_calls: list[V1Call] | None = None
    observation: V1Observation | None = None
    metrics: V1Metrics | None = None
    is_copied_context: StrictBool | None = None
    llm_call_count: StrictInt | None = None
    extra: V1StepExtra | None = None


class V1AgentExtra(Open):
    """The agent's extra: the instructions and the working directory the table promotes declared, the rest kept."""

    instructions: JsonValue | None = None
    system_instructions: JsonValue | None = None
    cwd: JsonValue | None = None


class V1Agent(Closed):
    """The v1 agent block."""

    name: StrictStr | None = None
    version: StrictStr | None = None
    model_name: StrictStr | None = None
    tool_definitions: list[JsonValue] | None = None
    extra: V1AgentExtra | None = None


class V1Trajectory(Closed):
    """The v1 trajectory, the root of trajectory.json."""

    schema_version: StrictStr | None = None
    session_id: StrictStr | None = None
    trajectory_id: StrictStr | None = None
    agent: V1Agent
    steps: list[V1Step] | None = None
    notes: StrictStr | None = None
    final_metrics: V1FinalMetrics | None = None
    continued_trajectory_ref: StrictStr | None = None
    extra: Extra | None = None
    subagent_trajectories: list[JsonValue] | None = None


@dataclass
class Built:
    """A v2 action under construction: its record, its output parts and its round-trip namespace, folded into one record once every result is in."""

    action_id: str
    action: Document
    output: list[Document] = field(default_factory=list)
    compat: Document = field(default_factory=dict)
    results: list[tuple[int, Extra | None]] = field(default_factory=list)

    def record(self) -> Document:
        """The action's record: the output when there is one, the results' boundaries and the extra under the round-trip namespace."""

        out = dict(self.action)
        if self.output:
            out["output"] = self.output
        compat = dict(self.compat)
        match self.results:
            case [(_, extra)] if extra:
                compat["observation_extra"] = extra
            case [_, _, *_]:
                compat["results"] = [
                    {"parts": count, **({"extra": extra} if extra else {})}
                    for count, extra in self.results
                ]
            case _:
                pass

        return with_extensions(out, compat)


def uncarried(value: object, name: str, what: str) -> None:
    """The field is absent: it is a v1 field whose rule this forward does not build.

    Raises:
        ForwardError: the field is present and not null, by its spec name.
    """

    if value is not None:
        raise ForwardError(f"{what}: {name} is a v1 field this forward does not carry")


def with_extensions(record: Document, compat: Document) -> Document:
    """The record with the round-trip namespace under its extensions when the namespace holds anything."""

    if compat:
        record["extensions"] = {COMPAT: compat}

    return record


def metrics_promoted(extra: V1MetricsExtra) -> Promoted:
    """The step's metrics extra fields the table promotes, by the v2 field each lands in."""

    return (
        (
            "cache_write_tokens",
            (
                extra.cache_write_tokens,
                extra.cache_write_input_tokens,
                extra.cache_creation_input_tokens,
                extra.cache_creation_tokens,
            ),
        ),
        (
            "reasoning_tokens",
            (
                extra.reasoning_tokens,
                extra.reasoning_output_tokens,
                extra.thoughts_tokens,
                extra.thoughts,
            ),
        ),
        ("cost_source", (extra.cost_source,)),
    )


def final_promoted(extra: V1FinalExtra) -> Promoted:
    """The trajectory's final metrics extra fields the table promotes, each its own v2 field."""

    return (
        ("total_cache_write_tokens", (extra.total_cache_write_tokens,)),
        ("total_reasoning_tokens", (extra.total_reasoning_tokens,)),
        ("total_duration_ms", (extra.total_duration_ms,)),
        ("cost_source", (extra.cost_source,)),
    )


def lifted(promoted: Promoted, what: str) -> Document:
    """An extra's promoted fields as their v2 fields: the one alias given of each, none for a field no alias names.

    Raises:
        ForwardError: two aliases of one promoted field at once, by the field's name.
    """

    out: Document = {}
    for target, aliases in promoted:
        match [value for value in aliases if value is not None]:
            case []:
                pass
            case [value]:
                out[target] = value
            case _:
                raise ForwardError(
                    f"{what} extra names {target} twice among its aliases"
                )

    return out


def text_parts(value: str | list[V1Part], what: str) -> list[Document]:
    """A v1 message or result content as v2 text parts: a string one part, a list its text parts in order.

    Raises:
        ForwardError: a part of a type outside text, one carrying a source, or one without text, by the part's position and never its words.
    """

    if isinstance(value, str):
        return [{"type": "text", "text": value}]

    parts = []
    for index, part in enumerate(value, 1):
        place = f"{what} part {index}"
        if part.type is not None and part.type != "text":
            raise ForwardError(f"{place} is of a type outside text")

        if part.source is not None:
            raise ForwardError(f"{place} carries a source on a text part")

        if part.text is None:
            raise ForwardError(f"{place} has no text")

        parts.append({"type": "text", "text": part.text})

    return parts


def renamed_metrics(metrics: V1Metrics, what: str) -> Document:
    """A step's metrics as the v2 record: the fields renamed, the promoted extra keys lifted, the rest under the round-trip namespace."""

    out: Document = {}
    for value, name in (
        (metrics.prompt_tokens, "input_tokens"),
        (metrics.completion_tokens, "output_tokens"),
        (metrics.cached_tokens, "cache_read_tokens"),
        (metrics.cost_usd, "cost_usd"),
        (metrics.prompt_token_ids, "prompt_token_ids"),
        (metrics.completion_token_ids, "completion_token_ids"),
        (metrics.logprobs, "logprobs"),
    ):
        if value is not None:
            out[name] = value
    rest: Extra = {}
    if metrics.extra is not None:
        out |= lifted(metrics_promoted(metrics.extra), what)
        rest = metrics.extra.rest

    return with_extensions(out, {"extra": rest} if rest else {})


def renamed_final(final: V1FinalMetrics, what: str) -> Document:
    """The trajectory's final metrics as the v2 record: the fields renamed, the promoted extra keys lifted, the rest under the round-trip namespace."""

    out: Document = {}
    for value, name in (
        (final.total_prompt_tokens, "total_input_tokens"),
        (final.total_completion_tokens, "total_output_tokens"),
        (final.total_cached_tokens, "total_cache_read_tokens"),
        (final.total_cost_usd, "total_cost_usd"),
        (final.total_steps, "total_steps"),
    ):
        if value is not None:
            out[name] = value
    rest: Extra = {}
    if final.extra is not None:
        out |= lifted(final_promoted(final.extra), what)
        rest = final.extra.rest

    return with_extensions(out, {"extra": rest} if rest else {})


def forwarded_agent(agent: V1Agent, what: str) -> tuple[Document, Document | None]:
    """The v1 agent as v2 agent metadata and, when its extra named a working directory, the one environment.

    Raises:
        ForwardError: a tool definition list, or both instruction aliases at once, by the promoted field's name.
    """

    uncarried(agent.tool_definitions, "tool_definitions", what)
    out: Document = {}
    if agent.name is not None:
        out["name"] = agent.name
    if agent.version is not None:
        out["version"] = agent.version
    if agent.model_name is not None:
        out["model"] = {"name": agent.model_name}

    environment = None
    rest: Extra = {}
    if agent.extra is not None:
        match [
            value
            for value in (agent.extra.instructions, agent.extra.system_instructions)
            if value is not None
        ]:
            case []:
                pass
            case [instructions]:
                out["system_instructions"] = instructions
            case _:
                raise ForwardError(
                    f"{what} extra names system_instructions twice among its aliases"
                )
        if agent.extra.cwd is not None:
            environment = {"cwd": agent.extra.cwd}
        rest = agent.extra.rest

    return with_extensions(out, {"extra": rest} if rest else {}), environment


def forwarded_calls(step: V1Step) -> list[Built]:
    """The step's tool calls as v2 actions under construction, their id, name and arguments kept, a call's extra under the round-trip namespace."""

    calls = [] if step.tool_calls is None else step.tool_calls
    built = []
    for call in calls:
        action: Document = {
            "action_id": call.tool_call_id,
            "name": call.function_name,
            "arguments": call.arguments,
        }
        compat: Document = {"tool_call_extra": call.extra} if call.extra else {}
        built.append(Built(call.tool_call_id, action, compat=compat))

    return built


def forwarded_observation(
    step: V1Step, built: list[Built], step_id: int, what: str
) -> Document:
    """The step's observation joined onto its actions, and the observation's own extra for the step's round-trip namespace.

    A result naming one of the step's tool calls appends its parts to that action's output; a
    result naming none becomes an internal action named observation; a result naming anything
    else, an observation action's own id included, is refused.

    Raises:
        ForwardError: a result names a call the step has none of, or carries a subagent reference.
    """

    if step.observation is None:
        return {}

    # The calls alone answer: the list grows with observation actions below, which no result may name.
    calls = list(built)
    place = f"{what} observation"
    for index, result in enumerate(step.observation.results, 1):
        at = f"{place} result {index}"
        uncarried(result.subagent_trajectory_ref, "subagent_trajectory_ref", at)
        content = "" if result.content is None else result.content
        parts = text_parts(content, f"{at} content")
        if result.source_call_id is None:
            compat: Document = (
                {"observation_extra": result.extra} if result.extra else {}
            )
            action_id = f"{step_id}-obs-{index}"
            observed: Document = {
                "action_id": action_id,
                "type": INTERNAL,
                "name": OBSERVATION,
            }
            built.append(Built(action_id, observed, output=parts, compat=compat))
            continue

        answered = next(
            (one for one in calls if one.action_id == result.source_call_id), None
        )
        if answered is None:
            raise ForwardError(f"{at} names a call the step has none of")

        answered.output.extend(parts)
        answered.results.append((len(parts), result.extra))

    extra = step.observation.extra

    return {"observation_extra": extra} if extra else {}


def timed(step: V1Step, out: Document, compat: Document) -> None:
    """The step's timestamp as its start and end where RFC 3339 with an offset spells it, under the round-trip namespace as spelled otherwise."""

    if step.timestamp is None:
        return

    try:
        aware_instant(step.timestamp)
    except RuleError:
        compat["timestamp"] = step.timestamp
    else:
        out["start_time"] = out["end_time"] = step.timestamp


def modeled(step: V1Step) -> Document:
    """The step's model: its name, and its reasoning effort as the tier word or the numeric budget; empty when the step names none."""

    model: Document = {}
    if step.model_name is not None:
        model["name"] = step.model_name

    if isinstance(step.reasoning_effort, str):
        model["reasoning_effort"] = step.reasoning_effort
    elif step.reasoning_effort is not None:
        model["reasoning_budget"] = step.reasoning_effort

    return model


def spoken(step: V1Step, compat: Document, what: str) -> list[Document]:
    """The step's content before its action markers: the reasoning first, then the message's text parts, a null message noted under the round-trip namespace and a string one too.

    Raises:
        ForwardError: a part outside the shape this forward carries.
    """

    content: list[Document] = []
    if step.reasoning_content is not None:
        content.append(
            {"type": "reasoning", "reasoning": {"text": step.reasoning_content}}
        )

    if step.message is None:
        compat["message_was_null"] = True
        return content

    if isinstance(step.message, str):
        compat["message_was_string"] = True
    content.extend(text_parts(step.message, f"{what} message"))

    return content


def forwarded_step(step: V1Step, position: int, what: str) -> Document:
    """One v1 step as a v2 step: its id and author, its timestamp, its model, its reasoning first in the content, its text, a marker per action, its actions, its metrics renamed, and what has no v2 field under the round-trip namespace.

    Raises:
        ForwardError: an id other than the step's position, a copied-context flag, a context-management extra, or a part under the step outside the shape this forward carries.
    """

    if step.step_id != position:
        raise ForwardError(f"{what} step_id is not its position")

    if step.is_copied_context:
        raise ForwardError(
            f"{what}: is_copied_context is a v1 field this forward does not carry"
        )

    rest: Extra = {}
    if step.extra is not None:
        if step.extra.context_management is not None:
            raise ForwardError(
                f"{what}: extra.context_management is a v1 field this forward does not carry"
            )

        rest = step.extra.rest

    out: Document = {"step_id": position, "source": step.source}
    compat: Document = {"extra": rest} if rest else {}
    timed(step, out, compat)
    model = modeled(step)
    if model:
        out["model"] = model

    content = spoken(step, compat, what)
    built = forwarded_calls(step)
    compat |= forwarded_observation(step, built, position, what)
    content.extend({"type": "action", "action_id": one.action_id} for one in built)
    if content:
        out["content"] = content
    if built:
        out["actions"] = [one.record() for one in built]

    if step.metrics is not None:
        out["metrics"] = renamed_metrics(step.metrics, f"{what} metrics")
    if step.llm_call_count is not None:
        compat["llm_call_count"] = step.llm_call_count

    return with_extensions(out, compat)


def identifiers(
    trajectory: V1Trajectory, what: str, compat: Document
) -> tuple[str, str | None]:
    """The envelope's trajectory id and session id by the table's rules: the trajectory's own, else the session's with the omission noted under the round-trip namespace.

    Raises:
        ForwardError: neither id is given.
    """

    if trajectory.trajectory_id is not None:
        return trajectory.trajectory_id, trajectory.session_id

    if trajectory.session_id is None:
        raise ForwardError(f"{what} names neither session_id nor trajectory_id")

    compat["omitted_trajectory_id"] = True

    return trajectory.session_id, trajectory.session_id


def parsed(document: object, what: str) -> V1Trajectory:
    """The v1 document under its contract: the one parse, at the caller's boundary, and the only way to the model the forward takes, since every v1 model refuses construction while no parse is open.

    Args:
        document: the v1 document as its JSON loaded.
        what: the document's place as the caller counts it, which every refusal names in place of any id.

    Raises:
        ForwardError: the document is outside v1's shapes, every problem by its place and kind as the house renderer writes it, never a value.
    """

    token = PARSING.set(True)
    try:
        return validated(document, V1Trajectory)
    except RefusalError as error:
        refuse(ForwardError(f"{what}: {'; '.join(error.problems())}"))
    finally:
        PARSING.reset(token)


def forward(read: V1Trajectory, what: str) -> list[Document]:
    """The parsed v1 trajectory as the records of a v2 trajectories document: the header, the trajectory record, then one record per step.

    Args:
        read: the v1 document as `parsed` read it; the document itself never enters here.
        what: the document's place as the caller counts it, which every refusal names in place of any id.

    Raises:
        ForwardError: a field this forward does not carry is present, no id is given, or a part is outside the shape this forward carries, each by its place and kind and never a value.
    """

    uncarried(read.continued_trajectory_ref, "continued_trajectory_ref", what)
    uncarried(read.subagent_trajectories, "subagent_trajectories", what)
    compat: Document = {}
    if read.schema_version is not None:
        compat["schema_version"] = read.schema_version
    trajectory_id, session_id = identifiers(read, what, compat)
    if read.extra:
        compat["extra"] = read.extra

    agent, environment = forwarded_agent(read.agent, f"{what} agent")
    listed = [] if read.steps is None else read.steps
    steps = [
        forwarded_step(step, position, f"{what} step {position}")
        for position, step in enumerate(listed, 1)
    ]

    body: Document = {
        "ancestor_trajectory_ids": [],
        "trajectory_depth": 0,
        "agent": agent,
    }
    if environment is not None:
        body["environments"] = [environment]
    body["step_count"] = len(steps)
    if steps:
        body["first_step_id"] = 1
    if read.final_metrics is not None:
        body["final_metrics"] = renamed_final(
            read.final_metrics, f"{what} final_metrics"
        )
    if read.notes is not None:
        body["notes"] = read.notes
    with_extensions(body, compat)

    header: Document = {
        "type": "meta",
        "meta": {"schema_version": SCHEMA_VERSION, "document_type": TRAJECTORIES},
    }
    record: Document = {
        "type": "trajectory",
        "trajectory_id": trajectory_id,
        "trajectory": body,
    }
    if session_id is not None:
        record = {
            "type": "trajectory",
            "session_id": session_id,
            "trajectory_id": trajectory_id,
            "trajectory": body,
        }

    return [
        header,
        record,
        *(
            {"type": "step", "trajectory_id": trajectory_id, "step": step}
            for step in steps
        ),
    ]

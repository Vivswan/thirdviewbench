"""The harness worker's two records: HarnessRequest, one harness cell as the worker is asked for it, and HarnessContext, the request the named harness would send at the next turn as verbatim derives it, provider-neutral, with its origins and its profile.

A request names the cut trajectory as an ATIF file, the harness, the model under test, the turn's
text, the history and the files laid in the harness's workspace and user home before the derive.
It carries no credential, no path of this machine beyond the file it names, and no live flag: the
worker derives the request from verbatim's stored profile and runs no harness binary. The context
keeps verbatim's request record in verbatim's own spelling, the parts, the origins and the params
as its library gives them, so the context hash covers the returned request as rendered, and a
consumer reads the same names verbatim's pages describe.
"""

from typing import Annotated, Literal, Self, get_args

from pydantic import AllowInfNan, ConfigDict, Field, Strict, model_validator

from thirdviewbench.contracts.atif import Positive, VerbatimVersion, absent
from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    JsonObject,
    Reason,
    RuleError,
    Text,
    listed,
)
from thirdviewbench.contracts.root import Count, Hash, ModelId, NonEmpty, WorkerPath

# The four harnesses the bench runs, each taken by a model's family: what a run's mode names beside replay.
Served = Literal["claude-code", "codex", "opencode", "antigravity"]
SERVED: tuple[Served, ...] = get_args(Served)

# The harnesses verbatim serves a derived request for: the four, and example, verbatim's built-in template harness with no binary, which the worker's own tests run on and no run names.
HarnessName = Served | Literal["example"]

# The two roots a placement file is laid under: the workspace the session's cwd stands in, or the user home the harness reads its ~/ paths by.
Home = Literal["workspace", "user"]

# The one history the cells are derived under: one process from the first step, so the session-start pieces, the project file among them, ride with the first step and the turn carries what a running process adds.
History = Literal["continuous"]

# The two sides of a request's conversation, as verbatim spells them; a provider's other roles ride in a message's extras.
Role = Literal["user", "assistant"]

# The key verbatim names an origin's kind under, a Python keyword: the field is from_ with this key as its alias, written and read under the key.
FROM = "from"

# The configuration of a record whose one field is spelled by its alias on both sides: written under the alias, read under the alias or the name.
ALIASED = ConfigDict(extra="forbid", serialize_by_alias=True, validate_by_name=True)


class HarnessReason(Reason):
    """Every reason a harness record is refused for by a rule of its contract beyond its fields' shapes, each one fixed sentence."""

    BOTH_ARGUMENT_FORMS = "carries arguments and arguments_text both, one is wanted"
    NO_ARGUMENT_FORM = "carries neither arguments nor arguments_text"


listed(HarnessReason)


# One segment of a placement path: anything but a slash, never empty and never `..`, spelled as the alternatives a regex without lookahead can say, so the emitted schema carries the rule and the worker refuses a climbing path before it lays anything.
PATH_SEGMENT = r"(?:[^./][^/]*|\.[^./][^/]*|\.\.[^/]+|\.)"

# A placement file's path under its home, as the harness would find it: relative, segments joined by a slash, none climbing out.
PLACED_PATH = rf"^{PATH_SEGMENT}(?:/{PATH_SEGMENT})*$"
PlacedPath = Annotated[str, Field(pattern=PLACED_PATH), TEXT_RULE]

# A sampling figure as a provider's body carries it, a finite number.
Figure = Annotated[float, Strict(), AllowInfNan(False)]


class PlacementFile(Contract):
    """One file laid before the derive: the root it goes under, its path there and its text."""

    model_config = ConfigDict(extra="forbid")

    home: Home = Field(description="The root the file goes under.")
    path: PlacedPath = Field(description="The file's path under that root.")
    content: Text = Field(description="The file's text, written as UTF-8.")


class AbsentPath(Contract):
    """One path a served harness reads under the workspace or the user home that this request lays nothing at; the worker reads it before the derive and refuses if anything sits there, so a context depends on no file this run did not lay."""

    model_config = ConfigDict(extra="forbid")

    home: Home = Field(description="The root the path is under.")
    path: PlacedPath = Field(
        description="The path under that root, a file or a folder the harness reads, which nothing may hold."
    )


class HarnessRequest(Contract):
    """One harness cell as the worker is asked for it: the cut trajectory, the harness, the model under test, the turn, the history, the files to lay and the paths it lays nothing at, which no file or folder may hold."""

    model_config = ConfigDict(extra="forbid")

    atif: WorkerPath = Field(
        description="The cut trajectory as an ATIF v2.0 trajectories document, by its absolute path."
    )
    harness: HarnessName = Field(
        description="The harness whose request is derived, at the version verbatim verifies."
    )
    model: ModelId = Field(
        description="The model string under test, as the harness spells it; for opencode with its provider before a slash."
    )
    turn: NonEmpty = Field(description="The turn's text, the cell's query.")
    history: History = Field(
        description="How the harness met the steps before the turn: continuous, one process from the first step."
    )
    files: list[PlacementFile] = Field(
        description="The files laid before the derive, the placement's among them; empty for a baseline."
    )
    absent: list[AbsentPath] = Field(
        description="Every path any served harness reads under the workspace or the user home that this request lays nothing at, each refused before the derive when a file or a folder sits there, so no leftover or foreign file reaches a context."
    )


class StepOrigin(Contract):
    """A message rendered from one whole step of the trajectory."""

    model_config = ALIASED

    from_: Literal["step"] = Field(alias=FROM, description="The origin's kind.")
    step: Positive = Field(description="The step's id in the trajectory.")


class PartOrigin(Contract):
    """A part rendered from one content part of a step, where its message's origin does not cover it."""

    model_config = ALIASED

    from_: Literal["part"] = Field(alias=FROM, description="The origin's kind.")
    step: Positive = Field(description="The step's id in the trajectory.")
    part: Count = Field(
        description="The part's index in the step's content, from zero."
    )


class ActionOrigin(Contract):
    """A message that is exactly one call, or one call's result, rendered from that action."""

    model_config = ALIASED

    from_: Literal["action"] = Field(alias=FROM, description="The origin's kind.")
    step: Positive = Field(description="The step's id in the trajectory.")
    action: NonEmpty = Field(description="The action's id on that step.")


class TurnOrigin(Contract):
    """The turn the request asks for: the user's text."""

    model_config = ALIASED

    from_: Literal["turn"] = Field(alias=FROM, description="The origin's kind.")


class InjectedOrigin(Contract):
    """A block or a part the harness puts in beside the trajectory's own: a reminder, the system turn, by the kind the plug-in names."""

    model_config = ALIASED

    from_: Literal["injected"] = Field(alias=FROM, description="The origin's kind.")
    kind: NonEmpty = Field(description="The injected block's kind, the plug-in's word.")


class PromptOrigin(Contract):
    """A system block rendered from the profile's prompt."""

    model_config = ALIASED

    from_: Literal["prompt"] = Field(alias=FROM, description="The origin's kind.")


# What a message or a part was rendered from, told apart by the key verbatim names it under.
Origin = Annotated[
    StepOrigin | PartOrigin | ActionOrigin | TurnOrigin | InjectedOrigin,
    Field(discriminator="from_"),
]

# What a system block was rendered from.
SystemOrigin = Annotated[PromptOrigin | InjectedOrigin, Field(discriminator="from_")]


class NamedSpan(Contract):
    """A span of a text the derive stamped afresh, its clock, with the kind of token in it: no dialect renders it, a comparison against a live request owns a difference inside it alone."""

    model_config = ConfigDict(extra="forbid")

    start: Count = Field(description="The span's first character, inclusive.")
    end: Count = Field(description="The span's end, exclusive.")
    kind: NonEmpty = Field(description="The kind of token that varies in it.")


class TextPart(Contract):
    """A text block of a message or a result."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["text"] = Field(description="The part's kind.")
    text: Text = Field(description="The text.")
    origin: Origin = absent(
        "What the part was rendered from, where its message's origin does not cover it."
    )
    stamps: list[NamedSpan] = absent("The spans the derive stamped afresh.")
    extras: JsonObject = absent(
        "The provider's keys the neutral form has no field for."
    )


class Base64Image(Contract):
    """An image's bytes inline."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["base64"] = Field(description="Where the bytes are.")
    media_type: NonEmpty = Field(description="The image's media type.")
    data: Text = Field(description="The bytes as base64.")


class UrlImage(Contract):
    """An image by its URL."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["url"] = Field(description="Where the bytes are.")
    url: NonEmpty = Field(description="The image's URL.")


# Where an image's bytes are, told apart by kind.
ImageSource = Annotated[Base64Image | UrlImage, Field(discriminator="kind")]


class ImagePart(Contract):
    """An image in a message or a result."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["image"] = Field(description="The part's kind.")
    source: ImageSource = Field(description="Where the image's bytes are.")
    origin: Origin = absent(
        "What the part was rendered from, where its message's origin does not cover it."
    )
    extras: JsonObject = absent(
        "The provider's keys the neutral form has no field for."
    )


class OpaquePart(Contract):
    """A provider object the neutral vocabulary has no kind for, carried whole in its position."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["opaque"] = Field(description="The part's kind.")
    body: JsonObject = Field(description="The provider's object as given.")
    slot: Text = absent(
        "The wire key of the list the part sat in, where the message has more than one; absent for the content."
    )
    origin: Origin = absent(
        "What the part was rendered from, where its message's origin does not cover it."
    )


# A part a tool's result holds: a text, an image or an opaque object.
ResultPart = Annotated[TextPart | ImagePart | OpaquePart, Field(discriminator="type")]


class ToolCallPart(Contract):
    """The model's call of a tool: its id, its tool's name and its arguments, the object the text encodes or that text itself, one of the two."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["tool_call"] = Field(description="The part's kind.")
    id: NonEmpty = Field(description="The call's id, which its result answers.")
    name: NonEmpty = Field(description="The tool's name.")
    arguments: JsonObject = absent(
        "The arguments as the object the model's text encodes."
    )
    arguments_text: Text = absent(
        "The arguments as the model wrote them, where the text encodes no object or the tool takes text."
    )
    origin: Origin = absent(
        "What the part was rendered from, where its message's origin does not cover it."
    )
    extras: JsonObject = absent(
        "The provider's keys the neutral form has no field for."
    )

    @model_validator(mode="after")
    def one_argument_form(self) -> Self:
        """The arguments come in one form, the object or the text, never both and never neither.

        Raises:
            RuleError: both forms, or neither, at the arguments' place.
        """

        if self.arguments is not None and self.arguments_text is not None:
            raise RuleError(("arguments",), HarnessReason.BOTH_ARGUMENT_FORMS)

        if self.arguments is None and self.arguments_text is None:
            raise RuleError(("arguments",), HarnessReason.NO_ARGUMENT_FORM)

        return self


class ToolResultPart(Contract):
    """The result handed back for one tool call."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["tool_result"] = Field(description="The part's kind.")
    call_id: NonEmpty = Field(description="The call answered, by its id.")
    parts: list[ResultPart] = absent(
        "The result's content; absent where the provider's result carried none."
    )
    is_error: bool = absent("True when the tool errored.")
    origin: Origin = absent(
        "What the part was rendered from, where its message's origin does not cover it."
    )
    extras: JsonObject = absent(
        "The provider's keys the neutral form has no field for."
    )


class ReasoningPart(Contract):
    """The model's reasoning, with the provider's signature over it where it gave one."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["reasoning"] = Field(description="The part's kind.")
    text: Text = Field(description="The reasoning's text.")
    signature: Text = absent("The provider's signature over the reasoning.")
    origin: Origin = absent(
        "What the part was rendered from, where its message's origin does not cover it."
    )
    extras: JsonObject = absent(
        "The provider's keys the neutral form has no field for."
    )


# A part of a message, told apart by type.
Part = Annotated[
    TextPart | ToolCallPart | ToolResultPart | ImagePart | ReasoningPart | OpaquePart,
    Field(discriminator="type"),
]


class HarnessMessage(Contract):
    """One message of the request: its side, its parts and what it was rendered from."""

    model_config = ConfigDict(extra="forbid")

    role: Role = Field(description="The message's side.")
    parts: list[Part] = Field(description="The message's parts, in order.")
    origin: Origin = Field(description="What the message was rendered from.")
    extras: JsonObject = absent(
        "The provider's keys the neutral form has no field for."
    )


class SystemBlock(Contract):
    """One block of the system prompt."""

    model_config = ConfigDict(extra="forbid")

    text: Text = Field(description="The block's text.")
    origin: SystemOrigin = Field(description="What the block was rendered from.")
    extras: JsonObject = absent(
        "The provider's keys the neutral form has no field for."
    )


class FunctionTool(Contract):
    """A tool the harness defines, with its JSON Schema parameters."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["function"] = Field(description="The tool's kind.")
    name: NonEmpty = Field(description="The tool's name.")
    description: Text = absent("The tool's description.")
    parameters: JsonObject = absent("The arguments' JSON Schema.")
    extras: JsonObject = absent(
        "The provider's keys the neutral form has no field for."
    )


class OpaqueTool(Contract):
    """A provider-hosted tool the neutral form cannot name, carried whole in its position."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["opaque"] = Field(description="The tool's kind.")
    body: JsonObject = Field(description="The provider's object as given.")


# A tool of the request's list, told apart by type.
Tool = Annotated[FunctionTool | OpaqueTool, Field(discriminator="type")]


class ReasoningParams(Contract):
    """The reasoning setting in the provider's own unit: an effort level, or a token budget."""

    model_config = ConfigDict(extra="forbid")

    effort: Text = absent("The effort level.")
    budget_tokens: Count = absent("The thinking budget in tokens.")
    extras: JsonObject = absent(
        "The provider's keys the neutral form has no field for."
    )


class Params(Contract):
    """The sampling and transport settings the dialects share; any other provider key rides in extras."""

    model_config = ConfigDict(extra="forbid")

    max_tokens: Count = absent("The cap on the reply's tokens.")
    temperature: Figure = absent("The temperature, which the OpenAI dialects take.")
    stream: bool = absent("Whether the request asks for server-sent events.")
    reasoning: ReasoningParams = absent("The reasoning setting.")
    extras: JsonObject = absent(
        "The provider's keys the neutral form has no field for."
    )


class HarnessId(Contract):
    """The harness the request was derived for, at the version verbatim served."""

    model_config = ConfigDict(extra="forbid")

    name: HarnessName = Field(description="The harness.")
    version: NonEmpty = Field(
        description="The harness's version, the one verbatim verifies."
    )


class ProfileRead(Contract):
    """The stored profile the request was derived from: its hash and whether verbatim holds it exact under the history."""

    model_config = ConfigDict(extra="forbid")

    sha256: Hash = Field(
        description="sha256 over the profile record's JSON as verbatim stores it, so two contexts under one profile name one hash."
    )
    exact: bool = Field(
        description="True when the profile has no open row under the history derived, the one case verbatim serves."
    )


class DroppedField(Contract):
    """A field of the trajectory the harness's store could not carry, dropped by the write and listed."""

    model_config = ConfigDict(extra="forbid")

    path: NonEmpty = Field(
        description="The field's path from the root trajectory down."
    )
    why: NonEmpty = Field(description="The store's reason, verbatim's words.")
    reads_back_as: Text = absent(
        "What the field would read back as where the store spells it otherwise."
    )


class HarnessContext(Contract):
    """What verbatim gives for one harness cell: the request the harness would send at the turn, provider-neutral, with its origins, the profile it came from, the map of its blocks and what the write dropped."""

    model_config = ConfigDict(extra="forbid")

    harness: HarnessId = Field(description="The harness and its version.")
    verbatim: VerbatimVersion = Field(
        description="verbatim's exact version as npm names the release that derived the request."
    )
    profile: ProfileRead = Field(description="The stored profile the derive read.")
    system: list[SystemBlock] = Field(
        description="The system prompt's blocks, in order; empty where the harness sends none."
    )
    tools: list[Tool] = Field(
        description="The tool list as the harness sends it, the trajectory's declared tools among them."
    )
    messages: Annotated[list[HarnessMessage], Field(min_length=1)] = Field(
        description="The messages in order, the turn last."
    )
    params: Params = Field(description="The sampling and transport settings.")
    map_lines: list[NonEmpty] = Field(
        description="verbatim's map of the request: one line per system block, per message and per part with a place of its own, naming the step, action, turn or injected kind each came from."
    )
    dropped: list[DroppedField] = Field(
        description="The fields the write dropped as the store could not carry them; empty when none."
    )

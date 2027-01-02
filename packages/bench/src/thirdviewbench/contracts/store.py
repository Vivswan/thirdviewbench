"""The typed tier store: tier.yaml's record, the rows of the four Parquet files under sources/<source>/, their names, and what the store's schema reads off a field beyond its Python type.

A tier on disk is store/data/<tier>/tier.yaml, the tier's record, and per
source sessions.parquet, continuations.parquet, tasks.parquet and embeddings.parquet, one
row per record of this module. The rows' Arrow schema is derived from these models by
thirdviewbench.data.store, never declared twice, so a field added here reaches its file with no
change there. The store's Message is the lean form the build writes, the survey's kind kept and its
provenance left behind; the survey's Message, which the readers produce, converts into it through
lean_message and back through survey_message, and a session's id stands over either form: id_bytes
reads the lean messages back into the survey's three id fields and writes them with the survey's own
serializer, so the bytes are session_bytes' byte for byte, and a row's session_sha256 is the digest
of those bytes whole.
"""

import hashlib
from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Literal, Self, get_args

from pydantic import (
    AllowInfNan,
    ConfigDict,
    Field,
    Strict,
    StrictBool,
    TypeAdapter,
    ValidationError,
    create_model,
    model_validator,
)
from pydantic.functional_validators import AfterValidator

from thirdviewbench.contracts.refusal import (
    Contract,
    Reason,
    RuleError,
    Text,
    listed,
    refuse,
)
from thirdviewbench.contracts.root import (
    SAFE_COUNT,
    ContinuationSpec,
    Cosine,
    Count,
    Domain,
    Drafting,
    Embedder,
    GroupedId,
    Hash,
    Input,
    ModelId,
    NonEmpty,
    QueryKind,
    Reasoning,
    Score,
    Selection,
    SessionId,
    SourceId,
    SourceName,
    Split,
    Style,
    TierReason,
    Truncation,
)
from thirdviewbench.contracts.sessions import TokenizerName
from thirdviewbench.contracts.survey.run import (
    DERIVED_KIND,
    Arguments,
    MessageRole,
    TruncatedText,
    TurnKind,
)
from thirdviewbench.contracts.survey.run import Message as SurveyMessage
from thirdviewbench.readers.json_text import JSONDecodeError, JSONTextError, json_value

# tier.yaml at the tier's root, the sources folder beside it, and the six files under sources/<source>/, its two documents
# and four tables: the one place these names are spelled.
TIER_FILE = "tier.yaml"
SOURCES_FOLDER = "sources"
SOURCE_YAML = "source.yaml"
LICENSE_MD = "LICENSE.md"
SESSIONS_FILE = "sessions.parquet"
CONTINUATIONS_FILE = "continuations.parquet"
TASKS_FILE = "tasks.parquet"
EMBEDDINGS_FILE = "embeddings.parquet"

# Who wrote a query or a fact: the dataset itself, a person, or a model, which alone carries a model record.
AuthorKind = Literal["dataset", "human", "model"]

# A count from one: a cut's dropped tokens, a checkpoint's turn and token marks.
Positive = Annotated[int, Field(strict=True, ge=1, le=SAFE_COUNT)]

# The largest finite value IEEE 754's binary32 holds, (2 - 2**-23) * 2**127: a coordinate past it would be written as an infinity.
FLOAT32_MAX = (2 - 2**-23) * 2.0**127

# The fields of the survey's message the session id covers: every field but the kind and the provenance, which session_bytes leaves out.
ID_FIELDS = ("role", "text", "tool_calls")

# The survey's tool call arguments as one reader and one writer, the survey Message's own field schema: a tool call's arguments_json is this adapter's dump of the value, and the depth it admits is the survey's JSON_DEPTH.
ARGUMENTS = TypeAdapter(Arguments)


class Storage(StrEnum):
    """What the store's schema walk reads off a field beyond its Python type, in the field's Annotated metadata: today the one mark, a float kept in single precision."""

    FLOAT32 = "float32"


# A coordinate of an embedding: a finite float within float32's range, a text or a bool never read as one, kept as float32 in the file.
Float32 = Annotated[
    float,
    Strict(),
    AllowInfNan(False),
    Field(ge=-FLOAT32_MAX, le=FLOAT32_MAX),
    Storage.FLOAT32,
]


class StoreReason(Reason):
    """Every reason a store record is refused for by a rule of its contract beyond its fields' shapes, each one fixed sentence."""

    ARGUMENTS_NOT_JSON = "is not the one JSON spelling of an object or a string"
    KIND_AGAINST_ROLE = "is no kind of the message's role"
    CUT_OUTSIDE_RESULT = "is cut on a turn that is no tool result"
    CALLS_ON_RESULT = "carries a tool call on a tool result"
    HASH_NOT_THE_CONTENT = "is not the sha256 of the messages' id bytes"
    TURNS_NOT_THE_MESSAGES = "is not the messages' count"
    HUMAN_TURNS_NOT_THE_MESSAGES = "is not the count of human turns among the messages"
    CUTS_NOT_THE_MESSAGES = "is not the count of cut outputs among the messages"
    DROPPED_NOT_THE_CUTS = "is not the sum of the cuts' dropped tokens"
    MODEL_RECORD_MISSING = "is model with no model record beside it"
    MODEL_RECORD_ON_OTHER = "carries a model record under a kind that is no model"
    SCORER_AGAIN = "names a scorer again"
    CHECKPOINT_NOT_LATER = (
        "does not pass the checkpoint before it in both up_to_turn and up_to_tokens"
    )


listed(StoreReason)


def canonical_json(text: str) -> str:
    """The text once it is the one JSON spelling of an object or a string, as the survey's record serializes a tool call's arguments; refused by kind otherwise, the value in no line.

    The value is held by the survey's own arguments schema, so the depth admitted here is the
    depth the survey admits, JSON_DEPTH, and every admitted value serializes in id_bytes.

    Raises:
        RuleError: no JSON under the loader's bounds, a value the survey's arguments do not admit, a deeper nesting among them, or another spelling of the value, a space or a repeated key among them.
    """

    try:
        value = json_value(text)
    except JSONTextError, JSONDecodeError:
        refuse(RuleError((), StoreReason.ARGUMENTS_NOT_JSON))

    try:
        arguments = ARGUMENTS.validate_python(value)
    except ValidationError:
        refuse(RuleError((), StoreReason.ARGUMENTS_NOT_JSON))

    if ARGUMENTS.dump_json(arguments) != text.encode("utf-8"):
        raise RuleError((), StoreReason.ARGUMENTS_NOT_JSON)

    return text


# A tool call's arguments as one JSON text in the survey record's own spelling, so the session id reads the same value back.
ArgumentsJson = Annotated[Text, AfterValidator(canonical_json)]


class ToolCall(Contract):
    """One tool call as the agent made it: the tool's name and its arguments as one JSON text, the object or the bare command string the source gave, spelled as the survey's record serializes it with the key order kept."""

    model_config = ConfigDict(extra="forbid")

    name: NonEmpty = Field(description="The tool's name, never blank.")
    arguments_json: ArgumentsJson | None = Field(
        description="The arguments' JSON text, an object or a string in the survey record's one spelling, so the session id stands; None where the reader carried the name alone."
    )


class Cut(Contract):
    """What a tool output the build cut keeps past its head: the tail, and the tokens dropped between the head, which is the message's text, and the tail."""

    model_config = ConfigDict(extra="forbid")

    tail: Text = Field(
        description="The output's last tail tokens as text, cut back to whole characters."
    )
    dropped_tokens: Positive = Field(
        description="The tokens between the head and the tail, at least one: a cut that dropped nothing is no cut."
    )


class Message(Contract):
    """One message of a stored session, the lean form the build writes: its role, its kind as the format reader marked it, its text, the cut where the build cut a tool output, and its tool calls.

    The survey's provenance stays the survey's; the session id never covered the kind or the
    provenance.
    """

    model_config = ConfigDict(extra="forbid")

    role: MessageRole = Field(
        description="The slot the message sits in, as the source wrote it: what a replay sends it back under."
    )
    kind: TurnKind = Field(
        description="What the message is to the benchmark, as the format reader marked it: the role's own kind, or a tool result under the user role, where a harness returns results as the user."
    )
    text: Text = Field(
        description="The message's text, empty when it carried none; the output's head where cut is present."
    )
    cut: Cut | None = Field(
        description="The tail and the dropped count of a tool output the build cut, None for a text stored whole."
    )
    tool_calls: Annotated[list[ToolCall], Strict()] = Field(
        description="Each tool call the message made, its name and its arguments, in order; empty for none."
    )

    @model_validator(mode="after")
    def kind_fits_role(self) -> Self:
        """The kind is the role's own, or a tool result under the user role, the one reading a format can mark beyond the slot: the survey's rule, held again where the row is read.

        Raises:
            RuleError: a kind that is neither.
        """

        if self.kind == DERIVED_KIND[self.role]:
            return self

        if self.role == "user" and self.kind == "tool_result":
            return self

        raise RuleError(("kind",), StoreReason.KIND_AGAINST_ROLE)

    @model_validator(mode="after")
    def cut_on_a_result_alone(self) -> Self:
        """A cut is a tool output's: a human, an assistant or a system turn in the cut form is no state a writer may store.

        Raises:
            RuleError: a cut on a turn that is no tool result.
        """

        if self.cut is not None and self.kind != "tool_result":
            raise RuleError(("cut",), StoreReason.CUT_OUTSIDE_RESULT)

        return self

    @model_validator(mode="after")
    def no_call_on_a_result(self) -> Self:
        """A tool result carries a tool's output and never a call.

        Raises:
            RuleError: a tool call on a tool result.
        """

        if self.tool_calls and self.kind == "tool_result":
            raise RuleError(("tool_calls",), StoreReason.CALLS_ON_RESULT)

        return self


# The survey's message without its kind and provenance, derived from the survey's own declaration, so one serializer writes a session's id bytes for either form.
IdLine = create_model(
    "IdLine",
    __base__=Contract,
    __module__=__name__,
    __config__=ConfigDict(extra="forbid"),
    __doc__="One line of a session's id bytes as the survey's Message holds it: the role, the text whole or in the cut's structured form, and the tool calls with their arguments decoded, under the survey's own types.",
    **{
        name: (field.annotation, field)
        for name, field in SurveyMessage.model_fields.items()
        if name in ID_FIELDS
    },
)


def id_fields(message: Message) -> dict[str, object]:
    """The lean message's role, text and tool calls in the survey's forms: a cut output as the structured text, each call's arguments decoded from their one spelling."""

    text: object = message.text
    if message.cut is not None:
        text = {
            "kind": "truncated",
            "head": message.text,
            "tail": message.cut.tail,
            "dropped_tokens": message.cut.dropped_tokens,
        }

    calls = [
        {
            "name": call.name,
            "arguments": None
            if call.arguments_json is None
            else json_value(call.arguments_json),
        }
        for call in message.tool_calls
    ]

    return {"role": message.role, "text": text, "tool_calls": calls}


def id_line(message: Message) -> bytes:
    """One line of a session's id bytes: the lean message read back into the survey's id fields and written by the survey's own serializer, which admits the depth the survey admits, so the bytes are session_bytes' for the same message."""

    line = IdLine(**id_fields(message))

    return line.model_dump_json().encode("utf-8") + b"\n"


def id_bytes(messages: Sequence[Message]) -> bytes:
    """The bytes a session's id hashes: one JSON line per message, in order, the same bytes session_bytes writes for the survey's form, so an id stands whichever form the messages are in."""

    return b"".join(id_line(message) for message in messages)


def lean_message(message: SurveyMessage) -> Message:
    """The survey's message in the store's lean form: a cut output's head as the text with its tail and dropped count beside it, each tool call's arguments as one JSON text, the kind kept and the provenance left behind."""

    text = message.text
    cut = None
    if isinstance(text, TruncatedText):
        cut = Cut(tail=text.tail, dropped_tokens=text.dropped_tokens)
        text = text.head

    return Message(
        role=message.role,
        kind=message.kind,
        text=text,
        cut=cut,
        tool_calls=[
            ToolCall(
                name=call.name,
                arguments_json=None
                if call.arguments is None
                else ARGUMENTS.dump_json(call.arguments).decode("utf-8"),
            )
            for call in message.tool_calls
        ],
    )


def survey_message(message: Message) -> SurveyMessage:
    """The lean message as the survey's, lean_message's inverse but for the provenance: the cut back in the survey's structured text, the arguments decoded, the kind as stored.

    The provenance is recorded, the one word the store keeps no other of, so a rebuilt turn reads
    back as recorded.
    """

    return SurveyMessage.model_validate(
        {**id_fields(message), "kind": message.kind, "provenance": "recorded"}
    )


class TierFile(Contract):
    """tier.yaml at the tier's root, the tier's own record: what its sessions were written under, what its queries and facts were drafted under, and what a run selects by, each by reference, so no session is copied.

    One file per tier. Root build writes it with the first input and takes each later fact from
    the first input that says it; root continue pins the continuation spec into it, and root
    embed writes the embedding rows it is later held to; the HF commit that publishes the tier
    pins the tables' bytes.
    """

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(
        strict=True,
        description="The seed a run slices and stacks the sessions under.",
    )
    tokenizer: TokenizerName = Field(
        description="The tokenizer the tier's token counts are measured with, one the counter knows."
    )
    tool_output_truncation: Truncation = Field(
        description="The tool-output truncation every session of the tier was written under, its sizes in the tokenizer's tokens."
    )
    drafted_truncation: Truncation = Field(
        description=(
            "The tool-output truncation the tier's queries and facts were drafted under, within the stored cut "
            "on every side: the view a run recuts the stored sessions to unless its flags name a tighter one, so a "
            "tested model sees what the drafter saw."
        )
    )

    @model_validator(mode="after")
    def drafted_within_stored(self) -> Self:
        """The drafted cut lies within the stored cut on every side, so a run's recut of the stored form to it restores nothing.

        Raises:
            RuleError: the drafted cut keeps more than the stored cut on a side.
        """

        if not self.drafted_truncation.within(self.tool_output_truncation):
            raise RuleError(("drafted_truncation",), TierReason.DRAFTED_ROOMIER)

        return self

    calibration_sha256: Hash | None = Field(
        description=(
            "The calibration folder's hash, lowercase hex: sha256 over its files in sorted relative-path order, "
            "each as its POSIX path, a NUL, its byte length in decimal, a NUL, then its bytes. None when the tier has none."
        )
    )
    embedder: Embedder | None = Field(
        description="The embedding model the tier's near-duplicate check ran under, its endpoint group and its id, the two the rows carry as NAME:model; None when the tier has no embeddings."
    )
    near_duplicate: Cosine | None = Field(
        description="The cosine above which two sessions were refused as near duplicates under the embedder, None with it."
    )
    drafting: Drafting | None = Field(
        default=None,
        exclude_if=lambda drafting: drafting is None,
        description="How the tier's model-drafted queries and facts were drafted, once: the drafters on their endpoint groups, the scorers, the embedder and the cutoffs; left out of a tier drafted by hand.",
    )
    continuations: ContinuationSpec | None = Field(
        default=None,
        exclude_if=lambda continuations: continuations is None,
        description="How the tier's continuations were written: per style the compaction prompt's product, version and sha256, and the reviewer prompt's sha256; None, and left out, for a tier with none yet.",
    )
    queues_sha256: Hash | None = Field(
        default=None,
        exclude_if=lambda queues: queues is None,
        description=(
            "The sha256 of the queues artifact the records were drafted from, lowercase hex, which the writer "
            "puts here from the first input that says it, and the selection names again once a queue chose the "
            "trajectories; None, and left out, for a tier drafted from no artifact."
        ),
    )
    splits: dict[Split, Annotated[list[SessionId], Strict(), Field(min_length=1)]] = (
        Field(
            default_factory=dict,
            exclude_if=lambda splits: not splits,
            # Ajv lets a key outside an enum through unless the names are closed too.
            json_schema_extra={"propertyNames": {"enum": list(get_args(Split))}},
            description=(
                "Per split name, dev or test, the trajectories a run selects by that name in place of a "
                "count, each by its own session's id, one at least and none twice; left out when the "
                "tier defines no split."
            ),
        )
    )
    selection: Selection | None = Field(
        default=None,
        exclude_if=lambda selection: selection is None,
        description="How the trajectories were chosen from the shortlist: the ordering, the cap, each pillar's split and the queues artifact; None, and left out, when no queue chose them, as for a tier drafted by hand.",
    )

    @model_validator(mode="after")
    def splits_name_sessions_once(self) -> Self:
        """Every session of a split is named once, and in one split alone.

        Raises:
            RuleError: a session named again in its split, or one another split names, each by its place.
        """

        elsewhere: set[str] = set()
        for name, ids in self.splits.items():
            for index, id in enumerate(ids):
                if id in elsewhere:
                    raise RuleError(("splits", name, index), TierReason.SPLIT_SHARED)

            if len(set(ids)) != len(ids):
                raise RuleError(("splits", name), TierReason.SPLIT_AGAIN)

            elsewhere.update(ids)

        return self

    @model_validator(mode="after")
    def embedder_with_its_cosine(self) -> Self:
        """The embedder and the cosine come together, or neither comes.

        Raises:
            RuleError: one of the two is None and the other not.
        """

        if (self.embedder is None) != (self.near_duplicate is None):
            raise RuleError(("embedder",), TierReason.EMBEDDER_ALONE)

        return self

    @model_validator(mode="after")
    def one_queues_artifact(self) -> Self:
        """The queues fact and the selection's digest name one artifact when both are present; either may be absent, a tier before its selection or one drafted from no artifact.

        The fact comes from the first input that says it and the selection from the step that
        chose the trajectories, each from its own input, so the file holds them to one artifact
        itself, for the writer and every reader alike.

        Raises:
            RuleError: the two digests apart, at the selection's queues.
        """

        if (
            self.queues_sha256 is not None
            and self.selection is not None
            and self.selection.queues != self.queues_sha256
        ):
            raise RuleError(("selection", "queues"), TierReason.QUEUES_APART)

        return self


class SessionRow(Contract):
    """One row of sources/<source>/sessions.parquet: a stored session whole, its identity, the survey's facts of it, the counts its messages determine, and the messages in the lean form."""

    model_config = ConfigDict(extra="forbid")

    source: SourceName = Field(description="The source's folder name.")
    session_sha256: SessionId = Field(
        description="The session's id, the sha256 over the messages' id bytes: the row's identity is its content's and no other."
    )
    source_id: SourceId = Field(
        description="The session's id where the source publishes it, under the id's one rule."
    )
    raw_session_sha256: SessionId | None = Field(
        description="The survey's id of the run this session was picked as, the sha256 over the survey's messages before the build's cut, the identity a queue joins a pick by; None for a session built from no pick."
    )
    repo_sha256: Hash | None = Field(
        description="The sha256 of the repository's name as the pick's summary holds it, never the name; None for a session built from no pick, or picked from a run with no repository."
    )
    session_model: NonEmpty | None = Field(
        description="The session model that ran the session, present under an agentic source and None under a chat one."
    )
    domain: Domain | None = Field(
        description="The field of a research session's question, one of the five closed words; None on a session of another pillar."
    )
    task_kind: NonEmpty = Field(
        description="What kind of task the session attempted, as the survey's run carries it."
    )
    language: NonEmpty = Field(
        description="The programming language of the repository, or the natural language of a chat, as the survey's run carries it."
    )
    tokens: Count = Field(
        description="The session's length under the tier's tokenizer, counted after the tool-output truncation."
    )
    turns: Count = Field(description="The session's turns, both sides.")
    human_turns: Count = Field(description="The human turns among them, by kind.")
    tool_outputs_truncated: Count = Field(
        description="The tool outputs the build cut to their head and tail, the messages with a cut; 0 when none was over the threshold."
    )
    tokens_dropped: Count = Field(
        description="The tokens the cuts dropped under the tier's tokenizer, the cuts' dropped_tokens summed; 0 when none was cut."
    )
    dictated_format: StrictBool = Field(
        description="True when the opening user turn carries a format directive, by the survey's rule."
    )
    own_format_instruction: StrictBool = Field(
        description="True when a later user turn carries a format directive, or nine in ten of at least three assistant turns are one code block or one JSON value, by the survey's rule."
    )
    messages: Annotated[list[Message], Strict(), Field(min_length=1)] = Field(
        description="The session's messages in order, in the lean form."
    )

    @model_validator(mode="after")
    def human_turns_within_turns(self) -> Self:
        """The user's turns are among the turns.

        Raises:
            RuleError: human_turns exceeds turns.
        """

        if self.human_turns > self.turns:
            raise RuleError(("human_turns",), TierReason.HUMAN_TURNS_EXCEED)

        return self

    @model_validator(mode="after")
    def counts_are_the_messages(self) -> Self:
        """The turns are the messages' count, the human turns among the messages, counted by kind, the cut outputs the messages with a cut, and the dropped tokens the cuts' sum, held so at every read, so a reader takes them from the row.

        The two format facts are the survey's reading, stored as facts: the messages could bear them
        again, and no reader derives them again.

        Raises:
            RuleError: turns, human_turns, tool_outputs_truncated or tokens_dropped other than the messages determine, each at its field.
        """

        cuts = [message.cut for message in self.messages if message.cut is not None]
        if self.turns != len(self.messages):
            raise RuleError(("turns",), StoreReason.TURNS_NOT_THE_MESSAGES)

        human = sum(1 for message in self.messages if message.kind == "human")
        if self.human_turns != human:
            raise RuleError(("human_turns",), StoreReason.HUMAN_TURNS_NOT_THE_MESSAGES)

        if self.tool_outputs_truncated != len(cuts):
            raise RuleError(
                ("tool_outputs_truncated",), StoreReason.CUTS_NOT_THE_MESSAGES
            )

        if self.tokens_dropped != sum(cut.dropped_tokens for cut in cuts):
            raise RuleError(("tokens_dropped",), StoreReason.DROPPED_NOT_THE_CUTS)

        return self

    @model_validator(mode="after")
    def id_is_the_content_s(self) -> Self:
        """The id is the digest of the messages' id bytes, so a row's identity is its content's and no other.

        Raises:
            RuleError: session_sha256 is not the sha256 of the messages' id bytes.
        """

        if self.session_sha256 != hashlib.sha256(id_bytes(self.messages)).hexdigest():
            raise RuleError(("session_sha256",), StoreReason.HASH_NOT_THE_CONTENT)

        return self


class Checkpoint(Contract):
    """One point of a session's continuation: the session summarised up to a turn, the tokens it held there, the summary's text and tokens, and its compaction post's two counts, the tier's of the request and the provider's of the reply."""

    model_config = ConfigDict(extra="forbid")

    up_to_turn: Positive = Field(
        description="The last turn the summary covers, counted from one."
    )
    up_to_tokens: Positive = Field(
        description="The session's tokens through that turn, under the tier's tokenizer."
    )
    text: Text = Field(description="The summary's text.")
    tokens: Count = Field(
        description="The summary's tokens under the tier's tokenizer."
    )
    posted_tokens: Positive = Field(
        description="The stage-1 request's tokens as posted, the checkpoint before it, the pass's turns and the prompt under the tier's tokenizer: the figure the route cut the pass by, one or more since the prompt is always posted."
    )
    provider_tokens: Count | None = Field(
        description="The provider's prompt count of the same request, read off its reply's usage block; None when the reply carried no usage block, never a figure of the tier's."
    )


class ContinuationRow(Contract):
    """One row of sources/<source>/continuations.parquet: a session's continuation, written by the compactor of the session's style and passed by the reviewer, as the checkpoints a replay trims the session to."""

    model_config = ConfigDict(extra="forbid")

    source: SourceName = Field(description="The source's folder name.")
    session_sha256: SessionId = Field(
        description="The session's id, the hash of the messages the compactor was given: the row is tied to the content it summarises by its id alone, and a rerun skips a session by content."
    )
    style: Style = Field(
        description="The harness whose compaction prompt the continuation was written under, picked from the session model."
    )
    compactor_model: GroupedId = Field(
        description="The compactor, the first stage, as NAME:model: the endpoint group and the id the route was asked."
    )
    prompt_sha256: Hash = Field(
        description="The sha256 of the compaction prompt's text, tier.yaml's for the style."
    )
    reviewer_model: GroupedId = Field(
        description="The reviewer, the second stage, as NAME:model: a model of another family than the compactor's when the reviewers hold one, else the compactor itself."
    )
    reviewer_prompt_sha256: Hash = Field(
        description="The sha256 of the reviewer prompt's text, tier.yaml's."
    )
    facts_sha256: Hash | None = Field(
        description="The sha256 over the trajectory's fact texts the leak check held the continuation against; None for a session with no trajectory."
    )
    checkpoints: Annotated[list[Checkpoint], Strict(), Field(min_length=1)] = Field(
        description="The summaries in turn order, one for a session under the compactor's window and a rolling one per window above it, each later than the one before it in both marks."
    )

    @model_validator(mode="after")
    def checkpoints_in_order(self) -> Self:
        """Each checkpoint passes the one before it in up_to_turn and in up_to_tokens, so a replay's earliest checkpoint at or past a turn is one point.

        Raises:
            RuleError: a checkpoint not later than the one before it in both marks, by its position.
        """

        for index in range(1, len(self.checkpoints)):
            earlier = self.checkpoints[index - 1]
            later = self.checkpoints[index]
            if (
                later.up_to_turn <= earlier.up_to_turn
                or later.up_to_tokens <= earlier.up_to_tokens
            ):
                raise RuleError(
                    ("checkpoints", index), StoreReason.CHECKPOINT_NOT_LATER
                )

        return self


class ModelScore(Contract):
    """One scorer's score of a model-drafted text."""

    model_config = ConfigDict(extra="forbid")

    scorer: ModelId = Field(
        description="The scoring model's id, as its provider names it."
    )
    score: Score = Field(description="The score that kept the text.")


class ModelAuthor(Contract):
    """The model that drafted a text: its id, the reasoning effort it ran under, and per scorer the score that kept the text."""

    model_config = ConfigDict(extra="forbid")

    id: ModelId = Field(description="The model's id, as its provider names it.")
    reasoning: Reasoning = Field(
        description="The reasoning effort the model ran under, none when no effort was asked of it."
    )
    scores: Annotated[list[ModelScore], Strict(), Field(min_length=1)] = Field(
        description="Per scorer, the score that kept the text; never empty, no scorer twice."
    )

    @model_validator(mode="after")
    def scorers_once(self) -> Self:
        """A scorer scores a text once.

        Raises:
            RuleError: a scorer named again, by its position.
        """

        seen: set[str] = set()
        for index, entry in enumerate(self.scores):
            if entry.scorer in seen:
                raise RuleError(("scores", index), StoreReason.SCORER_AGAIN)

            seen.add(entry.scorer)

        return self


class Author(Contract):
    """Who wrote a query or a fact: the dataset, a person, or a model, which alone carries its model record, since a struct column holds no union."""

    model_config = ConfigDict(extra="forbid")

    kind: AuthorKind = Field(description="The dataset itself, a person, or a model.")
    model: ModelAuthor | None = Field(
        description="The drafting model with its scores under the kind model; None under the other kinds."
    )

    @model_validator(mode="after")
    def model_record_with_its_kind(self) -> Self:
        """The model record comes with the kind model and with no other.

        Raises:
            RuleError: the kind model with no record, or a record under another kind.
        """

        if self.kind == "model" and self.model is None:
            raise RuleError(("model",), StoreReason.MODEL_RECORD_MISSING)

        if self.kind != "model" and self.model is not None:
            raise RuleError(("model",), StoreReason.MODEL_RECORD_ON_OTHER)

        return self


class Fact(Contract):
    """One fact a reply must hold, with who wrote it."""

    model_config = ConfigDict(extra="forbid")

    text: Text = Field(description="The fact as the grader reads it.")
    author: Author = Field(description="Who wrote the fact.")


class Query(Contract):
    """One query asked on the trajectory: what it asks for, who wrote it, and its facts."""

    model_config = ConfigDict(extra="forbid")

    prompt: Text = Field(description="The query as asked.")
    kind: QueryKind = Field(
        description="What the query asks for: normal, one more thing the session did, found or decided, or full_detail, a full account of what the session did."
    )
    author: Author = Field(description="Who wrote the query.")
    facts: Annotated[list[Fact], Strict(), Field(min_length=1)] = Field(
        description="The facts a reply is judged against; never empty, since an empty list grades nothing."
    )


class TaskRow(Contract):
    """One row of sources/<source>/tasks.parquet: one trajectory by its own session under the row's source, and the queries asked on it; one row per session."""

    model_config = ConfigDict(extra="forbid")

    source: SourceName = Field(description="The source's folder name.")
    session_sha256: SessionId = Field(
        description="The trajectory's own session under the row's source, by its id: the key every table, the tier file's splits and the run records name it by."
    )
    queries: Annotated[list[Query], Strict(), Field(min_length=1)] = Field(
        description="The queries asked, in order, each with its facts."
    )


class EmbeddingRow(Contract):
    """One row of sources/<source>/embeddings.parquet: one session's vector under one embedding model, over one text of the session."""

    model_config = ConfigDict(extra="forbid")

    source: SourceName = Field(description="The source's folder name.")
    session_sha256: SessionId = Field(description="The session's id.")
    input_sha256: Hash = Field(
        description="The sha256 of the text that was embedded, so a row is tied to the content it embeds."
    )
    embed_model: GroupedId = Field(
        description="The embedding model as NAME:model: the endpoint group the row was filled through and the id the route was asked, so a fill under another group never reuses the row."
    )
    input: Input = Field(
        description="Which text of the human and assistant turns was embedded: the turns whole, or the turns less the source's shared lines."
    )
    cut: StrictBool = Field(
        description="True when the text was cut to the model's limit before it was embedded."
    )
    tokens: Count | None = Field(
        description="The route's input token count for the text, None when the reply reported no usage: the count stays unknown, never a zero."
    )
    vector: Annotated[list[Float32], Strict(), Field(min_length=1)] = Field(
        description="The embedding, float32 in the file and one width per model within a file, of unit norm as the route returns it."
    )

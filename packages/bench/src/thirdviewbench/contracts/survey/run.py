"""One recorded run as its adapter reads it: the role and the kind a turn is marked by, the message with its tool calls, and the run with the rules over its messages together."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Literal

from pydantic import (
    AllowInfNan,
    ConfigDict,
    Discriminator,
    Field,
    Strict,
    Tag,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from thirdviewbench.contracts.location import json_kind
from thirdviewbench.contracts.refusal import (
    Contract,
    JsonObject,
    Reason,
    RuleError,
    Text,
    listed,
)
from thirdviewbench.contracts.root import (
    DOMAINS,
    SAFE_COUNT,
    Domain,
    NonEmpty,
    Pillar,
    Setting,
    SourceId,
    Timestamp,
    setting_of,
)

MessageRole = Literal["system", "user", "assistant", "tool"]


# What a turn is to the benchmark, told from the format's own marking and never from the words: the human speaking, the assistant, a tool's result, or the system prompt. A terminator joins when a reader can tell one.
TurnKind = Literal["system", "human", "assistant", "tool_result"]


# Where a turn's words come from: recorded, read as a turn from the dataset's own record; rebuilt, built from the record instead, the opening human turn by the source's declared place or an adapter's closing assistant turn from the stored answer.
Provenance = Literal["recorded", "rebuilt"]


# Where a source's runs get their opening human turn, the source's own declaration: log, as recorded in the trajectory; companion, built by the companion part at its pinned commit; record, built by the adapter from the record's own field.
OpenerPlace = Literal["log", "companion", "record"]


# How a record's stored final answer sits against the trace it closes, the adapter's note beside a rebuilt closing turn: equal to the last tool output, inside some tool output, or nowhere in the trace.
AnswerPlacement = Literal["last_tool_output", "in_a_tool_output", "nowhere"]


# The kind of end a run declares, which the complete filter reads its end by: final_report, the turns' rule, the last assistant turn a final report with no human turn after it; source_end, the source's own end state, whatever the last turn's role.
EndKind = Literal["final_report", "source_end"]


# How a source grades a run, its own declaration, which the resolved stage and the deduplication read: pass_fail, a verdict of the source's own in resolved; fractional, a figure in 0 to 1 with no pass line in score, resolved unknown; none, no outcome.
# A safety gate, a judge's flag among them, is no grading.
Grading = Literal["pass_fail", "fractional", "none"]


def declared_absent(facts: Mapping[str, int]) -> bool:
    """Whether a run carries no domain by declaration: the fact of a source without the field, or of a table row declaring the task outside the five."""

    return NO_DOMAIN_FIELD in facts or DOMAIN_OUTSIDE_FIVE in facts


def domain_order(pillar: Pillar, domain: Domain | None) -> int:
    """The domain's place in the contract's order, for a sort key and for the deduplication's bin: on a research run the five in order and a declared absence after them; on a run of another pillar one place, the first.

    Two rows of one research session alike in every other key are ranked by it and never by the
    stream's order, a word before a declared absence; and a task's runs of two bins keep one slot
    each. A pool run of a research source without a word carries a declared-absence fact, by the
    row's contract. The partition is the research pillar's alone: a run of another pillar carries
    no domain and its facts name none, so it keeps its task's one slot whatever facts it carries.
    """

    if pillar != "research":
        return 0

    if domain is not None:
        return DOMAINS.index(domain)

    return len(DOMAINS)


# A research source's two declarations beside a whole-source word: per run, its adapter reads the domain from each row through its own table; no domain field, the set has none, so no run carries one and the fact is counted on each run under these words.
PER_RUN = "per run"


NO_DOMAIN_FIELD = "no domain field"


# The fact a run counts when its adapter's table maps the row's word to None, the task outside the five: the run carries no domain, never force-fit, and the pick counts it beside the no-field runs.
DOMAIN_OUTSIDE_FIVE = "domain outside the five"


# What a research source declares for its runs' domain, one of three forms and never None: a word for the whole set, per run, or no domain field. None is a source of another pillar, whose runs carry none.
DomainDeclaration = Domain | Literal["per run", "no domain field"]


# The kind a role derives where the format marks nothing more: the default every reader falls back on. A tool result under the user role is the one kind a format can mark beyond it.
DERIVED_KIND: dict[MessageRole, TurnKind] = {
    "system": "system",
    "user": "human",
    "assistant": "assistant",
    "tool": "tool_result",
}


# A tool call's arguments as the source gave them: the JSON object the source wrote, decoded, or the bare command string a source gives in place of one.
# Tagged by the value's type, as TextJson is, so a problem under either is said at that one member and the tag prints nowhere.
Arguments = Annotated[
    Annotated[JsonObject, Tag("dict")] | Annotated[Text, Tag("str")],
    Discriminator(json_kind),
]


# A source's per-run measure, kept strict and finite so every figure under one name orders, and a text or a bool is never read as a number.
Figure = Annotated[float, Strict(), AllowInfNan(False)]


# A source's score as a record carries it: a Figure in 0 to 1, so a bool or a numeral in quotes is refused by its kind and never read as a number; the ints 0 and 1 are numbers.
RunScore = Annotated[Figure, Field(ge=0, le=1)]


class RunDate(Contract):
    """When a run happened and where the adapter read it, so the companion's revision chosen by it is readable."""

    model_config = ConfigDict(extra="forbid")

    at: Timestamp = Field(
        description="The instant, RFC 3339's date-time as the sessions stamp is held: a day the calendar has, a time zone, offset minutes under sixty."
    )
    kind: NonEmpty = Field(
        description="The adapter's word for where the instant was read: an event's timestamp, a sidecar file's time."
    )


class MessageReason(Reason):
    """Every reason a message is refused for by a rule of its contract beyond its fields' own shapes, each one fixed sentence."""

    KIND_AGAINST_ROLE = "is no kind of the message's role"
    REBUILT_KIND = "is rebuilt on a turn whose kind is neither human nor assistant"
    CALLS_ON_RESULT = "carries a tool call on a tool result"
    CUT_OUTSIDE_RESULT = "is cut on a turn that is no tool result"


listed(MessageReason)


class ToolCall(Contract):
    """One tool call as the agent made it: the tool's name and its arguments as the source gave them. The text a reader shows, name(key=value, ...), is rendered at read and never stored."""

    model_config = ConfigDict(extra="forbid")

    name: NonEmpty = Field(description="The tool's name, never blank.")
    arguments: Arguments | None = Field(
        description="The arguments as the source gave them: the JSON object decoded, or the bare command string; None where the reader carried the name alone."
    )


class TruncatedText(Contract):
    """A tool output the build cut: its head, its tail and the tokens dropped between them, under the tier's tokenizer.

    The one stored form of a cut, told from a whole text by its shape, an object where a text is
    a string, so no output's own words can imitate a cut. No marker is stored: a renderer adds
    its own in the gap at read, from dropped_tokens, through records.rendered_text.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["truncated"] = Field(
        description="The form's one tag, so a stored object under text is this form and no other."
    )
    head: Text = Field(
        description="The output's first head tokens as text, cut back to whole characters."
    )
    tail: Text = Field(
        description="The output's last tail tokens as text, cut back to whole characters."
    )
    dropped_tokens: Annotated[int, Field(strict=True, ge=1, le=SAFE_COUNT)] = Field(
        description="The tokens between the head and the tail, at least one: a cut that dropped nothing is no cut."
    )


# A message's text as stored: the words whole, or a tool output the build cut, in its structured form; tagged by the value's JSON kind, so a text is read as a text alone and refused at the field, and an object as the cut, the tag printing nowhere.
MessageText = Annotated[
    Annotated[Text, Tag("str")] | Annotated[TruncatedText, Tag("dict")],
    Discriminator(json_kind),
]


class Message(Contract):
    """One message of a run: its role, its text, its tool calls, and its kind, the benchmark's reading of the slot."""

    model_config = ConfigDict(extra="forbid")

    role: MessageRole = Field(
        description="The slot the message sits in, as the source wrote it: what a replay sends it back under."
    )
    text: MessageText = Field(
        description="The message's text, empty when it carried none; on a tool result the build cut, the structured form with its head, its tail and the dropped token count."
    )
    tool_calls: list[ToolCall] = Field(
        default_factory=list,
        description="Each tool call the message made, its name and its arguments as the source gave them, in order.",
    )
    kind: TurnKind = Field(
        description=(
            "What the message is to the benchmark, labelled by the format reader from the format's own marking: "
            "the human, the assistant, a tool's result or the system prompt. A tool result under the user role is "
            "a tool_result, never human. Stored on the log line, left out of the session id, which covers the "
            "slot, the text and the calls."
        )
    )

    provenance: Provenance = Field(
        description=(
            "Where the words come from: recorded, read as a turn from the dataset's own record, which every turn an "
            "adapter reads is; rebuilt, built from the record rather than read as a turn, in two places alone: the "
            "opening human turn, by the companion part from its repository at the pinned commit or by the adapter "
            "from the record's own field as the source declares, and an adapter's closing assistant turn from the "
            "record's stored answer, so no reader of the data takes either for the bytes the agent saw. The kind is "
            "held here, the place by the run. Written on every message and on the stored log "
            "line with the kind; left out of the id form, so the session id stands whatever the word."
        ),
    )

    @model_validator(mode="after")
    def rebuilt_is_human_or_assistant(self) -> Message:
        """A rebuilt turn is the human's opening instruction or the assistant's closing answer by kind; the run holds the place. A tool result or a system prompt is never built from a record."""

        if self.provenance == "rebuilt" and self.kind not in ("human", "assistant"):
            raise RuleError(("provenance",), MessageReason.REBUILT_KIND)

        return self

    @model_validator(mode="after")
    def cut_on_a_result_alone(self) -> Message:
        """A cut text is a tool result's: the build cuts a tool output and nothing else, so a human, an assistant or a system turn in the cut form is no state a writer may store."""

        if isinstance(self.text, TruncatedText) and self.kind != "tool_result":
            raise RuleError(("text",), MessageReason.CUT_OUTSIDE_RESULT)

        return self

    @model_validator(mode="after")
    def no_call_on_a_result(self) -> Message:
        """A tool result carries a tool's output and never a call: the picks count a tool result whole as tool output, so a call there would be counted as output, and the state is refused instead."""

        if self.kind == "tool_result" and self.tool_calls:
            raise RuleError(("tool_calls",), MessageReason.CALLS_ON_RESULT)

        return self

    @model_validator(mode="after")
    def kind_fits_role(self) -> Message:
        """The kind is the role's own, or a tool result under the user role, the one reading a format can mark beyond the slot: a human turn under the tool role, or a tool result under the assistant's, is no state a reader may write."""

        if self.kind == DERIVED_KIND[self.role]:
            return self

        if self.role == "user" and self.kind == "tool_result":
            return self

        raise RuleError(("kind",), MessageReason.KIND_AGAINST_ROLE)


class CheckedMessages(list[Message]):
    """The messages of a run as the shared check hands them, with the problems the check found in the turns, each name once.

    A Run takes the problems beside the adapter's own at its admission, so a reader records a
    problem through the check alone and an adapter passes nothing on. A list built from these
    messages is a plain list and carries none.
    """

    def __init__(
        self, messages: Iterable[Message] = (), problems: Iterable[str] = ()
    ) -> None:
        super().__init__(messages)
        self.problems = tuple(dict.fromkeys(problems))


class RunReason(Reason):
    """Every reason a run is refused for by a rule over its messages together, each one fixed sentence."""

    REBUILT_OUT_OF_PLACE = (
        "is rebuilt outside the opening human turn and the closing assistant turn"
    )
    CLOSING_WITHOUT_PLACEMENT = "closes on a rebuilt turn with no answer placement"
    PLACEMENT_WITHOUT_CLOSING = "notes an answer placement with no rebuilt closing turn"


listed(RunReason)


def opening_index(messages: Sequence[Message]) -> int:
    """The index of the opening turn, the first past the leading system ones, where the companion puts its rebuilt human turn; the message count when every turn is a system one."""

    index = 0
    while index < len(messages) and messages[index].role == "system":
        index += 1

    return index


def closes_rebuilt(messages: Sequence[Message]) -> bool:
    """Whether the run closes on a rebuilt assistant turn after its opening: an adapter's closing answer, never a lone turn."""

    if not messages or len(messages) - 1 <= opening_index(messages):
        return False

    last = messages[-1]

    return last.provenance == "rebuilt" and last.kind == "assistant"


def misplaced_rebuilt(messages: Sequence[Message]) -> int | None:
    """The index of the first rebuilt turn outside its two places, the opening human turn and the closing assistant turn after it; None when every rebuilt turn sits in one of them. The run's rule, read by the log check too."""

    opening = opening_index(messages)
    closing = len(messages) - 1 if closes_rebuilt(messages) else None
    for index, message in enumerate(messages):
        if message.provenance != "rebuilt":
            continue

        if index == opening and message.kind == "human":
            continue

        if index == closing:
            continue

        return index

    return None


class Run(Contract):
    """One recorded run as its adapter reads it: the messages whole, and what the set records about the run."""

    model_config = ConfigDict(extra="forbid")

    source: NonEmpty = Field(description="The source's name in the registry.")
    source_id: SourceId = Field(
        description="The run's id in the source under the id's one rule: the dataset's own relative name, never empty and never a machine's path."
    )
    pillar: Pillar = Field(
        description="The source's pillar, which the run's setting derives from."
    )
    domain: Domain | None = Field(
        default=None,
        description=(
            "The field of a research run's question, one of five closed words: the adapter's own, read from the "
            "row through its table, else the word its source declares for the whole set, which the records seam "
            "fills on a read run and on the empty run a refused row stands as alike. None on a run of another "
            "pillar, which never carries one, on a run of a source declaring no domain field, with the fact "
            "counted on it, on a run whose table row declares the task outside the five, with that fact counted, "
            "and on a refused row of a source whose adapter reads the domain per run, whose word was the row's "
            "to give."
        ),
    )
    session_model: NonEmpty | None = Field(
        description="The model that produced the run as the dataset gives it, a leaderboard's display name among them, never blank; None where the set records none."
    )
    repository: NonEmpty | None = Field(
        description="The repository the run worked in, None for a source without repositories and never empty: a scrub that empties the name is refused, since an empty name would gather runs from different repositories as one."
    )
    task: NonEmpty = Field(
        description="The task instance the run attempted, shared by its reruns."
    )
    task_kind: NonEmpty = Field(description="What kind of task the run attempted.")
    language: NonEmpty = Field(
        description="The programming language of the repository, or the natural language of a chat."
    )
    verifiable: bool = Field(
        description="True when the set ships tests or reference answers for the task."
    )
    resolved: bool | None = Field(
        description=(
            "Whether the run solved its task under a pass_fail grading, the source's own verdict, None where the set "
            "records nothing; None on every run of a fractional or none source, where it reads unknown and never a "
            "guessed threshold."
        )
    )
    score: RunScore | None = Field(
        default=None,
        description=(
            "The source's score of the run under a fractional grading, a figure in 0 to 1, which the deduplication "
            "prefers the higher of; None under the other two words. A fractional run the source left no figure for "
            "is read with its score None and resolved unknown, the survey counting the fact 'no score: errored run' "
            "on it; a score of the wrong shape, a non-number, a bool or a numeral in quotes among them, one outside "
            "0 to 1 or one not finite, is the row's refusal, as is a score or a verdict under a word that takes none, "
            "which the survey's worker holds each run to."
        ),
    )
    ended: bool = Field(
        description="True when the run ended by its own closing step, as the set records it, not by an iteration cap, a loop guard or an error."
    )
    end_kind: EndKind = Field(
        description=(
            "The kind of end the adapter declares for the run, which the complete filter reads its end by beside "
            "ended and the assistant turn every kind needs: final_report, the last assistant turn a final report, "
            "text and no tool call, with no human turn after it, so a run whose last assistant turn is a call is not "
            "complete whatever follows it; source_end, the source's own end state, a closing command, a sentinel tool "
            "result or an exit status in its outcome record, which ended records, so past that one assistant turn the "
            "turns decide nothing. A chat declares final_report."
        )
    )
    messages: list[Message] = Field(description="The messages, in order.")
    companion_path: NonEmpty | None = Field(
        default=None,
        description="The run's own path to its instruction in the companion repository, as the set records it, read at the run's revision; None for a source without a companion of the file kind or a row recording none.",
    )
    dated: RunDate | None = Field(
        default=None,
        description="When the run happened and where the adapter read it, which picks the companion's revision; None for a source without a dated companion or a row the adapter could not date.",
    )
    answer_placement: AnswerPlacement | None = Field(
        default=None,
        description="The adapter's note beside a rebuilt closing turn: how the record's stored final answer sits against the trace, equal to the last tool output, inside some tool output, or nowhere in it; None for a run with no such turn.",
    )
    problems: tuple[Text, ...] = Field(
        default=(),
        description=(
            "The adapter's named problems with a row it kept, empty for a clean row: a recorded signal, never a filter, "
            "allowed only where the row's roles, contents and task identity stay intact and the repair is unambiguous, "
            "so the row heals and reports. A row the adapter does not read at all is kept as an empty run of zero "
            "turns carrying the problem, never complete, never a session, counted per name, so the unread share is "
            "on record and the source stays surveyable. Anything else is a refusal naming the row: a problem name "
            "never stands in for a missing role or task identity. A message that carries no content field is a turn "
            "without text with its problem recorded, as a null content is a turn without text, and the complete "
            "filter reads the blank turn as it reads any other, and a call whose arguments text holds no JSON is "
            "carried with the text as its arguments under its problem; the shared check finds both in the turns "
            "and hands them to the run with the messages, so no adapter records either. A record with no words "
            "at all emits no turn under its problem, so no role or content is invented, and the run never passes "
            "as whole."
        ),
    )
    facts: dict[NonEmpty, int] = Field(
        default_factory=dict,
        description=(
            "The run's counted facts by name, each with its count: what the harness reported beside the turns, "
            "a non-fatal error among them. Recorded, never a filter and never a hold on the shortlist, which a "
            "problem is. Empty for a run with none."
        ),
    )
    figures: dict[NonEmpty, Figure] = Field(
        default_factory=dict,
        description=(
            "The run's per-run measures by name, each a finite float, as the record reports them beside the "
            "turns: a final reward, a step count, a turn count. Recorded, never a filter and never summed "
            "into the funnel, which a fact is. Empty for a run with none."
        ),
    )

    @property
    def setting(self) -> Setting:
        """The setting the pillar derives."""

        return setting_of(self.pillar)

    @field_validator("messages", mode="wrap")
    @classmethod
    def messages_as_handed(
        cls, value: object, handler: ValidatorFunctionWrapHandler
    ) -> list[Message]:
        """The messages validated as the field types them, kept as CheckedMessages where the shared check handed them so, its problems riding on the validated field to the run's admission; a plain list or a document from a file stays a plain list."""

        validated = handler(value)
        if isinstance(value, CheckedMessages):
            return CheckedMessages(validated, value.problems)

        return validated

    @model_validator(mode="after")
    def problems_checked(self) -> Run:
        """Each problem name once, in first order, over the typed tuple: the adapter's own, then the shared check's, which ride on the messages it handed the run.

        Both fields are validated before this, so the adapter's problems take every form the
        field admits and no other, and no validator reads the raw field.
        """

        found = (
            self.messages.problems if isinstance(self.messages, CheckedMessages) else ()
        )
        self.problems = tuple(dict.fromkeys((*self.problems, *found)))

        return self

    @model_validator(mode="after")
    def model_fits_pillar(self) -> Run:
        """A chat run records no session model and ends by its final report alone, and a domain is on a research run alone."""

        if self.pillar == "chat" and self.session_model is not None:
            raise ValueError("a chat run records no session model")

        if self.pillar == "chat" and self.end_kind != "final_report":
            raise ValueError("a chat run ends by its final report alone")

        if self.pillar != "research" and self.domain is not None:
            raise ValueError("a domain is on a research run alone")

        return self

    @model_validator(mode="after")
    def rebuilt_turns_in_place(self) -> Run:
        """A rebuilt turn sits at the opening human turn or the closing assistant turn alone, by position, and the answer placement is noted exactly when the run closes on a rebuilt assistant turn.

        Raises:
            RuleError: a rebuilt turn elsewhere, by its position; a placement without the closing turn, or the closing turn without one, by the field.
        """

        index = misplaced_rebuilt(self.messages)
        if index is not None:
            raise RuleError(
                ("messages", index, "provenance"), RunReason.REBUILT_OUT_OF_PLACE
            )

        closed = closes_rebuilt(self.messages)
        if closed and self.answer_placement is None:
            raise RuleError(("answer_placement",), RunReason.CLOSING_WITHOUT_PLACEMENT)

        if self.answer_placement is not None and not closed:
            raise RuleError(("answer_placement",), RunReason.PLACEMENT_WITHOUT_CLOSING)

        return self

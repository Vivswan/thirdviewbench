"""The records the draft call reads and writes: a chat model's reply to a list of messages in, its text and, under a schema, its parsed JSON out; and the shape of the prompts file, the words the draft pipeline puts to the models."""

import unicodedata
from collections.abc import Iterator
from string import Formatter
from typing import Annotated, Any, ClassVar, Literal, NamedTuple, Self

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from thirdviewbench.contracts.classify import (
    FailureWords,
    Hold,
    RetryAfter,
    failure_words,
    kind_with_its_fields,
    words_of_kind,
)
from thirdviewbench.contracts.questions import Name
from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    BoundedJson,
    Contract,
    JsonObject,
    Reason,
    RuleError,
    SetContract,
    Text,
    listed,
    refuse,
)
from thirdviewbench.contracts.root import ModelId, NonEmpty
from thirdviewbench.contracts.survey.run import TurnKind

# The reasoning effort a request sends as reasoning_effort, when it sends one.
type Effort = Literal["low", "medium", "high"]

# A candidate's kind, a follow-up query or a checkable fact: the key of the scorer's nouns and questions per kind.
type CandidateKind = Literal["query", "fact"]

# What a reply's text opens with, its first character after whitespace by class: what a shape failure says of the reply in place of its text, so a line tells a sentence from truncated JSON without a byte of either.
type Opening = Literal[
    "nothing",
    "a brace",
    "a bracket",
    "a quote",
    "a fence",
    "an angle bracket",
    "a digit",
    "a letter",
    "a control character",
    "punctuation",
]

# The opening characters named apart from their class: JSON's and a fence's, and the angle bracket markup opens with.
OPENING_MARKS: dict[str, Opening] = {
    "{": "a brace",
    "}": "a brace",
    "[": "a bracket",
    "]": "a bracket",
    '"': "a quote",
    "'": "a quote",
    "`": "a fence",
    "<": "an angle bracket",
}


class Placeholders(NamedTuple):
    """The exact placeholder names a template field takes, declared in the field's Annotated metadata beside its text: the one place a template is registered, which the prompts' validator reads off the fields."""

    names: frozenset[str]


def takes(*names: str) -> Placeholders:
    """The declaration of a template field's placeholders, for its Annotated metadata."""

    return Placeholders(frozenset(names))


class Message(Contract):
    """One message of the conversation sent to the route, as chat completions take it."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: Annotated[str, Field(min_length=1), TEXT_RULE] = Field(
        description="The message's text."
    )


class DraftRequest(Contract):
    """One drafting call: the messages, and what the reply must be. No seed and no temperature are taken: the SDK calls a seed best effort, and every call samples at the model's own default.

    A refusal of a request shows no input value: the reply schema is the caller's text and may be
    long, and a line names a field and a kind alone.
    """

    model_config = ConfigDict(
        extra="forbid",
        serialize_by_alias=True,
        validate_by_name=True,
        hide_input_in_errors=True,
    )

    id: Annotated[str, Field(min_length=1), TEXT_RULE] = Field(
        description="The caller's handle for the request, echoed on the record."
    )
    model: ModelId | None = Field(
        default=None,
        description="The model for this request alone, None for the posting's, so one run serves an ensemble's models in turn.",
    )
    messages: list[Message] = Field(
        min_length=1, description="The conversation, sent as given."
    )
    reply_schema: JsonObject | None = Field(
        default=None,
        alias="schema",
        description="A JSON Schema the reply's text must parse into and satisfy, draft 2020-12 as the jsonschema library reads it with no format checking, None for free text.",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        description="The cap on the reply's tokens, None for the route's default.",
    )
    reasoning: Effort | None = Field(
        default=None,
        description="The reasoning effort asked of a reasoning model, None to ask none.",
    )

    @field_validator("reply_schema")
    @classmethod
    def compiling(cls, schema: dict[str, Any] | None) -> dict[str, Any] | None:
        """Refuse a reply schema that is no draft 2020-12 schema, before any call is paid for a reply nothing could check.

        Raises:
            ValueError: the schema does not compile, said without the schema's text, which is the caller's and could be long.
        """

        if schema is None:
            return None

        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError:
            refuse(ValueError("the schema does not compile"))

        return schema


def opening_of(text: str) -> Opening:
    """What `text` opens with: the class of its first character after whitespace, nothing when none is left."""

    stripped = text.lstrip()
    if not stripped:
        return "nothing"

    first = stripped[0]
    marked = OPENING_MARKS.get(first)
    if marked is not None:
        return marked

    if first.isdigit():
        return "a digit"

    if first.isalpha():
        return "a letter"

    if unicodedata.category(first).startswith("C"):
        return "a control character"

    return "punctuation"


class DraftFailure(Contract):
    """Why a request failed: the last transport error, or the shape of the reply, with the reply's figures."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["status", "connection", "timeout", "shape"] = Field(
        description="An HTTP status, one the policy retried until the attempts were spent or one it does not retry, a connection error, a timeout, or a reply refused, not JSON or outside its schema, which is not retried."
    )
    status: int | None = Field(description="The HTTP status, None for the other kinds.")
    retry_after: RetryAfter | None = Field(
        description=(
            "The route's Retry-After on the last attempt of a status failure, in seconds as the "
            "call read it and within its cap, since a longer ask is a hold: the caller's retry "
            "waits it out, a whole count written whole. None when the route named none, and for "
            "every other kind."
        ),
    )
    message: FailureWords = Field(
        description=(
            "The failure in fixed words, one of the closed set FailureWords lists and among its kind's: "
            "the status, connection and timeout words, or for a shape failure a refusal, no text, not JSON, "
            "outside its schema or an ill-formed string; never the reply's text, a key, a URL or a path."
        )
    )
    reply_bytes: int | None = Field(
        ge=0,
        description=(
            "For the shape kind, the reply text's length in UTF-8 bytes, whatever the failure: 0 for "
            "no text, so under a refusal that came with no content; None for the other kinds, under "
            "which no reply came."
        ),
    )
    opening: Opening | None = Field(
        description=(
            "For the shape kind, what the reply's text opens with, its first character after "
            "whitespace by class, whatever the failure: nothing for no text, so under a refusal that "
            "came with no content; None for the other kinds. A class of the reply, never a byte of it."
        )
    )

    @property
    def words(self) -> str:
        """The failure as a line says it: HTTP and the status figure for a status, the fixed words otherwise, and after a shape failure's words the reply's byte count and what it opens with."""

        said = failure_words(self.status, self.message)
        if self.kind != "shape":
            return said

        return f"{said}, {self.reply_bytes} byte(s), opening with {self.opening}"

    @model_validator(mode="after")
    def status_with_its_kind(self) -> Self:
        """Refuse fields that disagree with the kind, by the rule the two failure shapes share."""

        kind_with_its_fields(self.kind, self.status, self.retry_after)

        return self

    @model_validator(mode="after")
    def figures_with_their_kind(self) -> Self:
        """Refuse a shape failure short of the reply's figures, or another kind carrying them, which the schema cannot say.

        Raises:
            ValueError: the shape kind without its byte count or opening, or a transport kind with either.
        """

        figured = self.reply_bytes is not None and self.opening is not None
        if self.kind == "shape" and not figured:
            raise ValueError(
                "a shape failure carries the reply's byte count and opening"
            )

        bare = self.reply_bytes is None and self.opening is None
        if self.kind != "shape" and not bare:
            raise ValueError("the reply's figures ride on a shape failure alone")

        return self

    @model_validator(mode="after")
    def words_with_their_kind(self) -> Self:
        """Refuse words that are another kind's."""

        words_of_kind(self.kind, self.message)

        return self


class Draft(Contract):
    """One record per request: the model's reply, the failure that ended the request, or the hold the route asked for."""

    model_config = ConfigDict(
        extra="forbid", serialize_by_alias=True, validate_by_name=True
    )

    id: Text = Field(description="The request's id, as given.")
    requested_model: ModelId = Field(
        description="The model asked for: the request's own, else the --model flag's."
    )
    reasoning: Effort | None = Field(
        description="The reasoning effort asked, as the request gave it, None when none was."
    )
    model: Text | None = Field(
        description="The model as the response reports it, None when the request failed or was held."
    )
    text: Text = Field(
        description="The reply's text, empty when the request failed or was held."
    )
    parsed: BoundedJson = Field(
        alias="json",
        description="The reply parsed as JSON when the request carried a schema the reply satisfied, None otherwise.",
    )
    input_tokens: int | None = Field(
        description="The response's input token count, None when it reports none."
    )
    output_tokens: int | None = Field(
        description="The response's output token count, None when it reports none."
    )
    attempts: int = Field(
        ge=1,
        description="The calls made to the route for this request, 1 when the first was answered.",
    )
    failure: DraftFailure | None = Field(
        description="The last error when the request failed, None when answered or held."
    )
    hold: Hold | None = Field(
        description="The hold the route asked for, a Retry-After past the cap, None when answered or failed. The caller asks a held request again after the hold."
    )

    @model_validator(mode="after")
    def one_shape(self) -> Self:
        """Refuse a record between the three shapes, answered, failed or held: a field's type alone cannot say which fields go together."""

        if self.failure is not None and self.hold is not None:
            raise ValueError("a request fails or is held, never both")

        unanswered = self.failure is not None or self.hold is not None
        if not unanswered and (self.model is None or self.text == ""):
            raise ValueError("an answered request names its model and carries its text")

        emptied = self.model is None and self.text == "" and self.parsed is None
        counted = self.input_tokens is not None or self.output_tokens is not None
        if unanswered and (not emptied or counted):
            raise ValueError(
                "a failed or held request names no model, carries no text or JSON and counts no tokens"
            )

        return self


class PromptReason(Reason):
    """Every reason a prompts file is refused for, each one fixed sentence."""

    ILL_FORMED = "is no well-formed template: a brace is unmatched, or a placeholder carries a conversion or a format"
    OTHER_PLACEHOLDERS = (
        "names other placeholders than its fill supplies, or misses one"
    )
    NAME_AGAIN = "names a question twice"


listed(PromptReason)


def placeholders(where: tuple[str, ...], template: str) -> frozenset[str]:
    """The placeholder names of the template at `where`, as str.format_map fills them.

    Raises:
        RuleError: a brace is unmatched, or a placeholder carries a conversion or a format spec, which no fill supplies.
    """

    try:
        parsed = list(Formatter().parse(template))
    except ValueError:
        refuse(RuleError(where, PromptReason.ILL_FORMED))

    for _, name, spec, conversion in parsed:
        if name is not None and (spec or conversion is not None):
            raise RuleError(where, PromptReason.ILL_FORMED)

    return frozenset(name for _, name, _, _ in parsed if name is not None)


def declared_templates(
    model: BaseModel, where: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], str, frozenset[str]]]:
    """Every template field of `model` and of the models under it: its place, its text and the placeholders declared beside it, read off the fields' metadata, so a template declared tomorrow is held by its declaration alone."""

    for name, field in type(model).model_fields.items():
        value = getattr(model, name)
        declared = [item for item in field.metadata if isinstance(item, Placeholders)]
        if declared:
            yield (*where, name), value, declared[0].names
        elif isinstance(value, BaseModel):
            yield from declared_templates(value, (*where, name))


class DraftQuestion(Contract):
    """One of the scorer's yes-or-no questions as the file lists it: its name, and its instructions, answered with the probability of yes."""

    model_config = ConfigDict(extra="forbid")

    name: Name = Field(
        description="The question's name, which the scorer's answer comes back under."
    )
    instructions: NonEmpty = Field(description="The question's text.")


class DraftFrame(Contract):
    """The words the renderer puts around the drafter's templates, the frame section under drafter in prompts/draft.yaml.

    The transcript's heading per message kind, the redraft paragraph with its item line, filled
    into a template's {session} and {kept_block}, and the reply-shape line after each template.
    The noun the redraft paragraph names a kind by is the scorer's plural for the kind.
    """

    model_config = ConfigDict(extra="forbid")

    headings: dict[TurnKind, NonEmpty] = Field(
        min_length=4,
        description="A transcript line's heading per message kind, every kind named once, as the models read the session.",
    )
    kept: Annotated[NonEmpty, takes("what", "listed")] = Field(
        description="The paragraph a redraft round adds at {kept_block}, as a template: the kind's plural noun at {what}, the kept ones as lines at {listed}."
    )
    item: Annotated[NonEmpty, takes("text")] = Field(
        description="One kept candidate's line of that paragraph, as a template holding {text}."
    )
    tool_calls: Annotated[NonEmpty, takes("calls")] = Field(
        description="The transcript line naming the tools a message called, as a template holding the rendered calls at {calls}."
    )
    query_hint: Annotated[NonEmpty, takes("candidates")] = Field(
        description="The line after the queries' template naming the reply's shape, as a template holding {candidates}."
    )
    fact_hint: Annotated[NonEmpty, takes("candidates")] = Field(
        description="The line after the facts' template naming the reply's shape, as a template holding {candidates}."
    )


class DrafterPrompts(Contract):
    """The drafter's words in the owner's keys, the drafter section of prompts/draft.yaml: the system message, the full-detail phrase, the two user templates and the frame around them."""

    model_config = ConfigDict(extra="forbid")

    system: NonEmpty = Field(description="The drafter's system message.")
    full_detail_phrase: NonEmpty = Field(
        description="The exact phrase the full-detail query includes, filled into the queries' template at {full_detail_phrase}."
    )
    query_prompt: Annotated[
        NonEmpty, takes("session", "candidates", "full_detail_phrase", "kept_block")
    ] = Field(
        description="The drafter's user message for queries as a template: {session}, {candidates}, {full_detail_phrase} and {kept_block} in their places."
    )
    fact_prompt: Annotated[
        NonEmpty, takes("session", "query", "candidates", "kept_block")
    ] = Field(
        description="The drafter's user message for facts as a template: {session}, {query}, {candidates} and {kept_block} in their places."
    )
    frame: DraftFrame = Field(
        description="The words the renderer puts around the templates."
    )


class KindNouns(Contract):
    """One kind's noun in the singular and the plural, as the scorer's ask names a candidate and the batch."""

    model_config = ConfigDict(extra="forbid")

    one: NonEmpty = Field(description="The singular, query or fact.")
    many: NonEmpty = Field(description="The plural, queries or facts.")


class ScorerQuestions(Contract):
    """The scorer's yes-or-no questions per kind, in the order asked."""

    model_config = ConfigDict(extra="forbid")

    query: list[DraftQuestion] = Field(
        min_length=1,
        description="The questions for a query, in the order asked; the least probability is the candidate's score.",
    )
    fact: list[DraftQuestion] = Field(
        min_length=1, description="The questions for a fact, in the order asked."
    )


class ScorerPrompts(Contract):
    """The batched scorer's words, the scorer section of prompts/draft.yaml: one call judges a kind's candidates together, the session first and the changing parts after it, as the owner's harness composed it."""

    model_config = ConfigDict(extra="forbid")

    system: NonEmpty = Field(description="The scorer's system message.")
    opening: Annotated[NonEmpty, takes("session")] = Field(
        description="The user message's opening, as a template holding {session}: the static part every batch of a session shares."
    )
    about: Annotated[NonEmpty, takes("query")] = Field(
        description="The line a facts batch adds after the opening, as a template holding {query}."
    )
    ask: Annotated[
        NonEmpty, takes("one", "count", "questions", "many", "candidates", "fields")
    ] = Field(
        description=(
            "The rest of the user message as a template: the kind's singular at {one}, the question count at "
            "{count}, the question lines at {questions}, the plural at {many}, the candidate lines at "
            "{candidates}, and the reply's fields at {fields}; a literal brace is doubled, as str.format reads it."
        )
    )
    question_item: Annotated[NonEmpty, takes("name", "instructions")] = Field(
        description="One question's line, as a template holding {name} and {instructions}."
    )
    candidate_item: Annotated[NonEmpty, takes("id", "text")] = Field(
        description="One candidate's line, as a template holding {id}, its number from one, and {text}."
    )
    field: Annotated[NonEmpty, takes("name")] = Field(
        description="One field of the reply's shape, as a template holding {name}."
    )
    kinds: dict[CandidateKind, KindNouns] = Field(
        min_length=2,
        description="Each kind's nouns, by which the ask names a candidate and the batch, and the redraft paragraph the kept ones.",
    )
    questions: ScorerQuestions = Field(description="The yes-or-no questions per kind.")


class DraftPrompts(SetContract):
    """The words the draft pipeline puts to the models, prompts/draft.yaml at the repository root or the file --prompts names: the drafter's section and the scorer's.

    A run names the file by the sha256 of its bytes. The text of every key is the owner's as
    given.
    """

    model_config = ConfigDict(extra="forbid")

    what: ClassVar[str] = "a draft prompts file"

    drafter: DrafterPrompts = Field(
        description="The drafter's words and the frame around them."
    )
    scorer: ScorerPrompts = Field(
        description="The batched scorer's words and its questions."
    )

    @model_validator(mode="after")
    def templates_name_their_placeholders(self) -> Self:
        """Refuse a template whose placeholders are not exactly the ones declared beside it, by the template's place: every declared template of the file, the sections' included, read off the fields.

        Raises:
            RuleError: a template is ill-formed or names other placeholders, at its place.
        """

        for where, template, names in declared_templates(self):
            if placeholders(where, template) != names:
                raise RuleError(where, PromptReason.OTHER_PLACEHOLDERS)

        return self

    @model_validator(mode="after")
    def questions_named_once(self) -> Self:
        """Refuse a question name listed twice for one kind, which the scorer's answers, keyed by name, could not tell apart.

        Raises:
            RuleError: a name repeats in a kind's list, at the list's place.
        """

        lists = (
            (("scorer", "questions", "query"), self.scorer.questions.query),
            (("scorer", "questions", "fact"), self.scorer.questions.fact),
        )
        for where, questions in lists:
            names = [question.name for question in questions]
            if len(set(names)) != len(names):
                raise RuleError(where, PromptReason.NAME_AGAIN)

        return self

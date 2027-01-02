"""The records of the sessions script: a log's path in, one record per accepted reader turn out, under --tail a session's model; the format adapters, the relay patterns file, and what every record says it was read under."""

import uuid
from typing import Annotated, Literal, Self, get_args

from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    RootModel,
    model_validator,
)
from pydantic.json_schema import JsonDict

from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    ContractMeta,
    ContractRules,
    Reason,
    RuleError,
    Text,
    listed,
    refuse,
)
from thirdviewbench.contracts.root import (
    FormReason,
    ModelId,
    NonEmpty,
    Timestamp,
    WorkerPath,
)
from thirdviewbench.contracts.survey.run import ToolCall

# The reader-turn rule's version, bumped when the rule changes: which records are the reader's own
# turns, and which of the AI's texts and tool calls a span holds. The worker writes this one.
ReaderRule = Literal["2026-12-29.1"]
READER_RULE: ReaderRule = get_args(ReaderRule)[0]

# The form of any reader rule's version, the current one or an earlier one a stored record was
# written under: a date and a number, nothing else, so a record from before the rule still reads
# and a line names the rule as the current one or as earlier.
READER_RULE_FORM = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}\.[0-9]+$"
ReaderRuleForm = Annotated[str, Field(pattern=READER_RULE_FORM), TEXT_RULE]

# The format adapters of the sessions worker, packages/gateway/src/sessions.mts, which reads a log and writes its turns and tails, the
# worker's own --log-format choices and what every record it writes names: Claude Code's own logs, every marker of that
# harness in the adapter's table; a role-and-message JSONL, one record a line; Codex CLI's rollout files, that harness's own
# blocks in the adapter's table.
WorkerFormat = Literal["claude-code", "generic", "codex"]
WORKER_FORMATS: tuple[WorkerFormat, ...] = get_args(WorkerFormat)

# --log-format's values: the worker's formats, and staging, a tier root build wrote, which root draft reads in-process by
# its index lines and stored logs, the worker no part of it. Never sniffed or defaulted.
LogFormat = Literal[*get_args(WorkerFormat), "staging"]
LOG_FORMATS: tuple[LogFormat, ...] = get_args(LogFormat)

# The ends a stop reason reads a closing text into against its shape, each no report: each adapter's stop table, a
# StopTable below, names the words of its own harness that read to each, with the fact the survey counts by the word,
# and readers/adapters.py holds the tables to every end having a word in one of them.
ContradictingEnd = Literal["report_cut", "report_refused", "report_discarded"]

# How a session's AI work ended, read under --survey from its last reply's shape and stop reason, one rule over the
# three adapters: report, a non-blank text with no call after it, under a stop reason that contradicts nothing, the
# model's own ending or a word the format's table lists under no kind; report_without_stop_reason, such a text under a null,
# empty or absent reason; report_cut, such a text under a word the API calls cut, Claude Code's max_tokens,
# model_context_window_exceeded or server_timeout, codex's incomplete; report_refused, such a text under
# refusal, the model declined; report_discarded, such a text under a word the API says did not complete or to discard
# the response by, Claude Code's schema_enforcement_failed, codex's failed or cancelled; none of the three a report;
# open, a call, a blank text, a reply the API failed on or no reply last.
End = Literal[
    "report", "report_without_stop_reason", *get_args(ContradictingEnd), "open"
]

# A sha256 hex digest, as every content hash of the records is written.
SHA256 = r"^[0-9a-f]{64}$"

# The text grammar of each form the sessions worker holds a record to as well, which both runtimes decide by:
# pydantic renders it into the generated schema as the field's pattern, and Ajv enforces that text as written.
# The two parsers disagree outside it, so neither decides alone: datetime.fromisoformat admits a basic-format
# date, a week date and a comma fraction that ajv-formats refuses, and ajv-formats admits a lowercase z, a leap
# second and the year 0000 that datetime refuses.

# uuid.UUID's own spelling as a grammar, each digit of the nil uuid's text a lowercase hex digit: the grammar admits a text exactly when uuid.UUID reads it and spells it back unchanged.
UUID_FORM = (
    "^"
    + "-".join(f"[0-9a-f]{{{len(part)}}}" for part in str(uuid.UUID(int=0)).split("-"))
    + "$"
)


# A stored name a record keeps and no line renders: one token, or two with one space between, of
# letters, digits and a few marks; bounded. The audit's and the tune's own names are held to it.
WORD = r"^[A-Za-z0-9][A-Za-z0-9._:+-]*(?: [A-Za-z0-9._:+-]+)?$"
WORD_LENGTH = 64
Word = Annotated[str, Field(pattern=WORD, max_length=WORD_LENGTH), TEXT_RULE]

# A stop reason as the worker writes it on the tail and the survey reads it against the format's own table: the
# harness's vocabulary, one lowercase word of letters, digits and underscores, bounded, so a value of another shape is
# refused by the tail's position and reaches no record; a table's words are held to the same form.
STOP_WORD = r"^[a-z][a-z0-9_]*$"
STOP_WORD_LENGTH = 64
StopWord = Annotated[
    str, Field(pattern=STOP_WORD, max_length=STOP_WORD_LENGTH), TEXT_RULE
]


# The closed set of tokenizer names a record's reply_tokens is counted with: words, then tiktoken's
# encodings by name; a member prints, nothing else is a tokenizer.
TOKENIZERS = (
    "words",
    "gpt2",
    "r50k_base",
    "p50k_base",
    "p50k_edit",
    "cl100k_base",
    "o200k_base",
    "o200k_harmony",
)
TokenizerName = Literal[*TOKENIZERS]

# A sha256 as a figure a line may carry.
Sha256 = Annotated[str, Field(pattern=SHA256), TEXT_RULE]
# The namespace of a generic log's derived session key and of the turn uuids derived under generic and codex, fixed here and in packages/gateway/src/sessions/adapter.mts, so the scan and the worker derive one id for one turn.
GENERIC_NAMESPACE = uuid.UUID("3b4d7f2e-9c1a-4e8b-8d6f-5a2c1e0b9f47")

# How a pattern of the relay patterns file meets a turn's text: at its start, or anywhere in it.
PatternMatch = Literal["starts", "contains"]


class PatternReason(Reason):
    """Why an entry of the relay patterns file is refused beyond its shape."""

    AGAIN = "the same match and text as an earlier entry"


listed(PatternReason)


class RosterReason(Reason):
    """Why a stop table, or the adapters' set of them, is refused beyond its shape."""

    END_UNLISTED = "an end of contracts/sessions.py has no stop reason"
    WORD_TWICE = "a stop reason is listed under two readings"


listed(RosterReason)


class ContradictingStop(Contract):
    """A stop reason under which a closing text is no report: the end it reads to, the fact the survey counts by it, and the harness's own word on it."""

    model_config = ConfigDict(extra="forbid")

    end: ContradictingEnd = Field(
        description="The end a closing text reads to under the word."
    )
    fact: NonEmpty = Field(
        description="The fact the survey counts on a run whose closing text closed under the word."
    )
    documented: NonEmpty = Field(
        description="What the harness's own format says of the word: the ground for reading it as a contradiction."
    )


class StopTable(Contract):
    """One adapter's stop table, the form every reader's roster carries: the words of its harness under which a closing text is no report, and the words that leave the shape deciding.

    The worker's adapter reads the last usable reply's stop word against it for the session's end,
    and the survey counts the word's fact by the table of the format the tail was read under. A
    word in neither list, or any word under a format whose rows declare no stop reason, leaves the
    shape deciding and is counted by the word, so a word the table does not know is never a silent
    pass.
    """

    model_config = ConfigDict(extra="forbid")

    contradicting_stop_reasons: dict[StopWord, ContradictingStop] = Field(
        description=(
            "The stop reasons under which a closing text is no report, by the word as the harness spells it, each with "
            "the end it reads to, the fact the survey counts and the harness's own word on it."
        )
    )
    shape_deciding_stop_reasons: list[StopWord] = Field(
        description=(
            "The stop reasons that leave the reply's shape deciding, as the harness spells them, each a word the "
            "format documents as a finished reply or a turn the harness goes on with, so a report under one counts "
            "no fact. A null, an empty and an absent reason are the shape's too, a report under one counted as such."
        )
    )

    @model_validator(mode="after")
    def each_word_once(self) -> Self:
        """Refuse a table that lists one word under both readings, which the schema cannot say across the fields."""

        seen = set(self.contradicting_stop_reasons)
        for word in self.shape_deciding_stop_reasons:
            if word in seen:
                raise RuleError((), RosterReason.WORD_TWICE)

            seen.add(word)

        return self


# The prefix RFC 4122 puts before a uuid in a URN, which the worker takes off where a log's id enters.
URN_PREFIX = "urn:uuid:"


def uuid_text(value: str) -> str:
    """The text the worker writes for a log's id, lowercase and without the URN prefix, as uuidText in packages/gateway/src/sessions/adapter.mts spells it; the grammar then decides, so a spelling RFC 4122 allows is one id on both sides."""

    return value.lower().removeprefix(URN_PREFIX)


def lowercase_uuid(value: str) -> str:
    """The id as given, once uuid.UUID reads it and spells it back unchanged; refused by kind otherwise, the value in no line."""

    try:
        spelled = str(uuid.UUID(value))
    except ValueError:
        refuse(RuleError((), FormReason.NOT_A_UUID))

    if spelled != value:
        raise RuleError((), FormReason.NOT_A_UUID)

    return value


# Each form's value stays a str read by the standard library behind its grammar, with JSON Schema's own format
# beside the pattern so ajv-formats checks the calendar on the worker's side as datetime does here. pydantic's
# AwareDatetime would write .123Z as .123000Z and +00:00 as Z, the spellings the hand tiers and the tune's own
# stamps carry, and its UUID type would read upper case, braces, a bare hex run and a urn prefix as one id, so
# a record written back would change bytes and the text the worker and the scan key a turn by would not be the record's.

# A harness session id or a turn uuid as the records spell them: uuid.UUID's lowercase hyphenated spelling, the text the worker and the scan key a turn by; the store's session hash is contracts/root.py's SessionId, a sha256.
HarnessSessionId = Annotated[
    str,
    AfterValidator(lowercase_uuid),
    Field(json_schema_extra={"pattern": UUID_FORM, "format": "uuid"}),
    TEXT_RULE,
]


class SessionsRequest(Contract):
    """One session log to read, under the format the worker's --log-format names."""

    model_config = ConfigDict(extra="forbid")

    path: WorkerPath = Field(description="The log's path, absolute.")


class RelayPattern(Contract):
    """One entry of the relay patterns file: a literal text, never a regex, and where it sits in the turn's text, matched case-insensitively on the text each reader sees: the worker the trimmed whole text, the scan the marked prefix."""

    model_config = ConfigDict(extra="forbid")

    match: PatternMatch = Field(
        description="starts, the text opens the turn; contains, the text sits anywhere in it."
    )
    text: Annotated[str, Field(min_length=1), TEXT_RULE] = Field(
        description="The literal text, matched case-insensitively."
    )


class RelayPatternsFile(
    ContractRules, RootModel[list[RelayPattern]], metaclass=ContractMeta
):
    """The relay patterns file --relay-patterns names: a JSON list of entries, one per line as written, validated whole before any log is read. A turn an entry matches is a relay, no turn of the reader's; an empty list matches nothing."""

    @model_validator(mode="after")
    def each_entry_once(self) -> Self:
        """Refuse an entry that repeats an earlier one's match and text, case apart, which the schema cannot say across entries."""

        seen: set[tuple[PatternMatch, str]] = set()
        for index, entry in enumerate(self.root):
            key = (entry.match, entry.text.lower())
            if key in seen:
                raise RuleError((index,), PatternReason.AGAIN)

            seen.add(key)

        return self


class FilePatterns(Contract):
    """The relays were read under a --relay-patterns file, named by the sha256 of its bytes."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["file"] = Field(description="A patterns file.")
    sha256: Sha256 = Field(description="The sha256 of the file's bytes.")


class NoPatterns(Contract):
    """The relays were read under no patterns file: the adapter's structural rules alone. The exact fact of such a run, which the run writes itself, and no stand-in for a missing one."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["none"] = Field(description="No patterns file.")


# What a run reads its logs' relays under, as the worker and the scan write it: a file by its hash, or none.
RelayPatterns = Annotated[FilePatterns | NoPatterns, Field(discriminator="source")]


# The two things a turn under the user role is, of the survey's four kinds: the reader's own words, or a tool's result the harness logged there, which the survey's Message takes under that role.
TurnKind = Literal["human", "tool_result"]


def without_default(schema: JsonDict) -> None:
    """Drop a field's default from its schema: the generated TypeScript then reads the field as optional, so a worker run without --survey leaves it out, while the Python side still fills None and leaves it out of every dump."""

    schema.pop("default", None)


class TextBlock(Contract):
    """One text the AI wrote: the texts of one message, joined, up to a tool call."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["text"]
    text: Text = Field(description="The text as written.")


class ToolCalls(Contract):
    """The tools the AI called between two of its texts, or before the first or after the last: each call's name and its input as the log holds it, never a result."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["tools"]
    calls: list[ToolCall] = Field(
        min_length=1,
        description="The calls in the order made, the survey's own ToolCall: the tool_use block's name, and its input as the arguments, the object as the log holds it or the string, None where the block carries none.",
    )


class ApiErrorSkipped(Contract):
    """A reply the API failed on, skipped where it sat among the AI's texts, so a text that goes on after it reads as what it is."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["api_error"]


SpanItem = Annotated[
    TextBlock | ToolCalls | ApiErrorSkipped, Field(discriminator="kind")
]


class Turn(Contract):
    """One turn under the user role, the reader's own words or a tool's result the harness logged there, with the AI's span before it and the span after it up to the next turn."""

    model_config = ConfigDict(extra="forbid")

    session_id: HarnessSessionId = Field(
        description="The session's key: under claude-code the records' sessionId field, never the file name; under generic a uuid5 over the log's first record, the file's name no part of it; under codex the session_meta line's id."
    )
    path: Text = Field(description="The log's path, as the request named it.")
    log_sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The sha256 of the log's bytes as the worker read them, so a copy of the log published later is known to be the bytes this turn came from."
    )
    turn_index: int = Field(
        description="0-based count of the session's turns, the reader's and the tools' results alike."
    )
    uuid: HarnessSessionId = Field(
        description="The reader record's uuid under claude-code; under generic and codex a uuid5 over the session key, the record's line number and its text: one id on every read, in every copy, as the log grows."
    )
    timestamp: Timestamp | None = Field(
        description="The reader record's timestamp as the log spells it, RFC 3339's date-time read and never re-spelled; None for a generic row without one."
    )
    text: Text = Field(
        description="The turn's text, trimmed; under claude-code every system-reminder span stripped first, under codex a message holding a block of the harness's own no turn at all."
    )
    kind: TurnKind = Field(
        description="What the turn is under the user role, as the format reader tells them apart: the reader's own words, human, or a tool's result the harness logged there, tool_result. The draft stores it; the audit judges the human turns alone."
    )
    ai_before: list[SpanItem] = Field(
        description="The AI's span since the previous reader turn, oldest first: each text as a block, the tools called between texts as one item naming them, a reply the API failed on as a marker in its place; empty when none came."
    )
    ai_after: list[SpanItem] = Field(
        description="The AI's span after this turn, read the same way: up to the next reader turn, the next turn's span before it, or for the session's last turn the AI's work to the log's end, an open window a later copy of the log may extend."
    )
    reader_rule: ReaderRule = Field(
        description="The version of the reader-turn rule the log was read under. One per records.jsonl of the audit, which a run under another refuses to extend."
    )
    log_format: WorkerFormat = Field(
        description="The format adapter the log was read through, --log-format's value. One per records.jsonl of the audit, which a run under another refuses to extend."
    )
    relay_patterns: RelayPatterns = Field(
        description="The relay patterns the turn was kept under: the --relay-patterns file by its sha256, or none when no file was given. One per records.jsonl of the audit, which a run under another refuses to extend."
    )


class Tail(Contract):
    """What a session's turns cannot carry: the model of its last reply, and for a session with no accepted reader turn, which yields no turn, its whole AI span. One per session of a log, written after the log's turns under --tail."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["tail"]
    session_id: HarnessSessionId = Field(
        description="The session's key, as the log's turns carry it."
    )
    path: Text = Field(description="The log's path, as the request named it.")
    span: list[SpanItem] = Field(
        description="The session's whole AI span, read as a turn's spans are, when it has no accepted reader turn; empty for a session with turns, whose trailing work is the last turn's ai_after."
    )
    model: ModelId | None = Field(
        description="The model of the session's last reply the API answered, as its record names it, None when none came or that record names none."
    )
    reader_rule: ReaderRule = Field(
        description="The version of the reader-turn rule the log was read under."
    )
    log_format: WorkerFormat = Field(
        description="The format adapter the log was read through."
    )
    relay_patterns: RelayPatterns = Field(
        description="The relay patterns the log's turns were kept under."
    )
    end: End | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        json_schema_extra=without_default,
        description=(
            "Under --survey, how the session's AI work ended, by its last reply's shape and stop reason: report, a "
            "non-blank text with no call after it under a stop reason that contradicts nothing; "
            "report_without_stop_reason, such a text under a null, empty or absent reason; report_cut, such a text "
            "under a word its format's table calls cut, Claude Code's max_tokens, model_context_window_exceeded or "
            "server_timeout, codex's incomplete; report_refused, such a text under refusal; report_discarded, such a "
            "text under a word its table says to discard the response by, Claude Code's schema_enforcement_failed, "
            "codex's failed or cancelled, none of the three a report; open, a call, a blank text, a reply the API "
            "failed on or no reply last. Absent without the flag, and left out of every dump then."
        ),
    )
    wordless: int | None = Field(
        default=None,
        ge=0,
        exclude_if=lambda value: value is None,
        json_schema_extra=without_default,
        description="Under --survey, the records under the user role that carried no words and no tool result, which yield no turn; absent without the flag, and left out of every dump then.",
    )
    stop_reason: StopWord | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        json_schema_extra=without_default,
        description=(
            "Under --survey, the last usable reply's stop reason as the log spells it, when it is a non-empty string: "
            "the harness's own vocabulary and no stored value, which the survey reads against the stop table of the "
            "format the tail was read under for the run's facts, a word under neither reading counted by the word, so "
            "a stop word the table does not know is never a silent pass; absent under a null, empty or absent reason, "
            "under a format whose rows declare none, and without the flag."
        ),
    )
    incomplete_reason: StopWord | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        json_schema_extra=without_default,
        description=(
            "Under --survey, the Responses API's own word for why the last usable reply's output is incomplete, "
            "incomplete_details.reason as the log spells it, max_output_tokens among them: read by the codex adapter "
            "from the item beside its status, when the reply has a stop word and the reason is a non-empty string, "
            "and held to the stop word's form, so a value of another shape is refused by the tail's position and "
            "reaches no record; the survey counts it as a fact beside the word's. Absent under a reply without one, "
            "under a format that records none, and without the flag."
        ),
    )


class ReadingLine(Contract):
    """The first line of every run of the worker, written before any request: what it reads every log under, so a caller that hashed the patterns file itself refuses a run under other bytes before any record, records or none."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["reading"]
    reader_rule: ReaderRule = Field(
        description="The reader-turn rule the run reads under."
    )
    log_format: WorkerFormat = Field(
        description="The adapter the run reads every log through."
    )
    relay_patterns: RelayPatterns = Field(
        description="The patterns the run drops relays under: the file by the sha256 of the bytes the worker read, or none."
    )


class SessionsRecord(
    ContractRules, RootModel[ReadingLine | Turn | Tail], metaclass=ContractMeta
):
    """One line a run writes: its reading first, then a turn per turn under the user role, and under --tail a session's tail after its log's turns, told apart by the kind the reading and the tail carry."""


def generic_session_key(first_line: bytes) -> str:
    """A generic log's session key: a uuid5 under GENERIC_NAMESPACE over its first record, the first line that parses and passes the reader's contract, read as UTF-8 with replacement as the worker reads it, so a copy under any name is one session.

    The file's name is a label alone. Each reader keys on the first line its own contract passes:
    the worker refuses a log whole at a row its reading cannot take, so its first parsed record
    is that line, and the scan, which refuses a row and keeps the rest, keys on the first row
    that passes; a log with no such line has no record and no key, and is never a collision.

    Two logs whose first records are byte-identical, a shared settings or system line, derive one
    key. The rule for that case, decision 7's: growth is a prefix by record bytes in order, so a
    log whose records open another's is an earlier state of that session and the longer its
    latest; divergence is a collision, refused by position within one scan or walk, the position
    counting every log seen, never a silent merge; among a store's copies under one key, a record
    names its log by hash and rests on the copies of that log's line alone, a copy off every
    record's line set aside, as Lines in data/audit/records/cover.py states it. A collision refusal names
    positions, never a stored file name or hash; the file's name is printed only as given, as a
    label.

    Args:
        first_line: the log's first line that parses and passes, as every_line_of splits it, without its line feed; the worker refuses a log whose first line does not parse unless it is the last.
    """

    text = first_line.decode("utf-8", errors="replace")

    return str(uuid.uuid5(GENERIC_NAMESPACE, text))


def generic_turn_id(key: str, number: int, text: str) -> str:
    """A generic turn's uuid: a uuid5 under GENERIC_NAMESPACE over the session key, the row's 1-based line number and its text as written, each on its own line, so one turn keeps one id on every read, in every copy, and as the log grows.

    Args:
        key: the log's session key, generic_session_key's.
        number: the row's line number, counted from one.
        text: the row's text as the adapter joins it, before any trim.
    """

    return str(uuid.uuid5(GENERIC_NAMESPACE, f"{key}\n{number}\n{text}"))

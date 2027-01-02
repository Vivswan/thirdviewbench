"""The session logs as the scan reads them: each line under its format adapter's contract, a line outside it refused at its place and the rest kept, the key off the first line that passes, the reader's own turns by the adapter's rule.

Each line is parsed as JSON, whatever its spacing. The pack's scripts matched the raw bytes
`"type":"user"` and read nothing from a space-serialized log; the leaf does not depend on how
a log was serialized.
"""

import hashlib
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.scan import (
    NEWLINE_MARK,
    PREFIX_CHARS,
    Block,
    GenericLine,
    GenericReplyLine,
    GenericUserLine,
    LogLine,
    OtherLine,
    Usage,
    UserLine,
)
from thirdviewbench.contracts.sessions import (
    LogFormat,
    generic_session_key,
    generic_turn_id,
)
from thirdviewbench.readers.adapters import ADAPTERS
from thirdviewbench.readers.json_line import JsonLineError, every_line_of, loaded_json
from thirdviewbench.readers.strict_yaml import validated

# The Claude Code harness's reminder span, cut before a turn is read, as every script of the scan cut it: the claude-code adapter's rule.
SYSTEM_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)

# What opens a turn the Claude Code harness wrote in the reader's place: a tag, skipped as the scripts skipped it. The claude-code adapter's rule, so a generic turn the reader wrapped in a tag of their own stays a turn.
TAG_OPENER = "<"


@dataclass(frozen=True)
class ReaderLine:
    """A user line as the scan keeps it, whatever the format: its identity, whether the harness marked it meta, and its text as written."""

    uuid: str
    timestamp: str
    is_meta: bool
    text: str


@dataclass(frozen=True)
class ReplyLine:
    """An assistant line as the scan keeps it: its text as written, its context size, under generic the message id split replies join by, None under claude-code, and whether a tool call closed it, as the worker closes a reply at a tool call.

    A generic row with a call among its text is as many lines as the call splits it into, each at
    the row's context.
    """

    text: str
    context: int
    reply_id: str | None = None
    calls_tool: bool = False


# One turn of a log as the stage keeps it.
type Line = ReaderLine | ReplyLine


@dataclass
class ReadLog:
    """A log as read: its session key, None for a log no line of which parses and passes, which has no record and is no session, the sha256 of its bytes, its records as bytes in order, its user and assistant lines, the lines refused."""

    key: str | None
    sha256: str
    records: list[bytes] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)

    @property
    def session(self) -> str:
        """The key without a log's suffix, the session column of both tables, of a log with a key; a log with none has no line to put in them."""

        return "" if self.key is None else self.key.removesuffix(".jsonl")


@dataclass(frozen=True)
class ReaderTurn:
    """A turn the reader typed, as the walk reads it: its index among the log's turns, its uuid and timestamp, and its text as the adapter's rule yields it."""

    index: int
    uuid: str
    timestamp: str
    text: str


@dataclass(frozen=True)
class Neighbours:
    """What sits around a reader turn in its log: the nearest reply with text before it and after it, and the reader's next own turn."""

    before: ReplyLine | None
    after: ReplyLine | None
    next_reader: ReaderTurn | None


@dataclass(frozen=True)
class Reader:
    """One format adapter as the scan reads a log through it: the session key, the line contract, the kept lines a validated line yields, none for another kind and several for a reply split at a tool call, whether replies sharing an id join, the turn rule.

    The turn rule says which user lines are the reader's own turns and what text they yield.
    """

    log_format: LogFormat
    session_key: Callable[[Path, bytes], str]
    contract: type[LogLine | GenericLine]
    line_of: Callable[[object, int, str], list[Line]]
    joins_replies: bool
    reader_text: Callable[[ReaderLine], str | None]

    @property
    def keys_by_content(self) -> bool:
        """Whether the session key is derived from the log's content, so two logs can derive one and the prefix rule holds them: the adapter's flag."""

        return ADAPTERS[self.log_format].keys_by_content


def text_of(content: str | Sequence[Block | str] | None) -> str:
    """The text of a message's content: its string, or its text blocks and bare strings joined by line breaks, nothing for a message without either."""

    if content is None:
        return ""

    if isinstance(content, str):
        return content

    texts = []
    for block in content:
        if isinstance(block, str):
            texts.append(block)
        elif block.type == "text" and block.text is not None:
            texts.append(block.text)

    return "\n".join(texts)


def context_of(usage: Usage | None) -> int:
    """A reply's context size: the sum of its usage's three token fields, each zero when absent."""

    if usage is None:
        return 0

    read = usage.cache_read_input_tokens or 0
    written = usage.cache_creation_input_tokens or 0

    return (usage.input_tokens or 0) + read + written


def claude_code_key(path: Path, first_line: bytes) -> str:
    """A Claude Code log's session key: its file name, which that harness spells from the session id, so the tables' session is the id."""

    del first_line

    return path.name


def generic_key(path: Path, first_line: bytes) -> str:
    """A generic log's session key: the adapter's uuid5 over its first record, the first line that parses and passes the contract, the file name no part of it."""

    del path

    return generic_session_key(first_line)


def claude_code_line(root: object, number: int, key: str) -> list[Line]:
    """A validated Claude Code line as the scan keeps it: a user line with the identity the record carries, an assistant line, nothing for any other type."""

    del number, key
    if isinstance(root, UserLine):
        message = root.message
        content = message.content if message is not None else None
        return [ReaderLine(root.uuid, root.timestamp, root.is_meta, text_of(content))]

    if isinstance(root, OtherLine) and root.type == "assistant":
        message = root.message
        if message is None:
            return [ReplyLine("", 0)]

        return [ReplyLine(text_of(message.content), context_of(message.usage))]

    return []


def generic_line(root: object, number: int, key: str) -> list[Line]:
    """A validated generic row as the scan keeps it: a user row with the uuid derived over the session key, the line number and its text, an assistant row as the parts its tool calls split it into, nothing for any other kind."""

    if isinstance(root, GenericUserLine):
        content, _, _ = root.words()
        text = text_of(content)
        return [
            ReaderLine(generic_turn_id(key, number, text), root.timestamp, False, text)
        ]

    if isinstance(root, GenericReplyLine):
        content, reply_id, usage = root.words()
        return reply_parts(content, context_of(usage), reply_id)

    return []


def reply_parts(
    content: str | Sequence[Block | str] | None, context: int, reply_id: str | None
) -> list[Line]:
    """A reply row as the worker gathers it: the texts between its tool calls each one part, closed by the call after them, the text after the last call open for the next row sharing the id to join; every part at the row's context.

    The row's first part is kept when empty, a reply of no text closed by the call that opens the
    row, since that call closes the reply an earlier row left open, as the worker's does; a later
    part with no text adds nothing and is left out, as is the empty part a closing call leaves.
    """

    if not isinstance(content, list):
        return [ReplyLine(text_of(content), context, reply_id)]

    parts: list[Line] = []
    texts: list[str] = []
    for block in content:
        if isinstance(block, str):
            texts.append(block)
        elif block.type == "tool_use":
            if texts or not parts:
                parts.append(ReplyLine("\n".join(texts), context, reply_id, True))
            texts = []
        elif block.type == "text" and block.text is not None:
            texts.append(block.text)

    if texts or not parts:
        parts.append(ReplyLine("\n".join(texts), context, reply_id))

    return parts


def joined_text(first: str, second: str) -> str:
    """Two parts of one reply as one text: by one line break, an empty part adding nothing, as the worker joins texts."""

    return "\n".join(part for part in (first, second) if part != "")


def joined(lines: Sequence[Line]) -> list[Line]:
    """The lines with consecutive assistant lines sharing a message id joined into one reply, as the worker joins them: texts by one line break, an empty part adding nothing, the context the first part's that carries one, a tool call closing the reply."""

    kept: list[Line] = []
    for line in lines:
        last = kept[-1] if kept else None
        if (
            isinstance(line, ReplyLine)
            and isinstance(last, ReplyLine)
            and line.reply_id is not None
            and line.reply_id == last.reply_id
            and not last.calls_tool
        ):
            context = last.context if last.context > 0 else line.context
            kept[-1] = ReplyLine(
                joined_text(last.text, line.text),
                context,
                line.reply_id,
                line.calls_tool,
            )
            continue

        kept.append(line)

    return kept


def cut(text: str) -> str:
    """The text with the reminders cut and its ends stripped: a turn as the claude-code adapter reads it."""

    return SYSTEM_REMINDER.sub("", text).strip()


def claude_code_text(line: ReaderLine) -> str | None:
    """The claude-code adapter's rule for the reader's own turn: no line the harness marked meta, the reminders cut and the ends stripped, nothing empty, nothing opening with a tag."""

    if line.is_meta:
        return None

    text = cut(line.text)
    if text == "" or text.startswith(TAG_OPENER):
        return None

    return text


def generic_text(line: ReaderLine) -> str | None:
    """The generic adapter's rule for the reader's own turn: the text stripped, nothing empty, and no structural rule beyond, so a turn wrapped in a tag of the reader's own stays one."""

    text = line.text.strip()
    if text == "":
        return None

    return text


# The scan's claude-code reader and the worker's (packages/gateway/src/sessions/claude-code.mts) stay two tables on
# purpose: the worker drops sidechain records and the compaction summary outright, the scan keeps both in hits.tsv, the
# summary dropped at the pairs stage.
READERS: dict[LogFormat, Reader] = {
    "claude-code": Reader(
        "claude-code",
        claude_code_key,
        LogLine,
        claude_code_line,
        False,
        claude_code_text,
    ),
    "generic": Reader(
        "generic", generic_key, GenericLine, generic_line, True, generic_text
    ),
}


def read_log(path: Path, reader: Reader) -> ReadLog:
    """The user and assistant lines of the log at `path` under the reader's contract, in file order, a line that is no JSON or outside the contract refused at its number and left out, under the key the reader derives off the first line that passes.

    Raises:
        OSError: the log cannot be read.
    """

    data = path.read_bytes()
    numbered = list(every_line_of(data))
    read = ReadLog(None, hashlib.sha256(data).hexdigest(), [raw for _, raw in numbered])
    for number, raw in numbered:
        try:
            document = loaded_json(raw)
        except JsonLineError as error:
            read.refused.append(f"{number}: {error}")
            continue

        try:
            root = validated(document, reader.contract).root
        except RefusalError as error:
            read.refused.append(f"{number}: {error}")
            continue

        if read.key is None:
            read.key = reader.session_key(path, raw)
        read.lines.extend(reader.line_of(root, number, read.key))

    if reader.joins_replies:
        read.lines = joined(read.lines)

    return read


def marked_prefix(text: str) -> str:
    """The turn text's first PREFIX_CHARS characters as the hit list holds them: each line break NEWLINE_MARK and each tab a space, so the prefix is one cell."""

    head = text[:PREFIX_CHARS].replace("\r\n", "\n").replace("\r", "\n")

    return head.replace("\n", NEWLINE_MARK).replace("\t", " ")


def reader_turn(index: int, line: Line, reader: Reader) -> ReaderTurn | None:
    """The reader's own turn at a line, None for a reply or a user line the adapter's rule yields no text for."""

    if not isinstance(line, ReaderLine):
        return None

    text = reader.reader_text(line)
    if text is None:
        return None

    return ReaderTurn(index, line.uuid, line.timestamp, text)


def reader_turns(lines: Sequence[Line], reader: Reader) -> list[ReaderTurn]:
    """The reader's own turns of a log, in order."""

    turns = []
    for index, line in enumerate(lines):
        turn = reader_turn(index, line, reader)
        if turn is not None:
            turns.append(turn)

    return turns


def reply_among(lines: Sequence[Line], indices: Iterable[int]) -> ReplyLine | None:
    """The first reply with text at the indices, in their order, None when there is none."""

    for index in indices:
        line = lines[index]
        if isinstance(line, ReplyLine) and line.text.strip() != "":
            return line

    return None


def neighbours_of(lines: Sequence[Line], index: int, reader: Reader) -> Neighbours:
    """What sits around the reader turn at `index`: the reply before it and after it, each the nearest with text, and the reader's next own turn."""

    before = reply_among(lines, range(index - 1, -1, -1))
    after = reply_among(lines, range(index + 1, len(lines)))
    later = reader_turns(lines[index + 1 :], reader)
    next_reader = later[0] if later else None

    return Neighbours(before, after, next_reader)

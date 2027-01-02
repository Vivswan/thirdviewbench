"""Claude Code's session rows as the survey's turns, read by the sessions worker, the one reader of that format in this repository.

The worker is packages/gateway/src/sessions.mts under --log-format claude-code, driven here over a batch of logs and its records mapped into turns.

The audit and the draft stage read their logs through the same worker.

bun is a runtime of this repository, which the bootstrap and CI run, so the worker is at hand
wherever the survey runs. A batch of logs goes to one worker process through the
audit's door, data/audit/walk/walk.log_turns over workers.run_worker, under --tail and --survey: one tail
per session carrying how the session ended, the worker's one end rule over its three adapters, read
off the last reply's shape and its stop reason, and the wordless count, each call's arguments beside
its name, and a tool's result a turn of its own kind under the user role. Before a log is written,
each row's fields the worker reads are held to the shapes it reads them as, the tables ROW_FIELDS to
ORIGIN_FIELDS beside
the worker's own interfaces: a field the row lacks is not read, and one of another shape, a text under
message, a text under a tool_use block's input, a block that is no mapping, a tool_result whose content
is a mapping, is refused by the entry, the field and the kind through records.typed, where the worker
would read past it in silence or refuse the log by its exit code alone. Beyond the shapes, nothing of
the reading is redone here: the roster of the harness's markers lives in contracts/claude_code.py for
the worker, and the row table takes its flag key from it; a tail's stop word is counted by the stop
table of the format it was read under, the adapters' row in readers/adapters.py, so a codex tail
never meets Claude Code's words; one reader, one rule set. What the worker tolerates, a text block
without a text or a call without a name, the survey tolerates, and what it refuses, a log that fails
its rules, an id outside its form or a blank call name, is refused here by the row's position and the
worker's exit code, never its words, which may quote the log; a caller whose rows have no position
hands None for the row, and the refusal names the entry's position or the kind alone, the caller's own
place being the row's. Each log is written as JSON Lines under a temporary folder of this module's
own, removed once the worker answered, re-encoded with ASCII escapes from the row as it arrives,
decoded already, its repeated keys, escapes and number forms collapsed by the parse before this module
(a large integer survives it), so a lone surrogate reaches the worker as the row carries it and the
worker's rules decide on that, with the identities the worker keys a record by set where a row lacks them: one
session id per log, one uuid per row, a null timestamp; the stream-json key of a subagent's row is
not read, since the worker reads session files, where a subagent's rows carry isSidechain. The
worker's precedence among the flags is the worker's own, packages/gateway/src/sessions/claude-code.mts's,
pinned by packages/gateway/tests/sessions.test.ts, and is not restated here.
The words beside a tool result join the result's text, the harness's own; a call's arguments are
the input as the log wrote it, token for token. The mapping is exhaustive over the contract's kinds
and refuses one it does not read by position, so a kind admitted tomorrow is red until it is mapped.
"""

import contextlib
import tempfile
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import NoneType
from typing import assert_never, get_args

from thirdviewbench.contracts.audit import RefusedLog
from thirdviewbench.contracts.claude_code import CLAUDE_CODE_MARKERS
from thirdviewbench.contracts.refusal import Given, log_place, refuse
from thirdviewbench.contracts.sessions import (
    ApiErrorSkipped,
    ContradictingEnd,
    End,
    SpanItem,
    StopTable,
    Tail,
    TextBlock,
    ToolCalls,
)
from thirdviewbench.contracts.sessions import Turn as ReaderTurn
from thirdviewbench.contracts.survey.run import TurnKind
from thirdviewbench.data.audit.call.retry import Clock
from thirdviewbench.data.audit.walk.walk import Log, Read, Reading, log_turns
from thirdviewbench.data.survey.sources.records import (
    RowShapeError,
    Turn,
    placed,
    typed,
)
from thirdviewbench.readers.adapters import ADAPTERS
from thirdviewbench.readers.json_text import dumps
from thirdviewbench.retry import RETRY
from thirdviewbench.workers import SCRIPTS, WorkerError

# The sessions worker, and what every log goes to it under: the format, --tail for the session's end and the wordless count, --survey for the fields the survey reads.
SESSIONS_SCRIPT = SCRIPTS / "sessions.mts"
READING = Reading("claude-code")
SURVEY_FLAGS = ("--survey",)

# Where the worker's waits after a death sleep; a test shortens them, the retries too.
CLOCK = Clock()

# The identity keys the worker keys a record by, set here where a row lacks them.
SESSION_KEY = "sessionId"
UUID_KEY = "uuid"
TIMESTAMP_KEY = "timestamp"

# The namespace the minted identities hang under, so one log frames the same way in every run.
NAMESPACE = uuid.UUID("6f1d3a52-0b7e-4c21-9a5d-2e8f4b0c7d31")

# The problem recorded on a kept run with a user row that carried no words and no tool result, the tail's count.
WORDLESS = "entry without words"

# The problem recorded on a kept run whose rows yield no turn at all.
NO_TURNS = "no turns"

# The facts counted on a run from the tail: NO_STOP_REASON on a final report whose reply carried no stop reason, which its shape alone ends; the fact of the format's own stop table, by the word, on a stop reason that contradicts the closing text's shape.
NO_STOP_REASON = "final report with no stop reason"

# The ends a stop reason reads a closing text into, the contract's, none a report: a tail's end under any adapter's table is matched below, so an end added tomorrow ends no run without a line here.
CONTRADICTED = frozenset(get_args(ContradictingEnd))

# How the fact of a stop reason the format's table lists under neither reading opens, the word after it: the harness's
# own vocabulary, held to the contract's StopWord form on the tail, no stored value, so an unknown word is counted and
# never passed in silence. The harness's word for why the output is incomplete, codex's incomplete_details.reason,
# counts beside whatever the stop word counts, as the word, a colon and the reason, held to the same form.
STOP_REASON = "stop reason"

# The kind a tool result's turn tells beyond its user role.
RESULT_KIND: TurnKind = "tool_result"

# What a refusal says when the worker's runtime is not on the path; never a path of the machine's.
NO_RUNTIME = "bun, the runtime the sessions worker runs under, was not found"

# The fields the worker reads off a row and what sits under it, each with the shape it is read as, one
# type or the types it is read as one of: a field the row lacks is not read, and one of another shape
# is refused by the entry, the field and the kind. The identities, sessionId, uuid and timestamp, are
# held to the worker's own schema.
type Shape = type | tuple[type, ...]

# A content, under message, a tool_result block or a queued prompt: a text, or a list of blocks.
TEXT_OR_BLOCKS: tuple[type[str], type[list[object]]] = (str, list)

# The row's own fields; toolUseResult is read for its presence alone.
ROW_FIELDS: dict[str, Shape] = {
    "type": str,
    "isSidechain": bool,
    "isMeta": bool,
    "isCompactSummary": bool,
    CLAUDE_CODE_MARKERS.api_error_flag: bool,
}

# A message's fields beside its content.
MESSAGE_FIELDS: dict[str, Shape] = {
    "role": str,
    "id": str,
    "model": str,
    "stop_reason": (str, NoneType),
}

# A content block's fields by the block's type, as the worker reads them: a text block's text, a tool_use block's name and input; a block of another type, a thinking or a web search result, is passed over, its fields unread.
BLOCK_FIELDS: dict[str, dict[str, Shape]] = {
    "text": {"text": (str, NoneType)},
    "tool_use": {"name": str, "input": dict},
}

# The block type whose content the worker reads, a content again.
RESULT_BLOCK = "tool_result"

# A queued command's attachment beside its prompt and its origin, and the origin's own field.
ATTACHMENT_FIELDS: dict[str, Shape] = {"type": str, "commandMode": str, "isMeta": bool}
ORIGIN_FIELDS: dict[str, Shape] = {"kind": str}


@dataclass(frozen=True)
class Session:
    """A session read: its turns in order, the problems found, whether it ended, and the fact its end counts.

    The end is the worker's rule, the last reply's shape its stop reason can only contradict.
    Frozen and read by attribute, .turns, .problems, .ended and .facts, never unpacked.
    """

    turns: list[Turn]
    problems: tuple[str, ...]
    ended: bool
    facts: dict[str, int]


def entry_place(row: int | None, ordinal: int) -> str:
    """Where a refusal says an entry of the log is: the row where the caller counts one, then the entry by its 1-based position; the entry alone where the caller counts no row and its own place is the row's."""

    return f"entry {ordinal}" if row is None else f"row {row} entry {ordinal}"


def shaped_fields(
    record: Mapping[str, object], fields: Mapping[str, Shape], where: str, source: str
) -> None:
    """Each field of the record the worker reads held to its shape, where the record carries it.

    Raises:
        RowShapeError: a field is of another shape, by the place, the field and the kind.
    """

    for key, shape in fields.items():
        if key in record:
            typed(record[key], shape, f"{where} {key}", source)


def shaped_blocks(content: object, what: str, blocks: str, source: str) -> None:
    """A content held to the shape the worker reads it as: a text, or a list of blocks, each a mapping with a text type, the fields of its type of their shapes and a tool_result's content a content again.

    Args:
        content: the value under message.content, a tool_result block's content or an attachment's prompt.
        what: the content's place, for a refusal of the content itself.
        blocks: the place of its blocks, each named by its 1-based position after it.
        source: the source's name, for a refusal.

    Raises:
        RowShapeError: the content is neither text nor a list, a block is no mapping or a block's field is of another shape, by the place and the kind.
    """

    listed = typed(content, TEXT_OR_BLOCKS, what, source)
    if isinstance(listed, str):
        return

    for index, raw in enumerate(listed, 1):
        place = f"{blocks} {index}"
        block = typed(raw, dict, place, source)
        kind = None
        if "type" in block:
            kind = typed(block["type"], str, f"{place} type", source)

        shaped_fields(block, BLOCK_FIELDS.get(kind, {}), place, source)
        if kind == RESULT_BLOCK and "content" in block:
            shaped_blocks(
                block["content"], f"{place} content", f"{place} content block", source
            )


def shaped(entry: Mapping[str, object], where: str, source: str) -> None:
    """The entry's fields the worker reads, each held to the shape it is read as: the row's own, its message's and the message's content blocks, and a queued command's attachment, prompt and origin.

    Where the worker would read past a field of another shape in silence, a text under message
    yielding no turn, or refuse the log by its exit code alone, the refusal names the entry, the
    field and the kind, never the value.

    Raises:
        RowShapeError: a field is of another shape, by the entry's place, the field and the kind.
    """

    shaped_fields(entry, ROW_FIELDS, where, source)

    if "message" in entry:
        message = typed(entry["message"], dict, f"{where} message", source)
        shaped_fields(message, MESSAGE_FIELDS, f"{where} message", source)
        if "content" in message:
            shaped_blocks(
                message["content"],
                f"{where} message content",
                f"{where} content block",
                source,
            )

    if "attachment" in entry:
        attachment = typed(entry["attachment"], dict, f"{where} attachment", source)
        shaped_fields(attachment, ATTACHMENT_FIELDS, f"{where} attachment", source)
        if "prompt" in attachment:
            shaped_blocks(
                attachment["prompt"],
                f"{where} attachment prompt",
                f"{where} prompt block",
                source,
            )
        if "origin" in attachment:
            origin = typed(
                attachment["origin"], dict, f"{where} attachment origin", source
            )
            shaped_fields(origin, ORIGIN_FIELDS, f"{where} attachment origin", source)


def framed(
    rows: Sequence[object], source: str, row: int | None, ordinal: int
) -> list[dict[str, object]]:
    """The rows as the worker keys them: each a mapping of the shapes the worker reads, with a session id, a uuid and a timestamp where the row has none.

    The minted identities hang under the log's 1-based place in the batch, so one batch frames the
    same way in every run.

    Raises:
        RowShapeError: a row is no mapping, or a field the worker reads is of another shape, by the entry's position, the field and the kind.
    """

    session = str(uuid.uuid5(NAMESPACE, f"log {ordinal}"))
    entries = []
    for index, raw in enumerate(rows):
        place = entry_place(row, index + 1)
        entry = dict(typed(raw, dict, place, source))
        shaped(entry, place, source)
        entry.setdefault(SESSION_KEY, session)
        entry.setdefault(
            UUID_KEY, str(uuid.uuid5(NAMESPACE, f"log {ordinal} entry {index + 1}"))
        )
        entry.setdefault(TIMESTAMP_KEY, None)
        entries.append(entry)

    return entries


def written(
    logs: Sequence[Sequence[object]],
    source: str,
    rows: Sequence[int | None],
    folder: Path,
) -> list[Log]:
    """Each log written as one JSON Lines file under the folder, named for the walk by its place in the batch, never by a path or a row.

    Every character outside ASCII is an escape, so a lone surrogate the decoded row carries reaches
    the worker and the worker's own rules judge it.
    """

    prepared = []
    for ordinal, (entries, row) in enumerate(zip(logs, rows, strict=True), 1):
        path = folder / f"log-{ordinal}.jsonl"
        lines = [dumps(entry) for entry in framed(entries, source, row, ordinal)]
        path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        name = Given(f"log {ordinal}")
        prepared.append(Log(path, 1, name, name, ordinal, log_place(ordinal, 1)))

    return prepared


def item_turns(items: Sequence[SpanItem], source: str, row: int | None) -> list[Turn]:
    """The survey's turns of one AI span, in order: a text an assistant turn, the tools called one assistant turn of calls with the arguments as the log wrote them, a reply the API failed on no turn.

    Raises:
        RowShapeError: an item of a kind the contract admits and this mapping does not read, by the row where the caller counts one.
    """

    turns: list[Turn] = []
    for item in items:
        if isinstance(item, TextBlock):
            turns.append(("assistant", item.text, []))
        elif isinstance(item, ToolCalls):
            calls = [(call.name, call.arguments) for call in item.calls]
            turns.append(("assistant", "", calls))
        elif not isinstance(item, ApiErrorSkipped):
            raise RowShapeError(
                f"{source}: {placed(row, 'an AI span item of a kind the mapping does not read')}"
            )

    return turns


def user_turn(turn: ReaderTurn, source: str, row: int | None) -> Turn:
    """A turn under the user role as the worker tells it: the reader's own words a human turn, a tool's result a tool_result turn.

    Raises:
        RowShapeError: a kind the contract admits and this mapping does not read, by the row where the caller counts one.
    """

    if turn.kind == "human":
        return "user", turn.text, []

    if turn.kind == "tool_result":
        return "user", turn.text, [], RESULT_KIND

    raise RowShapeError(
        f"{source}: {placed(row, 'a turn of a kind the mapping does not read')}"
    )


def session_turns(
    turns: Sequence[ReaderTurn], tail: Tail, source: str, row: int | None
) -> list[Turn]:
    """One session's turns in order: the span before its first turn under the user role, then each such turn with the span after it, the spans the worker hands once each; a session with no such turn has its whole span on the tail."""

    if not turns:
        return item_turns(tail.span, source, row)

    out = item_turns(turns[0].ai_before, source, row)
    for turn in turns:
        out.append(user_turn(turn, source, row))
        out.extend(item_turns(turn.ai_after, source, row))

    return out


def stop_facts(
    table: StopTable, end: End, word: str | None, reason: str | None
) -> dict[str, int]:
    """The facts the stop reason counts by the format's own `table`, and the `reason` beside them: a contradicting word's fact where the end is one it contradicts, STOP_REASON with the word for one under neither reading, none otherwise.

    A contradicting word on a call or a blank text last left the run open and counts nothing, the
    fact being the closing text's; a word under neither reading counts whatever the end; no word
    and a shape-deciding word count nothing. The reason, the harness's own word for why the output
    is incomplete, counts beside the word's own fact as the word, a colon and the reason, and
    nowhere else.
    """

    if word is None or word in table.shape_deciding_stop_reasons:
        return {}

    contradicting = table.contradicting_stop_reasons.get(word)
    if contradicting is not None and end not in CONTRADICTED:
        return {}

    fact = f"{STOP_REASON} {word}" if contradicting is None else contradicting.fact
    if reason is None:
        return {fact: 1}

    return {fact: 1, f"{word}: {reason}": 1}


def end_of(tail: Tail | None) -> tuple[bool, dict[str, int]]:
    """Whether the run ended and the facts counted on it, from the end and the stop reason the tail read, the word judged by the stop table of the format the tail was read under.

    A report ends it, one without a stop reason with NO_STOP_REASON counted; a text a stop reason
    contradicted, cut, refused or discarded, is no end and counts the word's fact, the harness's
    reason for an incomplete output beside it when the tail carries one; an open span, no tail,
    or a tail read without the survey flag is no end. The stop reason read is the last usable
    reply's, as the end is.
    """

    if tail is None or tail.end is None:
        return False, {}

    facts = stop_facts(
        ADAPTERS[tail.log_format].stop_reasons,
        tail.end,
        tail.stop_reason,
        tail.incomplete_reason,
    )
    match tail.end:
        case "report":
            return True, facts
        case "report_without_stop_reason":
            return True, {**facts, NO_STOP_REASON: 1}
        case end if end in CONTRADICTED:
            return False, facts
        case "open":
            return False, facts
        case _:
            assert_never(tail.end)


def session_of(read: Read, source: str, row: int | None) -> Session:
    """The log as the survey reads it: every session's turns in order of first appearance, WORDLESS once when any tail counted a wordless row, NO_TURNS when nothing turned, and ended, with its fact, by the last tail's end.

    Raises:
        RowShapeError: a record of a kind the contract admits and this mapping does not read, by the row where the caller counts one.
    """

    for record in read.records:
        if not isinstance(record, ReaderTurn | Tail):
            raise RowShapeError(
                f"{source}: {placed(row, 'a worker record of a kind the mapping does not read')}"
            )

    turns = [record for record in read.records if isinstance(record, ReaderTurn)]
    tails = [record for record in read.records if isinstance(record, Tail)]
    out: list[Turn] = []
    for tail in tails:
        own = [turn for turn in turns if turn.session_id == tail.session_id]
        out.extend(session_turns(own, tail, source, row))

    problems: list[str] = []
    if any(tail.wordless for tail in tails):
        problems.append(WORDLESS)
    if not out:
        problems.append(NO_TURNS)

    ended, facts = end_of(tails[-1] if tails else None)

    return Session(out, tuple(problems), ended, facts)


def failed_at(
    error: WorkerError, prepared: Sequence[Log], rows: Sequence[int | None]
) -> int | None:
    """The row of the log the door lays the worker's death to, by the place the door named; the batch's first row for a failure the door laid to no log."""

    for log, row in zip(prepared, rows, strict=True):
        if error.log == log.place:
            return row

    return rows[0]


def sessions_of(
    logs: Sequence[Sequence[object]], source: str, rows: Sequence[int | None]
) -> list[Session]:
    """The logs read by one run of the sessions worker, each a Session in the logs' order, a log the worker wrote nothing for an empty one.

    Args:
        logs: the logs, each its rows as the file or the column holds them.
        source: the source's name, for a refusal.
        rows: each log's row, the figure a refusal names it by, in the logs' order; None for a log whose caller counts no row, so a refusal names the entry or the kind alone and the caller's own place is the row's.

    Raises:
        RowShapeError: a row is no mapping or a field the worker reads is of another shape, by the entry, the field and the kind;
            the worker refused a log, died past its retries or is not on the path, each by the log's row where the caller counts one and never a path or the worker's words.
    """

    read: dict[int, Session] = {}
    with tempfile.TemporaryDirectory(prefix="thirdviewbench-claude-code-") as folder:
        prepared = written(logs, source, rows, Path(folder))
        door = log_turns(
            prepared,
            SESSIONS_SCRIPT,
            READING,
            True,
            RETRY,
            CLOCK,
            threading.Event(),
            SURVEY_FLAGS,
        )
        # The door is closed on every path before the folder goes, so a mapping that raises leaves no requests file or worker behind it.
        try:
            with contextlib.closing(door):
                for handed in door:
                    if isinstance(handed, Read):
                        row = rows[handed.log.ordinal - 1]
                        read[handed.log.ordinal] = session_of(handed, source, row)
                    elif isinstance(handed, RefusedLog):
                        kind = f"the sessions worker refused the log, exit {handed.exit_code}"
                        raise RowShapeError(
                            f"{source}: {placed(rows[handed.log - 1], kind)}"
                        )
        except FileNotFoundError:
            refuse(RowShapeError(f"{source}: {placed(rows[0], NO_RUNTIME)}"))
        except WorkerError as error:
            kind = f"the sessions worker died, exit {error.code}"
            refuse(
                RowShapeError(
                    f"{source}: {placed(failed_at(error, prepared, rows), kind)}"
                )
            )

    empty = Session([], (NO_TURNS,), False, {})

    return [read.get(ordinal, empty) for ordinal in range(1, len(logs) + 1)]


def turns_of(entries: Sequence[object], source: str, row: int | None) -> Session:
    """One log read on its own, a worker run of its own: a caller with many logs reads them through sessions_of, one run for the batch.

    Args:
        entries: the session's rows, as the file or the column holds them.
        source: the source's name, for a refusal.
        row: the run's row, the figure a refusal names it by, or None where the caller counts no row and its own place is the row's: a refusal then names the entry or the kind alone.

    Raises:
        RowShapeError: as sessions_of raises, by the row where the caller counts one.
    """

    return sessions_of([entries], source, [row])[0]

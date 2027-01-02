"""The pipeline's input, behind three doors: session logs under the run's --log-format, every record under the source --source names, a survey's picks, and the queues artifact over the staged tiers and the personal logs.

The logs go through the sessions worker with its tails, each session's turns as the survey's
Run, scrubbed, hashed and counted. The picks come from the survey's atif store when the picks
folder holds one or --picks-atif names one, each pick's document found through the index by the
pick's run id and source id and held to the pick by the survey's hash, no row of the source
read; without a store each is re-read from its source at the revision the funnel records, through
the registry's reader, scrubbed the survey's way and matched by run id. The replies after the session's last reader turn are the last turn's ai_after,
the open window the worker flushes at the log's end. The personal tier's session model, the index
line's session_model, is the model of the session's last reply, which the tail brings. A pick's run
comes whole from its adapter, the session model the source records.
"""

import contextlib
import hashlib
import io
import re
import sys
import threading
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Literal, TextIO

from pydantic import BaseModel

from thirdviewbench.arguments import GivenFile, GivenFolder, placed_at, why
from thirdviewbench.contracts.atif import IndexLine
from thirdviewbench.contracts.build import (
    NamedAgenticSource,
    NamedChatSource,
    NamedSource,
    Picked,
    Queue,
    Queues,
)
from thirdviewbench.contracts.refusal import (
    Given,
    HouseRefusal,
    RefusalError,
    refuse,
    stored_detail,
)
from thirdviewbench.contracts.root import (
    SOURCE_ID,
    TIER_NAMES,
    Hash,
    Pillar,
    SessionId,
    TierName,
    is_blank,
)
from thirdviewbench.contracts.sessions import (
    LogFormat,
    SpanItem,
    Tail,
    TextBlock,
    ToolCalls,
    Turn,
)
from thirdviewbench.contracts.survey.declared import FileEntry, FolderEntry, GlobEntry
from thirdviewbench.contracts.survey.funnel import Funnel
from thirdviewbench.contracts.survey.hub import (
    DiskFiles,
    HubCommit,
    Revision,
)
from thirdviewbench.contracts.survey.run import (
    MessageRole,
    Run,
    ToolCall,
    TurnKind,
)
from thirdviewbench.contracts.survey.shortlist import Pick, Shortlist, ShortlistCaps
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.data.audit.call.parallel import say
from thirdviewbench.data.audit.call.retry import Clock, Notice, Retry
from thirdviewbench.data.audit.call.tokens import Counter
from thirdviewbench.data.audit.walk.walk import (
    Aside,
    Log,
    Read,
    Reading,
    log_turns,
)
from thirdviewbench.data.build.draft.logs import LogSet
from thirdviewbench.data.build.draft.records import (
    PickKind,
    RefusalWords,
    RefusedSession,
    identity,
)
from thirdviewbench.data.build.text.boilerplate import Seen, stripped_messages
from thirdviewbench.data.survey.outputs.atif_store import FOLDER, INDEX, SUFFIX, run_in
from thirdviewbench.data.survey.outputs.outputs import FUNNEL, SHORTLIST, SUMMARIES
from thirdviewbench.data.survey.rules.rules import key_of, message_tokens
from thirdviewbench.data.survey.sources.companion import with_companion
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats.claude_code import (
    SURVEY_FLAGS,
    end_of,
)
from thirdviewbench.data.survey.sources.formats.hub import (
    HUB_PREFIX,
    configure_hub,
    hub_client,
    located,
)
from thirdviewbench.data.survey.sources.records import (
    RECORDED,
    ExcludedRowError,
    Row,
    RowGroup,
    RowShapeError,
    Source,
    Waiting,
    domained,
    rendered_text,
    run_named,
    session_id,
)
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.data.survey.worker.scrub import Replacements
from thirdviewbench.data.survey.worker.worker import (
    read_row,
    scrubbed_run,
    session_model_of,
)
from thirdviewbench.readers.generic_logs import Versions, collision, record_lines
from thirdviewbench.readers.json_line import JsonLineError, lines_of, loaded_json
from thirdviewbench.readers.needles import Needles
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import is_folder_at, unread_kind


def reader_source(log_format: LogFormat, name: str) -> NamedAgenticSource:
    """The reader's own sessions as the personal tier's source under `name`, --source as given.

    The pillar and family of a terminal coding agent's sessions, their provenance, which names
    the adapter that read the logs and is no publication, and the private tier.
    """

    return NamedAgenticSource(
        pillar="coding",
        family="cli",
        source_url=(
            f"the reader's own session logs, read through the {log_format} adapter, "
            "published nowhere"
        ),
        license="private",
        tier="private",
        name=name,
        license_text=(
            "The reader's own sessions, provided with consent for the personal tier of this "
            "benchmark and never published."
        ),
    )


# One session of the reader's own logs is one task of its own kind: the logs name no benchmark task.
TASK_KIND = "session"

# The language the reader writes in; a hub source reads its own column.
LANGUAGE = "en"

# The two lists of the shortlist, each by the kind its picks take.
LISTS: tuple[PickKind, ...] = ("trajectory", "haystack")

# The fixed phrase for a shortlist's source the registry does not hold, since the stored name is the file's own.
UNREGISTERED = "an unregistered source"

# The flags whose files a line names by their role, never by a path, when a read of one fails.
QUEUES = "--queues"
STAGING = "--staging"


@dataclass(frozen=True, kw_only=True)
class Session:
    """One session as the pipeline takes it, whatever its source; every field by keyword, so a field added later never shifts a caller's positions.

    Attributes:
        id: the content hash after the scrub, the name its file takes in a tier and the key of its trajectory.
        source: the source the session is under, as the writer's record names it.
        run: the session as the survey's Run, after the scrub, its source id and session model on it.
        tokens: its length under the reference tokenizer, which the census and the estimate read, over the messages as the models read them; the writer's own line counts anew.
        seen: the session as the models read it, the stored messages through the boilerplate strip at the door, with the strip's count, which the record carries; within_budget recuts them under the run's cut.
        drafted: whether the pipeline drafts queries for it; False for a haystack pick, and under --sessions-only for every pick, written as a session with no trajectory.
        picked: where it was picked from under the picks input; None under the logs input.
        log: the log the session stood in under the logs door, which a pulled item of the personal tier is read again from; None at the other doors and for a staged session, read from its stored row at the estimate when selected and again at its pull.
        oversize: whether a message the cut never touches counts more than the run's threshold, so the session ends dropped at the budget before any call.
    """

    id: SessionId
    source: NamedSource
    run: Run
    tokens: int
    seen: Seen
    drafted: bool = True
    picked: Picked | None = None
    log: Log | None = None
    oversize: bool = False


@dataclass(frozen=True)
class LogsInput:
    """The logs door as the command line gives it: the adapter every log is read through, --log-format with its patterns file, the source every record is under, --source as given, and the set of logs.

    Attributes:
        reading: the adapter and the patterns file, the sessions worker's two flags.
        source: the source's name, which the records, the index lines and the refusals carry.
        logs: the set's three forms as the line gives them, which the census discovers once.
    """

    reading: Reading
    source: str
    logs: LogSet


@dataclass(frozen=True)
class PicksInput:
    """The picks input as the command line gives it: the survey's output folder, the license file, the hub cache root and token, the registry the shortlist's source is looked up in, and the atif folder when it lies outside the survey's.

    A test replaces the registry with a source reading files on disk.

    Attributes:
        folder: --picks, as given and as a path.
        license: --license, as given and resolved.
        cache: the hub cache root, --cache or the environment's, None to stream.
        hub_token: the bearer token --hf-token-env's variable holds, None for an anonymous read.
        sources: the registry, by name: the public one, or the public one merged with each --sources-dir registry in order, through the survey's own loader.
        sources_dirs: --sources-dir, each as given, in order, for the report; empty for the public registry alone.
        sessions_only: --sessions-only, every pick of both lists written as a session line with no trajectory and no call.
        atif: --picks-atif, the survey's atif folder when it lies outside the picks folder, as given and as a path; None for the picks folder's own, or the scan without one.
    """

    folder: GivenFolder
    license: GivenFile
    cache: Path | None = None
    hub_token: str | None = None
    sources: Mapping[str, Source] = field(default_factory=lambda: SOURCES)
    sources_dirs: tuple[str, ...] = ()
    sessions_only: bool = False
    atif: GivenFolder | None = None


# What a pick and a summary share of a run's identity:
# the raw session hash, the source id, the task hash, the session model, the repo hash, the task kind and the language: every field the shortlist's rank tells rows apart by, and the run's id in its source.
type Identity = tuple[str, str, str, str | None, str | None, str, str]


def run_identity(row: Pick | RunSummary) -> Identity:
    """The run's identity as a pick and a summary line both carry it, read off either, so the two meet under one key."""

    return (
        row.raw_session_sha256,
        row.source_id,
        row.task_sha256,
        row.session_model,
        row.repo_sha256,
        row.task_kind,
        row.language,
    )


@dataclass(frozen=True)
class Summarized:
    """What the summaries give a pick's identity: the facts of the scrubbed run its one summary line stores, which a document of the store must carry to be the pick's.

    Attributes:
        task: the task after the scrub, as the summary stores it.
        repository: the repository after the scrub, None for a run with none.
        task_kind: what kind of task the run attempted.
        language: the programming or natural language.
        domain: the research run's domain, None under the other pillars.
    """

    task: str
    repository: str | None
    task_kind: str
    language: str
    domain: str | None


@dataclass(frozen=True)
class Wanted:
    """One pick as the door looks for it: the whole provenance record its line would carry, whose canonical hash is the pick's identity, with the run's id in the source on it, and the summary's facts of the run.

    The run's id narrows the rows scrubbed and finds the pick's documents in the store; the
    summary's facts tell the pick's document from another row's under one run.
    """

    picked: Picked
    summary: Summarized

    @property
    def identity(self) -> str:
        """The pick's identity, the provenance record's hash: what a written line settles and a resume holds to."""

        return self.picked.identity

    @property
    def raw_session_sha256(self) -> str:
        """The run's id, the session's content hash after the scrub."""

        return self.picked.raw_session_sha256

    @property
    def kind(self) -> PickKind:
        """The list the pick stands in."""

        return self.picked.kind

    @property
    def source_id(self) -> str:
        """The run's id in the source, as the pick names it and its summary line holds it."""

        return self.picked.source_id

    @property
    def task_sha256(self) -> str:
        """The task's key, as the summaries hold it."""

        return self.picked.task_sha256

    @property
    def session_model(self) -> str | None:
        """The session model, as the summaries hold it."""

        return self.picked.session_model

    @property
    def repo_sha256(self) -> str | None:
        """The repository's key, as the summaries hold it."""

        return self.picked.repo_sha256


@dataclass(frozen=True)
class Store:
    """The survey's atif store under the picks folder, which the door reads the picks from in place of the source's rows.

    Attributes:
        folder: the store's folder, --picks-atif or the picks folder's atif.
        identity: the store's identity, the sha256 of index.jsonl's bytes, which names every document by its own hash; the report's picks settings carry it beside the revision.
        documents: per run id and source id, the hashes of the run's documents, each a file's stem as the index names it: one, or more where the survey wrote one run under two slots.
    """

    folder: Path
    identity: Hash
    documents: Mapping[tuple[str, str], Sequence[Hash]]


@dataclass(frozen=True)
class Picks:
    """The picks input read whole: the source with its entries at the funnel's revision, the source block every line carries, the picks, the caps, the revision, the license text's hash, the hub's cache and token, and the survey's atif store.

    Attributes:
        source: the registry's source, its entries at the revision.
        named: the source block every line of the source carries.
        wanted: every pick, the trajectory list's first.
        caps: the caps the shortlist was picked under.
        revision: the upstream the picks are re-read at, as funnel.json records it.
        license: the sha256 of the license text's bytes.
        cache: the hub cache root, None to stream.
        hub_token: the bearer token, None for an anonymous read.
        sources_dirs: --sources-dir, each as given, in order, which the report's picks settings record.
        sessions_only: whether every pick, the trajectories list's included, is written as a session line with no trajectory and no call.
        store: the survey's atif store, which the picks are read from; None for a folder without one, whose picks are re-read from the source.
    """

    source: Source
    named: NamedSource
    wanted: tuple[Wanted, ...]
    caps: ShortlistCaps
    revision: Revision
    license: str
    cache: Path | None
    hub_token: str | None
    sources_dirs: tuple[str, ...] = ()
    sessions_only: bool = False
    store: Store | None = None

    def count(self, kind: PickKind) -> int:
        """The picks of one list."""

        return sum(1 for wanted in self.wanted if wanted.kind == kind)


def message_document(
    role: MessageRole, text: str, kind: TurnKind, calls: Sequence[ToolCall] = ()
) -> dict[str, object]:
    """One message as the contract reads it, each call's name and its arguments as the worker read them off the log; a turn read from the reader's own log is recorded."""

    return {
        "role": role,
        "text": text,
        "tool_calls": [
            {"name": call.name, "arguments": call.arguments} for call in calls
        ],
        "kind": kind,
        "provenance": RECORDED,
    }


def messages_of(span: Sequence[SpanItem]) -> list[dict[str, object]]:
    """The AI's span as message documents: a text block an assistant message, the tools called between texts an assistant message of those calls, each with its arguments as the worker read them off the log, a reply the API failed on nothing."""

    messages = []
    for item in span:
        if isinstance(item, TextBlock):
            messages.append(message_document("assistant", item.text, "assistant"))
        elif isinstance(item, ToolCalls):
            messages.append(message_document("assistant", "", "assistant", item.calls))

    return messages


def run_of(turns: Sequence[Turn], tail: Tail, task: str, source: str) -> Run:
    """One Claude Code session as the survey's Run under `source`, --source as given, read through the contract's renderer.

    Each turn under the user role comes after the AI's span before it, with the kind the worker
    read, the reader's own words human and a tool's result tool_result; the last turn's span after
    it comes last; `task` is the first human turn's words, the model of the last reply the agent
    model, None when the tail names none, and the end the tail's, the worker's one rule over its
    adapters, with the fact it counts.

    Raises:
        RowShapeError: a message outside the contract, named by its place and never by its words or a call's arguments.
    """

    messages: list[dict[str, object]] = []
    for turn in turns:
        messages.extend(messages_of(turn.ai_before))
        messages.append(message_document("user", turn.text, turn.kind))
    messages.extend(messages_of(turns[-1].ai_after))
    ended, facts = end_of(tail)

    return run_named(
        source,
        None,
        source=source,
        source_id=tail.session_id,
        pillar="coding",
        session_model=tail.model,
        repository=None,
        task=task,
        task_kind=TASK_KIND,
        language=LANGUAGE,
        verifiable=False,
        resolved=None,
        ended=ended,
        end_kind="final_report",
        messages=messages,
        facts=facts,
    )


def unfit(
    session_id: str, turns: Sequence[Turn], model: str | None
) -> RefusalWords | None:
    """Why the session cannot be a Run under the contract, found at the door instead of raised from it, or None when it can be built.

    A session id outside the writer's pattern fails the index line's contract after every paid
    call; an opening turn blank under the contract's rule, which the worker's trim keeps, and a
    blank model, which the Run's contract refuses, would each raise and end the run over every
    session beside it.
    """

    if is_blank(session_id):
        return "the session id is blank"

    if re.fullmatch(SOURCE_ID, session_id) is None:
        return "the session id holds a control character"

    if is_blank(turns[0].text):
        return "the opening turn is blank"

    if model is not None and is_blank(model):
        return "the last reply names a blank model"

    return None


def runs_of(
    records: Iterable[Turn | Tail], source: str, needles: Needles | None = None
) -> Iterator[Run | RefusedSession]:
    """Each session of one log with a human turn as a Run under `source`, in order of first appearance: its turns gathered, its tail read after them for the model; a session that cannot be a Run handed back as refused.

    A session with no human turn, none at all or tools' results alone, has no task and passes in
    silence: it is no session for the benchmark.
    """

    turns: dict[str, list[Turn]] = {}
    tails: dict[str, Tail] = {}
    for line in records:
        if isinstance(line, Turn):
            turns.setdefault(line.session_id, []).append(line)
        else:
            tails[line.session_id] = line

    for source_id, tail in tails.items():
        gathered = turns.get(source_id)
        human = [turn for turn in gathered or [] if turn.kind == "human"]
        if not human:
            continue

        reason = unfit(source_id, human, tail.model)
        if reason is not None:
            yield RefusedSession(source_id=identity(source_id, needles), reason=reason)
            continue

        try:
            yield run_of(gathered or [], tail, human[0].text, source)
        except RowShapeError as error:
            yield RefusedSession(
                source_id=identity(source_id, needles),
                reason="a turn is outside the contract",
                place=place_refused(error),
            )


def replied(seen: Seen) -> bool:
    """Whether the session holds a usable reply as the models read it, an assistant message with non-blank text or a tool call with a non-blank name, judged after the scrub and the strip.

    A span of API failures, of thinking alone, of whitespace, of an answer or a tool name the
    scrub removed, or of a harness marker alone, which the strip removed, holds none.
    """

    return any(
        message.role == "assistant"
        and (
            not is_blank(rendered_text(message))
            or any(not is_blank(call.name) for call in message.tool_calls)
        )
        for message in seen.turns
    )


def refused_after_scrub(run: Run, seen: Seen) -> RefusalWords | None:
    """Why every paid call on the scrubbed session would be wasted, or None when none would.

    No usable reply to ask about as the models read the session, or no model on the last reply
    of an agentic session, which the index line's contract refuses after the calls. A chat run
    records no model by contract, so the rule holds under the agentic setting alone.
    """

    if not replied(seen):
        return "the session holds no reply"

    if run.setting == "agentic" and run.session_model is None:
        return "the last reply names no model"

    return None


def place_refused(error: ValueError) -> str | None:
    """The place the refusal names, a key by its position and never its text.

    Read from the house refusal itself, whichever of its classes it is, and never from a cause,
    since a house refusal is raised from none; None for a refusal that names no place, or a
    library's error.
    """

    if isinstance(error, HouseRefusal):
        return error.place

    return None


def session_of(
    raw: Run,
    source: NamedSource,
    scrub: Replacements,
    counter: Counter,
    scaffold: Replacements = (),
    declared: Callable[[Run], tuple[str | None, bool]] | None = None,
    needles: Needles | None = None,
) -> Session | RefusedSession:
    """The run after the scrub, under its source, named by its content and counted, or the session refused.

    The id is the hash of the id bytes, the tokens the count under the reference tokenizer. The
    scrub applies the private list and the source's own scaffold strings, `scaffold`, as the survey
    does, so a pick hashes to its summary's run id; `declared`, the picks door's, names the agent
    model as the summary does after the scrub, the registry's declared one for an agentic run
    naming none. The session is refused when the scrub left it outside the contract, the place
    named and nothing of the survey's words, which carry the source and the row, or when no paid
    call on it could be of use.
    """

    try:
        run, _ = scrubbed_run(raw, scaffold, scrub, "a record")
    except ValueError as error:
        return RefusedSession(
            source_id=identity(raw.source_id, needles),
            reason="the scrub left a field outside the contract",
            place=place_refused(error),
        )

    if declared is not None:
        model, _ = declared(run)
        if model != run.session_model:
            run = run.model_copy(update={"session_model": model})

    seen = stripped_messages(run.messages)
    reason = refused_after_scrub(run, seen)
    if reason is not None:
        return RefusedSession(source_id=identity(run.source_id, needles), reason=reason)

    return Session(
        id=session_id(run.messages),
        source=source,
        run=run,
        tokens=sum(message_tokens(seen.turns, counter)),
        seen=seen,
    )


@dataclass(frozen=True)
class Intake:
    """What the logs door takes every session in through: the replacement list the scrub applies, the counter its tokens are counted under, and the needle file its refusals name their ids through."""

    scrub: Replacements
    counter: Counter
    needles: Needles | None


def sessions_in(
    logs: Sequence[Log],
    sessions_script: Path,
    given: LogsInput,
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
    intake: Intake,
) -> Iterator[Session | Aside | RefusedSession]:
    """Every session with a reader turn the door lets through in `logs`, one log at a time through the sessions worker under the logs input's reading, scrubbed and named, each under its source.

    The worker runs with its tails and their ends. The call is the census's whole walk, or a
    pulled item's one log read again.

    What the walk hands back on the way comes too: a log the worker refused, a notice of a run
    that died, and a session the door refused before any call.

    Raises:
        ValueError: the worker read the patterns file as other bytes than the command hashed, or under generic a log shares an earlier log's session key with other content.
    """

    reading, source = given.reading, given.source
    walk = log_turns(
        logs, sessions_script, reading, True, retry, clock, stop, SURVEY_FLAGS
    )
    named = reader_source(reading.log_format, source)
    versions = Versions()
    for handed in walk:
        if not isinstance(handed, Read):
            yield handed
            continue

        if reading.keys_by_content and any(
            isinstance(record, Turn) for record in handed.records
        ):
            refuse_collision(handed, versions, handed.log.ordinal)
        for raw in runs_of(handed.records, source, intake.needles):
            if isinstance(raw, RefusedSession):
                yield raw
                continue

            handed_session = session_of(
                raw, named, intake.scrub, intake.counter, needles=intake.needles
            )
            if isinstance(handed_session, Session):
                handed_session = replace(handed_session, log=handed.log)
            yield handed_session


def refuse_collision(handed: Read, versions: Versions, ordinal: int) -> None:
    """Hold the log, the `ordinal`th log of the walk counting every log seen, to the prefix rule over the keys met: its records read off its bytes.

    Raises:
        ValueError: the log cannot be read, by its ordinal and the kind, or shares a session key with an earlier log of the walk with other content, by both ordinals.
    """

    try:
        lines = record_lines(handed.log.path.read_bytes())
    except OSError as error:
        refuse(ValueError(f"log {ordinal} of the walk: {unread_kind(error)}"))

    for session in {r.session_id for r in handed.records if isinstance(r, Turn)}:
        earlier = versions.met(session, lines, ordinal)
        if earlier is not None:
            raise ValueError(collision(ordinal, earlier))


def named_source(source: Source, license_text: str) -> NamedSource:
    """The source block every line of the source carries: the tier's record as the registry states it, the source's name as its folder under sources/, and the license text as given."""

    record = source.record.root
    fields = {**record.model_dump(), "name": source.name, "license_text": license_text}
    if record.setting == "chat":
        return NamedChatSource(**fields)

    return NamedAgenticSource(**fields)


def survey_file[Record: BaseModel](
    folder: GivenFolder,
    name: str,
    record: type[Record],
) -> Record:
    """The survey's file of that name under the folder, read whole under its contract, as --refilter reads it, every line about it naming the file by the folder's spelling as given.

    Raises:
        ValueError: the file is no JSON or outside its contract, named by the first problem's place and kind, never its text.
        OSError: the file cannot be read, placed as the folder spelt it.
    """

    place = folder.as_given(name)
    with placed_at(place):
        data = (folder.path / name).read_bytes()

    try:
        document = loaded_json(data)
        return validated(document, record)
    except JsonLineError as error:
        refuse(ValueError(f"{place}: {error}"))
    except RefusalError as error:
        refuse(ValueError(f"{place}: {stored_detail(error)}"))


def summarized_of(
    folder: GivenFolder, identities: Collection[Identity]
) -> tuple[dict[Identity, Summarized], frozenset[Identity]]:
    """Per picked identity, the scrubbed run's facts of its summary line, every line of summaries.jsonl read under its contract first; beside it the identities two lines of other facts stand under, which no door can tell apart.

    Raises:
        ValueError: a line is no JSON or outside its contract, named by the file as the folder spelt it, the line and the first problem's place and kind, never its text.
        OSError: the file cannot be read, placed as the folder spelt it.
    """

    place = folder.as_given(SUMMARIES)
    with placed_at(place):
        data = (folder.path / SUMMARIES).read_bytes()

    found: dict[Identity, Summarized] = {}
    twice: set[Identity] = set()
    for number, raw in lines_of(data):
        try:
            summary = validated(loaded_json(raw), RunSummary)
        except JsonLineError as error:
            refuse(ValueError(f"{place}: line {number}: {error}"))
        except RefusalError as error:
            refuse(ValueError(f"{place}: line {number}: {stored_detail(error)}"))

        identity = run_identity(summary)
        if identity not in identities:
            continue

        summarized = Summarized(
            summary.task,
            summary.repository,
            summary.task_kind,
            summary.language,
            summary.domain,
        )
        if found.setdefault(identity, summarized) != summarized:
            twice.add(identity)

    return found, frozenset(twice)


def license_text_of(license: GivenFile) -> str:
    """--license's text, whole, as every line's license_text.

    Raises:
        ValueError: the file is no UTF-8 or blank, named as the operator gave it.
        OSError: the file cannot be read, placed as its name.
    """

    with placed_at(license.name):
        data = license.path.read_bytes()

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        refuse(ValueError(f"{license.name}: not UTF-8"))

    if is_blank(text):
        raise ValueError(f"{license.name}: blank")

    return text


def entries_at(
    source: Source, revision: Revision, place: str = FUNNEL
) -> tuple[FileEntry | FolderEntry | GlobEntry, ...]:
    """The source's declared entries as the door reads them at the funnel's revision: every primary hub location at the recorded commit, whatever the registry pins today, entries on disk as given, and a companion entry as declared.

    A companion entry's path is the companion repository's own, which the primary reader never
    opens, so no revision is written into it.

    Raises:
        ValueError: a commit over entries on disk, which have none, named by the funnel's place and the field.
    """

    match revision:
        case DiskFiles():
            return source.entries
        case HubCommit(commit=commit):
            pass

    entries = []
    for entry in source.entries:
        if entry.repository == "companion":
            entries.append(entry)
            continue

        if not entry.path.startswith(HUB_PREFIX):
            raise ValueError(
                f"{place}: revision: a commit, which the source's files on disk cannot be read at"
            )

        hub = located(entry.path)
        at_commit = replace(hub, revision=commit).to_uri()
        entries.append(entry.model_copy(update={"path": at_commit}))

    return tuple(entries)


def wanted_of(
    shortlist: Shortlist,
    summarized: Mapping[Identity, Summarized],
    twice: Collection[Identity],
    place: str,
    source: str,
    revision: Revision,
) -> tuple[Wanted, ...]:
    """Every pick of the two lists as the provenance record its line would carry, under `source` at `revision`, with the run's facts the summaries give its identity, the source id part of that identity, the trajectory list's first.

    Raises:
        ValueError: a pick names a run the summaries do not hold under its identity, or one they hold twice with other facts, `twice`, or shares its provenance record with an earlier pick; by the shortlist's place, its list and its position.
    """

    lists = {
        "trajectory": shortlist.trajectory_candidates.picks,
        "haystack": shortlist.haystack_candidates.picks,
    }
    wanted = []
    seen: set[str] = set()
    for kind in LISTS:
        picks = lists[kind]
        for position, pick in enumerate(picks, 1):
            identity = run_identity(pick)
            summary = summarized.get(identity)
            if summary is None:
                raise ValueError(
                    f"{place}: {kind} pick {position} of {len(picks)}: "
                    f"{SUMMARIES} holds no run under its identity"
                )

            if identity in twice:
                raise ValueError(
                    f"{place}: {kind} pick {position} of {len(picks)}: "
                    f"{SUMMARIES} holds two runs of other facts under its identity"
                )

            picked = Picked(
                source=source,
                raw_session_sha256=pick.raw_session_sha256,
                task_sha256=pick.task_sha256,
                repo_sha256=pick.repo_sha256,
                session_model=pick.session_model,
                source_id=pick.source_id,
                kind=kind,
                revision=revision,
            )
            if picked.identity in seen:
                raise ValueError(
                    f"{place}: {kind} pick {position} of {len(picks)}: "
                    "another pick shares its provenance record"
                )

            seen.add(picked.identity)
            wanted.append(Wanted(picked, summary))

    return tuple(wanted)


def atif_folder(given: PicksInput) -> GivenFolder | None:
    """The survey's atif folder the picks are read from: --picks-atif as given, else the picks folder's own atif when it holds one, else None, for the scan.

    Raises:
        OSError: the picks folder's atif cannot be probed, placed as the folder spelt it.
    """

    if given.atif is not None:
        return given.atif

    folder = given.folder.path / FOLDER
    place = given.folder.as_given(FOLDER)
    with placed_at(place):
        present = is_folder_at(folder)
    if not present:
        return None

    return GivenFolder(Given(place), folder)


def store_of(atif: GivenFolder, source: str, pillar: Pillar) -> Store:
    """The survey's atif store, held to the picks' source: the index read whole, each line under its contract and naming the source and its pillar, the runs' documents by run id and source id in the index's order, and the folder's identity.

    Raises:
        ValueError: an index line is no JSON or outside its contract, or names another source than the shortlist's or another pillar than the source's; by the index's place as the folder spelt it, the line and the kind, never a value.
        OSError: the index cannot be read, placed as the folder spelt it.
    """

    place = atif.as_given(INDEX)
    with placed_at(place):
        data = (atif.path / INDEX).read_bytes()

    documents: dict[tuple[str, str], list[Hash]] = {}
    for number, raw in lines_of(data):
        try:
            line = validated(loaded_json(raw), IndexLine)
        except JsonLineError as error:
            refuse(ValueError(f"{place}: line {number}: {error}"))
        except RefusalError as error:
            refuse(ValueError(f"{place}: line {number}: {stored_detail(error)}"))

        if line.source != source:
            raise ValueError(
                f"{place}: line {number}: another source than the shortlist's"
            )

        if line.pillar != pillar:
            raise ValueError(
                f"{place}: line {number}: another pillar than the source's"
            )

        listed = documents.setdefault((line.raw_session_sha256, line.source_id), [])
        if line.hash not in listed:
            listed.append(line.hash)

    return Store(atif.path, hashlib.sha256(data).hexdigest(), documents)


def read_picks(given: PicksInput) -> Picks:
    """The picks input read and validated whole before any write: the three files under their contracts, the source with its entries at the funnel's revision, every pick's source id by its identity, the atif store's index, and the license text.

    Raises:
        ValueError: a file is no JSON or outside its contract, by its place, a position and the kind; the shortlist names a source neither the public registry nor a --sources-dir registry holds, or one the funnel does not name;
            a pick the summaries do not hold; a revision no run can be re-read at; a license file that is no UTF-8 or blank; an atif index outside its contract.
        OSError: a file cannot be read, placed as the folder spelt it.
    """

    shortlist = survey_file(given.folder, SHORTLIST, Shortlist)
    funnel = survey_file(given.folder, FUNNEL, Funnel)
    source = given.sources.get(shortlist.source)
    if source is None:
        raise ValueError(
            f"{given.folder.as_given(SHORTLIST)}: source: in neither the public registry "
            "nor a --sources-dir registry"
        )

    if funnel.source != shortlist.source:
        raise ValueError(
            f"{given.folder.as_given(FUNNEL)}: source: not the shortlist's"
        )

    entries = entries_at(source, funnel.revision, given.folder.as_given(FUNNEL))
    identities = {
        run_identity(pick)
        for picks in (
            shortlist.trajectory_candidates.picks,
            shortlist.haystack_candidates.picks,
        )
        for pick in picks
    }
    summarized, twice = summarized_of(given.folder, identities)
    wanted = wanted_of(
        shortlist,
        summarized,
        twice,
        given.folder.as_given(SHORTLIST),
        source.name,
        funnel.revision,
    )
    text = license_text_of(given.license)
    named = named_source(source, text)
    atif = atif_folder(given)
    store = None if atif is None else store_of(atif, source.name, named.pillar)

    return Picks(
        source=replace(source, entries=entries),
        named=named,
        wanted=wanted,
        caps=shortlist.caps,
        revision=funnel.revision,
        license=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        cache=given.cache,
        hub_token=given.hub_token,
        sources_dirs=given.sources_dirs,
        sessions_only=given.sessions_only,
        store=store,
    )


# The two routes a thread's stderr can be bound to: the notice hold around one reader call or one row's shaping, and the line sink around a whole group read.
type Route = Literal["hold", "sink"]


class RoutedStderr:
    """sys.stderr for the walk's span, routed by thread: what a thread writes goes into its open notice hold, else into its open line sink, else through to the stream found.

    redirect_stderr swaps the one stream every thread shares, so under the pool a worker's hold
    would take the consuming thread's lines and another worker's notices. Here a thread reading
    a listing or a group keeps its sink open for the whole read and its hold open around each
    reader call and each row's shaping, so a reader's or an adapter's notice is counted when the
    call returns, any other line the thread writes is handed on in the read's turn, and nothing
    the walk writes reaches the stream itself; a line written outside a bound route, the
    consuming thread's, passes through.
    """

    def __init__(self, stream: TextIO) -> None:
        """Over the stream found, no route bound."""

        self.stream = stream
        self.routes = threading.local()

    def __getattr__(self, name: str) -> object:
        """Whatever else is asked of stderr, the encoding, a fileno, isatty, as the stream found answers it."""

        return getattr(self.stream, name)

    def write(self, text: str) -> int:
        """The text into the calling thread's open hold, else its open sink, else through to the stream."""

        held: io.StringIO | None = getattr(self.routes, "hold", None)
        if held is not None:
            return held.write(text)

        sink: io.StringIO | None = getattr(self.routes, "sink", None)
        if sink is not None:
            return sink.write(text)

        return self.stream.write(text)

    def writelines(self, lines: Iterable[str]) -> None:
        """Each line through write, so a writer of lines is routed as a writer of text; the delegation below would hand them to the stream whole."""

        for line in lines:
            self.write(line)

    def flush(self) -> None:
        """The stream flushed."""

        self.stream.flush()

    @contextlib.contextmanager
    def bound(self, route: Route) -> Generator[io.StringIO]:
        """The calling thread's route open for the block over a fresh buffer, handed out to read after; the buffer bound before, if any, is back on exit."""

        previous = getattr(self.routes, route, None)
        buffer = io.StringIO()
        setattr(self.routes, route, buffer)
        try:
            yield buffer
        finally:
            setattr(self.routes, route, previous)


@dataclass(frozen=True)
class Reads:
    """What a group's reads run under.

    Attributes:
        picks: the picks input read whole, the source's reader and columns on it.
        boundary: the boundary every read goes through, a pool thread's own under the pool.
        stderr: the walk's stderr, routed by thread.
    """

    picks: Picks
    boundary: Boundary
    stderr: RoutedStderr


def quietly[Result](
    call: Callable[[], Result], stderr: RoutedStderr
) -> tuple[Result, list[str]]:
    """The call's result with the lines it printed on stderr held back in the calling thread's hold: an adapter's own notices, which name its location, so the door says them by position instead."""

    with stderr.bound("hold") as held:
        result = call()

    return result, held.getvalue().splitlines()


def noticed(lines: Sequence[str], where: str) -> None:
    """Say that the adapter printed notices at the place, by their count alone: an adapter's notice names its location, a stored path, so none of its words reaches the log."""

    if not lines:
        return

    say(
        f"picks: {where}: {len(lines)} notice line(s) of the adapter kept out of the log"
    )


class Unread:
    """What read_at hands back for a read the reader refused or the system failed, said already: the caller passes the location, the group or the row over."""


UNREAD = Unread()


def read_at[Result](
    call: Callable[[], Result], where: str, reads: Reads
) -> Result | Unread:
    """The call's result, a reader's read at the position: its notices held and said by position and count alone, and a refusal of the reader or a failure of the system said by position too, UNREAD handed back for either."""

    try:
        result, lines = quietly(call, reads.stderr)
    except OSError as error:
        say(f"picks: {where}: {why(error)}")
        return UNREAD
    except ValueError:
        say(f"picks: {where}: refused by the reader")
        return UNREAD

    noticed(lines, where)

    return result


def groups_of(reads: Reads, location: str, where: str) -> list[RowGroup]:
    """The location's row groups through the source's reader under the boundary, read at the location's position: none when the reader refuses the location, a file gone at the revision or the hub's 404 among them."""

    source = reads.picks.source
    boundary = reads.boundary
    columns = boundary.columns_with_filters(source.columns)
    groups = read_at(
        lambda: source.reader.groups(boundary, location, columns), where, reads
    )

    return [] if isinstance(groups, Unread) else groups


def rows_of(reads: Reads, group: RowGroup, where: str) -> Iterator[Row]:
    """The group's rows through the source's reader under the boundary, the iterator's making and each pull read at the group's position alike; the rows after a failed pull are lost.

    A notice the reader says while the iterator is made, before its first row, is held as one it
    says between rows.
    """

    source = reads.picks.source
    boundary = reads.boundary
    columns = boundary.columns_with_filters(source.columns)
    rows = read_at(
        lambda: iter(source.reader.rows(boundary, group, columns, None)), where, reads
    )
    if isinstance(rows, Unread):
        return

    end = object()
    while True:
        row = read_at(lambda: next(rows, end), where, reads)
        if isinstance(row, Unread) or row is end:
            return

        yield row


def matched(handed: Session, raw: Run, candidates: Sequence[Wanted]) -> Wanted | None:
    """The pick among those under the row's own source id that the row is, by its whole identity: the session's run id, the task key, the session model, the repository key, and the task kind, language and domain the summary stores.

    None when the row is another run under that id or another run of the same content.

    The task key is hashed off the raw task and the repository key off the raw repository, as the
    survey keys them; the session model is the scrubbed run's, as the summary holds it. A pick
    never matches a row under another pick's source id.
    """

    task_sha256 = key_of(raw.task)
    repo_sha256 = None if raw.repository is None else key_of(raw.repository)
    for wanted in candidates:
        if (
            wanted.source_id,
            wanted.raw_session_sha256,
            wanted.task_sha256,
            wanted.session_model,
            wanted.repo_sha256,
            wanted.summary.task_kind,
            wanted.summary.language,
            wanted.summary.domain,
        ) == (
            raw.source_id,
            handed.id,
            task_sha256,
            handed.run.session_model,
            repo_sha256,
            handed.run.task_kind,
            handed.run.language,
            handed.run.domain,
        ):
            return wanted

    return None


def unmatched(
    picks: Picks,
    found: Collection[str],
    seen: Collection[str],
    at_door: Mapping[str, RefusedSession],
    settled: Collection[str],
    needles: Needles | None,
) -> Iterator[RefusedSession]:
    """The picks the walk never matched, each refused by its run id unless the records file holds a line of the same pick, its whole identity in its list.

    The refusal: as the door refused a row of its source id, else the same run standing in the
    other list when another pick of the run was matched or is settled in the file already, a run
    the shortlist placed in both lists written once and counted on each side, else changed since
    the survey when such a row was read, else not found at the revision. The source id rides on the refusal for the report
    alone, the key the source names the session by; stderr says a refused pick by its position
    and reason and never the id.
    """

    found_runs = {
        (wanted.source_id, wanted.raw_session_sha256)
        for wanted in picks.wanted
        if wanted.identity in found or wanted.identity in settled
    }
    for wanted in picks.wanted:
        if wanted.identity in found or wanted.identity in settled:
            continue

        held = at_door.get(wanted.source_id)
        if held is not None:
            yield RefusedSession(
                source_id=held.source_id,
                reason=held.reason,
                place=held.place,
                raw_session_sha256=wanted.raw_session_sha256,
                pick=wanted.kind,
            )
            continue

        reason: RefusalWords = "not found at the revision"
        if (wanted.source_id, wanted.raw_session_sha256) in found_runs:
            reason = "the same run stands in the other list"
        elif wanted.source_id in seen:
            reason = "changed since the survey"
        yield RefusedSession(
            source_id=identity(wanted.source_id, needles),
            reason=reason,
            raw_session_sha256=wanted.raw_session_sha256,
            pick=wanted.kind,
        )


def shaped_row(
    row: Row, reads: Reads, where: str, wanted: Mapping[str, object]
) -> Run | None:
    """The row as the survey shaped it before the scrub, or None for a row that is no pick's, one outside a declared field filter, or one the adapter excludes or refuses, a refusal said by its position.

    The survey's own steps, in its order: the field filters, the adapter's reading graded and
    completed from the companion field, the domain declaration, and the opening turn the
    declared place gives it; the companion's refusal is the row's, said by position, as the
    adapter's is, and what the adapter says on the way is said by position and count, as a
    reader's notices are. A run the sibling companion would open from the pass's whole index is
    said by position and passed over: the door reads the picked rows alone and gathers no index.
    The declared model comes after the scrub, where the summary applies it.
    """

    source = reads.picks.source
    boundary = reads.boundary
    if boundary.refusing_filter(row) is not None:
        return None

    try:
        opened, lines = quietly(
            lambda: shaped(row, source, boundary, where, wanted), reads.stderr
        )
    except ExcludedRowError:
        return None
    except ValueError:
        say(f"picks: {where}: a row the adapter refused")
        return None

    noticed(lines, where)
    if isinstance(opened, Waiting):
        say(
            f"picks: {where}: a run opened from its siblings, which the door reads alone"
        )
        return None

    return opened


def shaped(
    row: Row,
    source: Source,
    boundary: Boundary,
    where: str,
    wanted: Mapping[str, object],
) -> Run | Waiting | None:
    """The row's run as the survey shapes it, None for a row that is no pick's, and Waiting for a run the sibling companion would open from the pass's whole index.

    Run under the thread's notice hold by shaped_row: what the adapter says on the way is held
    there, as a reader's notices are, and said by position and count alone, since an adapter's
    words carry the row's values.

    Raises:
        ExcludedRowError: a row a declared rule of the adapter excludes.
        ValueError: the adapter's or the companion's refusal of the row.
    """

    read, _ = read_row(row, source, boundary, {})
    if read.source_id not in wanted:
        return None

    opened = with_companion(domained(read, source, where), row, source, boundary, where)
    if isinstance(opened, Waiting):
        return opened

    raw, _ = opened

    return raw


def stored_run(store: Store, picks: Picks, digest: Hash, where: str) -> Run | str:
    """The run of the document the index names by `digest`, or the line that says, by the pick's position and the kind alone, why the document is not the survey's.

    Not the survey's: unreadable, by the errno's words; hashing to another name than its own; or
    outside the store's shape.
    """

    try:
        data = (store.folder / (digest + SUFFIX)).read_bytes()
    except OSError as error:
        return f"picks: {where}: {why(error)}"

    if hashlib.sha256(data).hexdigest() != digest:
        return f"picks: {where}: the document hashes to another name than its own"

    try:
        return run_in(data, picks.source.name, where)
    except RowShapeError:
        return f"picks: {where}: refused by the reader"


def held_to_pick(run: Run, wanted: Wanted, pillar: Pillar, where: str) -> Run | str:
    """The run held to the pick, or the line that says, by the pick's position and the kind, what differs: the messages' hash is the pick's run id; the source id, source and model the pick's; the pillar the source's; the facts the summary's.

    A run naming no model takes the pick's, the one the summary declared, as the scan takes the
    registry's.
    """

    differences = (
        (
            session_id(run.messages) != wanted.raw_session_sha256,
            "the messages hash to another id than the pick's run id",
        ),
        (run.source_id != wanted.source_id, "another source id than the pick's"),
        (run.source != wanted.picked.source, "another source than the pick's"),
        (run.pillar != pillar, "another pillar than the source's"),
        (run.task != wanted.summary.task, "another task than the summary's"),
        (
            run.repository != wanted.summary.repository,
            "another repository than the summary's",
        ),
        (
            run.task_kind != wanted.summary.task_kind,
            "another task kind than the summary's",
        ),
        (
            run.language != wanted.summary.language,
            "another language than the summary's",
        ),
        (run.domain != wanted.summary.domain, "another domain than the summary's"),
    )
    for differs, kind in differences:
        if differs:
            return f"picks: {where}: {kind}"

    model = wanted.session_model if run.session_model is None else run.session_model
    if model != wanted.session_model:
        return f"picks: {where}: another session model than the pick's"

    if model == run.session_model:
        return run

    return run.model_copy(update={"session_model": model})


def found_run(
    store: Store, picks: Picks, wanted: Wanted, digests: Sequence[Hash], where: str
) -> tuple[Run | None, list[str]]:
    """The pick's run from the store, with the lines to say: the first of its documents, `digests` in the index's order, that is the survey's and holds to the pick, and one line per document passed over; None with the lines when none holds.

    Two rows of one content under one source id are told apart by the summary's facts, which
    held_to_pick holds a document to, so no document of another row is ever the pick's.
    """

    lines: list[str] = []
    for digest in digests:
        read = stored_run(store, picks, digest, where)
        held = (
            read
            if isinstance(read, str)
            else held_to_pick(read, wanted, picks.named.pillar, where)
        )
        if isinstance(held, str):
            lines.append(held)
            continue

        return held, lines

    return None, lines


def pick_refused(
    wanted: Wanted, reason: RefusalWords, needles: Needles | None
) -> RefusedSession:
    """The pick refused at the door, by its run id through identity(), its list and the reason."""

    return RefusedSession(
        source_id=identity(wanted.source_id, needles),
        reason=reason,
        raw_session_sha256=wanted.raw_session_sha256,
        pick=wanted.kind,
    )


def stored_sessions(
    picks: Picks,
    store: Store,
    counter: Counter,
    settled: Collection[str],
    needles: Needles | None,
) -> Iterator[Session | RefusedSession | Notice]:
    """Every pick read from the survey's atif store, in the picks' order, the trajectory list's first: its document read back as the run the survey wrote, held to the pick by its hash, the summary's session model on it, and counted.

    No row of the source is read and nothing is scrubbed again; the line a document passed over
    is said by is handed on as a Notice, the consumer's to say, as the scan hands its lines on. A
    pick whose run the index does not list is refused as not found at the revision, one whose
    document is not the survey's or is not held to it as changed since the survey, one whose run
    another pick handed on or settled already, a run the shortlist placed in both lists, as the
    same run standing in the other list, and a run no paid call could serve as the scan refuses
    it; none of the four when the records file holds the pick's line already, `settled`.
    """

    handed: dict[tuple[str, str], str] = {}
    for wanted in picks.wanted:
        if wanted.identity in settled:
            handed.setdefault(
                (wanted.source_id, wanted.raw_session_sha256), wanted.identity
            )
    for position, wanted in enumerate(picks.wanted, 1):
        where = f"pick {position} of {len(picks.wanted)}"
        run_key = (wanted.source_id, wanted.raw_session_sha256)
        if handed.get(run_key, wanted.identity) != wanted.identity:
            if wanted.identity not in settled:
                yield pick_refused(
                    wanted, "the same run stands in the other list", needles
                )
            continue

        digests = store.documents.get((wanted.raw_session_sha256, wanted.source_id))
        if digests is None:
            if wanted.identity not in settled:
                yield pick_refused(wanted, "not found at the revision", needles)
            continue

        held, lines = found_run(store, picks, wanted, digests, where)
        yield from (Notice(said=line) for line in lines)
        if held is None:
            if wanted.identity not in settled:
                yield pick_refused(wanted, "changed since the survey", needles)
            continue

        seen = stripped_messages(held.messages)
        reason = refused_after_scrub(held, seen)
        if reason is not None:
            if wanted.identity not in settled:
                yield pick_refused(wanted, reason, needles)
            continue

        handed.setdefault(run_key, wanted.identity)
        yield Session(
            id=wanted.raw_session_sha256,
            source=picks.named,
            run=held,
            tokens=sum(message_tokens(seen.turns, counter)),
            seen=seen,
            drafted=wanted.kind == "trajectory" and not picks.sessions_only,
            picked=wanted.picked,
        )


def shaped_rows(
    reads: Reads, group: RowGroup, where: str, wanted: Mapping[str, object]
) -> Iterator[Run]:
    """The group's rows shaped to the picks' runs, in row order, each as it is read; a row that is no pick's, or that the reader or the adapter refuses, is passed over."""

    for row in rows_of(reads, group, where):
        raw = shaped_row(row, reads, where, wanted)
        if raw is not None:
            yield raw


# One group to read: the group, the position its lines are said by, and the lines the listings said since the group before, which come out ahead of the group's own.
type Located = tuple[RowGroup, str, tuple[str, ...]]


def located_groups(
    reads: Reads,
    entries: Sequence[FileEntry | FolderEntry | GlobEntry],
    spoken: list[str],
) -> Iterator[Located]:
    """Every admitted entry's row groups in the declared order, each with its position words and the lines the listings said since the group before.

    The listings are read on the calling thread as the groups are pulled, under its sink; what
    the last listings say with no group after them is left in `spoken`. An entry the declaration
    leaves out, a companion's or one outside its subsets and skip rules, is passed over as the
    survey's planner passes it.
    """

    boundary = reads.boundary
    for position, entry in enumerate(entries, 1):
        if entry.repository == "companion":
            continue

        if not boundary.admits_entry(entry):
            continue

        at_location = f"location {position} of {len(entries)}"
        with reads.stderr.bound("sink") as sink:
            groups = groups_of(reads, entry.path, at_location)
        spoken.extend(sink.getvalue().splitlines())
        for group in groups:
            yield group, f"{at_location}: row group {group.index}", tuple(spoken)
            spoken.clear()


@dataclass(frozen=True)
class GroupRead:
    """One row group read whole: the group, its rows shaped to the picks' runs in row order, and every line said on the way in its order, the listings' before it and its own.

    Every line is said by position, a refusal or the count of an adapter's notices, and all are
    handed on as notices in the group's turn, since a line is said by the consuming thread alone.
    """

    group: RowGroup
    raws: tuple[Run, ...]
    lines: tuple[str, ...]


def read_group(
    reads: Reads, located: Located, wanted: Mapping[str, object]
) -> GroupRead:
    """The group at its position read whole on the calling thread, its sink open for the read, so what the read says is handed back in place of written, after the listings' lines that came before the group."""

    group, where, before = located
    with reads.stderr.bound("sink") as sink:
        raws = tuple(shaped_rows(reads, group, where, wanted))

    return GroupRead(group, raws, (*before, *sink.getvalue().splitlines()))


def walked(
    reads: Reads,
    located: Iterable[Located],
    wanted: Mapping[str, object],
    workers: int,
) -> Iterator[GroupRead]:
    """Each group read whole, in the walk's order.

    At one worker the serial walk: each group read in turn on the calling thread. Above one,
    `workers` groups in flight at once on a thread pool, since the hub's answers are the wait:
    each group is read on its thread, through a boundary of that thread's own (a boundary keeps
    the position it is at and the paths it admitted as it goes, so each worker has one, as the
    survey's workers do), and handed on in the walk's order, so the records and the lines come
    out as the serial walk's; the pool runs no further ahead than `workers` groups past the one
    consumed.
    """

    if workers == 1:
        for at in located:
            yield read_group(reads, at, wanted)
        return

    own = threading.local()

    def prepared() -> None:
        own.boundary = Boundary.of(reads.picks.source)

    def read(at: Located) -> GroupRead:
        return read_group(replace(reads, boundary=own.boundary), at, wanted)

    with ThreadPoolExecutor(workers, initializer=prepared) as pool:
        yield from pool.map(read, located, buffersize=workers)


def scanned_sessions(
    picks: Picks,
    retry: Retry,
    scrub: Replacements,
    counter: Counter,
    settled: Collection[str],
    workers: int = 1,
    needles: Needles | None = None,
) -> Iterator[Session | RefusedSession | Notice]:
    """Every pick re-read from the source at the funnel's revision, in the declared entries' order, as a Session scrubbed and named, matched by its whole identity, and every line the reads say as a notice in its turn.

    A row goes through the survey's own steps before the scrub, so a pick hashes to its summary's
    run id: the adapter's reading graded and completed from the companion field, the domain
    declaration, the opening turn the declared place gives it, and the registry's declared model
    for an agentic run naming none. The pick's source id, which its summary line confirms,
    narrows the rows shaped and scrubbed; a row is held to the picks under its own source id
    alone, and the row's hash with the rest of the pick's identity decide.

    The row groups are read `workers` at a time, the hub's answers being the wait, and come out
    in the walk's order whatever the count, so the records are the serial walk's. A location, a
    row group or a row the reader or the adapter refuses is said by its position and passed over,
    never guessed, so the walk goes on; the adapters' own notices are said by position too. What
    the reads say is handed out as notices in the walk's order and written by nobody here: a
    line is the consuming thread's to say, the census pass's on the main thread, which under the
    picks input is the one walk of the source. The picks never matched come last, each refused by its run id unless the
    records file holds a line of the same pick, `settled`: as the door refused a row of its
    source id, else changed since the survey when such a row was read, else not found at the
    revision.
    """

    configure_hub(retry, cache=picks.cache, token=picks.hub_token)
    # The process's client made once here, before the pool's threads would each make one at their first read.
    hub_client()
    by_upstream: dict[str, list[Wanted]] = {}
    for wanted in picks.wanted:
        by_upstream.setdefault(wanted.source_id, []).append(wanted)
    found: set[str] = set()
    seen: set[str] = set()
    at_door: dict[str, RefusedSession] = {}
    source = picks.source
    boundary = Boundary.of(source)
    stderr = RoutedStderr(sys.stderr)
    reads = Reads(picks, boundary, stderr)
    spoken: list[str] = []
    with contextlib.redirect_stderr(stderr):
        located = located_groups(reads, boundary.declaration.entries, spoken)
        for done in walked(reads, located, by_upstream, workers):
            yield from (Notice(said=line) for line in done.lines)
            for raw in done.raws:
                seen.add(raw.source_id)
                handed = session_of(
                    raw,
                    picks.named,
                    scrub,
                    counter,
                    source.replacements,
                    partial(
                        session_model_of,
                        boundary=boundary,
                        location=done.group.location,
                    ),
                    needles,
                )
                if isinstance(handed, RefusedSession):
                    at_door.setdefault(raw.source_id, handed)
                    continue

                wanted = matched(handed, raw, by_upstream[raw.source_id])
                if wanted is None or wanted.identity in found:
                    continue

                found.add(wanted.identity)
                drafted = wanted.kind == "trajectory" and not picks.sessions_only
                yield replace(handed, drafted=drafted, picked=wanted.picked)

        yield from (Notice(said=line) for line in spoken)

    yield from unmatched(picks, found, seen, at_door, settled, needles)


def pick_sessions(
    picks: Picks,
    retry: Retry,
    scrub: Replacements,
    counter: Counter,
    settled: Collection[str],
    workers: int = 1,
    needles: Needles | None = None,
) -> Iterator[Session | RefusedSession | Notice]:
    """Every pick as a Session, or refused: from the survey's atif store when there is one, the source's rows unread, else re-read from the source at the funnel's revision, its row groups `workers` at a time.

    What the scan's reads say comes as notices in the walk's order. The same check either way:
    the session's messages hash to the pick's run id.
    """

    if picks.store is not None:
        return stored_sessions(picks, picks.store, counter, settled, needles)

    return scanned_sessions(picks, retry, scrub, counter, settled, workers, needles)


@dataclass(frozen=True)
class QueuesFile:
    """The queues artifact as read: the queues under root queues' contract, and the sha256 of the file's bytes, which the settings and tier.yaml carry."""

    queues: Queues
    digest: str


def read_queues(path: Path) -> QueuesFile:
    """The queues artifact at `path`, one JSON document under the Queues contract root queues writes, with the sha256 of its bytes.

    Raises:
        ValueError: the file is no JSON or outside its contract, said by the flag and the first problem's place and kind, never a value it carries.
        OSError: the file cannot be read, placed at the flag.
    """

    with placed_at(QUEUES):
        data = path.read_bytes()

    try:
        queues = validated(loaded_json(data), Queues)
    except JsonLineError as error:
        refuse(ValueError(f"{QUEUES}: {error}"))
    except RefusalError as error:
        refuse(ValueError(f"{QUEUES}: {stored_detail(error)}"))

    return QueuesFile(queues, hashlib.sha256(data).hexdigest())


def staged_roots(roots: Sequence[Path]) -> dict[TierName, Path]:
    """Per tier, its root among --staging's folders, each named for its tier, in the order given.

    Raises:
        ValueError: a folder not named for a tier, the personal tier, whose sessions are read from the logs under the input, or a tier given twice, each by the folder's position.
    """

    by_tier: dict[TierName, Path] = {}
    for position, root in enumerate(roots, 1):
        # The tier is the folder's own name, resolved: an alias reaching a tier is that tier, as the producer and root check read it.
        tier = next((name for name in TIER_NAMES if name == root.resolve().name), None)
        if tier is None:
            raise ValueError(
                f"{STAGING} {position}: the folder is not named for a tier"
            )

        if tier == "personal":
            raise ValueError(
                f"{STAGING} {position}: the personal tier is read from the logs under the input"
            )

        if tier in by_tier:
            raise ValueError(f"{STAGING} {position}: the tier is given twice")

        by_tier[tier] = root

    return by_tier


def queue_digest(queue: Queue) -> str:
    """The sha256 over the queue, its session ids in order, one per line, the hash the bucket's record names the queue by."""

    digest = hashlib.sha256()
    for item in queue.items:
        digest.update(item.session_sha256.encode("utf-8"))
        digest.update(b"\n")

    return digest.hexdigest()

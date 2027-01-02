"""The fill of a tier's continuations files: per source, each session without a current row is continued through the two stages and continuations.parquet is rewritten whole; tier.yaml then pins the spec.

A row is current when stale_fields names none of its fields: its style the session model's, and
its style's prompt and the reviewer prompt, as tier.yaml's continuation spec pins them, the given
file's, compared per style so a changed prompt regenerates that style's rows alone; root check
holds every row to the style the same way and reads the facts itself. The row's session is the
hash of the messages it summarises, so a row over other messages is another session's by
construction and no field is read for it. Each continuations table carries the spec its rows
were written under in its own Parquet file metadata, so wherever the table is read it says what
it stands under: an upgrade of the prompts rewrites the sources one by one and pins tier.yaml
last, a rerun after an interruption reads each table's own spec, root check says when a table
stands under a spec tier.yaml does not pin or carries none, and no record outside the table
says anything about it. After a fill under a spec every continuations table of a reconciled
source that exists says that spec, the rows it holds or none, a skipped source's table keeps
the spec it had, and an absent table stays absent while the source has no row to write;
tier.yaml pins a spec exactly when every table says it, a table of no rows counting as saying
it, so a run that reconciled every source pins and a run that reconciled none, nothing read
and nothing written, or skipped one, pins nothing. Every other session is continued again, under the compactor of its family
among --compactors, else one dealt to it by the tier's seed, and under a reviewer of another
family among --reviewers, else the compactor itself. A session the stages hold back lands no row:
its reason and what was made go under the work folder as <work>/<tier>/<source>/<session>.json,
the file removed once the session lands, and a reason carrying the route's own error line has it
scrubbed through the needles the options name and the configured credentials. The same needles
and credentials gate the table: every string of a row is read for one at the row's maker, and
every landed row is read again before a run's new work, a row carrying one leaving the table and
its session held, so a text the pack's scan would stop never reaches the file; they gate the
work folder, where every held record is written through one writer that keeps no text carrying
one, whatever held the session, and which is settled whole after every source is in: the records
of the held hashes absent from the tables and no other, a source the tier no longer lists
included, a source the run did not read left alone; and they gate the command's lines, each
printed through the same check. The guarantee is the boundary's: no held record, no row and no
printed line carries a configured credential or a needle of the run's file, because the one
writer, the one row maker and the one printer check every string with met(), whatever produced
the text; how a text was made is no part of it. The run's report, every compaction post's two
counts as <work>/<tier>/continue-<UTC stamp>.json, goes through the same writer, and the
command's closing lines read the count ratios off it against the cap table, with a ratio at or
above a row's floor over the table's figure, or a provider count over the limit on a post the
window admits, a problem line. A credential is matched as written, case and
all, as a key is; a text that hides one inside a control sequence or in a decomposed Unicode
form is a construction no ordinary run produces and is outside this check, recorded. Under no
needles the fill reads for the credentials alone. tier.yaml gains the continuation spec the
prompts file makes, once every source is filled, so root check holds every row to it.
"""

import asyncio
import hashlib
import os
import re
import threading
from collections.abc import AsyncGenerator, Callable, Collection, Iterable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import KW_ONLY, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import NoReturn

import yaml
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from thirdviewbench.arguments import GivenFolder, placed_at
from thirdviewbench.client import client_of
from thirdviewbench.contracts.continuations import (
    ContinuePrompts,
    ContinueReport,
    HeldContinuation,
    MeasuredPost,
    spec_of,
)
from thirdviewbench.contracts.location import located
from thirdviewbench.contracts.refusal import Given, RefusalError, refuse, stored_detail
from thirdviewbench.contracts.root import (
    SHA256_HEX,
    ContinuationSpec,
    Style,
    style_of,
)
from thirdviewbench.contracts.store import (
    CONTINUATIONS_FILE,
    CONTINUATIONS_SPEC_KEY,
    SESSIONS_FILE,
    TASKS_FILE,
    TIER_FILE,
    ContinuationRow,
    SessionRow,
    TaskRow,
    TierFile,
)
from thirdviewbench.data.audit.call.chat import (
    OUTSIDE_SHAPE,
    READING_FAULTS,
    Failed,
    Held,
    Posting,
    Reply,
    Request,
    RetriedKind,
    UnusableReplyError,
    counted,
    failed_words,
    loaded,
    no_text_words,
    posted,
    reply_read,
    summed_retries,
)
from thirdviewbench.data.audit.call.retry import Clock
from thirdviewbench.data.build.build.tier import counter_for
from thirdviewbench.data.build.check.records import SOURCE_FOLDERS
from thirdviewbench.data.build.continuations.compaction import (
    Answer,
    Ask,
    Compactor,
    Continued,
    NoAnswer,
    PostCounts,
    SessionPlan,
    Unfit,
    continued,
)
from thirdviewbench.data.build.continuations.count_ratios import count_lines
from thirdviewbench.data.build.folder.documents import (
    UnwritableError,
    stored_refusal,
    yaml_bytes,
)
from thirdviewbench.data.build.folder.listing import Listed, Relative, listing_of
from thirdviewbench.data.build.folder.locks import locked
from thirdviewbench.data.store import (
    CONTINUATIONS_TABLE,
    SESSIONS_TABLE,
    TASKS_TABLE,
    StoreError,
    Table,
    opened,
    read_rows,
    write_rows,
)
from thirdviewbench.pack.leaks import strings_in
from thirdviewbench.readers.json_line import JsonLineError, loaded_json
from thirdviewbench.readers.needles import Needles, met
from thirdviewbench.readers.question_sets import SetSource
from thirdviewbench.readers.strict_yaml import parsed, validated
from thirdviewbench.readers.unread import is_folder_at, is_there
from thirdviewbench.retry import Retry
from thirdviewbench.stopping import (
    STOP_SIGNALS,
    handling,
    raise_stopped,
    run_stoppable,
)
from thirdviewbench.workers import Api, Endpoints, GroupedModel, refuse_ungrouped

# Sessions continued at once when --parallel names none: each session's calls go one after another, so this many run side by side.
DEFAULT_PARALLEL = 4

# What the part file beside tier.yaml is called while its bytes are written, moved into place once they are.
PART_SUFFIX = ".part"

# How a field of a continuation row that does not stand for its session is said, by the field and the kind, never a value: root check's line after the row's place, and the fill's reason to continue the session again.
STALE_STYLE = "style is not the one its session model picks"
STALE_SPEC = "style's prompt or the reviewer prompt is not the one its rows stand under"

# How a continuations table stands with no spec in its file metadata, or under one tier.yaml does not pin, by the file and the kind: the fill refuses the first and leaves the source alone, root check says both.
NO_SPEC_CARRIED = "carries no spec"
UNPINNED_SPEC = "stands under a spec tier.yaml does not pin"

# How the run's report is named under the tier's work folder: the run's UTC start to the microsecond, so two runs opened within one second write two files.
REPORT_STAMP = "%Y%m%dT%H%M%S.%fZ"

# How a string that carries something is said after its place, then met()'s words for what it carries: the needle's kind and id, or the endpoint's credential, never the value.
CARRIES = "carries"

# The stem of a held record's file, the session's hash: what the settlement removes under the work folder, never another file.
RECORD_NAME = re.compile(rf"^{SHA256_HEX}$")

# What opens an asker for one run: every group's client made from the flags and this process's environment, the needles and the configured credentials a line kept of the route's is held to, closed with the run; the fill's, or a test's stand-in.
type Asker = Callable[
    [Endpoints, Retry, Clock, threading.Event, Needles | None, frozenset[str]],
    AbstractAsyncContextManager[Ask],
]


async def asked(
    client: AsyncOpenAI,
    posting: Posting,
    messages: Sequence[ChatCompletionMessageParam],
    *,
    credentials: frozenset[str],
) -> Answer | NoAnswer:
    """One request posted on the group's API under the retry settings: the reply's text with the prompt count its usage block reported, or why there is none, the calls made and the retried ones by kind beside either.

    Why there is none is fixed words with the figure, plus the provider's first line for a failed
    status and the reply's stop word for one with no text, each held to the needles and the
    configured credentials in the posting seam.

    A reply outside its API's shape, one with no text or a refusal in the text's place, and a
    failure or hold the route answered, each make no answer; the reading's own faults past its
    refusals read as a reply outside its shape, since their text can quote the reply. A failed
    status says what the route said and a reply with no text its stop word and block kinds, in
    the posting seam's words. Every reply the route returned is answered, whatever the reading
    makes of it, and carries the prompt count counted() reads from the body loaded once, before
    any judgment of its shape, under the report's Count contract or absent by kind, so the run's
    report keeps the post the checkpoint is withheld for and no usage block aborts a fill; a
    failure or hold carries none.

    Raises:
        RunStoppedError: the run stopped before the first call or during a wait.
    """

    outcome = await posted(
        Request(posting.model, list(messages)), client, posting, credentials=credentials
    )
    if isinstance(outcome, Held):
        return NoAnswer(
            f"the route held the request until {outcome.hold.reset_at:.0f}: a rerun asks it again",
            outcome.attempts,
            outcome.retried_by_kind,
        )

    if isinstance(outcome, Failed):
        return NoAnswer(
            failed_words(outcome), outcome.attempts, outcome.retried_by_kind
        )

    try:
        body = loaded(outcome.reply)
    except UnusableReplyError as unusable:
        return NoAnswer(
            unusable.words, outcome.attempts, outcome.retried_by_kind, answered=True
        )

    # The report's reading of the provider's count, off the body loaded once and before any judgment of the reply's shape, so every reply the route returned is a post of the report; the reply reader reads the usage field again for its own Reply record.
    count = counted(body, posting.endpoint.api)
    read = reply_or_why(
        body, posting.endpoint.api, needles=posting.needles, credentials=credentials
    )
    if isinstance(read, str):
        return NoAnswer(
            read,
            outcome.attempts,
            outcome.retried_by_kind,
            input_tokens=count,
            answered=True,
        )

    return Answer(
        read.text, outcome.attempts, outcome.retried_by_kind, input_tokens=count
    )


def reply_or_why(
    body: object, api: Api, *, needles: Needles | None, credentials: frozenset[str]
) -> Reply | str:
    """The reply read off the loaded body with a text in it, else why there is none in fixed words: the reading's refusal by kind, a reply outside its shape, or the reply with no text by its stop word and block kinds.

    The reading's own faults past its refusals read as a reply outside its shape, since their
    text can quote the reply.
    """

    try:
        reply = reply_read(body, api, needles=needles, credentials=credentials)
    except UnusableReplyError as unusable:
        return unusable.words
    except (RefusalError, *READING_FAULTS):
        return OUTSIDE_SHAPE

    if reply.text == "":
        return no_text_words(reply)

    return reply


@asynccontextmanager
async def chat_asker(
    endpoints: Endpoints,
    retry: Retry,
    clock: Clock,
    stop: threading.Event,
    needles: Needles | None,
    credentials: frozenset[str],
) -> AsyncGenerator[Ask]:
    """The run's asker: one client per group, made from its flags and this process's environment before the first call, each request posted on the model's group, and every client closed with the run.

    A request is posted under the retry settings, the needles and the configured credentials the
    clients send, the set the command read once from the same flags and environment.

    Raises:
        ValueError: a group's flags cannot be posted under, as client_of() refuses them, before any request.
    """

    clients = {
        name: client_of(endpoint, os.environ) for name, endpoint in endpoints.items()
    }

    async def ask(
        model: GroupedModel, messages: Sequence[ChatCompletionMessageParam]
    ) -> Answer | NoAnswer:
        posting = Posting(
            model.id,
            endpoints[model.endpoint],
            retry,
            clock,
            stop,
            needles,
        )
        return await asked(
            clients[model.endpoint], posting, messages, credentials=credentials
        )

    try:
        yield ask
    finally:
        for client in clients.values():
            await client.close()


@dataclass(frozen=True)
class ContinueCalls:
    """What the fill asks through. The tests put a stand-in here."""

    asker: Asker = chat_asker


@dataclass(frozen=True)
class ContinueOptions:
    """One fill's command line, with what no flag sets: the asker a test replaces, the clock, the stop, the needles and the configured credentials.

    The needles and the credentials are what a held reason's route line is scrubbed through and
    what every string of a row, of a held record and of a printed line is held to; the needles
    none without a file, which gates nothing; the credentials the set credentials_of() reads
    from the groups' flags and the environment, given at every construction. The compactors,
    the endpoint groups and the prompts file have no default.
    """

    root: GivenFolder
    compactors: Sequence[Compactor]
    reviewers: Sequence[GroupedModel]
    endpoints: Endpoints
    prompts: SetSource[ContinuePrompts]
    work: GivenFolder
    parallel: int = DEFAULT_PARALLEL
    retry: Retry = field(default_factory=Retry)
    calls: ContinueCalls = ContinueCalls()
    clock: Clock = field(default_factory=Clock)
    stop: threading.Event = field(default_factory=threading.Event)
    needles: Needles | None = None
    _: KW_ONLY
    credentials: frozenset[str]

    def __post_init__(self) -> None:
        """Refuse a model on no group named, so no fill starts outside the groups, and a parallel under one session."""

        refuse_ungrouped(self.endpoints, [*self.compactors, *self.reviewers])
        if self.parallel < 1:
            raise ValueError(f"a parallel is one session or more, not {self.parallel}")


@dataclass(frozen=True)
class RowPlace:
    """Where a session's row is said: its source by the listed name and by the position in the tier's listing, and the row's number in the sessions table.

    The listed name is the operator's own tree and places the problem lines and a file's
    refusal, through by_name(). A refusal of a held record's own identity is placed by the
    position alone, through by_position(), the one place such a refusal takes: the source's name
    is one of the identity's values, so a place naming it would print the value the refusal
    reports.
    """

    source: Listed
    position: int
    number: int

    def by_name(self) -> str:
        """The row by its source's listed name and the sessions table, as the problem lines and a file's refusal say it."""

        return f"{self.source}/{SESSIONS_FILE} row {self.number}"

    def by_position(self) -> str:
        """The row by its source's position in the tier's listing, counted from one, and its number: the place of a refusal of the record's identity, which no value of the record enters."""

        return f"source {self.position} row {self.number}"


# One source's tables as the fill reads them: the session rows, the trajectories, the continuation rows and the spec their table carries, None for no table.
type TablesRead = tuple[
    list[SessionRow], list[TaskRow], list[ContinuationRow], ContinuationSpec | None
]


@dataclass(frozen=True)
class SourceFill:
    """One source's fill: its sessions, the rows kept as current, the rows landed now, the sessions held back, the landed rows the re-judge held, the calls made, the retried ones by kind, the problems met, and what the work folder is to hold.

    A problem names the source, the session's row or the table's row. The records are the last
    holds of the hashes absent from the rows written, by hash with the row they are said at,
    None for a source the run did not read (no sessions file, a table the reader refused), whose
    records the settlement leaves alone. Every compaction post's counts ride at the row the
    post was made for.
    """

    source: Listed
    sessions: int
    kept: int
    landed: int
    held: int
    rejudged: int
    calls: int
    retried_by_kind: dict[RetriedKind, int]
    problems: list[str]
    records: dict[str, tuple[RowPlace, HeldContinuation]] | None
    posts: list[tuple[RowPlace, MeasuredPost]] = field(default_factory=list)


def dealt[Choice](
    seed: int, sessions: Iterable[str], choices: Sequence[Choice]
) -> dict[str, Choice]:
    """Each session's choice: the sessions dealt round robin over the choices in the order of their seeded hashes, sha256 over `<seed>:<session>`.

    So the split is within one of even by construction, two runs over one set agree, and another
    seed deals otherwise.
    """

    ordered = sorted(
        sessions,
        key=lambda session: hashlib.sha256(f"{seed}:{session}".encode()).hexdigest(),
    )

    return {
        session: choices[index % len(choices)] for index, session in enumerate(ordered)
    }


def assigned[Choice](
    seed: int, candidates: dict[str, tuple[Style, tuple[Choice, ...]]]
) -> dict[str, Choice]:
    """Each session's choice among its own candidates: the sessions of one style sharing one candidate list dealt over it as dealt() deals, so every style's list is split evenly on its own."""

    by_list: dict[tuple[Style, tuple[Choice, ...]], list[str]] = {}
    for session, key in candidates.items():
        by_list.setdefault(key, []).append(session)

    chosen: dict[str, Choice] = {}
    for (_, choices), sessions in by_list.items():
        chosen.update(dealt(seed, sessions, choices))

    return chosen


def plans_of(
    sessions: Sequence[SessionRow],
    options: ContinueOptions,
    prompts: ContinuePrompts,
    seed: int,
) -> dict[str, SessionPlan]:
    """Each session's plan: its style, its compactor and its reviewer dealt under the seed, and the file's prompts for the style.

    The style is the session model's; the compactors of that family, else every compactor, are dealt
    one per session within the style; the reviewers of another family than the compactor's, else
    the compactor itself, the same way. The deal runs over every session of the source, the ones
    with a current row included, so a retry after a partial fill deals as the first run did.
    """

    styles = {row.session_sha256: style_of(row.session_model) for row in sessions}
    compactor_candidates = {}
    for session, style in styles.items():
        matching = tuple(
            compactor
            for compactor in options.compactors
            if style_of(compactor.id) == style
        )
        compactor_candidates[session] = (style, matching or tuple(options.compactors))
    compactors = assigned(seed, compactor_candidates)

    reviewer_candidates = {}
    for session, compactor in compactors.items():
        family = style_of(compactor.id)
        others = tuple(
            reviewer
            for reviewer in options.reviewers
            if style_of(reviewer.id) != family
        )
        reviewer_candidates[session] = (
            styles[session],
            others or (GroupedModel(compactor.endpoint, compactor.id),),
        )
    reviewers = assigned(seed, reviewer_candidates)

    return {
        session: SessionPlan(
            style,
            compactors[session],
            reviewers[session],
            prompts.styles[style],
            prompts.reviewer.prompt,
        )
        for session, style in styles.items()
    }


def facts_of(trajectories: Sequence[TaskRow]) -> dict[str, list[str]]:
    """Per session, the texts of every fact of the trajectories whose own session it is, in file order: what the leak check holds a checkpoint against, here at the fill and in root check alike."""

    texts: dict[str, list[str]] = {}
    for row in trajectories:
        held = texts.setdefault(row.session_sha256, [])
        held.extend(fact.text for query in row.queries for fact in query.facts)

    return texts


def current_styles(
    held: ContinuationSpec | None, spec: ContinuationSpec
) -> frozenset[Style]:
    """The styles whose rows stand under the run's prompts: each whose prompt hash in `held`, the spec the rows were written under, is the run's, while the reviewer prompt's hash is too; none when the rows stand under no spec."""

    if held is None or held.reviewer_prompt_sha256 != spec.reviewer_prompt_sha256:
        return frozenset()

    return frozenset(
        style
        for style, prompt in spec.prompts.items()
        if held.prompts[style].sha256 == prompt.sha256
    )


def stale_fields(
    row: ContinuationRow,
    *,
    session_model: str | None,
    current: Collection[Style] | None,
) -> list[str]:
    """Each field of the row that does not stand for its session, by the field and the kind, never a value; empty for a current row.

    The style against the one its session model picks, and the style against `current`, the
    styles whose rows stand under the run's prompts by current_styles, which root check, with no
    prompts file to compare, gives as None to hold the style to nothing. The row's session is
    the hash of the messages it summarises, so a row over other messages cannot exist by
    construction and no field is read for it.
    """

    stale = []
    if row.style != style_of(session_model):
        stale.append(STALE_STYLE)

    if current is not None and row.style not in current:
        stale.append(STALE_SPEC)

    return stale


def row_of(
    session: SessionRow, *, plan: SessionPlan, made: Continued
) -> ContinuationRow:
    """The row a continued session lands: its identity, its plan's models by their ids and its checkpoints.

    Raises:
        RefusalError: the checkpoints together are outside the row's contract.
    """

    return ContinuationRow(
        source=session.source,
        session_sha256=session.session_sha256,
        style=plan.style,
        compactor_model=plan.compactor.id,
        reviewer_model=plan.reviewer.id,
        checkpoints=made.checkpoints,
    )


def carried_hold(
    row: ContinuationRow, needles: Needles | None, credentials: frozenset[str]
) -> Unfit | None:
    """The session held for the first string of the row that carries a configured credential or a needle, no call counted; None when no string carries one.

    The reason is the renderer's place over the row's contract, then met()'s words for what it
    carries; the hold carries the row's checkpoints, which the record's writer cuts to the clean
    ones, and no text. Every string of the row's JSON form is read, walked as the pack's scan
    walks a record and placed as it places a hit, so the same hit is said by the same line there
    and a field the row gains tomorrow is read with no change here.
    """

    document = row.model_dump(mode="json")
    for loc, text in strings_in(document):
        hit = met(text, needles, credentials)
        if hit is None:
            continue

        where = located(loc, document, ContinuationRow, None).line

        return Unfit(f"{where}: {CARRIES} {hit.words}", row.checkpoints, None, 0, {})

    return None


def row_or_unfit(
    session: SessionRow,
    *,
    plan: SessionPlan,
    made: Continued,
    needles: Needles | None,
    credentials: frozenset[str],
) -> ContinuationRow | Unfit:
    """The continued session's row, or the session held back: its checkpoints together outside the row's contract, by the contract's place and kind, or a string of the row carrying a credential or a needle, by its place and met()'s words.

    The one maker of a row the table takes, so every string a row stores passes the check here,
    the calls the session made beside the hold; one session's fault costs that session alone.
    """

    try:
        row = row_of(session, plan=plan, made=made)
    except RefusalError as refusal:
        return Unfit(
            stored_detail(refusal),
            made.checkpoints,
            None,
            made.calls,
            made.retried_by_kind,
            made.posts,
        )

    held = carried_hold(row, needles, credentials)
    if held is None:
        return row

    return replace(
        held, calls=made.calls, retried_by_kind=made.retried_by_kind, posts=made.posts
    )


def held_record(
    session: SessionRow, plan: SessionPlan, unfit: Unfit
) -> HeldContinuation:
    """The work folder's record of a held session: its identity, its plan's models by id, the reason, the checkpoints made and the text the check refused."""

    return HeldContinuation(
        source=session.source,
        session_sha256=session.session_sha256,
        style=plan.style,
        compactor_model=plan.compactor.id,
        reviewer_model=plan.reviewer.id,
        reason=unfit.reason,
        checkpoints=unfit.checkpoints,
        rejected=unfit.rejected,
    )


def clean_record(
    held: HeldContinuation,
    *,
    needles: Needles | None,
    credentials: frozenset[str],
    at: RowPlace,
) -> HeldContinuation:
    """The record as the work folder may hold it: its checkpoints cut before the first whose strings carry a configured credential or a needle, its refused text None when it carries one.

    Every string of the record's JSON form is read through the pack's walk and met(), so the
    record that leaves holds no credential and no needle in any text by construction, whatever
    route held the session and whatever made the text; a checkpoint's two counts are integers,
    no string of the record, and pass unchanged. The record's identity and reason name the
    operator's own flags and folders and the fill's fixed words, with a route's line already held
    to the same check, so a hit there is the needle file or the credentials contradicting the
    run, refused at the row's place by position: the source's name is one of those values, and
    the place never carries what the refusal reports.

    Raises:
        ValueError: a string outside the texts carries a credential or a needle, by the row's place by position, met()'s words and the renderer's place, never a value; nothing is written.
    """

    document = held.model_dump(mode="json")
    cut = len(held.checkpoints)
    rejected = held.rejected
    for loc, text in strings_in(document):
        hit = met(text, needles, credentials)
        if hit is None:
            continue

        match loc:
            case ("checkpoints", int(index), *_):
                cut = min(cut, index)
            case ("rejected",):
                rejected = None
            case _:
                where = located(loc, document, HeldContinuation, None).line
                raise ValueError(
                    f"{at.by_position()}: the held record {CARRIES} {hit.words} at {where}"
                )

    return held.model_copy(
        update={"checkpoints": held.checkpoints[:cut], "rejected": rejected}
    )


def held_written(
    record: Path,
    at: RowPlace,
    given: Given,
    held: HeldContinuation,
    needles: Needles | None,
    credentials: frozenset[str],
) -> None:
    """The held record written at `record` under the work folder, as clean_record() leaves it, its folders made, the write said at the row under the work folder as the operator gave it.

    The one writer of a held record, so every text a record keeps passed the check here.

    Raises:
        ValueError: the record's identity carries a credential or a needle, as clean_record() refuses it.
        OSError: the record cannot be written, said at the row under `given`.
    """

    clean = clean_record(held, needles=needles, credentials=credentials, at=at)
    with placed_at(f"{at.by_name()} under {given}"):
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(clean.model_dump_json(indent=2) + "\n", encoding="utf-8")


def clean_line(
    line: str, needles: Needles | None, credentials: frozenset[str]
) -> str | None:
    """The line as the command prints it: itself when no reading of it carries a configured credential or a needle; else its place and met()'s words for what it carries, never the text; None when nothing printable is left.

    The place is the words before the first `: `, kept when those carry none.

    The one printer's check, over every line of the run: a source's line, the tier file's and
    each problem. A problem is a held reason or a gate's own words, each held to this check
    already, so a hit here is the needle file or the credentials contradicting the run's own
    names. Every text this returns passed met(): the replacement is checked as the line was, and
    when even it carries one, a credential spelled like the fill's own words, the answer is None
    and the printer prints nothing, so no fixed wording of this check can print what it
    withholds.
    """

    hit = met(line, needles, credentials)
    if hit is None:
        return line

    place, _, _ = line.partition(": ")
    replacement = f"a line withheld, it {CARRIES} {hit.words}"
    if met(place, needles, credentials) is None:
        replacement = f"{place}: {replacement}"

    return replacement if met(replacement, needles, credentials) is None else None


def work_settled(
    folder: Path,
    listed: set[str],
    outcomes: Sequence[SourceFill],
    needles: Needles | None,
    given: Given,
    credentials: frozenset[str],
) -> None:
    """The tier's work folder after the run: the records of the held hashes absent from the tables, and no other, whatever a hash or a source went through.

    Under every source folder of it, a record of a source the tier no longer lists, or of a
    source the run read whose hash its fill does not want, is removed; a source the run did not
    read, with no sessions file or a table the reader refused, keeps its records, the one
    exception, since the run knows nothing of its held hashes; every wanted record is written
    through the one writer, cut to the texts carrying no credential and no needle, said at its
    row. One rule over the listing, the fills'
    final rows and their held sets, so no path through a run leaves a record a table contradicts.

    The tier's folder under the work folder is addressed by the root's name and never said by
    it: a removal is said at the work folder as the operator gave it, `given`, under a fixed
    role, since the root's resolved name is one a root given as `.` never spelled, and a write
    at its row under the same.

    Raises:
        ValueError: a record's identity carries a credential or a needle, as clean_record() refuses it.
        OSError: a record cannot be removed, said at the work folder, or written, said at its row.
    """

    wanted = {
        str(outcome.source): outcome.records
        for outcome in outcomes
        if outcome.records is not None
    }
    with placed_at(f"the tier's work folder under {given}"):
        if is_folder_at(folder):
            for source_folder in folder.iterdir():
                name = source_folder.name
                if not is_folder_at(source_folder) or (
                    name in listed and name not in wanted
                ):
                    continue

                kept = wanted.get(name, {})
                for record in source_folder.glob("*.json"):
                    if RECORD_NAME.fullmatch(record.stem) and record.stem not in kept:
                        record.unlink()

    for name, records in wanted.items():
        for digest, (at, record) in records.items():
            held_written(
                folder / name / f"{digest}.json",
                at,
                given,
                record,
                needles,
                credentials,
            )


def rejudged(
    source: Listed,
    *,
    sessions: Sequence[SessionRow],
    rows: Sequence[ContinuationRow],
    needles: Needles | None,
    credentials: frozenset[str],
    problems: list[str],
) -> list[str]:
    """Every landed row of a session in the table re-judged against the run's needles and credentials before the new work: the session of each row that carries one, in row order.

    A hit is said at the table's own row, so the row leaves the rewrite and the fill continues
    the session again, whose outcome settles its record. A row of a session the table no longer
    holds leaves the rewrite unread, as it would without the needles.
    """

    in_table = {session.session_sha256 for session in sessions}
    held: list[str] = []
    for number, row in enumerate(rows, 1):
        if row.session_sha256 not in in_table:
            continue

        unfit = carried_hold(row, needles, credentials)
        if unfit is None:
            continue

        problems.append(f"{source}/{CONTINUATIONS_FILE} row {number}: {unfit.reason}")
        held.append(row.session_sha256)

    return held


def rows_of[Row: BaseModel](
    path: Path, table: Table[Row], problems: list[str], place: str
) -> list[Row] | None:
    """The table's rows when the file is there, an empty list when it is not, None with the problem noted at `place`, the source and the file's role, when the reader refuses it.

    Raises:
        OSError: the file cannot be read, said at `place`.
    """

    if not is_there(path):
        return []

    try:
        with placed_at(place):
            return read_rows(path, table)
    except StoreError as error:
        problems.append(f"{place}: {error}")
        return None


async def each_continued(
    pending: Sequence[SessionRow],
    plans: dict[str, SessionPlan],
    facts: dict[str, list[str]],
    counter: Callable[[Sequence[str]], list[int]],
    ask: Ask,
    parallel: int,
) -> list[Continued | Unfit]:
    """Every pending session continued under its plan, up to `parallel` at once, the results in the sessions' order."""

    gate = asyncio.Semaphore(parallel)

    async def one(session: SessionRow) -> Continued | Unfit:
        async with gate:
            return await continued(
                session.messages,
                plans[session.session_sha256],
                counter,
                facts.get(session.session_sha256, []),
                ask,
            )

    return list(await asyncio.gather(*(one(session) for session in pending)))


def spec_under(path: Path) -> ContinuationSpec | None:
    """The continuation spec the table at `path` carries in its file metadata under CONTINUATIONS_SPEC_KEY, the one statement of what its rows stand under; None when it carries none.

    Raises:
        StoreError: no Parquet file the reader takes, or a spec the loader or its contract refuses, by the key and the kind.
        OSError: the file cannot be opened or read, with its errno, for the caller's placing.
    """

    with opened(path) as reader:
        text = reader.metadata().get(CONTINUATIONS_SPEC_KEY)

    if text is None:
        return None

    try:
        with placed_at(f"metadata {CONTINUATIONS_SPEC_KEY}"):
            return validated(loaded_json(text.encode("utf-8")), ContinuationSpec)
    except JsonLineError as error:
        refuse(StoreError(f"metadata {CONTINUATIONS_SPEC_KEY}: {error}"))
    except RefusalError as error:
        refuse(StoreError(f"metadata {CONTINUATIONS_SPEC_KEY}: {stored_detail(error)}"))


def spec_stood(path: Path, problems: list[str], place: str) -> ContinuationSpec | None:
    """The spec the continuations table at `path` stands under, for the fill and root check alike: None for no table; None with the problem noted at `place` when the table carries no spec or its spec is refused.

    Raises:
        OSError: the file cannot be opened or read, said at `place`.
    """

    if not is_there(path):
        return None

    try:
        with placed_at(place):
            stood = spec_under(path)
    except StoreError as error:
        problems.append(f"{place}: {error}")
        return None

    if stood is None:
        problems.append(f"{place}: {NO_SPEC_CARRIED}")

    return stood


def spec_metadata(spec: ContinuationSpec) -> dict[str, str]:
    """The file metadata a continuations table is written with: the run's spec as JSON under its key, its strings passed through met() at the run's head by spec_checked."""

    return {CONTINUATIONS_SPEC_KEY: spec.model_dump_json()}


def spec_checked(
    spec: ContinuationSpec, needles: Needles | None, credentials: frozenset[str]
) -> None:
    """The run's spec held to the configured credentials and the needles before any write, since its strings, the prompts file's products and versions, go into tier.yaml and every table's metadata: a hit refuses the run with every table as it was.

    Raises:
        ValueError: a string of the spec carries a credential or a needle, said by the file's role, met()'s words and the field's place, never the value.
    """

    document = spec.model_dump(mode="json")
    for loc, text in strings_in(document):
        hit = met(text, needles, credentials)
        if hit is not None:
            where = located(loc, document, ContinuationSpec, None).line
            raise ValueError(
                f"the prompts file's spec {CARRIES} {hit.words} at {where}"
            )


@dataclass(frozen=True)
class RunFacts:
    """What every source of one run is filled under: the tier's root, its folder under the work folder, the run's spec from the prompts file, the tier's seed and its counter."""

    root: Path
    work: Path
    spec: ContinuationSpec
    seed: int
    counter: Callable[[Sequence[str]], list[int]]


async def filled(
    source: Relative,
    *,
    position: int,
    under: RunFacts,
    options: ContinueOptions,
    ask: Ask,
) -> SourceFill:
    """One source's fill: every landed row re-judged against the needles and the credentials, the sessions without a current row continued, and the file rewritten whole when the rows to write differ from the rows read.

    A row is current when its style is its session model's and that style's rows stand under
    the run's prompts: the spec they were written under, which the table carries in its own
    file metadata, agrees with the run's on the style's prompt and the reviewer prompt; a table
    carrying no spec is refused by place and kind and its source left alone. The rows to write are the current rows
    and the new ones, one per session hash in the sessions' order; they differ when one landed,
    one left for a needle, one lost its session or went stale, never by their count. The records
    are the last holds of the hashes absent from the rows written, whether a hash was attempted,
    re-judged or kept; continue_tier settles the tier's work folder to them once every source is
    in. The table is rewritten with the run's spec in its metadata when the rows to write
    differ or when it stood under another spec, rows or none, so after a fill every table of a
    reconciled source that exists says the run's spec, a skipped source's table keeps the spec
    it had, and an absent table stays absent while the source has no row to write. A source
    with no sessions file is one problem;
    a table the reader refuses is one problem and the source is left alone, its records with it.
    The source folder's lock is held from the reads to the write. `position` is the source's
    place in the tier's listing, counted from one, which a refusal of a held record's own
    identity names the source by.

    Raises:
        OSError: the source folder cannot be opened, or a table cannot be read or written.
        RunStoppedError: the run stopped while a session's calls were in flight.
    """

    name = Listed(source.name)
    folder = under.root / source
    spec = under.spec
    counter = under.counter
    problems: list[str] = []
    with locked(folder, str(source)):
        if not is_there(folder / SESSIONS_FILE):
            return SourceFill(
                name, 0, 0, 0, 0, 0, 0, {}, [f"{name}: no sessions file"], None
            )

        read = tables_read(folder, name, problems)
        if read is None:
            return SourceFill(name, 0, 0, 0, 0, 0, 0, {}, problems, None)

        sessions, trajectories, rows, stood = read
        current_under = current_styles(stood, spec)
        facts = facts_of(trajectories)
        plans = plans_of(sessions, options, options.prompts.texts, under.seed)
        left = rejudged(
            name,
            sessions=sessions,
            rows=rows,
            needles=options.needles,
            credentials=options.credentials,
            problems=problems,
        )
        by_session = {row.session_sha256: row for row in rows}
        current = {
            session.session_sha256: by_session[session.session_sha256]
            for session in sessions
            if session.session_sha256 in by_session
            and session.session_sha256 not in left
            and not stale_fields(
                by_session[session.session_sha256],
                session_model=session.session_model,
                current=current_under,
            )
        }
        # Each row keeps the row number the table gave it at the read, so a held line names the file's own row however the rows are filtered or repeated.
        pending = [
            (number, session)
            for number, session in enumerate(sessions, 1)
            if session.session_sha256 not in current
        ]

        made = await each_continued(
            [session for _, session in pending],
            plans,
            facts,
            counter,
            ask,
            options.parallel,
        )

        # Each attempt's outcome by the session's hash: the table and the work folder are settled from these maps below, never per attempt.
        landed: dict[str, ContinuationRow] = {}
        holds: dict[str, tuple[RowPlace, HeldContinuation]] = {}
        posts: list[tuple[RowPlace, MeasuredPost]] = []
        held = 0
        calls = 0
        retried = summed_retries(outcome.retried_by_kind for outcome in made)
        for (number, session), outcome in zip(pending, made, strict=True):
            calls += outcome.calls
            at = RowPlace(name, position, number)
            plan = plans[session.session_sha256]
            posts.extend(
                (at, measured_post(session, plan, counts)) for counts in outcome.posts
            )
            row = None
            if isinstance(outcome, Continued):
                row = row_or_unfit(
                    session,
                    plan=plan,
                    made=outcome,
                    needles=options.needles,
                    credentials=options.credentials,
                )
            unfit = outcome if isinstance(outcome, Unfit) else row
            if isinstance(unfit, Unfit):
                held += 1
                problems.append(f"{at.by_name()}: {unfit.reason}")
                holds[session.session_sha256] = (at, held_record(session, plan, unfit))
                continue

            assert isinstance(row, ContinuationRow)
            landed[session.session_sha256] = row

        written = rows_to_write(sessions, current, landed)
        if written != rows or (stood is not None and stood != spec):
            with placed_at(f"{name}/{CONTINUATIONS_FILE}"):
                write_rows(
                    folder / CONTINUATIONS_FILE,
                    CONTINUATIONS_TABLE,
                    written,
                    metadata=spec_metadata(spec),
                )

        in_rows = {row.session_sha256 for row in written}
        wanted = {
            digest: hold for digest, hold in holds.items() if digest not in in_rows
        }

    return SourceFill(
        name,
        len(sessions),
        len(current),
        len(landed),
        held,
        len(left),
        calls,
        retried,
        problems,
        wanted,
        posts,
    )


def rows_to_write(
    sessions: Sequence[SessionRow],
    current: dict[str, ContinuationRow],
    landed: dict[str, ContinuationRow],
) -> list[ContinuationRow]:
    """The rows the table is to hold: one per session hash, the current row or the one landed now, in the sessions' order; a hash the table repeats under two source ids has one continuation, as root check holds the file to."""

    kept: dict[str, ContinuationRow] = {}
    for session in sessions:
        row = current.get(session.session_sha256) or landed.get(session.session_sha256)
        if row is not None:
            kept.setdefault(session.session_sha256, row)

    return list(kept.values())


def tables_read(folder: Path, name: Listed, problems: list[str]) -> TablesRead | None:
    """The source's three tables read under the lock: the sessions, the trajectories and the continuation rows with the spec their table carries; None, said at the file, when the reader refused a table or the continuations table carries no spec.

    Raises:
        OSError: a table cannot be read, said at the file.
    """

    sessions = rows_of(
        folder / SESSIONS_FILE, SESSIONS_TABLE, problems, f"{name}/{SESSIONS_FILE}"
    )
    trajectories = rows_of(
        folder / TASKS_FILE, TASKS_TABLE, problems, f"{name}/{TASKS_FILE}"
    )
    place = f"{name}/{CONTINUATIONS_FILE}"
    rows = rows_of(folder / CONTINUATIONS_FILE, CONTINUATIONS_TABLE, problems, place)
    if sessions is None or trajectories is None or rows is None:
        return None

    stood = spec_stood(folder / CONTINUATIONS_FILE, problems, place)
    if stood is None and is_there(folder / CONTINUATIONS_FILE):
        return None

    return sessions, trajectories, rows, stood


def measured_post(
    session: SessionRow, plan: SessionPlan, counts: PostCounts
) -> MeasuredPost:
    """One compaction reply as the run's report keeps it: the plan's compactor by its id, the session, the checkpoint the post was for and its two counts."""

    return MeasuredPost(
        compactor=plan.compactor.id,
        source=session.source,
        session_sha256=session.session_sha256,
        checkpoint=counts.checkpoint,
        posted=counts.posted,
        provider=counts.provider,
    )


def report_written(
    work: Path,
    report: ContinueReport,
    *,
    started: datetime,
    needles: Needles | None,
    credentials: frozenset[str],
    given: Given,
) -> str:
    """The run's report written under the tier's work folder as continue-<UTC stamp>.json, the stamp the run's own `started`, every string of it held to the configured credentials and the needles as a held record's are; the file's name.

    The strings are the compactors' ids, the operator's own flags, the sources' names and the
    sessions' ids, so a hit is the needle file or the credentials contradicting the run's own
    names, refused by the field's place and met()'s words, never the value.

    Raises:
        ValueError: a string of the report carries a credential or a needle.
        OSError: the report cannot be written, said at the work folder as the operator gave it.
    """

    document = report.model_dump(mode="json")
    for loc, text in strings_in(document):
        hit = met(text, needles, credentials)
        if hit is not None:
            where = located(loc, document, ContinueReport, None).line
            raise ValueError(f"the run's report {CARRIES} {hit.words} at {where}")

    name = f"continue-{started.strftime(REPORT_STAMP)}.json"
    with placed_at(f"the tier's work folder under {given}"):
        work.mkdir(parents=True, exist_ok=True)
        (work / name).write_text(
            report.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

    return name


def stopping(stop: threading.Event) -> Callable[[int, FrameType | None], NoReturn]:
    """The handler the fill puts on the stop signals: `stop` set first, so a retry's wait, slept on a thread the loop's close would wait for, wakes at once, then the convention's own raise."""

    def handler(signum: int, frame: FrameType | None) -> NoReturn:
        stop.set()
        raise_stopped(signum, frame)

    return handler


def tier_file_read(root: Path) -> TierFile:
    """tier.yaml under the root, read under its contract: the tokenizer every turn, window and checkpoint is counted under, the seed the deals run under, and the file the spec is pinned in.

    Raises:
        ValueError: tier.yaml is refused by the loader or its contract, by its place and kind.
        OSError: the file cannot be read, said at tier.yaml.
    """

    try:
        with placed_at(TIER_FILE):
            return parsed(root / TIER_FILE, TierFile)
    except (RefusalError, yaml.YAMLError) as error:
        refuse(ValueError(f"{TIER_FILE}: {stored_refusal(error)}"))


def pinned(root: Path, declared: TierFile, spec: ContinuationSpec) -> bool:
    """tier.yaml with the spec in it, written whole to a part beside it and moved over it, when its spec is not this one already; whether it was written.

    Raises:
        ValueError: tier.yaml with the spec would not read back as written, by its field.
        OSError: the part cannot be written or moved into place, said at the file.
    """

    if declared.continuations == spec:
        return False

    try:
        data = yaml_bytes(declared.model_copy(update={"continuations": spec}))
    except UnwritableError as error:
        refuse(ValueError(f"{TIER_FILE}: {error.detail('tier file')}"))

    path = root / TIER_FILE
    part = path.with_name(path.name + PART_SUFFIX)
    with placed_at(TIER_FILE):
        part.write_bytes(data)
        part.replace(path)

    return True


async def filled_all(
    sources: Sequence[Relative], *, under: RunFacts, options: ContinueOptions
) -> list[SourceFill]:
    """Every source filled in order through one asker, opened for the run and closed with it."""

    async with options.calls.asker(
        options.endpoints,
        options.retry,
        options.clock,
        options.stop,
        options.needles,
        options.credentials,
    ) as ask:
        return [
            await filled(
                source, position=position, under=under, options=options, ask=ask
            )
            for position, source in enumerate(sources, 1)
        ]


@dataclass(frozen=True)
class TierFill:
    """What a run of the fill did: each source's outcome, whether the spec was written into tier.yaml now, the closing lines and the report.

    The count ratio lines the run's posts measured per compactor, the problem lines the cap
    rows earned, and the report file's name under the tier's work folder.
    """

    outcomes: list[SourceFill]
    pinned: bool
    ratios: list[str]
    problems: list[str]
    report: str


def continue_tier(options: ContinueOptions) -> TierFill:
    """Fill every source's continuations file under the tier, in source order, settle the tier's work folder to the held records, write the run's report there, and pin the prompts file's spec in tier.yaml.

    A stop signal during the fill sets the options' stop before the convention's raise, so the
    exit waits on no sleeping retry; the source in flight is left as it was and the work folder
    unsettled until a run completes. tier.yaml pins the run's spec exactly when every table says
    it, a table of no rows counting as saying it: a run that reconciled every source pins, one
    that held every session included, while a run that reconciled no source (nothing read,
    nothing written) or skipped a source whose sessions table the reader refused pins nothing,
    so that source's rows never pass as current under a spec they were not written under; until
    the pin each rewritten table says in its own metadata which spec it stands under. The report
    holds every compaction reply's two counts, and the count ratio lines and the cap rows'
    problem lines are read off it.

    Raises:
        ValueError: tier.yaml is refused, a group's flags cannot be posted under, the prompts file's spec, a held record's identity or the report carries a credential or a needle, or tier.yaml with the spec would not read back.
        OSError: the tier cannot be listed, or a file cannot be read or written.
    """

    root = options.root.path
    with placed_at(f"under {options.root.given}"):
        listing = listing_of(root)

    started = datetime.now(UTC)
    declared = tier_file_read(root)
    spec = spec_of(options.prompts.texts)
    spec_checked(spec, options.needles, options.credentials)
    work = options.work.path / root.name
    under = RunFacts(root, work, spec, declared.seed, counter_for(declared.tokenizer))
    sources = listing.folders_matching(SOURCE_FOLDERS)
    with handling(dict.fromkeys(STOP_SIGNALS, stopping(options.stop))):
        outcomes = run_stoppable(filled_all(sources, under=under, options=options))

    work_settled(
        work,
        {source.name for source in sources},
        outcomes,
        options.needles,
        options.work.given,
        options.credentials,
    )
    placed = [post for outcome in outcomes for post in outcome.posts]
    report = ContinueReport(
        started=started.isoformat(), posts=[post for _, post in placed]
    )
    name = report_written(
        work,
        report,
        started=started,
        needles=options.needles,
        credentials=options.credentials,
        given=options.work.given,
    )
    ratios, problems = count_lines(
        [(f"{at.by_name()}: checkpoint {post.checkpoint}", post) for at, post in placed]
    )
    # tier.yaml pins the run's spec exactly when every table says it: a run that reconciled every source pins, a run that reconciled none or skipped one pins nothing.
    reconciled = [outcome.records is not None for outcome in outcomes]
    if not reconciled or not all(reconciled):
        return TierFill(outcomes, False, ratios, problems, name)

    return TierFill(outcomes, pinned(root, declared, spec), ratios, problems, name)

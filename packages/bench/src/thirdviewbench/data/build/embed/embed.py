"""The fill of a tier's embeddings tables: per source, each session whose text has no row under the model gets its human and assistant turns embedded in batches through the embed call, and the table is rewritten whole, ordered by model and session.

The turns, joined in order, go less the shared lines, cut to a known model's token limit and sent
whole to a model the encoding table does not know. A row is tied to the text it embeds by its input_sha256: a
session whose row under the model carries its current text's digest is skipped, one whose text
moved, the source's shared lines having moved with the sessions beside it, is embedded again and
its row replaced, and one with no row is added. A row whose text stands while its input kind or
its cut moved, a shared line falling past the cut, is rewritten with its vector kept and no
request, so an incremental table equals a fresh fill's.

A source's shared lines are read at fill time from the human and assistant turns of the sessions
the table holds: a trimmed line of SHARED_LINE_CHARACTERS or more that at least
SHARED_LINE_SESSIONS sessions and at least SHARED_LINE_PERCENT of those sessions hold, and none
under SHARED_LINES_FLOOR sessions. The strip drops whole lines from the text embedded and nothing from
the stored row, the row's input names which text went, and a text the strip empties goes raw.
"""

import hashlib
import threading
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cache, cached_property
from itertools import batched
from pathlib import Path
from types import FrameType
from typing import NoReturn, Self

import tiktoken
from pydantic import BaseModel

from thirdviewbench.arguments import GivenFolder, placed_at
from thirdviewbench.contracts.embed import Embedding, EmbedRequest, Vector
from thirdviewbench.contracts.refusal import RefusalError, refuse, stored_detail
from thirdviewbench.contracts.root import Input, SessionId
from thirdviewbench.contracts.store import (
    EMBEDDINGS_FILE,
    SESSIONS_FILE,
    TIER_FILE,
    EmbeddingRow,
    SessionRow,
)
from thirdviewbench.data.audit.call.chat import Posting
from thirdviewbench.data.audit.call.retry import Clock, Retry
from thirdviewbench.data.build.build.tier import declared_in_tier
from thirdviewbench.data.build.check.records import SOURCE_FOLDERS
from thirdviewbench.data.build.embed import embedder
from thirdviewbench.data.build.folder.listing import Listed, Relative, listing_of
from thirdviewbench.data.build.folder.locks import locked
from thirdviewbench.data.build.text.turns import human_and_assistant_turns
from thirdviewbench.data.store import (
    EMBEDDINGS_TABLE,
    SESSIONS_TABLE,
    StoreError,
    Table,
    read_rows,
    write_rows,
)
from thirdviewbench.readers.unread import is_there
from thirdviewbench.stopping import STOP_SIGNALS, handling, raise_stopped
from thirdviewbench.workers import Endpoints, GroupedModel, refuse_ungrouped

# What a row embedded when no line of its human and assistant turns went: none was shared, or the strip would have emptied them.
RAW_INPUT: Input = "human_and_assistant_turns"

# What a row embedded when the source's shared lines were dropped from its human and assistant turns.
STRIPPED_INPUT: Input = "human_and_assistant_turns_without_shared_lines"

# A trimmed line of fewer characters than this is never a shared line, whatever its share.
SHARED_LINE_CHARACTERS = 20

# The fewest sessions a line sits in to be a shared line, whatever its share: a line one session alone holds is its own.
SHARED_LINE_SESSIONS = 2

# The least share of a source's readable sessions, in percent, a line sits in to be a shared line.
SHARED_LINE_PERCENT = 20

# A source with fewer readable sessions than this has no shared line: a share over so few says nothing.
SHARED_LINES_FLOOR = 3

# Requests in flight at once in the embed call when --window names none.
DEFAULT_WINDOW = 4

# Texts in one request of the embed call when the options name no other batch: 32 texts of at most TOKEN_LIMIT tokens each stay under the 300,000 tokens OpenAI caps one embeddings request at.
DEFAULT_BATCH = 32

# The most tokens one text may hold, as OpenAI documents the text-embedding-3 family and ada-002, under the encoding each counts by; a model absent here takes its text whole, its own limit the route's to refuse.
TOKEN_LIMIT = 8191
ENCODINGS: dict[str, str] = {
    "text-embedding-3-small": "cl100k_base",
    "text-embedding-3-large": "cl100k_base",
    "text-embedding-ada-002": "cl100k_base",
}


@dataclass(frozen=True)
class Calls:
    """The embed call the fill makes. The tests put a stand-in here."""

    embed: embedder.Embed = embedder.embed


@dataclass(frozen=True)
class Options:
    """One fill's command line, with what no flag sets: the texts per request, the call a test replaces, the clock and the stop. The model and the endpoint groups have no default: a fill names both, the model as NAME:model on one of the groups."""

    root: GivenFolder
    model: GroupedModel
    endpoints: Endpoints
    window: int = DEFAULT_WINDOW
    batch: int = DEFAULT_BATCH
    retry: Retry = field(default_factory=Retry)
    calls: Calls = Calls()
    clock: Clock = field(default_factory=Clock)
    stop: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self) -> None:
        """Refuse a model on no group named, so no fill starts outside the groups, and a batch under one text, which no request carries."""

        refuse_ungrouped(self.endpoints, [self.model])
        if self.batch < 1:
            raise ValueError(f"a batch is one text or more, not {self.batch}")


@dataclass(frozen=True)
class Filled:
    """One source's fill.

    The rows its table holds after it, the rows added for sessions with none, the rows replaced
    for sessions whose text moved or whose input kind or cut moved while the text stood (their
    vectors kept, no request), the texts cut to a known model's token limit among both, the
    route calls the records report for its requests, retries included, and the problems met,
    each naming the source or the session.
    """

    source: Listed
    rows: int
    added: int
    replaced: int
    cut: int
    calls: int
    problems: list[str]


@dataclass(frozen=True)
class Stored:
    """A source's two tables as the fill reads them under the source folder's lock: its sessions, and the embedding rows its table holds, each in file order."""

    sessions: list[SessionRow]
    rows: list[EmbeddingRow]


@dataclass(frozen=True)
class Text:
    """One session's text as it goes to the route: the session by its id, which text of its human and assistant turns it is, and whether it was cut to a known model's token limit.

    Made from the turns by of_turns alone, so the input never disagrees with the text.
    """

    session: SessionId
    text: str
    input: Input
    cut: bool

    @cached_property
    def sha256(self) -> str:
        """The digest of the text as it goes to the route, which its row carries as input_sha256."""

        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @classmethod
    def of_turns(
        cls, session: SessionId, turns: str, shared: frozenset[str], model: str
    ) -> Self:
        """The turns less the shared lines, the kept lines joined with the newlines they had and trimmed as the turns were, under STRIPPED_INPUT, or the turns themselves under RAW_INPUT when no line went or none was left.

        Cut to a known model's token limit either way, and whole for a model the table does not
        know.
        """

        lines = turns.splitlines(keepends=True)
        kept = [line for line in lines if line.strip() not in shared]
        stripped = "".join(kept).strip()
        if len(kept) == len(lines) or stripped == "":
            within, was_cut = cut(turns, model)
            return cls(session, within, RAW_INPUT, was_cut)

        within, was_cut = cut(stripped, model)
        return cls(session, within, STRIPPED_INPUT, was_cut)


@dataclass(frozen=True)
class Batch:
    """One request of the call: the texts of up to the options' batch of sessions, and those sessions in the texts' order, so each vector of the answer lands on its own session.

    Attributes:
        position: the request's place among the source's, 1-based, which a refusal names.
        request: the request as the call reads it, its id the position.
        sessions: the sessions whose texts the request carries, in the texts' order.
    """

    position: int
    request: EmbedRequest
    sessions: list[Text]


@dataclass
class Outgoing:
    """The source's requests as the call pulls them, up to its window ahead of the answers, and none past a halt.

    A first vector of another length than the file's means every later one would be refused too,
    so the batches after it are not paid for.
    """

    batches: list[Batch]
    sent: int = 0
    halted: bool = False

    def __iter__(self) -> Iterator[EmbedRequest]:
        """The requests in order until the halt, the texts sent counted."""

        for batch in self.batches:
            if self.halted:
                return

            self.sent += len(batch.sessions)
            yield batch.request


@cache
def encoding(name: str) -> tiktoken.Encoding:
    """The tiktoken encoding, loaded once."""

    return tiktoken.get_encoding(name)


def shared_lines(turns: Collection[str]) -> frozenset[str]:
    """The lines the turns share: each trimmed line of SHARED_LINE_CHARACTERS or more that at least SHARED_LINE_SESSIONS turns and SHARED_LINE_PERCENT of the turns hold, counted once per turn, and none under SHARED_LINES_FLOOR turns."""

    if len(turns) < SHARED_LINES_FLOOR:
        return frozenset()

    counts = Counter(
        line
        for turn in turns
        for line in {raw.strip() for raw in turn.splitlines()}
        if len(line) >= SHARED_LINE_CHARACTERS
    )

    return frozenset(
        line
        for line, count in counts.items()
        if count >= SHARED_LINE_SESSIONS
        and count * 100 >= SHARED_LINE_PERCENT * len(turns)
    )


def within_limit(coder: tiktoken.Encoding, tokens: list[int]) -> str:
    """The longest prefix of the tokens that ends on a whole character and re-encodes to at most TOKEN_LIMIT tokens.

    A token can end inside a multi-byte character, and a prefix of the tokens can re-encode to more
    tokens than it held, so the cut backs off a token at a time until both hold.
    """

    count = TOKEN_LIMIT
    while count > 0:
        try:
            text = coder.decode_bytes(tokens[:count]).decode("utf-8")
        except UnicodeDecodeError:
            count -= 1
            continue

        if len(coder.encode_ordinary(text)) <= TOKEN_LIMIT:
            return text

        count -= 1

    return ""


def cut(text: str, model: str) -> tuple[str, bool]:
    """The text within the model's limit, and whether it was cut: the first TOKEN_LIMIT tokens of the model's encoding when it is known.

    A model with no encoding here sends its text whole: a text past the route's limit is the
    route's own 400 or 413, the request's failed record by its status and one problem per
    session in it, as a 503 past the retries is, never a silent cut.
    """

    name = ENCODINGS.get(model)
    if name is None:
        return text, False

    coder = encoding(name)
    tokens = coder.encode_ordinary(text)
    if len(tokens) <= TOKEN_LIMIT:
        return text, False

    return within_limit(coder, tokens), True


def turns_of(
    sessions: Sequence[SessionRow], source: Listed
) -> tuple[dict[SessionId, str], list[str]]:
    """The human and assistant turns of each session by its id, in table order, and a problem per session without one, by its row in the sessions table, which counts in no share and sends nothing to the route."""

    turns: dict[SessionId, str] = {}
    problems = []
    for number, row in enumerate(sessions, 1):
        turn = human_and_assistant_turns(row.messages)
        if turn is None:
            problems.append(
                f"{source}/{SESSIONS_FILE} row {number}: no human or assistant message with text to embed"
            )
            continue

        turns[row.session_sha256] = turn

    return turns, problems


def texts_of(
    sessions: Sequence[SessionRow],
    present: dict[SessionId, EmbeddingRow],
    source: Listed,
    model: str,
) -> tuple[dict[SessionId, Text], dict[SessionId, EmbeddingRow], list[str]]:
    """The text of each session whose row under the model, in `present`, does not carry the text's digest, by session id in table order; the rows whose text stands while the input kind or the cut moved, rewritten with the vector kept; turns_of's problems.

    Each text goes less the lines the source's sessions share, cut to a known model's token limit
    or whole for a model the table does not know. A shared line past the cut changes what the row
    says went and not the text that went: such a row is rewritten, not re-embedded, so the table
    equals a fresh fill's.

    The shared lines are read over every session of the source, the ones with rows included, so
    two fills of one source agree on them whatever each had to add.
    """

    turns, problems = turns_of(sessions, source)
    shared = shared_lines(turns.values())
    texts = {}
    refreshed = {}
    for session, turn in turns.items():
        text = Text.of_turns(session, turn, shared, model)
        row = present.get(session)
        if row is None or row.input_sha256 != text.sha256:
            texts[session] = text
        elif (row.input, row.cut) != (text.input, text.cut):
            refreshed[session] = row.model_copy(
                update={"input": text.input, "cut": text.cut}
            )

    return texts, refreshed, problems


def batches_of(texts: Sequence[Text], size: int) -> list[Batch]:
    """The texts in requests of `size` at most, in order, the last one shorter, each request's id its 1-based position."""

    return [
        Batch(
            position,
            EmbedRequest(id=str(position), texts=[text.text for text in group]),
            list(group),
        )
        for position, group in enumerate(batched(texts, size), 1)
    ]


def unanswered_words(record: Embedding) -> str | None:
    """Why a record makes no row, or None for an answered one: the route failed the request, by its kind and status alone, or held it."""

    if record.failure is not None:
        return f"the route failed the request after {record.attempts} call(s): {record.failure.words}"

    if record.hold is not None:
        return f"the route held the request until {record.hold.reset_at:.0f}: a rerun asks it again"

    return None


def mismatched_words(record: Embedding, batch: Batch) -> str | None:
    """Why an answered record makes no row for its batch, or None: the record carries another count of vectors than the request's texts, which refuses that request alone, by its figures, so the source's other requests go on."""

    if len(record.vectors) != len(batch.sessions):
        return f"the record carries {len(record.vectors)} vector(s) for {len(batch.sessions)} text(s)"

    return None


def row_of(
    vector: Vector, text: Text, model: GroupedModel, source: Listed
) -> EmbeddingRow:
    """The row one vector of an answered record makes for its session under the source, under the model the fill asked for, which the record was held to before it came here, tied to the text by its digest.

    The row's tokens are None: the route counts a request's prompt tokens over its whole input,
    so no text of a batch has a count of its own, and a count that depended on which texts shared
    the request would make two fills of one source disagree.

    Raises:
        RefusalError: a value the record echoed is outside the row's contract, said by its place and kind through the position renderer, never by pydantic's message.
    """

    document = {
        "source": source,
        "session_sha256": text.session,
        "input_sha256": text.sha256,
        "embed_model": model.id,
        "input": text.input,
        "cut": text.cut,
        "tokens": None,
        "vector": vector,
    }
    return EmbeddingRow.model_validate(document)


def rows_or_refusal(
    record: Embedding, batch: Batch, count: int, model: GroupedModel, source: Listed
) -> list[EmbeddingRow]:
    """The rows of the batch's request, one per text in order, or its refusal by the request's position of `count`, which ends the fill.

    The refusal is fixed words when the record names another model than the fill asked for, a
    fault of the whole run, and the place and kind when a value it echoed is outside the row's
    contract; a record with another count of vectors than texts never comes here,
    mismatched_words having refused its request alone.

    Raises:
        ValueError: the record's requested model is not the fill's, or a row is outside its contract.
    """

    position = batch.position
    if record.requested_model != model.id:
        raise ValueError(
            f"request {position} of {count}: the record names another model than asked"
        )

    try:
        return [
            row_of(vector, text, model, source)
            for vector, text in zip(record.vectors, batch.sessions, strict=True)
        ]
    except RefusalError as refusal:
        refuse(ValueError(f"request {position} of {count}: {stored_detail(refusal)}"))


def table_rows[Row: BaseModel](path: Path, table: Table[Row]) -> list[Row]:
    """The table at `path` read whole, empty when the file is not there.

    Raises:
        StoreError: the file is no table of the store, or a row is outside its record, by position and kind.
        OSError: the file cannot be read.
    """

    if not is_there(path):
        return []

    return read_rows(path, table)


def stored_of(folder: Path) -> Stored:
    """The source's sessions and embeddings tables as they stand under its folder, each empty when its file is not there.

    Raises:
        StoreError: a file that is no table of the store, or a row outside its record, by position and kind.
        OSError: a file cannot be read.
    """

    return Stored(
        table_rows(folder / SESSIONS_FILE, SESSIONS_TABLE),
        table_rows(folder / EMBEDDINGS_FILE, EMBEDDINGS_TABLE),
    )


def width_under(rows: Sequence[EmbeddingRow], model: GroupedModel) -> int:
    """The width of the vectors the rows hold under the model, 0 with none yet."""

    return next((len(row.vector) for row in rows if row.embed_model == model.id), 0)


def rewritten(
    rows: Sequence[EmbeddingRow],
    fresh: dict[SessionId, EmbeddingRow],
    model: GroupedModel,
    stale: frozenset[SessionId] = frozenset(),
) -> list[EmbeddingRow]:
    """The table's rows with each fresh row in place of its session's under the model, the fresh rows of sessions with no row under it added, and the stale rows dropped, ordered by model and session.

    A stale row is one whose text moved and whose replacement the route did not answer: left in
    place it would stand for a text it no longer embeds, and the check would pair over it as a
    current row; dropped, its session is one without a row until a fill answers.

    One order whatever the fills that made the table, so two tiers of the same sessions and
    models hold the same bytes, a fill that replaced a row or added one late included.
    """

    kept = [
        row
        for row in rows
        if not (
            row.embed_model == model.id
            and (row.session_sha256 in fresh or row.session_sha256 in stale)
        )
    ]

    return sorted(
        [*kept, *fresh.values()], key=lambda row: (row.embed_model, row.session_sha256)
    )


def filled(source: Relative, root: Path, options: Options) -> Filled:
    """One source's fill: the sessions whose text has no row under the model embedded, their texts in requests of the options' batch, the table rewritten whole with the rows it had, or left as it is when nothing is missing.

    A row whose text stands while its input kind or cut moved is rewritten with its vector kept
    and costs no request. A session without a human or assistant turn, a request the route failed
    or held, one the run's stop left unanswered or one whose record carries another count of
    vectors than texts, one problem per session in it, and a vector of another length than the
    model's rows hold are each one problem, the source's other rows written all the same; a
    session whose text moved and whose replacement went unanswered loses its stale row, so it
    stands as one without a row rather than as a current one; after a vector of another length
    the source's remaining requests go unsent, up to the window already in flight, and their
    texts are counted. A table the reader refuses, the sessions' or the embeddings', is one problem and
    the source is left alone. The source folder's lock is held from the read of the tables to the
    write, so fills of one source under two models take turns.

    Raises:
        ValueError: the endpoint's flags cannot be posted under, a record names another model than asked, or a row is outside its contract.
        OSError: the source folder cannot be opened, or a table cannot be read or written.
    """

    name = Listed(source.name)
    folder = root / source
    with locked(folder, str(source)):
        try:
            stored = stored_of(folder)
        except StoreError as error:
            return Filled(name, 0, 0, 0, 0, 0, [f"{name}: {error}"])

        present = {
            row.session_sha256: row
            for row in stored.rows
            if row.embed_model == options.model.id
        }
        texts, fresh, problems = texts_of(
            stored.sessions, present, name, options.model.id
        )
        batches = batches_of(list(texts.values()), options.batch)

        width = width_under(stored.rows, options.model)
        calls = 0
        outgoing = Outgoing(batches)
        if batches:
            posting = Posting(
                options.model.id,
                options.endpoints[options.model.endpoint],
                options.retry,
                options.clock,
                options.stop,
            )
            answered = options.calls.embed(posting, outgoing, options.window)
            # One record per request in request order, as many as the source handed out: fewer than the batches after a halt.
            for batch, record in zip(batches, answered, strict=False):
                if record is None:
                    problems.extend(
                        f"{name}/{text.session}: the request was left unanswered, the run stopped"
                        for text in batch.sessions
                    )
                    continue

                calls += record.attempts
                reason = unanswered_words(record) or mismatched_words(record, batch)
                if reason is not None:
                    problems.extend(
                        f"{name}/{text.session}: {reason}" for text in batch.sessions
                    )
                    continue

                answered_rows = rows_or_refusal(
                    record, batch, len(batches), options.model, name
                )
                for text, row in zip(batch.sessions, answered_rows, strict=True):
                    if width == 0:
                        width = len(row.vector)
                    if len(row.vector) != width:
                        problems.append(
                            f"{name}/{text.session}: a vector of length {len(row.vector)} beside the model's {width}"
                        )
                        outgoing.halted = True
                        continue

                    fresh[text.session] = row

        unsent = len(texts) - outgoing.sent
        if unsent:
            problems.append(
                f"{name}: {unsent} text(s) not sent after a vector of another length"
            )

        replaced = sum(1 for session in fresh if session in present)
        stale = frozenset(
            session for session in texts if session in present and session not in fresh
        )
        rows = list(stored.rows)
        if fresh or stale:
            rows = rewritten(stored.rows, fresh, options.model, stale)
            with placed_at(f"{name}/{EMBEDDINGS_FILE}"):
                write_rows(folder / EMBEDDINGS_FILE, EMBEDDINGS_TABLE, rows)

    return Filled(
        name,
        len(rows),
        len(fresh) - replaced,
        replaced,
        sum(row.cut for row in fresh.values()),
        calls,
        problems,
    )


def stopping(stop: threading.Event) -> Callable[[int, FrameType | None], NoReturn]:
    """The handler the fill puts on the stop signals: `stop` set first, so a retry's wait, slept on a thread the loop's close would wait for, wakes at once, then the convention's own raise."""

    def handler(signum: int, frame: FrameType | None) -> NoReturn:
        stop.set()
        raise_stopped(signum, frame)

    return handler


def embed(options: Options) -> list[Filled]:
    """Fill every source's embeddings table under the tier, in source order, and say what each fill did.

    tier.yaml names the tier's embedder by its id alone, and the endpoint group the fill goes
    through is --model's, NAME:model, so a tier whose tier.yaml names an embedder takes a --model
    of that id and is refused by place under another; a tier.yaml naming none, or a tier with
    none yet, takes any. A stop signal during a fill sets the options' stop before the
    convention's raise, so the exit waits on no sleeping retry.

    Raises:
        ValueError: tier.yaml is refused or names another embedder than --model's id, the endpoint's flags cannot be posted under, or a record is outside what the fill takes, as filled() raises it.
        OSError: the tier cannot be listed, or a table cannot be read or written.
    """

    with placed_at(f"under {options.root.given}"):
        listing = listing_of(options.root.path)

    declared = declared_in_tier(options.root.path, listing)
    if (
        declared is not None
        and declared.embedder is not None
        and declared.embedder != options.model.id
    ):
        raise ValueError(
            f"{TIER_FILE}: embedder names another id than --model, which names its endpoint group"
        )

    with handling(dict.fromkeys(STOP_SIGNALS, stopping(options.stop))):
        return [
            filled(source, options.root.path, options)
            for source in listing.folders_matching(SOURCE_FOLDERS)
        ]

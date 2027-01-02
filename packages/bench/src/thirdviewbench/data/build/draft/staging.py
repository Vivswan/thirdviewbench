"""The staging door: the sessions of a tier root build wrote, as the pipeline takes them under --log-format staging, each path a tier root.

A source folder under sources/ gives its source.yaml and LICENSE.md as the record's source block
and its sessions.parquet one row per session, the survey's facts of it and its messages in the
store's lean form, read through the store's reader: every row's facts off their columns with no
message opened, and a session's row whole at the estimate when it is selected and again at its
pull. The session's id is the row's, which root build hashed when it wrote the tier: the door
hands it on and hashes nothing. The model is the row's session_model as stored, absent under a chat
source by root check's own rule; the tier stores no language, so the run carries the survey's own
word for one it does not know. The tokens are counted anew under the run's reference tokenizer,
as the other doors count them; the tier stores no time, and no scrub runs here, since the stored
text is the scrubbed text the tier was built from, whose id covers it. The sessions worker reads
nothing here, so a patterns file has nothing to match, and a scrub list nothing it may change:
both are refused before any read.

A tier outside the writer's shape is refused whole, by the path's place, the source's position,
the row's position and the problem's kind, never a name under the tier or a byte of its text: a
root with no source folder under sources/ among the refusals, so a folder inside a tier given as
the root is never an empty run. One row per source and source id, and per source and picked
run, across every root given, this door's scope (the queues' reader holds the same rule by tier
and source across its roots): a second row under one is refused by both rows' positions,
whichever root comes first, never left to the census to choose a session by its length. A
session the pipeline would pay for and the writer refuse after is handed back as refused by the
door's own words, naming its source: no human turn with text, no usable reply, or no model
stored under an agentic source, whose record names one by contract.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import yaml

from thirdviewbench.arguments import placed_at
from thirdviewbench.contracts.build import (
    NamedAgenticSource,
    NamedChatSource,
    NamedSource,
)
from thirdviewbench.contracts.refusal import RefusalError, refuse, stored_detail
from thirdviewbench.contracts.root import Domain, Source
from thirdviewbench.contracts.store import (
    LICENSE_MD,
    SESSIONS_FILE,
    SOURCE_YAML,
    survey_message,
)
from thirdviewbench.data.audit.call.tokens import Counter
from thirdviewbench.data.audit.walk.walk import Reading
from thirdviewbench.data.build.check.readers import source_of
from thirdviewbench.data.build.check.records import (
    SOURCE_FOLDERS,
    IdentityLines,
    table_glob,
)
from thirdviewbench.data.build.draft.input import (
    STAGING,
    Session,
    refused_after_scrub,
)
from thirdviewbench.data.build.draft.records import (
    RefusalWords,
    RefusedSession,
    identity,
)
from thirdviewbench.data.build.folder.documents import stored_refusal
from thirdviewbench.data.build.folder.listing import Listing, Relative, listing_of
from thirdviewbench.data.build.text.boilerplate import stripped_messages
from thirdviewbench.data.build.text.turns import first_user_text
from thirdviewbench.data.store import (
    SESSIONS_TABLE,
    StoreError,
    column_values,
    fetch_row,
)
from thirdviewbench.data.survey.rules.rules import message_tokens
from thirdviewbench.data.survey.sources.records import run_named
from thirdviewbench.readers.needles import Needles
from thirdviewbench.readers.strict_yaml import parsed, validated

# How a patterns file is refused under the staging format: the flag and the kind.
NO_PATTERNS = "--relay-patterns: no patterns file under --log-format staging, whose turns were kept when the tier was built"

# How a scrub list is refused under the staging format: the flag and the kind.
NO_SCRUB_LIST = "--scrub-list: no scrub list under --log-format staging, whose text was scrubbed when the tier was built and whose stored id covers it"

# How a source name is refused under the staging format: the flag and the kind.
NO_SOURCE = "--source: no source name under --log-format staging, whose sessions carry their tier's sources"

# How a root with no source folder is refused: the writer leaves no tier without one, so the path is no tier root.
NO_SOURCES = "no source folder under sources/, which a tier root build wrote holds: not a tier root"

# The columns of a source's sessions table read for every row before any call: the row's own source name, held to the
# folder's, the session id, the identity the rule across the roots holds, and the facts root check's two rules hold; the
# messages open at the fetch alone.
FACT_COLUMNS = (
    "source",
    "session_sha256",
    "source_id",
    "raw_session_sha256",
    "session_model",
    "domain",
)


@dataclass(frozen=True)
class StoredFacts:
    """One row of a source's sessions table as the door holds it before any call: its number from one, its id, its identity, the facts root check's two rules hold, and the position the store fetches the row back by."""

    number: int
    session_sha256: str
    source_id: str
    raw_session_sha256: str | None
    session_model: str | None
    domain: Domain | None
    group: int
    offset: int


def staged_input(reading: Reading, scrub_list: Path | None) -> None:
    """Refuse what the staging door cannot honour before any read: a patterns file, which no worker applies here, and a scrub list, which would change text the stored id covers.

    Raises:
        ValueError: a patterns file or a scrub list was given, by the flag and the kind.
    """

    if reading.relay_patterns is not None:
        raise ValueError(NO_PATTERNS)

    if scrub_list is not None:
        raise ValueError(NO_SCRUB_LIST)


def named_source(root: Path, folder: Relative, where: str) -> NamedSource:
    """The source block every row of the source carries: source.yaml's document under its contract, the folder's name and LICENSE.md's text.

    Raises:
        ValueError: source.yaml the loader or its contract refuses, LICENSE.md that is no UTF-8, or a block the record's contract refuses, each by the source's position and the kind.
        PlacedError: a file that cannot be read, placed at the source's position and the file's role.
    """

    try:
        with placed_at(f"{where}, {SOURCE_YAML}"):
            document = parsed(root / folder / SOURCE_YAML, Source)
    except (RefusalError, yaml.YAMLError) as error:
        refuse(ValueError(f"{where}, {SOURCE_YAML}: {stored_refusal(error)}"))

    with placed_at(f"{where}, {LICENSE_MD}"):
        data = (root / folder / LICENSE_MD).read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        refuse(ValueError(f"{where}, {LICENSE_MD}: not UTF-8"))

    record = document.root
    fields = {**record.model_dump(), "name": folder.name, "license_text": text}
    try:
        if record.setting == "chat":
            return validated(fields, NamedChatSource)

        return validated(fields, NamedAgenticSource)
    except RefusalError as error:
        refuse(ValueError(f"{where}: {stored_detail(error)}"))


def table_of(listing: Listing, folder: Relative) -> Relative | None:
    """The source's sessions table among the listing's files; None for a source that stores none."""

    tables = listing.files_matching(table_glob(SESSIONS_TABLE))

    return next((table for table in tables if source_of(table) == folder), None)


def facts_of(root: Path, table: Relative, where: str) -> dict[str, StoredFacts]:
    """The rows of one source's sessions table by session id, in file order, their facts read off the table's columns with no message opened, each row's source held to its folder as root check holds it.

    Raises:
        ValueError: a table or a value the store's reader refuses, by the source's position and the store's words; a row naming another source than its folder, by its position; a row naming a session an earlier row named, by both positions.
        PlacedError: a table that cannot be read, placed at the source's position.
    """

    place = f"{where}, {SESSIONS_FILE}"
    try:
        with placed_at(place):
            columns = [
                list(column_values(root / table, SESSIONS_TABLE, column))
                for column in FACT_COLUMNS
            ]
    except StoreError as error:
        refuse(ValueError(f"{place}: {error}"))

    folder = source_of(table).name
    rows: dict[str, StoredFacts] = {}
    for number, found in enumerate(zip(*columns, strict=True), 1):
        (source, _, _), (session, group, offset), *others = found
        if source != folder:
            raise ValueError(
                f"{where}, row {number}: names another source than its folder"
            )

        source_id, raw_session_sha256, session_model, domain = (
            value for value, _, _ in others
        )
        held = StoredFacts(
            number,
            str(session),
            str(source_id),
            None if raw_session_sha256 is None else str(raw_session_sha256),
            None if session_model is None else str(session_model),
            cast("Domain | None", domain),
            group,
            offset,
        )
        earlier = rows.get(held.session_sha256)
        if earlier is not None:
            raise ValueError(
                f"{where}, row {number}: repeats the session of row {earlier.number}"
            )

        rows[held.session_sha256] = held

    return rows


# The survey's word for a language it does not know, which its worker and adapters write: what a run built from a stored row carries, since the tier keeps no language.
UNKNOWN_LANGUAGE = "unknown"


def refused_under(
    named: NamedSource, source_id: str, reason: RefusalWords, needles: Needles | None
) -> RefusedSession:
    """A session the door refuses, named by its source and its source id through identity(), since two of the tier's sources may publish one id."""

    return RefusedSession(
        source_id=identity(source_id, needles),
        source=identity(named.name, needles),
        reason=reason,
    )


def session_of(
    root: Path,
    folder: Relative,
    held: StoredFacts,
    named: NamedSource,
    where: str,
    counter: Counter,
    needles: Needles | None,
) -> Session | RefusedSession:
    """The session of one row: the row fetched whole by its position, its messages as the survey's, the survey's Run built from the row's facts and the messages under the row's id, counted under the counter; or the session refused at the door.

    The task is the first human turn's words, as the logs door has it, which no record writes;
    the run is marked ended by its final report and unverifiable, the tier storing neither. The
    store keeps no provenance, so no closing turn reads as rebuilt and the run has no answer
    placement, which no draft record keeps.

    Raises:
        ValueError: a row outside its contract, by the source's position and the store's words, or a run outside the survey's contract, by the row and the place.
        PlacedError: a table that cannot be read, placed at the source's position.
    """

    place = f"{where}, {SESSIONS_FILE}"
    try:
        with placed_at(place):
            row = fetch_row(
                root / folder / SESSIONS_FILE, SESSIONS_TABLE, held.group, held.offset
            )
    except StoreError as error:
        refuse(ValueError(f"{place}: {error}"))

    messages = [survey_message(message) for message in row.messages]
    seen = stripped_messages(messages)
    task = first_user_text(seen)
    if task is None:
        return refused_under(named, row.source_id, "the opening turn is blank", needles)

    run = run_named(
        f"{where}, row {held.number}",
        None,
        source=named.name,
        source_id=row.source_id,
        pillar=named.pillar,
        domain=row.domain,
        session_model=row.session_model,
        repository=None,
        task=task,
        task_kind=row.task_kind,
        language=UNKNOWN_LANGUAGE,
        verifiable=False,
        resolved=None,
        ended=True,
        end_kind="final_report",
        answer_placement=None,
        messages=messages,
    )
    reason = refused_after_scrub(run, seen)
    if reason is not None:
        return refused_under(named, run.source_id, reason, needles)

    return Session(
        id=row.session_sha256,
        source=named,
        run=run,
        tokens=sum(message_tokens(seen.turns, counter)),
        seen=seen,
    )


def source_rows(
    root: Path, listing: Listing, folder: Relative, where: str, lines_at: IdentityLines
) -> dict[str, StoredFacts]:
    """The source's rows by session id, in file order, each row's source id and raw session hash entered in `lines_at` across the roots: the one read the walk and the queues door share.

    Raises:
        ValueError: a row naming the source id or raw session hash of an earlier row of its source in any root, by both positions; a table or a value the store refuses, by the source's position and the store's words.
        PlacedError: a table that cannot be read, placed at the source's position.
    """

    table = table_of(listing, folder)
    if table is None:
        return {}

    rows = facts_of(root, table, where)
    for held in rows.values():
        place = f"{where}, row {held.number}"
        repeat = lines_at.repeat_of((folder.name,), held, place)
        if repeat is not None:
            raise ValueError(f"{place}: {repeat}")

    return rows


def source_sessions(
    root: Path,
    listing: Listing,
    folder: Relative,
    named: NamedSource,
    where: str,
    counter: Counter,
    lines_at: IdentityLines,
    needles: Needles | None,
) -> Iterator[Session | RefusedSession]:
    """Every session of one source, in its table's order, each row fetched whole by the position its facts were read at, each row's source id and raw session hash entered in `lines_at` once across the roots.

    Raises:
        ValueError: a row naming the source id or raw session hash of an earlier row of its source in any root, by both positions; a table, a value or a row the store refuses, by the source's position and the store's words.
        PlacedError: a table that cannot be read, placed at the source's position.
    """

    for held in source_rows(root, listing, folder, where, lines_at).values():
        yield session_of(root, folder, held, named, where, counter, needles)


@dataclass(frozen=True)
class StagedSource:
    """One source of a tier as the queues door holds it: its root and folder, its place by figures (the --staging root's position, its position among the tier's source folders and their count), its record, and its rows' facts by session id.

    The place is kept as figures and said at the pull, so a line names positions alone.
    """

    root: Path
    folder: Relative
    tier: int
    position: int
    count: int
    named: NamedSource
    rows: dict[str, StoredFacts]


@dataclass(frozen=True)
class Staged:
    """One staged session a queue names, ready to pull: its source and its row's facts, the row fetched whole through session_of at the estimate when selected and again at its pull."""

    source: StagedSource
    held: StoredFacts

    @property
    def key(self) -> tuple[str, str]:
        """The session's key, its source's name and its source id, as root build keys it."""

        return (self.source.named.name, self.held.source_id)


def facts_held(where: str, named: NamedSource, rows: dict[str, StoredFacts]) -> None:
    """Hold every row of a source to root check's two rules, the session model against the source's setting and the domain against its pillar, before any call; the row's own contract carries the record's types.

    Raises:
        ValueError: a row breaking a rule, by the source's place `where`, the row and the kind, never a value.
    """

    for held in rows.values():
        place = f"{where}, row {held.number}"
        if named.setting == "agentic" and held.session_model is None:
            raise ValueError(f"{place}: session_model missing, the source is agentic")

        if named.setting == "chat" and held.session_model is not None:
            raise ValueError(f"{place}: session_model present, the source is chat")

        if named.pillar != "research" and held.domain is not None:
            raise ValueError(f"{place}: domain present, the source is not research")


def tier_listing(root: Path, place: str) -> tuple[Listing, list[Relative]]:
    """The tier root listed once, held to the writer's shape at the top: no symlink under it, a source folder under sources/ at least; the listing and the source folders, for the walk and the queues door alike.

    Raises:
        ValueError: a symlink under the tier, which a tier never holds, by its count; a root with no source folder under sources/, which is no tier root.
        PlacedError: a folder under the tier that cannot be listed, placed at the path's place.
    """

    with placed_at(place):
        listing = listing_of(root)
    if listing.symlinks:
        raise ValueError(
            f"{place}: symlink 1 of {len(listing.symlinks)} under it, which a tier never holds"
        )

    folders = listing.folders_matching(SOURCE_FOLDERS)
    if not folders:
        raise ValueError(f"{place}: {NO_SOURCES}")

    return listing, folders


def tier_sources(
    root: Path, tier: int, lines_at: IdentityLines
) -> dict[str, StagedSource]:
    """Every source of one tier by name, read once for the queues door through the walk's own readers, each held to the writer's shape and to the record's types, its rows entered in `lines_at` across the roots.

    Raises:
        ValueError: a symlink under the tier, a root with no source folder, or a source or a row outside the writer's shape, each by the place and the kind.
        PlacedError: a folder or a file under the tier that cannot be read, placed at the path's place and the entry's position.
    """

    place = f"{STAGING} {tier}"
    listing, folders = tier_listing(root, place)

    sources: dict[str, StagedSource] = {}
    for position, folder in enumerate(folders, 1):
        where = f"{place}, source {position} of {len(folders)}"
        named = named_source(root, folder, where)
        rows = source_rows(root, listing, folder, where, lines_at)
        facts_held(where, named, rows)
        sources[named.name] = StagedSource(
            root, folder, tier, position, len(folders), named, rows
        )

    return sources


def staged_session(
    staged: Staged, counter: Counter, needles: Needles | None
) -> Session | RefusedSession:
    """The queued session read from its stored row, at the estimate when it is selected and again at its pull: the walk's own reading of one row.

    Its place is said by the figures the source keeps: the --staging root's position and the
    source's among the tier's folders.
    """

    source = staged.source
    where = f"{STAGING} {source.tier}, source {source.position} of {source.count}"

    return session_of(
        source.root, source.folder, staged.held, source.named, where, counter, needles
    )


def tier_sessions(
    root: Path,
    place: str,
    counter: Counter,
    lines_at: IdentityLines,
    needles: Needles | None,
) -> Iterator[Session | RefusedSession]:
    """Every session of one tier, source folder by source folder in the listing's order, its rows entered in `lines_at` across the roots.

    Raises:
        ValueError: a symlink under the tier, which a tier never holds, by its count; a root with no source folder under sources/, which is no tier root.
        PlacedError: a folder under the tier that cannot be listed, placed at the path's place.
    """

    listing, folders = tier_listing(root, place)

    for position, folder in enumerate(folders, 1):
        where = f"{place}, source {position} of {len(folders)}"
        named = named_source(root, folder, where)
        yield from source_sessions(
            root, listing, folder, named, where, counter, lines_at, needles
        )


def staged_sessions(
    paths: Sequence[Path], counter: Counter, needles: Needles | None
) -> Iterator[Session | RefusedSession]:
    """Every session of the tiers under the paths, each path a tier root, in the order of the paths, the sources under each and the rows of each source; a session the door refuses handed back as refused.

    Raises:
        ValueError: a tier outside the writer's shape, or a row naming the source id or the raw session hash of a row of any root under its source, by its place and the problem's kind.
        PlacedError: a folder or a file under a tier that cannot be read, placed at the path's place and the entry's position.
    """

    lines_at = IdentityLines()
    for under, root in enumerate(paths, 1):
        yield from tier_sessions(root, f"path {under}", counter, lines_at, needles)

"""What the folder and the tiers beside it hold before the run: every source's files and tables, tier.yaml, the facts of every stored session, and the fields a session's messages determine."""

import re
from dataclasses import dataclass, field, fields
from functools import cache
from pathlib import Path
from typing import NamedTuple, Self

import yaml
from pydantic import BaseModel

from thirdviewbench.arguments import GivenFolder, placed_at
from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.contracts.root import (
    AgenticSource,
    ChatSource,
    SessionId,
    Source,
)
from thirdviewbench.contracts.store import (
    LICENSE_MD,
    SESSIONS_FILE,
    SOURCE_YAML,
    SOURCES_FOLDER,
    TASKS_FILE,
    TIER_FILE,
    SessionRow,
    TaskRow,
    TierFile,
)
from thirdviewbench.contracts.survey.run import Message
from thirdviewbench.data.audit.call.tokens import Counter, TokenizerName, counter_of
from thirdviewbench.data.build.check.readers import source_of
from thirdviewbench.data.build.check.records import (
    SOURCE_FOLDERS,
    SOURCE_RULE,
)
from thirdviewbench.data.build.check.sessions import facts_of_messages
from thirdviewbench.data.build.check.siblings import siblings_in_rule, siblings_of
from thirdviewbench.data.build.folder.documents import stored_refusal
from thirdviewbench.data.build.folder.listing import (
    Listed,
    Listing,
    Relative,
    listing_of,
    read_under,
)
from thirdviewbench.data.store import (
    SESSIONS_TABLE,
    TASKS_TABLE,
    StoreError,
    Table,
    column_values,
    read_rows,
)
from thirdviewbench.data.survey.rules.rules import message_tokens
from thirdviewbench.readers.strict_yaml import parsed
from thirdviewbench.readers.unread import is_there

# Where every source's two tables sit, as globs over the path relative to the root.
SESSIONS_TABLES = f"{SOURCE_FOLDERS}/{SESSIONS_FILE}"


TASKS_TABLES = f"{SOURCE_FOLDERS}/{TASKS_FILE}"


# The survey's three facts of a session by the row's field names, held by the record's own values as the session model is.
SURVEY_FIELDS = ("domain", "task_kind", "language")


# The derived fields whose figure is a stored value, the record's own dropped counts summed: a mismatch names the field alone, as it does a boolean, so a planted count reaches no line.
UNSAID = frozenset({"tokens_dropped"})


# What a line says after a stored table's refusal: the check reads the same file and names the refusal at its place, a row's or the file's.
RUN_CHECK = "run root check"


class TierError(ValueError):
    """The folder cannot be built onto as it is: a symlink under it, a file root check reads refused, a table naming a session, a source id, a raw session hash or a trajectory twice, or sessions stored under no tier.yaml."""


class Held(NamedTuple):
    """A session as a tier holds it: under one source, by its id.

    The holds' maps of stored sessions are keyed by one of these; the holders and places maps,
    keyed by the id alone, answer which source holds a session, the question the overlap rule
    and the task rows ask across sources.
    """

    source: str
    session_sha256: SessionId


@dataclass(frozen=True)
class Derived:
    """The fields of a session row its messages determine, derived by derived_of alone: written into a new row, read off a stored row and compared field by field, so a field added here needs no other edit."""

    tokens: int
    tool_outputs_truncated: int
    tokens_dropped: int
    turns: int
    human_turns: int
    dictated_format: bool
    own_format_instruction: bool

    def mismatch(self, stored: Self) -> tuple[str, int | None] | None:
        """The first field the stored row holds otherwise, with this value for a count the writer measured and None for a boolean or a summed stored value, whose value would say the stored one; None when every field agrees."""

        for spec in fields(self):
            ours = getattr(self, spec.name)
            if getattr(stored, spec.name) == ours:
                continue

            if isinstance(ours, bool) or spec.name in UNSAID:
                return spec.name, None

            return spec.name, ours

        return None


# The derived fields by name, the row's fields a Derived is read off.
DERIVED = tuple(spec.name for spec in fields(Derived))


@dataclass(frozen=True)
class Known:
    """One session as its row has it, or will, its messages left behind: its id and every field of the row a record must agree with, the cut figures among them."""

    session_sha256: SessionId
    source_id: str
    # The run the session was picked as, None for one built from no pick: two runs that truncate to
    # one stored session are two identities, so a rebuild under another pick is a disagreement.
    raw_session_sha256: SessionId | None
    # The repository's hash from the same pick, None for no pick or no repository.
    repo_sha256: str | None
    session_model: str | None
    domain: str | None
    task_kind: str
    language: str
    derived: Derived


@dataclass(frozen=True)
class Tier:
    """What the folder and the tiers beside it hold before the run, every source and sibling tier by the name the listing gave it; or, for a dry run, what they would hold once the files before the one in hand landed.

    Attributes:
        folders: the source folders.
        sources: each source's source.yaml, by source.
        licenses: each source's LICENSE.md bytes, by source.
        declared: tier.yaml, the tier's record, None for a tier with no session stored yet.
        stored: every stored session by the keys the holds read it by.
        tasks: per session, the source holding its trajectory's row and the row.
        elsewhere: per session id, the tier beside the root holding it.
    """

    folders: set[Listed]
    sources: dict[Listed, ChatSource | AgenticSource]
    licenses: dict[Listed, bytes]
    declared: TierFile | None
    stored: Stored
    tasks: dict[SessionId, tuple[Listed, TaskRow]]
    elsewhere: dict[SessionId, Listed]


def source_folder(source: str) -> Relative:
    """sources/<source>, relative to the root."""

    return Relative(Path(SOURCES_FOLDER) / source)


def table_path(source: str, name: str) -> Relative:
    """One of the source's tables by its file name, relative to the root."""

    return Relative(source_folder(source) / name)


def tier_file_path() -> Relative:
    """tier.yaml, relative to the root."""

    return Relative(Path(TIER_FILE))


def row_place(relative: Relative, number: int) -> str:
    """A row of a stored table as a line names it: the file and the row's position in it, from 1."""

    return f"{relative} row {number}"


def derived_of(messages: list[Message], counter: Counter) -> Derived:
    """The fields the messages determine, the one derivation behind a new row.

    The tokens under the counter, and every field the messages alone determine as facts_of_messages
    has them: the counts every read of a row holds to its messages, and the two format facts root
    check takes as stored.
    """

    return Derived(
        tokens=sum(message_tokens(messages, counter)), **facts_of_messages(messages)
    )


def derived_in(row: SessionRow) -> Derived:
    """A stored row's derived fields, read by Derived's own names, so a field added to one and not the other fails here rather than passing uncompared."""

    return Derived(**row.model_dump(include=set(DERIVED)))


@cache
def counter_for(tokenizer: TokenizerName) -> Counter:
    """The counter the tokenizer names, loaded once per process: the one the survey counted the input's own records with."""

    return counter_of(tokenizer, 1)


def known_of_row(row: SessionRow) -> Known:
    """A session row as Known."""

    return Known(
        session_sha256=row.session_sha256,
        source_id=row.source_id,
        raw_session_sha256=row.raw_session_sha256,
        repo_sha256=row.repo_sha256,
        session_model=row.session_model,
        domain=row.domain,
        task_kind=row.task_kind,
        language=row.language,
        derived=derived_in(row),
    )


def source_documents(
    root: Path, listing: Listing
) -> tuple[dict[Listed, ChatSource | AgenticSource], dict[Listed, bytes]]:
    """Every source's source.yaml document and LICENSE.md bytes under the root, by source name.

    Raises:
        TierError: a source.yaml the loader or its contract refuses.
    """

    sources = {}
    for relative in listing.files_matching(f"{SOURCE_FOLDERS}/{SOURCE_YAML}"):
        try:
            with placed_at(str(relative)):
                document = parsed(root / relative, Source)
            sources[Listed(source_of(relative).name)] = document.root
        except (RefusalError, yaml.YAMLError) as error:
            refuse(TierError(f"{relative}: {stored_refusal(error)}"))

    licenses = {
        Listed(source_of(relative).name): read_under(root, relative)
        for relative in listing.files_matching(f"{SOURCE_FOLDERS}/{LICENSE_MD}")
    }

    return sources, licenses


def declared_in_tier(root: Path, listing: Listing) -> TierFile | None:
    """tier.yaml under the root, None when the listing holds none.

    Raises:
        TierError: a tier.yaml the loader or its contract refuses.
    """

    relative = tier_file_path()
    if relative not in listing.files:
        return None

    try:
        with placed_at(str(relative)):
            return parsed(root / relative, TierFile)
    except (RefusalError, yaml.YAMLError) as error:
        refuse(TierError(f"{relative}: {stored_refusal(error)}"))


def rows_of[Row: BaseModel](
    root: Path, relative: Relative, table: Table[Row]
) -> list[Row]:
    """The rows of a stored table under the root, each under the table's record.

    Raises:
        TierError: the file is no table of the store, or a row is outside its record, by position and kind.
        OSError: the file cannot be read.
    """

    try:
        with placed_at(str(relative)):
            return read_rows(root / relative, table)
    except StoreError as error:
        refuse(TierError(f"{relative}: {error}: {RUN_CHECK}"))


def under_its_folder(relative: Relative, number: int, source: str) -> None:
    """A stored row names the source whose folder its table sits in.

    Raises:
        TierError: the row names another source, by its position.
    """

    if source != source_of(relative).name:
        raise TierError(
            f"{row_place(relative, number)}: names another source than its folder: {RUN_CHECK}"
        )


@dataclass
class Stored:
    """Every stored session by the keys the holds read it by, entered one row at a time in table order, a repeat refused as it is entered: the one reading of the sessions tables behind the folder as it is and behind the tier a dry run composes.

    Attributes:
        known: each session by source and source id.
        by_session: each session by source and session id.
        picked: each session from a pick by source and raw session hash.
        numbers: per session, its row's position in its source's sessions table, from 1.
        holders: per session id, the one source holding it, by name.
        places: per session id, the file and the position of the row that holds it.
        first_at: per identity field, scope and value, the file and the position of the row that entered it first.
    """

    known: dict[tuple[str, str], Known] = field(default_factory=dict)
    by_session: dict[Held, Known] = field(default_factory=dict)
    picked: dict[tuple[str, str], Known] = field(default_factory=dict)
    numbers: dict[Held, int] = field(default_factory=dict)
    holders: dict[str, str] = field(default_factory=dict)
    places: dict[str, tuple[Relative, int]] = field(default_factory=dict)
    first_at: dict[tuple[str, ...], tuple[Relative, int]] = field(default_factory=dict)

    def copied(self) -> Self:
        """A copy a dry run enters its planned rows into, the tier's own maps untouched."""

        return type(self)(
            dict(self.known),
            dict(self.by_session),
            dict(self.picked),
            dict(self.numbers),
            dict(self.holders),
            dict(self.places),
            dict(self.first_at),
        )

    def count(self, source: str) -> int:
        """How many rows the source's sessions table holds, the position the next row takes less one."""

        return sum(1 for held in self.numbers if held.source == source)

    def repeat_of(self, relative: Relative, number: int, row: SessionRow) -> str | None:
        """The problem's words for the first identity field of the row an earlier row of its source carries, the session before the source id before the raw session hash, naming that row's place.

        None once the row is entered as the first under each field it carries.

        A row from no pick enters no run: two runs can share one source id, and a queue joins a
        pick by the run.
        """

        source = source_of(relative).name
        found = None
        named = (
            ("session", row.session_sha256),
            ("source id", row.source_id),
            ("raw session hash", row.raw_session_sha256),
        )
        for words, value in named:
            if value is None:
                continue

            key = (words, source, value)
            if key not in self.first_at:
                self.first_at[key] = (relative, number)
            elif found is None:
                earlier, earlier_number = self.first_at[key]
                found = f"names the {words} of {row_place(earlier, earlier_number)}"

        return found

    def enter(self, relative: Relative, number: int, row: SessionRow) -> None:
        """Enter one row of a stored sessions table, as its file, its position in the file and its record.

        Raises:
            TierError: a session id stored under two sources, or a source's table naming a session, a source id or a raw session hash twice, each by its file and rows alone.
        """

        source = source_of(relative).name
        place = row_place(relative, number)
        repeated = self.repeat_of(relative, number, row)
        if repeated is not None:
            raise TierError(f"{place}: {repeated}: {RUN_CHECK}")

        if (
            row.session_sha256 in self.holders
            and self.holders[row.session_sha256] != source
        ):
            earlier, earlier_number = self.places[row.session_sha256]
            raise TierError(
                f"{place}: names the session of {row_place(earlier, earlier_number)}: {RUN_CHECK}"
            )

        self.places.setdefault(row.session_sha256, (relative, number))
        self.planned(source, number, row)

    def planned(self, source: str, number: int, row: SessionRow) -> None:
        """Enter one row as the facts the holds read, under its source and the position it takes in the source's table: a stored row once its place is checked, or a row a dry run's earlier file would have written, which no table is read after."""

        entry = known_of_row(row)
        held = Held(source, row.session_sha256)
        self.holders.setdefault(row.session_sha256, source)
        self.known[source, row.source_id] = entry
        self.by_session[held] = entry
        self.numbers[held] = number
        if row.raw_session_sha256 is not None:
            self.picked[source, row.raw_session_sha256] = entry


def stored_sessions(root: Path, listing: Listing) -> Stored:
    """Every row of every sessions table under the root entered in table order.

    Raises:
        TierError: a table root check would refuse, by position and kind, a row naming another source than its folder, or a session, a source id or a raw session hash stored twice, each by its file and rows alone.
        OSError: a table cannot be read.
    """

    stored = Stored()
    for relative in listing.files_matching(SESSIONS_TABLES):
        entered(stored, root, relative)

    return stored


def entered(stored: Stored, root: Path, relative: Relative) -> None:
    """One sessions table's rows entered in order, each by its position in the file.

    The rows are this call's alone: they leave with its frame, so no row of one table is alive
    while the next table is read, and Known keeps the scalar facts and never the messages.

    Raises:
        TierError: a table root check would refuse, by position and kind, a row naming another source than its folder, or a session, a source id or a raw session hash stored twice, each by its file and rows alone.
        OSError: the table cannot be read.
    """

    for number, row in enumerate(rows_of(root, relative, SESSIONS_TABLE), 1):
        under_its_folder(relative, number, row.source)
        stored.enter(relative, number, row)


def stored_tasks(
    root: Path, listing: Listing, stored: Stored
) -> dict[SessionId, tuple[Listed, TaskRow]]:
    """Every row of every tasks table under the root, by its session with the source holding it, in listing and file order.

    A trajectory row is its source's session's: a row whose session the source's sessions table
    does not hold is a tier root check refuses, and the run ends on it before any write, so no
    input can bring that session under another source and have the row rewritten with it.

    Raises:
        TierError: a table root check would refuse, by position and kind, a session with a trajectory row twice, by both rows' places, or a row naming a session its source lacks, by its place.
        OSError: a table cannot be read.
    """

    tasks: dict[SessionId, tuple[Listed, TaskRow]] = {}
    places: dict[SessionId, tuple[Relative, int]] = {}
    for relative in listing.files_matching(TASKS_TABLES):
        source = Listed(source_of(relative).name)
        for number, row in enumerate(rows_of(root, relative, TASKS_TABLE), 1):
            under_its_folder(relative, number, row.source)
            if stored.holders.get(row.session_sha256) != source:
                raise TierError(
                    f"{row_place(relative, number)}: names a session its source lacks: {RUN_CHECK}"
                )

            if row.session_sha256 in places:
                earlier, earlier_number = places[row.session_sha256]
                raise TierError(
                    f"{row_place(relative, number)}: names the trajectory of {row_place(earlier, earlier_number)}: {RUN_CHECK}"
                )

            tasks[row.session_sha256] = (source, row)
            places[row.session_sha256] = (relative, number)

    return tasks


def sessions_beside(tier: GivenFolder) -> dict[str, Listed]:
    """Every session id a tier beside the root holds, with that tier's name: what the root must never gain, as root check's overlap has it, through the check's own walk of the siblings and its rule over their names.

    Each sibling's session column is read and nothing beside it.

    A tier beside the root with a name outside the rule compares with nothing here, as in the
    check's overlap; the check's layout names it by its position.

    Raises:
        TierError: a sibling's sessions table the reader refuses, by the tier's position among the siblings, the file and the kind.
        OSError: a sibling's table cannot be read.
    """

    beside = tier.path.resolve().parent
    found: dict[str, Listed] = {}
    kept, _ = siblings_in_rule(siblings_of(tier))
    for position, (name, sibling) in enumerate(kept.items(), 1):
        for relative in sibling.files_matching(SESSIONS_TABLES):
            where = f"tier {position} of {len(kept)} beside {tier.given}: {relative}"
            path = beside / name / relative
            try:
                with placed_at(where):
                    ids = [
                        value
                        for value, _, _ in column_values(
                            path, SESSIONS_TABLE, "session_sha256"
                        )
                    ]
            except StoreError as error:
                refuse(TierError(f"{where}: {error}"))

            for session in ids:
                if isinstance(session, str):
                    found.setdefault(session, name)

    return found


def names_in_rule(listing: Listing) -> None:
    """Refuse the folder when a source folder on disk is named outside the rule root check holds it to, before any problem carries it.

    Raises:
        TierError: the first such name, by its kind and its place in listing order.
    """

    entries = SOURCE_RULE.entries(listing)
    for index, relative in enumerate(entries, 1):
        if re.fullmatch(SOURCE_RULE.pattern, SOURCE_RULE.name_of(relative)) is None:
            raise TierError(
                f"{SOURCE_RULE.what} {index} of {len(entries)} is named outside {SOURCE_RULE.pattern}: {RUN_CHECK}"
            )


def read_tier(tier: GivenFolder) -> Tier:
    """What the root and the tiers beside it hold, read once before any record is held against them. A symlink at the root itself is followed, as root check follows it; one under the root is refused.

    A root not yet there holds nothing of its own, as a first build finds it, and is not made here.

    Raises:
        TierError: a symlink under the root, a source folder named outside root check's rule, a file the run reads refused, a session or a trajectory stored twice, a trajectory row of a session its source lacks, or sessions stored under no tier.yaml.
        OSError: a folder cannot be listed or a file cannot be read.
    """

    root = tier.path
    listing = Listing([], [], [])
    if is_there(root):
        with placed_at(f"under {tier.given}"):
            listing = listing_of(root)

    # The walker lists a symlink where it sits and never follows it, and a write through one would land
    # outside the tier, so one anywhere under the root ends the run before the plan.
    if listing.symlinks:
        raise TierError(f"{listing.symlinks[0]}: a symlink, which a tier never holds")

    names_in_rule(listing)
    sources, licenses = source_documents(root, listing)
    declared = declared_in_tier(root, listing)
    stored = stored_sessions(root, listing)
    if declared is None and stored.by_session:
        raise TierError(
            f"sessions are stored under no {TIER_FILE}: restore it or rebuild the tier"
        )

    return Tier(
        folders={
            Listed(relative.name)
            for relative in listing.folders_matching(SOURCE_FOLDERS)
        },
        sources=sources,
        licenses=licenses,
        declared=declared,
        stored=stored,
        tasks=stored_tasks(root, listing, stored),
        elsewhere=sessions_beside(tier),
    )

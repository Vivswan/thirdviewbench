"""The root check's records and words: the layout's names and LAYOUT, the public tier and the gate words, a usage error, a check's outcome, a session's facts and a source's tables, the identity lines, the models, a near pair, what one run found."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from operator import attrgetter, methodcaller
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from thirdviewbench.contracts.build import DroppedSession, Phase
from thirdviewbench.contracts.root import (
    BASE_FILE,
    SOURCE_NAME,
    Domain,
    SessionId,
    Source,
)
from thirdviewbench.contracts.store import (
    CONTINUATIONS_FILE,
    EMBEDDINGS_FILE,
    LICENSE_MD,
    SESSIONS_FILE,
    SOURCE_YAML,
    SOURCES_FOLDER,
    TASKS_FILE,
    TIER_FILE,
    ContinuationRow,
    EmbeddingRow,
    TaskRow,
    TierFile,
)
from thirdviewbench.data.build.folder.listing import Listed, Listing, Relative
from thirdviewbench.data.store import TABLES, Table

# Where each kind of file sits under a tier, as globs over the path relative to the root: the source folders, the four tables under each, and the profiles.
SOURCE_FOLDERS = f"{SOURCES_FOLDER}/*"


SESSIONS = f"{SOURCE_FOLDERS}/{SESSIONS_FILE}"


CONTINUATIONS = f"{SOURCE_FOLDERS}/{CONTINUATIONS_FILE}"


TASKS = f"{SOURCE_FOLDERS}/{TASKS_FILE}"


EMBEDDINGS = f"{SOURCE_FOLDERS}/{EMBEDDINGS_FILE}"


PROFILES = "profiles/*/*.yaml"


NOTICES = "profiles/NOTICES.md"


PROFILES_FOLDER = Relative(Path("profiles"))


CALIBRATION = Relative(Path("calibration"))


TIER_YAML = Relative(Path(TIER_FILE))


# The one tier that never holds the calibration, its replies and labels: the public one git tracks.
PUBLIC_TIER = "public"


# The gaps that leave the pair check without a verdict, each with the step that fills it, and what the sessions phase holds the check to: every gap is a problem there, before any paid draft; a root with no source has nothing to embed and no gap.
NO_FILE = "no embeddings file under sources/"


NO_COSINE = "pairs unchecked, no cosine given"


NO_ROWS = "no rows to pair"


RUN_EMBED = "run root embed first"


PASS_COSINE = "pass --near-duplicate"


SESSIONS_GATE = "the sessions phase runs the near-duplicate gate over a row per session"


# How a required document is named when it is absent: tier.yaml under the root, or source.yaml under a source folder.
MISSING = "missing"


def table_glob(table: Table[BaseModel]) -> str:
    """Where a table of the store's registry sits under a tier, as a glob over the path relative to the root: sources/*/<the table's file name>, a path of the registry's own constants, never a record's."""

    return (Path(SOURCE_FOLDERS) / table.name).as_posix()


# What may sit under a tier, each glob with the contract that reads it as one document. The store's tables come from its own
# registry, TABLES, each read row by row through the store's reader in tables.py, so a table added there is in the layout by
# construction; calibration/ is opaque, so anything under it fits.
LAYOUT: dict[str, type[BaseModel] | None] = {
    TIER_FILE: TierFile,
    f"{SOURCE_FOLDERS}/{SOURCE_YAML}": Source,
    f"{SOURCE_FOLDERS}/{LICENSE_MD}": None,
    **{table_glob(table): None for table in TABLES},
    "calibration/**": None,
}


# What may sit in the profiles tier beside the root's store, listed under profiles/: a reader folder's files, each resolved
# over the base beside it in profiles_of, and the notices file, read by the notices guard against the profiles' sources.
PROFILES_LAYOUT = (PROFILES, NOTICES)


def folder_globs(patterns: Sequence[str]) -> tuple[str, ...]:
    """The folders the file globs imply, as globs over a folder's path relative to the root: each glob's parents, and a glob ending in ** itself, under which a folder sits as a file does."""

    globs: list[str] = []
    for pattern in patterns:
        path = Path(pattern)
        if path.name == "**":
            globs.append(pattern)

        globs.extend(parent.as_posix() for parent in path.parents if parent.parts)

    return tuple(dict.fromkeys(globs))


# Where a folder may sit under a tier and in the profiles tier: what the file globs imply, so a folder is in the layout by
# construction when a file under it would be, and a folder no file of the layout could sit under is named as a file there is.
LAYOUT_FOLDERS = folder_globs([*LAYOUT])


PROFILES_FOLDERS = folder_globs(PROFILES_LAYOUT)


def base_folders(listing: Listing) -> list[Relative]:
    """The folders of the profiles tier sitting where a base file would be, which the tier file check names by that kind and the layout leaves to it."""

    return [
        relative
        for relative in listing.folders_matching(PROFILES)
        if relative.name == BASE_FILE
    ]


@dataclass(frozen=True)
class ProfilesTier:
    """The profiles tier beside the root, <X>/profiles/<tier> for the root <X>/store/data/<tier>, walked once and listed under profiles/, so every line names a file as the tier's listing did: profiles/<reader>/<file>.yaml."""

    root: Path
    listing: Listing

    def path_of(self, relative: Relative) -> Path:
        """Where a listed entry sits: under the tier, less the profiles/ the listing opens every name with."""

        return self.root / relative.relative_to(PROFILES_FOLDER)


class Identified(Protocol):
    """What the identity lines read of a session's line or row: the source id, and the run it was picked as."""

    @property
    def source_id(self) -> str:
        """The session's id where the source publishes it."""

    @property
    def raw_session_sha256(self) -> str | None:
        """The survey's raw hash of the run the session was picked as, None for one from no pick."""


@dataclass(frozen=True)
class Outcome:
    """One check's outcome, under the check's name: what it covered or why it was skipped, and one line per problem."""

    name: str
    covered: str
    problems: list[str]


@dataclass(frozen=True)
class Facts:
    """One session as the gates read its row, the messages dropped once the contract held the row to them.

    The source folder the file sits under, the row's position in it, from one, where the store
    fetches the row back by, its row group and offset from zero, and its fields.
    """

    folder: Listed
    number: int
    group: int
    offset: int
    source: str
    session_sha256: SessionId
    source_id: str
    raw_session_sha256: str | None
    session_model: str | None
    domain: Domain | None


@dataclass(frozen=True)
class SourceTables:
    """What one source folder's files hold: one field per table of the store in TABLES' order, its rows in file order, None for a file the folder lacks or the reader refused; the session rows as their facts.

    tables_of fills the fields positionally from TABLES, so a table added to the registry is read
    and refused loudly at construction here until its field is declared.
    """

    sessions: list[Facts] | None
    continuations: list[ContinuationRow] | None
    tasks: list[TaskRow] | None
    embeddings: list[EmbeddingRow] | None

    def by_table(self) -> list[tuple[str, Sequence[Facts] | Sequence[BaseModel]]]:
        """Each table the folder holds, by its file's name in TABLES' order, with its rows."""

        return [
            (table.name, held)
            for table, field in zip(TABLES, fields(self), strict=True)
            if (held := getattr(self, field.name)) is not None
        ]


@dataclass(frozen=True)
class Tables:
    """Every source folder's tables, by the folder's name in listing order, and one problem per file the reader refused."""

    by_source: dict[Listed, SourceTables]
    problems: list[str]

    def held(self) -> dict[tuple[str, str], Facts]:
        """Every session the tier stores, by its source folder and id: what a reference is held against."""

        return {
            (source, fact.session_sha256): fact
            for source, tables in self.by_source.items()
            for fact in tables.sessions or []
        }

    def table_path(self, source: str, name: str) -> Relative:
        """The file `name` under the source folder, as a line names it."""

        return Relative(Path(SOURCES_FOLDER) / source / name)


def earlier_row(first_row: dict[str, int], key: str, number: int) -> int | None:
    """The row an id was first seen at when row `number` repeats it, None the first time: the one rule the sessions, continuations and trajectories files hold their ids to within a file, the first row kept in `first_row`."""

    earlier = first_row.setdefault(key, number)
    return None if earlier == number else earlier


class IdentityLines:
    """One line or row per scope and value of each identity field a session carries, the source id and the run the session was picked as: the rule every reader of a tier holds a source to, within its own scope.

    The scope is the reader's: a source for one tier, a tier and a source across the roots a
    reader joins. Each line is entered under it with the reader's own words for its place, so a
    repeat is said by both places and the field's words, never the value. A line from no pick
    enters no run: two runs can share one source id, and a queue joins a pick by the run.
    """

    def __init__(self) -> None:
        self.first_at: dict[tuple[str, ...], str] = {}

    def repeat_of(
        self, scope: tuple[str, ...], meta: Identified, place: str
    ) -> str | None:
        """The problem's words for the first identity field of the line an earlier line of the scope carries, the source id before the raw session, naming that line's place.

        None once the line at `place` is entered as the first under each field it carries.
        """

        repeat = None
        fields = (
            ("source id", meta.source_id),
            ("raw session hash", meta.raw_session_sha256),
        )
        for words, value in fields:
            if value is None:
                continue

            key = (words, *scope, value)
            first = self.first_at.get(key)
            if first is None:
                self.first_at[key] = place
            elif repeat is None:
                repeat = f"names the {words} of {first}"

        return repeat


@dataclass(frozen=True)
class Models:
    """The models the tier's rows and its tier.yaml name, sorted, so a line names one by its position among them, model k of m, and never by its id."""

    names: list[str]

    def position(self, model: str) -> str:
        """How a line names the model: its place among the models, from one, and their count."""

        return f"model {self.names.index(model) + 1} of {len(self.names)}"


@dataclass(frozen=True)
class Near:
    """One pair the near-duplicate check found: this root's row by its label <source>/<session>, the other row's label, the tier beside the root holding the other when it is not this root's, the model as the rows carry it, and the cosine.

    Each row's place, its file and row number, rides beside its label: the problem line names
    the places, the dropped-session record keeps the labels.
    """

    first: str
    second: str
    tier: Listed | None
    model: str
    cosine: float
    first_at: str
    second_at: str

    def where(self) -> str:
        """The other row as a dropped-session record names it: its label, under its tier's name when it sits beside the root."""

        if self.tier is None:
            return self.second

        return f"{self.tier}:{self.second}"

    def where_at(self) -> str:
        """The other row as a problem line names it: its file and row number, under its tier's name when it sits beside the root."""

        if self.tier is None:
            return self.second_at

        return f"{self.tier}:{self.second_at}"

    def dropped(self, public: bool) -> DroppedSession:
        """The session this pair drops, with the one kept.

        Within the tier the later by row order goes and the earlier stays; across tiers the public
        tier's session stays, so the sibling's goes when this root is the public tier and this
        root's own goes otherwise.
        """

        session, kept = self.second, self.first
        if self.tier is not None and not public:
            session, kept = self.first, self.where()

        if self.tier is not None and public:
            session, kept = self.where(), self.first

        return DroppedSession(
            session=session, kept=kept, model=self.model, cosine=self.cosine
        )


@dataclass(frozen=True)
class Checked:
    """What one run of the check found: the phase the root is in, the cosine the pair check ran above, one Outcome per check with the phase's own first, and the sessions the near-duplicate pairs drop."""

    phase: Phase
    threshold: float | None
    outcomes: list[Outcome]
    dropped: list[DroppedSession]
    # The tier's identity, the resolved folder's name, and whether the pair check ran over rows.
    tier: str
    pairs_checked: bool


@dataclass(frozen=True)
class NameRule:
    """The rule one kind of listed name is held to: the kind as a line says it, the pattern, the entries of a listing it covers, and how the name is read off an entry.

    The one reading of a name rule: the layout says a breach after the entry, and a check that
    cannot label a tier with a name outside the rule says it after `skipped,`.
    """

    what: str
    pattern: str
    entries: Callable[[Listing], list[Relative]]
    name_of: Callable[[Path], str]

    @property
    def breach(self) -> str:
        """The words for a name outside the rule."""

        return f"a {self.what} matches {self.pattern}"

    def outside(self, listing: Listing) -> list[Relative]:
        """The listing's entries whose name sits outside the rule."""

        return [
            relative
            for relative in self.entries(listing)
            if re.fullmatch(self.pattern, self.name_of(relative)) is None
        ]

    def problems(self, listing: Listing) -> list[str]:
        """One layout line per entry outside the rule."""

        return [f"{relative}: {self.breach}" for relative in self.outside(listing)]


# The one listed name of the store's layout held to a rule: a source folder's, which labels every row of the tier; a session's id is the row's own, which its contract holds.
SOURCE_RULE = NameRule(
    "source name",
    SOURCE_NAME,
    methodcaller("folders_matching", SOURCE_FOLDERS),
    attrgetter("name"),
)

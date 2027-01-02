"""The source handle: what a set is, where its files sit and how they are read, and how one of its rows becomes a Run. Beside it, the bytes a session is stored as."""

import gzip
import math
import operator
import tarfile
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, assert_never

import ijson
from pydantic import TypeAdapter, ValidationError

from thirdviewbench.contracts.code import TreeCode
from thirdviewbench.contracts.harness import Served
from thirdviewbench.contracts.refusal import (
    HouseRefusal,
    RefusalError,
    first_place,
    refuse,
    stored_detail,
)
from thirdviewbench.contracts.root import (
    AgenticFamily,
    AgenticPillar,
    AgenticSource,
    ChatSource,
    Domain,
    Pillar,
    Setting,
    SourceName,
    TierWord,
    Weight,
    is_blank,
    setting_of,
)
from thirdviewbench.contracts.root import Source as SourceRecord
from thirdviewbench.contracts.survey.companion import Companion
from thirdviewbench.contracts.survey.declared import (
    Declared,
    FieldFilter,
    FileEntry,
    FolderEntry,
    GlobEntry,
)
from thirdviewbench.contracts.survey.run import (
    DERIVED_KIND,
    DOMAIN_OUTSIDE_FIVE,
    NO_DOMAIN_FIELD,
    PER_RUN,
    AnswerPlacement,
    Arguments,
    CheckedMessages,
    DomainDeclaration,
    Grading,
    Message,
    OpenerPlace,
    Run,
    RunReason,
    Text,
    ToolCall,
    TruncatedText,
    TurnKind,
    misplaced_rebuilt,
)
from thirdviewbench.data.build.folder.hashes import session_id_of
from thirdviewbench.readers.json_line import JsonLineError, every_line_of, loaded_json
from thirdviewbench.readers.json_text import (
    MALFORMED,
    JSONDecodeError,
    JSONTextError,
    dumps,
    json_value,
)
from thirdviewbench.readers.strict_yaml import validated

if TYPE_CHECKING:
    from thirdviewbench.data.survey.sources.declared import Boundary

type Row = dict[str, object]

# A tool call as a reader hands it to the shared check: the tool's name and its arguments as the source gave them, None where the reader carried the name alone.
type Call = tuple[str, Arguments | None]

# One turn as an adapter reads it off a row, before the shared check: the role and the content as the column holds them, the tool calls as name-and-arguments pairs, and fourth the kind a reader tells beyond the role, else derived by the check.
type Turn = (
    tuple[object, object, Sequence[Call]]
    | tuple[object, object, Sequence[Call], TurnKind]
)


class Contentless(str):
    """A turn's text read from a message that carried no content field: the words, empty for most, under the type the shared check records MESSAGE_WITHOUT_CONTENT from, told apart from an empty text and from a null content, which the column wrote."""


class Unparsed(str):
    """A call's arguments text kept as written because it holds no JSON: the contract's bare-text form under the type the shared check records ARGUMENTS_MALFORMED from.

    Told apart from a text a format carries by design, a custom tool call's input or a span's bare
    command, which stay plain str.
    """


class Wordless(str):
    """A turn's text read from a content with a part that bore no words, an image or a worded part without its key: the other parts' words, under the type the shared check records PART_WITHOUT_WORDS from."""


# The roles a turn takes under each setting: the three chat roles, and for an agentic run a tool's answer too.
ROLES: dict[Setting, tuple[str, ...]] = {
    "chat": ("system", "user", "assistant"),
    "agentic": ("system", "user", "assistant", "tool"),
}

# The provenance of every turn an adapter reads from the record; the other word is written in two places alone, the opening human turn by the source's declared place and the closing assistant turn rebuilt_closing below builds from a stored answer.
RECORDED = "recorded"

# The closing turn built from a record's stored answer: the assistant's slot and kind, and the word that says it was built, not read.
REBUILT_CLOSING = {
    "role": "assistant",
    "tool_calls": [],
    "kind": "assistant",
    "provenance": "rebuilt",
}

# The problem recorded on a kept run with a message that carries no content field, read as a message without text: the model stopping without a word where it is the assistant's.
MESSAGE_WITHOUT_CONTENT = "message without content"

# The problem recorded on a kept run with a call whose arguments text holds no JSON: the call is carried with the text as its arguments, unparsed, under the loader's kind word, once however many calls kept theirs.
ARGUMENTS_MALFORMED = f"tool call's arguments: {MALFORMED}"

# The problem recorded on a kept run with a content part that bore no words, an image or a worded part without its key: the part is left out of the turn's text, the words beside it kept.
PART_WITHOUT_WORDS = "content part without words"

# The fact a run counts when the companion's table has no row under its key, or no revision is current for it: the field is None and the run stands.
FIELD_ABSENT = "companion field absent"

# The kinds a run is refused under at the domain seam: a pillar other than its source's, before any fill; under per run neither a word nor the fact of a table row declaring the task outside the five; a domain under a source declaring no domain field.
PILLAR_AGAINST_SOURCE = "pillar against the source's"
DOMAIN_MISSING = "domain missing"
DOMAIN_AGAINST_NO_FIELD = "domain under a source declaring no domain field"

# The contract's own reading of a research source's domain declaration, which a Source is held to at construction, so a word outside the five or a misspelt form never reaches a run.
DECLARATION: TypeAdapter[DomainDeclaration] = TypeAdapter(DomainDeclaration)

# The kind a row is refused under when its value under the source's own field is no key of the adapter's domain table, a non-string among them.
DOMAIN_OUTSIDE_TABLE = "domain outside the table"

# The kinds a parse failure outside the loader's own is said as, by the first class the error is an instance of, so ijson's cut-file class stands before its general one.
CATEGORIES: tuple[tuple[type[Exception], str], ...] = (
    (UnicodeDecodeError, "invalid UTF-8"),
    (JSONDecodeError, MALFORMED),
    (ijson.IncompleteJSONError, "malformed or cut JSON"),
    (ijson.JSONError, MALFORMED),
    (tarfile.TarError, "malformed or cut tar"),
    (gzip.BadGzipFile, "malformed or cut gzip"),
    (zlib.error, "malformed or cut gzip"),
    (EOFError, "malformed or cut gzip"),
)


class CompanionFiles(Protocol):
    """The companion's files at a run's revision, as the opener of a template prep reads them through the boundary: a file's text, and whether a file is listed."""

    def text(self, path: str) -> str:
        """The file's text, decoded as UTF-8.

        Raises:
            RefusedError: the file is unlisted, unread or no UTF-8, by its kind.
        """

    def has(self, path: str) -> bool:
        """Whether the path is among the listed files."""


# The fill rule of a source whose companion is a template: the row as the reader yielded it and the companion's files at the run's revision in, the opening human turn's text out; a refusal of the house's classes is the run's problem by kind.
type Opener = Callable[[Row, CompanionFiles], str]

# The rule of a source whose companion has a field prep: the run as read and its field, read through the boundary under the run's field the prep's key_from names, in; the run with the text placed and the field's fact among its facts out.
type Fielded = Callable[[Run, CompanionField], Run]


@dataclass(frozen=True)
class CompanionField:
    """The companion's per-run field as the source's fielded rule receives it, read by the worker through Boundary.companion_field: the table's text under the run's own key at the run's revision, or None with the fact the run counts.

    The text alone: what it means, a domain word among them, is the adapter's own table over it.
    A blank cell under the key is no text, so it is None with the fact as a missing row is.
    """

    text: str | None

    @property
    def facts(self) -> dict[str, int]:
        """The fact the run counts for the field, to spread into its facts: FIELD_ABSENT once under None, nothing otherwise."""

        if self.text is None:
            return {FIELD_ABSENT: 1}

        return {}


# The key of a run under a sibling companion: the declared key fields' values in order, each rendered as canonical JSON, never printed.
type Key = tuple[str, ...]


@dataclass(frozen=True)
class Waiting:
    """A run under a sibling companion whose record carries no first user message, held with its key, its position and the field read for it until the pass's index of sibling texts is whole.

    The parent hands it back with the whole index once every row is read.
    """

    run: Run
    key: Key
    where: str
    field: CompanionField | None = None


@dataclass
class Siblings:
    """The pass's index of first user messages by key under a sibling companion: per key, each distinct text with the source id of the first record carrying it in the pass's order.

    A worker's boundary gathers one over the rows it admitted; the parent merges them in the
    plan's order, so the first id is the same under any worker count, and hands the whole index
    back for the runs that waited. Nothing of it outlives the pass.
    """

    by_key: dict[Key, dict[str, str]] = field(default_factory=dict)
    pending: dict[str, tuple[Key, str]] = field(default_factory=dict)
    documents: dict[tuple[Key, str], str] = field(default_factory=dict)

    def add(self, key: Key, source_id: str, text: str) -> None:
        """One sibling's first message under its key, the id kept for a text first seen here; a kept record's key and text wait under its id for the document its worker writes next, since a source id is the dataset's own and may name two records."""

        held = self.by_key.setdefault(key, {}).setdefault(text, source_id)
        if held == source_id:
            self.pending[source_id] = (key, text)

    def documented(self, source_id: str, digest: str) -> None:
        """The hash of the record's ATIF document, held under the key and text the index just kept the record for, so a run opened from that text names that document; a record kept for nothing, or documented already, keeps nothing here."""

        pair = self.pending.pop(source_id, None)
        if pair is not None:
            self.documents.setdefault(pair, digest)

    def merge(self, other: Siblings) -> None:
        """The other index folded in after this one, so an id already held stays the first; the other's documents follow only where the fold kept the other's record for that key and text.

        So a record another worker kept and this one did not names no document here; nothing is
        pending in the parent, which writes no document.
        """

        for key, texts in other.by_key.items():
            for text, source_id in texts.items():
                self.add(key, source_id, text)
        self.pending.clear()
        for (key, text), digest in other.documents.items():
            if self.by_key.get(key, {}).get(text) == other.by_key.get(key, {}).get(
                text
            ):
                self.documents.setdefault((key, text), digest)

    def document_of(self, key: Key, text: str) -> str | None:
        """The hash of the document of the record kept for the key's text; None where none was kept, and under a read that kept no store."""

        return self.documents.get((key, text))

    def group_of(self, key: Key) -> Mapping[str, str] | None:
        """The key's distinct texts, each with its first id; None for a key no sibling carries."""

        return self.by_key.get(key)


class ExcludedRowError(ValueError):
    """A row a declared rule of the adapter excludes before it is read as a run: counted in the funnel under its kind, never a run and never a refusal of the survey's. The kind is a fixed phrase, never a value of the row's."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


@dataclass(frozen=True)
class RowGroup:
    """One unit of a file a worker reads on its own: a parquet row group, or whatever another reader cuts."""

    # The file, or the folder a reader cuts a unit from, in the boundary's canonical spelling.
    location: str

    # The unit's index in the file.
    index: int

    # Rows in the unit.
    rows: int

    # The bytes a read of the unit fetches, as the reader knows them.
    bytes: int


@dataclass(frozen=True)
class Reader:
    """How a source's entries are read, every read through the boundary handed in. Both callables are picklable, since a worker process calls rows.

    Every candidate the source presents is listed, or left out at listing, each a run, a counted
    exclusion or a refusal, in one of two forms. A candidate with a row travels: it is listed, and
    run_of excludes it with ExcludedRowError under the adapter's kind. A candidate with no row, a
    folder with nothing to read or a line outside the reader's keep form, is counted at listing
    through the boundary's left_out under the reader's kind. The survey holds each read to its
    listing.
    """

    # Every unit of one entry in file order, through the boundary, given the entry's location and the columns a read will ask for; a candidate left out while listing is counted, never dropped.
    groups: Callable[[Boundary, str, Sequence[str]], list[RowGroup]]

    # One unit's rows as dicts, through the boundary, the asked columns alone, the first `limit` rows or all under None: as many as the unit listed, a row the adapter is to exclude among them, since the survey holds each read to its listing.
    rows: Callable[[Boundary, RowGroup, Sequence[str], int | None], Iterator[Row]]


# The public registry's name, as every record names the registry a public source came from.
PUBLIC_REGISTRY = "public"

# The weight's contract, the one check of a registry entry's weight, at its construction.
WEIGHT = TypeAdapter(Weight)

# The name's contract, the one check of a registry entry's name, at its construction: a name outside it reaches no record, no artifact and no printed line.
NAME = TypeAdapter(SourceName)


@dataclass(frozen=True)
class PinnedDir:
    """One --sources-dir as the flags gave it, pinned: the directory, its position among them, 1 first, the place every refusal of it names, and the tree code read there as its registry loaded, which a survey reads again before its funnel."""

    folder: Path
    position: int
    code: TreeCode


@dataclass(frozen=True)
class Origin:
    """Where a source was registered: the registry's name, as every output names it, and the pinned --sources-dir its registry was loaded from, None for the public registry, the package's own, whose code is the public tree's."""

    registry: str
    pinned_dir: PinnedDir | None


# The origin every adapter declares its source under: the public registry; the loader stamps a --sources-dir's own in its place.
PUBLIC_ORIGIN = Origin(PUBLIC_REGISTRY, None)


@dataclass(frozen=True)
class Source:
    """One upstream set, as the survey and a later root build read it: the tier's own record of the source, its declared entries and how they are read, the declared part of the set the registry names, and where it was registered.

    Two facts under two names. The registry a source lives in is its role: the public registry
    is the dev registry, a --sources-dir registry the test registry, and every record the survey
    writes names the registry its source came from, as built. The record's tier is the
    license-derived word for what the data may become, public under a license in the allow list
    or private, whatever the registry: a public-tier source may live in a private registry.
    """

    # The name in the registry, the command line, and the data folders.
    name: str

    # The source as the tier records it in source.yaml: pillar, family, where it is published, its license and its tier.
    record: SourceRecord

    # The declared entries, each a file, a folder or a glob by its own kind in its own repository: an hf://datasets/<owner>/<name>@<commit>/<path> location at the commit the registry pins, or a path on disk.
    entries: tuple[FileEntry | FolderEntry | GlobEntry, ...]

    # The columns the adapter reads, so no other column's bytes are fetched.
    columns: tuple[str, ...]

    # The reader that cuts the files into units and yields their rows.
    reader: Reader

    # Bumped when run_of changes what it reads or how.
    version: str

    # One row of the files as a Run.
    run_of: Callable[[Row], Run]

    # How the source grades a run, declared here and held to by the survey's worker: pass_fail, a pass-or-fail verdict of the source's own in resolved; fractional, a figure in 0 to 1 in score, resolved None; none, no outcome, both None.
    # A fractional run the source left no figure for is read with score None and the fact "no score: errored run" counted; a score of the wrong shape is the row's refusal.
    grading: Grading

    # The scaffold's own strings the scrub replaces in every run, each with its replacement, after the private list and before the classes.
    replacements: tuple[tuple[str, str], ...] = ()

    # The hub configs or splits to read, by name, the registry's to declare and never an adapter's; empty for the whole set.
    subsets: tuple[str, ...] = ()

    # Per field, a dotted name reaching into a nested mapping, the values a record must hold to become a row, the registry's to declare; empty for every record.
    field_filters: Mapping[str, FieldFilter] = field(default_factory=dict)

    # The files never fetched, each a path prefix, a path component written */name/ or a file-name suffix written *suffix, the registry's to declare; empty for none.
    skip_files: tuple[str, ...] = ()

    # The session model the card declares, one name or a name per subset, given to a run whose record names none and never to one that does, the registry's to declare; None where the card declares none.
    declared_model: str | Mapping[str, str] | None = None

    # The companion declaration, its opener part and its field part, the registry's to declare; None for a source without one.
    companion: Companion | None = None

    # The fill rule of a companion with a template prep, the row and the files in and the opening turn's text out; None for a source with a file prep or no companion.
    opener: Opener | None = None

    # The rule over the companion's per-run field, the run and the field in and the run out, applied by the survey after run_of; None for a source whose companion declares no field prep.
    fielded: Fielded | None = None

    # Where a run's opening human turn comes from, the registry's to declare: log, as recorded; companion, built by the declared companion; record, built by the adapter from the record's own field.
    opener_place: OpenerPlace = "log"

    # Where the source was registered: the public registry as an adapter declares it, a --sources-dir's own as the loader stamps it, its directory pinned.
    origin: Origin = PUBLIC_ORIGIN

    # A research source's domain, one of three forms: a word for the whole set, filled where the adapter read none; PER_RUN, read from each row through the adapter's table; NO_DOMAIN_FIELD, none, the fact counted on each run. None on another pillar.
    domain: DomainDeclaration | None = None

    # The relative weight in the split of its pillar's target, the registry's to declare under the contract's Weight: 2.0, 1.0 or 0.5, the owner's three tiers; 1.0 where the registry declares none.
    weight: float = 1.0

    def __post_init__(self) -> None:
        """The name is one under the contract's SourceName, a research source declares its domain in one of the three forms, a source of another pillar declares none, and the weight is one under the contract's Weight.

        Raises:
            ValueError: a name or a weight outside the contract, by the field and the kind, pydantic's own error chained to nothing since its text quotes the value;
                a research source declaring no domain or a source of another pillar declaring one, named with the source.
        """

        # The field and the kind alone: a registry entry's name is a stored value once the registry is read back.
        try:
            NAME.validate_python(self.name)
        except ValidationError:
            refuse(ValueError("name: a source name is wanted"))

        try:
            WEIGHT.validate_python(self.weight)
        except ValidationError:
            refuse(ValueError("weight: a positive number is wanted"))

        if self.pillar != "research" and self.domain is not None:
            raise ValueError(
                f"{self.name}: a domain is declared on a {self.pillar} source"
            )

        if self.pillar == "research" and not is_declaration(self.domain):
            raise ValueError(
                f"{self.name}: a research source declares its domain: a word, {PER_RUN} or {NO_DOMAIN_FIELD}"
            )

    @property
    def pillar(self) -> Pillar:
        """The record's pillar."""

        return self.record.root.pillar

    @property
    def setting(self) -> Setting:
        """The setting the record's pillar derives."""

        return self.record.root.setting

    @property
    def family(self) -> str:
        """The record's family."""

        return self.record.root.family

    @property
    def license(self) -> str:
        """The record's license tag."""

        return self.record.root.license

    @property
    def tier(self) -> TierWord:
        """The record's tier word, public or private."""

        return self.record.root.tier


class RowShapeError(HouseRefusal, TypeError, ValueError):
    """A row, a turn or a call outside the shape its source or the contract states, said by place and kind.

    The place the renderer wrote is kept apart for a caller that stores one, so none reads the
    report behind the refusal, which is raised from no cause.
    """

    def __init__(self, message: str, place: str | None = None) -> None:
        super().__init__(message)
        self.place = place


def is_declaration(value: object) -> bool:
    """Whether the value is one of a research source's three domain forms, a word of the five, per run or no domain field, by the contract's strict reading."""

    try:
        DECLARATION.validate_python(value, strict=True)
    except ValidationError:
        return False

    return True


def chat_source(source_url: str, license: str, tier: TierWord) -> SourceRecord:
    """The tier's record of a chat source."""

    return SourceRecord(
        ChatSource(
            pillar="chat",
            family="chat",
            source_url=source_url,
            license=license,
            tier=tier,
        )
    )


def agentic_source(
    pillar: AgenticPillar,
    family: AgenticFamily,
    source_url: str,
    license: str,
    tier: TierWord,
) -> SourceRecord:
    """The tier's record of an agentic source of the pillar and the family."""

    return SourceRecord(
        AgenticSource(
            pillar=pillar,
            family=family,
            source_url=source_url,
            license=license,
            tier=tier,
        )
    )


def declared(
    source: Source,
    *,
    subsets: tuple[str, ...] = (),
    field_filters: Mapping[str, object] | None = None,
    skip_files: tuple[str, ...] = (),
    declared_model: str | Mapping[str, str] | None = None,
    companion: Mapping[str, object] | Companion | None = None,
    weight: float = 1.0,
) -> Source:
    """The adapter's source with the declared part of its dataset and its weight, the registry's one place to say which part is read and how the source weighs in its pillar's split.

    The subsets, the field filters, the files skipped, the model the card declares and the companion
    read for the opening human turn, each parsed under the funnel's Declared record once, here; the
    weight under the contract's Weight as the source is built.

    Raises:
        RefusalError: a skip rule of none of the three forms, a filter that is neither a list of values nor a min-max range, an empty name, a companion outside its contract.
        ValueError: a weight outside the contract, by the field and the kind.
    """

    match companion:
        case None | Companion():
            given = companion

        case Mapping():
            given = dict(companion)

        case _:
            assert_never(companion)

    record = validated(
        {
            "subsets": list(subsets),
            "field_filters": dict(field_filters or {}),
            "skip_files": list(skip_files),
            "model": declared_model
            if declared_model is None or isinstance(declared_model, str)
            else dict(declared_model),
            "companion": given,
        },
        Declared,
    )

    return replace(
        source,
        subsets=tuple(record.subsets),
        field_filters=dict(record.field_filters),
        skip_files=tuple(record.skip_files),
        declared_model=record.model,
        companion=record.companion,
        weight=weight,
    )


def registered(blocks: Mapping[Pillar, Sequence[Source]]) -> dict[str, Source]:
    """A registry's sources by name from its pillar blocks, each source under the block of its own pillar and each name once.

    Raises:
        ValueError: a source sits under another pillar's block, or a name is listed twice, said by the block and the position.
    """

    sources: dict[str, Source] = {}
    for pillar, block in blocks.items():
        for position, source in enumerate(block, 1):
            if source.pillar != pillar:
                raise ValueError(
                    f"{pillar} block: entry {position} is of the {source.pillar} pillar"
                )

            if source.name in sources:
                raise ValueError(
                    f"{pillar} block: entry {position} names a source listed already"
                )

            sources[source.name] = source

    return sources


def marks_result(marker: object) -> bool:
    """Whether a format's result marker, the value under its result key, marks a tool result: a non-blank text alone. Null, a blank or a scalar of another type, which a uniform schema writes on every message, marks nothing; every reader asks here."""

    return isinstance(marker, str) and marker.strip() != ""


def placed(position: int | None, *parts: object) -> str:
    """Where a refusal happened, as every line under the sources says it: the row by its position in the source when the reader counts one, then each part, a turn's, an event's or a key's position or a column's name.

    A row's id and a key's text are stored values, so no part is ever one of them; the worker
    that reads the rows adds their position in the group where the reader counts none. An
    integer of any kind places, a numpy or an Arrow scalar through its __index__ as a Python
    int does; a bool, which indexes as 0 or 1, and a text, an id handed where a position
    belongs, are refused here as a row's refusal, so the survey names the row and goes on
    instead of dying in a worker.

    Raises:
        RowShapeError: the position is no integer, or a bool.
    """

    if position is not None:
        try:
            if isinstance(position, bool):
                raise TypeError
            position = operator.index(position)
        except TypeError:
            refuse(RowShapeError("a row's position is an int, never its id"))

    located = () if position is None else (f"row {position}",)

    return ": ".join(str(part) for part in (*located, *parts))


def required(row: Row, column: str, source: str, position: int | None = None) -> object:
    """The row's value under the column, refused when the column is missing or the value is null or a string NonEmpty would refuse, empty or whitespace alone, by the contract's own rule.

    A null id read as the text None would merge unrelated runs in the deduplication, a null
    repository would gather them under one name, and an empty id, task or repository would do the
    same past the contract's own check, which names neither the source nor the row.

    Args:
        row: one row as the reader yields it.
        column: the column the adapter needs.
        source: the source's name, for the refusal.
        position: the row's position in the source where the reader counts one, so the refusal names the row; never its id.

    Returns:
        The value, never None.

    Raises:
        RowShapeError: the column is missing from the row or holds null or a blank string, named with the source and the row's position.
    """

    value = row.get(column)
    where = "a row" if position is None else placed(position)
    if value is None:
        raise RowShapeError(f"{source}: {where} has no {column}")

    if isinstance(value, str) and is_blank(value):
        raise RowShapeError(f"{source}: {where} has an empty {column}")

    return value


def typed[T](
    value: object, kind: type[T] | tuple[type[T], ...], what: str, source: str
) -> T:
    """The value when it is of the kind, or of one of the kinds given as a tuple, refused otherwise: a scalar where a list was due, text where a mapping was, the number 1 spelled as text, or a boolean where a number was.

    Args:
        value: what the row holds.
        kind: the type the adapter reads it as, or the types it reads it as one of.
        what: what the value is, for the refusal.
        source: the source's name, for the refusal.

    Returns:
        The value, of the kind.

    Raises:
        RowShapeError: the value is of none of the kinds, named with the source, the kinds and the value's own kind, never the value.
    """

    kinds = kind if isinstance(kind, tuple) else (kind,)
    # bool is an int to isinstance, and a flag where a count was due is a shape the row did not promise.
    if not isinstance(value, kinds) or (isinstance(value, bool) and bool not in kinds):
        expected = " or ".join(each.__name__ for each in kinds)
        refuse(
            RowShapeError(f"{source}: {what} is {type(value).__name__}, not {expected}")
        )

    return value


def required_text(
    row: Row, column: str, source: str, position: int | None = None
) -> str:
    """The row's text under the column: present, not empty, and text, by required and typed, named with the source, the column and the row's position.

    Raises:
        ValueError: the column is missing, null, empty or not text.
    """

    where = "a row's" if position is None else f"{placed(position)}:"

    return typed(
        required(row, column, source, position), str, f"{where} {column}", source
    )


def text_of(value: object, what: str, source: str) -> Text:
    """A turn's text: the text itself, nothing for a null, which is a message that carried no text and which the complete filter then reads, never a refusal, or the stored cut form the bench's own ATIF reader hands back, which no column's value is.

    Raises:
        RowShapeError: the value is neither text nor null.
    """

    if value is None:
        return ""

    if isinstance(value, TruncatedText):
        return value

    return typed(value, str, what, source)


def content_of(record: Row, what: str, source: str) -> object:
    """A message record's content: the value under the key, a null included, which text_of then reads as a turn without text.

    A record without the key at all is a shape the column did not promise, refused by the source
    and the record's place, the one text for that kind. The chat readers read that record through
    record_turns instead: a turn without text on a kept run, marked for the shared check to record
    MESSAGE_WITHOUT_CONTENT.

    Raises:
        RowShapeError: the record has no content key, named with the source and its place.
    """

    if "content" not in record:
        raise RowShapeError(f"{source}: {what} has no content")

    return record["content"]


def category_of(error: Exception) -> str:
    """The refusal's category for a parse failure, in the reader's own words: the loader's own kind, else the first of CATEGORIES the error is an instance of, else the class's name alone.

    The parser's message is left out: it carries an excerpt of the file's text, a run's own words
    before the scrub, or gzip's the file's first bytes; the loader's kind carries nothing of the text.
    """

    if isinstance(error, JSONTextError):
        return error.kind

    for failure, words in CATEGORIES:
        if isinstance(error, failure):
            return words

    return type(error).__name__


def parsed_json(text: str, what: str, source: str) -> object:
    """The text's JSON value through the loader, under its bounds.

    Raises:
        RowShapeError: the text is no JSON under the bounds, named with the source, what it was and the kind, never with the text.
    """

    try:
        return json_value(text)
    except ValueError as error:
        refuse(RowShapeError(f"{source}: {what}: {category_of(error)}"))


def leaf_text(value: object) -> str:
    """A scalar as the turn's text carries it: a string as itself, any other as JSON spells it."""

    if isinstance(value, str):
        return value

    return dumps(value)


def entries_of(
    container: dict[str, object] | list[object],
) -> Iterator[tuple[str, object]]:
    """A container's items, each as the prefix its text takes and the value: key= under a mapping, nothing under a list."""

    if isinstance(container, dict):
        return ((f"{key}=", item) for key, item in container.items())

    return (("", item) for item in container)


def rendered(value: object) -> str:
    """A decoded JSON value as the turn's text carries it: a string as itself, a mapping as key=value pairs and a list as its items, comma-separated, a scalar as JSON spells it, so no escape of the adapter's making reaches the text.

    Folded with a stack of its own and no recursion: the loader admits a value NESTING levels deep,
    and a recursive fold meets the interpreter's limit near half that.
    """

    if not isinstance(value, (dict, list)):
        return leaf_text(value)

    # One frame per open container: its entries still to fold, the parts folded so far, and the prefix its own text joins its parent under.
    frames: list[tuple[Iterator[tuple[str, object]], list[str], str]] = [
        (entries_of(value), [], "")
    ]
    while True:
        entries, parts, prefix = frames[-1]
        entry = next(entries, None)
        if entry is None:
            frames.pop()
            text = ", ".join(parts)
            if not frames:
                return text

            frames[-1][1].append(prefix + text)
            continue

        key, item = entry
        if isinstance(item, (dict, list)):
            frames.append((entries_of(item), [], key))
            continue

        parts.append(key + leaf_text(item))


def rendered_call(call: ToolCall) -> str:
    """The call as a reader shows it, derived at read and never stored: name(arguments), the arguments rendered as key=value pairs or as the bare string the source gave, and the name alone where the reader carried no arguments."""

    if call.arguments is None:
        return call.name

    return f"{call.name}({rendered(call.arguments)})"


@dataclass(frozen=True)
class NativeGap:
    """What one harness writes in place of a tool output's cut middle, measured at one version, the text a harness cell's trajectory carries where the plain cell shows GAP_MARKER.

    Attributes:
        version: the harness version the text was measured at, the one verbatim serves; a request derived under another version refuses the cell.
        marker: the text between the head and the tail, {dropped} standing for the dropped count, in tokens, the unit the harness states; the count is the tier's tokenizer's, where the harness's own would be its estimate over the bytes it dropped.
        source: where the text was read, for the next measurement.
    """

    version: str
    marker: str
    source: str


class NoNativeGap(StrEnum):
    """Why a harness's own cut of a tool output cannot be rendered from the stored form, one fixed sentence per such harness, which a plan-time refusal carries: the figures its form states are none the stored cut carries, or no form is measured."""

    CLAUDE_CODE = (
        "claude-code 2.1.358 cuts a tool output to a head-only preview naming the whole output's size and a file, "
        "or around a count of the characters cut, none of which the stored cut carries"
    )
    OPENCODE = (
        "opencode 2.7.0 cuts a tool output around a note counting lines and bytes and naming a file, "
        "none of which the stored cut carries"
    )
    ANTIGRAVITY = "no cut of a tool output is measured for antigravity 1.6.7"


# The native gap of every harness whose form states its figure in tokens, the one unit the stored cut carries, each read at the named place, where the next reader re-measures it; the ellipsis is U+2026, as Codex writes it.
NATIVE_GAPS: dict[Served, NativeGap] = {
    "codex": NativeGap(
        version="0.180.0",
        marker="\u2026{dropped} tokens truncated\u2026",
        source=(
            "plan_token_truncation in codex-rs/utils/string/src/truncate.rs at rust-v0.180.0, applied to a "
            "function or custom tool call's output as it joins the history unless its audio budget was applied "
            "already, core/src/context_manager/history.rs through truncate_function_output_payload, under the "
            "tokens policy every model of models-manager/models.json declares; verbatim's resumed/truncate.ts "
            "writes the same on replay"
        ),
    ),
}

# Why each other harness renders no gap, the sentence its plan-time refusal carries; a harness is in this table or in NATIVE_GAPS, never both, never neither.
NO_NATIVE_GAP: dict[Served, NoNativeGap] = {
    "claude-code": NoNativeGap.CLAUDE_CODE,
    "opencode": NoNativeGap.OPENCODE,
    "antigravity": NoNativeGap.ANTIGRAVITY,
}

# The marker a reader shows in a cut tool output's gap, on a line of its own, from the stored count alone: rendered at read by every renderer through rendered_text, in no stored text.
# A harness cell's trajectory shows the harness's own marker through native_text instead.
GAP_MARKER = "\n[... {dropped} tokens dropped ...]\n"


def rendered_text(message: Message) -> str:
    """The message's text as a reader shows it, derived at read and never stored: the words whole, or for a tool output the build cut its head, the gap marker naming the dropped tokens, and its tail.

    A kind the union gains tomorrow fails here at the type check and at run time alike.
    """

    match message.text:
        case str() as text:
            return text
        case TruncatedText(head=head, tail=tail, dropped_tokens=dropped):
            return head + GAP_MARKER.format(dropped=dropped) + tail
        case other:
            assert_never(other)


def native_text(part: TruncatedText, gap: NativeGap) -> str:
    """The cut as the harness writes one of its own: the head, the harness's marker with the dropped tokens in its place, the tail; derived at read for a harness cell's trajectory alone, the stored form untouched."""

    return part.head + gap.marker.format(dropped=part.dropped_tokens) + part.tail


def nonempty(value: object, what: str, source: str) -> str:
    """The value as text with something in it.

    Raises:
        RowShapeError: the value is no text, or blank: an empty id would merge runs, an empty kind would name none.
    """

    text = typed(value, str, what, source)
    if text.strip() == "":
        raise RowShapeError(f"{source}: {what} is empty")

    return text


def number(value: object, what: str, source: str) -> float:
    """A recorded number, refused when it is a bool, which Python counts as one, no number at all, or a float that is no finite number, which a JSON numeral past the float's range reads as and no arithmetic downstream holds.

    Raises:
        RowShapeError: the value is not a number, or is a float that is not finite, named with the source.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RowShapeError(f"{source}: {what} is {type(value).__name__}, not a number")

    if isinstance(value, float) and not math.isfinite(value):
        raise RowShapeError(f"{source}: {what} is not finite")

    return value


def message_named(document: dict[str, object], source: str, where: str) -> Message:
    """The Message of the document, read through the contract's renderer so a refusal names the place and the kind, never the turn's words or a call's arguments; raised from no cause, so pydantic's report, which echoes the input, is on no traceback either.

    Raises:
        RowShapeError: the document is outside the contract, the refusal naming the source, the turn's place and every problem as the renderer writes it.
    """

    try:
        return validated(document, Message)
    except RefusalError as error:
        problems = "; ".join(error.problems())
        refuse(RowShapeError(f"{source}: {where}: {problems}", first_place(error)))


def answer_placement(answer: str, messages: Sequence[Message]) -> AnswerPlacement:
    """The placement of a stored answer against the run's tool outputs, compared as stored: equal to the last output, inside some output, or nowhere."""

    outputs = [
        rendered_text(message) for message in messages if message.kind == "tool_result"
    ]
    if outputs and answer == outputs[-1]:
        return "last_tool_output"

    if any(answer in output for output in outputs):
        return "in_a_tool_output"

    return "nowhere"


def rebuilt_closing(
    answer: str, messages: Sequence[Message], what: str, source: str, where: str
) -> tuple[Message, AnswerPlacement]:
    """The closing assistant turn built from a record's stored answer, carried as rebuilt with no call, and the placement of the answer against the run's tool outputs, compared as stored: equal to the last output, inside some output, or nowhere.

    The answer is text: a record storing the answer as a number is refused by the adapter's string
    rule before this, so its spelling never becomes closing text, a case the hub rules on if one
    appears in a source.

    Args:
        answer: the stored answer, as the record holds it.
        messages: the run's read turns, which the closing turn follows.
        what: the record's field, for a refusal.
        source: the source's name, for a refusal.
        where: the row, for a refusal.

    Raises:
        RowShapeError: the answer is empty, which would make an empty closing turn, by the row and the field.
    """

    if answer == "":
        raise RowShapeError(f"{source}: {where}: {what} is empty")

    closing = message_named(
        {**REBUILT_CLOSING, "text": answer}, source, f"{where}: closing turn"
    )

    return closing, answer_placement(answer, messages)


def turns_of(
    turns: Iterable[Turn], pillar: Pillar, source: str, position: int | None = None
) -> CheckedMessages:
    """The messages of one row: each role checked against the roles of the setting the pillar derives, so no adapter carries a role check of its own, each call a ToolCall, and each kind the reader's where it told one, else the role's own.

    The problems a reader marks on a turn come out beside the messages, each once for the row,
    for the run to take at its admission: MESSAGE_WITHOUT_CONTENT where a text is Contentless,
    PART_WITHOUT_WORDS where a text is Wordless, ARGUMENTS_MALFORMED where a call's arguments are
    Unparsed.

    Args:
        turns: the row's turns as the adapter read them off its columns.
        pillar: the source's pillar, whose setting fixes the roles a turn may take.
        source: the source's name, for a refusal.
        position: the row's position in the source where the reader counts one, for a refusal; never its id.

    Raises:
        RowShapeError: a role is not text, or a content is neither text nor null, named with the source and the turn's place; a role outside the setting's roles, by the turn's place alone; a call or a kind outside the contract, by its place.
    """

    roles = ROLES[setting_of(pillar)]
    messages = []
    problems = []
    for index, (role, content, tool_calls, *told) in enumerate(turns):
        where = placed(position, f"turn {index}")
        named = typed(role, str, f"{where}: role", source)
        if named not in roles:
            raise RowShapeError(
                f"{source}: {where}: role is none of {', '.join(roles)}"
            )

        text = text_of(content, f"{where}: content", source)
        kind = DERIVED_KIND[named]
        if told:
            (kind,) = told
        document = {
            "role": named,
            "text": text,
            "tool_calls": [
                {"name": name, "arguments": arguments} for name, arguments in tool_calls
            ],
            "kind": kind,
            "provenance": RECORDED,
        }
        messages.append(message_named(document, source, where))

        if isinstance(content, Contentless):
            problems.append(MESSAGE_WITHOUT_CONTENT)
        if isinstance(content, Wordless):
            problems.append(PART_WITHOUT_WORDS)
        if any(isinstance(arguments, Unparsed) for _, arguments in tool_calls):
            problems.append(ARGUMENTS_MALFORMED)

    return CheckedMessages(messages, problems)


def record_turns(records: Sequence[Row]) -> list[Turn]:
    """The turns of role-and-content records, for turns_of to check: a record with no content field is a turn whose text is Contentless, which the check records as MESSAGE_WITHOUT_CONTENT once for the row.

    The rule a step dialect that may omit the field needs. A content of null is a turn without
    text and no problem: the null is a value the column wrote, the absent field is a fact of
    another kind, and only the second goes on record.
    """

    return [
        (
            record.get("role"),
            record["content"] if "content" in record else Contentless(),
            (),
        )
        for record in records
    ]


def message_turns(messages: object, what: str, source: str) -> list[Turn]:
    """The turns of a role-and-content list, the shape the chat format and the Responses API input share, for turns_of to check, through record_turns, each refusal naming the column.

    Raises:
        RowShapeError: the list or a message is not the shape the column states.
    """

    entries = typed(messages, list, what, source)
    records = [typed(entry, dict, f"a message of {what}", source) for entry in entries]

    return record_turns(records)


def run_named(source: str, position: int | None, /, **fields: object) -> Run:
    """The Run of the fields, refused when one misses the contract.

    Raises:
        RowShapeError: the fields outside the contract, the refusal naming the source, the row's position where the reader counts one and every problem as the renderer writes it, a place and a kind, never a value.
    """

    try:
        return validated(fields, Run)
    except RefusalError as error:
        problems = "; ".join(error.problems())
        refuse(
            RowShapeError(f"{source}: {placed(position, problems)}", first_place(error))
        )


def outcome_problem(
    grading: Grading, resolved: bool | None, score: float | None
) -> str | None:
    """Why a run's outcome, its verdict and its score, is outside its source's grading, None when it fits: under pass_fail no score; under fractional no verdict, the score a figure or None where the source left none; under none neither.

    The field and the word, never the value: the one rule the worker holds a read run to and
    the refilter holds a saved line to. A score of the wrong shape never reaches it: the
    contract refuses one outside 0 to 1 or not finite, the adapter a non-number.
    """

    match grading:
        case "pass_fail":
            scored, judged = False, True
        case "fractional":
            scored, judged = True, False
        case "none":
            scored, judged = False, False
        case _:
            assert_never(grading)

    if not scored and score is not None:
        return f"score is a figure under the {grading} grading"

    if not judged and resolved is not None:
        return f"resolved is a verdict under the {grading} grading"

    return None


def graded(run: Run, grading: Grading, source: str) -> Run:
    """The run as its source's declared grading admits it, by outcome_problem: the worker's one check of a read run, so no adapter holds its own.

    Raises:
        RowShapeError: the run's outcome is outside its word, named with the source, the field and the word, never the value.
    """

    problem = outcome_problem(grading, run.resolved, run.score)
    if problem is not None:
        raise RowShapeError(f"{source}: {problem}")

    return run


def declared_on(run: Run, source: Source) -> Run:
    """The run with what its source's domain declaration gives every run of the source, read or not.

    A whole-source word where the run carries none, or the fact no domain field counted on it;
    nothing under per run, where the word is the row's own to give, and nothing on a source of
    another pillar.

    Raises:
        AssertionError: a declaration outside the three forms, which Source refuses at construction.
    """

    match source.domain:
        case None | "per run":
            return run
        case "no domain field":
            return run.model_copy(update={"facts": {**run.facts, NO_DOMAIN_FIELD: 1}})
        case "ml" | "cs" | "physics" | "chemistry" | "biology" as word:
            if run.domain is not None:
                return run

            return run.model_copy(update={"domain": word})
        case _ as unexpected:
            assert_never(unexpected)


def domained(run: Run, source: Source, where: str) -> Run:
    """The read run under its source's domain declaration, the worker's one check of the field, so no adapter holds its own.

    The run's pillar is held to the source's; under per run the adapter's word is required, or
    the fact that its table row declares the task outside the five; a word is refused under no
    domain field; then declared_on adds what the declaration gives every run.

    Raises:
        RowShapeError: a run of a pillar other than its source's, one under per run with neither a domain nor the outside fact, or one carrying a domain under no domain field, named with the source, the place and the kind, never the value.
    """

    if run.pillar != source.pillar:
        raise RowShapeError(f"{source.name}: {where}: {PILLAR_AGAINST_SOURCE}")

    if (
        source.domain == PER_RUN
        and run.domain is None
        and DOMAIN_OUTSIDE_FIVE not in run.facts
    ):
        raise RowShapeError(f"{source.name}: {where}: {DOMAIN_MISSING}")

    if source.domain == NO_DOMAIN_FIELD and run.domain is not None:
        raise RowShapeError(f"{source.name}: {where}: {DOMAIN_AGAINST_NO_FIELD}")

    return declared_on(run, source)


def domain_of(
    table: Mapping[str, Domain | None], value: object, source: str
) -> Domain | None:
    """The domain the adapter's table gives the row's value under the source's own field: a closed dict, data a reader checks against the set's card and never a code path.

    The set's words on the left; on the right one of the five, or None for a word whose task is
    outside them.

    Args:
        table: the adapter's mapping, every value of the set it admits, a word of the five or None for a task outside them, never force-fit.
        value: what the row holds under the source's own field.
        source: the source's name, for the refusal, as every helper here takes it; the row's position is the survey's own, kept on the row's summary and never in the funnel's key.

    Returns:
        The word, or None under a row declaring the task outside the five, which the run counts through outside_the_five.

    Raises:
        RowShapeError: the value is no key of the table, a non-string among them, named with the source and the kind, never the value: deciding a task is outside the five is a row, forgetting one is not.
    """

    if not isinstance(value, str) or value not in table:
        raise RowShapeError(f"{source}: {DOMAIN_OUTSIDE_TABLE}")

    return table[value]


def outside_the_five(domain: Domain | None) -> dict[str, int]:
    """The fact a run counts beside its adapter's own under a table row declaring its task outside the five: DOMAIN_OUTSIDE_FIVE once under None, nothing under a word.

    The seam tells a declared absence from a forgotten word by it.
    """

    if domain is None:
        return {DOMAIN_OUTSIDE_FIVE: 1}

    return {}


def mapping_turns(
    entries: Sequence[object], pillar: Pillar, source: str, position: int | None = None
) -> CheckedMessages:
    """The messages of a row whose turns are mappings with a role and a content key, the shape most chat columns share, through record_turns and turns_of.

    Raises:
        RowShapeError: an entry is no mapping, or a turn fails the shared check, named with the source and the row's position.
    """

    records = [
        typed(entry, dict, f"{placed(position, 'a turn')}", source) for entry in entries
    ]

    return turns_of(record_turns(records), pillar, source, position)


def session_bytes(messages: Sequence[Message]) -> bytes:
    """The bytes the session id hashes: one JSON line per message, in order, the role, the text and the calls.

    The kind and the provenance are left out: the one is the benchmark's reading of the slot,
    the other where the words came from, and neither is part of the session's identity, so an
    id stands whatever the readers learn to tell. The stored log is stored_bytes, which carries
    both.
    """

    return "".join(
        message.model_dump_json(exclude={"kind", "provenance"}) + "\n"
        for message in messages
    ).encode("utf-8")


def session_id(messages: Sequence[Message]) -> str:
    """The session's id, the tier's own name for it: the SHA-256 over session_bytes, so neither the kind nor the provenance moves an id."""

    return session_id_of(session_bytes(messages))


def stored_bytes(messages: Sequence[Message]) -> bytes:
    """The bytes a tier's session log holds: one JSON line per message, in order, each message whole, its kind and its provenance with it, so a tool result under the user role reads back as one and a rebuilt turn as rebuilt."""

    return "".join(message.model_dump_json() + "\n" for message in messages).encode(
        "utf-8"
    )


class LogError(ValueError):
    """A stored log whose line does not read as a message, named by the line and the problem's place and kind alone."""


def messages_of(data: bytes) -> list[Message]:
    """A stored log's messages, one per line, the one reader of the form stored_bytes writes, which the survey's tests read back through: the writer's own file, so no line is skipped and a blank one is no message.

    A line carries its kind, as the tier's writer stores it: a line without one is refused by its
    number, the field and the kind, never read as its role's, so a tool's result under the user
    role never reads back as the reader's words.

    Raises:
        LogError: a line that is no message, a blank line among them, named by its number and pydantic's location and type, never its text; a rebuilt turn outside its two places, by its line.
    """

    messages = []
    for number, line in every_line_of(data):
        try:
            messages.append(validated(loaded_json(line), Message))
        except JsonLineError as error:
            refuse(LogError(f"line {number}: {error}"))
        except RefusalError as error:
            refuse(LogError(f"line {number}: {stored_detail(error)}"))

    # The run's rule over the lines together: a rebuilt turn at the opening human or the closing assistant turn alone; the reason is a StrEnum member, so it formats as its own fixed sentence.
    index = misplaced_rebuilt(messages)
    if index is not None:
        raise LogError(
            f"line {index + 1}: provenance: {RunReason.REBUILT_OUT_OF_PLACE}"
        )

    return messages

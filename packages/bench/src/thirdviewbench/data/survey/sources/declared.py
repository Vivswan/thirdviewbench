"""The declared part of a dataset, and the one boundary every read of the set passes.

The registry names the part: the entries read, each a file, a folder or a glob by its own stated
kind in its own repository, the subsets, the field filters a record passes before it becomes a
row, the files never fetched, and the model the card declares for a record that names none. A
Boundary is built from the Source once per survey in the parent and once per worker, its
declaration in the one canonical form, canonical(), which every location handed to a door takes
too, so a comparison is canonical against canonical and a request carries the admitted spelling;
funnel.json records the part as declared. A declared model's keys are declared subsets when
subsets are declared, and a row's model is the one of the subset that admitted it; over the whole
set the longest key naming the row's path names it, a tie refused.

The companion read for the opening human turn is declared beside them, with two doors of its
own, companion_entries and companion_bytes: each admits by text first, the request at a row of
the declared companion's table and a path one spelling of the slug's class in one of its prep's
forms, before anything is touched; the set's own rules stay apart, so the listing the id form
counts over is whole, an entry that is a link is refused, listed or read, and every listing and
read of it is whole or refused, never a part. companion_field is the door a run's field comes
through: the companion's table at the run's revision, read once per process over companion_bytes,
its row under the run's own key, a table outside its contract refused by the table's position and
the kind.

admits() is the one admission, for the planner's entries and every reader's location, the kind
always given: an entry's by its type, a listed child's by the listing. The doors over it (opened,
streamed, size_of, entries_under) are the only way to a file's bytes, a folder's entries or a
file's size: each admits first, with no request made, refuses a declared entry asked for as the
other kind, and says a failure inside by the position the survey is at and the failure's kind
alone, never a path. A worker's boundary re-admits its ticket, the planner's word for one row
group, before the reader sees it, so a ticket outside the declaration reads nothing.
"""

import csv
import fnmatch
import io
import os
import posixpath
import re
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISREG
from typing import IO, assert_never

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.root import is_blank
from thirdviewbench.contracts.survey.companion import (
    Companion,
    CompanionReason,
    FieldFromRepository,
    OpenerFromRepository,
    OpenerFromSiblings,
    RepositoryHostedPart,
    companion_forms,
    field_key,
    revision_at,
    shaped,
    table_in_forms,
)
from thirdviewbench.contracts.survey.declared import (
    Declared,
    EntryKind,
    FieldFilter,
    FileEntry,
    FolderEntry,
    GlobEntry,
    IntRange,
    Repository,
    SourceEntry,
)
from thirdviewbench.contracts.survey.run import Run, RunDate
from thirdviewbench.data.survey.sources.formats import hub
from thirdviewbench.data.survey.sources.formats.hub import (
    HUB_PREFIX,
    FormError,
    located,
    spelled,
    status_of,
    with_retries,
)
from thirdviewbench.data.survey.sources.holds import dict_hold
from thirdviewbench.data.survey.sources.records import (
    CompanionField,
    Row,
    RowGroup,
    RowShapeError,
    Siblings,
    Source,
    category_of,
)
from thirdviewbench.readers.json_line import (
    JSON_INVALID,
    JsonLineError,
    lines_of,
    loaded_json,
)
from thirdviewbench.readers.unread import (
    found_at,
    is_folder_at,
    is_link_at,
    unread_kind,
)

# The character a skip rule opens with for a component or a suffix form; a prefix form never holds it.
WILDCARD = "*"

# What separates a nested field's steps in a field filter's name.
DOT = "."

# What a refusal of a read outside the declared part says: the kind alone, the location being a listed value.
OUTSIDE_DECLARED = "a read outside the declared part of the set"

# What a door says of a path asked for as the other kind than the boundary holds it, a declared entry's stated kind or the kind of its first admission: the kind alone, the path named by the position the survey is at.
FOLDER_OPENED = "a folder opened as a file"
FILE_LISTED = "a file listed as a folder"

# The companion host whose repository is a folder on disk, the test route and an offline copy's; the other host is GitHub's, hub.py's raw-file host.
DISK_HOST = "disk"

# The characters a component of a companion path may hold, the slug's class as the form says: letters, digits, dash, underscore, dot. Any other character, a backslash or a URL delimiter among them, is refused before any request or read.
COMPONENT_CLASS = re.compile(r"[A-Za-z0-9._-]+")

# What a refusal of a companion read says, the kind alone: a path the form or the class refuses, an entry or a read that is a symbolic link, a listed entry outside the class, and the listing when a folder of it cannot be walked.
OUTSIDE_COMPANION_FORM = "a path outside the companion's form"
LINKED = "a link"
OUTSIDE_CLASS = "a character outside the slug's class"
LISTING = "companion listing"
UNLISTED = "not in the listing"

# What a declaration's entry is refused for at build, the kind alone, said by the entry's position.
COMPANION_ENTRY_ALONE = "a companion entry on a source without a companion"
DECLARED_ALREADY = "a path declared already"

# What a group is refused for at ticketing, the kind alone, said by the entry's position: its path is none this boundary admitted, so no kind is on record for it.
NEVER_ADMITTED = "a group the boundary never admitted"
ANOTHER_REPOSITORY = "a ticket of another repository than the reader's"

# What a refusal of the companion's table says: the table's place, the companion's one declared table at position 1, an entry's position among the table's entries where one is at fault, then the kind.
TABLE = "companion table 1"
ENTRY = "entry"
EMPTY_TABLE = "empty table"
BYTE_ORDER_MARK = "a byte order mark"
MALFORMED_CSV = "malformed CSV"
REPEATED_COLUMN = "a repeated column"
NO_KEY_COLUMN = "no key column"
NO_VALUE_COLUMN = "no value column"
OTHER_WIDTH = "a row of another width"
NO_OBJECT = "an entry that is no object"
KEY_NOT_TEXT = "a key that is no text"
VALUE_NOT_TEXT = "a value that is no text"
DUPLICATE_KEY = "a duplicate key"


class RefusedError(OSError):
    """A read the boundary refused or saw fail, said by the position the survey was at and the failure's kind alone, never a path: what the survey prints, and what an adapter that catches reads the kind from."""

    def __init__(self, kind: str, where: str | None) -> None:
        super().__init__(kind if where is None else f"{where}: {kind}")
        self.kind = kind
        self.where = where

    def __reduce__(self) -> tuple[type[RefusedError], tuple[str, str | None]]:
        """How a worker's refusal crosses to the parent: the same class with its two parts, since OSError's own form would hand the message to the first."""

        return type(self), (self.kind, self.where)


class MissingError(RefusedError, FileNotFoundError):
    """A refusal for nothing under the location: the one an adapter reading a named file that may be absent catches."""


class DeniedError(RefusedError, PermissionError):
    """A refusal for a token or a right the system or the hub refused."""


class OutsideDeclaredError(MissingError):
    """A read of a location the declaration leaves out, refused before any request: absent to an adapter, as a file the declaration never reads is."""


@dataclass(frozen=True)
class Listed:
    """One entry of a listed folder: its location in the folder's own scheme, whether it is a regular file, and a file's size in bytes."""

    location: str
    regular: bool
    size: int


@dataclass(frozen=True)
class Declaration:
    """One source's declared part in canonical form: the rules, the entries with their stated kinds, each primary entry's kind by its path, the disk entries' common folder, and the companion.

    The companion is kept as declared, beside its folder on disk in canonical form computed once
    here, so no request's spelling is ever resolved.

    Under the common folder a path keeps every component, as a hub path keeps its path in the
    repository.
    """

    subsets: tuple[str, ...]
    field_filters: Mapping[str, FieldFilter]
    skip_files: tuple[str, ...]
    model: str | Mapping[str, str] | None
    root: str | None
    entries: tuple[SourceEntry, ...]
    kinds: Mapping[str, EntryKind]
    companion: Companion | None
    opener_root: str | None
    field_root: str | None


@dataclass(frozen=True)
class Ticket:
    """One row group as the plan hands it to a worker, every field a figure or the canonical path.

    The entry it was listed under by position and repository, the group's path, the kind the
    plan's boundary admitted that path as, a regular file under True, its index in the entry,
    and the rows and bytes the listing counted.

    A worker's boundary re-admits it, Boundary.admitted, as that kind before the reader sees it,
    so a stale or tampered ticket reads nothing. multiprocessing pickles it as the plain record
    it is.
    """

    entry: int
    repository: Repository
    path: str
    regular: bool
    index: int
    rows: int
    bytes: int


@dataclass
class Tables:
    """The process's companion tables, one per field part and revision, built at the first run that needs one and kept: the rows by key, or the refusal every run of the process then carries."""

    by_key: dict[tuple[str, ...], dict[str, str] | RefusedError] = field(
        default_factory=dict
    )


TABLES = Tables()
dict_hold("companion tables", TABLES.by_key)


def failure_kind(error: OSError) -> str:
    """What a read that failed is called in a line: a refusal's or the hub's own kind, the HTTP status behind the failure when the hub answered one, else the house's word for the system's kind, never a path or the system's own words.

    Total over OSError, the one class the doors catch: a refusal and the hub's own error are
    OSErrors, and the hub's retry wrapper words every client error as its own before it leaves
    the hub, so no other class reaches a door.
    """

    if isinstance(error, RefusedError | hub.HubError):
        return error.kind

    status = status_of(error)
    if status is not None:
        return f"HTTP {status}"

    return unread_kind(error)


def refusal(
    kind: str, like: type[BaseException] = OSError, where: str | None = None
) -> RefusedError:
    """The refusal to raise at the position `where`, of the class the failure's own tells: MissingError for a FileNotFoundError, DeniedError for a PermissionError, else RefusedError."""

    if issubclass(like, FileNotFoundError):
        return MissingError(kind, where)

    if issubclass(like, PermissionError):
        return DeniedError(kind, where)

    return RefusedError(kind, where)


def worded(kind: str, where: str | None) -> str:
    """What a reader's own refusal says at the position `where`: the position and the kind, the kind alone outside a survey; never a path, which is a stored value."""

    if where is None:
        return kind

    return f"{where}: {kind}"


def refused_spelling(text: str) -> None:
    """Refuse what no spelling of a location, a rule or a subset may hold, before any folding: a NUL byte, or a `..` segment.

    Raises:
        FormError: the kind alone.
    """

    if "\0" in text:
        raise FormError("a NUL byte")

    if ".." in text.split("/"):
        raise FormError("a parent segment")


def folded(path: str) -> str:
    """A path's one spelling: its refusals first, then dot segments gone, repeated separators folded, no leading or trailing slash; the empty path for one of dots and slashes alone.

    Raises:
        FormError: a NUL byte or a `..` segment, said by the kind alone.
    """

    refused_spelling(path)
    bare = posixpath.normpath(path).strip("/")

    return "" if bare == "." else bare


def canonical(location: str) -> str:
    """The one spelling of a location, for every comparison and every request: the refusals first, then dot segments gone, repeated separators folded, no trailing slash.

    A hub location is re-spelled by the grammar from that folded form, a disk path resolved against
    the process's folder.

    Raises:
        FormError: a NUL byte or a `..` segment in the location, or a hub location the grammar cannot read, each said by the kind alone.
    """

    if not location.startswith(HUB_PREFIX):
        refused_spelling(location)
        return str(Path(location).resolve())

    place = located(HUB_PREFIX + folded(location[len(HUB_PREFIX) :]))

    return spelled(place, place.path_in_repo)


def canonical_at(location: str, where: str | None) -> str:
    """The location's canonical form for a door, a form the canonical refuses said by the position `where`.

    Raises:
        FormError: the canonical form's refusal, by position and kind.
    """

    try:
        return canonical(location)
    except FormError as error:
        refuse(FormError(worded(str(error), where)))


def canonical_rule(rule: str) -> str:
    """A skip rule in canonical form, through the same refusals: a prefix rule's folder folded as a location is with its closing slash kept, a component rule's one name folded, a suffix rule as typed.

    Raises:
        FormError: a NUL byte or a `..` segment, or a component rule naming nothing, said by the kind alone.
    """

    if rule.startswith(f"{WILDCARD}/"):
        component = folded(rule[2:-1])
        if not component:
            raise FormError("an empty component")

        return f"{WILDCARD}/{component}/"

    if rule.startswith(WILDCARD):
        refused_spelling(rule)
        return rule

    return f"{folded(rule)}/"


def canonical_subset(name: str) -> str:
    """A subset's name in canonical form, through the same refusals.

    Raises:
        FormError: a NUL byte or a `..` segment, or a name folding to nothing, said by the kind alone.
    """

    subset = folded(name)
    if not subset:
        raise FormError("an empty subset name")

    return subset


def repository_opener_of(companion: Companion | None) -> OpenerFromRepository | None:
    """The declaration's opener part when a repository hosts it, the one the companion doors list and read files from; None for no declaration, no opener part, or one hosted by the source's own records."""

    if companion is None:
        return None

    match companion.opener:
        case None | OpenerFromSiblings():
            return None

        case OpenerFromRepository():
            return companion.opener

        case _:
            assert_never(companion.opener)


def field_part_of(companion: Companion | None) -> FieldFromRepository | None:
    """The declaration's field part; None for no declaration or none declared."""

    return None if companion is None else companion.field


def kept_under(part: RepositoryHostedPart, root: str | None) -> str:
    """Where a process-wide cache keeps the part's listing or table, beside the commit: the admitted folder on disk in canonical form, so two spellings of one folder share a row and two folders of one spelling never do; the repository's name on github."""

    return part.repository if root is None else root


def companion_root_of(part: RepositoryHostedPart | None) -> str | None:
    """The part's folder on disk in canonical form; None for a part on its host, or no part.

    Raises:
        FormError: a NUL byte or a `..` segment in the folder, said by the kind alone.
    """

    if part is None or part.host != DISK_HOST:
        return None

    return canonical(part.repository)


def canonical_each[T, U](
    items: Sequence[T], kind: str, form: Callable[[T], U]
) -> list[U]:
    """Each item in its canonical form, in order.

    Raises:
        FormError: an item the form refuses, said by its position among its kind and the refusal's kind.
    """

    formed = []
    for position, item in enumerate(items, 1):
        try:
            formed.append(form(item))
        except FormError as error:
            refuse(FormError(f"{kind} {position} of {len(items)}: {error}"))

    return formed


def canonical_model(
    model: str | Mapping[str, str] | None, subsets: Sequence[str]
) -> str | Mapping[str, str] | None:
    """The declared model with each key in canonical form; a model for the whole set, or None, as given.

    Raises:
        FormError: a key the canonical form refuses, or one that is no declared subset while subsets are declared, said by its position among the keys and the kind.
    """

    if not isinstance(model, Mapping):
        return model

    named = {}
    for position, (name, declared) in enumerate(model.items(), 1):
        try:
            key = canonical_subset(name)
            if subsets and key not in subsets:
                raise FormError("not a declared subset")
        except FormError as error:
            refuse(FormError(f"declared model {position} of {len(model)}: {error}"))
        named[key] = declared

    return named


def spelled_once(path: str) -> bool:
    """Whether the path is its own one spelling: no NUL byte, no dot, parent or empty segment, no leading slash, so it leads nowhere but under the root."""

    try:
        return path != "" and folded(path) == path
    except ValueError:
        return False


def one_spelling(path: str) -> bool:
    """Whether the path is its own one spelling and every component is of the slug's class, so it goes on the wire as written."""

    return spelled_once(path) and all(
        COMPONENT_CLASS.fullmatch(part) for part in path.split("/")
    )


def fits(
    path: str, form: str, task: str | None = None, task_kind: str | None = None
) -> bool:
    """Whether the path is one the companion's form admits: its own one spelling, of the slug's class, in the form's shape, the values in place when given."""

    return one_spelling(path) and shaped(path, form, task, task_kind)


def companion_admits(companion: Companion, path: str) -> bool:
    """Whether the path is one the declaration's parts declare a read of: its own one spelling, and in one of the repository opener's prep forms' shapes or equal to the field part's table, which is a path and never a pattern."""

    opener = repository_opener_of(companion)
    if opener is not None and any(
        fits(path, form) for form in companion_forms(opener.prep)
    ):
        return True

    table = companion.field

    return table is not None and path == table.table and one_spelling(path)


def part_admits(part: RepositoryHostedPart, path: str) -> bool:
    """Whether the path is one the part declares a read of: an opener part's prep forms by their shape, a field part's table by equality, each its own one spelling."""

    match part:
        case OpenerFromRepository():
            return any(fits(path, form) for form in companion_forms(part.prep))

        case FieldFromRepository():
            return path == part.table and one_spelling(path)

        case _:
            assert_never(part)


def canonical_entry(companion: Companion | None, entry: SourceEntry) -> SourceEntry:
    """The entry with its path in canonical form, its kind and repository as stated: a primary entry's through canonical(); a companion entry's as declared, one spelling of the slug's class in one of the companion's forms, which is its canonical form.

    Raises:
        FormError: a primary path the canonical form refuses; a companion entry on a source without a companion, or a path outside the companion's form; each said by the kind alone.
    """

    if entry.repository == "primary":
        return entry.model_copy(update={"path": canonical(entry.path)})

    if companion is None:
        raise FormError(COMPANION_ENTRY_ALONE)

    if not companion_admits(companion, entry.path):
        raise FormError(OUTSIDE_COMPANION_FORM)

    return entry


def kinds_of(entries: Sequence[SourceEntry]) -> dict[str, EntryKind]:
    """Each primary entry's stated kind by its canonical path: the table a door reads a declared entry's kind from, one kind per path, and one entry per path in every repository.

    Raises:
        FormError: a path declared twice in one repository, said by the second entry's position among the entries and the kind.
    """

    kinds: dict[str, EntryKind] = {}
    seen: set[tuple[Repository, str]] = set()
    for position, entry in enumerate(entries, 1):
        if (entry.repository, entry.path) in seen:
            raise FormError(
                f"location {position} of {len(entries)}: {DECLARED_ALREADY}"
            )

        seen.add((entry.repository, entry.path))
        if entry.repository == "primary":
            kinds[entry.path] = entry.kind

    return kinds


def folder_of(entry: SourceEntry) -> str:
    """The folder a canonical disk entry's rules are read under, by its kind: a folder entry itself, a file's or a glob's own folder."""

    match entry:
        case FolderEntry():
            return entry.path
        case FileEntry() | GlobEntry():
            return str(Path(entry.path).parent)
        case _:
            assert_never(entry)


def common_root(entries: Sequence[SourceEntry]) -> str | None:
    """The one folder on disk the canonical primary disk entries share: each entry's folder by its kind, their common path; None for a source on the hub alone."""

    disk = [
        entry
        for entry in entries
        if entry.repository == "primary" and not entry.path.startswith(HUB_PREFIX)
    ]
    if not disk:
        return None

    return os.path.commonpath([folder_of(entry) for entry in disk])


def declaration_of(source: Source) -> Declaration:
    """The source's declared part, every entry, skip rule, subset and declared-model key in canonical form once, each primary entry's kind by its path, and the disk entries' common folder the root a path is read relative to.

    Raises:
        FormError: an entry, a rule, a subset, a model's key or the companion's folder the canonical form refuses, said by its position among its kind and the refusal's kind.
        FormError: a companion entry on a source without a companion or outside its forms, a path declared twice, or a model's key that is no declared subset while subsets are declared, said the same way.
        FormError: the field part's table in one of the opener prep's forms over one folder on disk, the two parts' folders resolved, said at the table by the contract's own words.
    """

    rules = canonical_each(source.skip_files, "skip rule", canonical_rule)
    subsets = canonical_each(source.subsets, "subset", canonical_subset)
    model = canonical_model(source.declared_model, subsets)
    opener = repository_opener_of(source.companion)
    field = field_part_of(source.companion)
    roots: dict[str, str | None] = {}
    for role, part in (("opener", opener), ("field", field)):
        try:
            roots[role] = companion_root_of(part)
        except FormError as error:
            refuse(FormError(f"companion {role} repository: {error}"))

    one_folder = roots["opener"] is not None and roots["opener"] == roots["field"]
    if (
        one_folder
        and opener is not None
        and field is not None
        and table_in_forms(opener, field)
    ):
        raise FormError(f"companion field table: {CompanionReason.TABLE_IN_FORM.value}")

    entries = canonical_each(
        source.entries,
        "location",
        lambda entry: canonical_entry(source.companion, entry),
    )

    return Declaration(
        tuple(subsets),
        dict(source.field_filters),
        tuple(rules),
        model,
        common_root(entries),
        tuple(entries),
        kinds_of(entries),
        source.companion,
        roots["opener"],
        roots["field"],
    )


def primary_locations(declaration: Declaration) -> tuple[str, ...]:
    """The canonical locations of the declaration's primary entries, in order: what the revision check reads and the planner pins."""

    return tuple(
        entry.path for entry in declaration.entries if entry.repository == "primary"
    )


def recorded(source: Source) -> Declared:
    """The source's declared part as funnel.json records it."""

    model = source.declared_model
    if isinstance(model, Mapping):
        model = dict(model)

    return Declared(
        subsets=list(source.subsets),
        field_filters=dict(source.field_filters),
        skip_files=list(source.skip_files),
        model=model,
        companion=source.companion,
    )


def declared_path(location: str, root: str | None) -> str | None:
    """The path a rule is read against, for a canonical location: a hub location's path in its repository, a disk path's every component under the root, the root itself as the empty path, the whole path under no root.

    None for a disk path outside the root, which nothing admits.
    """

    if location.startswith(HUB_PREFIX):
        return located(location).path_in_repo

    if root is None:
        return location

    relative = os.path.relpath(location, root)
    if relative == ".":
        return ""

    if relative == ".." or relative.startswith("../"):
        return None

    return relative


def skipped(path: str, rules: Sequence[str], is_file: bool) -> bool:
    """Whether a rule names the path: a prefix rule its opening, a component rule a folder of that name above a file or the folder itself, a suffix rule a file's ending; a file whose own name is the component is not named by a component rule."""

    parts = path.split("/")
    folders = parts[:-1] if is_file else parts
    for rule in rules:
        if rule.startswith(f"{WILDCARD}/"):
            if rule[2:-1] in folders:
                return True
        elif rule.startswith(WILDCARD):
            if is_file and path.endswith(rule[1:]):
                return True
        elif f"{path}/".startswith(rule):
            return True

    return False


def subset_of(path: str, names: Sequence[str]) -> str | None:
    """The first name among `names` the path is in: a component of the path, the opening of its file name before a dash or a dot, or, for a name of more than one component, the path's own opening; None for none."""

    parts = path.split("/")
    name = parts[-1]
    for candidate in names:
        if "/" in candidate:
            if path == candidate or path.startswith(f"{candidate}/"):
                return candidate
        elif candidate in parts[:-1] or name.startswith(
            (f"{candidate}-", f"{candidate}.")
        ):
            return candidate

    return None


def judged(declaration: Declaration, path: str, is_file: bool) -> bool:
    """The rules' answer for a declared path of a known kind: the root is always in; no skip rule names it; and a file is in a declared subset or none is declared."""

    if path == "":
        return True

    if skipped(path, declaration.skip_files, is_file):
        return False

    if not is_file or not declaration.subsets:
        return True

    return subset_of(path, declaration.subsets) is not None


def listed_on_disk(child: Path) -> Listed:
    """A child of a folder on disk as the listing carries it, by one stat: a regular file with its size, anything else at size 0."""

    found = found_at(child)
    if found is None or not S_ISREG(found.st_mode):
        return Listed(str(child), False, 0)

    return Listed(str(child), True, found.st_size)


def within(entry: SourceEntry, path: str) -> bool:
    """Whether a canonical path lies in the entry, by the entry's kind: a file's own path, a folder's path or one under it, a glob's folder with a name its pattern matches."""

    match entry:
        case FileEntry():
            return path == entry.path
        case FolderEntry():
            return path == entry.path or path.startswith(f"{entry.path}/")
        case GlobEntry():
            folder, _, pattern = entry.path.rpartition("/")
            above, _, name = path.rpartition("/")
            return above == folder and fnmatch.fnmatchcase(name, pattern)
        case _:
            assert_never(entry)


def scanned(root: Path, folder: Path, links: dict[str, bool]) -> None:
    """Every file under the folder into `links` by its path under the root in posix form, a link flagged and never entered, a folder entered.

    The module's own recursion over os.scandir: a failure of a scan or of an entry's probe raises,
    so the listing is whole or none.
    """

    with os.scandir(folder) as entries:
        for entry in entries:
            is_link = is_link_at(Path(entry.path))
            if not is_link and is_folder_at(Path(entry.path), follow_symlinks=False):
                scanned(root, Path(entry.path), links)
                continue

            links[Path(entry.path).relative_to(root).as_posix()] = is_link


# What value_at answers where a step of the dotted name is absent or leads through no mapping: the row lacks the field, which refusing_filter refuses by position, never a value a filter compares.
MISSING = object()


def value_at(row: Row, name: str) -> object:
    """The value under a dotted name, each step into a mapping; MISSING where a step is absent or is no mapping, a null the value the row wrote."""

    value: object = row
    for step in name.split(DOT):
        if not isinstance(value, dict) or step not in value:
            return MISSING

        value = value[step]

    return value


def passes(value: object, allowed: FieldFilter) -> bool:
    """Whether the value is one a filter admits: an int of the range, bool excluded, or one of the listed values of the same kind."""

    if isinstance(value, bool):
        return False

    if isinstance(allowed, IntRange):
        return isinstance(value, int) and allowed.min <= value <= allowed.max

    return any(type(value) is type(item) and value == item for item in allowed)


def entered(
    table: dict[str, str], key: str, value: str, number: int, where: str | None
) -> None:
    """The entry into the table under its key, once.

    Raises:
        RefusedError: the key is in the table already, by the entry's position.
    """

    if key in table:
        raise refusal(f"{TABLE}: {ENTRY} {number}: {DUPLICATE_KEY}", where=where)

    table[key] = value


def csv_rows(text: str, part: FieldFromRepository, where: str | None) -> dict[str, str]:
    """The CSV table's rows by key: the header names each column once and both of the prep's, every row is the header's width, and no key comes twice.

    Raises:
        RefusedError: a byte order mark, no CSV under the strict dialect, no row, a column named twice or one of the prep's lacking, a row of another width or a key given again, by the position given, the table's, the entry's and the kind.
    """

    if text.startswith("\ufeff"):
        raise refusal(f"{TABLE}: {BYTE_ORDER_MARK}", where=where)

    try:
        rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except csv.Error:
        refuse(refusal(f"{TABLE}: {MALFORMED_CSV}", where=where))

    if not rows:
        raise refusal(f"{TABLE}: {EMPTY_TABLE}", where=where)

    header = rows[0]
    if len(set(header)) != len(header):
        raise refusal(f"{TABLE}: {REPEATED_COLUMN}", where=where)

    if part.key not in header:
        raise refusal(f"{TABLE}: {NO_KEY_COLUMN}", where=where)

    if part.value not in header:
        raise refusal(f"{TABLE}: {NO_VALUE_COLUMN}", where=where)

    key_index = header.index(part.key)
    value_index = header.index(part.value)
    table: dict[str, str] = {}
    for number, row in enumerate(rows[1:], 1):
        if len(row) != len(header):
            raise refusal(f"{TABLE}: {ENTRY} {number}: {OTHER_WIDTH}", where=where)

        entered(table, row[key_index], row[value_index], number, where)

    return table


def cell(
    document: dict[object, object],
    column: str,
    number: int,
    absent: str,
    other: str,
    where: str | None,
) -> str:
    """The entry's text under the column.

    Raises:
        RefusedError: the entry lacks the column, or holds a value under it that is no text, by the entry's position and the kind given for each.
    """

    if column not in document:
        raise refusal(f"{TABLE}: {ENTRY} {number}: {absent}", where=where)

    value = document[column]
    if not isinstance(value, str):
        raise refusal(f"{TABLE}: {ENTRY} {number}: {other}", where=where)

    return value


def jsonl_rows(
    data: bytes, part: FieldFromRepository, where: str | None
) -> dict[str, str]:
    """The JSON Lines table's rows by key: each line one object through the house's line reader, the prep's two columns text in each, and no key twice.

    Raises:
        RefusedError: a line is no JSON to the reader, an entry is no object, lacks one of the prep's columns or holds one that is no text, or gives a key again, by the position given, the table's, the entry's and the kind.
    """

    table: dict[str, str] = {}
    for number, (_, line) in enumerate(lines_of(data), 1):
        try:
            document = loaded_json(line)
        except JsonLineError:
            refuse(refusal(f"{TABLE}: {ENTRY} {number}: {JSON_INVALID}", where=where))

        if not isinstance(document, dict):
            raise refusal(f"{TABLE}: {ENTRY} {number}: {NO_OBJECT}", where=where)

        key = cell(document, part.key, number, NO_KEY_COLUMN, KEY_NOT_TEXT, where)
        value = cell(
            document, part.value, number, NO_VALUE_COLUMN, VALUE_NOT_TEXT, where
        )
        entered(table, key, value, number, where)

    return table


def table_rows(
    data: bytes, part: FieldFromRepository, where: str | None
) -> dict[str, str]:
    """The table's rows by key under the prep's format, at least one.

    Raises:
        RefusedError: the bytes are no UTF-8 where the format reads text, the table is outside its format's contract, or it holds no entry, by the position given, the table's and the kind.
    """

    match part.format:
        case "csv":
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as error:
                refuse(refusal(f"{TABLE}: {category_of(error)}", where=where))

            table = csv_rows(text, part, where)
        case "jsonl":
            table = jsonl_rows(data, part, where)
        case _:
            assert_never(part.format)

    if not table:
        raise refusal(f"{TABLE}: {EMPTY_TABLE}", where=where)

    return table


@dataclass
class Boundary:
    """The one gate every read of a source's set passes.

    The declaration in canonical form, the position the survey is at, the tally of the
    candidates the readers leave out while listing, the record of every path admitted
    here with the kind it was admitted as, and, under a sibling companion, the index of the
    sibling texts gathered from the rows admitted here, which the pass merges across its workers.

    Built from the Source by of(), once per survey in the parent and once per worker, and handed
    to every reader: there is no boundary outside one, so no read happens under rules nobody
    made. The position is set for a block by positioned(), the previous one back on every exit,
    and read by every refusal the doors and the readers say. A path's kind is what the boundary
    holds it to be, a declared entry's stated kind or the kind the path was first admitted as
    here, never a name's guess and never a probe: a ticket's kind is read from that record, and
    a read of a path as the other kind is refused, never a second admission.
    """

    declaration: Declaration
    where: str | None = None
    tally: dict[str, int] = field(default_factory=dict)
    admitted_kinds: dict[str, bool] = field(default_factory=dict)
    siblings: Siblings = field(default_factory=Siblings)

    @classmethod
    def of(cls, source: Source) -> Boundary:
        """The boundary over the source's declared part, built once.

        Raises:
            FormError: the declaration refuses an entry, a rule, a subset, a model's key or the companion's folder, by position and kind.
        """

        return cls(declaration_of(source))

    @contextmanager
    def positioned(self, where: str) -> Generator[None]:
        """The position the survey is at for the block, the previous one back on every exit: what a refusal inside the block is said by, the planner's `location N of M`, a worker's `group i row j`, or a reader's finer `document N`."""

        previous = self.where
        self.where = where
        try:
            yield
        finally:
            self.where = previous

    def worded(self, kind: str) -> str:
        """What a reader's own refusal says at the position the survey is at: the position and the kind, the kind alone outside a survey; never a path, which is a stored value."""

        return worded(kind, self.where)

    def refusal(self, kind: str, like: type[BaseException] = OSError) -> RefusedError:
        """The refusal to raise at the position the survey is at, of the class the failure's own tells: MissingError for a FileNotFoundError, DeniedError for a PermissionError, else RefusedError."""

        return refusal(kind, like, self.where)

    def left_out(self, kind: str, count: int = 1) -> None:
        """Counts candidates a listing leaves out, under the kind, into the tally, so the planner's funnel accounts for them as exclusions; a zero enters no kind."""

        if count == 0:
            return

        self.tally[kind] = self.tally.get(kind, 0) + count

    def canonical_at(self, location: str) -> str:
        """The location's canonical form for a door, a form the canonical refuses said by the position the survey is at."""

        return canonical_at(location, self.where)

    def held_as(self, path: str) -> bool | None:
        """The kind the boundary holds a canonical path to be, a file under True: a declared entry's stated kind, a glob's folder, else the kind the path was first admitted as here; None for a path declared nowhere and never admitted."""

        kind = self.declaration.kinds.get(path)
        if kind is not None:
            return kind == "file"

        return self.admitted_kinds.get(path)

    def admits(self, location: str, is_file: bool) -> bool:
        """Whether the declaration admits the location as a file or as a folder: the one admission, for the planner's entries and every reader's, on disk and on the hub, the location taken in its canonical form and decided before any request for it.

        A file is in a declared subset or none is declared, and no skip rule names it; a folder is
        named by no skip rule. The kind the path is admitted as is recorded at its first admission
        and holds: a later ask as the other kind is refused, never a second admission.

        Raises:
            RefusedError: the path is held as the other kind, a declared folder or glob, or a path admitted as a folder, asked for as a file, or a file asked for as a folder, said by the position the survey is at and the kind.
        """

        canonical_location = self.canonical_at(location)
        held = self.held_as(canonical_location)
        if held is not None and held != is_file:
            raise self.refusal(FOLDER_OPENED if is_file else FILE_LISTED)

        path = declared_path(canonical_location, self.declaration.root)
        admitted = path is not None and judged(self.declaration, path, is_file)
        if admitted:
            self.admitted_kinds[canonical_location] = is_file

        return admitted

    def admits_entry(self, entry: SourceEntry) -> bool:
        """Whether the declaration admits one of its own entries for reading, by the entry's stated kind and repository.

        A primary file by the file rules, a primary folder or glob by the folder rules, a
        companion entry, a file by construction, by the companion's forms.
        """

        match entry:
            case FileEntry(repository="companion"):
                companion = self.companion
                admitted = companion is not None and companion_admits(
                    companion, entry.path
                )
                if admitted:
                    self.admitted_kinds[entry.path] = True

                return admitted
            case FileEntry():
                return self.admits(entry.path, is_file=True)
            case FolderEntry() | GlobEntry():
                return self.admits(entry.path, is_file=False)
            case _:
                assert_never(entry)

    def ticket_of(self, position: int, group: RowGroup) -> Ticket:
        """The ticket for a group the reader listed under the entry at the 1-based position.

        The entry's repository, the group's path as this boundary admitted it, a companion path
        as spelled and any other in canonical form, the kind it was admitted as, and the
        group's figures.

        Raises:
            OutsideDeclaredError: the group's path is none this boundary admitted, said by the position the survey is at and the kind, never the path.
        """

        entry = self.declaration.entries[position - 1]
        if entry.repository == "companion":
            path = group.location
        else:
            path = self.canonical_at(group.location)

        is_file = self.admitted_kinds.get(path)
        if is_file is None:
            raise OutsideDeclaredError(NEVER_ADMITTED, self.where)

        return Ticket(
            position,
            entry.repository,
            path,
            is_file,
            group.index,
            group.rows,
            group.bytes,
        )

    def admitted(self, ticket: Ticket, repository: Repository) -> RowGroup:
        """The ticket's row group, re-admitted here for a reader of the repository before that reader sees it.

        The entry at the ticket's position is of the ticket's repository, which is the reader's,
        the path lies in that entry, a companion entry's own path as spelled and any other in
        canonical form, the ticket's kind is one the entry can hold, a file under a file, a glob
        or a companion entry, either under a folder, the declaration admits the path as that kind
        by the same rules the doors read, which the kind then holds for every read of the path
        here, and the figures are counts.

        Args:
            ticket: the group as the plan handed it over.
            repository: the repository the reader taking the group reads, primary for the set's own readers; a companion's files have no reader yet, so a companion ticket is refused at a primary reader.

        Raises:
            OutsideDeclaredError: the ticket is outside the declaration or of another repository than the reader's, said by the entry's position and the kind, never the path.
        """

        entries = self.declaration.entries
        where = f"location {ticket.entry} of {len(entries)}"
        if not 1 <= ticket.entry <= len(entries):
            raise OutsideDeclaredError(OUTSIDE_DECLARED, where)

        entry = entries[ticket.entry - 1]
        if entry.repository != ticket.repository:
            raise OutsideDeclaredError(OUTSIDE_DECLARED, where)

        if ticket.repository != repository:
            raise OutsideDeclaredError(ANOTHER_REPOSITORY, where)

        if not ticket.regular and not isinstance(entry, FolderEntry):
            raise OutsideDeclaredError(OUTSIDE_DECLARED, where)

        with self.positioned(where):
            match entry:
                case FileEntry(repository="companion"):
                    path = ticket.path
                    admitted = path == entry.path and self.admits_entry(entry)
                case _:
                    try:
                        path = canonical(ticket.path)
                    except ValueError:
                        refuse(OutsideDeclaredError(OUTSIDE_DECLARED, where))
                    admitted = within(entry, path) and self.admits(path, ticket.regular)

        if not admitted or min(ticket.index, ticket.rows, ticket.bytes) < 0:
            raise OutsideDeclaredError(OUTSIDE_DECLARED, where)

        return RowGroup(path, ticket.index, ticket.rows, ticket.bytes)

    @property
    def companion(self) -> Companion | None:
        """The declared companion, its parts, None for a source without one."""

        return self.declaration.companion

    @property
    def repository_opener(self) -> OpenerFromRepository | None:
        """The opener part when a repository hosts it, None for none or for the sibling-hosted part."""

        return repository_opener_of(self.declaration.companion)

    @property
    def field_part(self) -> FieldFromRepository | None:
        """The field part, None for none declared."""

        return field_part_of(self.declaration.companion)

    def root_of(self, part: RepositoryHostedPart) -> str | None:
        """The part's folder on disk in canonical form, computed once at the declaration; None for a part on its host."""

        match part:
            case OpenerFromRepository():
                return self.declaration.opener_root

            case FieldFromRepository():
                return self.declaration.field_root

            case _:
                assert_never(part)

    @contextmanager
    def failures_worded(self) -> Generator[None]:
        """A failure of the system or the hub inside the block said by the position the survey is at and the failure's kind alone; a refusal from a door inside is already said so and passes whole."""

        try:
            yield
        except RefusedError:
            raise
        except OSError as error:
            refuse(self.refusal(failure_kind(error), type(error)))

    @contextmanager
    def gate(self, location: str, is_file: bool) -> Generator[str]:
        """The one gate a read of a location passes: the location in canonical form, admitted first with no request made, and a path the boundary holds as the other kind, a declared entry's stated kind or the kind of its first admission, refused.

        A failure of the system or the hub inside the block is said by the position the survey is
        at and the failure's kind alone.

        Yields:
            The canonical location.

        Raises:
            OutsideDeclaredError: the declaration leaves the location out.
            RefusedError: a folder, declared or admitted as one, opened as a file, a file listed as a folder, or the read failed; MissingError for nothing under the location, DeniedError for a refused token or right.
        """

        path = self.canonical_at(location)
        if not self.admits(path, is_file):
            raise OutsideDeclaredError(OUTSIDE_DECLARED, self.where)

        with self.failures_worded():
            yield path

    @contextmanager
    def opened(self, location: str) -> Generator[IO[bytes]]:
        """The file open for the block, by HTTP range over the hub, from its copy under the cache, or from disk, through the gate: what a reader that seeks, parquet's footer and row groups, reads through."""

        with self.gate(location, is_file=True) as path, hub.opened(path) as file:
            yield file

    def streamed[T](self, location: str, read: Callable[[IO[bytes]], T]) -> T:
        """The read's result over the whole file as a forward-only stream, through the gate: one GET on the hub, the whole pass tried again from its start under the policy, or one file on disk read once."""

        with self.gate(location, is_file=True) as path:
            if path.startswith(HUB_PREFIX):
                return with_retries(lambda: hub.streamed(path, read), path)

            with Path(path).open("rb") as file:
                return read(file)

    def size_of(self, location: str) -> int:
        """The file's size in bytes, through the gate: one ranged probe on the hub, or the copy's size under the cache, or a stat on disk."""

        with self.gate(location, is_file=True) as path:
            if not path.startswith(HUB_PREFIX):
                return Path(path).stat().st_size

            with hub.HubFile(path) as file:
                return file.size

    def entries_under(self, folder: str, recursive: bool = False) -> list[Listed]:
        """The entries under the folder in location order, the direct ones or with `recursive` the whole subtree, through the gate: one listing on the hub, one walk on disk.

        None for a folder with nothing under it, which on the hub is also how a missing folder
        answers.

        Raises:
            MissingError: the disk path is no folder.
            RefusedError: a declared file listed, or the hub refused or failed past the retries.
        """

        with self.gate(folder, is_file=False) as path:
            if path.startswith(HUB_PREFIX):
                return sorted(
                    (
                        Listed(entry.location, entry.regular, entry.size)
                        for entry in hub.hub_entries(path, recursive)
                    ),
                    key=lambda entry: entry.location,
                )

            root = Path(path)
            if not is_folder_at(root):
                raise FileNotFoundError(path)

            walked = root.rglob("*") if recursive else root.iterdir()

            return sorted(
                (listed_on_disk(child) for child in walked),
                key=lambda entry: entry.location,
            )

    def companion_admitted(
        self, part: RepositoryHostedPart, commit: str, path: str | None
    ) -> str | None:
        """The companion gate's decision by text, nothing touched: the part is one the declaration carries, the commit one row of its table, and the path, when given, one the part admits, the opener part by its prep's forms, the field part by its table.

        What a process-wide cache is asked behind: a cached listing or table answers a boundary
        only once that boundary admits the read itself, and a refusal here enters no cache.

        Returns:
            The part's folder on disk in canonical form, None for a part on its host.

        Raises:
            OutsideDeclaredError: the declaration carries no such part, the commit is no row of its table, or the path is none the part admits.
        """

        if part not in (self.repository_opener, self.field_part):
            raise OutsideDeclaredError(OUTSIDE_DECLARED, self.where)

        if commit not in {row.commit for row in part.revisions}:
            raise OutsideDeclaredError(OUTSIDE_DECLARED, self.where)

        if path is not None and not part_admits(part, path):
            raise OutsideDeclaredError(OUTSIDE_COMPANION_FORM, self.where)

        return self.root_of(part)

    @contextmanager
    def companion_gate(
        self, part: RepositoryHostedPart, commit: str, path: str | None
    ) -> Generator[str | None]:
        """The one gate a read of a companion part passes: companion_admitted's decision first, then the block, whose failure is said by the position the survey is at and the failure's kind alone.

        Yields:
            The part's folder on disk in canonical form, None for a part on its host.

        Raises:
            OutsideDeclaredError: the declaration carries no such part, the commit is no row of its table, or the path is none the part admits.
            RefusedError: the read failed; MissingError for nothing under the location, DeniedError for a refused right.
        """

        root = self.companion_admitted(part, commit, path)
        with self.failures_worded():
            yield root

    def companion_entries(self, part: OpenerFromRepository, commit: str) -> list[str]:
        """The paths of the opener part's files in its prep's forms' shapes at the revision, in plain ASCII order, each under the repository's root in posix form, through the companion gate.

        One scan of the revision's folder on disk, links not entered, or one read of the tree at
        the commit on the host; whole or refused, never a part.

        Raises:
            OutsideDeclaredError: the declaration names no companion, or the commit is no row of its table.
            RefusedError: the listing could not be made whole, as `companion listing: <kind>`: the folder is not there, a scan or a probe failed, the host refused or failed, or its answer is cut, no JSON, outside the tree's contract or past the cap.
            RefusedError: the revision's folder on disk is a symbolic link; a listed entry outside the slug's class or a symbolic link, by its position.
        """

        with self.companion_gate(part, commit, None) as root:
            forms = companion_forms(part.prep)
            try:
                if root is None:
                    tree = hub.github_tree(part.repository, commit)
                    links = {
                        entry.path: entry.mode == hub.LINK_MODE
                        for entry in tree.tree
                        if entry.type == hub.BLOB
                    }
                else:
                    folder = Path(root, commit)
                    if is_link_at(folder):
                        raise self.refusal(LINKED)

                    links = {}
                    scanned(folder, folder, links)
            except RefusedError:
                raise
            except OSError as error:
                refuse(self.refusal(f"{LISTING}: {failure_kind(error)}", type(error)))

            listed = sorted(
                path for path in links if any(shaped(path, form) for form in forms)
            )
            for position, path in enumerate(listed, 1):
                if not one_spelling(path):
                    raise self.refusal(f"companion entry {position}: {OUTSIDE_CLASS}")

                if links[path]:
                    raise self.refusal(f"companion entry {position}: {LINKED}")

            return listed

    def companion_bytes(
        self, part: RepositoryHostedPart, commit: str, path: str
    ) -> bytes:
        """The bytes of the part's file at the path under the revision, through the companion gate.

        One read from the revision's folder on disk, its real place checked to be the declared one
        first, or one GET of the raw host at the commit through the cache, verified against the
        tree's hash.

        Raises:
            OutsideDeclaredError: the declaration names no companion, the commit is no row of its table, or the path is none its forms admit.
            MissingError: nothing under the path, or no such file in the tree.
            RefusedError: the path is or passes a symbolic link on disk or is listed as one in the tree, the read failed, the host refused or failed past the retries, or the bytes differ from the listing.
        """

        with self.companion_gate(part, commit, path) as root:
            if root is None:
                tree = hub.github_tree(part.repository, commit)
                listed = {
                    entry.path: entry for entry in tree.tree if entry.type == hub.BLOB
                }
                if path not in listed:
                    raise self.refusal(UNLISTED, FileNotFoundError)

                if listed[path].mode == hub.LINK_MODE:
                    raise self.refusal(LINKED)

                return hub.github_file(part.repository, commit, path, listed[path].sha)

            file = Path(root, commit, path)
            if file.resolve() != file:
                raise self.refusal(LINKED)

            return file.read_bytes()

    def companion_table(self, part: FieldFromRepository, commit: str) -> dict[str, str]:
        """The field part's table at the revision as rows by key, read once per process through companion_bytes and kept: the table's bytes under the part's path, then the rows under its format.

        The kept rows answer behind this boundary's own admission of the read, so a table another
        declaration read serves no boundary whose table lacks the commit, and are kept under the
        admitted folder or the repository's name, kept_under's rule, so a folder of the same
        spelling under another working directory never serves them either.

        Raises:
            OutsideDeclaredError: the declaration carries no such part, the commit is no row of its table, or the table's path is none the part admits, as `companion table 1: <kind>`; never kept.
            RefusedError: the table could not be read, or is outside its contract, as `companion table 1: <kind>`; the same refusal again at every later call, so one attempt is made per process.
        """

        def at_the_table(error: RefusedError) -> RefusedError:
            return type(error)(f"{TABLE}: {error.kind}", error.where)

        try:
            root = self.companion_admitted(part, commit, part.table)
        except OutsideDeclaredError as error:
            refuse(at_the_table(error))

        key = (
            part.host,
            kept_under(part, root),
            commit,
            part.table,
            part.format,
            part.key,
            part.key_from,
            part.value,
        )
        known = TABLES.by_key.get(key)
        if known is None:
            try:
                try:
                    data = self.companion_bytes(part, commit, part.table)
                except RefusedError as error:
                    refuse(at_the_table(error))
                known = table_rows(data, part, self.where)
            except RefusedError as error:
                known = error
            TABLES.by_key[key] = known

        if isinstance(known, RefusedError):
            raise known

        return known

    def declared_field(self) -> FieldFromRepository:
        """The declaration's field part, for a read of its table.

        Raises:
            OutsideDeclaredError: the declaration names no companion, or one without a field part: a read outside the declared part.
        """

        part = self.field_part
        if part is None:
            raise OutsideDeclaredError(OUTSIDE_DECLARED, self.where)

        return part

    def companion_field(self, key: str, dated: RunDate | None) -> CompanionField:
        """The field under the key from the declared companion's table at the revision current for the run's date: the door run_field reads a run's own through.

        The table's text under the key, or None with the fact counted when the table has no row
        under it, the row's cell is blank, or no revision is current.

        Raises:
            OutsideDeclaredError: the declaration names no companion, or one without a field prep: a read outside the declared part.
            RefusedError: the table at the revision could not be read or is outside its contract, as `companion table 1: <kind>`.
        """

        part = self.declared_field()
        revision = revision_at(part, dated)
        if revision is None:
            return CompanionField(None)

        table = self.companion_table(part, revision.commit)
        text = table.get(key)

        return CompanionField(None if text is None or is_blank(text) else text)

    def run_field(self, run: Run) -> CompanionField:
        """The run's field through companion_field, under the run's field the declared prep's key_from names, the door the survey reads it through for the source's fielded rule.

        The run's task, one row for its reruns, or its source id, one row for the run alone.

        Raises:
            OutsideDeclaredError: the declaration names no companion, or one without a field prep: a read outside the declared part.
            RefusedError: the table at the revision could not be read or is outside its contract, as `companion table 1: <kind>`.
        """

        return self.companion_field(field_key(run, self.declared_field()), run.dated)

    def refusing_filter(self, row: Row) -> str | None:
        """The first declared field filter, in the declaration's order, whose values the row's are outside, None when every filter admits the row: every filtered field's presence first, then the matches.

        A row lacking a filtered field is refused by the position the survey is at whatever the
        other filters say, so a mismatch on one filter never hides a missing field behind it; a
        value outside its filter is a mismatch and the survey counts the row under the filter's
        name.

        Raises:
            RowShapeError: a filtered field is missing from the row, said by the position and the field's name.
        """

        filters = self.declaration.field_filters
        values = {name: value_at(row, name) for name in filters}
        for name, value in values.items():
            if value is MISSING:
                raise RowShapeError(self.worded(f"no field {name}"))

        for name, allowed in filters.items():
            if not passes(values[name], allowed):
                return name

        return None

    def columns_with_filters(self, columns: Sequence[str]) -> tuple[str, ...]:
        """The columns to read: the adapter's, then the opening step of each filtered field not among them."""

        heads = [name.split(DOT)[0] for name in self.declaration.field_filters]

        return tuple(dict.fromkeys([*columns, *heads]))

    def declared_model_for(self, location: str) -> str | None:
        """The model the declaration gives a run read from the location that names none: the one name; under declared subsets, the one map's name for the subset that admitted the location.

        Over the whole set, the map's name for the longest key the location's path is in.

        None where none is declared, the location has no declared path, or no key names it.

        Raises:
            FormError: two keys of one length both name the path, said by the position the survey is at.
        """

        declaration = self.declaration
        model = declaration.model
        if model is None or isinstance(model, str):
            return model

        path = declared_path(self.canonical_at(location), declaration.root)
        if path is None:
            return None

        if declaration.subsets:
            admitted = subset_of(path, declaration.subsets)
            return None if admitted is None else model.get(admitted)

        naming = [key for key in model if subset_of(path, (key,)) is not None]
        if not naming:
            return None

        longest = max(len(key) for key in naming)
        chosen = [key for key in naming if len(key) == longest]
        if len(chosen) > 1:
            raise FormError(
                self.worded("two declared subsets of one length name the row")
            )

        return model[chosen[0]]

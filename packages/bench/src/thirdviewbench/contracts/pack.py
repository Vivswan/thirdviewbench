"""The archive of one run, runs/<tier>/<run_id>/, as `pack run` writes it from the work folder: its folder under the runs root, the four files by name, run.yaml's record, and the rule turning a record into a table's row and back.

The upload's shapes sit here too: a file's path under the store, which is its path in the hub
repository, and the report of what a commit holds.

The work folder keeps the live run's per-file layout: the runner's plan.json, trajectories.json,
cells.jsonl, contexts/, generations/ and counts.json, the graders' folders under votes/, and
score.yaml once the score command wrote it. The archive holds four files and nothing else:
run.yaml, this module's record; score.yaml, the score command's record read under its contract and
written again by the tier writer, absent while the run is unscored; generations.parquet and
votes.parquet, one row per generation and per raw judge vote. The contexts and the renders never
leave the work folder.

No path enters an archived record. The hub's word: a persisted record is not an error line; the
as-typed rule protects what a refusal prints back to the operator, and a path written into an
archive record is the stored-value leak class whatever the archive's visibility; the same holds
for every record the pack steps export. So run.yaml carries the tier's kind, never its path,
which the work folder keeps.

The runs root mirrors the data folder's tiers: the archive sits at <tier>/<run_id> under it, the
tier folder named as data/ names the run's tier, root.py's one TierName, the run's folder as its
work folder is named. Every archive is bound for the one private hub dataset repository, which
takes every tier.

The two tables' columns are derived from the Generation and the Vote contracts by the rule
below, never listed by hand, so a field added to either record appears in its file with no change
here. Per field of the record, in the fields' order:

- a scalar field, str, int, float or bool, a Literal whose values share one of them, a union of
  such Literals sharing one, or an optional of any, is one column under the field's name, nullable
  when optional: reply, calls, model_version, mode;
- a field holding one record whose fields are all scalar by the line above is flattened to one
  column per nested field under <field>.<nested>, each nullable when the field or the nested field
  is optional: sampling.temperature, usage.input_tokens, rule.name; an optional record whose
  fields are all optional too stays whole under the next line, so a row tells a missing record
  from one whose fields are all None;
- every other field, a list, a mapping, a union of records, or a record holding a record, is one
  string column under the field's name holding the field's JSON as the record serializes it, the
  key order kept, so a mapping whose order carries meaning, a choice's probabilities in the offered
  order, reads back as written; null when the field is None: positions, code, nudge, failure,
  asked, answer, offered.
"""

import re
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath
from types import NoneType, UnionType
from typing import Annotated, Literal, TypeAliasType, Union, get_args, get_origin

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    Strict,
    create_model,
)
from pydantic_core import to_json

from thirdviewbench.contracts.location import annotated, split_annotated
from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    Reason,
    RuleError,
    Text,
    is_model,
    listed,
)
from thirdviewbench.contracts.root import (
    SOURCE_NAME,
    TIER_NAMES,
    Count,
    TierName,
    Timestamp,
)
from thirdviewbench.contracts.run import Generation, ModelCounts, RunPlan, Trajectories
from thirdviewbench.contracts.score import ScoreFile
from thirdviewbench.contracts.sessions import Sha256
from thirdviewbench.contracts.store import SOURCES_FOLDER
from thirdviewbench.contracts.votes import Vote
from thirdviewbench.readers.json_text import json_value

# A run's id: its work folder's name as typed, work/runs/<run_id>, and its archive's folder under the tier's. A folder name of at most 64 characters, root.py's grammar, so a line may carry one and never a text.
RUN_ID = re.compile(rf"^{SOURCE_NAME}$")

# The archive's files by name; ARCHIVE below declares each with how it is written and read back, and a packed folder holds those and no other entry.
RUN_FILE = "run.yaml"
SCORE_FILE = "score.yaml"
GENERATIONS_TABLE = "generations.parquet"
VOTES_TABLE = "votes.parquet"

# How an archive file is written and read back: a record as the tier writer's YAML, or a table of records.
FileKind = Literal["record", "table"]

# An archive file's name: lowercase letters and a yaml or parquet suffix, so a line may carry one.
ARCHIVE_NAME = r"[a-z]+\.(?:yaml|parquet)"
ArchiveName = Annotated[str, Field(pattern=rf"^{ARCHIVE_NAME}$"), TEXT_RULE]

# The store's two folders, which the hub dataset repository mirrors under the same names: the tier trees at data/<tier>, the run archives at runs/<tier>/<run_id>.
StoreFolder = Literal["data", "runs"]
STORE_FOLDERS: tuple[StoreFolder, ...] = get_args(StoreFolder)
DATA_FOLDER: StoreFolder = "data"
RUNS_FOLDER: StoreFolder = "runs"

# One step of a path under the store: letters, digits, '.', '_' and '-', a period first only before a name character, so neither . nor .. is a step.
STORE_SEGMENT = r"\.?[A-Za-z0-9_-][A-Za-z0-9._-]*"

# A file's path under the store, which is its path in the repository: what the transfer sends it as and the report names
# it by, a store folder, a tier and one step or more, so no local path enters a record; a printed line names a source's
# file by its place, never by this path.
STORE_PATH = (
    rf"(?:{'|'.join(STORE_FOLDERS)})/(?:{'|'.join(TIER_NAMES)})(?:/{STORE_SEGMENT})+"
)
StorePath = Annotated[str, Field(pattern=rf"^{STORE_PATH}$"), TEXT_RULE]


# A file's place, what every line of the pack names it by, and the one form a line may carry: a run archive's file and a
# tier-level file by their paths under the store (a file named as the sources folder itself among them, so every listed
# file's refusal carries a place), a file directly under the sources folder by its path too (no source's name in it), and
# a source's file by the tier's sources folder, the source's position among the tier's sources and the file's path within
# the source folder; no path under a source folder is of the grammar, so no line carries a source's name. The grammar
# looks ahead past the sources folder's name, which pydantic's regex engine cannot, so the place is read through a
# validator over Python's own engine.
TIERS = "|".join(TIER_NAMES)
STORE_PLACE = (
    rf"(?:{RUNS_FOLDER}/(?:{TIERS})(?:/{STORE_SEGMENT})+"
    rf"|{DATA_FOLDER}/(?:{TIERS})/(?!{SOURCES_FOLDER}/){STORE_SEGMENT}(?:/{STORE_SEGMENT})*"
    rf"|{DATA_FOLDER}/(?:{TIERS})/{SOURCES_FOLDER}/{STORE_SEGMENT}"
    rf"|{DATA_FOLDER}/(?:{TIERS})/{SOURCES_FOLDER}: source [1-9][0-9]* of [1-9][0-9]*: "
    rf"{STORE_SEGMENT}(?:/{STORE_SEGMENT})*)"
)
PLACE_FORM = re.compile(rf"^{STORE_PLACE}$")


class PackReason(Reason):
    """Every reason a pack record is refused for by a rule of its contract beyond its fields' shapes, each one fixed sentence."""

    NOT_A_PLACE = "is no place of the store"


listed(PackReason)


def placed_form(value: str) -> str:
    """The place as given, once it reads under the place grammar; refused by kind otherwise, the value in no line."""

    if PLACE_FORM.fullmatch(value) is None:
        raise RuleError((), PackReason.NOT_A_PLACE)

    return value


StorePlace = Annotated[str, AfterValidator(placed_form), TEXT_RULE]

# A commit's id as the hub spells one, forty hex digits, so a line may carry it as a figure.
COMMIT_OID = r"[0-9a-f]{40}"
CommitOid = Annotated[str, Field(pattern=rf"^{COMMIT_OID}$"), TEXT_RULE]

# The types a column stores, by name, so the contract names no writer's library.
Scalar = Literal["string", "int64", "float64", "bool"]

# What each Python scalar a field may hold is stored as, bool before int, which it subclasses.
SCALARS: tuple[tuple[type, Scalar], ...] = (
    (bool, "bool"),
    (int, "int64"),
    (float, "float64"),
    (str, "string"),
)

# A column's name: a field's name, or a flattened record's nested field under its field's with a dot, each spelled as the contract spells it, so a line may carry one.
COLUMN_NAME = r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?"
ColumnName = Annotated[str, Field(pattern=rf"^{COLUMN_NAME}$"), TEXT_RULE]


# The run's plan as run.yaml holds it: every field of the runner's plan but tier, the folder's path as typed, in the runner's order, so a field added to the plan reaches the archive with no change here.
ArchivedPlan = create_model(
    "ArchivedPlan",
    __base__=Contract,
    __module__=__name__,
    __config__=ConfigDict(extra="forbid"),
    __doc__="The run's plan without the tier's path: the tier file's hash, the seed, the rule, the axes, the models on their groups, the sampling, the code pin and the calls, as plan.json holds them.",
    **{
        name: (field.annotation, field)
        for name, field in RunPlan.model_fields.items()
        if name != "tier"
    },
)


class RunFile(Contract):
    """run.yaml: the tier's kind, the plan the run ran under without the tier's path, what it selected, and what it did per model, the work folder's plan.json, trajectories.json and the models of its counts.json otherwise as they are."""

    model_config = ConfigDict(extra="forbid")

    tier: TierName = Field(
        description="The tier's kind, the tier folder's own name: public, private or personal."
    )
    plan: ArchivedPlan = Field(
        description="plan.json without its tier: the tier file's hash, the seed, the rule, the axes, the models on their groups, the sampling, the code pin and the calls."
    )
    trajectories: Trajectories = Field(
        description="trajectories.json: each trajectory selected, with its session and the haystack sessions stacked before it."
    )
    models: Annotated[list[ModelCounts], Strict(), Field(min_length=1)] = Field(
        description="counts.json's models: per model, what the run generated, skipped and failed, and what the API counted."
    )


class Column(Contract):
    """One column of a table derived from a record: where its value sits in the record, and how the column stores it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: ColumnName = Field(
        description="The field's name, or <field>.<nested> for a flattened record's field."
    )
    path: tuple[Text, ...] = Field(
        description="The field names from the record down to the value: one for a field's own column, two for a flattened record's."
    )
    kind: Scalar = Field(description="What the column stores.")
    optional: bool = Field(
        description="Whether the field itself may be None: for a flattened record's column, the record field."
    )
    nullable: bool = Field(
        description="Whether a cell may be null: the field optional, or a flattened record's nested field optional."
    )
    as_json: bool = Field(
        description="Whether the cell is the field's canonical JSON rather than its scalar."
    )


class ArchiveFile(Contract):
    """One file of the archive, as the writer writes it and the check reads it back: a record file, the tier writer's emission of one record, or a table of records, by name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: ArchiveName = Field(description="The file's name under the archive folder.")
    kind: FileKind = Field(description="How the file is written and read back.")
    model: type[BaseModel] = Field(
        description="The record's contract for a record file, the row's for a table."
    )


# The archive, one declaration the writer and the check both iterate: a file added here is written, read back and reported by construction. score.yaml is written only while the work folder holds a score.
ARCHIVE: tuple[ArchiveFile, ...] = (
    ArchiveFile(name=RUN_FILE, kind="record", model=RunFile),
    ArchiveFile(name=SCORE_FILE, kind="record", model=ScoreFile),
    ArchiveFile(name=GENERATIONS_TABLE, kind="table", model=Generation),
    ArchiveFile(name=VOTES_TABLE, kind="table", model=Vote),
)
ARCHIVE_FILES = tuple(file.name for file in ARCHIVE)


class UploadedFile(Contract):
    """One file the upload sent: its path under the store, which is its path in the repository, its byte count and its sha256, as the read-back holds it."""

    model_config = ConfigDict(extra="forbid")

    path: StorePath = Field(
        description="The file's path under the store and in the repository alike: data/<tier>/... or runs/<tier>/<run_id>/..."
    )
    size: Count = Field(description="The byte count of the file.")
    sha256: Sha256 = Field(description="The sha256 of the file's bytes.")


class UploadedTier(Contract):
    """One tier of the upload: its name and the files sent under it."""

    model_config = ConfigDict(extra="forbid")

    tier: TierName = Field(
        description="The tier's kind, the tier folder's own name: public, private or personal."
    )
    files: Annotated[list[UploadedFile], Strict(), Field(min_length=1)] = Field(
        description="The files sent under the tier in the plan's order: the tier tree's by path, then its run archives'."
    )


class UploadReport(Contract):
    """work/upload.report.json, beside the store: the repository every tier went to, each tier's files by path, size and sha256, the hub commit that holds them, and when; no token and no local path, by the fields' types."""

    model_config = ConfigDict(extra="forbid")

    repository: Text = Field(
        description="The hub dataset repository's id as --repo gave it."
    )
    tiers: Annotated[list[UploadedTier], Strict(), Field(min_length=1)] = Field(
        description="The tiers sent, in the contract's order."
    )
    commit: CommitOid = Field(
        description="The hub commit holding the files, as the hub answered."
    )
    uploaded_at: Timestamp = Field(
        description="When the commit was made, by this machine's clock, in UTC to the second."
    )


def archive_folder(tier: TierName, run_id: str) -> PurePosixPath:
    """The archive's folder under the runs root, <tier>/<run_id>: the tier folder named as data/ names the run's tier, the run's folder by its id."""

    return PurePosixPath(tier, run_id)


def unwrapped(annotation: object) -> tuple[object, bool]:
    """A field's annotation with Annotated, a NewType, a type alias and None taken off, and whether None was among it: an optional's column is nullable. A union of several members stays one, None taken out of it, so the members alone are classified."""

    optional = False
    while True:
        if isinstance(annotation, TypeAliasType):
            annotation = annotation.__value__
            continue

        supertype = getattr(annotation, "__supertype__", None)
        if supertype is not None:
            annotation = supertype
            continue

        base, metadata = split_annotated(annotation)
        if metadata:
            annotation = base
            continue

        if get_origin(annotation) not in (Union, UnionType):
            return annotation, optional

        members = [member for member in get_args(annotation) if member is not NoneType]
        optional = optional or len(members) < len(get_args(annotation))
        if len(members) != 1:
            return Union[tuple(members)], optional  # noqa: UP007 - a union built at run time from the members, not an annotation

        annotation = members[0]


def scalar_of(annotation: object) -> Scalar | None:
    """How a bare annotation stores as one scalar column, None when it is no scalar: a Python scalar type, a Literal whose values share one, or a union of Literals whose values share one, so the wire format never depends on how a Literal is spelled."""

    origin = get_origin(annotation)
    if origin is Literal:
        return shared(scalar_of(type(value)) for value in get_args(annotation))

    if origin in (Union, UnionType):
        members = get_args(annotation)
        if all(get_origin(member) is Literal for member in members):
            return shared(scalar_of(member) for member in members)

        return None

    if not isinstance(annotation, type):
        return None

    for python, scalar in SCALARS:
        if issubclass(annotation, python):
            return scalar

    return None


def shared(kinds: Iterable[Scalar | None]) -> Scalar | None:
    """The one scalar every kind among `kinds` is, None when they differ or the one kind is no scalar."""

    found = set(kinds)
    if len(found) != 1:
        return None

    return found.pop()


def flattened(annotation: object, optional: bool) -> type[BaseModel] | None:
    """The record a field holds that is flattened into one column per field, None for any other annotation.

    The record's fields are all scalar and, where the field is optional, not all optional
    themselves, so a row tells a missing record from one whose fields are all None.
    """

    if not is_model(annotation) or issubclass(annotation, RootModel):
        return None

    fields = [unwrapped(annotated(field)) for field in annotation.model_fields.values()]
    if not all(scalar_of(base) is not None for base, _ in fields):
        return None

    if optional and all(nullable for _, nullable in fields):
        return None

    return annotation


def nested_columns(name: str, record: type[BaseModel], optional: bool) -> list[Column]:
    """The columns of a flattened record field, one per nested field under <name>.<nested>."""

    columns = []
    for nested, field in record.model_fields.items():
        base, inner_optional = unwrapped(annotated(field))
        kind = scalar_of(base)
        if kind is None:
            raise TypeError("a flattened record's fields are all scalar")

        columns.append(
            Column(
                name=f"{name}.{nested}",
                path=(name, nested),
                kind=kind,
                optional=optional,
                nullable=optional or inner_optional,
                as_json=False,
            )
        )

    return columns


def columns_of(model: type[BaseModel]) -> list[Column]:
    """The table's columns derived from a record's fields, in the fields' order, by the module's rule."""

    columns: list[Column] = []
    for name, field in model.model_fields.items():
        base, optional = unwrapped(annotated(field))
        scalar = scalar_of(base)
        if scalar is not None:
            columns.append(
                Column(
                    name=name,
                    path=(name,),
                    kind=scalar,
                    optional=optional,
                    nullable=optional,
                    as_json=False,
                )
            )
            continue

        record = flattened(base, optional)
        if record is not None:
            columns.extend(nested_columns(name, record, optional))
            continue

        columns.append(
            Column(
                name=name,
                path=(name,),
                kind="string",
                optional=optional,
                nullable=optional,
                as_json=True,
            )
        )

    return columns


def value_at(document: object, path: tuple[str, ...]) -> object:
    """The value under `path` in a record's JSON form, None where a record on the way is None."""

    node = document
    for part in path:
        if not isinstance(node, dict):
            return None

        node = node.get(part)

    return node


def row_of(record: BaseModel, columns: list[Column]) -> dict[str, object]:
    """One table row over a record: per column, the scalar as the record's JSON form holds it, or the field's JSON as pydantic serializes it, key order kept, None where the field or its record is None."""

    document = record.model_dump(mode="json")
    row: dict[str, object] = {}
    for column in columns:
        value = value_at(document, column.path)
        if value is not None and column.as_json:
            value = to_json(value).decode("utf-8")
        row[column.name] = value

    return row


def document_of(row: Mapping[str, object], columns: list[Column]) -> dict[str, object]:
    """A record's JSON form back from one row, the inverse of row_of: a JSON cell read through the bounded loader, a flattened record gathered, and an optional one None when every one of its cells is.

    Raises:
        JSONTextError: a JSON cell past the loader's bounds, by its kind.
        json.JSONDecodeError: a JSON cell that is no JSON, json's own refusal.
    """

    document: dict[str, object] = {}
    for column in columns:
        cell = row[column.name]
        value = json_value(cell) if column.as_json and isinstance(cell, str) else cell
        if len(column.path) == 1:
            document[column.path[0]] = value
            continue

        field, nested = column.path
        inner = document.setdefault(field, {})
        if isinstance(inner, dict):
            inner[nested] = value

    for column in columns:
        if len(column.path) != 2 or not column.optional:
            continue

        inner = document.get(column.path[0])
        if isinstance(inner, dict) and all(value is None for value in inner.values()):
            document[column.path[0]] = None

    return document

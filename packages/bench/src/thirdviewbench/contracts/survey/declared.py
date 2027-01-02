"""The declared part of the dataset a run read, as the registry declares it for the source: the subsets, the field filters, the files skipped, the declared model and the companion."""

from typing import Annotated, Literal

from pydantic import (
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    Strict,
    field_validator,
    model_serializer,
    model_validator,
)

from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    Reason,
    RuleError,
    Text,
    listed,
)
from thirdviewbench.contracts.root import ModelName, NonEmpty, absent_when_none
from thirdviewbench.contracts.survey.companion import Companion

# A registry's name, as every record names the registry its source came from: public for the package's own, a --sources-dir registry's own name otherwise.
REGISTRY_NAME = r"[a-z][a-z0-9-]{0,31}"


# A skip_files entry, one of three closed forms told apart by its text: a path prefix (data/files/), a path component anywhere in the path (*/files/), or a file-name suffix (*.workspace.tar.gz).
SKIP_RULE = r"\*/[^/*]+/|\*[^/*]+|[^*]+"


# The characters that make a path a pattern over one folder's files: a glob entry's last component holds one, a file or a folder entry none, so an entry's kind and its spelling agree.
GLOB_CHARACTERS = frozenset("*?[")


# Where a declared entry is read from: primary, the set's own repository or folder, under the subsets and the skip rules; companion, the companion's repository, under its prep's forms.
Repository = Literal["primary", "companion"]


# What a declared entry is, stated by the registry and never found by a probe: a file is opened, a folder is listed, a glob lists its folder and keeps the files its last component matches.
EntryKind = Literal["file", "folder", "glob"]


RegistryName = Annotated[str, Field(pattern=rf"^{REGISTRY_NAME}$"), TEXT_RULE]


SkipRule = Annotated[str, Field(pattern=rf"^(?:{SKIP_RULE})$"), TEXT_RULE]


# An int a declaration writes as one: strict, so a bool or a numeral in quotes is refused at declaration time, never read as 1.
StrictInt = Annotated[int, Strict()]


# The values a field filter admits: a closed list of strings or ints, or a closed range of an int field.
AllowedValues = Annotated[list[Text | StrictInt], Field(min_length=1)]


class IntRange(Contract):
    """A field filter over an int field: the values from min to max, both admitted."""

    model_config = ConfigDict(extra="forbid")

    min: StrictInt = Field(description="The least value admitted.")
    max: StrictInt = Field(description="The greatest value admitted.")

    @model_validator(mode="after")
    def ordered(self) -> IntRange:
        """The range holds a value."""

        if self.min > self.max:
            raise ValueError("min exceeds max")

        return self


FieldFilter = AllowedValues | IntRange


class EntryReason(Reason):
    """Every reason a declared entry is refused for by a rule of its contract, each one fixed sentence."""

    PATTERN_IN_A_NAME = "names a file or a folder with a pattern character in its path"
    PATTERN_ABOVE_THE_NAME = (
        "is a glob with a pattern character above its last component"
    )
    NO_PATTERN = "is a glob whose last component holds no pattern character"


listed(EntryReason)


def named_plainly(path: str) -> str:
    """The path of a file or a folder entry checked: no pattern character anywhere, so the entry is never read as a glob.

    Raises:
        RuleError: a pattern character in the path.
    """

    if not GLOB_CHARACTERS.isdisjoint(path):
        raise RuleError((), EntryReason.PATTERN_IN_A_NAME)

    return path


def patterned_last(path: str) -> str:
    """The path of a glob entry checked: its last component holds a pattern character and no component above it does, so one listing of the folder above answers it.

    Raises:
        RuleError: a pattern character above the last component, or none in it.
    """

    folder, _, name = path.rpartition("/")
    if not GLOB_CHARACTERS.isdisjoint(folder):
        raise RuleError((), EntryReason.PATTERN_ABOVE_THE_NAME)

    if GLOB_CHARACTERS.isdisjoint(name):
        raise RuleError((), EntryReason.NO_PATTERN)

    return path


class FileEntry(Contract):
    """One declared file of a set: opened and read whole, never listed."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["file"] = Field(
        default="file", description="The entry's kind: a file, opened, never listed."
    )
    repository: Repository = Field(
        default="primary",
        description="The repository the entry is read from: primary, the set's own, under the subsets and the skip rules; companion, the companion's, under its prep's forms.",
    )
    path: NonEmpty = Field(
        description="The file's location: hf://datasets/<owner>/<name>@<commit>/<path>, or a path on disk; in the companion repository, the path under its root."
    )

    @field_validator("path")
    @classmethod
    def no_pattern(cls, path: str) -> str:
        """The path under named_plainly's rule."""

        return named_plainly(path)


class FolderEntry(Contract):
    """One declared folder of a set: listed, its files and folders read as the reader cuts them, never opened itself."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["folder"] = Field(
        default="folder",
        description="The entry's kind: a folder, listed, never opened.",
    )
    repository: Literal["primary"] = Field(
        default="primary",
        description="The repository the entry is read from: primary alone, the set's own, under the subsets and the skip rules; a companion is read file by file through its prep's forms, so a companion entry is a file.",
    )
    path: NonEmpty = Field(
        description="The folder's location: hf://datasets/<owner>/<name>@<commit>/<path>, the repository's root with no path, or a folder on disk."
    )

    @field_validator("path")
    @classmethod
    def no_pattern(cls, path: str) -> str:
        """The path under named_plainly's rule."""

        return named_plainly(path)


class GlobEntry(Contract):
    """One declared pattern over the files of one folder: the folder above is listed once, and the files its last component matches are read."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["glob"] = Field(
        default="glob",
        description="The entry's kind: a pattern, its folder listed once and the matching files read.",
    )
    repository: Literal["primary"] = Field(
        default="primary",
        description="The repository the entry is read from: primary alone, the set's own, under the subsets and the skip rules; a companion is read file by file through its prep's forms, so a companion entry is a file.",
    )
    path: NonEmpty = Field(
        description="The folder's location with the pattern as its last component, hf://datasets/<owner>/<name>@<commit>/<folder>/<pattern> or a path on disk; a pattern character sits in the last component alone."
    )

    @field_validator("path")
    @classmethod
    def pattern_last(cls, path: str) -> str:
        """The path under patterned_last's rule."""

        return patterned_last(path)


# A declared entry of a source, closed over its kind: the registry states which each entry is, so admission never asks a listing; a companion entry is a file by construction, the one kind a companion's forms name.
SourceEntry = Annotated[
    FileEntry | FolderEntry | GlobEntry, Field(discriminator="kind")
]


# The model the card declares for a source whose records name none: one name for the whole source, or a name per subset where the card differs by subset.
DeclaredModel = ModelName | dict[NonEmpty, ModelName]


class Declared(Contract):
    """The declared part of the dataset the run read, as the registry declares it for the source and the reader applied it before any adapter parsed: the provenance of what was read."""

    model_config = ConfigDict(extra="forbid")

    subsets: list[NonEmpty] = Field(
        description="The hub configs or splits read, by name: a file whose path holds the name as a component, or whose name opens with it before a dash or a dot; empty for the whole set."
    )
    field_filters: dict[NonEmpty, FieldFilter] = Field(
        description="Per field, a dotted name reaching into a nested mapping, the values a record must hold to become a row: a closed list, or a closed int range; empty for every record."
    )
    skip_files: list[SkipRule] = Field(
        description="The files never fetched, each entry a path prefix, a path component written */name/, or a file-name suffix written *suffix; empty for none."
    )
    model: DeclaredModel | None = Field(
        description=(
            "The session model the card declares, given to a run whose record names none and never to one "
            "that does: one name, or a name per subset; None where the card declares none. Declared, never "
            "recorded: the tier reads it as the card's claim."
        )
    )
    companion: Companion | None = Field(
        default=None,
        description="The companion declaration, its opener part and its field part, as the registry declares it; None, and absent when written, for a source without one.",
    )

    @model_serializer(mode="wrap")
    def written(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """The record as written, the companion key left out when there is none, so a record from before the field reads and writes the same bytes."""

        return absent_when_none(handler(self), "companion")

"""The second upstream the survey reads for a run's opening human turn: the repository, its dated table of revisions, the prep that rebuilds the turn, and the per-run field read from a table beside it."""

import posixpath
import re
import string
from datetime import datetime
from typing import Annotated, Literal, Self, assert_never

from pydantic import (
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from thirdviewbench.contracts.refusal import (
    Contract,
    Reason,
    RuleError,
    listed,
)
from thirdviewbench.contracts.root import (
    NonEmpty,
    SourceId,
    Timestamp,
    absent_when_none,
    instant_key,
)
from thirdviewbench.contracts.survey.hub import Commit
from thirdviewbench.contracts.survey.run import Run, RunDate

# Where a repository-hosted part's files are: GitHub's raw host and tree API at a commit, or a folder on disk, the test route and an offline copy's. The sibling-hosted opener part names the source's own records with its own word.
CompanionHost = Literal["github", "disk"]


# The formats a companion's table is written in: CSV under a header row, read by the standard library's reader, or JSON Lines, one object per line, read by the house's loader.
TableFormat = Literal["csv", "jsonl"]


# The run's field a companion table's key column is matched against: the run's task, one row for the reruns of a task, or its source id, one row per run.
FieldKey = Literal["task", "source_id"]


# The form of the body a sibling record's opener field holds: a request body, a mapping with a messages or an input list; or session rows, a Claude Code session log's rows as a list of mappings.
BodyForm = Literal["request_body", "session_rows"]


# The placeholders of a companion's path form, each one whole component: the run's task slug, once, and its task kind, at most once. An id form renders from the file's position in the listing alone.
TASK_PLACEHOLDER = "{task}"


KIND_PLACEHOLDER = "{task_kind}"


POSITION = "position"


# A form's wildcard component: any one name, as the template prep's folder form lists every file directly under the task folder.
WILDCARD = "*"


class CompanionReason(Reason):
    """Every reason a companion declaration is refused for by a rule of its contract, each one fixed sentence."""

    TASK_COMPONENT = "names the task slug in no component or in two"
    KIND_COMPONENT = "names the task kind in two components"
    OTHER_PLACEHOLDER = "names a placeholder other than the task slug and the task kind"
    ID_FORM_ALONE = "has an id form without the substring it replaces, or the substring without an id form"
    ID_FORM_GRAMMAR = "has an id form that is not fixed text around one position, bare or zero-padded to a width"
    NO_REVISION = "has no revision row"
    DATELESS_ROW = "has a dateless row after the first"
    ROWS_OUT_OF_ORDER = "has a row earlier than the one before it"
    TEMPLATE_PLACEHOLDER = "has a template path holding a placeholder"
    TABLE_PLACEHOLDER = "has a table path holding a placeholder"
    TABLE_IN_FORM = "has a table path in one of the prep's forms"
    NEITHER_PART = "has neither an opener part nor a field part"
    REPOSITORY_SPELLING = "has a repository not in its one spelling"
    GITHUB_NAME = "has a github repository outside owner/name"


listed(CompanionReason)


# The format spec an id form may carry beside the empty one: a zero-padded decimal width such as 03d, under which every integer keeps all its digits, so no two positions render alike.
PADDED_WIDTH = re.compile(r"0[1-9]\d*d")

# A repository on github as its host names one: owner/name, one slash, the owner alphanumerics with inner hyphens, the name alphanumerics, dots, hyphens and underscores and neither dot segment.
# Every request to the host is built from it, so no other text reaches a URL.
GITHUB_REPOSITORY = re.compile(
    r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?/(?!\.\.?$)[A-Za-z0-9._-]+"
)


def id_form_fits(form: str) -> bool:
    """Whether the form is fixed text around one position, bare or zero-padded to a width: the grammar under which every integer renders to its own id by construction.

    A conversion, an alignment, a fill, a sign, grouping, a precision, another name, a nested,
    numbered or positional field, an index or an attribute on the position, a second field or
    none is outside it.
    """

    try:
        parsed = list(string.Formatter().parse(form))
    except ValueError:
        return False

    fields = [
        (name, spec, conversion)
        for _, name, spec, conversion in parsed
        if name is not None
    ]
    if len(fields) != 1:
        return False

    name, spec, conversion = fields[0]
    if name != POSITION or conversion is not None:
        return False

    return spec == "" or PADDED_WIDTH.fullmatch(spec) is not None


def one_task_component(path: str) -> str:
    """The path form checked: exactly one component is the task slug's placeholder, at most one the task kind's, and no other holds a brace, so the listing is one pattern and no component misses every file.

    Raises:
        RuleError: no component is the slug's placeholder or two are, two are the kind's, or another component holds a brace.
    """

    # A field's own validator: pydantic puts the field in the place, so the rule adds no part of its own.
    components = path.split("/")
    if components.count(TASK_PLACEHOLDER) != 1:
        raise RuleError((), CompanionReason.TASK_COMPONENT)

    if components.count(KIND_PLACEHOLDER) > 1:
        raise RuleError((), CompanionReason.KIND_COMPONENT)

    placeholders = (TASK_PLACEHOLDER, KIND_PLACEHOLDER)
    others = [part for part in components if part not in placeholders]
    if any("{" in part or "}" in part for part in others):
        raise RuleError((), CompanionReason.OTHER_PLACEHOLDER)

    return path


def whole_path(path: str, reason: CompanionReason) -> str:
    """The path checked to be one whole path, no component holding a brace: the template's and the table's rule, each refused for its own reason.

    Raises:
        RuleError: a component holds a brace.
    """

    if "{" in path or "}" in path:
        raise RuleError((), reason)

    return path


def shaped(
    path: str, form: str, task: str | None = None, task_kind: str | None = None
) -> bool:
    """Whether the path has the form's shape component by component: a fixed name itself alone, the wildcard any one component, a placeholder any one component or, given its value, that value alone.

    A fixed name matches by exact equality, so a `*`, a `?` or a bracket inside one spells that
    character and never a pattern: the wildcard is the whole component and nothing less.
    """

    parts = path.split("/")
    pattern = form.split("/")
    if len(parts) != len(pattern):
        return False

    values = {TASK_PLACEHOLDER: task, KIND_PLACEHOLDER: task_kind}
    for part, piece in zip(parts, pattern, strict=True):
        if piece in values:
            if values[piece] is not None and part != values[piece]:
                return False
            continue

        if piece == WILDCARD:
            continue

        if part != piece:
            return False

    return True


class FilePrep(Contract):
    """The prep of a companion whose instruction is one file per run, found by the run's own path.

    How the benchmark prepared the file before the agent saw it, declared so the survey rebuilds the
    opening human turn by a fixed rule: the leading comment stripped, a substring swapped for the
    file's id. A harness's own notice after the instruction is no part of it.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["file"] = Field(description="The prep's kind: one file per run.")
    path: NonEmpty = Field(
        description=(
            "The path form of a run's file: components joined by slashes, one of them {task}, the run's task slug, "
            "at most one {task_kind}, its task kind, any other a name or a * wildcard. The files matching it in plain "
            "ASCII order are the listing the position counts over; a run's own path is checked against it with its "
            "values in place."
        )
    )
    strip_leading_comment: bool = Field(
        description="True when the file opens with an HTML comment, the benchmark's canary, that the agent never saw: it is cut through its close and the line breaks after it."
    )
    replaced: NonEmpty | None = Field(
        description="The substring every occurrence of which the benchmark swapped for the file's id; None when nothing is swapped."
    )
    id_form: NonEmpty | None = Field(
        description="The id's form over the file's 1-based position among the listed paths in plain ASCII order: fixed text around one {position}, bare or zero-padded to a width as {position:03d}; None exactly when nothing is swapped."
    )

    @field_validator("path")
    @classmethod
    def path_names_the_task_once(cls, path: str) -> str:
        """The path form under one_task_component's rule."""

        return one_task_component(path)

    @model_validator(mode="after")
    def id_form_with_its_substring(self) -> FilePrep:
        """The substring and the id form come together or not at all, and the form is of the grammar under which every position renders to its own id.

        Raises:
            RuleError: one without the other, or a form outside the grammar, which could render one id for two positions or fail at run.
        """

        if (self.replaced is None) != (self.id_form is None):
            raise RuleError(("id_form",), CompanionReason.ID_FORM_ALONE)

        if self.id_form is not None and not id_form_fits(self.id_form):
            raise RuleError(("id_form",), CompanionReason.ID_FORM_GRAMMAR)

        return self


class TemplatePrep(Contract):
    """The prep of a companion whose instruction is one template filled from the run's record and from a task folder's files: the template's path, the folder's path form and the file names the fill rule reads under it.

    The fill rule itself is the source's opener, code of the adapter recorded by the adapter's
    version, never upstream code executed; the declaration records what it reads.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["template"] = Field(
        description="The prep's kind: one template for every run."
    )
    template: NonEmpty = Field(
        description="The template file's path in the repository, components joined by slashes, no placeholder among them."
    )
    folder: NonEmpty = Field(
        description="The path form of a run's task folder: components joined by slashes, one of them {task}, the run's task slug, at most one {task_kind}, its task kind."
    )
    reads: list[NonEmpty] = Field(
        min_length=1,
        description="The file names under the folder the fill rule reads or probes, so the declaration says what the opener depends on.",
    )

    @field_validator("template")
    @classmethod
    def template_holds_no_placeholder(cls, path: str) -> str:
        """The template's path is a fixed path, under whole_path's rule."""

        return whole_path(path, CompanionReason.TEMPLATE_PLACEHOLDER)

    @field_validator("folder")
    @classmethod
    def folder_names_the_task_once(cls, path: str) -> str:
        """The folder form under one_task_component's rule."""

        return one_task_component(path)


def companion_forms(prep: FilePrep | TemplatePrep) -> tuple[str, ...]:
    """The path forms an opener prep reads: the file prep's one form; the template prep's template and every file directly under a task folder."""

    if isinstance(prep, FilePrep):
        return (prep.path,)

    return (prep.template, f"{prep.folder}/{WILDCARD}")


class CompanionRevision(Contract):
    """One row of a part's dated table: the commit the files are listed and read at, and the instant from which it is the revision current for a run."""

    model_config = ConfigDict(extra="forbid")

    since: Timestamp | None = Field(
        description="The instant the row took effect, RFC 3339's date-time as the sessions stamp is held; None on the first row alone, the revision from before any date, which a run of no date takes when the table has that one row."
    )
    commit: Commit = Field(
        description="The commit the files are listed and read at under this row."
    )


class RepositoryPart(Contract):
    """What a part hosted by a repository carries: where the repository is, its name, and its dated table of revisions, the row current for a run the one the part reads at.

    A part's files are read at the run's revision, not as the agent saw them: a file edited after
    the runs is a known distance of the declaration, never a problem of a run. The row current for
    a run is the last whose instant is not after the run's date, revision_at's rule.
    """

    model_config = ConfigDict(extra="forbid")

    host: CompanionHost = Field(
        description="Where the repository is: github for its raw host and tree API, disk for a folder holding one subfolder per revision commit."
    )
    repository: NonEmpty = Field(
        description="owner/name on the host, or the folder on disk."
    )
    revisions: list[CompanionRevision] = Field(
        description="The dated table, one row per commit that changed what the part reads, in order of effect: the first row dateless or dated, every later row dated and not earlier than the one before; of two rows at one instant the later wins."
    )

    @model_validator(mode="after")
    def repository_in_form(self) -> Self:
        """The repository in the one form its host reads, so two spellings of one name are never both declared and no other text reaches a request.

        On github owner/name under GITHUB_REPOSITORY's grammar; on disk the folder in its one
        spelling, no dot segment, no doubled or trailing separator and no second leading slash,
        which the path grammar keeps apart and the machine folds. The fold keeps a lone dot and a
        leading parent segment as they are, so the segments are read one by one as well.

        Raises:
            RuleError: a github repository outside owner/name, or a folder spelled otherwise, at the repository.
        """

        match self.host:
            case "github":
                if GITHUB_REPOSITORY.fullmatch(self.repository) is None:
                    raise RuleError(("repository",), CompanionReason.GITHUB_NAME)

            case "disk":
                spelled = posixpath.normpath(self.repository)
                if (
                    spelled != self.repository
                    or self.repository.startswith("//")
                    or any(part in (".", "..") for part in self.repository.split("/"))
                ):
                    raise RuleError(
                        ("repository",), CompanionReason.REPOSITORY_SPELLING
                    )

            case _:
                assert_never(self.host)

        return self

    @model_validator(mode="after")
    def rows_in_order(self) -> Self:
        """At least one row, a date on every row after the first, and no row earlier than the one before as instants compare, the fraction whole, so the run's row is the last one not after its date; each date is held to the stamp's own type.

        Raises:
            RuleError: no row, a dateless row after the first, or a row earlier than the one before it, by the row's position.
        """

        if not self.revisions:
            raise RuleError(("revisions",), CompanionReason.NO_REVISION)

        previous: tuple[datetime, str] | None = None
        for index, row in enumerate(self.revisions):
            if row.since is None and index > 0:
                raise RuleError(("revisions", index), CompanionReason.DATELESS_ROW)

            if row.since is None:
                continue

            at = instant_key(row.since)
            if previous is not None and at < previous:
                raise RuleError(("revisions", index), CompanionReason.ROWS_OUT_OF_ORDER)

            previous = at

        return self


class OpenerFromRepository(RepositoryPart):
    """The opener part hosted by a repository: the opening human turn rebuilt from the repository's files at the run's revision by the opener prep's rule, one file per run or one template filled from the run's record."""

    prep: Annotated[FilePrep | TemplatePrep, Field(discriminator="kind")] = Field(
        description="How the instruction was prepared before the agent saw it: one file per run, or one template filled from the run's record."
    )


class OpenerFromSiblings(Contract):
    """The opener part hosted by the source's own records: the first user message the run's siblings carry, the records of its key whose body holds one, at the source's pinned revision.

    No repository, no revision table, no prep: the revision is the source's own and the text is
    the records'. The body is of one declared form: a request body, the mapping a provider API was
    called with, read by the house's request readers; or session rows, the rows of a Claude Code
    session log as the record holds them, read by the house's reader of that log. Two bounds make
    the text the agents' own and not a guess: every sibling of one key carries one byte-identical
    first message, or the key's waiting runs stand without an opener under a problem naming the
    count of distinct texts; a key with no sibling leaves its runs without an opener under a
    counted fact; neither is served from another key.
    """

    model_config = ConfigDict(extra="forbid")

    host: Literal["sibling"] = Field(
        description="The part's host word: the source's own records stand where a repository would."
    )
    key_fields: tuple[NonEmpty, ...] = Field(
        min_length=1,
        description="The record fields whose values key a run to its siblings, each a dotted name reaching into a nested mapping, in order: the runs of one key share one opener. A record lacking one is refused by the field's position.",
    )
    opener_field: NonEmpty = Field(
        description=(
            "The record field, a dotted name, holding the body itself, never a path to it, whose first user message "
            "is the opener. A record without the field, with a null, or with no user turn in the body is no sibling "
            "and awaits its key's text."
        )
    )
    body_form: BodyForm = Field(
        description=(
            "The body's form under the opener field: request_body, a mapping or the JSON text of one, with a "
            "messages list, the chat completions form, or an input list, the Responses form, each read by the "
            "house's request reader of it; session_rows, a list of mappings, a Claude Code session log's rows, read "
            "by the house's reader of that log. A body of the other form is refused by position and kind."
        )
    )


# The opener part, hosted by a repository or by the source's own records, told apart by the host word.
OpenerPart = Annotated[
    OpenerFromRepository | OpenerFromSiblings, Field(discriminator="host")
]


class FieldFromRepository(RepositoryPart):
    """The field part hosted by a repository: one table in it, read at the run's revision through the boundary, whose row under the run's own key gives the field's text.

    The table is one declared file, read once per revision; beside an opener part over the same
    repository its path is outside the opener prep's forms, so it shifts no id and is never an
    opening turn. A run whose key the table lacks receives None with the fact counted; a table
    that cannot be read, lacks a column or gives a key twice is refused by the table's position
    and the kind. What the text means is the adapter's own table over it.
    """

    table: NonEmpty = Field(
        description="The table's path in the repository, components joined by slashes, no placeholder among them."
    )
    format: TableFormat = Field(
        description="How the table is written: csv, a header row naming the columns, or jsonl, one object per line."
    )
    key: NonEmpty = Field(
        description="The column matched by exact text against the run's field key_from names, each key once in the table."
    )
    key_from: FieldKey = Field(
        description="The run's field the key column is matched against: task, the run's task, which its reruns share, so one row serves them all; source_id, the run's own id in the source, so one row serves one run."
    )
    value: NonEmpty = Field(
        description="The column whose text under the run's key is the run's field."
    )

    @field_validator("table")
    @classmethod
    def table_holds_no_placeholder(cls, path: str) -> str:
        """The table's path is a fixed path, under whole_path's rule."""

        return whole_path(path, CompanionReason.TABLE_PLACEHOLDER)


# The two parts hosted by a repository, the ones a repository door takes: the base they share is no part of its own.
RepositoryHostedPart = OpenerFromRepository | FieldFromRepository


def repository_spelling(part: RepositoryPart) -> str:
    """The repository's spelling for a comparison between parts: as declared, its one spelling by construction; on github the case folded, since the host reads the names without it.

    A folder on disk is compared as spelled, never resolved: the doors, which stand on the
    machine, compare the folders themselves.
    """

    return part.repository.casefold() if part.host == "github" else part.repository


def same_repository(one: RepositoryPart, other: RepositoryPart) -> bool:
    """Whether two parts name one repository by their spellings: one host and one spelling under repository_spelling's rule."""

    return one.host == other.host and repository_spelling(one) == repository_spelling(
        other
    )


def table_in_forms(opener: OpenerFromRepository, field: FieldFromRepository) -> bool:
    """Whether the field part's table has the shape of one of the opener prep's forms: over one repository such a table is a file of the opener's listing, so it shifts an id and reads as an instruction."""

    return any(shaped(field.table, form) for form in companion_forms(opener.prep))


class Companion(Contract):
    """A source's one companion declaration, beside its trajectories and recorded in the funnel: the opener part and the field part it carries, one of them at least, each hosted on its own.

    The opener part rebuilds the run's opening human turn, from a repository's files or from the
    run's siblings; the field part reads a per-run field from a repository's table. Two parts
    hosted by repositories may name one repository or two, each read at its own table's row for
    the run, revision_at's rule.
    """

    model_config = ConfigDict(extra="forbid")

    opener: OpenerPart | None = Field(
        default=None,
        description="The opener part, hosted by a repository (github or disk) or by the source's own records (sibling); None, and absent when written, for a declaration carrying the field part alone, under a source whose opening turn is logged.",
    )
    field: FieldFromRepository | None = Field(
        default=None,
        description="The field part, hosted by a repository; None, and absent when written, for a declaration without one.",
    )

    @model_serializer(mode="wrap")
    def written(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """The record as written, the opener and the field keys left out where there is none: a declaration names what it carries and nothing else."""

        dumped = handler(self)
        for key in ("opener", "field"):
            dumped = absent_when_none(dumped, key)

        return dumped

    @model_validator(mode="after")
    def a_part_at_least(self) -> Companion:
        """A declaration carries an opener part, a field part or both: one with neither declares nothing to read.

        Raises:
            RuleError: neither part, at the opener's slot.
        """

        if self.opener is None and self.field is None:
            raise RuleError(("opener",), CompanionReason.NEITHER_PART)

        return self

    @model_validator(mode="after")
    def table_outside_the_forms(self) -> Companion:
        """Over one repository the field part's table is no file of the opener's listing: its path has the shape of none of the opener prep's forms, so it shifts no id and is never an opening turn.

        The repositories are compared by their spellings, repository_spelling's rule; two
        spellings of one folder on disk that only the machine can tell apart are the doors'
        to refuse, declaration_of's rule over the folders resolved.

        Raises:
            RuleError: the table's path fits one of the opener prep's forms over one host and repository, at the table.
        """

        opener = self.opener
        field = self.field
        if not isinstance(opener, OpenerFromRepository) or field is None:
            return self

        if same_repository(opener, field) and table_in_forms(opener, field):
            raise RuleError(("field", "table"), CompanionReason.TABLE_IN_FORM)

        return self


def revision_at(
    part: RepositoryPart, dated: RunDate | None
) -> CompanionRevision | None:
    """The row of the part's table current for a run, the one the part reads at.

    The last row whose instant is not after the run's date, the instants compared as parsed; for
    a run of no date the one dateless row alone. None when no row is current: every row later
    than the date, or the table dated under a run of no date.
    """

    rows = part.revisions
    if dated is None:
        if len(rows) == 1 and rows[0].since is None:
            return rows[0]

        return None

    at = instant_key(dated.at)
    current: CompanionRevision | None = None
    for row in rows:
        if row.since is not None and instant_key(row.since) > at:
            break

        current = row

    return current


def field_key(run: Run, part: FieldFromRepository) -> str:
    """The run's value the field part's key column is matched against, the field key_from names: the run's task or its source id."""

    match part.key_from:
        case "task":
            return run.task

        case "source_id":
            return run.source_id

        case _:
            assert_never(part.key_from)


class SiblingOpener(Contract):
    """Where a run's opening human turn was rebuilt from under a sibling-hosted opener part: the key fields the run was matched to its siblings by, by name, and the sibling record's own id."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["sibling"] = Field(
        description="The companion kind the turn was rebuilt by."
    )
    key_fields: tuple[NonEmpty, ...] = Field(
        min_length=1,
        description="The declared key fields' names in order, never their values.",
    )
    source_id: SourceId = Field(
        description="The sibling record's id in the source under the id's one rule, the first of the run's key in the survey's order, a figure."
    )


# What a run's opening human turn was rebuilt from: the companion repository's commit under the file and the template preps, or the sibling record under the sibling form.
RebuiltFrom = Commit | SiblingOpener

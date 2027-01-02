"""A companion, read for a run's opening human turn, of one of three kinds: the file prep, the template prep and the sibling form.

The two preps rebuild the turn from the companion repository's files at the revision current on
the run's date; the sibling form rebuilds it from the source's own records, the first user message
the run's siblings carry.

Three seams. The two repository kinds read in the worker, one run at a time, through the
boundary's companion doors: the file prep reads one file per run by the run's own path, strips
the leading comment and swaps a substring for the file's id; the template prep reads the template
and a task folder's files at the revision and hands them, with the run's row, to the source's
opener, the fill rule as the adapter's own code, a refusal it raises the run's problem by kind.
The sibling kind reads in two steps of one pass: as the worker reads its rows it gathers each
record's key and first user message into its boundary's index and hands back waiting any run
whose record carries none; once every row is read the parent merges the workers' indexes in the
plan's order and hands the whole back, so a waiting run opens with its key's one text, its
provenance the key fields' names and the first sibling's id; a key whose texts differ leaves the
run without an opener under a problem naming their count, and a key no sibling carries leaves it
under a counted fact, neither served from another key. No row is read twice and nothing of the
index outlives the pass.

The join reads the source's declaration, the run and its row alone, so another source with a
companion declares it and writes no reader of its own. A repository kind's turn is rebuilt from
the run's revision by the prep, not the bytes the agent saw: a file edited after the runs is a
known distance of the declaration, recorded on its data page, never a problem of a run. A
companion carrying the field prep alone rebuilds nothing: its table is the source's fielded rule's
to read through the boundary, under a source whose opening turn is logged or the record's.

A run already opening with a recorded human turn keeps it and gets no rebuilt one. A run a
repository kind cannot serve carries a counted problem by its kind, a status or the house's word
for the system's, never a path, a slug or a date, and keeps the messages its adapter read: no path
or no date recorded, a path outside the form or unlisted, no row current on the date, or a
listing, a file or the prep that the boundary refused or saw fail.

The source declares where its opening human turn comes from, one of three places: the log, the
turn as recorded; the companion, built here; the record, built by the adapter from the record's
own field as the first turn. with_companion holds every run to the declared place, and refuses
a companion declared against it, by the row's position and the kind. It runs outside the row's
try in read_group: a fault it raises, a declaration against the place, a key field a record lacks
or an opener field of another shape among them, stops the survey as the declaration's own and
never stands as an unread run.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import assert_never

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.survey.companion import (
    TASK_PLACEHOLDER,
    Companion,
    FilePrep,
    OpenerFromRepository,
    OpenerFromSiblings,
    RebuiltFrom,
    SiblingOpener,
    TemplatePrep,
    companion_forms,
    revision_at,
)
from thirdviewbench.contracts.survey.run import Message, OpenerPlace, Run, RunDate
from thirdviewbench.data.survey.sources.companion_sibling import (
    NO_KEY_FIELD,
    NO_SIBLING,
    OPENERS_DIFFER,
    SIBLING,
    absent_key_field,
    key_of,
    opener_text,
)
from thirdviewbench.data.survey.sources.declared import (
    Boundary,
    RefusedError,
    fits,
    kept_under,
    refusal,
)
from thirdviewbench.data.survey.sources.holds import dict_hold
from thirdviewbench.data.survey.sources.records import (
    Row,
    Siblings,
    Source,
    Waiting,
    category_of,
)

type Index = dict[str, "Entry"]

# The opening and the close of the comment the file prep strips, an HTML comment at the file's start.
COMMENT_OPEN = "<!--"
COMMENT_CLOSE = "-->"

# The problems a run carries: no path recorded, a path outside the form with the run's slug and kind in place, a path the listing lacks, no row of the
# table current for it, and a listing, a file or the prep that cannot be read, the last before the failure's kind.
NO_PATH = "companion path unrecorded"
OUTSIDE_FORM = "companion path outside the form"
UNLISTED = "companion file unlisted"
UNDATED = "companion revision undated"
BEFORE_FIRST = "companion revision before the first row"
UNREAD = "companion unread"

# The problem and the refusals of the prompt itself: a prepared text that is blank is no turn.
EMPTY_PROMPT = "companion prompt is empty"

# The role, the kind and the provenance word of the rebuilt turn.
USER = "user"
HUMAN = "human"
REBUILT = "rebuilt"
RECORDED = "recorded"

# The refusals of the opener's place, by the row's position and the kind: a companion against the declared place; a rebuilt human turn under log; one the companion did not build under companion; one past the first turn under record.
PLACE_AGAINST_COMPANION = "a companion declaration against the opener's place"
NO_COMPANION_OPENING = "a rebuilt opening turn without a declared companion"
ADAPTER_OPENING = "a rebuilt opening turn the companion did not build"
RECORD_OPENING_MISPLACED = "a rebuilt human turn outside the record's opening position"

# The refusal of a template prep on a source that declares no opener: the fill rule is the source's, so the declaration is broken.
NO_OPENER = "a template prep on a source without an opener"


class CompanionError(ValueError):
    """What is outside the opener's contract, said by positions and kinds alone.

    A companion against the declared place, two paths one slug, two positions one id, a template
    prep without an opener, a blank prepared text, a rebuilt human turn the place does not admit,
    a key field a record lacks.
    """


@dataclass(frozen=True)
class Entry:
    """One file of the listing: its path in the repository and its 1-based position among the listed paths in plain ASCII order, which the id form counts."""

    path: str
    position: int


@dataclass(frozen=True)
class Problem:
    """A run the companion cannot serve, by the problem's kind: its own type, so an instruction's text is never mistaken for one."""

    kind: str


@dataclass
class Listings:
    """The process's listings, one per companion declaration and revision, built at the first run that needs it and kept: the index by path, or the refusal every run of the process then carries."""

    by_key: dict[tuple[str, str, str, tuple[str, ...]], Index | RefusedError] = field(
        default_factory=dict
    )


LISTINGS = Listings()
dict_hold("companion listings", LISTINGS.by_key)


@dataclass(frozen=True)
class Files:
    """The companion's files at one revision, as the opener reads them: a file's text through the boundary's companion door, and whether a path is listed."""

    boundary: Boundary
    part: OpenerFromRepository
    commit: str
    index: Index

    def text(self, path: str) -> str:
        """The file's text, decoded as UTF-8.

        Raises:
            RefusedError: the file is unlisted, unread or no UTF-8, by its kind.
        """

        if path not in self.index:
            raise refusal(UNLISTED, FileNotFoundError)

        data = self.boundary.companion_bytes(self.part, self.commit, path)
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as error:
            refuse(refusal(category_of(error)))

    def has(self, path: str) -> bool:
        """Whether the path is among the listed files."""

        return path in self.index


def slug_of(path: str, form: str) -> str:
    """The component of the path under the form's task placeholder."""

    return path.split("/")[form.split("/").index(TASK_PLACEHOLDER)]


def indexed(paths: Iterable[str], prep: FilePrep | TemplatePrep, source: str) -> Index:
    """The listed files by path, each with its position in plain ASCII order of the listed paths.

    Raises:
        CompanionError: under the file prep, two paths share a slug, the contract's own guard, named by their positions and never by the slug.
    """

    index: Index = {}
    seen: dict[str, int] = {}
    for position, path in enumerate(sorted(paths), 1):
        if isinstance(prep, FilePrep):
            slug = slug_of(path, prep.path)
            if slug in seen:
                raise CompanionError(
                    f"{source}: companion listing: entries {seen[slug]} and {position} share a slug"
                )

            seen[slug] = position
        index[path] = Entry(path, position)

    return index


def distinct_ids(index: Index, prep: FilePrep | TemplatePrep, source: str) -> None:
    """The second net under the id form's grammar: every listed position renders to its own id.

    Raises:
        CompanionError: two positions render alike, named by their numbers and never by the id or a path.
    """

    if not isinstance(prep, FilePrep) or prep.replaced is None or prep.id_form is None:
        return

    rendered: dict[str, int] = {}
    for entry in sorted(index.values(), key=lambda entry: entry.position):
        identifier = prep.id_form.format(position=entry.position)
        if identifier in rendered:
            raise CompanionError(
                f"{source}: companion.opener.prep.id_form: renders one id for positions {rendered[identifier]} and {entry.position}"
            )

        rendered[identifier] = entry.position


def repository_opener(boundary: Boundary) -> OpenerFromRepository:
    """The boundary's opener part hosted by a repository, for a read the opener's place already admitted.

    Raises:
        CompanionError: the boundary declares none, or the sibling-hosted part, the declaration's own fault against the place.
    """

    part = boundary.repository_opener
    if part is None:
        raise CompanionError(PLACE_AGAINST_COMPANION)

    return part


def sibling_declared(source: Source) -> OpenerFromSiblings:
    """The source's opener part hosted by its own records, for the opening of a run that waited for the pass's index.

    Raises:
        CompanionError: the source declares another opener part or none, the declaration's own fault against the place.
    """

    opener = rebuilt_by(source.companion)
    match opener:
        case OpenerFromSiblings():
            return opener

        case None | FilePrep() | TemplatePrep():
            raise CompanionError(f"{source.name}: {PLACE_AGAINST_COMPANION}")

        case _:
            assert_never(opener)


def rebuilt_by(
    companion: Companion | None,
) -> FilePrep | TemplatePrep | OpenerFromSiblings | None:
    """What the declaration rebuilds the opening human turn by, which the opener's place is held to: a repository-hosted opener part's prep, the sibling-hosted part itself; None for no declaration or one carrying the field part alone."""

    if companion is None:
        return None

    match companion.opener:
        case None:
            return None

        case OpenerFromRepository():
            return companion.opener.prep

        case OpenerFromSiblings():
            return companion.opener

        case _:
            assert_never(companion.opener)


def listing(
    boundary: Boundary, part: OpenerFromRepository, commit: str, source: str
) -> Index:
    """The opener part's files at the revision by path, in its prep's forms, built at this process's first call and kept under the part's key: the admitted folder or the repository's name, the commit and the prep's forms.

    The paths are the ones the boundary lists, the revision's folder on disk or the tree at the
    commit on the host. The kept listing answers behind the boundary's own admission of the
    read, so a listing another declaration made serves no boundary whose table lacks the commit,
    and is kept under the admitted folder in canonical form, declared.kept_under's rule, so a
    folder of the same spelling under another working directory never shares it.

    Raises:
        OutsideDeclaredError: the declaration carries no such part, or the commit is no row of its table; never kept.
        RefusedError: the listing could not be read; the same refusal again at every later call, so one attempt is made per process.
        CompanionError: two listed paths share a slug, or two positions render one id.
    """

    root = boundary.companion_admitted(part, commit, None)
    key = (part.host, kept_under(part, root), commit, companion_forms(part.prep))
    known = LISTINGS.by_key.get(key)
    if known is None:
        try:
            known = indexed(boundary.companion_entries(part, commit), part.prep, source)
            distinct_ids(known, part.prep, source)
        except RefusedError as error:
            known = error
        LISTINGS.by_key[key] = known

    if isinstance(known, RefusedError):
        raise known

    return known


def revision_problem(dated: RunDate | None) -> str:
    """The problem a run with no row current for it carries, revision_at having found none: UNDATED for a run of no date, whose table is not one dateless row; BEFORE_FIRST for a dated run every row is later than."""

    return UNDATED if dated is None else BEFORE_FIRST


def stripped(text: str) -> str:
    """The text past the comment it opens with and the line breaks after its close; the text itself when it opens with none or the comment never closes."""

    if not text.startswith(COMMENT_OPEN):
        return text

    end = text.find(COMMENT_CLOSE)
    if end < 0:
        return text

    return text[end + len(COMMENT_CLOSE) :].lstrip("\r\n")


def prepared(text: str, position: int, prep: FilePrep) -> str:
    """The instruction as the agent saw it, by the file prep's rule: the leading comment stripped, every occurrence of the substring swapped for the id the form gives the position."""

    if prep.strip_leading_comment:
        text = stripped(text)

    if prep.replaced is not None and prep.id_form is not None:
        text = text.replace(prep.replaced, prep.id_form.format(position=position))

    return text


def with_problem(run: Run, problem: str) -> Run:
    """The run with the problem recorded after its own."""

    return run.model_copy(update={"problems": (*run.problems, problem)})


def with_fact(run: Run, fact: str) -> Run:
    """The run with the fact counted once more among its own."""

    return run.model_copy(
        update={"facts": {**run.facts, fact: run.facts.get(fact, 0) + 1}}
    )


def opens_recorded(run: Run) -> bool:
    """Whether the run already opens with a recorded human turn, which it keeps: no rebuilt one is put before it."""

    opening = opening_turn(run.messages)

    return (
        opening is not None and opening.kind == HUMAN and opening.provenance == RECORDED
    )


def opened_with_words(run: Run, words: str, where: str) -> Run:
    """The run opened with the words as its rebuilt human turn, after the leading system turns.

    Raises:
        CompanionError: the words are blank, which is no turn, by the row's position and the kind.
    """

    if words.strip() == "":
        raise CompanionError(f"{run.source}: {where}: {EMPTY_PROMPT}")

    turn = Message(role=USER, text=words, tool_calls=[], kind=HUMAN, provenance=REBUILT)

    return run.model_copy(update={"messages": opened_with(run.messages, turn)})


def opening_turn(messages: Sequence[Message]) -> Message | None:
    """The run's opening turn, the first past the leading system ones; None when every turn is a system one."""

    for message in messages:
        if message.role != "system":
            return message

    return None


def opened_with(messages: Sequence[Message], turn: Message) -> list[Message]:
    """The messages with the turn after the leading system ones, where the complete filter reads the opening user turn."""

    index = 0
    while index < len(messages) and messages[index].role == "system":
        index += 1

    return [*messages[:index], turn, *messages[index:]]


def entry_of(
    run: Run,
    boundary: Boundary,
    part: OpenerFromRepository,
    commit: str,
    prep: FilePrep,
) -> Entry | Problem:
    """The run's file in the listing at the revision, or the problem that keeps it out.

    No path recorded, a path outside the form with the run's slug and kind in place, a path the
    listing lacks, or a listing the boundary refused or saw fail, by its kind.
    """

    if run.companion_path is None:
        return Problem(NO_PATH)

    if not fits(run.companion_path, prep.path, run.task, run.task_kind):
        return Problem(OUTSIDE_FORM)

    try:
        entry = listing(boundary, part, commit, run.source).get(run.companion_path)
    except RefusedError as error:
        return Problem(f"{UNREAD}: {error.kind}")

    if entry is None:
        return Problem(UNLISTED)

    return entry


def file_words(
    run: Run,
    boundary: Boundary,
    part: OpenerFromRepository,
    commit: str,
    prep: FilePrep,
) -> str | Problem:
    """The opening turn's text under the file prep: the run's file at the revision, prepared; else the problem that keeps the run out, by its kind."""

    entry = entry_of(run, boundary, part, commit, prep)
    if isinstance(entry, Problem):
        return entry

    try:
        text = boundary.companion_bytes(part, commit, entry.path).decode("utf-8")
    except RefusedError as error:
        return Problem(f"{UNREAD}: {error.kind}")
    except UnicodeDecodeError as error:
        return Problem(f"{UNREAD}: {category_of(error)}")

    return prepared(text, entry.position, prep)


def template_words(
    row: Row,
    source: Source,
    boundary: Boundary,
    part: OpenerFromRepository,
    commit: str,
) -> str | Problem:
    """The opening turn's text under the template prep: the source's opener over the row and the companion's files at the revision in the prep's forms; else the problem that keeps the run out, by its kind.

    Raises:
        CompanionError: the source declares no opener, the declaration's own fault.
    """

    if source.opener is None:
        raise CompanionError(f"{source.name}: {NO_OPENER}")

    try:
        files = Files(
            boundary, part, commit, listing(boundary, part, commit, source.name)
        )
        return source.opener(row, files)
    except RefusedError as error:
        return Problem(f"{UNREAD}: {error.kind}")


def rebuilt_human_at(messages: Sequence[Message]) -> list[int]:
    """The positions of the rebuilt human turns among the messages, 0-based, which each place admits or refuses by."""

    return [
        index
        for index, message in enumerate(messages)
        if message.provenance == REBUILT and message.kind == HUMAN
    ]


def opened_by_repository(
    run: Run,
    row: Row,
    source: Source,
    boundary: Boundary,
    prep: FilePrep | TemplatePrep,
    where: str,
) -> tuple[Run, str | None]:
    """The run opened with its human turn from the companion repository by its opener prep, and the revision's commit.

    The run itself, and None, when it already opens with a recorded human turn; the run with a
    problem recorded, and None, when no row is current for it, its file is not found or cannot
    be read, or the prep refused.

    Raises:
        CompanionError: a template prep on a source without an opener; two listed paths share a slug, two positions render one id, or the prepared text is blank; each by the row's position and the kind.
    """

    if opens_recorded(run):
        return run, None

    part = repository_opener(boundary)
    revision = revision_at(part, run.dated)
    if revision is None:
        return with_problem(run, revision_problem(run.dated)), None

    if isinstance(prep, FilePrep):
        words = file_words(run, boundary, part, revision.commit, prep)
    else:
        words = template_words(row, source, boundary, part, revision.commit)

    if isinstance(words, Problem):
        return with_problem(run, words.kind), None

    return opened_with_words(run, words, where), revision.commit


def opened_by_sibling(
    run: Run, row: Row, boundary: Boundary, part: OpenerFromSiblings, where: str
) -> tuple[Run, None] | Waiting:
    """The run under the sibling form in the pass's first step: the run itself when it opens with a recorded human turn, its record's key and first user message gathered into the boundary's index as it is taken; else the run waiting for the whole index.

    The record's body is read either way, so a body outside the declared form is refused by the
    row whether its run waits or not. A waiting record's text is gathered by no one: a record that
    waits writes no document a late run could name.

    Raises:
        CompanionError: the record lacks a declared key field, by the field's position among the declared and the kind, never the value.
        RowShapeError: the opener field holds no request body, or a message outside its reader's shape, by position and kind.
    """

    absent = absent_key_field(row, part.key_fields)
    if absent is not None:
        raise CompanionError(
            f"{run.source}: {where}: key field {absent}: {NO_KEY_FIELD}"
        )

    key = key_of(row, part.key_fields)
    text = opener_text(row, part, run.source, where)
    if not opens_recorded(run):
        return Waiting(run, key, where)

    if text is not None:
        boundary.siblings.add(key, run.source_id, text)

    return run, None


def opened_by_companion(
    run: Run,
    row: Row,
    source: Source,
    boundary: Boundary,
    opener: FilePrep | TemplatePrep | OpenerFromSiblings,
    where: str,
) -> tuple[Run, RebuiltFrom | None] | Waiting:
    """The run opened by the companion's kind: a repository prep's turn with the revision's commit, or the sibling form's first step, the run as it stands or waiting for the pass's index."""

    match opener:
        case FilePrep() | TemplatePrep():
            return opened_by_repository(run, row, source, boundary, opener, where)

        case OpenerFromSiblings():
            return opened_by_sibling(run, row, boundary, opener, where)

        case _:
            assert_never(opener)


def opened_from_siblings(
    waiting: Waiting, part: OpenerFromSiblings, siblings: Siblings
) -> tuple[Run, SiblingOpener | None, str | None]:
    """The waiting run in the pass's second step, under the whole index: opened with its key's one first message, or left as it stands; with the provenance and the sibling record's document hash.

    The hash is None under a read that kept no store.

    The provenance is the key fields' names and the first sibling's id. A run left as it stands
    is served from no other key: under a key no sibling carries it counts the fact, and under a
    key whose siblings carry two or more distinct first messages it records the problem by their
    count, never a text or the key, the one run's problem and never the source's refusal.

    Raises:
        CompanionError: the one text is blank, by position and kind.
    """

    group = siblings.group_of(waiting.key)
    if group is None:
        return with_fact(waiting.run, NO_SIBLING), None, None

    if len(group) > 1:
        problem = f"{OPENERS_DIFFER}: {len(group)} distinct texts"
        return with_problem(waiting.run, problem), None, None

    ((text, source_id),) = group.items()
    opened = opened_with_words(waiting.run, text, waiting.where)
    rebuilt_from = SiblingOpener(
        kind=SIBLING, key_fields=part.key_fields, source_id=source_id
    )

    return opened, rebuilt_from, siblings.document_of(waiting.key, text)


def with_companion(
    run: Run, row: Row, source: Source, boundary: Boundary, where: str
) -> tuple[Run, RebuiltFrom | None] | Waiting:
    """The run opened by the source's declared place, with what the turn was rebuilt from, None unless the companion built it; or, under the sibling form, the run waiting for the pass's index.

    Under log the run stands as read; under companion the companion builds the opening human
    turn by its kind, keeps a recorded one, or records the problem that kept it out, and under the
    sibling form gathers the record's text into the boundary's index and hands back waiting a run
    whose record carries none, for opened_from_siblings once the index is whole; under record the
    adapter built the turn from the record's own field, so the run stands as read. A companion
    carrying no opener, the field prep alone, is admitted under log and record, where it rebuilds
    nothing, and refused under companion, where there is nothing to rebuild by.

    Args:
        run: the run as the adapter read it.
        row: the row the adapter read it from, which a template prep's opener reads again and the sibling form reads its key and text from.
        source: the source, with its opener and the place it declares.
        boundary: the worker's boundary over the source, whose declared companion is the one read, through its companion doors, and whose index the sibling form gathers into.
        where: the row's position as the survey counts it, which a refusal names.

    Raises:
        CompanionError: an opener declared against the place, under log or record, or none under the companion place; a
            rebuilt human turn the place does not admit, any under log or companion, one past the first turn under
            record; a template prep on a source without an opener; two listed paths share a slug, two positions
            render one id, or the prepared text is blank; a key field the record lacks; each by the row's position and
            the kind.
    """

    opener = rebuilt_by(boundary.companion)
    place: OpenerPlace = source.opener_place
    rebuilt = rebuilt_human_at(run.messages)
    match place:
        case "log":
            if opener is not None:
                raise CompanionError(
                    f"{run.source}: {where}: {PLACE_AGAINST_COMPANION}"
                )

            if rebuilt:
                raise CompanionError(f"{run.source}: {where}: {NO_COMPANION_OPENING}")

            return run, None

        case "companion":
            if opener is None:
                raise CompanionError(
                    f"{run.source}: {where}: {PLACE_AGAINST_COMPANION}"
                )

            if rebuilt:
                raise CompanionError(f"{run.source}: {where}: {ADAPTER_OPENING}")

            return opened_by_companion(run, row, source, boundary, opener, where)

        case "record":
            if opener is not None:
                raise CompanionError(
                    f"{run.source}: {where}: {PLACE_AGAINST_COMPANION}"
                )

            misplaced = [index for index in rebuilt if index != 0]
            if misplaced:
                raise CompanionError(
                    f"{run.source}: {where}: turn {misplaced[0]}: {RECORD_OPENING_MISPLACED}"
                )

            return run, None

        case _:
            assert_never(place)

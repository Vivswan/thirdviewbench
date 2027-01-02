"""The plan's landing: every file a build writes, staged beside its final path and moved into place in the plan's order, whole or nothing.

The plan holds the files by kind in the order the kinds move: a document is written from its
bytes, a sessions table rewritten whole from the rows it holds and the rows the run adds, a tasks
table from the rows the plan settled, through the store's writer onto the run's own part; a part
a run stages carries a name of its own; a failed run takes its parts and the empty folders it
made back.
"""

import contextlib
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic import BaseModel

from thirdviewbench.arguments import GivenFolder, placed_at
from thirdviewbench.contracts.build import Hold, Problem, TierFacts, facts_held
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import Source, Truncation
from thirdviewbench.contracts.store import (
    LICENSE_MD,
    SESSIONS_FILE,
    SOURCE_YAML,
    TASKS_FILE,
    SessionRow,
    TaskRow,
    TierFile,
)
from thirdviewbench.data.build.build.records import Kept, first_per_source
from thirdviewbench.data.build.build.tier import (
    Tier,
    table_path,
    tier_file_path,
)
from thirdviewbench.data.build.build.trajectories import Built
from thirdviewbench.data.build.check.readers import source_of
from thirdviewbench.data.build.folder.documents import (
    UnwritableError,
    license_bytes,
    source_document,
    yaml_bytes,
)
from thirdviewbench.data.build.folder.listing import Listed, Relative
from thirdviewbench.data.store import (
    SESSIONS_TABLE,
    TASKS_TABLE,
    Table,
    read_rows,
    write_rows,
)
from thirdviewbench.readers.strict_yaml import loaded_yaml, validated
from thirdviewbench.readers.unread import is_file_at, is_folder_at, is_there

# What a file is called while it is being written beside its final path, which no layout glob names.
PART = ".part"


@dataclass(frozen=True)
class Document:
    """One file written from its bytes: source.yaml, LICENSE.md or tier.yaml."""

    relative: Relative
    data: bytes

    def stage(self, root: Path, part: Path) -> None:  # noqa: ARG002
        """The bytes into the part.

        Raises:
            OSError: the part cannot be written.
        """

        part.write_bytes(self.data)


@dataclass(frozen=True)
class Rows[Row: BaseModel]:
    """One table rewritten whole: the file, the table, and the rows added after the ones the file holds."""

    relative: Relative
    table: Table[Row]
    added: list[Row]

    def stage(self, root: Path, part: Path) -> None:
        """The file's rows as they stand, the added rows after them, written as the table onto the part through the store's writer.

        Raises:
            OSError: the file cannot be read or the part cannot be written.
            StoreError: the file is no table of the store, or the rows together are outside the table's rule.
        """

        final = root / self.relative
        held = read_rows(final, self.table) if is_there(final) else []
        write_rows(part, self.table, [*held, *self.added])


@dataclass(frozen=True)
class Whole[Row: BaseModel]:
    """One table written from the rows the plan settled, whole: the file, the table, and every row it holds after the run."""

    relative: Relative
    table: Table[Row]
    rows: list[Row]

    def stage(self, root: Path, part: Path) -> None:  # noqa: ARG002
        """The rows written as the table onto the part through the store's writer.

        Raises:
            OSError: the part cannot be written.
            StoreError: the rows together are outside the table's rule.
        """

        write_rows(part, self.table, self.rows)


type Staged = Document | Rows[SessionRow] | Whole[TaskRow]


@dataclass(frozen=True)
class Tasks:
    """One source's tasks table as the run leaves it: every row in table order, the rows added for sessions with none, and the rows rewritten in place for sessions whose queries changed."""

    rows: list[TaskRow]
    added: int
    rewritten: int


@dataclass(frozen=True)
class Plan:
    """Every file the run writes, settled before any is, in the groups the moves go in: a source's two files, tier.yaml when the input changes it, each sessions table gaining rows, each tasks table the input changes.

    The store's tables are named one by one here, in groups, in plan_of, in landed_tier and in
    tier.read_tier: a table the build gains tomorrow joins all four.
    """

    sources: list[Document]
    declared: list[Document]
    sessions: dict[str, list[SessionRow]]
    tasks: dict[str, Tasks]

    def groups(self) -> list[tuple[str, list[Staged]]]:
        """The files by kind in the order the kinds move into place, each kind as a line names one of its files by position.

        A source's files before its tables, tier.yaml before the sessions it declares for and
        the tasks tables its facts describe, so a failure among the moves leaves a prefix a
        rerun completes.
        """

        sessions: list[Staged] = [
            Rows(table_path(source, SESSIONS_FILE), SESSIONS_TABLE, rows)
            for source, rows in self.sessions.items()
        ]
        tasks: list[Staged] = [
            Whole(table_path(source, TASKS_FILE), TASKS_TABLE, held.rows)
            for source, held in self.tasks.items()
        ]

        return [
            ("source file", list(self.sources)),
            ("tier file", list(self.declared)),
            ("sessions table", sessions),
            ("tasks table", tasks),
        ]

    def ordered(self) -> list[Staged]:
        """Every file in the order it moves into place, kind by kind."""

        return [item for _, files in self.groups() for item in files]


def unfit_destination(root: Path, plan: Plan) -> str | None:
    """The first file of the plan whose path cannot take it, named by its kind and its place among the kind's files, never by the path, which the records' own.

    A folder on the way that is there and no folder, or a destination that is there and no
    regular file. None when every path can, so the moves fail on I/O alone.
    """

    for what, files in plan.groups():
        for position, staged in enumerate(files, 1):
            where = f"{what} {position} of {len(files)} of the plan"
            for parent in reversed(staged.relative.parents):
                if parent == Path() or not is_there(root / parent):
                    continue

                if not is_folder_at(root / parent):
                    return f"{where}: a folder on the way to it is there and no folder"

            final = root / staged.relative
            if is_there(final) and not is_file_at(final):
                return f"{where}: its place is there and no file"

    return None


def made_folders(folder: Path) -> list[Path]:
    """The folder with its missing parents made, as the list of what was made, outermost first, so a failed run can take them away again."""

    missing = []
    for candidate in [folder, *folder.parents]:
        if is_there(candidate):
            break

        missing.append(candidate)

    folder.mkdir(parents=True, exist_ok=True)

    return list(reversed(missing))


def remove_empty(made: list[Path]) -> None:
    """Remove the folders a run made that stayed empty, innermost first, so a run that wrote nothing leaves none behind."""

    for folder in reversed(made):
        with contextlib.suppress(OSError):
            folder.rmdir()


def take_back(parts: list[tuple[Path, Path]], made: list[Path]) -> None:
    """Remove the parts this run staged and not yet moved, and the folders it made that stayed empty, so a failed run leaves what was there before it and nothing another run or hand left."""

    for part, _ in parts:
        part.unlink(missing_ok=True)

    remove_empty(made)


def new_part(final: Path) -> Path:
    """An empty file under a name of its own beside the final path, this run's alone, so no file another run or hand left under a fixed name is ever taken for it.

    The folder, which the run has just made, is resolved first: mkstemp takes it by its letters
    and would fold a `link/..` in the spelling away from where the system reads the final path.
    """

    descriptor, name = tempfile.mkstemp(
        dir=final.parent.resolve(), prefix=f"{final.name}.", suffix=PART
    )
    os.close(descriptor)

    return Path(name)


def perform(tier: GivenFolder, plan: Plan) -> dict[Relative, int]:
    """Write the plan under the root: every file staged beside its final path, then each moved into place in the plan's order; the bytes each file took, by its path under the root.

    The staged writes are whole or nothing. The moves are one atomic rename each, and a failure
    among them leaves a prefix of whole files in the plan's order, never a torn one or a part,
    and the next run over the same records completes it.

    Raises:
        OSError: a folder cannot be made or a file cannot be staged or moved; what this run staged is taken back first.
        StoreError: a table under the root is no table of the store, or its rows with the added ones are outside the table's rule; what this run staged is taken back first.
    """

    root = tier.path

    # The umask is read by setting it, the one way the system offers, so a staged file ends up with the mode a plain write gives.
    mask = os.umask(0)
    os.umask(mask)
    made: list[Path] = []
    parts: list[tuple[Path, Path]] = []
    sizes: dict[Relative, int] = {}
    try:
        ordered = plan.ordered()
        for position, staged in enumerate(ordered, 1):
            with placed_at(f"file {position} of {len(ordered)} of the plan"):
                final = root / staged.relative
                made.extend(made_folders(final.parent))
                part = new_part(final)
                parts.append((part, final))
                staged.stage(root, part)
                part.chmod(0o666 & ~mask)
                sizes[staged.relative] = part.stat().st_size

        with placed_at(f"under {tier.given}"):
            for part, final in parts:
                part.replace(final)
    except BaseException:
        take_back(parts, made)
        raise

    return sizes


def tier_file_detail(error: RefusalError) -> str:
    """tier.yaml's refusal as the writer's problem says it: the refusal's own line, the refused field and the contract's words."""

    return str(error)


def first_said[Fact](now: Fact, before: Fact) -> Fact:
    """A tier fact held as first said: the input's where it says one, else the earlier input's, which tier_file_agrees held this input to; None and an empty splits map say nothing."""

    return now or before


def tier_file_of(
    facts: TierFacts, existing: TierFile | None, truncation: Truncation
) -> TierFile:
    """tier.yaml after the run: the one there, or a new one from the facts and the build's truncation with no calibration or embedder yet.

    The facts held once said stay as the file says them, and the file takes the input's where it
    says nothing yet, which tier_file_agrees held the input to.

    Raises:
        RefusalError: a tier file outside its contract: its queues fact and its selection naming two artifacts, a session
            named again within a split or across two, or a drafted cut roomier than the stored one.
    """

    if existing is None:
        taken = {
            name: getattr(facts, name)
            for name in (*facts_held(Hold.ALWAYS), *facts_held(Hold.ONCE_SAID))
        }
        return TierFile(
            **taken,
            tool_output_truncation=truncation,
            calibration_sha256=None,
            embedder=None,
            near_duplicate=None,
        )

    kept = {
        name: first_said(getattr(facts, name), getattr(existing, name))
        for name in facts_held(Hold.ONCE_SAID)
    }

    return TierFile.model_validate({**existing.model_dump(), **kept})


def document_problems(
    kept: list[Kept], tier: Tier, truncation: Truncation
) -> list[Problem]:
    """One line per new source whose source.yaml the loader would read back otherwise, and for the first record when tier.yaml would be, each checked exactly as the plan dumps it."""

    problems = []
    for source, item in first_per_source(kept).items():
        if source in tier.sources:
            continue

        try:
            yaml_bytes(source_document(item.record.source))
        except UnwritableError as error:
            problems.append(item.problem("yaml_unwritable", error.detail("source")))

    first = kept[0]
    try:
        declared = tier_file_of(first.record.tier, tier.declared, truncation)
    except RefusalError as error:
        problems.append(first.problem("tier_disagrees", tier_file_detail(error)))
        return problems

    try:
        yaml_bytes(declared)
    except UnwritableError as error:
        problems.append(first.problem("yaml_unwritable", error.detail("tier file")))

    return problems


def plan_of(
    kept: list[Kept],
    built: list[Built],
    tier: Tier,
    truncation: Truncation,
) -> Plan:
    """Every file the run writes: a source's two files when the folder lacks them, tier.yaml when the input changes it, each sessions table grown by the sessions it lacks, each tasks table the input changes, whole."""

    sources: list[Document] = []
    for source, item in first_per_source(kept).items():
        if source not in tier.sources:
            sources.append(
                Document(
                    table_path(source, SOURCE_YAML),
                    yaml_bytes(source_document(item.record.source)),
                )
            )

        if source not in tier.licenses:
            sources.append(
                Document(
                    table_path(source, LICENSE_MD), license_bytes(item.record.source)
                )
            )

    declared: list[Document] = []
    tier_file = tier_file_of(kept[0].record.tier, tier.declared, truncation)
    if tier_file != tier.declared:
        declared.append(Document(tier_file_path(), yaml_bytes(tier_file)))

    sessions: dict[str, list[SessionRow]] = {}
    stored = set(tier.stored.by_session)
    for item in kept:
        if item.held in stored:
            continue

        stored.add(item.held)
        sessions.setdefault(item.source, []).append(item.row)

    return Plan(sources, declared, sessions, tasks_of(built, tier))


def tasks_of(built: list[Built], tier: Tier) -> dict[str, Tasks]:
    """Per source whose tasks table the input changes, the table's rows after the run: the stored rows in table order, a row whose session the input brings with other queries rewritten in place, and a row per session with none added after them.

    A source whose rows the input repeats as they stand is left out: nothing to write.
    """

    tables: dict[str, Tasks] = {}
    brought = {one.row.session_sha256: one.row for one in built}
    sources = dict.fromkeys(
        (
            *(holder for holder, _ in tier.tasks.values()),
            *(one.item.source for one in built),
        )
    )
    for source in sources:
        rows = []
        rewritten = 0
        for holder, stored in tier.tasks.values():
            if holder != source:
                continue

            fresh = brought.pop(stored.session_sha256, None)
            if fresh is not None and fresh != stored:
                rewritten += 1

            rows.append(stored if fresh is None else fresh)

        added = [row for row in brought.values() if row.source == source]
        if rewritten or added:
            tables[source] = Tasks([*rows, *added], len(added), rewritten)

    return tables


def landed_tier(tier: Tier, plan: Plan) -> Tier:
    """The tier as the plan leaves it, read back from the plan's own bytes and rows as read_tier reads the folder: what a dry run holds the next file against.

    The source documents and licenses from the source files, tier.yaml as written, each added
    session entered after its source's stored rows as the table will hold
    it, each tasks table's rows under its source; the tiers beside the root as they were.
    """

    sources = dict(tier.sources)
    licenses = dict(tier.licenses)
    for document in plan.sources:
        source = Listed(source_of(document.relative).name)
        if document.relative.name == SOURCE_YAML:
            sources[source] = validated(loaded_yaml(document.data), Source).root
        else:
            licenses[source] = document.data

    declared = tier.declared
    for document in plan.declared:
        declared = validated(loaded_yaml(document.data), TierFile)

    stored = tier.stored.copied()
    for source, rows in plan.sessions.items():
        for number, row in enumerate(rows, stored.count(source) + 1):
            stored.planned(source, number, row)

    tasks = dict(tier.tasks)
    for source, held in plan.tasks.items():
        tasks.update((row.session_sha256, (Listed(source), row)) for row in held.rows)

    return replace(
        tier,
        folders=tier.folders
        | {Listed(source) for source in (*plan.sessions, *plan.tasks)}
        | {Listed(source_of(document.relative).name) for document in plan.sources},
        sources=sources,
        licenses=licenses,
        declared=declared,
        stored=stored,
        tasks=tasks,
    )

"""The root build: session records into one data tier's files, each source's sessions and tasks tables and tier.yaml, the tier's record.

A successful build leaves a tier root check reads again on its own terms: the layout, every row against its
source and its messages, the task rows' model authors and their scores against tier.yaml's drafting, and the
pairs once embedding rows cover the sessions and a cosine is given, by the flag or the file. A build that
landed can still be named there, a query author the drafting lacks or a score under its floor among the
reasons; a tier without a tasks table is in the sessions phase, where the check wants the near-duplicate
gate's verdict and names the embeddings file missing until `root embed` writes it, and after a fill the new
sessions are the rows it names missing until the next `root embed` adds them. A stray file already there is
the check's to name.

The run is whole or nothing up to the moves. Every record is held against the others, against the folder and
against the tiers beside it before a byte is written, and one problem leaves the folder as it was. Every file
is staged beside its final path and moved into place only once all are staged, one atomic rename each, in the
order source files, tier.yaml, sessions tables, tasks tables: a failure among the moves leaves a prefix
of whole files, and a rerun over the same records completes it. A source's two files are written once
and never rewritten; tier.yaml is rewritten whole when an input adds a fact it lacks; a sessions table is
rewritten whole when an input adds rows to it, a tasks table when an input adds a row or brings a stored
session's queries anew, and each is left as it is otherwise, so a rerun changes no byte and a second input
adds beside the first. An input of sessions alone, the sessions phase before any paid draft, writes its
source files, tier.yaml holding what it says of drafting, queues and selection, and its sessions tables;
the input that carries the trajectories adds their rows, one per session under its own source, and
tier.yaml takes drafting, queues, selection and splits from the first input that says each, and holds
every later input to them.

One build at a time under a data folder. An exclusive lock on the tier's parent, the data folder that is there
before any tier and that the writer never makes or removes, holds from the first read to the last move, so a
second build of this tier or of a tier beside it waits and then reads the first's result. Every read of the
tier's own path happens under it; only the data folder's own check comes before it. The embedding fill's locks
are on single sources, so a build and a fill never hold a lock the other wants.

One tokenizer per tier, and every count the writer writes is its own. The writer counts every record's tokens
itself from its messages, under the tier's tokenizer, one of the counters it has; a record carries no
count. tier.yaml declares the tokenizer and the tool-output truncation once per tier, written with the first
sessions and held on every later build: a build whose records' tier facts name another tokenizer, or whose
flags declare another truncation, is refused, since one tier cannot hold sessions counted or cut two ways; a
tier holding sessions under no tier.yaml is refused before any write, since nothing in a row says which
configuration cut it. The row's two format booleans are derived from the survey's messages too, by the
survey's own rule, and stored as facts the check reads as stored; the turn counts are held to the kinds the
lean form keeps wherever a row is read. What is verified against the stored tier: a
session the input brings, held to its stored row field by field, and its trajectory row, which is its
own session's under its source. A stored row is its session whole, its id validated against its messages on
every read, so nothing is recounted here.

A tool output over the threshold is cut to its head and its tail, stored in the message's structured form
with the dropped count, before the session's bytes are hashed, so the stored messages, the session's id and
the row's tokens are over the cut; this writer cuts once, before the hash, the replay passes the stored parts
through once more under the run's own budgets, and every reader of the tier renders the marker from the
stored parts. The row's two figures, the outputs cut and the tokens dropped, are read off the parts as the
other derived fields are, since no output's own words can imitate the form.

A problem names its record by the line, and in the report by the source and source id the data thread finds
it by; stderr carries the line, the kind and the detail, never the source or the source id. A detail names a
field, a position, a count, or a member of a closed set, never the text of a value, the input's or a stored
file's: a source, tier.yaml, a trajectory or a holder is said by its role or its place, and a stored file is
read through readers whose refusal names the file, the place and the kind alone.

A session's id is the hash of its content, so the same messages under two source ids of one source are one
session: one row, under the first key alone, the second key reported with the same id.

A dry run reads the tier the same way, under the same lock, and writes nothing, the root not made when it is
not there. Every records file given is parsed, cut, hashed and held exactly as its landing would be, against
the tier as the files before it would leave it: a file nothing stands against is planned, its places checked,
and its plan read back into the tier in memory, so the next file meets the rows, source files and tier.yaml
that file would have written, and a refused file leaves nothing behind. Every problem is said by file
position, line and kind, so a chain of landings prechecks all its files first. One rule keeps the dry run the
landing's equal: the holds read the tier alone, never the disk, so a row an earlier file of the batch would
have written is found in memory. A field added to Tier tomorrow needs its line in landed_tier. Every file is parsed before the lock,
as a landing parses its input, and the tier is read only once a file holds a line, as a landing reads it only
then, so a batch of empty files reads no tier. The root is the spelling as typed, handed to the system as the
landing hands it, so `..`, a link and a permission on the way are the system's own answers for both; a file or
a link to no folder on the way is refused by both, and a folder on the way that is not there, which a landing
makes before it reads, is the one spelling a dry run refuses on its own, by the folder's position. Of its
own, beside the shared collectors, the dry run keeps the empty-input decision, the order of the problems, the
step from refusal to plan and the handling of a place the plan cannot take, each mirroring write and
build_tier, so a change there changes both.
"""

import time
from collections import Counter
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from thirdviewbench.arguments import GivenFolder, placed_at
from thirdviewbench.contracts.build import (
    BuildRecord,
    BuildReport,
    Problem,
    SourceCounts,
)
from thirdviewbench.contracts.root import Truncation
from thirdviewbench.contracts.store import TIER_FILE
from thirdviewbench.data.build.build.holds import (
    agreement_problems,
    folder_problems,
    session_problems,
)
from thirdviewbench.data.build.build.landing import (
    Plan,
    document_problems,
    landed_tier,
    made_folders,
    perform,
    plan_of,
    remove_empty,
    unfit_destination,
)
from thirdviewbench.data.build.build.records import (
    DRY_RUN,
    Keep,
    Kept,
    cut_kept,
    first_per_source,
    parse,
)
from thirdviewbench.data.build.build.tier import (
    Tier,
    TierError,
    read_tier,
    source_folder,
    tier_file_path,
)
from thirdviewbench.data.build.build.trajectories import (
    Built,
    resolved_trajectories,
    trajectory_problems,
)
from thirdviewbench.data.build.folder.listing import Relative
from thirdviewbench.data.build.folder.locks import locked
from thirdviewbench.readers.refused import os_words
from thirdviewbench.readers.unread import is_folder_at, is_link_at, is_there

# The command that fills sources/<source>/embeddings.parquet, the step after a build.
EMBED = "thirdviewbench root embed"


@dataclass(frozen=True)
class Parsed:
    """One records file as a dry run read it: the records kept and the lines refused, or the landing's own line when the system would not read the file."""

    kept: list[Kept]
    problems: list[Problem]
    unread: str | None

    @property
    def records(self) -> int:
        """How many lines of the file held a record, kept or refused."""

        return len(
            {item.line for item in self.kept} | {item.line for item in self.problems}
        )

    @property
    def holds_a_line(self) -> bool:
        """Whether the file holds any line a landing would hold against the tier."""

        return bool(self.kept or self.problems)


@dataclass(frozen=True)
class DryRun:
    """One records file's dry run: how many lines held a record, every problem the landing would name in line order, and the line the landing would end on before any write, the file unread or a place of the plan taken, None when it would not end so."""

    records: int
    problems: list[Problem]
    ending: str | None


def refused_counts(
    kept: list[Kept], problems: list[Problem]
) -> dict[str, SourceCounts]:
    """Per source of the input in order of first appearance, refused lines included, nothing written and the records refused, each line once."""

    refused: dict[str, set[int]] = {}
    for problem in problems:
        if problem.source is not None:
            refused.setdefault(problem.source, set()).add(problem.line)

    by_line = [(item.line, item.source) for item in kept]
    by_line.extend(
        (problem.line, problem.source)
        for problem in problems
        if problem.source is not None
    )
    sources = list(dict.fromkeys(source for _, source in sorted(by_line)))

    return {
        source: SourceCounts(
            sessions_written=0,
            sessions_present=0,
            sessions_refused=len(refused.get(source, set())),
            trajectories_written=0,
            trajectories_rewritten=0,
            bytes_written=0,
        )
        for source in sources
    }


def written_counts(
    kept: list[Kept], plan: Plan, tier: Tier, sizes: dict[Relative, int]
) -> dict[str, SourceCounts]:
    """Per source of the input, what the run wrote there: the rows the plan added to each table, as present the records whose session the tier held under that source before the run, and the bytes of every file moved into place under the source's folder.

    A rewritten table counts whole.
    """

    counts = {}
    for source in first_per_source(kept):
        folder = source_folder(source)
        counts[source] = SourceCounts(
            sessions_written=len(plan.sessions.get(source, [])),
            sessions_present=sum(
                1
                for item in kept
                if item.source == source and item.held in tier.stored.by_session
            ),
            sessions_refused=0,
            trajectories_written=tasks.added
            if (tasks := plan.tasks.get(source))
            else 0,
            trajectories_rewritten=tasks.rewritten if tasks else 0,
            bytes_written=sum(
                size
                for relative, size in sizes.items()
                if relative.is_relative_to(folder)
            ),
        )

    return counts


def hashes_of(kept: list[Kept]) -> dict[str, dict[str, str]]:
    """Per source, per source id, the session's id."""

    hashes: dict[str, dict[str, str]] = {}
    for item in kept:
        hashes.setdefault(item.source, {})[item.record.source_id] = item.session_sha256

    return hashes


def refused(
    kept: list[Kept],
    problems: list[Problem],
    tier: GivenFolder,
    started: float,
) -> BuildReport:
    """The report of a run refused: the problems in line order, the counts per source, nothing written."""

    return BuildReport(
        out_dir=tier.given,
        sources=refused_counts(kept, problems),
        hashes={},
        problems=sorted(problems, key=lambda problem: problem.line),
        tier_file=None,
        wall_seconds=time.perf_counter() - started,
    )


def held_problems(
    kept: list[Kept], stored: Tier, truncation: Truncation
) -> tuple[list[Problem], list[Built]]:
    """The records that parsed, held against each other, the folder and the tiers beside it: every problem the landing would refuse them for, in the order the holds run, and every trajectory that resolved.

    The trajectories are what the plan writes; an input with no record that parsed holds nothing.
    """

    if not kept:
        return [], []

    problems = agreement_problems(kept)
    problems.extend(folder_problems(kept, stored, truncation))
    problems.extend(session_problems(kept, stored))
    built, unresolved = resolved_trajectories(kept)
    problems.extend(unresolved)
    problems.extend(document_problems(kept, stored, truncation))
    problems.extend(trajectory_problems(built))

    return problems, built


def build_tier(
    kept: list[Kept],
    problems: list[Problem],
    tier: GivenFolder,
    started: float,
    truncation: Truncation,
) -> BuildReport:
    """The read-plan-write of one run, under the lock: the folder read, every record held against it and the build's truncation against its tier.yaml, and the plan written when nothing stands in the way.

    An input with no record that parsed is refused once the folder is read, with nothing to hold.

    Raises:
        TierError: the folder cannot be built onto as it is, or a path a file would go to is taken by something that is no file.
        StoreError: a table changed under the lock between the read and the write, or the rows together are outside the table's rule.
        OSError: a folder cannot be listed, or a file cannot be read, staged or moved.
    """

    stored = read_tier(tier)
    if not kept:
        return refused(kept, problems, tier, started)

    held, built = held_problems(kept, stored, truncation)
    problems.extend(held)
    if problems:
        return refused(kept, problems, tier, started)

    plan = plan_of(kept, built, stored, truncation)
    unfit = unfit_destination(tier.path, plan)
    if unfit is not None:
        raise TierError(unfit)

    sizes = perform(tier, plan)

    return BuildReport(
        out_dir=tier.given,
        sources=written_counts(kept, plan, stored, sizes),
        hashes=hashes_of(kept),
        problems=[],
        tier_file=tier.as_given(str(tier_file_path())),
        wall_seconds=time.perf_counter() - started,
    )


def spelled(path: Path) -> tuple[str, ...]:
    """The components of a spelling as typed, its anchor left out: the positions a line counts."""

    return path.parts[1:] if path.anchor else path.parts


def folder_missing_on_the_way(tier: GivenFolder) -> int | None:
    """The position, among the spelling's components, of the first folder on the way to the root that is not there, None when every one is.

    Each folder is asked of the system through the spelling as typed, so `..`, a link and a
    permission on the way are the system's own answers, as they are for the landing's mkdir. A
    file, or a link to no folder, on the way is refused: no landing makes a folder of it.

    Raises:
        TierError: a file, or a link to no folder, on the way to the root, by its position.
        OSError: the system refuses a stat on the way.
    """

    count = len(spelled(tier.path))
    for parent in reversed(tier.path.parents):
        position = len(spelled(parent))
        if position == 0:
            continue

        where = f"{tier.given}: folder {position} of {count} on the way to it is"
        if is_link_at(parent) and not is_folder_at(parent):
            raise TierError(f"{where} a symlink to no folder")

        if not is_there(parent):
            return position

        if not is_folder_at(parent):
            raise TierError(f"{where} a file, not a folder")

    return None


@contextmanager
def locked_tier(tier: GivenFolder) -> Generator[int | None]:
    """The data folder's lock held while the block runs, the way to the root and the root itself checked under it.

    The block gets the position of the first folder on the way that is not there, which a landing
    makes and a dry run does not, None when every one is there.

    Resolving the root's path to find its data folder is the one read before the lock: a plain
    folder and a missing one resolve alike, and no writer removes a symlink. Whether the root is
    there and a folder is read under the lock, so a refused first build taking its empty root away
    again takes nothing from under a build waiting at the door, which neither takes the missing
    root for a file nor fails to make it afresh when its turn comes.

    Raises:
        TierError: the tier's data folder is not there, a file or a link to no folder stands on the way to the root, or the root is a file or a symlink to no folder.
        OSError: the data folder cannot be locked, or the system refuses a stat on the way.
    """

    out_dir = tier.path
    data = out_dir.resolve().parent
    if not is_folder_at(data):
        raise TierError(
            f"{tier.given}: the folder above it is not there: the tier's data folder is there before any tier is built"
        )

    with locked(data, f"the folder above {tier.given}"):
        with placed_at(f"the tier {tier.given}"):
            missing = folder_missing_on_the_way(tier)
            if is_there(out_dir) and not is_folder_at(out_dir):
                raise TierError(f"{tier.given} is a file, not a folder")

            if is_link_at(out_dir) and not is_folder_at(out_dir):
                raise TierError(f"{tier.given} is a symlink to no folder")

        yield missing


def write(
    records: Path | Iterable[BuildRecord],
    tier: GivenFolder,
    truncation: Truncation,
) -> BuildReport:
    """Write the records' tier under the folder given and report what was done: every file staged whole or nothing, then moved into place one rename each in an order a rerun completes, one build at a time under a lock on the folder.

    Args:
        records: the input, a JSON Lines file of BuildRecord lines or the records themselves.
        tier: the tier, store/data/<tier>, as given and by its path; made under its data folder when missing and taken away again when the run leaves it empty. The data folder is there before any tier. Every line and the report name it as given.
        truncation: the tool-output truncation every session is written under, which the tier's tier.yaml declares and is held to.

    Returns:
        The report: the counts per source, the session id per key, and, when the run was refused, the problems and nothing written.

    Raises:
        TierError: the tier's data folder is not there, a file or a link to no folder stands at the root or on the way to it, it cannot be built from as it is, or a path a file would go to is taken by something that is no file.
        StoreError: a table changed under the lock between the read and the write, or the rows together are outside the table's rule.
        OSError: a folder cannot be made, listed or locked, or a file cannot be read, staged or moved.
    """

    started = time.perf_counter()
    keep: Keep = partial(cut_kept, truncation=truncation)
    kept, problems = parse(records, keep)
    if not kept and not problems:
        return BuildReport(
            out_dir=tier.given,
            sources={},
            hashes={},
            problems=[],
            tier_file=None,
            wall_seconds=time.perf_counter() - started,
        )

    with locked_tier(tier):
        with placed_at(f"the tier {tier.given}"):
            made = made_folders(tier.path)
        try:
            return build_tier(kept, problems, tier, started, truncation)
        finally:
            remove_empty(made)


def parsed_file(path: Path, keep: Keep) -> Parsed:
    """The file parsed as a landing parses its input, or the landing's own line when the system will not read it, placed at the dry run's flag."""

    try:
        kept, problems = parse(path, keep, DRY_RUN)
    except OSError as error:
        return Parsed([], [], os_words(error))

    return Parsed(kept, problems, None)


def dry_run_of(
    parsed: Parsed, tier: GivenFolder, stored: Tier, truncation: Truncation
) -> tuple[DryRun, Tier]:
    """One file's dry run against the tier as it would be when the file's turn comes, with the tier as the file's landing would leave it: the same tier when the landing would refuse or end.

    The file held as the landing holds it, and, when nothing stands in the way, planned with the
    plan's places checked and the plan read back into the tier. A place the system refuses to
    stat under the plan's check is the landing's own line for the file, as an unread file is.
    """

    records = parsed.records
    if parsed.unread is not None:
        return DryRun(records, [], parsed.unread), stored

    held, built = held_problems(parsed.kept, stored, truncation)
    problems = sorted([*parsed.problems, *held], key=lambda problem: problem.line)
    if problems or not parsed.kept:
        return DryRun(records, problems, None), stored

    plan = plan_of(parsed.kept, built, stored, truncation)
    try:
        unfit = unfit_destination(tier.path, plan)
    except OSError as error:
        return DryRun(records, [], os_words(error)), stored

    if unfit is not None:
        return DryRun(records, [], unfit), stored

    return DryRun(records, [], None), landed_tier(stored, plan)


def dry_run(
    files: list[Path], tier: GivenFolder, truncation: Truncation
) -> list[DryRun]:
    """Every refusal the landing of each file would meet, nothing written.

    Each file is parsed, cut and hashed as a build would, before the lock as a build parses. The
    tier is read once under its lock as it is, a root not yet there read as empty and not made,
    and only when a file holds a line, as a landing reads it only then; a folder on the way that is
    not there is refused, since a landing would make it. Each file is held, by the
    landing's own checks, against the tier as the files before it would leave it; a file nothing
    stands against is planned, its places checked, and its plan read back into the tier for the
    next file.

    Args:
        files: the records files, each a JSON Lines file of BuildRecord lines, in the order they would land.
        tier: the tier, store/data/<tier>, as given and by its path; every line names it as given.
        truncation: the tool-output truncation the landing would write under.

    Returns:
        One dry run per file, in the files' order.

    Raises:
        TierError: the tier's data folder is not there, a file or a link to no folder stands at the root or on the way to it, a folder on the way is not there, or the tier cannot be built from as it is.
        OSError: the data folder cannot be locked, or the tier cannot be listed or read; a stat under one file's plan is that file's line.
    """

    keep: Keep = partial(cut_kept, truncation=truncation)
    inputs = [parsed_file(path, keep) for path in files]
    if not any(parsed.holds_a_line for parsed in inputs):
        return [DryRun(parsed.records, [], parsed.unread) for parsed in inputs]

    outcomes = []
    with locked_tier(tier) as missing:
        if missing is not None:
            raise TierError(
                f"{tier.given}: folder {missing} of {len(spelled(tier.path))} on the way to it is not there: a landing makes it, a dry run does not"
            )

        stored = read_tier(tier)
        for parsed in inputs:
            outcome, stored = dry_run_of(parsed, tier, stored, truncation)
            outcomes.append(outcome)

    return outcomes


def problem_line(problem: Problem) -> str:
    """The problem as one stderr line: its line, its name and its detail, never its source or its source id, stored values the report alone carries."""

    return f"line {problem.line}: {problem.name}: {problem.detail}"


def dry_run_problems(position: int, count: int, outcome: DryRun) -> list[str]:
    """The file's problems as stderr lines, each opened by the file's position among the files: every record problem as problem_line has it, then the line the landing would end on when there is one."""

    lines = [
        f"file {position} of {count}: {problem_line(problem)}"
        for problem in outcome.problems
    ]
    if outcome.ending is not None:
        lines.append(f"file {position} of {count}: {outcome.ending}")

    return lines


def dry_run_summary(position: int, count: int, outcome: DryRun) -> str:
    """The file's dry run as one stdout line: its position among the files, its records, its problems as dry_run_problems counts them, and the count per kind when a record problem is among them."""

    total = len(dry_run_problems(position, count, outcome))
    line = (
        f"file {position} of {count}: {outcome.records} record(s), {total} problem(s)"
    )
    kinds = Counter(problem.name for problem in outcome.problems)
    if not kinds:
        return line

    return line + ": " + ", ".join(f"{name} {kinds[name]}" for name in sorted(kinds))


def summary_of(report: BuildReport) -> list[str]:
    """The run on stdout: one line per source by its position among the input's sources, tier.yaml by its role, and the step after a build with the tier as given; the sources' names are the report's."""

    if not report.sources:
        return ["0 record(s), nothing written"]

    count = len(report.sources)
    lines = [
        f"source {position} of {count}: {counts.sessions_written} session(s) written, "
        f"{counts.sessions_present} already present, "
        f"{counts.trajectories_written} trajectory(ies) written, "
        f"{counts.trajectories_rewritten} rewritten, {counts.bytes_written} byte(s)"
        for position, counts in enumerate(report.sources.values(), 1)
    ]
    lines.append(f"{TIER_FILE}: in place")
    lines.append(
        f"next: {EMBED} {report.out_dir}, which fills each source's embeddings.parquet"
    )

    return lines

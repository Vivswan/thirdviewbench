"""The survey pass: the source's row groups through a worker pool, each row a Run and each Run a summary appended to disk as it arrives, then two passes settle the pool, a third read shortlists the best runs, and the outputs go under --out.

The parent holds at most one group's summaries in hand and one pending result's per worker, the hand
check's candidates of the kept sample, the group in hand and each pending result, and otherwise per-run integers, the
per-model solve rates, the per-task, per-session and per-repository keys the passes need, and the shortlist's
contenders by their keys, which grow with the run count and never with the text. Under a sibling companion it also
holds, until every row is read, the index of sibling texts the workers gathered and the runs that wait for it, which
one worker then finishes a group at a time: each row is read once, and a worker never reads another's rows. The
funnel and the shortlist are functions of the saved summaries, the tier table and the shortlist caps, so --refilter
runs the same passes over an earlier summaries.jsonl without the hub.
"""

import sys
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, Future
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from pathlib import Path

from thirdviewbench import code as code_pin
from thirdviewbench.code import PUBLIC_SIDE, SOURCES_SIDE
from thirdviewbench.contracts.atif import IndexLine
from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.survey.funnel import Funnel, Settings, Tagged
from thirdviewbench.contracts.survey.hub import DiskFiles, HubCommit
from thirdviewbench.contracts.survey.shortlist import ShortlistCaps
from thirdviewbench.data.audit.call.retry import Retry
from thirdviewbench.data.audit.call.tokens import REFERENCE, counter_of, tokenizer_name
from thirdviewbench.data.survey.outputs.atif_store import INDEX, index_line
from thirdviewbench.data.survey.outputs.outputs import (
    ARRIVED,
    ATIF,
    FUNNEL,
    LATE,
    LATE_INDEX,
    PUBLISHED,
    append,
    interleaved,
    publish,
    staged,
    write_json,
)
from thirdviewbench.data.survey.passes.settle import (
    Labels,
    disk_line,
    placed_sample,
    settle,
)
from thirdviewbench.data.survey.passes.shortlist import (
    DEFAULT_HAYSTACK,
    DEFAULT_TRAJECTORIES,
)
from thirdviewbench.data.survey.passes.slots import Rules
from thirdviewbench.data.survey.rules.rules import FUNNEL_ORDER
from thirdviewbench.data.survey.rules.tiers import TierTable, shipped_tiers
from thirdviewbench.data.survey.sources.declared import (
    Boundary,
    Ticket,
    declaration_of,
    primary_locations,
    recorded,
)
from thirdviewbench.data.survey.sources.formats.hub import (
    HubCost,
    agent_of,
    configure_hub,
    hub_cost,
    pinned_files,
    revision_of,
)
from thirdviewbench.data.survey.sources.holds import kept
from thirdviewbench.data.survey.sources.loader import detached
from thirdviewbench.data.survey.sources.records import (
    RowGroup,
    Siblings,
    Source,
    Waiting,
)
from thirdviewbench.data.survey.worker.pool import InProcess, worker_pool
from thirdviewbench.data.survey.worker.scrub import Replacements, read_replacements
from thirdviewbench.data.survey.worker.worker import (
    ENCODE_THREADS,
    Candidate,
    Done,
    Finish,
    Store,
    Work,
    finish_group,
    finished,
    read_group,
    smallest,
    tallied,
)

# The reference tokenizer, a tiktoken encoding name, the audit's.
DEFAULT_TOKENIZER = REFERENCE


# The longest context the reach check asks whole episodes to fill.
DEFAULT_REACH_TOKENS = 900_000


# Row groups read at once, one process each.
DEFAULT_WORKERS = 8


# Runs sampled for the hand check: the kept runs with the smallest keys under the seed, so the sample is exact for every reader, one that keeps a subset of a file's rows included.
DEFAULT_HAND_CHECK = 50


# The seed the hand check samples under, which salts each kept run's key.
DEFAULT_SEED = 0


type Plan = Sequence[tuple[RowGroup, int | None]]


@dataclass(frozen=True)
class Options:
    """One run's command line, and the code the command read once at its start on both sides: the public tree's, and the source's origin as the registries stamped it, which for a --sources-dir source carries the directory's code read at the load.

    A directory source thus never stands in a run's options without its code, and a public
    source's sources side is the public tree.
    """

    source: Source
    out: Path
    code: RunCode
    limit: int = 0
    tokenizer: str = DEFAULT_TOKENIZER
    reach_tokens: int = DEFAULT_REACH_TOKENS
    workers: int = DEFAULT_WORKERS
    hand_check: int = DEFAULT_HAND_CHECK
    seed: int = DEFAULT_SEED
    scrub_list: Path | None = None
    retry: Retry = field(default_factory=Retry)
    cache: Path | None = None
    hub_token: str | None = None
    shortlist: ShortlistCaps = field(
        default_factory=lambda: ShortlistCaps(
            trajectories=DEFAULT_TRAJECTORIES, haystack=DEFAULT_HAYSTACK
        )
    )
    tiers: TierTable = field(default_factory=shipped_tiers)
    sources_dirs: tuple[Path, ...] = ()

    @property
    def registry(self) -> str:
        """The registry the source came from, as every output names it."""

        return self.source.origin.registry


# The kind the planner's cut is excluded under: the rows of every listed group past --limit.
PAST_LIMIT = "past the limit"


@dataclass(frozen=True)
class Unit:
    """One row group the reader listed, as its ticket: the entry's position as the planner says it, and the rows to take of the group, all under None, the cap under --limit, none for a group past it."""

    ticket: Ticket
    place: str
    take: int | None

    @property
    def expected(self) -> int:
        """The rows the read of the group must account for: every row listed, or the cap."""

        return self.ticket.rows if self.take is None else self.take


@dataclass(frozen=True)
class Planned:
    """The planner's result: every group the reader listed, which the listing charged for whether read or not, each with the rows to take of it, and the candidates the listing left out, by kind."""

    units: list[Unit]
    left_out: dict[str, int]

    @property
    def read(self) -> list[Unit]:
        """The units a worker reads: every one with rows to take, in file order."""

        return [unit for unit in self.units if unit.take != 0]

    @property
    def past_limit(self) -> int:
        """The listed rows no worker reads under --limit: the planner's cut, excluded in the funnel under PAST_LIMIT."""

        return sum(unit.ticket.rows - unit.expected for unit in self.units)


def planned(source: Source, limit: int) -> Planned:
    """Every row group the reader listed, in entry order, with the rows to take of each: all, or under --limit the last group read capped so the rows add up to the limit and every later group left unread.

    Each primary entry is admitted by its stated kind, a file by the file rules, a folder or a
    glob by the folder rules, with no listing asked, and read by the reader through the plan's
    own boundary; a companion entry is the companion doors' to read, never a reader's, so the
    plan lists none. Under a cache each hub location goes through pinned_files first, which passes the
    registry's pinned commit through with no request, so the workers read what the planner
    listed. An entry the declaration skips or leaves out of its subsets is never listed. A
    candidate a reader leaves out while listing, a row outside its keep form or a folder with
    nothing to read, is counted under the reader's kind, excluded in the funnel. The plan builds
    the boundary from the source itself, so a caller outside survey() plans the same part.
    """

    boundary = Boundary.of(source)
    columns = boundary.columns_with_filters(source.columns)
    declared = boundary.declaration.entries
    pinned = pinned_files([entry.path for entry in declared])
    entries = [
        entry.model_copy(update={"path": path})
        for entry, path in zip(declared, pinned, strict=True)
    ]
    listed: list[tuple[Ticket, str]] = []
    for position, entry in enumerate(entries, 1):
        if entry.repository == "companion":
            continue

        place = f"location {position} of {len(entries)}"
        with boundary.positioned(place):
            if boundary.admits_entry(entry):
                groups = source.reader.groups(boundary, entry.path, columns)
                listed.extend(
                    (boundary.ticket_of(position, group), place) for group in groups
                )

    if limit == 0:
        return Planned(
            [Unit(ticket, place, None) for ticket, place in listed], boundary.tally
        )

    units = []
    left = limit
    for ticket, place in listed:
        if left <= 0:
            units.append(Unit(ticket, place, 0))
            continue

        take = min(ticket.rows, left)
        units.append(Unit(ticket, place, None if take == ticket.rows else take))
        left -= take

    return Planned(units, boundary.tally)


def works_of(options: Options, listed: Replacements) -> tuple[list[Work], Planned]:
    """One Work per row group with rows to take, and the plan whole."""

    planning = planned(options.source, options.limit)
    works = [
        Work(
            source=detached(options.source),
            ticket=unit.ticket,
            limit=unit.take,
            tokenizer=options.tokenizer,
            scaffold=options.source.replacements,
            listed=listed,
            retry=options.retry,
            hand_check=options.hand_check,
            seed=options.seed,
            cache=options.cache,
            hub_token=options.hub_token,
            user_agent=agent_of(options.code),
            registry=options.registry,
        )
        for unit in planning.read
    ]

    return works, planning


def in_order[Item, Result](
    executor: Executor,
    task: Callable[[Item], Result],
    items: Sequence[Item],
    window: int,
) -> Iterator[Result]:
    """Each item's result in the items' order, at most `window` of them submitted ahead of the one consumed, so finished results never pile up in the parent beyond the window."""

    pending: deque[Future[Result]] = deque()
    position = 0
    while position < len(items) or pending:
        while position < len(items) and len(pending) < window:
            pending.append(executor.submit(task, items[position]))
            position += 1

        yield pending.popleft().result()


def sides_pinned(options: Options) -> dict[str, RunCode]:
    """Both sides of the code as the command read them at its start, the public tree's first: the sources side is the pinned directory's code, or the public code again for a public source, whose module came from the public tree."""

    pinned = options.source.origin.pinned_dir
    sources = options.code if pinned is None else pinned.code

    return {PUBLIC_SIDE: options.code, SOURCES_SIDE: sources}


def sides_now(options: Options) -> dict[str, RunCode]:
    """Both sides read again now, each by the reader the command pinned it with, so a third side tomorrow is one more entry here and in sides_pinned.

    Raises:
        CodeError: a side cannot be read now: the public tree or the directory is dirty, outside git, or git could not answer, by the kind.
    """

    public = code_pin.code_of()
    pinned = options.source.origin.pinned_dir
    if pinned is None:
        return {PUBLIC_SIDE: public, SOURCES_SIDE: public}

    return {
        PUBLIC_SIDE: public,
        SOURCES_SIDE: code_pin.directory_code(pinned.folder, pinned.position),
    }


def settings_of(options: Options) -> Settings:
    """Every flag value of the run, the replacement list by its file name alone."""

    scrub_list = None
    if options.scrub_list is not None:
        scrub_list = options.scrub_list.name

    return Settings(
        limit=options.limit,
        tokenizer=options.tokenizer,
        reach_tokens=options.reach_tokens,
        workers=options.workers,
        hand_check=options.hand_check,
        seed=options.seed,
        retries=options.retry.retries,
        backoff=options.retry.backoff,
        backoff_cap=options.retry.cap,
        scrub_list=scrub_list,
    )


def accounted(unit: Unit, done: Done) -> None:
    """Holds the read of a unit to its listing: as many rows as the planner expected of the group, each a run, a counted exclusion or a run waiting for its sibling opener.

    Raises:
        ValueError: the read accounted for fewer rows, or more, than the unit listed, said by the file's position, the group's index and the figure, never a row.
    """

    read = len(done.summaries) + sum(done.excluded.values()) + len(done.waiting)
    place = f"{unit.place} group {unit.ticket.index}"
    if read < unit.expected:
        raise ValueError(f"{place}: rows unaccounted for: {unit.expected - read}")

    if read > unit.expected:
        raise ValueError(f"{place}: rows beyond the listing: {read - unit.expected}")


def index_lines(done: Done, before: int) -> list[IndexLine]:
    """One index line per run the group summarized now, each at its position in the survey's order: the runs before the group, then the group's rows in order, a run that waits keeping its place for the late pass."""

    positions = [before + offset for offset, now in enumerate(done.order, 1) if now]

    return [
        index_line(digest, summary, position)
        for digest, summary, position in zip(
            done.hashes, done.summaries, positions, strict=True
        )
    ]


def late_index_lines(finish: Finish, done: Done) -> list[IndexLine]:
    """One index line per run of the group that waited, each at the place its row kept in the survey's order."""

    positions = [
        finish.before + offset for offset, now in enumerate(finish.order, 1) if not now
    ]

    return [
        index_line(digest, summary, position)
        for digest, summary, position in zip(
            done.hashes, done.summaries, positions, strict=True
        )
    ]


def late_pass(
    pool: Executor,
    finishes: Sequence[Finish],
    staging: Path,
    store: Path,
    options: Options,
    started: float,
) -> tuple[list[Candidate], int]:
    """The runs that waited, opened once every row is read and the index of sibling texts is whole: one group's at a time, in the plan's order, their summaries and their index lines into files of their own, interleaved into the arrived ones after.

    Returns:
        The hand check candidates the late runs bring, at most `hand_check` of them, and the count of runs opened late.
    """

    candidates: list[Candidate] = []
    count = 0
    with (
        (staging / LATE).open("w", encoding="utf-8") as late_sink,
        (store / LATE_INDEX).open("w", encoding="utf-8") as late_index,
    ):
        late = in_order(pool, finish_group, finishes, options.workers)
        for finish, done in zip(finishes, late, strict=True):
            finished(finish, done)
            append(late_sink, done.summaries)
            append(late_index, late_index_lines(finish, done))
            candidates = smallest([*candidates, *done.hand_check], options.hand_check)
            count += len(done.summaries)
            opened = sum(1 for summary in done.summaries if summary.companion)
            print(
                f"row group {finish.work.ticket.index}: {opened} runs opened from "
                f"their siblings, {len(done.summaries) - opened} with none, "
                f"{round(time.monotonic() - started)} s so far",
                file=sys.stderr,
            )

    return candidates, count


def executor_of(options: Options) -> AbstractContextManager[Executor]:
    """The groups' executor: a pool of spawned workers for two or more, this process alone for one, where a pool would spend more starting than reading."""

    if options.workers == 1:
        return InProcess()

    return worker_pool(options.workers, options.sources_dirs)


def survey_under(
    options: Options,
    works: list[Work],
    planning: Planned,
    staging: Path,
    started: float,
    planning_cost: HubCost,
    revision: HubCommit | DiskFiles,
) -> Funnel:
    """The survey's work under its staging folder: the groups through the pool, or through this process under one worker, each read held to its listing, the two passes, both sides of the code read again, the publish.

    The workers spawned for the pool imported the public tree and the sources directory as they
    stood then, so a side that moved since the start leaves two versions in one run: the funnel is
    refused by the side and nothing is published.

    Args:
        options: the run's options.
        works: one per unit of the plan with rows to take, in the plan's order.
        planning: every row group the planner listed, with the rows to take of each.
        staging: this run's staging folder.
        started: the run's start on the monotonic clock.
        planning_cost: what the planning cost at the hub, the footer reads and under a cache the fills.
        revision: the upstream the source's files name, as funnel.json records it.

    Raises:
        ValueError: a unit's read accounted for other than the rows it listed, by the file's position, the group and the figure.
    """

    sampled: list[Candidate] = []
    runs = 0
    cost = planning_cost
    excluded = dict(planning.left_out)
    if planning.past_limit:
        tallied(excluded, PAST_LIMIT, planning.past_limit)
    store = staging / ATIF
    store.mkdir()
    works = [replace(work, store=Store(store, options.code)) for work in works]
    with (
        (staging / ARRIVED).open("w", encoding="utf-8") as sink,
        (store / INDEX).open("w", encoding="utf-8") as index,
        executor_of(options) as pool,
    ):
        siblings = Siblings()
        held: list[tuple[Work, tuple[Waiting, ...], int, tuple[bool, ...]]] = []
        orders: list[tuple[bool, ...]] = []
        positioned = 0
        results = in_order(pool, read_group, works, options.workers)
        for unit, work, done in zip(planning.read, works, results, strict=True):
            accounted(unit, done)
            append(sink, done.summaries)
            append(index, index_lines(done, positioned))
            sampled = smallest([*sampled, *done.hand_check], options.hand_check)
            cost = cost + done.cost
            runs += len(done.summaries)
            for kind, count in done.excluded.items():
                tallied(excluded, kind, count)
            siblings.merge(done.gathered)
            orders.append(done.order)
            if done.waiting:
                held.append((work, done.waiting, positioned, done.order))
            positioned += len(done.order)
            print(
                f"row group {work.ticket.index}: {len(done.summaries)} runs, "
                f"{round(time.monotonic() - started)} s so far",
                file=sys.stderr,
            )

        finishes = [
            Finish(work, waiting, siblings, before, order)
            for work, waiting, before, order in held
        ]
        late_candidates, late_runs = late_pass(
            pool, finishes, staging, store, options, started
        )
        sampled = smallest([*sampled, *late_candidates], options.hand_check)
        runs += late_runs

    if finishes:
        interleaved(staging / ARRIVED, staging / LATE, orders)
        interleaved(store / INDEX, store / LATE_INDEX, orders)
    else:
        (staging / LATE).unlink()
        (store / LATE_INDEX).unlink()

    settling, reach = settle(
        staging / ARRIVED,
        staging,
        placed_sample([candidate.record for candidate in sampled]),
        Labels(options.source.name, options.registry, options.source.pillar),
        tokenizer_name(options.tokenizer),
        options.reach_tokens,
        options.shortlist,
        Rules(options.tiers, options.source.grading),
    )
    (staging / ARRIVED).unlink()

    sides = sides_pinned(options)
    funnel = Funnel(
        source=options.source.name,
        registry=options.registry,
        adapter_version=options.source.version,
        revision=revision,
        declared=recorded(options.source),
        settings=settings_of(options),
        tiers=options.tiers.ran,
        runs_in=runs,
        grading=options.source.grading,
        after=settling.after,
        runs_out=settling.after[FUNNEL_ORDER[-1]],
        end_kinds=settling.end_kinds,
        tagged=Tagged(**settling.tagged),
        problems=settling.problems,
        answer_placements=settling.answer_placements,
        facts=settling.facts,
        excluded=excluded,
        row_groups_read=len(works),
        row_groups_listed=len(planning.units),
        bytes_read=cost.fetched,
        bytes_cached=cost.cached,
        bytes_listed=sum(unit.ticket.bytes for unit in planning.units),
        hub_retries=cost.retried,
        wall_seconds=round(time.monotonic() - started, 1),
        refiltered=False,
        code=sides[PUBLIC_SIDE],
        sources_code=sides[SOURCES_SIDE],
    )
    code_pin.refuse_moved("survey", sides, sides_now(options))
    write_json(staging / FUNNEL, funnel)
    publish(options.out, staging, PUBLISHED)
    print(disk_line(reach), file=sys.stderr)

    return funnel


def survey(options: Options) -> Funnel:
    """Survey the source: every planned row group read in a worker process, or in this one under one worker, its summaries appended to disk as they arrive, the two passes over that file, the shortlist, the outputs published together with funnel.json last.

    Under one worker the process's holds (sources/holds.py: the companion listings and tables, the
    hub's trees, folder listings, clients, configuration and cost counters) are the call's own and
    go back as found when it ends, as a pool's workers leave the parent's untouched.

    Returns:
        The funnel, as written to funnel.json.

    Raises:
        OSError: a file under --out or the replacement list cannot be read or written, the cache root cannot be written or is full, or the hub refused or failed past the retries.
        ValueError: a hub location of the source names no commit, the replacement list is malformed, a column is not in a file, or the tokenizer is no encoding tiktoken knows.
            A reader that yielded other than the rows it listed of a group, the difference not excluded by kind, is refused by the file's position, the group and the figure.
            A row the adapter refuses is an empty run carrying the kind, never a refusal of the survey's.
        BrokenProcessPool: a worker process died mid-group.
        StoppedError: SIGINT or SIGTERM arrived under the stop convention (stopping.py), the workers terminated.
        CodeError: a side of the code moved under the run, or cannot be read again at its end, by the side or the kind; nothing published.
    """

    if options.workers != 1:
        return surveyed(options)

    with kept():
        return surveyed(options)


def surveyed(options: Options) -> Funnel:
    """The survey's body, whatever holds it runs under: the hub configured, the plan, the work under the staging folder."""

    started = time.monotonic()
    revision = revision_of(primary_locations(declaration_of(options.source)))
    configure_hub(
        options.retry,
        cache=options.cache,
        token=options.hub_token,
        user_agent=agent_of(options.code),
    )
    counter_of(options.tokenizer, ENCODE_THREADS)
    listed: Replacements = ()
    if options.scrub_list is not None:
        listed = read_replacements(options.scrub_list)

    before = hub_cost()
    works, planning = works_of(options, listed)
    planning_cost = hub_cost() - before
    print(
        f"{len(works)} row group(s), {sum(work.ticket.bytes for work in works)} bytes to read",
        file=sys.stderr,
    )

    with staged(options.out) as staging:
        return survey_under(
            options, works, planning, staging, started, planning_cost, revision
        )

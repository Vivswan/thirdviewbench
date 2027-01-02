"""The drafting run: the sessions under the input counted and the cost estimated before the first paid call, then drafted --workers at a time, each kept one reaching the records file as the writer's record as its session ends.

The part takes the file's place at the first session's end and every later line appends to the
file itself, each synced as its session ends, so a kill loses nothing that ended; the old records
file stays in place if the run stops or fails before the first session ends. The report sits
beside the file, written at the start with the settings and again at the end.
"""

import contextlib
import secrets
import threading
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import NamedTuple

from thirdviewbench.arguments import GivenFile
from thirdviewbench.contracts.audit import RefusedLog
from thirdviewbench.contracts.build import Queued
from thirdviewbench.contracts.draft import DraftPrompts
from thirdviewbench.contracts.root import (
    SessionId,
)
from thirdviewbench.data.audit.call.parallel import (
    Ended,
    Pressure,
    Ramp,
    in_flight,
    say,
)
from thirdviewbench.data.audit.call.retry import Called, RunHold
from thirdviewbench.data.audit.walk.walk import Aside
from thirdviewbench.data.build.draft.candidates import (
    CandidatesWrite,
    appended,
    candidates_file,
    terminated,
)
from thirdviewbench.data.build.draft.census import (
    Cursor,
    Pull,
    Started,
    Tallied,
    chosen,
    prepared,
    records_read,
    started,
    unread_report,
    within_budget,
)
from thirdviewbench.data.build.draft.cost import (
    cost_lines,
)
from thirdviewbench.data.build.draft.input import (
    Intake,
    Session,
    sessions_in,
)
from thirdviewbench.data.build.draft.ledger import Ledger
from thirdviewbench.data.build.draft.options import (
    CAP_SUFFIX,
    RAMP_FLOOR,
    Options,
    SessionKey,
    Version,
    key_of,
    tier_facts_of,
)
from thirdviewbench.data.build.draft.pipeline import (
    Drafted,
    Outcome,
    StageOf,
    draft_session,
    oversize_drop,
)
from thirdviewbench.data.build.draft.records import (
    Cost,
    DraftedSession,
    Dropped,
    Failed,
    RefusedSession,
    Report,
    Settings,
    StackedSession,
    identity,
)
from thirdviewbench.data.build.draft.sidecar import (
    SidecarWrite,
    appended_sidecar,
    sidecar_file,
    sidecar_terminated,
)
from thirdviewbench.data.build.draft.stages import (
    Limits,
    Stage,
)
from thirdviewbench.data.build.draft.staging import staged_session
from thirdviewbench.data.build.draft.writer import (
    RecordsWrite,
    counted_lines,
    drops_words,
    picks_lines,
    read_back,
    read_or_refused,
    write_report,
)
from thirdviewbench.readers.needles import Needles


def pressure_of(outcome: Outcome) -> Pressure | None:
    """What the outcome says of the route: each call's own word as it ends, one call of the ramp's window; a session's end, a pause begun, a worker run that died or a problem seen no call."""

    if isinstance(outcome, Called):
        return outcome.pressure

    return None


def plan(options: Options) -> Report:
    """Count what a run would do, sending nothing and writing nothing: the sessions under the input, the ones done, the ones selected, and the estimate.

    Raises:
        StaleGeneratedError: a schema module under generated/ is missing or behind the contracts.
        ValueError: the records file holds a line drafted under other settings.
    """

    begun = options.clock.now()
    before = prepared(options, dry_run=True)
    done = read_or_refused(
        options, lambda whole: records_read(options, before, whole), None
    )
    run = started(options, before, done, dry_run=True)
    lines = read_or_refused(
        options, lambda whole: counted_lines(options.out, whole), None
    )

    return run.report(
        Tallied(tier_facts_of(options, run.settings.queues), before.needles),
        Cost(models={}),
        options.clock.now() - begun,
        lines,
    )


def stacked_of(session: Session) -> StackedSession:
    """A session line, a haystack pick's or any pick's under --sessions-only: the session under its source with where it was picked from, no trajectory."""

    if session.picked is None:
        raise ValueError("a session with no provenance cannot be stacked")

    return StackedSession(
        source=session.source,
        session_sha256=session.id,
        run=session.run,
        boilerplate_lines=session.seen.lines,
        picked=session.picked,
    )


def session_work(
    session: Session,
    stop: threading.Event,
    settings: Settings,
    prompts: DraftPrompts,
    stage_of: StageOf,
    attempt: str,
    needles: Needles | None,
) -> Iterator[Outcome]:
    """One session's outcomes: the drafting of a session the pipeline drafts, the one line of a pick written with no call, a haystack pick's or every pick's under --sessions-only, or the drop of a session over the budget, with no call.

    Raises:
        ValueError: a session to draft under no models, which the options refuse before any session.
    """

    if not session.drafted:
        yield Drafted(stacked_of(session), [])
        return

    if session.oversize:
        # Caught at the budget: the session ends dropped before any call, its line the sidecar's through the one write path.
        yield Drafted(oversize_drop(session, "budget", None, needles), [])
        return

    yield from draft_session(
        session, stop, settings, prompts, stage_of, attempt, needles
    )


def stage_of(options: Options, settings: Settings, limits: Limits) -> StageOf:
    """The stage every session of the run is drafted on, given the session's own stop and id: the scripts, the models on their groups, the window, the retries, the clock, the run's hold and the ledger, shared by all; the session's id on every send."""

    models = options.models()

    def staged(stop: threading.Event, session: SessionId) -> Stage:
        if models is None:
            raise ValueError("a session to draft under no models")

        return Stage(
            scripts=options.scripts,
            models=models,
            window=settings.window,
            retry=options.retry,
            clock=options.clock,
            run_hold=limits.run_hold,
            stop=stop,
            ledger=limits.ledger,
            session=session,
        )

    return staged


@dataclass
class Consumption:
    """Every bucket's cursor under one lock: the walk thread pulls the next item and the writing thread takes each session's end, each waking the other.

    Attributes:
        cursors: the buckets' cursors, in the artifact's order, the order a free slot is looked for in.
        limit: the items this run pulls at most over every bucket, None for no cap.
        condition: the lock over the cursors, notified at every session's end and at the stop.
    """

    cursors: list[Cursor]
    limit: int | None
    condition: threading.Condition = field(default_factory=threading.Condition)

    @property
    def pulled(self) -> int:
        """The items pulled this run over every bucket."""

        return sum(cursor.pulled for cursor in self.cursors)

    @property
    def flying(self) -> bool:
        """Whether any bucket has an item in flight, whose end may make room."""

        return any(cursor.in_flight for cursor in self.cursors)

    def next_item(self, stop: threading.Event) -> tuple[Cursor, Pull] | None:
        """The next item some bucket pulls, the first bucket with room in the artifact's order, waited for while every bucket is full in flight; None once the run stops, the limit is reached, or no bucket will pull again."""

        with self.condition:
            while not stop.is_set():
                if self.limit is not None and self.pulled >= self.limit:
                    return None

                cursor = next((c for c in self.cursors if c.room), None)
                if cursor is not None:
                    return cursor, cursor.pull()

                if not self.flying:
                    return None

                self.condition.wait()

            return None

    def took(
        self,
        cursor: Cursor,
        result: DraftedSession | Dropped | Failed | RefusedSession,
        item: Queued,
    ) -> None:
        """Hand a pulled item's end to the bucket that pulled it, under the item's own identity."""

        with self.condition:
            cursor.took(result, item)

    def settled(self, cursor: Cursor) -> None:
        """Free a pulled item's slot in the bucket that pulled it and wake the walk, which may pull the next."""

        with self.condition:
            cursor.settled()
            self.condition.notify_all()


@dataclass(frozen=True)
class Pulled:
    """One pulled item in flight: its session, and the cursor that pulled it, so its end settles on that bucket by construction, whichever other bucket names the same session."""

    session: Session
    cursor: Cursor
    item: Queued

    @property
    def id(self) -> str:
        """The session's id, which names it on stderr as the flight asks."""

        return self.session.id


class Waking(threading.Event):
    """The walk's stop event, which also wakes a walk waiting for a bucket's room, so the walk ends with the run instead of waiting on."""

    def __init__(self, condition: threading.Condition) -> None:
        super().__init__()
        self.condition = condition

    def set(self) -> None:
        """Set the event and wake every waiter on the condition."""

        super().set()
        with self.condition:
            self.condition.notify_all()


def fetched(
    options: Options,
    run: Started,
    key: SessionKey,
    version: Version,
    stop: threading.Event,
) -> Generator[Aside, None, Session | RefusedSession]:
    """The pulled item's session, read again through the door from the one log it stood in, in the version the census chose, or refused: changed since the census, both hashes in their fields, or not found again.

    A shorter copy the census saw passes in silence. A log refused is handed on at its place
    among the logs the census walked, and a notice as it came.
    """

    found = None
    changed = None
    handed_out = sessions_in(
        [version.log],
        options.scripts.sessions,
        options.logs(),
        options.retry,
        options.clock,
        stop,
        Intake(run.scrub, run.counter, run.done.needles),
    )
    for handed in handed_out:
        if isinstance(handed, RefusedSession):
            continue

        if isinstance(handed, RefusedLog):
            # The one-log read counts its log as the first of one; the lines name it by its place among every log the census walked.
            yield handed.model_copy(
                update={"log": version.log.ordinal, "under": version.log.under}
            )
            continue

        if not isinstance(handed, Session):
            yield handed
            continue

        # The one mouth every door's sessions pass: the re-read log under the run's cut, as the census saw it.
        read = within_budget(handed, options, run.counter)
        if key_of(read) != key:
            continue

        if read.id == version.session:
            found = read
        elif read.id not in run.census.seen[key]:
            changed = read.id

    if found is not None:
        return found

    source_id = identity(key[1], run.done.needles)
    source = identity(key[0], run.done.needles)
    if changed is not None:
        return RefusedSession(
            source_id=source_id,
            source=source,
            reason="changed since the census",
            before=version.session,
            after=changed,
        )

    return RefusedSession(
        source_id=source_id,
        source=source,
        reason="not found again after the census",
    )


def queued(
    options: Options, run: Started, consumption: Consumption, stop: threading.Event
) -> Generator[Pulled | Aside]:
    """The walk the flight pulls from: the next item some bucket pulls, as the flight has room, its session read again from its log and handed on with the cursor that pulled it.

    An item refused when read again is taken as that bucket's end, so the next is pulled.
    """

    while True:
        pulled = consumption.next_item(stop)
        if pulled is None:
            return

        cursor, pull = pulled
        if pull.staged is None:
            version = run.census.versions[pull.key]
            found = yield from fetched(options, run, pull.key, version, stop)
        else:
            found = staged_session(pull.staged, run.counter, run.done.needles)
            if isinstance(found, Session):
                found = within_budget(found, options, run.counter)
        if isinstance(found, Session):
            yield Pulled(found, cursor, pull.item)
            continue

        consumption.took(cursor, found, pull.item)
        consumption.settled(cursor)


def work_of(
    drafting: Callable[[Session, threading.Event], Iterator[Outcome]],
) -> Callable[[Pulled, threading.Event], Iterator[Outcome]]:
    """The flight's work over a pulled item: the session's drafting, the cursor riding along untouched."""

    def work(pulled: Pulled, stop: threading.Event) -> Iterator[Outcome]:
        return drafting(pulled.session, stop)

    return work


def taken(consumption: Consumption, pulled: Pulled, outcome: Outcome | Ended) -> None:
    """Hand a pulled item's end to the bucket that pulled it: the result as it comes, and the slot freed once the session's thread is over."""

    if isinstance(outcome, Drafted):
        consumption.took(pulled.cursor, outcome.result, pulled.item)
    elif isinstance(outcome, Ended):
        consumption.settled(pulled.cursor)


def ramp_of(options: Options) -> Ramp:
    """The run's ramp: from --ramp-start, held between the floor and --workers, up to the ceiling --workers, the floor 4 or --workers if lower, its windows on the run's clock.

    One session at a time under --sessions-only, which makes no call. The cap file is the one
    --cap-file names, else the records file's name with .cap beside it.
    """

    workers = 1 if options.sessions_only else options.workers
    floor = min(RAMP_FLOOR, workers)
    cap_file = options.cap_file
    if cap_file is None:
        cap_file = Path(options.out.path).with_suffix(CAP_SUFFIX)

    return Ramp(
        start=max(floor, min(options.ramp_start, workers)),
        floor=floor,
        ceiling=workers,
        now=options.clock.now,
        cap_file=cap_file,
    )


class Sinks(NamedTuple):
    """The three writers beside --out a session's end goes to: the records file's one write path, the candidates log and the dropped-sessions sidecar."""

    records: RecordsWrite
    candidates: CandidatesWrite
    drops: SidecarWrite


def queued_under(
    options: Options,
    run: Started,
    tallied: Tallied,
    ledger: Ledger,
    sinks: Sinks,
    attempt: str,
    ramp: Ramp,
) -> None:
    """The flight over the queues: every bucket pulled in parallel, --workers sessions at a time, each outcome taken by the one writing thread, a kept line through the file's one write path and a drop to the sidecar beside it."""

    consumption = Consumption(list(run.cursors), options.limit)
    walk_stop = Waking(consumption.condition)
    sessions = queued(options, run, consumption, walk_stop)
    work = partial(
        session_work,
        settings=run.settings,
        prompts=run.prompts,
        stage_of=stage_of(options, run.settings, Limits(RunHold(), ledger)),
        attempt=attempt,
        needles=run.done.needles,
    )
    flight = in_flight(sessions, work_of(work), pressure_of, ramp, walk_stop)

    # The flight closes first, so its walk thread is done with the walk before the walk is closed.
    with contextlib.closing(sessions), contextlib.closing(flight):
        for handed in flight:
            if isinstance(handed, tuple):
                pulled, outcome = handed
                ended = tallied.take(pulled.session, outcome, *sinks, pulled.item)
                taken(consumption, pulled, ended)
            else:
                tallied.aside(handed, run.census.refused)


def say_buckets(report: Report) -> None:
    """Say each bucket's line by its position and counts, under the queues door, before the run's line."""

    for position, bucket in enumerate(report.buckets, 1):
        say(
            f"bucket {position} of {len(report.buckets)}: {len(bucket.kept)} of "
            f"{bucket.quota} kept, {sum(bucket.dropped.values())} dropped, {len(bucket.failed)} "
            f"failed, {len(bucket.refused)} refused, {len(bucket.unmatched)} unmatched, "
            f"position {bucket.position} of {bucket.length}, short {bucket.shortfall}"
        )


def run_line(report: Report) -> str:
    """The run's last line: its ends and its wall time."""

    return (
        f"run: {len(report.kept)} kept, {report.drops()} dropped, "
        f"{len(report.failed)} failed, {len(report.refused_sessions)} refused, "
        f"{len(report.refused)} log(s) refused, {len(report.holds)} hold(s), "
        f"{report.seconds / 60:.1f} min"
    )


def drafted_under(
    options: Options,
    run: Started,
    tallied: Tallied,
    changed: dict[SessionKey, str],
    ledger: Ledger,
    sinks: Sinks,
    attempt: str,
    ramp: Ramp,
) -> None:
    """The second pass and the flight: the selected sessions drafted --workers at a time, every call authorized in the ledger, each outcome taken by the one writing thread into the three `sinks` beside --out.

    A kept line goes into the records file's part, every candidate into the candidates file,
    and a drop into the sidecar.

    Under --sessions-only there is no call to overlap, so the sessions go one at a time and
    the lines keep the picks' order, whatever --workers says.
    """

    if run.door.queues is not None:
        queued_under(options, run, tallied, ledger, sinks, attempt, ramp)
        return

    walk_stop = threading.Event()
    sessions = chosen(
        options,
        run.census,
        run.selected,
        changed,
        run.scrub,
        run.counter,
        walk_stop,
        run.door,
    )
    work = partial(
        session_work,
        settings=run.settings,
        prompts=run.prompts,
        stage_of=stage_of(options, run.settings, Limits(RunHold(), ledger)),
        attempt=attempt,
        needles=run.done.needles,
    )
    flight = in_flight(sessions, work, pressure_of, ramp, walk_stop)

    # The flight closes first, so its walk thread is done with the walk before the walk is closed.
    with contextlib.closing(sessions), contextlib.closing(flight):
        for handed in flight:
            if isinstance(handed, tuple):
                session, outcome = handed
                tallied.take(session, outcome, *sinks)
            else:
                tallied.aside(handed, run.census.refused)


@contextlib.contextmanager
def appended_logs(out: GivenFile) -> Generator[tuple[CandidatesWrite, SidecarWrite]]:
    """The two append-only logs beside the records file, the candidates and the drops, each held to the records file's folder, ended at a line a cut run left and opened for appending, both closed on every path out.

    Raises:
        FileRefusalError: either log is a folder, a link out of the folder, tracked by git, or one file with another of the four.
        OSError: the system refused a read, an open or a write, placed as the log it refused.
    """

    candidates = candidates_file(out)
    sidecar = sidecar_file(out)
    terminated(candidates)
    sidecar_terminated(sidecar.path, drops_words(out))
    # Entered left to right, so a sidecar open the system refuses closes the candidates log on the way out.
    with (
        contextlib.closing(appended(candidates)) as log,
        contextlib.closing(appended_sidecar(out, sidecar.path)) as drops,
    ):
        yield log, drops


def settled(options: Options, report: Report) -> None:
    """The end of a run over the picks: the count line, and unless --limit capped the run, the refusal of a list whose lines and problems do not add up to its picks, after the report is written.

    Raises:
        ValueError: a list short beyond its recorded problems, each said by its figures first.
    """

    if report.picks is None:
        return

    counted, short = picks_lines(report.picks)
    say(counted)
    if options.limit is not None or not short:
        return

    for line in short:
        say(line)
    raise ValueError("the lines and the problems do not add up to the picks")


def draft(options: Options) -> Report:
    """Draft the selected sessions --workers at a time, each kept session written as the writer's record and made durable as it ends, and say the measured cost last.

    The report beside the file is written first with the settings and the estimate, and again
    when the run ends, however it ends. Under the picks input a line of no current pick is
    dropped by one rewrite of the file once the run has drafted, the kept lines and the new ones
    written together through the file's one write path; a refusal before then, the estimate's
    over --max-calls among them, leaves the file and its report as they were, but a records file
    the run cannot read whole is refused before any write with the file untouched and its report
    saying so: interrupted, the read's kind and no counts. A failure inside a write leaves the
    file as it was before the first session ended, or holding every session that ended, the line
    the failure cut taken back; a stop between sessions, the interrupt or the cap, lands the
    rewrite all the same; and the report still records the calls paid and the lines as the file
    holds them.

    A session a call the route never answered, or a worker that died on it past the retries, gets
    no line: it is listed in the report and on stderr, and a rerun drafts it again. A session
    dropped, as too thin or for the sidecar's other reasons, is one line of the sidecar beside
    the records file, which a rerun reads with the file and asks no more, under every door. A
    call the route holds, a Retry-After past --backoff-cap, pauses every session once until that
    time. Every selected session ends in exactly one of kept,
    dropped, failed or refused when the run runs to its end; a run that ends early, on the user's
    interrupt or a worker's own failure, writes its report marked interrupted with what ended
    before. The report is per run: earlier runs' lines are the records file's, counted in done.

    Raises:
        StaleGeneratedError: a schema module under generated/ is missing or behind the contracts.
        ValueError: the report beside the records file says they were drafted under other settings, is missing, or is outside its contract, each before any call.
        WorkerError: a worker exited on its usage, or the sessions worker failed outside any log or died past the retries, once the sessions in flight ended, every line appended before it standing for a rerun to resume after.
    """

    begun = options.clock.now()
    # Refused before the census and the first report write, so an aliased output is never written to.
    candidates_file(options.out)
    sidecar_file(options.out)
    before = prepared(options, dry_run=False)
    done = read_or_refused(
        options,
        lambda whole: records_read(options, before, whole),
        lambda kind: unread_report(before, options.clock.now() - begun, kind),
    )
    run = started(options, before, done, dry_run=False)
    tallied = Tallied(tier_facts_of(options, run.settings.queues), before.needles)
    lines = read_or_refused(
        options,
        lambda whole: counted_lines(options.out, whole),
        lambda kind: run.report(
            tallied,
            Cost(models={}),
            options.clock.now() - begun,
            None,
            interrupted=True,
            unread=kind,
        ),
    )
    report = run.report(tallied, Cost(models={}), options.clock.now() - begun, lines)
    write_report(options.out, report)
    if not run.selected and not run.done.redone and not run.done.torn:
        if run.door.queues is not None:
            say_buckets(report)
            say(run_line(report))
        settled(options, report)
        return report

    changed: dict[SessionKey, str] = {}
    ledger = Ledger(options.max_calls)
    # The run's token on every candidate line it writes, so a reader of the log tells this attempt's lines from an earlier attempt's beside them.
    attempt = secrets.token_hex(4)
    write = RecordsWrite(options.out, run.done.kept, run.done.torn)
    # The ramp exists once sessions fly: a run that only rewrites the file records none.
    ramp: Ramp | None = None
    whole = False
    whole_write = False
    try:
        with write:
            if run.selected:
                ramp = ramp_of(options)
                with appended_logs(options.out) as (log, drops):
                    sinks = Sinks(write, log, drops)
                    drafted_under(
                        options, run, tallied, changed, ledger, sinks, attempt, ramp
                    )
        whole = True
    finally:
        # The sends were paid whatever the file's fate: the write ends on every path, then the report reads the file back and records them, then any refusal goes on.
        try:
            whole_write = write.finish()
        finally:
            measured = ledger.cost()
            # Under the queues door a pulled item's refusal is its cursor's; the walk-order door's unreached list has no item there.
            unreached = whole and run.door.queues is None
            refused_sessions = run.unreached(tallied, changed) if unreached else []
            seconds = options.clock.now() - begun
            # The file may be complete, but the report never claims counts it did not read back.
            lines = read_or_refused(
                options,
                lambda whole: read_back(options, write, whole_write, whole),
                lambda kind: run.report(
                    tallied,
                    measured,
                    seconds,
                    None,
                    refused_sessions,
                    interrupted=True,
                    unread=kind,
                    ramp=ramp,
                ),
            )

            report = run.report(
                tallied,
                measured,
                seconds,
                lines,
                refused_sessions,
                interrupted=not (whole and whole_write),
                ramp=ramp,
            )
            write_report(options.out, report)

    if not run.selected:
        settled(options, report)
        return report

    for line in cost_lines("cost", measured):
        say(line)
    say_buckets(report)
    say(run_line(report))
    settled(options, report)

    return report

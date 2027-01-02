"""The audit pass: the sessions under the paths, several in flight at once, each turn's find call through the classify call in two phases, one record per turn appended as it completes."""

import contextlib
import os
import threading
from collections import Counter
from collections.abc import Collection, Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import IO

from thirdviewbench import code as code_pin
from thirdviewbench.arguments import placed_at
from thirdviewbench.client import credentials_of
from thirdviewbench.code import PUBLIC_SIDE
from thirdviewbench.contracts.audit import (
    AfterSpan,
    AuditRecord,
    Call,
    CallFailure,
    Chosen,
    Counts,
    FailedTurn,
    ListedUnits,
    Plan,
    RefusedLog,
    RouteFailure,
    Run,
    SupersededTurn,
    Voided,
    WorkerFailure,
)
from thirdviewbench.contracts.audit import (
    Answered as RecordedAnswer,
)
from thirdviewbench.contracts.calibration import Unit as ListedUnit
from thirdviewbench.contracts.classify import (
    Answer,
    ChoiceAnswer,
    Classification,
    ClassifyPrompts,
    ClassifyRequest,
    Hold,
    PredicateAnswer,
)
from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.refusal import Place, file_place, line_place, refuse
from thirdviewbench.contracts.root import GroupName
from thirdviewbench.contracts.sessions import (
    READER_RULE,
    ApiErrorSkipped,
    HarnessSessionId,
    SpanItem,
    TextBlock,
)
from thirdviewbench.data.audit.chat import Posting
from thirdviewbench.data.audit.classify import Classify, classify
from thirdviewbench.data.audit.cover import (
    Logs,
    Seen,
    Sources,
    Store,
    TurnKey,
    cover_positives,
)
from thirdviewbench.data.audit.known import KnownPair
from thirdviewbench.data.audit.notices import (
    dropped_line,
    hold_line,
    superseded_line,
    voided_line,
)
from thirdviewbench.data.audit.parallel import Ended, Pressure, Ramp, in_flight, say
from thirdviewbench.data.audit.questions import (
    QuestionSource,
    block_questions,
    first_questions,
    positive,
    question_texts,
)
from thirdviewbench.data.audit.records import (
    Evidence,
    Line,
    Source,
    counts_of,
    done_turns,
    last_recorded,
    read_lines,
    read_records,
    require_offered,
    source_of,
    standing_records,
    voided_of,
    windows_by_turn,
)
from thirdviewbench.data.audit.retry import (
    Answered,
    Called,
    Carried,
    Clock,
    Death,
    Held,
    Notice,
    Pacing,
    Retry,
    RunHold,
    resumed,
)
from thirdviewbench.data.audit.tokens import Tokenizer, reference_tokenizer
from thirdviewbench.data.audit.units import (
    SESSION_OFF,
    UUID_OFF,
    OffThePaths,
    UnitsFile,
    off_the_paths,
    refuse_off_the_paths,
    refuse_off_the_set,
)
from thirdviewbench.data.audit.walk import (
    Aside,
    Known,
    Log,
    Reading,
    Session,
    Unit,
    aside_line,
    extends,
    reply_before,
    texts_of,
    walk,
    windows_of,
)
from thirdviewbench.readers.generic_logs import Versions, collision, record_lines
from thirdviewbench.readers.question_sets import SetSource
from thirdviewbench.readers.refused import why
from thirdviewbench.readers.unread import unread_kind
from thirdviewbench.stopping import StoppedError
from thirdviewbench.workers import (
    SCRIPTS,
    Endpoints,
    GroupedModel,
    WorkerError,
    exit_words,
    generated_current,
    refuse_ungrouped,
)

# Kept low: the reader confirms every positive, and a miss costs more than an extra.
DEFAULT_THRESHOLD = 0.5

# The find call's overall at which its block request goes: the lowest threshold the loop tunes over, so a turn positive at any tuned threshold has its block answers.
DEFAULT_BLOCK_GATE = 0.15

# The sessions in flight at the start of the corpus run.
DEFAULT_PARALLEL = 8

# The most sessions the ramp reaches.
DEFAULT_PARALLEL_CAP = 16

# The classify requests in flight within one session, each an endpoint call.
DEFAULT_WINDOW = 4

# What separates the items of a span in the find call's window.
WINDOW_JOIN = "\n\n"

# How the window marks the reader turns shown around the spans for the setting alone.
CONTEXT = "[context, not judged]"

# What the window shows for a span after the turn with nothing in it.
NO_WORK_AFTER = "[none]"

# The flag a refusal names a write of the run by, never the folder's path.
OUT = "--out"

# The place of the run's record under --out: the flag and the file's fixed name.
COUNTS_PLACE = f"{OUT}: counts.json"

# The turns to audit by kind: the field holding the kind's set on SessionPlan and its figure on Plan, and the word --list-units says the kind by, so a kind enters the figures and the listing from here alone.
TURN_KINDS = (("grown", "grown"), ("growth", "growth"), ("gaps", "gap"))


@dataclass(frozen=True)
class Audited:
    """What the worker's runs said of a turn, with what its calls cost; each call's word on the route went up before it as a Called.

    Attributes:
        result: the turn's record, or the turn as failed.
        calls: the classify requests answered, an earlier run's that died on the turn included.
        attempts: the route calls the worker reported for them, a failed call's included.
        window: the window after the turn as the audited log holds it, by which the tally resolves the turn's outcome against every other landing for it.
        supersedes: the window the turn's standing record carries, when the audited window extends one; None for a turn with no record before.
    """

    result: AuditRecord | FailedTurn
    calls: int
    attempts: int
    window: AfterSpan
    supersedes: AfterSpan | None


# What a session's work hands back: its turns, each pause a hold of the route began, the notices from inside it, and each call the route answered or held, as its record is read, with what it said of the route.
Outcome = Audited | Held | Notice | Called


@dataclass(frozen=True)
class Workers:
    """The workers a run drives: the sessions worker's script, and the classify call. The tests put stand-ins here."""

    sessions: Path = SCRIPTS / "sessions.mts"
    classify: Classify = classify


@dataclass(frozen=True)
class Options:
    """One run's command line, with the dependencies a test replaces: the workers, the tokenizer, the jitter's pick, the clock.

    The model, the endpoint groups and the code have no default: a run names the first two, the
    model as NAME:model on one of the groups, and the command reads the code once at the start;
    the library reads no git.
    """

    paths: Sequence[Path]
    out: Path
    store: Store
    model: GroupedModel | None
    endpoints: Endpoints
    reading: Reading
    code: RunCode
    known: Sequence[KnownPair] | None = None
    units: UnitsFile | None = None
    threshold: float = DEFAULT_THRESHOLD
    block_gate: float = DEFAULT_BLOCK_GATE
    limit: int | None = None
    parallel: int = DEFAULT_PARALLEL
    parallel_cap: int = DEFAULT_PARALLEL_CAP
    classify_window: int = DEFAULT_WINDOW
    questions: QuestionSource = field(kw_only=True)
    prompts: SetSource[ClassifyPrompts] = field(kw_only=True)
    retry: Retry = field(default_factory=Retry)
    clock: Clock = field(default_factory=Clock)
    workers: Workers = Workers()
    tokenizer: Tokenizer = field(default_factory=reference_tokenizer)

    def __post_init__(self) -> None:
        """Refuse a parallel below one or above its cap, the ramp's own invariant, a window below one, and a model on no group named, so no run starts outside them."""

        if not 1 <= self.parallel <= self.parallel_cap:
            raise ValueError(
                "--parallel runs from 1 to --parallel-cap, "
                f"not {self.parallel} to {self.parallel_cap}"
            )

        if self.classify_window < 1:
            raise ValueError("a window is one request or more")

        refuse_ungrouped(self.endpoints, [] if self.model is None else [self.model])


# The refusal of a run without --model: Options allows none for the dry run alone.
NO_MODEL = "a run names its --model: the dry run alone goes without"


def model_of(options: Options) -> GroupedModel:
    """The run's model, which Options leaves optional for the dry run alone, so a call reads it through here.

    Raises:
        ValueError: no model was given.
    """

    if options.model is None:
        raise ValueError(NO_MODEL)

    return options.model


def listed(options: Options) -> dict[str, set[str]] | None:
    """Per session id, the uuids --units names, or None without it, when every turn with a reply is audited."""

    if options.units is None:
        return None

    return options.units.by_session()


def listed_units(options: Options) -> ListedUnits | None:
    """The --units file as counts.json records it, None without it."""

    if options.units is None:
        return None

    return options.units.listed()


def reason_of(failure: CallFailure) -> str:
    """One failed request as the failed-turn line says it: a route's failure by its kind alone, the worker's by exit_words; never the worker's words, which may quote a reply."""

    if isinstance(failure, WorkerFailure):
        return exit_words("classify", failure.failure, failure.exit_code)

    return f"{failure.failure.by_kind}, {failure.failure.words}"


@dataclass
class Tally:
    """What the run wrote, lost, went past and waited out so far, kept by the one thread that writes records.jsonl.

    Attributes:
        calls: the classify requests answered.
        attempts: the route calls made for them, the failed turns' and those before a hold included, a held request never.
        failed: the turns lost, in order.
        superseded: the turns audited again, their earlier record superseded, in order.
        refused: the logs the sessions worker refused, in walk order.
        holds: the budget holds the run paused on, in order.
        positives: per session id and log, the positive turns.
        failures: per session id and log, the turns lost.
        written: per turn, the windows of the records written this run, in order.
        failed_windows: per turn, the windows whose audits failed this run, in order.
        voided: per turn, the windows voided this run, in order, which no later failure of the run voids again.
        history: per turn, the window of every record in records.jsonl as the run began that no voiding line retired, standing or retired by a later landing.
        questions: the question set the run asks under, which every voiding line names.
        code: the code the run runs under, which every voiding line names as the records do.

    Two copies of one session can land outcomes for one turn in any order, so the tally resolves
    them by their windows and never by the order: a failure voids every record of a window it
    strictly extends that no voiding line retired yet, recorded before or written this run, each
    named on one voiding line, a record landing after a longer landing of this run is dropped
    unwritten with no voiding line, and windows neither of which extends the other leave a record
    standing.
    """

    calls: int = 0
    attempts: int = 0
    failed: list[FailedTurn] = field(default_factory=list)
    superseded: list[SupersededTurn] = field(default_factory=list)
    refused: list[RefusedLog] = field(default_factory=list)
    holds: list[Hold] = field(default_factory=list)
    positives: dict[tuple[str, Path], int] = field(default_factory=dict)
    failures: dict[tuple[str, Path], int] = field(default_factory=dict)
    written: dict[TurnKey, list[AfterSpan]] = field(default_factory=dict)
    failed_windows: dict[TurnKey, list[AfterSpan]] = field(default_factory=dict)
    voided: dict[TurnKey, list[AfterSpan]] = field(default_factory=dict)
    history: dict[TurnKey, list[AfterSpan]] = field(default_factory=dict)
    questions: QuestionSource = field(kw_only=True)
    prompts: SetSource[ClassifyPrompts] = field(kw_only=True)
    code: RunCode = field(kw_only=True)

    def aside(self, aside: Aside) -> None:
        """Say what the walk handed back on the way to its next session, and keep a log refused for the counts."""

        if isinstance(aside, RefusedLog):
            self.refused.append(aside)

        say(aside_line(aside))

    def take(self, session: Session, outcome: Outcome | Ended, sink: IO[str]) -> None:
        """Count a turn's calls and write its record, said as superseding when it audited a recorded turn again, or keep its failure, voiding the record of a shorter window, keep and say a hold once, say a notice, or say a session's end."""

        key = (session.id, Path(session.log.given))
        match outcome:
            case Audited(result=AuditRecord() as record, window=window):
                self.record(record, window, outcome.supersedes, sink)
            case Audited(result=FailedTurn() as failed, window=window):
                self.failures[key] = self.failures.get(key, 0) + 1
                self.fail(failed, window, outcome.supersedes, sink)
            case Held(hold=hold, left=left):
                self.holds.append(hold)
                say(hold_line(hold, left))
            case Notice():
                say(outcome.said)
            case Called():
                return
            case Ended():
                say(
                    f"session {session.id[:8]}: {len(session.units)} turns, "
                    f"{self.positives.get(key, 0)} positive, {self.failures.get(key, 0)} failed"
                )

        if isinstance(outcome, Audited):
            self.calls += outcome.calls
            self.attempts += outcome.attempts

    def record(
        self,
        record: AuditRecord,
        window: AfterSpan,
        supersedes: AfterSpan | None,
        sink: IO[str],
    ) -> None:
        """Write a turn's record and count its positive, or retire it unwritten when a window that strictly extends its own already landed this run for the turn, as a record or a failed audit.

        Two windows neither of which extends the other, divergent copies, leave the record
        standing: a failure voids nothing it does not extend, and a success is retired by a
        longer landing alone. A record that extends the window recorded before, or one written
        this run, is said as superseding the longest of them.
        """

        turn = (record.session_id, record.uuid)
        landed = [*self.failed_windows.get(turn, []), *self.written.get(turn, [])]
        if any(extends(other, window) for other in landed):
            say(dropped_line(record))
            return

        sink.write(record.model_dump_json() + "\n")
        sink.flush()
        key = (record.session_id, Path(record.path))
        self.positives[key] = self.positives.get(key, 0) + record.positive
        shorter = [
            other
            for other in (supersedes, *self.written.get(turn, []))
            if other is not None and extends(window, other)
        ]
        self.written.setdefault(turn, []).append(window)
        if shorter:
            superseded = superseded_turn(record, longest_of(shorter), window)
            self.superseded.append(superseded)
            say(superseded_line(superseded))

    def fail(
        self,
        failed: FailedTurn,
        window: AfterSpan,
        supersedes: AfterSpan | None,
        sink: IO[str],
    ) -> None:
        """Keep a turn's failure and say it, voiding by a line after it every record of a window its own strictly extends that no voiding line retired yet, recorded before or written this run, and keep the failed window.

        What stands is read as the failure lands, never as the claim was taken: a record written
        this run whose window the failed one does not strictly extend stands, named on no voiding
        line, and a shorter one landing after is dropped unwritten. A window voided this run is
        out of what a later failure of the run voids, and a failure that retires nothing writes
        no voiding line.
        """

        turn = (failed.session_id, failed.uuid)
        voided = self.voided.setdefault(turn, [])
        known = [
            other
            for other in (
                *self.history.get(turn, []),
                supersedes,
                *self.written.get(turn, []),
            )
            if other is not None and other not in voided
        ]
        retired: list[AfterSpan] = []
        for other in known:
            if extends(window, other) and other not in retired:
                retired.append(other)
        failed = failed.model_copy(update={"voided": retired})
        self.failed.append(failed)
        reasons = ", ".join(reason_of(failure) for failure in failed.failures)
        say(
            f"turn {failed.turn_index} of session {failed.session_id[:8]} failed, {reasons}"
        )
        if retired:
            source = Source(self.questions.sha256, self.prompts.sha256)
            sink.write(voided_of(failed, source, self.code).model_dump_json() + "\n")
            sink.flush()
            say(voided_line(failed))
            voided.extend(retired)

        self.failed_windows.setdefault(turn, []).append(window)


def longest_of(windows: Sequence[AfterSpan]) -> AfterSpan:
    """The window among several that no other strictly extends, the later among those."""

    longest = windows[0]
    for window in windows[1:]:
        if not extends(longest, window):
            longest = window

    return longest


def superseded_turn(
    record: AuditRecord, recorded: AfterSpan, current: AfterSpan
) -> SupersededTurn:
    """The turn as superseding its record: the window after it as the record carried it and as the log carries it now."""

    return SupersededTurn(
        session_id=record.session_id,
        path=record.path,
        turn_index=record.turn_index,
        uuid=record.uuid,
        recorded=recorded,
        current=current,
    )


def records_path(out: Path) -> Path:
    """Where the records go under --out."""

    return out / "records.jsonl"


def refuse_other_reading(
    record: AuditRecord, options: Options, at: Place, report: bool = False
) -> None:
    """Refuse a record whose turn was read under another reader rule, format adapter or relay patterns than the run's, each a new --out: a resume would mix two readings of what a turn is.

    The dry run, the report mode, reads across reader rules: it counts what a run would do under
    the rule of today over records written under any rule that shipped, and sends nothing, so the
    rule is no mix there.

    Raises:
        ValueError: the record's reader rule, --log-format or --relay-patterns is not the run's, by the line's place and fixed words.
    """

    if record.reader_rule != READER_RULE and not report:
        raise ValueError(f"{at}: written under another reader rule: a new --out")

    if record.log_format != options.reading.log_format:
        raise ValueError(f"{at}: written under another --log-format: a new --out")

    if record.relay_patterns != options.reading.patterns:
        raise ValueError(f"{at}: written under another --relay-patterns: a new --out")


def existing(options: Options, report: bool = False) -> list[Line]:
    """records.jsonl as it stands, every line, refused when written under another setting, source or code, or holding a record the audit never writes.

    Under `report`, the dry run's mode, a record under another reader rule, code pin, threshold
    or block gate is read, the settings it carries standing, since the report is over the folder's
    own records and its plan reads neither flag; and the model is not held when the run names none.

    The settings: the model as NAME:model on the find call of a record, tokenizer, threshold,
    block gate, reader rule, --log-format and --relay-patterns; the source: the questions file
    and the prompts file; the code: the one every line names. A record the audit never writes: one whose
    positive flag disagrees
    with its find call's overall.

    Each of those is a new --out where a window is not. Every line is read, voided and retired
    records included, so a file whose records were all voided still refuses another source,
    setting or code.
    """

    path = records_path(options.out)
    place = file_place(path)
    lines = read_lines(path)
    ours = Source(options.questions.sha256, options.prompts.sha256)
    for number, line in enumerate(lines, 1):
        at = line_place(place, number)
        if source_of(line) != ours:
            raise ValueError(
                f"{at}: written under another questions file or prompts file: a new --out"
            )

        if line.code != options.code and not report:
            raise ValueError(f"{at}: written under another code: a new --out")

    overall = options.questions.texts.find.overall
    for number, record in enumerate(lines, 1):
        if isinstance(record, Voided):
            continue

        at = line_place(place, number)
        if record.tokenizer != options.tokenizer.name:
            raise ValueError(f"{at}: written under another tokenizer: a new --out")

        if record.threshold != options.threshold and not report:
            raise ValueError(f"{at}: written under another --threshold: a new --out")

        if record.block_gate != options.block_gate and not report:
            raise ValueError(f"{at}: written under another --block-gate: a new --out")

        if (
            options.model is not None
            and GroupedModel(record.find.endpoint, record.find.requested_model)
            != options.model
        ):
            raise ValueError(
                f"{at}: written under another --model on find: a new --out"
            )

        refuse_other_reading(record, options, at, report)

        if record.positive != positive(record.find.answers, overall, record.threshold):
            raise ValueError(
                f"{at}: a positive flag at odds with the find call's overall at its "
                "threshold, which the audit never writes"
            )

        require_offered(record.find.answers, options.questions.texts.find.choices, at)

    return lines


def walked(
    options: Options, known: Known, stop: threading.Event
) -> Generator[Session | Aside]:
    """The walk of the run: every session under the paths with its turns to audit, and what the walk hands back on the way."""

    return walk(
        options.paths,
        options.workers.sessions,
        options.reading,
        known,
        listed(options),
        options.retry,
        options.clock,
        stop,
    )


def units_within_the_set(options: Options) -> None:
    """Hold the --units file to the question set the run asks under, before any walk or call, when one was given.

    Raises:
        ValueError: a unit labels what the set does not measure, each named.
    """

    if options.units is not None:
        refuse_off_the_set(options.units, options.questions.texts.find)


def claimed(
    sessions: Iterator[Session | Aside], known: Known
) -> Iterator[Session | Aside]:
    """Each session, its units' turns claimed with the window after each as it is handed out, every copy's window kept, so a later copy audits a turn again only when no claimed window covers its own, and what the walk hands back besides, as it comes.

    A claim is pending work, kept apart from the records: a turn the session then loses stays
    claimed for the rest of the run, so a later copy in the same walk skips it too, and a record
    supersedes a record alone, never a claim. A lost turn has no record, so the rerun audits it
    from whichever copy comes first.
    """

    for session in sessions:
        if isinstance(session, Session):
            claims = known.claimed.setdefault(session.id, {})
            for unit in session.units:
                windows = claims.setdefault(unit.turn.uuid, [])
                if unit.after_span not in windows:
                    windows.append(unit.after_span)

        yield session


def refuse_collision(session: Session, versions: Versions, ordinal: int) -> None:
    """Hold the session's log, the `ordinal`th log of the walk counting every log seen, to the generic adapter's prefix rule over the keys met: its records read off its bytes.

    Raises:
        ValueError: the log cannot be read, by its ordinal and the kind, or shares a session key with an earlier log of the walk with other content, by both ordinals.
    """

    try:
        lines = record_lines(session.path.read_bytes())
    except OSError as error:
        refuse(ValueError(f"log {ordinal} of the walk: {unread_kind(error)}"))

    earlier = versions.met(session.id, lines, ordinal)
    if earlier is not None:
        raise ValueError(collision(ordinal, earlier))


@dataclass(frozen=True)
class CopyRead:
    """One copy of a session as the walk read it, kept once the Session is gone.

    Its place among the copies the walk handed over, the log's record, when its file was last
    modified, its reader turns' uuids in log order, the window after each, and the turns with a
    reply before them.
    """

    met: int
    log: Log
    modified: float
    turns: tuple[str, ...]
    windows: Mapping[str, AfterSpan]
    auditable: frozenset[str]


@dataclass(frozen=True)
class SessionPlan:
    """One session's plan, read off the set of its copies and nothing else.

    The turns to audit by kind, the units a run would send at the least, the latest modification
    time over the copies holding a growth turn, None without one, and the place of the first copy
    met with a turn to audit, None without one, by which the run selects.
    """

    grown: frozenset[str]
    growth: frozenset[str]
    gaps: frozenset[str]
    units: int
    modified: float | None
    first: int | None

    @property
    def turns(self) -> int:
        """The turns to audit, every kind."""

        return len(self.grown) + len(self.growth) + len(self.gaps)


@dataclass(frozen=True)
class Gathered:
    """What one walk handed over, held once the walk's frame is gone: per session, each turn's turn_index by uuid as the first copy met numbers it, every copy's summary, the selected sessions whole for a run, and the logs the worker refused."""

    turn_ids: dict[HarnessSessionId, dict[str, int]]
    copies: dict[HarnessSessionId, list[CopyRead]]
    sessions: list[Session]
    refused: list[RefusedLog]


@dataclass(frozen=True)
class Plans:
    """What the plan line is summed from and --list-units lists, one source for both, so the figures and the lines agree by construction.

    Every session's plan in the order met, the sessions chosen in selection order, every turn's
    turn_index per session as the first copy met numbers it, and the listed units off the paths
    in file order.
    """

    by_session: Mapping[HarnessSessionId, SessionPlan]
    chosen: Sequence[HarnessSessionId]
    turn_ids: Mapping[HarnessSessionId, Mapping[str, int]]
    off: Sequence[tuple[ListedUnit, OffThePaths]]


def plan_of(plans: Plans) -> Plan:
    """The plan line's figures, summed over the chosen sessions' plans and the listed units off the paths: the turns to audit under each field of TURN_KINDS, the units unit_lines() lists one line each."""

    with_units = [
        session_id
        for session_id, plan in plans.by_session.items()
        if plan.first is not None
    ]
    chosen = [plans.by_session[session_id] for session_id in plans.chosen]
    counted = Counter(way for _, way in plans.off)
    by_kind = {
        field: sum(len(getattr(plan, field)) for plan in chosen)
        for field, _ in TURN_KINDS
    }

    return Plan(
        sessions=len(plans.turn_ids),
        done=len(plans.turn_ids) - len(with_units),
        selected=len(chosen),
        turns=sum(len(plans.turn_ids[session_id]) for session_id in plans.chosen),
        units=sum(plan.units for plan in chosen),
        log_refused=counted[SESSION_OFF],
        turn_missing=counted[UUID_OFF],
        calls=sum(plan.units for plan in chosen),
        **by_kind,
    )


def unit_lines(plans: Plans) -> Iterator[str]:
    """One line per turn to audit and per listed unit off the paths, the plan line's figures by kind one line each (never its units figure, which counts windows), as --list-units says them, the ids figures and never a path or a text.

    The chosen sessions' turns to audit in selection order, by turn_index within a session, each
    `unit <session id> <uuid> turn <index>: <kind>` under the word TURN_KINDS gives the kind; then
    the listed units off the paths in file order, each `unit <session id> <uuid>: <kind>` under
    the kind the plan line counts it by.
    """

    for session_id in plans.chosen:
        plan = plans.by_session[session_id]
        indices = plans.turn_ids[session_id]
        turns = sorted(
            (indices[uuid], uuid, word)
            for field, word in TURN_KINDS
            for uuid in getattr(plan, field)
        )
        for index, uuid, word in turns:
            yield f"unit {session_id} {uuid} turn {index}: {word}"

    for unit, way in plans.off:
        yield f"unit {unit.session} {unit.uuid}: {way.kind}"


@dataclass(frozen=True)
class Found:
    """What the one walk found, done whole before any call: the sessions to audit, their units claimed, the logs the sessions worker refused, said already and kept for the counts, and the plans the plan line is summed from."""

    sessions: list[Session]
    refused: list[RefusedLog]
    plans: Plans

    @property
    def plan(self) -> Plan:
        """The plan line's figures, summed from the plans."""

        return plan_of(self.plans)


def copy_read(session: Session, met: int) -> CopyRead:
    """The copy summarized off the Session, which the walk then drops: its modification time is read here, right after the worker read it.

    Raises:
        ValueError: the log cannot be stat'ed, by its place and the errno's kind, never its path.
    """

    try:
        modified = session.log.path.stat().st_mtime
    except OSError as error:
        refuse(ValueError(f"{session.log.place}: {why(error)}"))

    auditable = frozenset(
        turn.uuid
        for index, turn in enumerate(session.turns)
        if reply_before(session.turns, index) is not None
    )

    return CopyRead(
        met,
        session.log,
        modified,
        tuple(turn.uuid for turn in session.turns),
        windows_of(session.turns),
        auditable,
    )


def gathered(
    options: Options, known: Known, sources: Sources, logs: Logs, kept: bool
) -> Gathered:
    """The one walk of a run, done whole before any call, so no log is read twice and nothing is said twice: every session's units claimed as it is collected, what the walk hands back said as it comes, and every copy summarized as it comes.

    Every turn walked goes into `sources` with the window after it each log holds, selected or
    not, and every log into `logs` with the sha256 of the bytes the worker read and the sessions
    it found in them. Under `kept`, a run's, the sessions with a unit left among the first --limit
    session ids, every copy of them, are kept whole until they run; no other Session outlives
    this frame, the dry run keeps none, and the plan is read off the summaries alone.

    Raises:
        ValueError: the system will not stat a path or walk a folder among the paths given, a log cannot be stat'ed, or under generic a log cannot be read for the prefix rule or shares an earlier log's session key with other content.
    """

    turn_ids: dict[HarnessSessionId, dict[str, int]] = {}
    copies: dict[HarnessSessionId, list[CopyRead]] = {}
    met = 0
    rank: dict[HarnessSessionId, int] = {}
    sessions: list[Session] = []
    refused: list[RefusedLog] = []
    versions = Versions()
    walk_of_the_run = walked(options, known, threading.Event())
    with contextlib.closing(walk_of_the_run):
        for handed in claimed(walk_of_the_run, known):
            if not isinstance(handed, Session):
                say(aside_line(handed))
                if isinstance(handed, RefusedLog):
                    refused.append(handed)
                continue

            if options.reading.keys_by_content:
                refuse_collision(handed, versions, handed.log.ordinal)
            indices = turn_ids.setdefault(handed.id, {})
            for turn in handed.turns:
                indices.setdefault(turn.uuid, turn.turn_index)
            for uuid, window in windows_of(handed.turns).items():
                sources.setdefault((handed.id, uuid), {})[handed.path] = window
            seen = logs.setdefault(
                handed.path, Seen(handed.sha256, set(), handed.log.place)
            )
            seen.sessions.add(handed.id)
            copies.setdefault(handed.id, []).append(copy_read(handed, met))
            met += 1
            if not kept or not handed.units:
                continue

            place = rank.setdefault(handed.id, len(rank))
            if options.limit is None or place < options.limit:
                sessions.append(handed)

    return Gathered(turn_ids, copies, sessions, refused)


def maximal(windows: Sequence[AfterSpan]) -> list[AfterSpan]:
    """The windows of the list no other of it extends, one per size: what a run sends for a turn at the least, whichever copy it meets first."""

    by_size: dict[tuple[int, bool], AfterSpan] = {}
    for window in windows:
        by_size.setdefault((window.blocks_after, window.after_closed), window)
    distinct = list(by_size.values())

    return [
        window
        for window in distinct
        if not any(extends(other, window) for other in distinct)
    ]


def session_plan(
    copies: Sequence[CopyRead],
    recorded: Mapping[str, AfterSpan],
    last: Collection[str],
    listed: Collection[str] | None,
) -> SessionPlan:
    """The session's plan off the set of its copies, the same whatever their order.

    A turn with a reply before it, listed when a list was given, is to audit when it has no record
    or when some copy's window strictly extends its record; grown with a record, growth without
    one when it sits after the session's last recorded turn in a copy carrying one of the uuids
    recorded there, a gap otherwise. The units are the maximal windows per turn; the time is the
    latest over every copy holding a growth turn, anchoring it or not; the first copy is the
    earliest met holding a turn to audit, the one the run would select the session by.
    """

    windows_by_turn: dict[str, list[AfterSpan]] = {}
    appended: set[str] = set()
    first: int | None = None
    for copy in copies:
        wanted = [
            uuid
            for uuid in copy.turns
            if uuid in copy.auditable and (listed is None or uuid in listed)
        ]
        for uuid in wanted:
            windows_by_turn.setdefault(uuid, []).append(copy.windows[uuid])
        if first is None and any(to_audit(copy, uuid, recorded) for uuid in wanted):
            first = copy.met

        positions = {uuid: index for index, uuid in enumerate(copy.turns)}
        carried = [positions[uuid] for uuid in last if uuid in positions]
        if carried:
            after = max(carried)
            appended |= {
                uuid
                for uuid in wanted
                if positions[uuid] > after and uuid not in recorded
            }

    grown: set[str] = set()
    growth: set[str] = set()
    gaps: set[str] = set()
    units = 0
    for uuid, windows in windows_by_turn.items():
        record = recorded.get(uuid)
        candidates = (
            windows if record is None else [w for w in windows if extends(w, record)]
        )
        if not candidates:
            continue

        if record is not None:
            grown.add(uuid)
        elif uuid in appended:
            growth.add(uuid)
        else:
            gaps.add(uuid)
        units += len(maximal(candidates))

    modified = [copy.modified for copy in copies if growth.intersection(copy.turns)]

    return SessionPlan(
        frozenset(grown),
        frozenset(growth),
        frozenset(gaps),
        units,
        max(modified) if modified else None,
        first,
    )


def to_audit(copy: CopyRead, uuid: str, recorded: Mapping[str, AfterSpan]) -> bool:
    """Whether the copy's window after the turn is one a run sends: the turn has no record, or the window strictly extends it."""

    record = recorded.get(uuid)

    return record is None or extends(copy.windows[uuid], record)


def session_plans(
    found: Gathered, known: Known, listed: Mapping[str, set[str]] | None
) -> dict[HarnessSessionId, SessionPlan]:
    """Every session's plan, in the order the walk met the sessions, off the summaries alone."""

    return {
        session_id: session_plan(
            copies,
            known.recorded.get(session_id, {}),
            known.last.get(session_id, ()),
            None if listed is None else listed.get(session_id, set()),
        )
        for session_id, copies in found.copies.items()
    }


def collected(
    options: Options, known: Known, sources: Sources, logs: Logs, kept: bool
) -> Found:
    """What a run would do, read by the dry run and the run alike off the set of copies per session.

    The sessions to audit, the logs refused, the plans the plan line is summed from, and the
    growth said once per selected session in session-id order, with the latest time its logs
    were modified; the selection itself follows the walk, as the run's does. A listed unit the
    paths do not hold refuses a run, under `kept`, and is counted by kind in the dry run's plan,
    which keeps no session and reads a folder whose logs moved or whose turn is gone.

    Raises:
        ValueError: as gathered() raises it, or under `kept` --units names a turn the paths do not hold.
    """

    found = gathered(options, known, sources, logs, kept)
    off = [] if options.units is None else off_the_paths(options.units, sources)
    if kept:
        refuse_off_the_paths(off)

    plans = session_plans(found, known, listed(options))
    with_units = sorted(
        (session_id for session_id, plan in plans.items() if plan.first is not None),
        key=lambda session_id: plans[session_id].first or 0,
    )
    chosen = with_units[: options.limit]
    for session_id in sorted(chosen):
        plan = plans[session_id]
        if plan.growth and plan.modified is not None:
            say(growth_line(session_id, len(plan.growth), plan.modified))

    return Found(
        found.sessions, found.refused, Plans(plans, chosen, found.turn_ids, off)
    )


def growth_line(session_id: HarnessSessionId, turns: int, modified: float) -> str:
    """The one notice for a session with turns after its last recorded turn: how many distinct turns over every copy, and the latest time a log holding one was modified."""

    latest = datetime.fromtimestamp(modified, UTC).isoformat(timespec="seconds")

    return (
        f"session {session_id[:8]}: {turns} turn(s) after its last recorded turn, "
        f"the log modified {latest}"
    )


def marker_of(item: SpanItem) -> str:
    """The one line the window shows for an item that is no text: the tools called, by name alone, their arguments never in the window, or a reply the API failed on."""

    if isinstance(item, ApiErrorSkipped):
        return "[API error: a reply was skipped here]"

    if isinstance(item, TextBlock):
        raise TypeError("a text block is numbered, never marked")

    names = [made.name for made in item.calls]
    if len(names) == 1:
        return f"[tool: {names[0]}]"

    return f"[{len(names)} tool calls: {', '.join(names)}]"


def span_lines(items: Sequence[SpanItem], first: int) -> list[str]:
    """The span as the find call reads it: each text block numbered on from `first`, each marker a line of its own in its place."""

    lines = []
    number = first
    for item in items:
        if isinstance(item, TextBlock):
            lines.append(f"[{number}] {item.text}")
            number += 1
        else:
            lines.append(marker_of(item))

    return lines


def window_of(unit: Unit) -> dict[str, str]:
    """The find call's state: the reader turn the span answered as context, the AI's span before the turn numbered from 1, the reader turn, the span after it numbered on, and the reader's next own turn as context.

    When the span sat turns back, each reader turn walked past follows the span as a context line
    with the AI's markers after it in their places, so no marker between the last text and the turn
    is lost, and the markers stand right before the turn.
    """

    state: dict[str, str] = {}
    if unit.prompt is not None:
        state["earlier_reader_turn"] = f"{CONTEXT} {unit.prompt}"

    before = len(texts_of(unit.before))
    lines = span_lines(unit.before, 1)
    for step in unit.between:
        lines.append(f"{CONTEXT} {step.text}")
        lines.extend(span_lines(step.items, before + 1))
    state["ai_before"] = WINDOW_JOIN.join(lines)
    state["reader_turn"] = unit.turn.text
    state["ai_after"] = (
        WINDOW_JOIN.join(span_lines(unit.after, before + 1)) or NO_WORK_AFTER
    )
    if unit.next_text is not None:
        state["next_reader_turn"] = f"{CONTEXT} {unit.next_text}"

    return state


def first_request(unit: Unit, source: QuestionSource) -> ClassifyRequest:
    """The find call's first request, made every turn: the window and every question of the find section but the block questions, in the set's words."""

    return ClassifyRequest(state=window_of(unit), questions=first_questions(source))


def block_request(unit: Unit, source: QuestionSource) -> ClassifyRequest:
    """The find call's block request, made once the overall reaches the block gate: the window and the block questions over the unit's blocks, in the set's words."""

    questions = block_questions(
        len(texts_of(unit.before)), len(texts_of(unit.after)), source
    )

    return ClassifyRequest(state=window_of(unit), questions=questions)


def answer_of(answer: Answer) -> RecordedAnswer:
    """The answer as the record keeps it: the probability of yes, the class chosen with its probabilities, or None for a refusal."""

    if isinstance(answer, PredicateAnswer):
        return answer.probability

    if isinstance(answer, ChoiceAnswer):
        return Chosen(choice=answer.choice, probabilities=answer.probabilities)

    return None


def tokens_of(counts: Iterable[int | None]) -> int | None:
    """The token counts summed over the requests that reported one, None when none did."""

    reported = [count for count in counts if count is not None]

    return sum(reported) if reported else None


def answers_of(
    classifications: Iterable[Classification], source: QuestionSource
) -> dict[str, RecordedAnswer]:
    """The requests' answers as the record keeps them, by the record's names under the set."""

    return {
        source.readable(name): answer_of(answer)
        for classification in classifications
        for name, answer in classification.answers.items()
    }


def call_of(
    classifications: Sequence[Classification],
    source: QuestionSource,
    endpoint: GroupName,
) -> Call:
    """The record's find call: its requests' answers by the record's names, their attempts and tokens summed, the recorded backend and the model the first's, the endpoint the group its requests went through by name, under the set's version."""

    first = classifications[0]
    if first.model is None:
        raise ValueError(
            "a recorded call's first request names the model that answered"
        )

    return Call(
        requested_model=first.requested_model,
        model=first.model,
        backend=first.backend,
        endpoint=endpoint,
        input_tokens=tokens_of(c.input_tokens for c in classifications),
        output_tokens=tokens_of(c.output_tokens for c in classifications),
        attempts=sum(c.attempts for c in classifications),
        requests=len(classifications),
        answers=answers_of(classifications, source),
    )


def record_of(
    unit: Unit, calls: Sequence[Classification], options: Options
) -> AuditRecord:
    """One turn's record from its find call's requests."""

    source = options.questions
    find = call_of(calls, source, model_of(options).endpoint)
    after = unit.after_span

    return AuditRecord(
        kind="record",
        session_id=unit.turn.session_id,
        path=unit.turn.path,
        log_sha256=unit.turn.log_sha256,
        turn_index=unit.turn.turn_index,
        uuid=unit.turn.uuid,
        timestamp=unit.turn.timestamp,
        reply_tokens=options.tokenizer.count(unit.reply),
        tokenizer=options.tokenizer.name,
        reader_rule=unit.turn.reader_rule,
        log_format=unit.turn.log_format,
        relay_patterns=unit.turn.relay_patterns,
        questions_sha256=source.sha256,
        prompts_sha256=options.prompts.sha256,
        reply_turns_back=unit.turns_back,
        blocks_before=len(texts_of(unit.before)),
        blocks_after=after.blocks_after,
        after_closed=after.after_closed,
        after_hash=after.after_hash,
        find=find,
        threshold=options.threshold,
        block_gate=options.block_gate,
        positive=positive(find.answers, source.texts.find.overall, options.threshold),
        code=options.code,
    )


def failed_turn(unit: Unit, attempts: int, failures: list[CallFailure]) -> FailedTurn:
    """The turn as lost: what it cost and every request that failed; what it voids, the tally decides when it lands."""

    return FailedTurn(
        session_id=unit.turn.session_id,
        path=unit.turn.path,
        turn_index=unit.turn.turn_index,
        uuid=unit.turn.uuid,
        attempts=attempts,
        failures=failures,
        voided=[],
    )


def answered_runs(
    runs: Sequence[Sequence[Classification | None]],
) -> list[list[Classification]]:
    """The records of a phase's runs, a place a run left unanswered, held or never reached holding no record."""

    return [[record for record in run if record is not None] for run in runs]


def route_failures(calls: Iterable[Classification]) -> list[CallFailure]:
    """Every request of the turn the route never answered, or answered with a reply the worker could not use, in the order asked."""

    return [
        RouteFailure(kind="route", failure=call.failure)
        for call in calls
        if call.failure is not None
    ]


def answered_of(calls: Iterable[Classification]) -> int:
    """The calls the route answered."""

    return sum(call.failure is None for call in calls)


def attempts_of(calls: Iterable[Classification]) -> int:
    """The route calls the worker reported for the calls, retries included."""

    return sum(call.attempts for call in calls)


def lost_turn(
    unit: Unit,
    runs: Sequence[Sequence[Classification]],
    run: int,
    error: WorkerError,
    carried: int,
) -> Audited:
    """The turn as lost to the classify worker that died on it, timed out on it, or refused it on its run number `run`, with every request any run answered for it first.

    Their failures are listed before the worker's own, which names the kind and its exit code,
    the answered ones and every reported attempt counted once, `carried` the requests made before
    a hold that no record of the turn holds.
    """

    calls = [call for answered in runs for call in answered]
    worker_failure = WorkerFailure(
        kind="worker", failure=error.failure, exit_code=error.code, run=run
    )
    failures = [
        *(failure for answered in runs for failure in route_failures(answered)),
        worker_failure,
    ]
    return Audited(
        failed_turn(unit, attempts_of(calls) + carried, failures),
        answered_of(calls),
        attempts_of(calls) + carried,
        unit.after_span,
        unit.supersedes,
    )


def turn_of(
    unit: Unit,
    now: Sequence[Classification],
    earlier: Sequence[Sequence[Classification]],
    options: Options,
) -> Audited:
    """The turn's record, or the turn as failed on every request the route never answered in any run, with the requests answered and every reported attempt counted, the earlier runs' that died on the turn included.

    A turn whose requests `now` were all answered is recorded from them alone, the earlier runs'
    requests counted and nothing more. One with a failed request among them is lost with every
    failure any run reported and the turn's whole cost.
    """

    runs = [*earlier, now]
    every = [call for answered in runs for call in answered]
    failures = [failure for answered in runs for failure in route_failures(answered)]

    if route_failures(now):
        result: AuditRecord | FailedTurn = failed_turn(
            unit, attempts_of(every), failures
        )
    else:
        result = record_of(unit, now, options)

    return Audited(
        result,
        answered_of(every),
        attempts_of(every),
        unit.after_span,
        unit.supersedes,
    )


@dataclass
class Flow:
    """Where one session's units stand across the two phases: the requests answered so far per unit, the earlier runs' records, and the outcomes ready, handed on in unit order.

    Attributes:
        units: the session's units, in order.
        options: the run's.
        now: per unit, the find call's requests answered across the phases so far.
        earlier: per unit, the records of the worker runs that died on it, one list per run.
        done: the units with an outcome, handed on or not.
        ready: the outcomes not yet handed on, by unit.
        next_index: the first unit whose outcome has not been handed on.
    """

    units: Sequence[Unit]
    options: Options
    now: dict[int, list[Classification]] = field(default_factory=dict)
    earlier: dict[int, list[list[Classification]]] = field(default_factory=dict)
    done: set[int] = field(default_factory=set)
    ready: dict[int, Audited] = field(default_factory=dict)
    next_index: int = 0

    def __post_init__(self) -> None:
        """Start every unit with nothing answered."""

        for index in range(len(self.units)):
            self.now[index] = []
            self.earlier[index] = []

    def open(self) -> list[int]:
        """The units without an outcome yet, in order."""

        return [index for index in range(len(self.units)) if index not in self.done]

    def settle(self, index: int, outcome: Audited) -> None:
        """Keep a unit's outcome for the hand-on, the unit done."""

        self.done.add(index)
        self.ready[index] = outcome

    def find_answers(self, index: int) -> dict[str, RecordedAnswer]:
        """The find call's answers so far for a unit, by the record's names, a spent request answering nothing."""

        return answers_of(self.now[index], self.options.questions)

    def wants_blocks(self, index: int) -> bool:
        """Whether the unit's overall, as the set declares it, reached the block gate, which asks for the block request: the raw probability, never the class a choice question chose, and a refusal never."""

        overall = self.options.questions.texts.find.overall

        return positive(self.find_answers(index), overall, self.options.block_gate)

    def complete(self, index: int) -> bool:
        """Whether every request the unit needs has been answered: the first request, and the block request when the overall asks for it."""

        needed = 2 if self.wants_blocks(index) else 1

        return len(self.now[index]) == needed

    def find_failed(self, index: int) -> bool:
        """Whether one of the unit's requests failed, its attempts spent, its status not retried or its reply unusable, which ends the turn there."""

        return any(call.failure is not None for call in self.now[index])

    def answered(self, index: int, outcome: Answered[Classification]) -> None:
        """Take a phase's answered group for a unit: its records, the earlier runs' kept, and the unit's outcome once nothing more is to come, or once the route failed a request past the retries."""

        self.earlier[index].extend(answered_runs(outcome.earlier))
        self.now[index].extend(answered_runs([outcome.records])[0])
        if self.complete(index) or self.find_failed(index):
            self.settle(
                index,
                turn_of(
                    self.units[index],
                    self.now[index],
                    self.earlier[index],
                    self.options,
                ),
            )

    def lost(self, index: int, death: Death[Classification]) -> None:
        """Take a phase's death on a unit: the turn is lost, with every request answered for it so far."""

        earlier = answered_runs(death.earlier)
        partial = answered_runs([death.answered])[0]
        runs = [*self.earlier[index], *earlier, [*self.now[index], *partial]]
        self.settle(
            index,
            lost_turn(self.units[index], runs, death.runs, death.error, death.carried),
        )

    def handed(self) -> Iterator[Audited]:
        """The outcomes ready, in unit order as far as they go."""

        while self.next_index in self.ready:
            yield self.ready.pop(self.next_index)
            self.next_index += 1

    def drained(self) -> Iterator[Audited]:
        """Every outcome ready, in unit order, for a run that stops here: the units still open are audited again by the rerun."""

        for index in sorted(self.ready):
            yield self.ready.pop(index)


def classify_phase(
    flow: Flow,
    kept: Sequence[int],
    groups: Sequence[Sequence[ClassifyRequest]],
    stop: threading.Event,
    run_hold: RunHold,
) -> Iterator[Outcome]:
    """One classify run over the units `kept`, a group of one request each, every outcome taken into the flow and the turns done handed on in order."""

    options = flow.options
    model = model_of(options)
    credentials = credentials_of(options.endpoints.values(), os.environ)
    posting = Posting(
        model.id,
        options.endpoints[model.endpoint],
        options.retry,
        options.clock,
        stop,
        credentials=credentials,
    )
    for outcome in resumed(
        partial(options.workers.classify, posting, options.prompts.texts),
        "classify",
        groups,
        options.retry,
        options.clock,
        stop,
        Pacing(options.classify_window, run_hold),
    ):
        if isinstance(outcome, Called | Notice | Held):
            yield outcome
            continue

        # A unit the run stopped on is audited again by the rerun, its calls before the hold uncounted here.
        if isinstance(outcome, Carried):
            continue

        index = kept[outcome.index]
        if isinstance(outcome, Death):
            flow.lost(index, outcome)
        else:
            flow.answered(index, outcome)

        yield from flow.handed()


def audit_session(
    session: Session, stop: threading.Event, options: Options, run_hold: RunHold
) -> Iterator[Outcome]:
    """The session's outcomes until `stop` is set: a Called per call the route answered or held, with its word on the route, a Held per pause a hold began, a Notice per worker run that died, and per unit in order its record or the turn as failed.

    The requests go in two phases over the session's units, each phase one classify run under
    its window: the find call's first request for every unit, then its block request for the
    units whose overall reached the block gate. A unit whose request the route fails past the
    retries fails there. The requests pause with every other session's on a budget hold. A run
    that stops hands on the turns done and leaves the rest to the rerun.
    """

    units = session.units
    flow = Flow(units, options)

    every = flow.open()
    source = options.questions
    groups = [[first_request(units[index], source)] for index in every]
    yield from classify_phase(flow, every, groups, stop, run_hold)
    if stop.is_set():
        yield from flow.drained()
        return

    gated = [index for index in flow.open() if flow.wants_blocks(index)]
    groups = [[block_request(units[index], source)] for index in gated]
    if groups:
        yield from classify_phase(flow, gated, groups, stop, run_hold)

    yield from flow.drained()


def pressure_of(outcome: Outcome) -> Pressure | None:
    """What the outcome says of the route: each call's own word as it ends, one call of the ramp's window; a turn's end, a pause begun or a worker run that died no call."""

    if isinstance(outcome, Called):
        return outcome.pressure

    return None


def dry_run(options: Options) -> Plans:
    """Walk the paths and read what a run would do, by session id, sending nothing and writing nothing: the plans the plan line is summed from and --list-units lists.

    A log the sessions worker refuses is said on stderr and counts for nothing, and a listed unit
    the paths do not hold is counted in the plan by its kind.

    Raises:
        StaleGeneratedError: a schema module under generated/ is missing or behind the contracts, before any read or worker start.
        ValueError: records.jsonl was written under another tokenizer, questions file or prompts file, or --units labels what the set does not measure.
            A record under another code pin, reader rule, threshold or block gate is read, and a listed unit the paths do not hold counted: the report mode's own.
    """

    generated_current()
    lines = existing(options, report=True)
    standing = standing_records(lines)
    known = Known(recorded=done_turns(standing), last=last_recorded(standing))
    units_within_the_set(options)

    return collected(options, known, {}, {}, kept=False).plans


def plan(options: Options) -> Plan:
    """What a run over the paths would do, counted: the dry run's plans summed into the plan line's figures.

    Raises:
        StaleGeneratedError, ValueError: as dry_run() raises them.
    """

    return plan_of(dry_run(options))


def plan_line(planned: Plan) -> str:
    """The run's estimate, said before its first paid call: what the dry run counts, the listed units the paths do not hold after the gaps, each kind with a count and no kind without one."""

    off = [
        f"{count} listed units the paths do not hold: {kind}"
        for kind, count in (
            (SESSION_OFF.kind, planned.log_refused),
            (UUID_OFF.kind, planned.turn_missing),
        )
        if count
    ]

    return ", ".join(
        [
            f"plan: {planned.sessions} sessions",
            f"{planned.selected} selected",
            f"{planned.units} units for {planned.grown + planned.growth + planned.gaps} turns",
            f"{planned.grown} grown",
            f"{planned.growth} growth",
            f"{planned.gaps} gaps",
            *off,
            f"{planned.calls} calls at least",
        ]
    )


def run_of(
    options: Options, ramp: Ramp, tally: Tally, seconds: float, interrupted: bool
) -> Run:
    """The run's record for counts.json: its settings, where the ramp went, its throughput, the turns it lost, the logs it went past, the holds it paused on, and whether the user's interrupt ended it."""

    rate = 0.0
    if seconds > 0:
        rate = tally.calls * 60 / seconds

    return Run(
        reader_rule=READER_RULE,
        log_format=options.reading.log_format,
        relay_patterns=options.reading.patterns,
        parallel=options.parallel,
        parallel_cap=options.parallel_cap,
        parallel_peak=ramp.peak,
        parallel_end=ramp.width,
        classify_window=options.classify_window,
        questions_sha256=options.questions.sha256,
        prompts_sha256=options.prompts.sha256,
        question_texts=question_texts(options.questions),
        measured=options.questions.texts.measured(),
        block_gate=options.block_gate,
        retries=options.retry.retries,
        backoff=options.retry.backoff,
        backoff_cap=options.retry.cap,
        calls=tally.calls,
        attempts=tally.attempts,
        seconds=seconds,
        interrupted=interrupted,
        calls_per_minute=rate,
        failed=list(tally.failed),
        superseded=list(tally.superseded),
        refused=list(tally.refused),
        holds=list(tally.holds),
        units=listed_units(options),
        code=options.code,
    )


def readied_out(out: Path) -> tuple[Path, Path]:
    """The --out folder made for the run, with counts.json and the part its write goes through removed: counts.json is gone while the records are extended, and a part left by a process killed mid-write outlives no run. Returns the two paths.

    Raises:
        PlacedError: the making of the folder or a removal the system refused, placed at the flag and the file's fixed name, with the errno's kind.
    """

    with placed_at(OUT):
        out.mkdir(parents=True, exist_ok=True)
    counts_file = out / "counts.json"
    counts_part = counts_file.with_name(counts_file.name + ".part")
    with placed_at(COUNTS_PLACE):
        counts_file.unlink(missing_ok=True)
        counts_part.unlink(missing_ok=True)

    return counts_file, counts_part


def audit(options: Options) -> Counts:
    """Audit the pending sessions, --parallel at a time, appending each turn's record as it completes, one log's turns of one session id in order, then write and return the counts over every record.

    The walk is done whole before any call: every session's units claimed as it is collected,
    so a later copy of the session audits none again, and under --units every listed unit
    checked against the turns found. Then the dry run's counts are said on stderr as one line,
    the estimate before the first paid call, and the sessions with a unit left run.
    A turn whose request failed past classify's retries, or whose worker died or timed out past
    the audit's, gets no record: it is listed in the counts and on stderr, and a rerun audits it
    again.
    A turn with a record whose window after it the log now strictly extends, more blocks after it
    or the reader's next turn come since, is audited again: its new record is appended and stands
    for the turn, the earlier one superseded, listed in the counts and on stderr. A re-audit that
    fails voids, by a line after it, every record of a window its own strictly extends that no
    voiding line retired yet, recorded before or written this run, and a shorter record landing
    after it is dropped unwritten. A record of a window the failure does not extend, one closed
    with fewer blocks, stands on, so the turn is without a record until a rerun only when the
    failure extended every record it had. A log whose window does not extend the one standing, a
    stale copy, is kept out with a notice.
    A log the sessions worker refuses is listed the same way, by its path under the folder walked
    and that folder's place among the paths given, and the walk goes on at the next log. A sessions
    worker that dies is run again from the log in hand, under the same retries, and past them the
    run ends.
    A call the route holds, a Retry-After past --backoff-cap, pauses every session once until that
    time, said on stderr and listed in the counts, and goes to the worker again after.
    When the run ends, every flagged log of the walk stands in the store as it is, by its content,
    and every positive turn's window is held by a copy there, the positive sessions' copies found
    through the store's index and read through the sessions worker; a positive no log and no copy
    holds the window of is listed in the counts and on stderr. counts.json is gone while the
    records are being extended, so a failed run leaves no stale counts beside them, and it is
    written whole or not at all, a part beside it moved into place, the part removed when the
    write is cut short. The user's first interrupt drains the sessions in flight and counts.json
    is written over what landed, its run marked interrupted, before the stop goes on; a second
    interrupt, or SIGTERM, at any point to the write's end, ends the run at once and counts.json
    stays absent, as after a failed run.
    The sessions worker is a bun process spawned for the walk and again for the cover, so the
    public tree is read again before counts.json is written: a tree that moved under the run
    refuses the counts by the side, and the records stand as after any failed run.

    Raises:
        StaleGeneratedError: a schema module under generated/ is missing or behind the contracts, before any read or worker start.
        ValueError: records.jsonl was written under another tokenizer, threshold, block gate, questions file, prompts file, reader rule, --log-format, --relay-patterns or code, or --units labels what the set does not measure or names a turn the paths lack.
        WorkerError: the sessions worker failed outside any log or died past the retries, before any call, or a worker exited on its usage, once the sessions in flight ended, with every record appended before it standing for a rerun to resume after.
        PlacedError: the making of --out or a write of counts.json failed, placed at the flag and the file's fixed name, with the errno's kind.
        CodeError: the public tree moved under the run, or cannot be read again at its end, by the side or the kind; counts.json unwritten.
        StoppedError: the user's stop, after counts.json when the sessions in flight drained, before it when the run ended at once.
    """

    if options.model is None:
        raise ValueError(NO_MODEL)

    generated_current()
    lines = existing(options)
    standing = standing_records(lines)
    known = Known(recorded=done_turns(standing), last=last_recorded(standing))
    units_within_the_set(options)
    options.tokenizer.load()
    started = options.clock.now()

    sources: Sources = {}
    logs: Logs = {}
    found = collected(options, known, sources, logs, kept=True)
    say(plan_line(found.plan))
    tally = Tally(
        refused=found.refused,
        history=windows_by_turn(lines),
        questions=options.questions,
        prompts=options.prompts,
        code=options.code,
    )

    counts_file, counts_part = readied_out(options.out)
    path = records_path(options.out)
    ramp = Ramp(start=options.parallel, floor=1, ceiling=options.parallel_cap)
    work = partial(audit_session, options=options, run_hold=RunHold())
    # The flight's type arguments are declared here: the sessions alone cannot tell ty which union member is the aside.
    flight: Generator[tuple[Session, Outcome | Ended] | Aside] = in_flight(
        iter(found.sessions), work, pressure_of, ramp, threading.Event()
    )

    stopped: StoppedError | None = None
    with path.open("a", encoding="utf-8") as sink, contextlib.closing(flight):
        try:
            for handed in flight:
                if isinstance(handed, tuple):
                    session, outcome = handed
                    tally.take(session, outcome, sink)
                else:
                    tally.aside(handed)
        except StoppedError as stop:
            # A stop at once leaves counts.json absent, the failed run's state; a drained one counts what landed first.
            if not stop.drained:
                raise
            stopped = stop

    run = run_of(
        options, ramp, tally, options.clock.now() - started, stopped is not None
    )
    say(
        f"run: {run.calls} calls ({run.attempts} route calls) in {run.seconds / 60:.1f} min, "
        f"{run.calls_per_minute:.1f} calls/min, ramp peak {run.parallel_peak} sessions in flight, "
        f"{run.parallel_end} at its end, "
        f"{len(run.failed)} turn(s) failed, {len(run.superseded)} superseded, "
        f"{len(run.refused)} log(s) refused, {len(run.holds)} hold(s)"
    )

    written = read_records(path)
    cover = cover_positives(
        written,
        sources,
        logs,
        options.store,
        options.workers.sessions,
        options.reading,
        options.retry,
        options.clock,
    )
    if cover.uncovered:
        say(f"{len(cover.uncovered)} positive turn(s) with no saved copy")

    counts = counts_of(
        written,
        threshold=options.threshold,
        known=options.known,
        tokenizer=options.tokenizer.name,
        evidence=Evidence(cover.uncovered, cover.copies),
        store=options.store.given,
        run=run,
        find=options.questions.texts.find,
    )
    code_pin.refuse_moved(
        "audit", {PUBLIC_SIDE: options.code}, {PUBLIC_SIDE: code_pin.code_of()}
    )
    # Whole or not at all: the part beside the file, moved into place by one rename, removed when the write is cut short, a stop included.
    with placed_at(COUNTS_PLACE):
        try:
            counts_part.write_text(
                counts.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            counts_part.replace(counts_file)
        except BaseException:
            counts_part.unlink(missing_ok=True)
            raise
    if stopped is not None:
        raise stopped

    return counts

"""The audit pass: the sessions under the paths, several in flight at once, each turn's calls through the classify and render workers, one record per turn appended as it completes."""

import contextlib
import hashlib
import json
import threading
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from http import HTTPStatus
from pathlib import Path
from typing import IO, Literal

from thirdviewbench.audit.known import KnownPair
from thirdviewbench.audit.parallel import Ended, Pressure, Ramp, in_flight, say
from thirdviewbench.audit.questions import QUESTION_VERSION, positive, questions
from thirdviewbench.audit.records import (
    counts_of,
    done_turns,
    question_version_of,
    read_records,
)
from thirdviewbench.audit.retry import (
    Answered,
    Clock,
    Death,
    Held,
    Notice,
    Pacing,
    Retry,
    RunHold,
    failure_of,
    resumed,
)
from thirdviewbench.audit.tokens import Tokenizer, reference_tokenizer
from thirdviewbench.audit.walk import Aside, Session, Unit, walk
from thirdviewbench.calibration.units import UnitsFile
from thirdviewbench.contracts.audit import (
    AuditRecord,
    Call,
    CallFailure,
    Counts,
    FailedTurn,
    ListedUnits,
    Plan,
    RefusedLog,
    Rendered,
    RouteFailure,
    Run,
    ThirdView,
    View,
    WorkerFailure,
)
from thirdviewbench.contracts.classify import (
    Answer,
    Classification,
    ClassifyRequest,
    Hold,
    PredicateAnswer,
)
from thirdviewbench.contracts.render import Render, RenderRequest
from thirdviewbench.contracts.sessions import READER_RULE
from thirdviewbench.workers import SCRIPTS, WorkerError

# The Copilot gateway's id for GPT-6 Luna Decisions. OpenAI's own API names the model gpt-6-luna.
DEFAULT_MODEL = "gpt-6-luna-decisions"

# Kept low: the reader confirms every positive, and a miss costs more than an extra.
DEFAULT_THRESHOLD = 0.5

# The sessions in flight at the start of the corpus run.
DEFAULT_PARALLEL = 8

# The most sessions the ramp reaches.
DEFAULT_PARALLEL_CAP = 16

# The requests in flight within one session, for each worker: gateway calls for classify, browser contexts for render.
DEFAULT_WINDOW = 4

# The page height up to which the full page goes with the first screen: a cutoff chosen pending the first real run.
FULL_PAGE_LIMIT = 2048

# The calls per --views value, in the order asked: a ladder, each choice asking what the one before it asks and one call more.
VIEWS: dict[str, tuple[View, ...]] = {
    "find": ("find",),
    "text": ("find", "second_view"),
    "both": ("find", "second_view", "third_view"),
}

# The --views values, as the command line spells them.
Views = Literal["find", "text", "both"]


@dataclass(frozen=True)
class Audited:
    """What the worker's runs said of a turn, with what its calls cost and said of the route.

    Attributes:
        result: the turn's record, or the turn as failed.
        calls: the classify requests answered, an earlier run's that died on the turn included.
        attempts: the route calls the worker reported for them, a failed call's included.
        pressure: what the calls said of the route.
    """

    result: AuditRecord | FailedTurn
    calls: int
    attempts: int
    pressure: Pressure


# What a session's work hands back: its turns, the calls the route held, and the notices from inside it.
Outcome = Audited | Held | Notice

# Every turn walked, by session id and uuid, with a log that holds it, for the copies the run ends with.
type Sources = dict[tuple[str, str], Path]


@dataclass(frozen=True)
class Workers:
    """The three worker scripts. The tests put stand-ins here."""

    sessions: Path = SCRIPTS / "sessions.mts"
    classify: Path = SCRIPTS / "classify.mts"
    render: Path = SCRIPTS / "render.mts"


@dataclass(frozen=True)
class Listed:
    """What the one walk under --units found: the sessions to audit, their turns claimed, and the logs the sessions worker refused, said already and kept for the counts."""

    sessions: list[Session]
    refused: list[RefusedLog]


@dataclass(frozen=True)
class Options:
    """One run's command line, with the dependencies a test replaces: the workers, the tokenizer, the jitter's pick, the clock."""

    paths: Sequence[Path]
    out: Path
    known: Sequence[KnownPair] | None = None
    units: UnitsFile | None = None
    model: str = DEFAULT_MODEL
    threshold: float = DEFAULT_THRESHOLD
    limit: int | None = None
    views: Views = "both"
    parallel: int = DEFAULT_PARALLEL
    parallel_cap: int = DEFAULT_PARALLEL_CAP
    classify_window: int = DEFAULT_WINDOW
    render_window: int = DEFAULT_WINDOW
    retry: Retry = field(default_factory=Retry)
    clock: Clock = field(default_factory=Clock)
    workers: Workers = Workers()
    tokenizer: Tokenizer = field(default_factory=reference_tokenizer)

    def __post_init__(self) -> None:
        """Refuse a parallel below one or above its cap, the ramp's own invariant, and a window below one, so no run starts outside them."""

        if not 1 <= self.parallel <= self.parallel_cap:
            raise ValueError(
                "--parallel runs from 1 to --parallel-cap, "
                f"not {self.parallel} to {self.parallel_cap}"
            )

        if min(self.classify_window, self.render_window) < 1:
            raise ValueError("a window is one request or more")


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


def aside_line(aside: Aside) -> str:
    """The stderr line for what the walk handed back: a notice's own text, or the log refused with the worker's words."""

    if isinstance(aside, Notice):
        return aside.text

    return f"log {aside.path} under path {aside.under} refused: {aside.error}"


def hold_line(hold: Hold, left: float) -> str:
    """The line said as the run's pause begins: how long is left to the reset, and of which budget."""

    budget = "a budget the route did not name"
    if hold.budget is not None:
        budget = f"the {hold.budget} budget"

    return (
        f"hold: {left:g} s ({left / 60:.1f} min) to the reset of {budget}, "
        "every session paused until then"
    )


@dataclass
class Tally:
    """What the run wrote, lost, went past and waited out so far, kept by the one thread that writes records.jsonl.

    Attributes:
        calls: the classify requests answered.
        attempts: the route calls made for them, the failed turns' and those before a hold included, a held call never.
        failed: the turns lost, in order.
        refused: the logs the sessions worker refused, in walk order.
        holds: the budget holds the run paused on, in order.
        positives: per session id and log, the positive turns.
        failures: per session id and log, the turns lost.
    """

    calls: int = 0
    attempts: int = 0
    failed: list[FailedTurn] = field(default_factory=list)
    refused: list[RefusedLog] = field(default_factory=list)
    holds: list[Hold] = field(default_factory=list)
    positives: dict[tuple[str, Path], int] = field(default_factory=dict)
    failures: dict[tuple[str, Path], int] = field(default_factory=dict)

    def aside(self, aside: Aside) -> None:
        """Say what the walk handed back on the way to its next session, and keep a log refused for the counts."""

        if isinstance(aside, RefusedLog):
            self.refused.append(aside)

        say(aside_line(aside))

    def take(self, session: Session, outcome: Outcome | Ended, sink: IO[str]) -> None:
        """Count a turn's calls and write its record or keep its failure, keep and say a hold once, say a notice, or say a session's end."""

        key = (session.id, session.path)
        match outcome:
            case Audited(result=AuditRecord() as record):
                sink.write(record.model_dump_json() + "\n")
                sink.flush()
                self.positives[key] = self.positives.get(key, 0) + record.positive
            case Audited(result=FailedTurn() as failed):
                self.failed.append(failed)
                self.failures[key] = self.failures.get(key, 0) + 1
                reasons = ", ".join(f"{f.call}: {f.error}" for f in failed.failures)
                say(
                    f"turn {failed.turn_index} of session {failed.session_id[:8]} failed, {reasons}"
                )
            case Held(hold=hold, left=left):
                self.holds.append(hold)
                say(hold_line(hold, left))
            case Notice():
                say(outcome.text)
            case Ended():
                say(
                    f"session {session.id[:8]}: {len(session.units)} turns, "
                    f"{self.positives.get(key, 0)} positive, {self.failures.get(key, 0)} failed"
                )

        if isinstance(outcome, Audited):
            self.calls += outcome.calls
            self.attempts += outcome.attempts


def records_path(out: Path) -> Path:
    """Where the records go under --out."""

    return out / "records.jsonl"


def renders_folder(session: Session, out: Path) -> Path:
    """Where one log's replies render under --out: a folder per log, so two sessions in flight never write one PNG at once."""

    path_hash = hashlib.sha256(str(session.path).encode("utf-8")).hexdigest()[:8]

    return out / "renders" / f"{session.id}-{path_hash}"


def views_of(record: AuditRecord) -> Views:
    """The --views a record was written under, told by the views it holds."""

    if record.third_view is not None:
        return "both"

    if record.second_view is not None:
        return "text"

    return "find"


def existing(options: Options) -> list[AuditRecord]:
    """records.jsonl as it stands, refused when written under another tokenizer, threshold, --views, question version or reader rule, or holding a record whose calls disagree on their version.

    Each of those is a new --out where a window is not, and a record whose calls disagree is one
    the audit never writes.
    """

    path = records_path(options.out)
    records = read_records(path)
    for record in records:
        if (record.tokenizer, record.threshold, views_of(record)) != (
            options.tokenizer.name,
            options.threshold,
            options.views,
        ):
            raise ValueError(
                f"{path} was written with the tokenizer {record.tokenizer} under "
                f"the threshold {record.threshold} and --views {views_of(record)}, not "
                f"{options.tokenizer.name} under {options.threshold} and --views "
                f"{options.views}: a new tokenizer, threshold or --views is a new --out"
            )

        version = question_version_of(record)
        if version != QUESTION_VERSION:
            raise ValueError(
                f"{path} was written under the question version {version}, not "
                f"{QUESTION_VERSION}: a new question version is a new --out"
            )

        if record.reader_rule != READER_RULE:
            raise ValueError(
                f"{path} was written under the reader rule {record.reader_rule}, not "
                f"{READER_RULE}: a new reader rule is a new --out"
            )

    return records


def sourced(
    sessions: Iterator[Session | Aside], sources: Sources
) -> Iterator[Session | Aside]:
    """The sessions with a turn left, in walk order, and what the walk hands back on the way, every turn walked put into `sources` first, selected or not."""

    for session in sessions:
        if not isinstance(session, Session):
            yield session
            continue

        for turn in session.turns:
            sources.setdefault((session.id, turn.uuid), session.path)

        if session.units:
            yield session


def selected(
    sessions: Iterator[Session | Aside], limit: int | None
) -> Iterator[Session | Aside]:
    """Every copy of the first `limit` session ids, in order, every session when `limit` is None, and what the walk hands back on the way."""

    chosen: set[str] = set()
    for session in sessions:
        if not isinstance(session, Session):
            yield session
            continue

        if session.id not in chosen and len(chosen) == limit:
            continue

        chosen.add(session.id)
        yield session


def walked(
    options: Options, done: dict[str, set[str]], stop: threading.Event
) -> Iterator[Session | Aside]:
    """The walk of the run: every session under the paths with its turns to audit, and what the walk hands back on the way."""

    return walk(
        options.paths,
        options.workers.sessions,
        done,
        listed(options),
        options.retry,
        options.clock,
        stop,
    )


def pending(
    options: Options,
    done: dict[str, set[str]],
    sources: Sources,
    stop: threading.Event,
) -> Iterator[Session | Aside]:
    """The sessions a run audits, as the walk reaches them: those with a turn left, every copy of the first --limit session ids among them, and what the walk hands back on the way, every turn walked in `sources`."""

    return selected(sourced(walked(options, done, stop), sources), options.limit)


def refuse_unlisted(units: UnitsFile, turns: Collection[tuple[str, str]]) -> None:
    """Refuse the run when the units file names a turn the paths do not hold, every such unit named: its session is not among the turns' sessions, or its uuid is not in that session.

    Raises:
        ValueError: one line per unit the paths do not hold, in file order.
    """

    sessions = {session for session, _ in turns}
    reasons = []
    for unit in units.units:
        if unit.session not in sessions:
            reasons.append(
                f"unit {unit.session} {unit.uuid}: the session is not under the paths"
            )
            continue

        if (unit.session, unit.uuid) not in turns:
            reasons.append(
                f"unit {unit.session} {unit.uuid}: the uuid is not in the session"
            )

    if reasons:
        raise ValueError("\n".join(reasons))


def claimed(
    sessions: Iterator[Session | Aside], done: dict[str, set[str]]
) -> Iterator[Session | Aside]:
    """Each session, its units' turns added to `done` as it is handed out, so a later copy of the session in the walk audits none of them again, and what the walk hands back besides, as it comes.

    A turn the session then loses stays claimed for the rest of the run, so a later copy in the same
    walk skips it too. It has no record, so the rerun audits it from whichever copy comes first.
    """

    for session in sessions:
        if isinstance(session, Session):
            done.setdefault(session.id, set()).update(
                unit.turn.uuid for unit in session.units
            )

        yield session


def pending_listed(
    units: UnitsFile, options: Options, done: dict[str, set[str]], sources: Sources
) -> Listed:
    """The sessions a run under --units audits, from one walk done whole before any call, so no log is read twice and nothing is said twice.

    Each session's turns are claimed as it is collected, so a later copy of the session audits
    none of them again. What the walk hands back on the way is said as it comes, a log the
    sessions worker refused kept for the counts. The sessions with a listed turn left are kept
    whole until they run, and every other turn leaves its key in `sources` alone.

    Raises:
        ValueError: --units names a turn the paths do not hold.
    """

    sessions: list[Session] = []
    refused: list[RefusedLog] = []
    walk_of_the_run = walked(options, done, threading.Event())
    with contextlib.closing(walk_of_the_run):
        pending_now = selected(sourced(walk_of_the_run, sources), options.limit)
        for handed in claimed(pending_now, done):
            if isinstance(handed, Session):
                sessions.append(handed)
                continue

            say(aside_line(handed))
            if isinstance(handed, RefusedLog):
                refused.append(handed)

    refuse_unlisted(units, sources)

    return Listed(sessions, refused)


def sessions_of(
    options: Options, done: dict[str, set[str]], sources: Sources, stop: threading.Event
) -> tuple[Iterator[Session | Aside], Tally]:
    """The sessions a run audits, each one's turns claimed as it is handed out, and the tally the run starts from: a lazy walk with an empty tally, or under --units the one walk done before any call, its refused logs said already and in the tally."""

    if options.units is None:
        return claimed(pending(options, done, sources, stop), done), Tally()

    found = pending_listed(options.units, options, done, sources)

    return (session for session in found.sessions), Tally(refused=found.refused)


def images_of(render: Render) -> list[str]:
    """The first screen, and the full page when it is taller and within the cutoff."""

    images = [render.first_screen]
    if render.first_screen_height < render.page_height <= FULL_PAGE_LIMIT:
        images.append(render.full_page)

    return images


def third_view_state(images: Sequence[str]) -> dict[str, str]:
    """The third view's state, naming what the images attached are. The questions ask about "this reply"."""

    if len(images) == 1:
        return {"reply": "rendered in the attached image: the first screen"}

    return {
        "reply": "rendered in the two attached images: the first screen, then the full page"
    }


def request_of(unit: Unit, render: Render | None, view: View) -> ClassifyRequest:
    """The classify request of one view: find sees the reply and the turn, the second view the reply, the third the images."""

    if view == "find":
        state = {"reply": unit.reply, "turn": unit.turn.text}
        return ClassifyRequest(state=state, questions=questions(view))

    if view == "second_view":
        return ClassifyRequest(state={"reply": unit.reply}, questions=questions(view))

    if render is None:
        raise ValueError("the third view asks about a render, and the reply has none")

    images = images_of(render)
    return ClassifyRequest(
        state=third_view_state(images), images=images, questions=questions(view)
    )


def probability_of(answer: Answer) -> float | None:
    """The probability of yes, None for a refusal. A choice answer never comes back for a yes-or-no question."""

    if isinstance(answer, PredicateAnswer):
        return answer.probability

    return None


def call_of(classification: Classification) -> Call:
    """The record's view of one answered classification: its route, its usage, its attempts, its probabilities."""

    return Call(
        requested_model=classification.requested_model,
        model=classification.model,
        backend=classification.backend,
        question_version=QUESTION_VERSION,
        input_tokens=classification.input_tokens,
        output_tokens=classification.output_tokens,
        attempts=classification.attempts,
        answers={
            name: probability_of(answer)
            for name, answer in classification.answers.items()
        },
    )


def second_view_of(classification: Classification | None) -> Call | None:
    """The record's view of the second call, None when the call was not made."""

    if classification is None:
        return None

    return call_of(classification)


def third_view_of(
    classification: Classification | None, render: Render | None
) -> ThirdView | None:
    """The record's view of the third call, the call and the render its images came from. None when the call was not made."""

    if classification is None or render is None:
        return None

    return ThirdView(
        **call_of(classification).model_dump(),
        rendered=Rendered(
            text_hash=render.text_hash,
            settings_hash=render.settings_hash,
            page_height=render.page_height,
            full_page_sent=len(images_of(render)) == 2,
        ),
    )


def record_of(
    unit: Unit,
    render: Render | None,
    calls: dict[View, Classification],
    options: Options,
) -> AuditRecord:
    """One turn's record from its calls."""

    find = call_of(calls["find"])

    return AuditRecord(
        session_id=unit.turn.session_id,
        path=unit.turn.path,
        turn_index=unit.turn.turn_index,
        uuid=unit.turn.uuid,
        timestamp=unit.turn.timestamp,
        reply_tokens=options.tokenizer.count(unit.reply),
        tokenizer=options.tokenizer.name,
        reader_rule=unit.turn.reader_rule,
        reply_turns_back=unit.turns_back,
        find=find,
        second_view=second_view_of(calls.get("second_view")),
        third_view=third_view_of(calls.get("third_view"), render),
        threshold=options.threshold,
        positive=positive(find.answers, options.threshold),
    )


def failed_turn(unit: Unit, attempts: int, failures: list[CallFailure]) -> FailedTurn:
    """The turn as lost: what it cost and every call that failed."""

    return FailedTurn(
        session_id=unit.turn.session_id,
        path=unit.turn.path,
        turn_index=unit.turn.turn_index,
        uuid=unit.turn.uuid,
        attempts=attempts,
        failures=failures,
    )


def by_view(
    views: Sequence[View], records: Sequence[Classification | None]
) -> dict[View, Classification]:
    """The records of one run for a group under their views, by place, a place the run left unanswered, held or never reached, holding no record."""

    return {
        view: record
        for view, record in zip(views, records, strict=False)
        if record is not None
    }


def route_failures(calls: Mapping[View, Classification]) -> list[CallFailure]:
    """Every call of the turn the route never answered, in the order asked."""

    return [
        RouteFailure(
            kind="route",
            call=view,
            status=call.failure.status,
            error=call.failure.message,
        )
        for view, call in calls.items()
        if call.failure is not None
    ]


def answered_of(calls: Iterable[Classification]) -> int:
    """The calls the route answered."""

    return sum(call.failure is None for call in calls)


def attempts_of(calls: Iterable[Classification]) -> int:
    """The route calls the worker reported for the calls, retries included."""

    return sum(call.attempts for call in calls)


def route_pressure(calls: Iterable[Classification]) -> Pressure:
    """What the calls said of the route: a rate limit once any failed on 429, else a retry once any failed or took more than one attempt."""

    pressure: Pressure = "none"
    for call in calls:
        failed = call.failure is not None
        if failed and call.failure.status == HTTPStatus.TOO_MANY_REQUESTS:
            return "rate_limited"

        if failed or call.attempts > 1:
            pressure = "retried"

    return pressure


def lost_turn(
    unit: Unit,
    worker: Literal["classify", "render"],
    runs: Sequence[Sequence[Classification | None]],
    run: int,
    error: WorkerError,
    views: Sequence[View],
    carried: int,
) -> Audited:
    """The turn as lost to a worker that died on it, timed out on it, or refused it on its run number `run`, with every call any run answered for it first.

    Their failures are listed before the worker's own, the answered ones and every reported attempt
    counted once, `carried` the calls made before a hold that no record of the turn holds, and the
    ramp hears a retry at least. A render worker's death brings no calls.
    """

    calls = [call for answered in runs for call in answered if call is not None]
    worker_failure = WorkerFailure(
        kind="worker",
        call=worker,
        failure=failure_of(error),
        error=str(error),
        run=run,
    )
    failures = [
        *(
            failure
            for answered in runs
            for failure in route_failures(by_view(views, answered))
        ),
        worker_failure,
    ]
    pressure = route_pressure(calls)
    if pressure == "none":
        pressure = "retried"

    return Audited(
        failed_turn(unit, attempts_of(calls) + carried, failures),
        answered_of(calls),
        attempts_of(calls) + carried,
        pressure,
    )


def turn_of(
    unit: Unit,
    render: Render | None,
    answered: Answered[Classification],
    views: Sequence[View],
    options: Options,
) -> Audited:
    """The turn's record, or the turn as failed on every call the route never answered in any run, with the calls answered and every reported attempt counted, the earlier runs' that died on the turn included, and what they all said of the route.

    A turn whose last run answered every call is recorded from that run alone, the earlier runs'
    calls counted and heard and nothing more. One whose last run has a failed call is lost with
    every failure any run reported and the turn's whole cost.
    """

    runs: list[Sequence[Classification | None]] = [*answered.earlier, answered.records]
    every = [call for run in runs for call in run if call is not None]
    calls = by_view(views, answered.records)
    failures = [
        failure for run in runs for failure in route_failures(by_view(views, run))
    ]

    if route_failures(calls):
        result = failed_turn(unit, attempts_of(every), failures)
    else:
        result = record_of(unit, render, calls, options)

    return Audited(
        result, answered_of(every), attempts_of(every), route_pressure(every)
    )


def audit_session(
    session: Session, stop: threading.Event, options: Options, run_hold: RunHold
) -> Iterator[Outcome]:
    """The session's outcomes, one per unit in order: its record, or the turn as failed, a Held for each call the route held, and a notice for each worker run that died, until `stop` is set.

    The replies are rendered first, in a folder of this log's own under renders/, then classified in
    one worker run, each run resumed past a worker that dies or times out, or a request it refuses,
    and each worker given its window of requests in flight at once. The classify requests pause
    with every other session's on a budget hold, the renders, which post nothing to the gateway,
    never.
    """

    views = VIEWS[options.views]
    units = session.units
    renders: dict[int, Render | None] = dict.fromkeys(range(len(units)))

    if "third_view" in views:
        requests = [[RenderRequest(text=unit.reply)] for unit in units]
        args = [
            "--out",
            str(renders_folder(session, options.out)),
            "--window",
            str(options.render_window),
        ]
        for outcome in resumed(
            options.workers.render,
            args,
            requests,
            Render,
            options.retry,
            options.clock,
            stop,
            Pacing(options.render_window),
        ):
            if isinstance(outcome, Notice):
                yield outcome
            elif isinstance(outcome, Death):
                del renders[outcome.index]
                unit = units[outcome.index]
                yield lost_turn(
                    unit, "render", [], outcome.runs, outcome.error, views, 0
                )
            else:
                (render,) = outcome.records
                renders[outcome.index] = render

    if stop.is_set():
        return

    kept = list(renders)
    groups = [
        [request_of(units[index], renders[index], view) for view in views]
        for index in kept
    ]
    args = [
        "--model",
        options.model,
        "--window",
        str(options.classify_window),
        *options.retry.args(),
    ]
    for outcome in resumed(
        options.workers.classify,
        args,
        groups,
        Classification,
        options.retry,
        options.clock,
        stop,
        Pacing(options.classify_window, run_hold),
    ):
        if isinstance(outcome, Notice | Held):
            yield outcome
        elif isinstance(outcome, Death):
            unit = units[kept[outcome.index]]
            runs = [*outcome.earlier, outcome.answered]
            yield lost_turn(
                unit,
                "classify",
                runs,
                outcome.runs,
                outcome.error,
                views,
                outcome.carried,
            )
        else:
            unit = units[kept[outcome.index]]
            yield turn_of(unit, renders[kept[outcome.index]], outcome, views, options)


def pressure_of(outcome: Outcome) -> Pressure:
    """What the outcome says of the route: a turn's calls' own word, a worker run that died a retry, and a hold nothing, since the route's budget is per user, not per session in flight."""

    if isinstance(outcome, Notice):
        return "retried"

    if isinstance(outcome, Held):
        return "none"

    return outcome.pressure


def copy_name(session_id: str, content: bytes) -> str:
    """<session_id>-<first 8 of the content's sha256>.jsonl: identical copies share one name, divergent ones sit side by side."""

    return f"{session_id}-{hashlib.sha256(content).hexdigest()[:8]}.jsonl"


def ensure_copy(path: Path, session_id: str, out: Path) -> Path:
    """The log's bytes under sessions/ by their own name, written once. A grown log takes a new name beside its earlier snapshot, and a copy that stops short leaves nothing behind.

    Returns:
        The copy's path, whether it was there already or written now.
    """

    content = path.read_bytes()
    destination = out / "sessions" / copy_name(session_id, content)
    if destination.exists():
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial_copy = destination.with_suffix(".part")
    try:
        partial_copy.write_bytes(content)
        partial_copy.replace(destination)
    except BaseException:
        partial_copy.unlink(missing_ok=True)
        raise

    return destination


def uuids_in(path: Path) -> set[str]:
    """The uuids of a log's records, a saved copy's included.

    Each line is decoded on its own, so a line that is not UTF-8 JSON, the cut last line of a live log
    or of its copy, carries none, as the sessions worker has it.
    """

    uuids: set[str] = set()
    with path.open("rb") as file:
        for raw in file:
            try:
                record = json.loads(raw.decode("utf-8"))
            except ValueError:
                continue

            if isinstance(record, dict) and isinstance(record.get("uuid"), str):
                uuids.add(record["uuid"])

    return uuids


def covered(out: Path) -> set[str]:
    """Every turn uuid some saved copy under sessions/ holds. A sessions/ that cannot be listed is refused, never read as empty."""

    folder = out / "sessions"
    if not folder.exists():
        return set()

    copies = sorted(entry for entry in folder.iterdir() if entry.suffix == ".jsonl")
    return set().union(*(uuids_in(copy) for copy in copies))


def cover_positives(
    records: Sequence[AuditRecord], sources: Sources, out: Path
) -> list[str]:
    """Save a copy for every positive turn no saved copy holds, from a log of this run's walk that holds it.

    Returns:
        The uuids of the positive turns no saved copy and no current log holds, in record order.
    """

    held = covered(out)
    uncovered: list[str] = []
    for record in records:
        if not record.positive or record.uuid in held:
            continue

        source = sources.get((record.session_id, record.uuid))
        if source is None:
            uncovered.append(record.uuid)
            continue

        held |= uuids_in(ensure_copy(source, record.session_id, out))

    return uncovered


def sessions_under(options: Options, done: dict[str, set[str]]) -> Iterator[Session]:
    """Every session under the paths in walk order, from a walk that sends nothing, a log the sessions worker refuses said on stderr and counting for nothing."""

    for session in walked(options, done, threading.Event()):
        if not isinstance(session, Session):
            say(aside_line(session))
            continue

        yield session


def plan(options: Options) -> Plan:
    """Walk the paths and count what a run would do, by session id, sending nothing and writing nothing. A log the sessions worker refuses is said on stderr and counts for nothing.

    Raises:
        ValueError: records.jsonl was written under another tokenizer, threshold, --views, question version or reader rule, or --units names a turn the paths do not hold.
    """

    done = done_turns(existing(options))
    turn_ids: dict[str, set[str]] = {}
    unit_counts: dict[str, int] = {}
    for session in claimed(sessions_under(options, done), done):
        turn_ids.setdefault(session.id, set()).update(
            turn.uuid for turn in session.turns
        )
        if not session.units:
            continue

        unit_counts[session.id] = unit_counts.get(session.id, 0) + len(session.units)

    if options.units is not None:
        turns = {(sid, uuid) for sid, uuids in turn_ids.items() for uuid in uuids}
        refuse_unlisted(options.units, turns)

    chosen = list(unit_counts)[: options.limit]
    units = sum(unit_counts[session_id] for session_id in chosen)

    return Plan(
        sessions=len(turn_ids),
        done=len(turn_ids) - len(unit_counts),
        selected=len(chosen),
        turns=sum(len(turn_ids[session_id]) for session_id in chosen),
        units=units,
        calls=units * len(VIEWS[options.views]),
    )


def run_of(options: Options, ramp: Ramp, tally: Tally, seconds: float) -> Run:
    """The run's record for counts.json: its settings, where the ramp went, its throughput, the turns it lost, the logs it went past, the holds it paused on."""

    rate = 0.0
    if seconds > 0:
        rate = tally.calls * 60 / seconds

    return Run(
        reader_rule=READER_RULE,
        parallel=options.parallel,
        parallel_cap=options.parallel_cap,
        parallel_peak=ramp.peak,
        parallel_end=ramp.target,
        classify_window=options.classify_window,
        render_window=options.render_window,
        retries=options.retry.retries,
        backoff=options.retry.backoff,
        backoff_cap=options.retry.cap,
        calls=tally.calls,
        attempts=tally.attempts,
        seconds=seconds,
        calls_per_minute=rate,
        failed=list(tally.failed),
        refused=list(tally.refused),
        holds=list(tally.holds),
        units=listed_units(options),
    )


def audit(options: Options) -> Counts:
    """Audit the pending sessions, --parallel at a time, appending each turn's record as it completes, one log's turns of one session id in order, then write and return the counts over every record.

    A turn whose call failed past classify's retries, or whose worker died or timed out past the
    audit's, gets no record: it is listed in the counts and on stderr, and a rerun audits it again.
    A log the sessions worker refuses is listed the same way, by its path under the folder walked
    and that folder's place among the paths given, and the walk goes on at the next log. A sessions
    worker that dies is run again from the log in hand, under the same retries, and past them the
    run ends.
    Under --units the walk is done whole before any call, every listed unit checked against the
    turns it found, each session's turns claimed as it is collected, and the sessions with a
    listed turn kept until they run.
    A call the route holds, a Retry-After past --backoff-cap, pauses every session once until that
    time, said on stderr and listed in the counts, and goes to the worker again after.
    When the run ends, every positive turn's uuid is held by a saved copy under sessions/: a positive
    no copy holds yet is copied from a log of this run's walk that holds it, and one no log holds
    either is listed in the counts and on stderr. counts.json is gone while the records are being
    extended, so a failed run leaves no stale counts beside them.

    Raises:
        ValueError: records.jsonl was written under another tokenizer, threshold, --views, question version or reader rule, or --units names a turn the paths do not hold, each before any call.
        WorkerError: a worker exited on its usage, or the sessions worker failed outside any log or died past the retries, once the sessions in flight ended, with every record appended before it standing for a rerun to resume after.
    """

    records = existing(options)
    done = done_turns(records)
    options.tokenizer.load()
    started = options.clock.now()

    walk_stop = threading.Event()
    sources: Sources = {}
    sessions, tally = sessions_of(options, done, sources, walk_stop)

    options.out.mkdir(parents=True, exist_ok=True)
    (options.out / "counts.json").unlink(missing_ok=True)
    path = records_path(options.out)
    ramp = Ramp(target=options.parallel, cap=options.parallel_cap)
    work = partial(audit_session, options=options, run_hold=RunHold())
    flight = in_flight(sessions, work, pressure_of, ramp, walk_stop)

    # Left suspended by an early exit, the walk would hold the sessions worker unwaited and its requests
    # folder in place until garbage collection. The flight closes first, so its walk thread is done with
    # the walk before the walk is closed.
    with (
        path.open("a", encoding="utf-8") as sink,
        contextlib.closing(sessions),
        contextlib.closing(flight),
    ):
        for handed in flight:
            match handed:
                case (session, outcome):
                    tally.take(session, outcome, sink)
                case aside:
                    tally.aside(aside)

    run = run_of(options, ramp, tally, options.clock.now() - started)
    say(
        f"run: {run.calls} calls ({run.attempts} route calls) in {run.seconds / 60:.1f} min, "
        f"{run.calls_per_minute:.1f} calls/min, peak {run.parallel_peak} sessions in flight, "
        f"{len(run.failed)} turn(s) failed, {len(run.refused)} log(s) refused, "
        f"{len(run.holds)} hold(s)"
    )

    written = read_records(path)
    uncovered = cover_positives(written, sources, options.out)
    if uncovered:
        say(
            f"{len(uncovered)} positive turn(s) with no saved copy: {' '.join(uncovered)}"
        )

    counts = counts_of(
        written,
        options.threshold,
        options.known,
        options.tokenizer.name,
        uncovered,
        run,
    )
    (options.out / "counts.json").write_text(
        counts.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    return counts

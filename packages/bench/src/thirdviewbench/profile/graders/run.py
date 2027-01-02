"""The grade run: the reply, and the baseline when given, rendered or taken as written by the modality, every selected grader's questions asked of each judge through the classify call under the audit's retry and hold machinery.

One request per question, each answer kept the moment the judge's worker writes it, whatever its
turn behind a held or lost request, and one vote per answer published whole to votes.jsonl.
"""

import os
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from pydantic import BaseModel

from thirdviewbench.arguments import GivenFolder, PlacedError, scratch_or_out
from thirdviewbench.client import credentials_of
from thirdviewbench.contracts.classify import Classification, ClassifyPrompts
from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.refusal import RefusalError, first_problem, refuse
from thirdviewbench.contracts.render import Render, RenderRequest
from thirdviewbench.contracts.root import is_blank
from thirdviewbench.contracts.votes import (
    GRADERS,
    KEY_SCHEME,
    FactQuestion,
    Modality,
    SkimQuestion,
    StoreHeader,
    Vote,
)
from thirdviewbench.data.audit.chat import Posting
from thirdviewbench.data.audit.classify import Classify, classify
from thirdviewbench.data.audit.notices import hold_line
from thirdviewbench.data.audit.parallel import say
from thirdviewbench.data.audit.retry import (
    Called,
    Carried,
    Clock,
    Death,
    Held,
    Notice,
    Pacing,
    Retry,
    RunHold,
    Runner,
    resumed,
    worker_runner,
)
from thirdviewbench.profile.graders import checklist, facts, skim
from thirdviewbench.profile.graders.questions import GraderSet
from thirdviewbench.profile.graders.records import (
    Ask,
    Given,
    NamedProfile,
    Rendered,
    Written,
)
from thirdviewbench.profile.graders.store import ANSWERS_FILE, Store
from thirdviewbench.readers.question_sets import SetSource
from thirdviewbench.readers.refused import why
from thirdviewbench.readers.unread import is_link_at, is_there
from thirdviewbench.workers import (
    GENERATED,
    SCRIPTS,
    Endpoints,
    GroupedModel,
    ProtocolError,
    WorkerError,
    WorkerShapeError,
    from_root,
    generated_current,
    refuse_ungrouped,
)

# The requests in flight at once in each worker: gateway calls for classify, browser contexts for render.
DEFAULT_WINDOW = 4

# What a run writes: under the image modality the render worker's PNG files under the scratch store or --out, and under --out the resume store and one vote per line.
RENDERS_FOLDER = "renders"
VOTES_FILE = "votes.jsonl"

# The votes are written to this file beside votes.jsonl first and renamed into place once whole, so a failed run leaves no votes.jsonl at all.
PART_SUFFIX = ".part"

# The files grade itself writes under --out, the only ones a line names by --out's spelling.
OWN_FILES = (ANSWERS_FILE, VOTES_FILE, VOTES_FILE + PART_SUFFIX)

# Why a run with no grader to run is refused, before any worker starts.
NOTHING_TO_GRADE = (
    "nothing to grade: give --baseline, --facts, or a profile with check lines"
)


@dataclass(frozen=True)
class Workers:
    """The workers a run drives: the render worker's script, the real one under SCRIPTS, and the classify call. The tests put stand-ins here."""

    render: Path = SCRIPTS / "render.mts"
    classify: Classify = classify


class InputError(ValueError):
    """An input the run cannot take, said by the flag and the kind, never by the text given: the command prints it whole as its usage error."""


@dataclass(frozen=True)
class Judges:
    """The judge models, one classify run each under its own endpoint group: at least one, none blank, none twice.

    Attributes:
        ids: the models as --judges named them, NAME:model each, in its order.
    """

    ids: tuple[GroupedModel, ...]

    def __post_init__(self) -> None:
        """Refuse no judge, a blank id, or one named twice, which would double its paid calls.

        Raises:
            InputError: the ids are empty, one is blank, or one repeats.
        """

        if not self.ids:
            raise InputError("no judge is named")

        if any(is_blank(judge.id) for judge in self.ids):
            raise InputError("a judge's id is blank")

        twice = sorted({str(judge) for judge in self.ids if self.ids.count(judge) > 1})
        if twice:
            raise InputError(f"{', '.join(twice)} named twice")


@dataclass(frozen=True)
class Queried:
    """The reader's request, held once, with what the two default graders judge against it: the no-rule reply for skim, the query's facts for the facts grader, either, both or neither, the checklist carrying the query alone.

    Attributes:
        query: the reader's request, which every grader's prompts carry.
        baseline: the no-rule reply's Markdown; None runs no skim.
        facts: the facts, in the query's order; None runs no facts grader.
    """

    query: str
    baseline: str | None = None
    facts: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        """Refuse a blank query, a blank baseline, no fact, or a blank fact.

        Raises:
            ValueError: any of those.
        """

        if is_blank(self.query):
            raise InputError("the query is blank")

        if self.baseline is not None and is_blank(self.baseline):
            raise InputError("the baseline is blank")

        if self.facts is not None and not self.facts:
            raise InputError("no fact is given")

        blank = [n for n, fact in enumerate(self.facts or (), 1) if is_blank(fact)]
        if blank:
            raise InputError(
                f"fact {blank[0]} is blank, and a fact is one line that says something"
            )

    @property
    def alone(self) -> bool:
        """Whether the query comes with neither a baseline nor facts: then the checklist alone carries it, and a profile with no check lines has nothing to grade."""

        return self.baseline is None and self.facts is None


@dataclass(frozen=True)
class Options:
    """One run's inputs, each read and resolved at the command line, holding no state the run refuses.

    Attributes:
        profile: the resolved profile, whose reader line goes into every request and whose check lines are the checklist.
        reply: the reply's Markdown, as the model wrote it, not blank.
        judges: the judge models, each asked every question through its own group's endpoint.
        endpoints: the endpoint groups by name, one of which each judge names; the classify run for a judge posts under its group's flags, and the render worker is local and takes none.
        out: where answers.jsonl and votes.jsonl go, and renders/ without a scratch store: as given, which every line spells, and resolved, which the run writes under.
        questions: the question set asked under.
        code: the code the run runs under, read once by the command at its start, which the store's header names.
        modality: how the judges are given the reply: image, rendered and attached, or text, its Markdown in the prompt with nothing rendered.
        queried: the query with the baseline and the facts: skim and the facts grader run on what is beside it, and the checklist carries the query; None runs neither, and the checklist asks without it.
        scratch: the scratch store renders/ goes under in place of --out; None keeps it under --out.
        retry: the classify call's retry settings, applied here to a worker that dies.
        window: requests in flight at once in each worker.
        clock: where the run reads the wall clock and waits out a hold.
        workers: the workers driven.
    """

    profile: NamedProfile
    reply: str
    judges: Judges
    endpoints: Endpoints
    out: GivenFolder
    questions: SetSource[GraderSet]
    code: RunCode
    modality: Modality = "image"
    queried: Queried | None = None
    scratch: GivenFolder | None = None
    retry: Retry = field(default_factory=Retry)
    window: int = DEFAULT_WINDOW
    clock: Clock = field(default_factory=Clock)
    workers: Workers = field(default_factory=Workers)
    prompts: SetSource[ClassifyPrompts] = field(kw_only=True)

    def __post_init__(self) -> None:
        """Refuse a blank reply, a run with no grader to run, a window under one, a judge on no group named, or a code no run writes.

        Raises:
            ValueError: the reply is blank; no baseline, no facts and no check lines; the window is below one; or a judge's group is not among the endpoints.
        """

        if is_blank(self.reply):
            raise InputError("the reply is blank")

        queried = self.queried
        if (queried is None or queried.alone) and self.profile.profile.check is None:
            raise InputError(NOTHING_TO_GRADE)

        if self.window < 1:
            raise InputError(f"a window is one request or more, not {self.window}")

        refuse_ungrouped(self.endpoints, self.judges.ids)


class GradeError(Exception):
    """A worker or a judge failed, said by the worker, the question's recorded and wire names and the failure's kind, never by a worker's or a route's words."""


class PublishedError(Exception):
    """votes.jsonl, or a link at its name, is already under --out: a run publishes once, and a rerun after a failure goes into the same folder while it is not there yet."""


def out_file(out: GivenFolder, error: OSError) -> str | None:
    """The file of the run's own an OS error names, by name: answers.jsonl, votes.jsonl or its part file under --out; None for an error naming none of them, a worker's temp file under --out among the rest."""

    if error.filename is None:
        return None

    own = {out.path / name: name for name in OWN_FILES}

    return own.get(Path(error.filename))


def placed_at_worker[Item](
    outcomes: Iterable[Item], out: GivenFolder, name: str
) -> Iterator[Item]:
    """`outcomes` as they come, an OS error of the worker's own among them raised again placed at the worker's name: its stderr file or its executable, whose path no line may carry.

    One naming a file under --out, the store's inside a callback, passes as it is.
    """

    try:
        yield from outcomes
    except PlacedError:
        # Placed already, by the classify call at an image it could not read: the place stands.
        raise
    except OSError as error:
        if out_file(out, error) is not None:
            raise

        refuse(PlacedError(name, error))


def said(ask: Ask) -> str:
    """A question as a failure names it: the grader, the readable name, the wire name, and what it was about."""

    asked = ask.asked
    if isinstance(asked, SkimQuestion):
        return f"skim {asked.name} ({ask.wire}, sample {asked.sample})"

    if isinstance(asked, FactQuestion):
        return f"facts {asked.name} ({ask.wire}, fact {asked.fact})"

    return f"checklist {asked.name} ({ask.wire}, line {asked.line})"


def asks_of(options: Options, given: Sequence[Given]) -> list[Ask]:
    """Every question the run asks of each judge, in grader order: skim over the reply and the baseline when one was given, the facts grader when facts were, and the checklist for the profile's check lines, over the reply first among `given`.

    The checklist carries the query when one was given.
    """

    reader = options.profile.profile.reader
    texts = options.questions.texts
    sample = given[0]
    queried = options.queried

    asked: list[Ask] = []
    if queried is not None and queried.baseline is not None:
        asked.extend(skim.asks(sample, given[1], reader, queried.query, texts))

    if queried is not None and queried.facts is not None:
        asked.extend(facts.asks(sample, queried.facts, reader, queried.query, texts))

    lines = options.profile.profile.check
    if lines is not None:
        query = None if queried is None else queried.query
        asked.extend(checklist.asks(sample, lines, reader, texts, query))

    return asked


def plan_line(asked: Sequence[Ask], judges: int, carried: int) -> str:
    """The run's paid calls, said before the first: the questions per grader that runs, times the judges, and how many of those the store carries from an earlier run."""

    counts = Counter(ask.asked.grader for ask in asked)
    per_grader = ", ".join(
        f"{grader} {counts[grader]}" for grader in GRADERS if counts[grader]
    )
    line = (
        f"plan: {len(asked)} questions ({per_grader}) x {judges} judge(s) "
        f"= {len(asked) * judges} calls"
    )
    if carried:
        line += f", {carried} carried from an earlier run"

    return line


def through[Record: BaseModel](
    options: Options,
    runner: Runner[Record],
    name: str,
    groups: Sequence[Sequence[BaseModel]],
    stop: threading.Event,
    run_hold: RunHold | None,
    named: Callable[[int], str],
    arrived: Callable[[int, Record], None],
) -> None:
    """Every group's one record through the worker under the audit's retry and hold machinery, each handed to `arrived` the moment the worker writes it, whatever its turn in the runner's order; a hold and a rerun said on stderr.

    A group the worker never answered is said once the last outcome is in, so every answer the
    worker wrote is in the caller's hands before any wait and before the run ends on any failure.

    Args:
        options: the run, for its retry policy, its window and its clock.
        runner: the worker, as a runner.
        name: the worker's name, which every failure says.
        groups: one request per group.
        stop: the event the worker's waits end on.
        run_hold: the run's hold, for a worker that posts to the endpoint; None for one that does not.
        named: how a failure names the group at an index.
        arrived: where each record goes, with its group's index.

    Raises:
        GradeError: the worker never answered a group, ended the run before answering one, wrote a record outside its contract, or answered outside the run's protocol, said by the worker, the group's name where one is and the failure's kind.
        PlacedError: an OS error of the worker's own, placed at the worker by placed_at_worker().
    """

    pacing = Pacing(
        options.window, run_hold, lambda place, answer: arrived(place[0], answer)
    )
    outcomes = resumed(runner, name, groups, options.retry, options.clock, stop, pacing)
    deaths: list[str] = []
    handed: set[int] = set()
    try:
        for outcome in placed_at_worker(outcomes, options.out, name):
            if isinstance(outcome, Notice):
                say(outcome.said)
                continue

            if isinstance(outcome, Held):
                say(hold_line(outcome.hold, outcome.left))
                continue

            # A call's word is the flight's ramp's; the grader paces nothing by it.
            if isinstance(outcome, Called | Carried):
                continue

            if isinstance(outcome, Death):
                # Said after the last outcome, so every answer the worker still writes arrives first.
                deaths.append(f"{outcome.error}, on {named(outcome.index)}")
                continue

            handed.add(outcome.index)
    except WorkerError as error:
        refuse(GradeError(f"{error}, before answering"))
    except UnicodeDecodeError:
        refuse(GradeError(f"{name} wrote a line that is not UTF-8"))
    except WorkerShapeError as error:
        refuse(GradeError(str(error)))
    except (ProtocolError, RefusalError) as error:
        # The audit's runner refuses a worker outside the run's protocol, and a record a worker in this process built outside its contract, in the run's own words, never the worker's.
        refuse(GradeError(f"{name} answered outside the run: {error}"))

    if deaths:
        raise GradeError(deaths[0])

    # A run that ended with a group open is no run to publish: nothing stands in for the group's vote.
    missing = [index for index in range(len(groups)) if index not in handed]
    if missing:
        raise GradeError(f"{name} ended the run before answering {named(missing[0])}")


def texts_of(options: Options) -> list[str]:
    """The reply's text, and the baseline's when skim runs, in that order: what the judges are given, rendered or as written."""

    texts = [options.reply]
    if options.queried is not None and options.queried.baseline is not None:
        texts.append(options.queried.baseline)

    return texts


def rendered(options: Options, texts: Sequence[str]) -> list[Render]:
    """The render of each of `texts`, the reply's then the baseline's, through one render worker run into renders/ under the scratch store or --out.

    Raises:
        GradeError: the worker never rendered one of them.
    """

    requests = [[RenderRequest(text=text)] for text in texts]
    names = ["the reply", "the baseline"]
    store = scratch_or_out(options.scratch, options.out.path)
    args: list[str | Path] = [
        "--out",
        store / RENDERS_FOLDER,
        "--window",
        str(options.window),
    ]
    records: dict[int, Render] = {}

    def kept(index: int, render: Render) -> None:
        records[index] = render

    through(
        options,
        worker_runner(options.workers.render, args, Render),
        options.workers.render.name,
        requests,
        threading.Event(),
        None,
        lambda index: names[index],
        kept,
    )

    return [records[index] for index in range(len(requests))]


def given_of(options: Options) -> list[Given]:
    """The reply, and the baseline when skim runs, as the judges are given them under the run's modality: rendered through the render worker, or as written, which starts no worker.

    Raises:
        GradeError: the render worker never rendered one of them.
    """

    texts = texts_of(options)
    if options.modality == "text":
        return [Written(text) for text in texts]

    return [Rendered(render) for render in rendered(options, texts)]


def unanswered(classification: Classification) -> str:
    """Why a classification answers nothing, by kind alone: the hold the route asked for, or its failure, never the route's or the reply's words."""

    hold = classification.hold
    if hold is not None:
        return "held by the route past the run"

    failure = classification.failure
    if failure is None:
        raise ValueError(
            "a classification without an answer carries its failure or its hold"
        )

    return f"failed on all {classification.attempts} attempt(s): {failure.by_kind}"


def vote_of(
    ask: Ask,
    classification: Classification,
    options: Options,
    settings_hash: str | None,
    judge: GroupedModel,
) -> Vote:
    """The vote one classification is, under the run's profile, modality and question set, by the judge it was asked of, whose id the classification answers under.

    Raises:
        GradeError: the classification answers nothing, the route having failed or held the request, or its answer is outside the question, said by place and never by its words.
    """

    if classification.model is None:
        raise GradeError(
            f"{judge} answered no question of {said(ask)}: {unanswered(classification)}"
        )

    answer = classification.answers.get(ask.wire)
    if answer is None:
        raise GradeError(f"{judge} answered nothing under the wire name of {said(ask)}")

    fields = {
        "asked": ask.asked,
        "judge": judge.id,
        "endpoint": judge.endpoint,
        "model": classification.model,
        "profile": options.profile.name,
        "profile_hash": options.profile.hash,
        "modality": options.modality,
        "settings_hash": settings_hash,
        "questions_sha256": options.questions.sha256,
        "prompts_sha256": options.prompts.sha256,
        "offered": ask.offered,
        "answer": answer.model_dump(),
    }
    try:
        return Vote.model_validate(fields)
    except RefusalError as error:
        refuse(
            GradeError(
                f"{judge} answered {said(ask)} outside the question: "
                f"{first_problem(error.error, fields, Vote)}"
            )
        )


def judged(
    options: Options,
    judge: GroupedModel,
    asked: Sequence[Ask],
    settings_hash: str | None,
    run_hold: RunHold,
    store: Store,
) -> list[Vote]:
    """One judge's votes: every ask the store does not carry, through one classify run under the judge's model on its group's endpoint, each answer validated against its question and kept the moment it is written.

    An answer is kept whatever its turn behind a held or lost request, and the votes come back in
    the asks' order once every ask has an answer.

    Raises:
        GradeError: the worker never answered a request, the route failed one past the retries, or an answer is outside its question or under another judge than the one asked, said once every other answer of the run was kept.
    """

    votes: dict[int, Vote] = {}
    sending: list[int] = []
    for index, ask in enumerate(asked):
        kept = store.carried(judge, options.modality, ask.asked, ask.request)
        if kept is None:
            sending.append(index)
        else:
            votes[index] = vote_of(ask, kept, options, settings_hash, judge)

    refused: list[GradeError] = []

    def arrived(position: int, record: Classification) -> None:
        # An answer under another judge, or outside its question, is never kept, and said once every answer the worker still writes is kept; the worker's returned model is a stored value and reaches no line.
        index = sending[position]
        if record.requested_model != judge.id:
            refused.append(
                GradeError(
                    f"{judge} was asked {said(asked[index])} and another model answered it"
                )
            )
            return

        try:
            votes[index] = vote_of(asked[index], record, options, settings_hash, judge)
        except GradeError as error:
            refused.append(error)
            return

        store.keep(
            judge, options.modality, asked[index].asked, asked[index].request, record
        )

    stop = threading.Event()
    credentials = credentials_of(options.endpoints.values(), os.environ)
    posting = Posting(
        judge.id,
        options.endpoints[judge.endpoint],
        options.retry,
        options.clock,
        stop,
        credentials=credentials,
    )
    through(
        options,
        partial(options.workers.classify, posting, options.prompts.texts),
        "classify",
        [[asked[index].request] for index in sending],
        stop,
        run_hold,
        lambda position: said(asked[sending[position]]),
        arrived,
    )

    if refused:
        raise refused[0]

    return [votes[index] for index in range(len(asked))]


def header_of(options: Options, given: Sequence[Given]) -> StoreHeader:
    """The run's identity as the store keeps it: what every answer of the run is bought under."""

    baseline = given[1].text_hash if len(given) == 2 else None

    return StoreHeader(
        kind="header",
        key_scheme=KEY_SCHEME,
        reply=given[0].text_hash,
        baseline=baseline,
        profile_hash=options.profile.hash,
        modality=options.modality,
        settings_hash=given[0].settings_hash,
        questions_sha256=options.questions.sha256,
        prompts_sha256=options.prompts.sha256,
        code=options.code,
    )


def grade(options: Options) -> list[Vote]:
    """Grade the reply: refuse an output already there, open the resume store and the part file, render the replies or take them as written by the modality, take the store's header, and say the paid calls on stderr as one line.

    The store's cut last line is kept or dropped and said once. Ask every selected grader's
    questions of each judge that the store does not carry, and publish one vote per answer to
    votes.jsonl under --out, written beside and renamed into place once every judge answered.

    Returns:
        The votes published, in the order written: judge by judge, each in grader order.

    Raises:
        PublishedError: votes.jsonl, or a link at its name, is already under --out, before any worker starts.
        PlacedError: a generated module cannot be read, placed at generated/<module> as the comparison raises it, or naming no file, placed at the folder; or a worker could not be started or driven, placed at the worker.
        StaleGeneratedError: a schema module under generated/ is missing or behind the contracts, before any worker starts.
        StoreError: answers.jsonl under --out holds a line outside its shape, or was written under another run.
        GradeError: a worker or a judge failed.
        OSError: --out cannot be made, with no file named, the part file or the store cannot be opened for writing, before any paid call, or the store or votes.jsonl cannot be written; a failed run leaves no part file behind.
    """

    path = options.out.path / VOTES_FILE
    if is_link_at(path) or is_there(path):
        raise PublishedError(VOTES_FILE)

    try:
        generated_current()
    except PlacedError:
        raise
    except OSError as error:
        # The folder's name from the repository root is safe to say; the error's own path under it is not.
        refuse(PlacedError(str(from_root(GENERATED)), error))

    try:
        options.out.path.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        # The failure may name a missing parent of --out, a path the operator never typed: the flag alone stands for the place.
        refuse(type(error)(error.errno, why(error)))
    # Both opened before any paid call, so a folder the votes or the store cannot land in costs nothing.
    store = Store(options.out.path / ANSWERS_FILE)
    part = path.with_name(path.name + PART_SUFFIX)
    try:
        with part.open("w", encoding="utf-8"):
            pass

        given = given_of(options)
        store.opened(header_of(options, given))
        if store.healed is not None:
            say(f"{options.out.as_given(ANSWERS_FILE)}: {store.healed}")

        asked = asks_of(options, given)
        carried = sum(
            store.carried(judge, options.modality, ask.asked, ask.request) is not None
            for judge in options.judges.ids
            for ask in asked
        )
        say(plan_line(asked, len(options.judges.ids), carried))

        run_hold = RunHold()
        votes: list[Vote] = []
        for judge in options.judges.ids:
            votes.extend(
                judged(options, judge, asked, given[0].settings_hash, run_hold, store)
            )

        part.write_text(
            "".join(vote.model_dump_json() + "\n" for vote in votes), encoding="utf-8"
        )
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)

    return votes

"""One run per stage of a session: the drafters' and the scorers' calls through the draft call, the embedder's through the embed call.

Each run goes under the run's budget hold, every send is authorized in the ledger before it goes
out and resolved as its record comes, the retries are rounds of new sends, and a call the route
never answered past them ends the session.
"""

import os
import threading
from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

from pydantic import BaseModel

from thirdviewbench.client import credentials_of
from thirdviewbench.contracts.draft import Draft
from thirdviewbench.contracts.embed import Embedding, EmbedRequest
from thirdviewbench.contracts.root import SessionId
from thirdviewbench.data.audit.chat import Posting
from thirdviewbench.data.audit.retry import (
    Called,
    Clock,
    Death,
    Held,
    Notice,
    Pacing,
    Place,
    Retry,
    RunHold,
    Runner,
    RunnerRefusalError,
    resumed,
)
from thirdviewbench.data.build.draft.draft import Drafting, draft
from thirdviewbench.data.build.draft.ledger import (
    CapError,
    Ledger,
    Posted,
    Resolution,
    Worker,
    asked_wait,
    resolution_of,
    retryable,
)
from thirdviewbench.data.build.draft.records import (
    CLIENT_ERRORS,
    OVERSIZE_STATUSES,
    SERVER_ERRORS,
    OversizeStatus,
)
from thirdviewbench.data.build.embedder import Embed, embed
from thirdviewbench.workers import SCRIPTS, Endpoints, GroupedModel

# A failed draft the drafter brought on itself: a reply refused, not JSON or outside its schema, which no retry mends and no transport caused.
SHAPE = "shape"

# The embed call's name in the ledger and in a notice, where a worker's script name stood.
EMBED = "embed"


class UnansweredError(Exception):
    """A call the route never answered past the retries, or a worker that died, timed out or refused on it: the session has no line, and a rerun drafts it again."""


class HaltedError(Exception):
    """The run stopped before the session's calls were all answered: the session ends with nothing said of it."""


class OversizeError(Exception):
    """The provider judged a request too long, with a 400 or a 413: the session ends dropped as oversize with the status, never asked again."""

    def __init__(self, status: OversizeStatus) -> None:
        super().__init__(f"HTTP {status}")
        self.status: OversizeStatus = status


class ProviderRefusedError(Exception):
    """The provider refused a request with a 4xx the policy never asks again, other than the two that say the request was too long: the session ends dropped with the status, never asked again."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


def provider_end(
    records: Iterable[Posted],
) -> OversizeError | ProviderRefusedError | None:
    """The provider's end of the session among the records, or None: the first record that failed on a 4xx the policy never asks again, a 400 or a 413 as too long, any other as refused.

    A 408, a 429 and every 5xx are the retry policy's, and a connection error or a timeout is
    no verdict, so neither ends the session here. Among several such records of one round the
    first in request order decides, an oversize status and a refused one alike: the session
    ends once, under that record's reason. Read on every call's record, a drafter's, a scorer's
    or the embedder's alike, where the stage reads them, so a new call kind is covered by
    construction.
    """

    for record in records:
        failure = record.failure
        if failure is None or failure.kind != "status" or failure.status is None:
            continue

        status = failure.status
        if retryable(record) or not CLIENT_ERRORS <= status < SERVER_ERRORS:
            continue

        oversize = next((known for known in OVERSIZE_STATUSES if known == status), None)
        if oversize is not None:
            return OversizeError(oversize)

        return ProviderRefusedError(status)

    return None


@dataclass(frozen=True)
class Scripts:
    """The sessions worker's script, and the draft and embed calls beside it, which run in this process, the draft call for the drafters and the scorers alike. The tests put stand-ins for the two calls here."""

    sessions: Path = SCRIPTS / "sessions.mts"
    draft: Drafting = draft
    embed: Embed = embed


@dataclass(frozen=True)
class Models:
    """The models a run names, each as NAME:model on one of the endpoint groups: each role's calls go to its group through a run of its own, the drafters' requests split by group.

    Attributes:
        drafters: the chat models that write the candidates, in --drafters order, through the draft call.
        scorers: the chat models whose scores are averaged, in --scorers order, each judging a candidate list in one call through the draft call.
        pilot_scorers: the chat models judging every list beside them, their scores recorded and never averaged, in --pilot-scorers order.
        embedder: the embed call's model.
        endpoints: the endpoint groups by name.
    """

    drafters: Sequence[GroupedModel]
    scorers: Sequence[GroupedModel]
    pilot_scorers: Sequence[GroupedModel]
    embedder: GroupedModel
    endpoints: Endpoints

    @property
    def judges(self) -> list[GroupedModel]:
        """Every model that judges a candidate list: the averaged scorers, then the pilot ones."""

        return [*self.scorers, *self.pilot_scorers]


@dataclass(frozen=True)
class Limits:
    """The run's two brakes, which every session shares: the route's hold every call waits behind, and the ledger every call is authorized in under --max-calls."""

    run_hold: RunHold
    ledger: Ledger


@dataclass
class Accounting[Record: Draft | Embedding]:
    """One worker run's sends in the ledger, place by place: a line is authorized before it goes out, its record resolves the send it answers, and the run's end resolves the sends still open as lost.

    Attributes:
        ledger: the run's calls under --max-calls.
        requests: the batch, each request's model read off it for its send.
        flag: the worker's --model, the model a request naming none is charged to.
        session: the session's id, on every send and in the refusal's place.
        stage: the worker's name, on every send and in the refusal's place.
        attempt: per request index, the attempt the current round makes.
        run: the worker run within the stage, counted from 1.
        open: per place sent in the current run, its send id.
        refused: the cap's refusal once a send was refused, after which no line goes out.
    """

    ledger: Ledger
    requests: Sequence[BaseModel]
    flag: GroupedModel
    session: SessionId
    stage: Worker
    attempt: dict[int, int]
    run: int = 1
    open: dict[Place, int] = field(default_factory=dict)
    refused: CapError | None = None

    def send(self, place: Place) -> bool:
        """Whether the line at `place` may go out: its send authorized, or the cap's refusal kept and nothing sent, now or after."""

        if self.refused is not None:
            return False

        index = place[0]
        send_id = self.ledger.authorize(
            charged_to(self.requests[index], self.flag),
            self.session,
            self.stage,
            self.run,
            self.attempt.get(index, 1),
        )
        if send_id is None:
            self.refused = self.ledger.refusal(
                f"session {self.session} in the {self.stage} stage"
            )
            return False

        self.open[place] = send_id

        return True

    def settle(self, place: Place, resolution: Resolution) -> None:
        """The send open at `place` settles in the ledger as `resolution`; nothing when no send is open there. Named apart from a path's resolve, which the census reads by name."""

        send_id = self.open.pop(place, None)
        if send_id is not None:
            self.ledger.resolve(send_id, resolution)

    def resolved(self, place: Place, record: Record) -> None:
        """The record at `place` was read: it resolves the send open there by what it says."""

        self.settle(place, resolution_of(record))

    def run_ended(self) -> None:
        """The worker run ended: every send still open is lost, and the next run counts on."""

        self.ledger.resolve_lost(self.open.values())
        self.open.clear()
        self.run += 1


@dataclass(frozen=True)
class Problem:
    """What a model did short of a failure, by name, handed up as it is seen, so the report counts it whatever ends the session."""

    name: str


# What a stage hands up before a session's end, as it comes: each call answered or held, a call that began the run's pause, a notice of a worker run that died, and a problem seen.
type Interim = Called | Held | Notice | Problem

# The problems a stage reads off one answered record, by the request's place, by name and as many as the record carries: judged as the record comes, so no death or stop after it loses the count.
type ProblemOf[Record] = Callable[[int, Record], Sequence[str]]

# Where a stage hands each record by the request's place as it comes, so a caller holds every answer the run paid for when a later request ends the run.
type KeptBy[Record] = Callable[[int, Record], None]


@dataclass(frozen=True)
class Heard[Record: Draft | Embedding]:
    """What one round of the worker heard: the records by request index, the first death of a lost group, on which the stage stops, and the refusal of a request by the call, which ended the round with the records before it in hand.

    Attributes:
        records: every record the round heard, by the request's index.
        death: the first death of a lost group, None when none died.
        refused: the call's refusal that ended the round, the draft call's RefusedRequestError among them, None when the round ran to its end.
    """

    records: dict[int, Record]
    death: Death[Record] | None = None
    refused: RunnerRefusalError | None = None


@dataclass(frozen=True)
class Stage:
    """What every run of one session shares: the sessions script and the two calls, the models on their groups, the pacing and the retries, the run's hold, the clock and the stop.

    Attributes:
        scripts: the sessions worker's script and the draft and embed calls.
        models: the roles' models, each on its endpoint group, whose flags its run takes.
        window: the requests in flight at once per run.
        retry: the retries, passed to the calls at zero, since the retries are the stage's own rounds.
        clock: where the waits are slept.
        run_hold: the run's budget hold, which every call waits behind.
        stop: set once the run wants nothing more.
        ledger: the run's calls under --max-calls, every line authorized in it.
        session: the session's id, on every send and in the cap's refusal.
        widths: the widths of the session's vectors so far, one while the embedder is consistent.
    """

    scripts: Scripts
    models: Models
    window: int
    retry: Retry
    clock: Clock
    run_hold: RunHold
    stop: threading.Event
    ledger: Ledger
    session: SessionId
    widths: set[int] = field(default_factory=set)

    def posting(self, model: GroupedModel) -> Posting:
        """How a call posts under `model` on its group's endpoint, with the clock and the stop, at zero retries: one attempt per send, the retries being the stage's own rounds, the hold past the cap still the route's."""

        credentials = credentials_of(self.models.endpoints.values(), os.environ)

        return Posting(
            model.id,
            self.models.endpoints[model.endpoint],
            replace(self.retry, retries=0),
            self.clock,
            self.stop,
            credentials=credentials,
        )

    def drafter(self, model: GroupedModel) -> Runner[Draft]:
        """The draft call as a runner under `model` on its group's endpoint, a drafter's or a scorer's, each request free to name its own model on that group."""

        return partial(self.scripts.draft, self.posting(model))

    def embedder(self) -> Runner[Embedding]:
        """The embed call as a runner under the embedder's model on its group's endpoint."""

        return partial(self.scripts.embed, self.posting(self.models.embedder))

    def ran[Record: Draft | Embedding](
        self,
        runner: Runner[Record],
        name: str,
        worker: Worker,
        model: GroupedModel,
        requests: Sequence[BaseModel],
        problem_of: ProblemOf[Record],
        kept_by: KeptBy[Record] | None = None,
    ) -> Generator[Interim, None, list[Record]]:
        """Every request's record, in request order, through as many runs of `runner`, named `name` in the ledger's `worker` stage, under `model` on its group's endpoint as it takes, each line one paid call authorized in the ledger.

        The runner makes one attempt per line; a record whose failure the policy asks again is
        asked again in a later round, as a new send, up to the retries: after the route's own
        Retry-After when a failure of the round carries one, the longest of them, else the
        policy's jittered wait.
        A Called, a Held or a Notice is handed on as it comes, every record handed to `kept_by`
        when the caller gave one, and the problem a record carries counted.

        Raises:
            OversizeError: the provider answered a request with a 400 or a 413, read as the round's records come: the session ends, no further round is sent.
            ProviderRefusedError: the provider answered a request with another 4xx the policy never asks again, read the same way.
            RunnerRefusalError: a call refused a request; an earlier provider verdict in the round takes precedence over any call's refusal.
            CapError: a send would pass --max-calls: nothing more is sent, every reply outstanding is drained and resolved first.
            UnansweredError: the worker died, timed out or refused on a request past the retries, or a request failed past them.
            HaltedError: the run stopped before every request was answered.
        """

        accounting: Accounting[Record] = Accounting(
            self.ledger, requests, model, self.session, worker, {}
        )
        records: dict[int, Record] = {}
        death: Death | None = None
        pending = list(range(len(requests)))
        for round_number in range(self.retry.retries + 1):
            if round_number:
                asked = asked_wait(records[index] for index in pending)
                wait = self.retry.wait(round_number) if asked is None else asked
                self.clock.sleep(wait, self.stop)
            for index in pending:
                accounting.attempt[index] = round_number + 1
            heard = yield from self.round(
                runner, name, requests, pending, problem_of, accounting, kept_by
            )
            records.update(heard.records)
            # The provider's verdict on the session is final, whatever else the round met, a later request's refusal or a death among them: no further round, no retry of the rest.
            ended = provider_end(records[index] for index in sorted(records))
            if ended is not None:
                raise ended

            if heard.refused is not None:
                raise heard.refused

            if heard.death is not None:
                death = heard.death
                break

            pending = [
                i for i in pending if i in heard.records and retryable(heard.records[i])
            ]
            if not pending or accounting.refused is not None:
                break

        if accounting.refused is not None:
            raise accounting.refused

        if death is not None:
            raise UnansweredError(str(death.error))

        if len(records) < len(requests):
            raise HaltedError

        return [records[index] for index in range(len(requests))]

    def round[Record: Draft | Embedding](
        self,
        runner: Runner[Record],
        name: str,
        requests: Sequence[BaseModel],
        pending: Sequence[int],
        problem_of: ProblemOf[Record],
        accounting: Accounting[Record],
        kept_by: KeptBy[Record] | None = None,
    ) -> Generator[Interim, None, Heard[Record]]:
        """One round of `runner`, the worker named `name`, over the pending requests: each record by its request index, every one's problem counted, with the first death of a lost group.

        Each record is handed to `kept_by` by its request index as it comes when the caller gave
        one, so the caller holds every answer the run paid for when a later request ends the run.
        A request a call refuses, by any RunnerRefusalError, ends the round where its refusal
        comes, the records before it kept in hand with the refusal: the stage reads them for the
        provider's verdict before it raises the refusal.
        """

        groups = [[requests[index]] for index in pending]
        answered: dict[int, Record] = {}
        death: Death[Record] | None = None
        outcomes = resumed(
            runner,
            name,
            groups,
            self.retry,
            self.clock,
            self.stop,
            Pacing(
                self.window,
                self.run_hold,
                before_send=lambda place: accounting.send(
                    (pending[place[0]], place[1])
                ),
                resolved=lambda place, got: accounting.resolved(
                    (pending[place[0]], place[1]), got
                ),
                run_ended=accounting.run_ended,
            ),
        )
        refused = None
        try:
            for outcome in outcomes:
                if isinstance(outcome, Called | Held | Notice):
                    yield outcome
                    continue

                if isinstance(outcome, Death):
                    death = death or outcome
                    continue

                if not hasattr(outcome, "records"):
                    continue

                (got,) = outcome.records
                index = pending[outcome.index]
                answered[index] = got
                if kept_by is not None:
                    kept_by(index, got)
                for problem in problem_of(index, got):
                    yield Problem(problem)
        except RunnerRefusalError as error:
            # An earlier provider verdict takes precedence over any call's refusal, so the round keeps its records for the stage to read first.
            refused = error
        finally:
            accounting.run_ended()

        return Heard(answered, death, refused)

    def embedded(
        self, requests: Sequence[EmbedRequest]
    ) -> Generator[Interim, None, list[Embedding]]:
        """The embedder's answers, one per request with a vector per text in the texts' order, every vector of the one width the session's vectors have had so far.

        Raises:
            UnansweredError: a request the route never answered or answered outside its shape, by its place and the failure's kind, a record of another count of vectors than texts, or a vector of another width than the session's so far.
            OversizeError: a 400 or a 413 from the embedder, through the stage's run, which reads it like a drafter's or a scorer's.
            ProviderRefusedError: another 4xx the policy never asks again, the same way.
        """

        # An embedding is its vectors or a failure, never a problem short of one.
        records = yield from self.ran(
            self.embedder(),
            EMBED,
            EMBED,
            self.models.embedder,
            requests,
            lambda _, _got: (),
        )
        for position, (request, got) in enumerate(
            zip(requests, records, strict=True), 1
        ):
            if got.failure is not None:
                raise UnansweredError(
                    f"embed request {position} of {len(records)} failed, {got.failure.words}"
                )

            if len(got.vectors) != len(request.texts):
                raise UnansweredError(
                    f"embed request {position} of {len(records)}: {len(got.vectors)} vector(s) for {len(request.texts)} text(s)"
                )

        # Every vector of the session passes here, so a width that changed between two rounds is caught before the walk compares them.
        self.widths.update(len(vector) for got in records for vector in got.vectors)
        if len(self.widths) > 1:
            widths = " and ".join(map(str, sorted(self.widths)))
            raise UnansweredError(f"embed: vectors of more than one width, {widths}")

        return records


def charged_to(request: BaseModel, flag: GroupedModel) -> str:
    """The model a request's calls go to, as NAME:model on the run's group: the one the request names, as a draft request names its drafter, else the worker's --model, as the worker's own record would say in requested_model."""

    named = getattr(request, "model", None)
    if named is None:
        return str(flag)

    return str(GroupedModel(flag.endpoint, str(named)))

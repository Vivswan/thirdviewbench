"""The drafting of one session.

The drafters' candidates scored in one call per scorer per list, averaged, embedded and walked,
the redraft while the session is short, the facts per kept query the same way, a thin query's
runner-up, and the line or the drop.
"""

import hashlib
import threading
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from thirdviewbench.contracts.classify import PredicateQuestion
from thirdviewbench.contracts.draft import (
    Draft,
    DraftPrompts,
    DraftRequest,
    Effort,
    Message,
)
from thirdviewbench.contracts.embed import EmbedRequest
from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.root import (
    Fact,
    Model,
    ModelRef,
    Query,
    QueryKind,
    SessionId,
    Thresholds,
    Trajectory,
    is_blank,
    session_ref,
)
from thirdviewbench.data.build.draft.draft import RefusedRequestError
from thirdviewbench.data.build.draft.input import Session
from thirdviewbench.data.build.draft.ledger import CapError, Worker
from thirdviewbench.data.build.draft.prompts import (
    fact_messages,
    fact_schema,
    fact_score_messages,
    query_messages,
    query_schema,
    query_score_messages,
    score_schema,
    scorer_questions,
    transcript,
)
from thirdviewbench.data.build.draft.records import (
    CandidateRecord,
    DraftedSession,
    Dropped,
    Failed,
    Oversize,
    OversizeStatus,
    ProviderRefused,
    Settings,
    UnderStandard,
    identity,
)
from thirdviewbench.data.build.draft.select import (
    Candidate,
    Scored,
    Slot,
    Slots,
    at_or_above,
    mean_of,
    score_of,
    walked,
)
from thirdviewbench.data.build.draft.stages import (
    SHAPE,
    HaltedError,
    Interim,
    KeptBy,
    OversizeError,
    ProblemOf,
    ProviderRefusedError,
    Stage,
    UnansweredError,
)
from thirdviewbench.readers.needles import Needles
from thirdviewbench.workers import GroupedModel

# What a model did short of a failure, by name, as the report counts them.
OUTSIDE_SCHEMA = "a drafter's reply outside its schema"
REFUSED_QUESTION = "a candidate the scorer refused a question on"

# The draft call's name in a notice, where a worker's script name stood: the drafters' calls, and the scorers' calls.
DRAFT = "draft"
SCORE = "score"

# One drafter's request: the drafter on its endpoint group, the drafter as a candidate's author, and the request.
type Ask = tuple[GroupedModel, ModelRef, DraftRequest]

# The facts of several queries, keyed by each query's id(), since a kept query is one object for the session's whole drafting.
type ByQuery = dict[int, list[Scored]]

# The candidates one drafter's answered reply holds, read by the shape the reply was asked in.
type CandidatesOf = Callable[[ModelRef, Draft], list[Candidate]]

# One scorer's entry for one candidate in a batch's reply: the probability of yes per question name, None under a question it declined.
type Entry = Mapping[str, float | None]

# The stage one session is drafted on, from the event set once the run wants nothing more: the run binds what every session shares.
type StageOf = Callable[[threading.Event, SessionId], Stage]


@dataclass(frozen=True)
class Drafted:
    """A session's end: the line to write, the drop, or the failure, with every candidate the scorers saw, each with its outcome."""

    result: DraftedSession | Dropped | Failed
    candidates: list[CandidateRecord]


# What a session's work hands back: its end, and on the way each call as it ends with what it said of the route, each pause a hold of the route's began, the notices from inside it, and the problems seen.
Outcome = Drafted | Interim


@dataclass(frozen=True)
class Batch:
    """One candidate list a scorer judges in one call, the reply scoring it by candidate id, numbered from one in the ask's order: the session's candidate queries, or one query's candidate facts.

    Attributes:
        what: the list's kind in the request id, queries or facts.
        query: the kept query the facts answer, None for the query list.
        place: the query's place among the round's queries, 0 for the query list.
        candidates: the texts judged, in the order the reply scores them.
    """

    what: str
    query: Scored | None
    place: int
    candidates: list[Candidate]


@dataclass
class Judged:
    """One candidate as the scorers left it, its embedded form put in its place once the embedder answers, with the round and the query it answers, kept in hand until the session's end names its outcome."""

    round_number: int
    query: Scored | None
    item: Scored


def handle_of(query: Scored) -> str:
    """The query's handle in a request id: the first eight hex digits of the sha256 of its text, so a log line names the query.

    The id opens with the session's id, the stage and the query's place in the round, and the
    place keeps two queries of one text apart.
    """

    return hashlib.sha256(query.text.encode("utf-8")).hexdigest()[:8]


def batch_id(session: str, batch: Batch, round_number: int, judge: str) -> str:
    """One scorer's request id over a batch: the session, the stage, the round and the scorer, and for a facts list the query's place and handle, as a drafter's facts request names them."""

    opening = f"{session}:score-{batch.what}:{round_number}:{judge}"
    if batch.query is None:
        return opening

    return f"{opening}:{batch.place}:{handle_of(batch.query)}"


def author_of(item: Scored) -> Model:
    """The drafter as a kept query's or fact's author, with every scorer's score of it by the scorer's id, the pilot scorers' beside the averaged ones'; a scorer that declined it, which a kept candidate's averaged scorers never did, writes no entry."""

    drafter = item.candidate.author

    return Model(
        kind="model",
        id=drafter.id,
        reasoning=drafter.reasoning,
        scores={
            judge: score for judge, score in item.scores.items() if score is not None
        },
    )


def kind_of(slot: Slot) -> QueryKind:
    """A kept query's kind from its candidate's slot, which a query's is never a fact's."""

    assert slot != "fact"

    return slot


def effort_of(drafter: ModelRef) -> Effort | None:
    """The reasoning effort a request to the drafter asks for: its own, or None under none, which sends no reasoning_effort."""

    return None if drafter.reasoning == "none" else drafter.reasoning


def query_candidates(drafter: ModelRef, got: Draft) -> list[Candidate]:
    """The queries a drafter's answered reply holds: the normal ones, then the full-detail one."""

    reply = got.parsed
    normal = [Candidate(text, drafter, "normal") for text in reply["queries"]]

    return [*normal, Candidate(reply["full_detail"], drafter, "full_detail")]


def fact_candidates(drafter: ModelRef, got: Draft) -> list[Candidate]:
    """The facts a drafter's answered reply holds."""

    return [Candidate(text, drafter, "fact") for text in got.parsed["facts"]]


def rejected(got: Draft, drafter: ModelRef, candidates_of: CandidatesOf) -> str | None:
    """Why the drafter's reply is outside its schema, or None: a shape failure, or a blank candidate; a failure of another kind is the route's, no problem of the drafter's.

    A blank candidate is outside the schema too: the reply schema's pattern is read by Python's
    re under jsonschema, whose non-space class refuses U+0085 as the contract's NonEmpty does, and
    is_blank() holds every candidate to the contract's rule all the same, the one a record is held
    to.
    """

    if got.failure is not None:
        return OUTSIDE_SCHEMA if got.failure.kind == SHAPE else None

    if any(is_blank(c.text) for c in candidates_of(drafter, got)):
        return OUTSIDE_SCHEMA

    return None


def problems_of(name: str | None) -> list[str]:
    """A record's one problem as the stage counts them, or none."""

    return [] if name is None else [name]


def declined(got: Draft) -> list[str]:
    """What a scorer did short of a failure on a batch it answered: one refusal per candidate it declined a question on, null under that question in its reply, counted by the stage as the reply comes.

    A failed record is the route's fault or the scorer's reply outside its schema, which ends the
    session and counts nothing here.
    """

    if got.failure is not None:
        return []

    return [
        REFUSED_QUESTION
        for entry in got.parsed.values()
        if any(value is None for value in entry.values())
    ]


def oversize_drop(
    session: Session,
    caught: Literal["budget", "provider"],
    status: OversizeStatus | None,
    needles: Needles | None,
) -> Dropped:
    """The session's end as too long to draft: dropped under its source and id as oversize, caught at the budget before any call or by the provider's status; the identities through identity() under the run's needles."""

    return Dropped(
        source=identity(session.source.name, needles),
        source_id=identity(session.run.source_id, needles),
        session_sha256=session.id,
        drop=Oversize(caught=caught, status=status),
    )


def refused_drop(session: Session, status: int, needles: Needles | None) -> Dropped:
    """The session's end on a status the provider refused a call with and the policy never retries, other than the two that say the request was too long: dropped under its source and id with the status, each through identity()."""

    return Dropped(
        source=identity(session.source.name, needles),
        source_id=identity(session.run.source_id, needles),
        session_sha256=session.id,
        drop=ProviderRefused(status=status),
    )


def failure_of(
    judges: Sequence[GroupedModel],
    records: dict[str, dict[int, Draft]],
    place: int,
    count: int,
) -> str | None:
    """How the batch at `place` among `count` failed, as the session's error says it, or None when every scorer answered it.

    The first scorer in --scorers order whose record over the batch failed names it, as the run
    configures the scorer, with the record's words: the route's fault, or the reply's figures.
    """

    for judge in judges:
        got = records[judge.id].get(place)
        if got is not None and got.failure is not None:
            return (
                f"score batch {place + 1} of {count} failed, scorer {judge}: "
                f"{got.failure.words}"
            )

    return None


def failures_by_scorer(
    judges: Sequence[GroupedModel], records: dict[str, dict[int, Draft]]
) -> dict[str, int]:
    """Per scorer, as NAME:model in --scorers order, the batches whose record in hand failed; a scorer with none is absent."""

    counts: dict[str, int] = {}
    for judge in judges:
        failed = sum(1 for got in records[judge.id].values() if got.failure is not None)
        if failed:
            counts[str(judge)] = failed

    return counts


def entries_of(got: Draft) -> list[Entry]:
    """A scorer's entries in candidate order, by the ids its reply holds, "1" to the batch's count under the schema, from its answered record over a batch."""

    replied: Mapping[str, Entry] = got.parsed

    return [replied[str(number)] for number in range(1, len(replied) + 1)]


def answered(
    stage: Stage,
    model: GroupedModel,
    name: Worker,
    requests: Sequence[DraftRequest],
    problem_of: ProblemOf[Draft],
    placed: Callable[[int], str],
    kept_by: KeptBy[Draft] | None = None,
) -> Generator[Interim, None, list[Draft]]:
    """One draft run under `model` on its group's endpoint, named `name` in a notice and as the ledger's stage: every request's record, in request order.

    Each request is free to name its own model on that group, and each record is handed to
    `kept_by` as it comes when the caller gave one.

    Raises:
        UnansweredError: the draft call refused a request, by its place as `placed` says it from the request's index among `requests`, and the fixed words, as a status failure is said.
            The route answered outside its shape, which no record carries, so the session has no line and a rerun drafts it again.
        OversizeError: the provider answered a request with a 400 or a 413, read by the stage as the records come.
        ProviderRefusedError: another 4xx the policy never asks again, read the same way.
    """

    try:
        return (
            yield from stage.ran(
                stage.drafter(model), name, name, model, requests, problem_of, kept_by
            )
        )
    except RefusedRequestError as refused:
        # The place is the request's among the caller's own: the run may have sent it again after a hold, which the call counts as a new request.
        local = next(
            n for n, request in enumerate(requests) if request is refused.request
        )
        refuse(UnansweredError(f"{name} request {placed(local)}: {refused.words}"))


def drafted(
    stage: Stage, asks: Sequence[Ask], candidates_of: CandidatesOf
) -> Generator[Interim, None, list[list[Candidate] | None]]:
    """The candidates of the drafters' replies by the asks' places, None where a reply was outside its schema, which the stage counts as the reply comes; keyed by place and never by id, so two asks alike never take each other's reply.

    The asks go through one run of the draft call per endpoint group among their drafters, in the
    order the groups first appear, since a run posts to one endpoint.

    Raises:
        UnansweredError: a request the route never answered, by its place among the asks and the failure's kind, once every reply beside it is counted.
    """

    by_group: dict[str, list[int]] = {}
    for place, (grouped, _, _) in enumerate(asks):
        by_group.setdefault(grouped.endpoint, []).append(place)

    records: dict[int, Draft] = {}
    for places in by_group.values():
        got = yield from answered(
            stage,
            asks[places[0]][0],
            DRAFT,
            [asks[place][2] for place in places],
            lambda index, got, places=places: problems_of(
                rejected(got, asks[places[index]][1], candidates_of)
            ),
            lambda local, places=places: f"{places[local] + 1} of {len(asks)}",
        )
        records.update(zip(places, got, strict=True))

    answers: list[list[Candidate] | None] = []
    unanswered = None
    for place, (_, drafter, _) in enumerate(asks):
        got = records[place]
        if got.failure is not None and got.failure.kind != SHAPE:
            unanswered = unanswered or (
                f"draft request {place + 1} of {len(asks)} failed, {got.failure.words}"
            )
            answers.append(None)
            continue

        if rejected(got, drafter, candidates_of) is not None:
            answers.append(None)
            continue

        answers.append(candidates_of(drafter, got))

    if unanswered is not None:
        raise UnansweredError(unanswered)

    return answers


@dataclass(frozen=True)
class Drafter:
    """The drafting of one session, with its settings, its stage, its transcript, spelt once, and the words the run drafts under in hand: the owner's prompts and the frame around them.

    Attributes:
        seen: every candidate the scorers judged so far, for the candidates file whatever ends the session.
        failures: per scorer, as NAME:model, its replies that failed so far, for the session's failed record.
    """

    session: Session
    settings: Settings
    stage: Stage
    transcript: str
    prompts: DraftPrompts
    attempt: str
    needles: Needles | None
    seen: list[Judged] = field(default_factory=list)
    failures: dict[str, int] = field(default_factory=dict)

    def drafters(self) -> list[tuple[GroupedModel, ModelRef]]:
        """Every drafter on its group, and as a candidate's author at the one effort --reasoning names."""

        reasoning = self.settings.reasoning

        return [
            (drafter, ModelRef(id=drafter.id, reasoning=reasoning))
            for drafter in self.stage.models.drafters
        ]

    def score_messages(self, batch: Batch) -> list[Message]:
        """The scorer's conversation over one batch, from the prompts file's scorer words: the query kind's for the session's candidate queries, the fact kind's, with the query, for a query's candidate facts."""

        texts = [candidate.text for candidate in batch.candidates]
        if batch.query is None:
            return query_score_messages(self.prompts, self.transcript, texts)

        return fact_score_messages(
            self.prompts, self.transcript, batch.query.text, texts
        )

    def judged(
        self,
        judge: GroupedModel,
        batches: Sequence[Batch],
        questions: Sequence[PredicateQuestion],
        round_number: int,
        store: dict[int, Draft],
    ) -> Generator[Interim, None, list[Draft]]:
        """One scorer's records over every batch, in the batches' order, one call per batch, the calls of one run on the scorer's group, each put in `store` by the batch's place as it comes.

        A failed record among them is the caller's to raise, once every batch the scorers all
        answered is in hand.
        """

        requests = [
            DraftRequest(
                id=batch_id(self.session.id, batch, round_number, judge.id),
                model=judge.id,
                messages=self.score_messages(batch),
                schema=score_schema(len(batch.candidates), questions),
            )
            for batch in batches
        ]
        return (
            yield from answered(
                self.stage,
                judge,
                SCORE,
                requests,
                lambda _, got: declined(got),
                lambda local: f"{local + 1} of {len(batches)}",
                store.__setitem__,
            )
        )

    def scored(
        self,
        batches: Sequence[Batch],
        questions: Sequence[PredicateQuestion],
        round_number: int,
    ) -> Generator[Interim, None, list[list[Scored]]]:
        """Every batch's candidates scored by every scorer in one call per batch, the mean over the averaged scorers each candidate's score, and the ones at or above the floor embedded; the lists in the batches' order.

        A candidate a scorer declined scores None from it, counted by the stage as the reply
        comes, and under an averaged scorer's None its mean is None, so the walk never keeps it;
        a pilot scorer's None is recorded as no entry and moves no mean. Every scorer answers
        every batch before any failure is raised, so the batches every scorer answered are in
        hand, scored, when one batch's failure ends the session.

        Raises:
            UnansweredError: a scorer's request the route never answered or a reply outside its schema, by the batch's place and the failure's kind,
                once every scorer's run is counted and every batch the scorers all answered is
                kept in hand; an embed request the same way.
            CapError: the ledger refused a scorer's or the embedder's next send, the batches every scorer answered kept in hand the same way; the cap ends the run.
            OversizeError: the provider judged a scorer's or the embedder's request too long, a 400 or a 413, the batches every scorer answered kept in hand the same way; the session ends dropped as oversize.
            ProviderRefusedError: the provider refused a scorer's or the embedder's request with another 4xx the policy never asks again, the same way; the session ends dropped with the status.
        """

        records: dict[str, dict[int, Draft]] = {
            judge.id: {} for judge in self.stage.models.judges
        }
        try:
            for judge in self.stage.models.judges:
                yield from self.judged(
                    judge, batches, questions, round_number, records[judge.id]
                )
        except UnansweredError, CapError, OversizeError, ProviderRefusedError:
            # A refused request, a dead run, the provider's verdict or the ledger's cap ends the session: the batches every scorer answered before it are kept, scored, and the failed replies counted, before the error goes up.
            items, _ = self.judged_items(batches, records)
            self.keep(batches, items, round_number)
            self.tally(records)
            raise

        items, unanswered = self.judged_items(batches, records)
        # Kept before a failed batch ends the session and before the embedding, so no score in hand is lost to either.
        judged = self.keep(batches, items, round_number)
        self.tally(records)
        if unanswered is not None:
            raise UnansweredError(unanswered)

        embedded = yield from self.embedded(items)
        for entries, scored in zip(judged, embedded, strict=True):
            for entry, item in zip(entries, scored, strict=True):
                entry.item = item

        return embedded

    def tally(self, records: dict[str, dict[int, Draft]]) -> None:
        """Count every scorer's failed record among `records` under the scorer, for the session's failed record."""

        counted = failures_by_scorer(self.stage.models.judges, records)
        for scorer, count in counted.items():
            self.failures[scorer] = self.failures.get(scorer, 0) + count

    def judged_items(
        self, batches: Sequence[Batch], records: dict[str, dict[int, Draft]]
    ) -> tuple[list[list[Scored]], str | None]:
        """Every batch's candidates scored from the scorers' records in hand, and the first failure's words as the session's error says them, or None.

        A batch some scorer has not answered, or failed, is an empty list in its place.
        """

        judges = self.stage.models.judges
        averaged = [scorer.id for scorer in self.stage.models.scorers]
        items: list[list[Scored]] = []
        unanswered = None
        for place, batch in enumerate(batches):
            answers = [got[place] for got in records.values() if place in got]
            failure = failure_of(judges, records, place, len(batches))
            if failure is not None:
                unanswered = unanswered or failure
            if failure is not None or len(answers) < len(records):
                items.append([])
                continue

            entries = {judge: entries_of(got[place]) for judge, got in records.items()}
            scored = []
            for index, candidate in enumerate(batch.candidates):
                scores = {judge: score_of(got[index]) for judge, got in entries.items()}
                mean = mean_of([scores[judge] for judge in averaged])
                scored.append(Scored(candidate, mean, scores=scores))

            items.append(scored)

        return items, unanswered

    def keep(
        self, batches: Sequence[Batch], items: list[list[Scored]], round_number: int
    ) -> list[list[Judged]]:
        """Every scored candidate of the batches put into seen, by batch, so the session's end writes it whatever ends the session."""

        judged = [
            [Judged(round_number, batch.query, item) for item in scored]
            for batch, scored in zip(batches, items, strict=True)
        ]
        for entries in judged:
            self.seen.extend(entries)

        return judged

    def embedded(
        self, items: list[list[Scored]]
    ) -> Generator[Interim, None, list[list[Scored]]]:
        """Every candidate at or above the floor embedded, one request per list in one run over the lists with any, its vector set; one under the floor is never embedded, since the walk never keeps it.

        The route takes a list of texts and answers a vector per text, so a list's candidates are
        one call, the owner's budget, and a list with none above the floor is no call.

        Raises:
            UnansweredError: an embed request the route never answered, by its place and the failure's kind, or answered with another count of vectors than texts.
        """

        floor = self.settings.score
        above = [
            [index for index, item in enumerate(scored) if at_or_above(item, floor)]
            for scored in items
        ]
        places = [place for place, indices in enumerate(above) if indices]
        embeddings = yield from self.stage.embedded(
            [
                EmbedRequest(
                    id=str(place + 1),
                    texts=[items[place][index].text for index in above[place]],
                )
                for place in places
            ]
        )
        for place, embedding in zip(places, embeddings, strict=True):
            for index, vector in zip(above[place], embedding.vectors, strict=True):
                items[place][index] = replace(items[place][index], vector=tuple(vector))

        return items

    def query_round(
        self, kept: Sequence[Scored], round_number: int
    ) -> Generator[Interim, None, list[Scored]]:
        """One round of queries from every drafter, scored in one batch per scorer and embedded: the first round, or a redraft naming the queries kept."""

        asks: list[Ask] = [
            (
                grouped,
                drafter,
                DraftRequest(
                    id=f"{self.session.id}:queries:{round_number}:{drafter.id}",
                    model=drafter.id,
                    messages=query_messages(
                        self.prompts,
                        self.transcript,
                        self.settings.candidates,
                        [item.text for item in kept],
                    ),
                    schema=query_schema(self.settings.candidates),
                    reasoning=effort_of(drafter),
                ),
            )
            for grouped, drafter in self.drafters()
        ]
        replies = yield from drafted(self.stage, asks, query_candidates)
        candidates = [
            candidate for held in replies if held is not None for candidate in held
        ]
        if not candidates:
            return []

        batch = Batch("queries", None, 0, candidates)
        (items,) = yield from self.scored(
            [batch], scorer_questions(self.prompts.scorer.questions.query), round_number
        )

        return items

    def fact_round(
        self, queries: Sequence[Scored], kept: ByQuery, round_number: int
    ) -> Generator[Interim, None, ByQuery]:
        """One round of facts from every drafter for each of the queries, scored in one batch per query per scorer and embedded, by the query's id: the first round, or a redraft naming the facts kept for the query."""

        asks: list[tuple[Scored, GroupedModel, ModelRef, DraftRequest]] = [
            (
                query,
                grouped,
                drafter,
                DraftRequest(
                    id=f"{self.session.id}:facts:{round_number}:{drafter.id}:{place}:{handle_of(query)}",
                    model=drafter.id,
                    messages=fact_messages(
                        self.prompts,
                        self.transcript,
                        query.text,
                        self.settings.candidates,
                        [item.text for item in kept.get(id(query), [])],
                    ),
                    schema=fact_schema(self.settings.candidates),
                    reasoning=effort_of(drafter),
                ),
            )
            for place, query in enumerate(queries)
            for grouped, drafter in self.drafters()
        ]
        replies = yield from drafted(
            self.stage,
            [(grouped, drafter, request) for _, grouped, drafter, request in asks],
            fact_candidates,
        )

        batches = []
        for place, query in enumerate(queries):
            candidates = [
                candidate
                for (owner, _, _, _), held in zip(asks, replies, strict=True)
                if owner is query and held is not None
                for candidate in held
            ]
            if candidates:
                batches.append(Batch("facts", query, place, candidates))

        scored = yield from self.scored(
            batches, scorer_questions(self.prompts.scorer.questions.fact), round_number
        )
        by_query: ByQuery = {id(query): [] for query in queries}
        for batch, items in zip(batches, scored, strict=True):
            by_query[id(batch.query)] = items

        return by_query

    def queries(self) -> Generator[Interim, None, Slots]:
        """The kept queries: one round from every drafter, walked, and while the session is short a redraft round naming the kept ones, up to --redraft of them."""

        settings = self.settings
        normal, full = settings.queries - 1, 1
        items = yield from self.query_round([], 0)
        survivors = walked(items, settings.score, settings.similarity)
        slots = Slots.filled(survivors, normal, full)
        for round_number in range(1, settings.redraft + 1):
            if len(slots.kept) >= settings.queries:
                break

            items += yield from self.query_round(slots.kept, round_number)
            survivors = walked(items, settings.score, settings.similarity)
            slots = Slots.filled(survivors, normal, full)

        return slots

    def facts(self, queries: Sequence[Scored]) -> Generator[Interim, None, ByQuery]:
        """The facts kept per query, by the query's id: one round from every drafter, walked per query, and while a query is short a redraft round naming its kept facts, up to --redraft of them."""

        settings = self.settings
        found = yield from self.fact_round(queries, {}, 0)
        kept = {
            key: walked(items, settings.score, settings.similarity)
            for key, items in found.items()
        }
        for round_number in range(1, settings.redraft + 1):
            short = [q for q in queries if len(kept[id(q)]) < settings.facts]
            if not short:
                break

            more = yield from self.fact_round(short, kept, round_number)
            for query in short:
                found[id(query)] += more[id(query)]
                kept[id(query)] = walked(
                    found[id(query)], settings.score, settings.similarity
                )

        return kept

    def facts_of_kept(
        self, slots: Slots
    ) -> Generator[Interim, None, ByQuery | Dropped]:
        """The facts per kept query: a query still short after its redraft rounds is dropped and the next runner-up of its slot comes in for facts of its own, until every kept query has its facts, or a slot runs out, which drops the session."""

        facts_by_query: ByQuery = {}
        while True:
            need = [query for query in slots.kept if id(query) not in facts_by_query]
            if not need:
                return facts_by_query

            kept = yield from self.facts(need)
            for query in need:
                if len(kept[id(query)]) >= self.settings.facts:
                    facts_by_query[id(query)] = kept[id(query)]
                    continue

                if slots.replaced(query) is None:
                    return Dropped(
                        source=identity(self.session.source.name, self.needles),
                        source_id=identity(self.session.run.source_id, self.needles),
                        session_sha256=self.session.id,
                        drop=UnderStandard(short="facts"),
                    )

    def line(self, slots: Slots, facts_by_query: ByQuery) -> DraftedSession:
        """The session's line: the kept queries in walk order, each with its kind, its facts and the authors carrying every scorer's score; the drafting record is the tier's, built once by the run."""

        queries = [
            Query(
                prompt=query.text,
                kind=kind_of(query.candidate.slot),
                author=author_of(query),
                facts=[
                    Fact(text=fact.text, author=author_of(fact))
                    for fact in facts_by_query[id(query)]
                ],
            )
            for query in slots.kept
        ]
        trajectory = Trajectory(
            session=session_ref(self.session.run.source, self.session.id),
            queries=queries,
        )

        return DraftedSession(
            source=self.session.source,
            session_sha256=self.session.id,
            run=self.session.run,
            trajectory=trajectory,
            boilerplate_lines=self.session.seen.lines,
            picked=self.session.picked,
        )

    def candidates(self, kept: Sequence[Scored]) -> list[CandidateRecord]:
        """Every candidate the scorers saw, in the order judged, kept when it is among `kept`, the line's queries and facts, dropped otherwise, under the run's two cutoffs."""

        kept_ids = {id(item) for item in kept}
        thresholds = Thresholds(
            score=self.settings.score, similarity=self.settings.similarity
        )

        return [
            CandidateRecord(
                session_sha256=self.session.id,
                source_id=identity(self.session.run.source_id, self.needles),
                attempt=self.attempt,
                round=judged.round_number,
                slot=judged.item.candidate.slot,
                query=None if judged.query is None else judged.query.text,
                text=judged.item.text,
                drafter=judged.item.candidate.author,
                scores=dict(judged.item.scores),
                score=judged.item.score,
                vector=None if judged.item.vector is None else list(judged.item.vector),
                outcome="kept" if id(judged.item) in kept_ids else "dropped",
                thresholds=thresholds,
            )
            for judged in self.seen
        ]

    def drafted(
        self,
    ) -> Generator[
        Interim, None, tuple[DraftedSession | Dropped, list[CandidateRecord]]
    ]:
        """The session's line, or its drop, with every candidate judged on the way: the queries, then their facts."""

        slots = yield from self.queries()
        if len(slots.kept) < self.settings.queries:
            dropped = Dropped(
                source=identity(self.session.source.name, self.needles),
                source_id=identity(self.session.run.source_id, self.needles),
                session_sha256=self.session.id,
                drop=UnderStandard(short="queries"),
            )
            return dropped, self.candidates([])

        facts_by_query = yield from self.facts_of_kept(slots)
        if isinstance(facts_by_query, Dropped):
            return facts_by_query, self.candidates([])

        kept = [
            *slots.kept,
            *(fact for facts in facts_by_query.values() for fact in facts),
        ]

        return self.line(slots, facts_by_query), self.candidates(kept)


def draft_session(
    session: Session,
    stop: threading.Event,
    settings: Settings,
    prompts: DraftPrompts,
    stage_of: StageOf,
    attempt: str,
    needles: Needles | None,
) -> Iterator[Outcome]:
    """The session's outcomes, as they come, and nothing more once `stop` is set; `attempt` is the run's token every candidate line carries, `prompts` the file's words.

    A Called for each call the route answered or held, with what it said of the route, a Held
    for each pause a hold began, a Notice for each worker run that died, a Problem for each one
    seen, and last its end: the line, the drop, the provider's own drop or the failure, with
    every candidate judged, a failed session's with the outcome dropped; the calls themselves
    are the ledger's. A session the ledger's cap ends hands the writer its
    candidates scored so far as a failed session's, then the refusal goes on and ends the run.
    """

    stage = stage_of(stop, session.id)
    drafter = Drafter(
        session,
        settings,
        stage,
        transcript(prompts.drafter.frame, session.seen),
        prompts,
        attempt,
        needles,
    )
    try:
        result, candidates = yield from drafter.drafted()
    except OversizeError as oversize:
        # The provider's judgment of the whole: the session ends dropped with the status, never asked again, its candidates so far to the log.
        yield Drafted(
            oversize_drop(session, "provider", oversize.status, needles),
            drafter.candidates([]),
        )
        return
    except ProviderRefusedError as refused:
        # The provider's refusal for good: the same end under its own reason, the status kept.
        yield Drafted(
            refused_drop(session, refused.status, needles), drafter.candidates([])
        )
        return
    except UnansweredError as error:
        failed = Failed(
            source_id=identity(session.run.source_id, needles),
            session_sha256=session.id,
            error=str(error),
            scorers=dict(drafter.failures),
        )
        yield Drafted(failed, drafter.candidates([]))
        return
    except CapError as refused:
        # The cap ends the run and the session with it: the scores in hand go to the writer as a failed session's, then the refusal goes on.
        failed = Failed(
            source_id=identity(session.run.source_id, needles),
            session_sha256=session.id,
            error=str(refused),
            scorers=dict(drafter.failures),
        )
        yield Drafted(failed, drafter.candidates([]))
        raise
    except HaltedError:
        return

    yield Drafted(result, candidates)

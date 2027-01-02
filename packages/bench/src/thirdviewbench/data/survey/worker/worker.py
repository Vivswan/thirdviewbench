"""One row group read in a worker process: each row through the adapter, the scrub and the summary, the hand check's candidates kept, and what one group alone cost at the hub."""

import hashlib
import random
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from itertools import count
from pathlib import Path
from typing import assert_never

from pydantic import ValidationError

from thirdviewbench.contracts.atif import (
    CompanionRead,
    FieldRead,
    RepositoryOpened,
    SiblingOpened,
)
from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.refusal import (
    RefusalError,
    error_kind,
    first_place,
    refuse,
)
from thirdviewbench.contracts.survey.companion import RebuiltFrom, SiblingOpener
from thirdviewbench.contracts.survey.run import Run, Text
from thirdviewbench.contracts.survey.summary import (
    HandCheckRun,
    RunSummary,
    Scrub,
    survey_figures,
)
from thirdviewbench.data.audit.call.retry import Retry
from thirdviewbench.data.audit.call.tokens import Counter, counter_of, tokenizer_name
from thirdviewbench.data.survey.outputs.atif_store import write_document
from thirdviewbench.data.survey.rules.filters import (
    complete,
    setting_fits,
    signals_of,
    tags_of,
)
from thirdviewbench.data.survey.rules.rules import (
    UNREAD_KIND,
    Keys,
    counted_rank,
    facts_under,
    filters_of,
    keys_of,
    message_tokens,
    problems_of,
    rank_of,
)
from thirdviewbench.data.survey.sources.companion import (
    CompanionError,
    opened_from_siblings,
    sibling_declared,
    with_companion,
)
from thirdviewbench.data.survey.sources.declared import Boundary, Ticket
from thirdviewbench.data.survey.sources.formats.hub import (
    PROGRAM,
    HubCost,
    configure_hub,
    hub_cost,
)
from thirdviewbench.data.survey.sources.loader import attached
from thirdviewbench.data.survey.sources.records import (
    CompanionField,
    ExcludedRowError,
    Row,
    RowShapeError,
    Siblings,
    Source,
    Waiting,
    declared_on,
    domained,
    graded,
    rendered_text,
    session_bytes,
    session_id,
)
from thirdviewbench.data.survey.sources.registry import NAME as PUBLIC_REGISTRY
from thirdviewbench.data.survey.worker.scrub import (
    Ledger,
    MergedKeysError,
    Replacements,
    scrubbed,
    scrubbed_call,
    seed_of,
)
from thirdviewbench.readers.strict_yaml import validated

# tiktoken's threads per worker process: its default of eight per process, times the workers, oversubscribes the machine.
ENCODE_THREADS = 4


# What the hand check keeps of a system message: whole up to this many characters, the dictated-format decision's text.
SYSTEM_CAP = 20_000


# What the hand check keeps of a user turn: whole up to this many characters, the report-ask decision's text.
USER_TURN_CAP = 8000


# What the hand check keeps of the final assistant message: whole up to this many characters, the final report.
FINAL_ASSISTANT_CAP = 4000


# What the hand check keeps of every assistant turn: its first characters, enough to read the protocol.
ASSISTANT_HEAD = 300


# The refusal of a run opened from a sibling whose document the pass did not write: a defect of the pass, never a dataset's.
SIBLING_DOCUMENT_ABSENT = "the sibling record's document is not in the store"


@dataclass(frozen=True)
class Work:
    """One row group's read: everything a worker process needs, every value picklable, a directory source's functions detached and attached again in the worker from its own registry, and the group as a ticket the worker's own boundary re-admits."""

    source: Source
    ticket: Ticket
    limit: int | None
    tokenizer: str
    scaffold: Replacements
    listed: Replacements
    retry: Retry
    hand_check: int
    seed: int
    cache: Path | None = None
    hub_token: str | None = None
    user_agent: str = PROGRAM
    registry: str = PUBLIC_REGISTRY
    store: Store | None = None


@dataclass(frozen=True)
class Store:
    """Where a worker writes each run's ATIF document and whose code the document's slot names: the survey's staging store, None in a read that keeps no store, the tests' direct reads."""

    folder: Path
    code: RunCode


@dataclass(frozen=True)
class Candidate:
    """One kept run in the running for the hand check: its key under the seed, and its record, which carries the text."""

    key: bytes
    record: HandCheckRun


@dataclass(frozen=True)
class Done:
    """What one worker read: the summaries in row order, each run's ATIF document hash in the same order, the group's hand check candidates, what this group alone cost at the hub, and the rows excluded by kind.

    Under a sibling companion, the sibling texts gathered, the runs that wait, and the order of
    the two among the group's runs too. The cost is the calls tried again, the bytes fetched, the probes and the group's compressed
    chunks whole or a fill, and the bytes served from the cache. The exclusions are the rows
    outside a declared field filter, by the filter's name, and the rows the adapter excluded by a
    declared rule, by its kind: with the summaries and the waiting runs they account for every
    row the group was read for. The order says, per run in row order, whether it was summarized
    now (True) or waits (False), so the parent puts the late summaries back in their places.
    """

    summaries: list[RunSummary]
    hand_check: list[Candidate]
    cost: HubCost
    excluded: dict[str, int]
    hashes: list[str] = field(default_factory=list)
    gathered: Siblings = field(default_factory=Siblings)
    waiting: tuple[Waiting, ...] = ()
    order: tuple[bool, ...] = ()


@dataclass(frozen=True)
class Finish:
    """One row group's runs that waited for the pass's index of sibling texts, handed back to a worker with the whole index.

    The group's Work, for the source, the scrub lists, the tokenizer and the sample's settings;
    the runs in row order; the index; and the group's place in the survey's order, the runs
    before it and its rows' kinds, so each late run's index line takes the position its row kept.
    """

    work: Work
    waiting: tuple[Waiting, ...]
    siblings: Siblings
    before: int
    order: tuple[bool, ...]


def scrubbed_text(
    text: Text, ledger: Ledger, scaffold: Replacements, listed: Replacements
) -> str | dict[str, object]:
    """A message's text after the pass: the words through it, or for a cut tool output its head and its tail each through it, the dropped count as it is, in the form the contract reads back."""

    if isinstance(text, str):
        return scrubbed(text, ledger, scaffold, listed)

    return {
        **text.model_dump(),
        "head": scrubbed(text.head, ledger, scaffold, listed),
        "tail": scrubbed(text.tail, ledger, scaffold, listed),
    }


def scrubbed_run(
    run: Run, scaffold: Replacements, listed: Replacements, where: str
) -> tuple[Run, Ledger]:
    """The run with the one scrub pass over every text field the summary will store, the tool calls, the task, its kind, the language, the repository and the model included, and the pass's ledger. The source id stays: it is the dataset's own.

    Args:
        run: the run as the adapter read it.
        scaffold: the source's own replacements.
        listed: the private list's replacements.
        where: the row's position as the caller counts it, which the refusal names in place of the source id, since a source may build that from a listed path.

    Raises:
        ValueError: the pass left a field outside the contract, or would merge two keys of a call's arguments, each by its place.
    """

    # The seed is the run's pre-scrub session bytes, the hash its content name is built from: identical
    # raw content under two ids gets identical placeholders and one session id.
    ledger = Ledger(seed_of(session_bytes(run.messages)))
    try:
        messages = [
            {
                "role": message.role,
                "text": scrubbed_text(message.text, ledger, scaffold, listed),
                "tool_calls": [
                    scrubbed_call(
                        call,
                        ledger,
                        scaffold,
                        listed,
                        ("messages", index, "tool_calls", position, "arguments"),
                    )
                    for position, call in enumerate(message.tool_calls)
                ],
                "kind": message.kind,
                "provenance": message.provenance,
            }
            for index, message in enumerate(run.messages)
        ]
    except MergedKeysError as error:
        refuse(error.under(where, run.source))
    identity = {
        "task": scrubbed(run.task, ledger, scaffold, listed),
        "task_kind": scrubbed(run.task_kind, ledger, scaffold, listed),
        "language": scrubbed(run.language, ledger, scaffold, listed),
    }
    if run.repository is not None:
        identity["repository"] = scrubbed(run.repository, ledger, scaffold, listed)
    if run.session_model is not None:
        identity["session_model"] = scrubbed(
            run.session_model, ledger, scaffold, listed
        )

    # Validated again, not copied: a replacement in the list could leave the model, the task, the
    # repository or a call's name empty or blank, which the contract refuses, named here with the source and the row.
    fields = {**run.model_dump(), **identity, "messages": messages}
    try:
        return validated(fields, Run), ledger
    except RefusalError as error:
        problems = "; ".join(error.problems())
        refuse(
            RowShapeError(
                f"{run.source}: {where}: the scrub left the row outside the contract: {problems}",
                first_place(error),
            )
        )


def summary_of(
    run: Run,
    ledger: Ledger,
    source: Source,
    work: Work,
    boundary: Boundary,
    counter: Counter,
    keys: Keys,
    companion: RebuiltFrom | None,
) -> RunSummary:
    """The scrubbed run's summary, with the order-dependent answers (deduplicated, the diversity signals, the candidates) left for the passes.

    An agentic run that names no model takes the one the registry declares for its file, read
    through the boundary, marked declared.
    """

    session_model, model_declared = session_model_of(run, boundary, work.ticket.path)

    per_message = message_tokens(run.messages, counter)
    signals = signals_of(run.messages)
    rank = rank_of(signals, counted_rank(run.messages, per_message))
    scrub = Scrub(
        listed=ledger.listed_count,
        scaffold=ledger.scaffold_count,
        credentials=ledger.credential_count,
        emails=ledger.email_count,
        home_paths=ledger.home_path_count,
        hosts=ledger.host_count,
        hostnames=ledger.hostname_count,
        targets=ledger.target_count,
        leftovers=ledger.leftovers,
    )

    return RunSummary(
        source=source.name,
        registry=work.registry,
        family=source.family,
        raw_session_sha256=session_id(run.messages),
        source_id=run.source_id,
        pillar=run.pillar,
        domain=run.domain,
        session_model=session_model,
        model_declared=model_declared,
        repository=run.repository,
        task=run.task,
        task_sha256=keys.task,
        repo_sha256=keys.repository,
        task_kind=run.task_kind,
        language=run.language,
        license=source.license,
        tier=source.tier,
        verifiable=run.verifiable,
        resolved=run.resolved,
        score=run.score,
        end_kind=run.end_kind,
        tokenizer=tokenizer_name(work.tokenizer),
        tokens=sum(per_message),
        bytes=len(session_bytes(run.messages)),
        turns=len(run.messages),
        human_turns=sum(1 for message in run.messages if message.kind == "human"),
        filters=filters_of(
            complete(run), setting_fits(run), run.resolved, scrub, source.grading
        ),
        tags=tags_of(signals),
        signals=signals,
        scrub=scrub,
        rank=rank,
        same_repo_sessions=0,
        same_repo_bytes=0,
        answer_placement=run.answer_placement,
        facts=facts_under(
            run.facts, source.grading, run.score, run.task_kind != UNREAD_KIND
        ),
        figures={**run.figures, **survey_figures(rank)},
        dated=run.dated,
        problems=problems_of(run, session_model),
        adapter_version=source.version,
        companion=companion,
    )


def excerpt(text: str, cap: int) -> str:
    """The text's first `cap` characters, with a marker when it was cut."""

    if len(text) <= cap:
        return text

    return f"{text[:cap]} [... {len(text) - cap} more characters]"


def hand_check_of(run: Run, summary: RunSummary) -> HandCheckRun:
    """The sampled run, scrubbed, as the hand check reads it: the verdicts, the signals, and enough of every turn for the three decisions by eye."""

    assistant = [rendered_text(m) for m in run.messages if m.role == "assistant"]
    final_assistant = None
    if assistant:
        final_assistant = excerpt(assistant[-1], FINAL_ASSISTANT_CAP)

    return HandCheckRun(
        raw_session_sha256=summary.raw_session_sha256,
        registry=summary.registry,
        source_id=summary.source_id,
        no_dictated_format=not summary.tags.dictated_format,
        no_own_format_instruction=not summary.tags.own_format_instruction,
        last_turn_asks_report=summary.rank.last_turn_asks_report,
        signals=summary.signals,
        system=[
            excerpt(rendered_text(m), SYSTEM_CAP)
            for m in run.messages
            if m.role == "system"
        ],
        human_turns=[
            excerpt(rendered_text(m), USER_TURN_CAP)
            for m in run.messages
            if m.kind == "human"
        ],
        assistant_turns=[excerpt(text, ASSISTANT_HEAD) for text in assistant],
        final_assistant=final_assistant,
    )


def sample_key(seed: int, summary: RunSummary) -> bytes:
    """The run's key for the hand check's sample: a hash of the seed with the run's ids, so the smallest keys among the kept runs are a seeded sample of them, the same under any reader, grouping or worker count."""

    return hashlib.sha256(
        f"{seed}\n{summary.raw_session_sha256}\n{summary.source_id}".encode()
    ).digest()


def smallest(candidates: Iterable[Candidate], count: int) -> list[Candidate]:
    """The `count` candidates with the smallest keys, in key order, the earlier arrival first among equal keys."""

    return sorted(candidates, key=lambda candidate: candidate.key)[:count]


def at_rows(
    boundary: Boundary, rows: Iterator[Row], group: int
) -> Iterator[tuple[str, Row]]:
    """Each row with the position the survey is at for it, `group i row j`: set on the boundary before the reader produces the row and kept while the adapter and the scrub handle it, so a refusal from any of them is said by the row."""

    for position in count():
        where = f"group {group} row {position}"
        with boundary.positioned(where):
            try:
                row = next(rows)
            except StopIteration:
                return

            yield where, row


# The problem of a row whose run the contract refused, a pydantic error the adapter raised raw: its first error's type follows, never its message, which quotes the input.
OUTSIDE_CONTRACT = "a run outside the contract"


# The kind a row outside a declared field filter is excluded under, after the filter's name.
OUTSIDE_FILTER = "outside its declared values"


def refusal_kind(source: Source, where: str, error: ValueError) -> str:
    """The row's problem from its refusal, the kind alone: the adapter's line less the source's name and less `where`, the position the survey was at, or a raw pydantic error's first type.

    The house's refusals compose a line of a place and a kind and never of a value: an adapter's
    own line opens with the source's name, and a reader's refusal through the boundary's worded opens
    with the survey's position. The kind alone is the funnel's key, so one kind over many rows
    counts under one name, and a row's position stays on its summary's own id. A pydantic error an
    adapter raises raw quotes the input in its message, so its type alone is kept.
    """

    if isinstance(error, RefusalError):
        return f"{OUTSIDE_CONTRACT}: {error_kind(error.error)}"

    if isinstance(error, ValidationError):
        return f"{OUTSIDE_CONTRACT}: {error_kind(error)}"

    return str(error).removeprefix(f"{source.name}: ").removeprefix(f"{where}: ")


def unread_run(
    source: Source, where: str, error: ValueError, facts: Mapping[str, int] = {}
) -> Run:
    """The empty run a row the adapter refused stands as: zero turns, the refusal's kind as its one problem, the row's position as its id and its task, so it is never complete, never a session, counted once per kind in funnel.json, and the survey goes on.

    The position comes from the survey, so no adapter's id reaches the record. What the source
    declares for every run of it, a whole-source domain or the no-domain-field fact, the worker
    adds through declared_on, since the declaration is known when a row is refused. The facts
    the seam counted on the row before the refusal, the companion field's absence, stay beside
    the refusal's kind, so a domain missing for want of the field says why.
    """

    return Run(
        source=source.name,
        source_id=where,
        pillar=source.pillar,
        session_model=None,
        repository=None,
        task=where,
        task_kind=UNREAD_KIND,
        language="unknown",
        verifiable=False,
        resolved=None,
        ended=False,
        end_kind="final_report",
        messages=[],
        problems=(refusal_kind(source, where, error),),
        facts=dict(facts),
    )


def tallied(counts: dict[str, int], kind: str, count: int = 1) -> None:
    """Adds `count` rows of the kind to the tally, a new kind entered at its first count, so the tally reads in the order the kinds arrived."""

    counts[kind] = counts.get(kind, 0) + count


@dataclass
class Taking:
    """One group's runs as a worker takes them: each scrubbed once, summarized, and weighed for the hand check, the summaries in the order taken and the candidates in the running, at most `hand_check` of them. Nothing after the scrub sees the raw text."""

    work: Work
    source: Source
    boundary: Boundary
    counter: Counter
    siblings: Siblings
    field_column: str | None
    summaries: list[RunSummary] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    hashes: list[str] = field(default_factory=list)

    def take(
        self,
        raw: Run,
        rebuilt_from: RebuiltFrom | None,
        where: str,
        field_read: CompanionField | None = None,
        sibling_document: str | None = None,
    ) -> None:
        """The run through the scrub and the summary, its ATIF document written where the Work carries a store with what the companion gave the run on its slot, its candidate weighed against the group's.

        The field's text goes through the same scrub pass before anything records it, so nothing
        after the scrub sees the table's raw text either.
        """

        keys = keys_of(raw)
        run, ledger = scrubbed_run(raw, self.work.scaffold, self.work.listed, where)
        field_text = None
        if field_read is not None and field_read.text is not None:
            field_text = scrubbed(
                field_read.text, ledger, self.work.scaffold, self.work.listed
            )
        summary = summary_of(
            run,
            ledger,
            self.source,
            self.work,
            self.boundary,
            self.counter,
            keys,
            rebuilt_from,
        )
        self.summaries.append(summary)
        if self.work.store is not None:
            digest = write_document(
                self.work.store.folder,
                run,
                self.work.store.code,
                companion_read(
                    rebuilt_from, field_text, self.field_column, sibling_document, where
                ),
            )
            self.hashes.append(digest)
            self.siblings.documented(run.source_id, digest)
        key = sample_key(self.work.seed, summary)
        in_running = len(self.candidates) < self.work.hand_check
        if in_running or (self.candidates and key < self.candidates[-1].key):
            candidate = Candidate(key, hand_check_of(run, summary))
            self.candidates = smallest(
                [*self.candidates, candidate], self.work.hand_check
            )


def field_column_of(source: Source) -> str | None:
    """The value column of the source's declared field part, the name a field read on a document names; None for a declaration without one."""

    companion = source.companion
    if companion is None or companion.field is None:
        return None

    return companion.field.value


def companion_read(
    rebuilt_from: RebuiltFrom | None,
    field_text: str | None,
    column: str | None,
    sibling_document: str | None,
    where: str,
) -> CompanionRead | None:
    """What the companion gave the run, as its ATIF document records it; None for a run it gave nothing.

    The opener read from what the turn was rebuilt from, a sibling read naming the sibling
    record's document in the store by the hash the late open handed over; the field read from
    the table's text, scrubbed, under the declared column.

    Raises:
        CompanionError: a run opened from a sibling whose document the pass did not write, by the run's position: a defect of the pass, since every record first carrying a text is taken before any run waits.
    """

    opener: RepositoryOpened | SiblingOpened | None
    match rebuilt_from:
        case str():
            opener = RepositoryOpened(kind="repository", commit=rebuilt_from)

        case SiblingOpener():
            if sibling_document is None:
                raise CompanionError(f"{where}: {SIBLING_DOCUMENT_ABSENT}")

            opener = SiblingOpened(
                kind="sibling",
                key_fields=rebuilt_from.key_fields,
                sibling=sibling_document,
            )

        case None:
            opener = None

        case _:
            assert_never(rebuilt_from)

    fielded = None
    if field_text is not None and column is not None:
        fielded = FieldRead(column=column, text=field_text)

    if opener is None and fielded is None:
        return None

    return CompanionRead(opener=opener, field=fielded)


def read_row(
    row: Row, source: Source, boundary: Boundary, facts: dict[str, int]
) -> tuple[Run, CompanionField | None]:
    """The row as one run before its domain and its opening turn: the adapter's reading, graded under the source's grading, and under a fielded source completed from its companion field.

    The field's facts go into `facts` as they are read, so a refusal after them keeps them;
    the field read itself comes back beside the run, for the slot's record of it.

    The one reading of a row the survey and the picks door share, so a pick re-read hashes to
    its summary's run id.

    Raises:
        ExcludedRowError: the adapter excludes the row by a declared rule.
        ValueError: the row's own refusal, one of the house's refusal classes.
    """

    read = graded(source.run_of(row), source.grading, source.name)
    field: CompanionField | None = None
    if source.fielded is not None:
        field = boundary.run_field(read)
        facts.update(field.facts)
        read = source.fielded(read, field)

    return read, field


def session_model_of(
    run: Run, boundary: Boundary, location: str
) -> tuple[str | None, bool]:
    """The run's session model as the summary names it: its own, or for an agentic run naming none the one the registry declares for its location, read through the boundary, and whether it was declared so."""

    if run.session_model is not None or run.setting != "agentic":
        return run.session_model, False

    declared = boundary.declared_model_for(location)

    return declared, declared is not None


def read_group(work: Work) -> Done:
    """One worker's job: the group's rows, each through the adapter and the scrub once, then the summary, and the group's own candidates for the hand check, at most `hand_check` of them. Nothing after the scrub sees the raw text.

    The worker builds its own boundary from the source and re-admits its ticket against it, for
    the primary reader, before the reader sees the group, so a stale or tampered ticket reads
    nothing and a companion ticket is refused by position and kind until a companion reader
    exists. A row outside a declared field filter, or one the adapter excludes by a declared
    rule, is counted under its kind and is no run. A row the adapter refuses, a ValueError of the
    house's refusal classes, is the row's, as is a run outside its source's grading, a field the
    source's fielded rule refuses, or a domain against the declaration: it stands as an empty run
    carrying the refusal's kind and the group goes on. Any other error, a crash of the adapter,
    propagates and stops the survey.

    Under a sibling companion each record's key and first user message go into the boundary's
    index, and a run whose record carries none is handed back waiting, for finish_group once the
    parent holds every row's.
    """

    # The policy's wait comes from this worker's own generator: the one the Work carried came with the
    # parent's generator state, the same in every worker, so every worker would wait alike.
    configure_hub(
        replace(work.retry, uniform=random.uniform),
        cache=work.cache,
        token=work.hub_token,
        user_agent=work.user_agent,
    )
    before = hub_cost()
    source = attached(work.source)
    boundary = Boundary.of(source)
    taking = Taking(
        work,
        source,
        boundary,
        counter_of(work.tokenizer, ENCODE_THREADS),
        boundary.siblings,
        field_column_of(source),
    )
    excluded: dict[str, int] = {}
    waiting: list[Waiting] = []
    order: list[bool] = []
    group = boundary.admitted(work.ticket, "primary")
    columns = boundary.columns_with_filters(source.columns)
    rows = iter(source.reader.rows(boundary, group, columns, work.limit))
    for where, row in at_rows(boundary, rows, group.index):
        outside = boundary.refusing_filter(row)
        if outside is not None:
            tallied(excluded, f"{outside} {OUTSIDE_FILTER}")
            continue

        field_facts: dict[str, int] = {}
        field_read: CompanionField | None = None
        try:
            read, field_read = read_row(row, source, boundary, field_facts)
            raw = domained(read, source, where)
        except ExcludedRowError as error:
            tallied(excluded, error.kind)
            continue
        except ValueError as error:
            unread = unread_run(source, where, error, field_facts)
            taking.take(declared_on(unread, source), None, where)
            order.append(True)
            continue

        opened = with_companion(raw, row, source, boundary, where)
        if isinstance(opened, Waiting):
            waiting.append(replace(opened, field=field_read))
            order.append(False)
            continue

        run, rebuilt_from = opened
        taking.take(run, rebuilt_from, where, field_read)
        order.append(True)

    return Done(
        taking.summaries,
        taking.candidates,
        hub_cost() - before,
        excluded,
        taking.hashes,
        boundary.siblings,
        tuple(waiting),
        tuple(order),
    )


def finish_group(finish: Finish) -> Done:
    """One worker's job over a group's runs that waited: each opened from its key's siblings under the pass's whole index, then the scrub, the summary and the hand check as read_group takes a run. No row is read again and the hub is not asked.

    Raises:
        CompanionError: the source declares no sibling companion, or a key's one sibling text is blank, by the run's position and the kind.
    """

    source = attached(finish.work.source)
    companion = sibling_declared(source)
    taking = Taking(
        finish.work,
        source,
        Boundary.of(source),
        counter_of(finish.work.tokenizer, ENCODE_THREADS),
        finish.siblings,
        field_column_of(source),
    )
    for waiting in finish.waiting:
        run, rebuilt_from, sibling_document = opened_from_siblings(
            waiting, companion, finish.siblings
        )
        taking.take(run, rebuilt_from, waiting.where, waiting.field, sibling_document)

    return Done(taking.summaries, taking.candidates, HubCost(), {}, taking.hashes)


def finished(finish: Finish, done: Done) -> None:
    """Holds a group's late opening to its waiting runs: one summary per run that waited.

    Raises:
        ValueError: the summaries are fewer or more than the runs that waited, said by the group's index and the figures.
    """

    if len(done.summaries) != len(finish.waiting):
        raise ValueError(
            f"group {finish.work.ticket.index}: runs that waited: {len(finish.waiting)}, summaries: {len(done.summaries)}"
        )

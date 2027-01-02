"""The first pass over the arrived summaries: each task's deduplication slot to its best run under the tier table and the solve rates, by the slot order."""

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from thirdviewbench.contracts.survey.run import Grading, domain_order
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.contracts.survey.tiers import Tier
from thirdviewbench.data.survey.outputs.outputs import append, lines_of
from thirdviewbench.data.survey.rules.rules import (
    AHEAD_OF_DEDUPLICATION,
    RepositoryKey,
    passes,
    refiltered,
    repository_group,
    whole,
)
from thirdviewbench.data.survey.rules.tiers import TierTable

# The runs at the source's prior every model's solve rate starts from, so a model's few runs move its rate off the prior less than many runs would.
PRIOR_RUNS = 10


type SolveRates = dict[str | None, Fraction]


type SlotRank = tuple[bool, bool, bool, float, Tier, Fraction, bool, int, str, int, str]


# The deduplication slot: a task key and its domain bin by domain_order, the five or the declared absence on a research run, one bin on a run of another pillar.
type Slot = tuple[str, int]


@dataclass(frozen=True)
class Rules:
    """What the two passes rank and filter by beyond the summaries: the tier table that ran, and the source's grading as declared now, which the resolved stage is counted under."""

    tiers: TierTable
    grading: Grading


@dataclass
class RepositoryTotals:
    """The whole runs of one repository under one pillar and model, by stored session: each session once, with every task it was recorded under and its bytes, so a run's same-repo count is the sessions on another task, never its own, in any row order."""

    sessions: dict[str, tuple[set[str], int]] = field(default_factory=dict)

    def add(self, raw_session_sha256: str, task: str, size: int) -> None:
        """One more whole run, by its stored session, its task kept beside the session's others."""

        task_keys, _ = self.sessions.setdefault(raw_session_sha256, (set(), size))
        task_keys.add(task)

    def beside(self, task: str, raw_session_sha256: str) -> tuple[int, int]:
        """The sessions and bytes recorded under some task but this one, the run's own session aside."""

        others = [
            size
            for session, (task_keys, size) in self.sessions.items()
            if session != raw_session_sha256 and task_keys - {task}
        ]

        return len(others), sum(others)

    def taken_by(self, pool: set[tuple[str, str]]) -> dict[str, int]:
        """The sessions, each with its bytes, some run of the pool, given as (session, task) pairs, takes: every session on another task than some pool run's that is not that run's own, by id, so the reach counts none no pool run can use and none twice."""

        return {
            session: size
            for session, (task_keys, size) in self.sessions.items()
            if any(
                raw_session_sha256 != session and task_keys - {task}
                for raw_session_sha256, task in pool
            )
        }


def solve_rates(arrived: Path) -> SolveRates:
    """Per session model over every arrived summary, its solve rate shrunk toward the source's prior: (solved + PRIOR_RUNS * prior) / (runs + PRIOR_RUNS), solved its runs whose resolved is True and runs every one of its runs, a None resolved among them.

    The prior is the source's solved runs over its runs with a known outcome, True or False, across
    every model, and 0 where no run has one, so a source recording no verdict ranks every model
    alike. Every rate is an exact fraction, so two models at one rate tie and fall to the report:
    a rounded rate broke 1/3 against 5/15 by the division's last bit. The table is read once before
    any slot is given, so a fresh run and --refilter rank by one table.
    """

    runs: dict[str | None, int] = {}
    solved: dict[str | None, int] = {}
    known = 0
    for summary in lines_of(arrived, RunSummary):
        model = summary.session_model
        runs[model] = runs.get(model, 0) + 1
        if summary.resolved is None:
            continue

        known += 1
        if summary.resolved:
            solved[model] = solved.get(model, 0) + 1

    prior = Fraction(0)
    if known:
        prior = Fraction(sum(solved.values()), known)

    return {
        model: (solved.get(model, 0) + PRIOR_RUNS * prior) / (count + PRIOR_RUNS)
        for model, count in runs.items()
    }


def score_rank(summary: RunSummary) -> tuple[bool, float]:
    """The run's score as the slot order reads it: a run with no score after every scored one, a score of 0 among them, then the higher score first. Every run of a pass_fail or none source ties here and the keys after decide.

    Absence is its own key: as a figure of 0 it tied a scored 0 and let the longer run win.
    """

    if summary.score is None:
        return True, 0.0

    return False, -summary.score


def slot_rank(summary: RunSummary, rates: SolveRates, tiers: TierTable) -> SlotRank:
    """The run's rank for its task's deduplication slot, the smallest first.

    The setting filter passed, scrub clean, a score at all, the higher score, the model's tier,
    its solve rate in the source, the explicit final report, the conversation tokens, the raw_session_sha256,
    the domain, then the source id. The higher score, the higher rate and the longer conversation
    come first, the smallest raw_session_sha256, the domain in the contract's order, a word before none, and
    the smallest source id as the tie-breaks, so two rows of one session, which share the raw_session_sha256,
    never rank by the stream's order however alike. Every key is on the summary and none in the
    text, so a fresh run and --refilter rank
    alike. The two filter keys lead so the slot never goes to a run that cannot stand in the pool;
    the score stands where the resolved stage stands for a pass_fail source, since a fractional
    source drops no run there and the figure itself says which run of a task to keep; the tier
    comes before the rate so a weaker model's higher rate never outranks a frontier trace; the
    conversation tokens leave every tool output out, so a raw stdout dump never outranks a longer
    answer.
    """

    return (
        not summary.filters.setting,
        not summary.filters.scrub_clean,
        *score_rank(summary),
        tiers.tier_of(summary.session_model),
        -rates[summary.session_model],
        not summary.rank.final_report,
        -summary.rank.conversation_tokens,
        summary.raw_session_sha256,
        domain_order(summary.pillar, summary.domain),
        summary.source_id,
    )


def slot_of(summary: RunSummary) -> Slot:
    """The deduplication slot a run competes for: its task key and its domain bin by domain_order.

    On a research source the deduplication operates inside each domain, so a run outside the
    five never displaces a word's; a run of another pillar has one bin, so its slot is the task's
    whatever facts it carries.
    """

    return summary.task_sha256, domain_order(summary.pillar, summary.domain)


def best_runs(arrived: Path, rates: SolveRates, rules: Rules) -> dict[Slot, int]:
    """Per slot, a task key and a domain bin, the line of the run that takes it.

    Of the runs that pass every filter ahead of the deduplication under the rules, the one
    slot_rank puts first; its last key is the source id, so no order of arrival decides.
    """

    best: dict[Slot, tuple[SlotRank, int]] = {}
    for line, arrived_summary in enumerate(lines_of(arrived, RunSummary)):
        summary = refiltered(arrived_summary, rules.grading)
        if not passes(summary, AHEAD_OF_DEDUPLICATION):
            continue

        rank = slot_rank(summary, rates, rules.tiers)
        slot = slot_of(summary)
        held = best.get(slot)
        if held is None or rank < held[0]:
            best[slot] = (rank, line)

    return {slot: line for slot, (_, line) in best.items()}


def slotted(
    arrived: Path, into: Path, rules: Rules
) -> dict[RepositoryKey, RepositoryTotals]:
    """The first pass, three reads of the arrived summaries: the solve rates, each slot to its best passing run under the rules, then each summary refiltered, its slot answered and written on, and the whole runs counted by repository and task.

    The best run of each slot among those that pass every filter ahead keeps it, every other run
    of the slot loses it, and a run that fails a filter ahead takes none; a source of another
    pillar has one bin, so its slot is the task's. The counts by repository and task are the
    same-repo counts' source.
    """

    rates = solve_rates(arrived)
    best = best_runs(arrived, rates, rules)
    by_repository: dict[RepositoryKey, RepositoryTotals] = {}
    with into.open("w", encoding="utf-8") as sink:
        for line, arrived_summary in enumerate(lines_of(arrived, RunSummary)):
            current = refiltered(arrived_summary, rules.grading)
            keep = True
            if passes(current, AHEAD_OF_DEDUPLICATION):
                keep = best[slot_of(current)] == line

            filters = current.filters.model_copy(update={"deduplicated": keep})
            summary = current.model_copy(update={"filters": filters})
            append(sink, [summary])

            key = repository_group(summary)
            if key is not None and whole(summary):
                by_repository.setdefault(key, RepositoryTotals()).add(
                    summary.raw_session_sha256, summary.task_sha256, summary.bytes
                )

    return by_repository

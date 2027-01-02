"""The second pass over the slotted summaries: the pool's diversity signals and same-repo counts, every total, the lengths, the reach, the hand check refreshed and the shortlist written."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path

from thirdviewbench.contracts.root import Pillar
from thirdviewbench.contracts.survey.funnel import (
    Distribution,
    Lengths,
    ModelReach,
    Quantiles,
    Reach,
    Tagged,
    Turns,
)
from thirdviewbench.contracts.survey.run import AnswerPlacement, EndKind
from thirdviewbench.contracts.survey.shortlist import ShortlistCaps
from thirdviewbench.contracts.survey.summary import (
    HandCheckRun,
    RunSummary,
    Signals,
    Tags,
)
from thirdviewbench.data.survey.outputs.outputs import (
    HAND_CHECK,
    LENGTHS,
    REACH,
    SHORTLIST,
    SLOTTED,
    SUMMARIES,
    append,
    lines_of,
    write_json,
)
from thirdviewbench.data.survey.passes.shortlist import (
    Contender,
    contender_of,
    shortlist_of,
)
from thirdviewbench.data.survey.passes.slots import RepositoryTotals, Rules, slotted
from thirdviewbench.data.survey.rules.filters import has_protocol
from thirdviewbench.data.survey.rules.rules import (
    FUNNEL_ORDER,
    ModelKey,
    RepositoryKey,
    model_key,
    passes,
    repository_group,
    whole,
)
from thirdviewbench.data.survey.rules.tiers import TierTable

# The disk a whole build may take: a source whose whole runs alone pass it is said so on the run's last line.
BUILD_CAP_BYTES = 100 * 10**9


@dataclass(frozen=True)
class Labels:
    """What every output names: the source, the registry it came from, and the source's pillar, which the shortlist's selection follows."""

    source: str
    registry: str
    pillar: Pillar


@dataclass
class ModelTotals:
    """The reach's running totals for one pillar and session model."""

    runs: int = 0
    whole_runs: int = 0
    whole_tokens: int = 0
    whole_bytes: int = 0
    pool_runs: int = 0
    pool_tokens: int = 0
    pool_bytes: int = 0
    same_repo_per_run: list[int] = field(default_factory=list)
    pool_by_repository: dict[RepositoryKey, set[tuple[str, str]]] = field(
        default_factory=dict
    )


@dataclass
class Settling:
    """Everything the two passes accumulate, never the summaries themselves: per-run integers, and per task, session and repository the keys the deduplication and the same-repo counts need, which grow with the source's run count and never with its text."""

    tokens: list[int] = field(default_factory=list)
    human_turns: list[int] = field(default_factory=list)
    pool_tokens: list[int] = field(default_factory=list)
    pool_human_turns: list[int] = field(default_factory=list)
    after: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(FUNNEL_ORDER, 0)
    )
    tagged: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(Tagged.model_fields, 0)
    )
    problems: dict[str, int] = field(default_factory=dict)
    answer_placements: dict[AnswerPlacement, int] = field(default_factory=dict)
    facts: dict[str, int] = field(default_factory=dict)
    end_kinds: dict[EndKind, int] = field(default_factory=dict)
    models: dict[ModelKey, ModelTotals] = field(default_factory=dict)
    verdicts: dict[str, tuple[Tags, bool, Signals]] = field(default_factory=dict)
    by_repository: dict[RepositoryKey, RepositoryTotals] = field(default_factory=dict)


def same_repo_of(
    summary: RunSummary, by_repository: dict[RepositoryKey, RepositoryTotals]
) -> tuple[int, int]:
    """The whole runs of the run's repository and model on another task, and their bytes: what a build takes its same-repo haystack from. Nothing without a repository."""

    key = repository_group(summary)
    if key is None or key not in by_repository:
        return 0, 0

    return by_repository[key].beside(summary.task_sha256, summary.raw_session_sha256)


def counted(settling: Settling, summary: RunSummary, in_pool: bool) -> None:
    """One summary's share of every total the outputs need."""

    settling.tokens.append(summary.tokens)
    settling.human_turns.append(summary.human_turns)
    for name in dict.fromkeys(summary.problems):
        settling.problems[name] = settling.problems.get(name, 0) + 1
    for name in summary.facts:
        settling.facts[name] = settling.facts.get(name, 0) + 1

    placement = summary.answer_placement
    if placement is not None:
        settling.answer_placements[placement] = (
            settling.answer_placements.get(placement, 0) + 1
        )

    for index, name in enumerate(FUNNEL_ORDER):
        if passes(summary, FUNNEL_ORDER[: index + 1]):
            settling.after[name] += 1

    if in_pool:
        settling.end_kinds[summary.end_kind] = (
            settling.end_kinds.get(summary.end_kind, 0) + 1
        )

    totals = settling.models.setdefault(model_key(summary), ModelTotals())
    totals.runs += 1
    if whole(summary):
        totals.whole_runs += 1
        totals.whole_tokens += summary.tokens
        totals.whole_bytes += summary.bytes

    if not in_pool:
        return

    settling.pool_tokens.append(summary.tokens)
    settling.pool_human_turns.append(summary.human_turns)
    totals.pool_runs += 1
    totals.pool_tokens += summary.tokens
    totals.pool_bytes += summary.bytes
    totals.same_repo_per_run.append(summary.same_repo_sessions)
    key = repository_group(summary)
    if key is not None:
        totals.pool_by_repository.setdefault(key, set()).add(
            (summary.raw_session_sha256, summary.task_sha256)
        )

    directives = summary.signals.directives
    marks = {
        "dictated_format": summary.tags.dictated_format,
        "own_format_instruction": summary.tags.own_format_instruction,
        "directive_in_system": directives.system is not None,
        "directive_in_opening_user": directives.opening_user is not None,
        "directive_in_later_user": directives.later_user is not None,
        "directive_in_assistant": directives.assistant is not None,
        "assistant_protocol": has_protocol(summary.signals.assistant_shape),
    }
    for name, marked in marks.items():
        settling.tagged[name] += int(marked)


def ranked(
    slotted_path: Path,
    into: Path,
    by_repository: dict[RepositoryKey, RepositoryTotals],
    sampled_ids: set[str],
) -> Settling:
    """The second pass, one summary at a time: each run in the pool given its diversity signals and same-repo counts, written on as the final summaries, every total counted, the sampled runs' verdicts kept for the hand check."""

    settling = Settling(by_repository=by_repository)
    repositories: set[str] = set()
    kinds: set[str] = set()
    languages: set[str] = set()
    with into.open("w", encoding="utf-8") as sink:
        for slotted_summary in lines_of(slotted_path, RunSummary):
            summary = slotted_summary
            in_pool = passes(summary, FUNNEL_ORDER)
            if in_pool:
                rank = summary.rank.model_copy(
                    update={
                        "new_repository": summary.repo_sha256 is not None
                        and summary.repo_sha256 not in repositories,
                        "new_task_kind": summary.task_kind not in kinds,
                        "new_language": summary.language not in languages,
                    }
                )
                same_repo_sessions, same_repo_bytes = same_repo_of(
                    summary, by_repository
                )
                summary = summary.model_copy(
                    update={
                        "rank": rank,
                        "same_repo_sessions": same_repo_sessions,
                        "same_repo_bytes": same_repo_bytes,
                    }
                )
                if summary.repo_sha256 is not None:
                    repositories.add(summary.repo_sha256)
                kinds.add(summary.task_kind)
                languages.add(summary.language)

            append(sink, [summary])
            counted(settling, summary, in_pool)
            if summary.raw_session_sha256 in sampled_ids:
                settling.verdicts[summary.raw_session_sha256] = (
                    summary.tags,
                    summary.rank.last_turn_asks_report,
                    summary.signals,
                )

    return settling


def nearest_rank(values: Sequence[int], share: float) -> int:
    """The value at rank ceil(share n) of the sorted values, the nearest-rank quantile."""

    ordered = sorted(values)
    return ordered[max(ceil(share * len(ordered)), 1) - 1]


def distribution_of(tokens: Sequence[int], human_turns: Sequence[int]) -> Distribution:
    """The lengths of a set of runs: tokens and human turns, None for no run."""

    if not tokens:
        return Distribution(count=0, tokens=None, human_turns=None)

    return Distribution(
        count=len(tokens),
        tokens=Quantiles(
            median=nearest_rank(tokens, 0.5),
            p90=nearest_rank(tokens, 0.9),
            max=max(tokens),
        ),
        human_turns=Turns(median=nearest_rank(human_turns, 0.5), max=max(human_turns)),
    )


def candidates_union(totals: ModelTotals, settling: Settling) -> tuple[int, int]:
    """The distinct stored sessions some pool run of the model takes as same-repo, and their bytes: in each repository with pool runs, every whole session on another task than some pool run's and not its own, once however many repositories can take it."""

    taken: dict[str, int] = {}
    for key, pool in totals.pool_by_repository.items():
        taken.update(settling.by_repository.get(key, RepositoryTotals()).taken_by(pool))

    return len(taken), sum(taken.values())


def reach_of(labels: Labels, settling: Settling, reach_tokens: int) -> Reach:
    """Per pillar and session model in order of first appearance, the whole runs' tokens against the reach length, and the disk of the pool and its same-repo candidates."""

    models = []
    for (pillar_name, session_model), totals in settling.models.items():
        candidate_sessions, candidate_bytes = candidates_union(totals, settling)
        per_run = None
        if totals.same_repo_per_run:
            per_run = Turns(
                median=nearest_rank(totals.same_repo_per_run, 0.5),
                max=max(totals.same_repo_per_run),
            )

        models.append(
            ModelReach(
                pillar=pillar_name,
                session_model=session_model,
                runs=totals.runs,
                whole_runs=totals.whole_runs,
                whole_tokens=totals.whole_tokens,
                whole_bytes=totals.whole_bytes,
                pool_runs=totals.pool_runs,
                pool_tokens=totals.pool_tokens,
                pool_bytes=totals.pool_bytes,
                candidate_sessions=candidate_sessions,
                candidate_bytes=candidate_bytes,
                same_repo_per_pool_run=per_run,
                reaches=totals.whole_tokens >= reach_tokens,
            )
        )

    return Reach(
        source=labels.source,
        registry=labels.registry,
        reach_tokens=reach_tokens,
        models=models,
    )


# A hand-check record with its place, the file's name and the line's number as the read gave it (placed_lines) or as the write will give it (the fresh run's sample, in order), which the refusal names and nothing recounts.
type Placed = tuple[str, HandCheckRun]


def placed_sample(sampled: Sequence[HandCheckRun]) -> list[Placed]:
    """A fresh run's sampled records with the places their lines will have in hand-check.jsonl, in the order written."""

    return [
        (f"{HAND_CHECK}:{number}", record) for number, record in enumerate(sampled, 1)
    ]


def refreshed(where: str, record: HandCheckRun, settling: Settling) -> HandCheckRun:
    """The hand check's record with the verdicts its run now answers, its text as sampled.

    Raises:
        ValueError: the record names a run the summaries do not hold, by the record's place, the file's name and line as read, never by the id.
    """

    if record.raw_session_sha256 not in settling.verdicts:
        raise ValueError(f"{where}: names a run summaries.jsonl does not hold")

    tags, asks_report, signals = settling.verdicts[record.raw_session_sha256]

    return record.model_copy(
        update={
            "no_dictated_format": not tags.dictated_format,
            "no_own_format_instruction": not tags.own_format_instruction,
            "last_turn_asks_report": asks_report,
            "signals": signals,
        }
    )


def contenders_of(
    summaries: Iterable[RunSummary], tiers: TierTable
) -> Iterator[Contender]:
    """The shortlist's contenders among the final summaries: the whole runs with no problem, each with whether it is in the pool and its tier and family under the table, projected to their keys as they stream so no text stays in hand."""

    for summary in summaries:
        if whole(summary) and not summary.problems:
            yield contender_of(summary, passes(summary, FUNNEL_ORDER), tiers)


def disk_line(reach: Reach) -> str:
    """The run's last line: the pool's runs and bytes, its haystack candidates' sessions and bytes, the whole runs' bytes, and a word when the whole runs alone pass BUILD_CAP_BYTES."""

    pool_runs = sum(model.pool_runs for model in reach.models)
    pool_bytes = sum(model.pool_bytes for model in reach.models)
    sessions = sum(model.candidate_sessions for model in reach.models)
    candidate_bytes = sum(model.candidate_bytes for model in reach.models)
    whole_bytes = sum(model.whole_bytes for model in reach.models)

    line = (
        f"pool {pool_runs} runs, {pool_bytes} bytes; haystack candidates {sessions} sessions, "
        f"{candidate_bytes} bytes; whole runs {whole_bytes} bytes"
    )
    if whole_bytes > BUILD_CAP_BYTES:
        line += f", past the {BUILD_CAP_BYTES} byte build cap on its own"

    return line


def settle(
    arrived: Path,
    staging: Path,
    sampled: Sequence[Placed],
    labels: Labels,
    tokenizer: str,
    reach_tokens: int,
    caps: ShortlistCaps,
    rules: Rules,
) -> tuple[Settling, Reach]:
    """The two passes over the arrived summaries into the staging folder, under the rules: the final summaries, the lengths, the reach, the hand check with its verdicts refreshed, then the shortlist from the final summaries.

    Returns:
        The totals, for the funnel, and the reach, for the run's last line.
    """

    tiers = rules.tiers
    by_repository = slotted(arrived, staging / SLOTTED, rules)
    settling = ranked(
        staging / SLOTTED,
        staging / SUMMARIES,
        by_repository,
        {record.raw_session_sha256 for _, record in sampled},
    )
    (staging / SLOTTED).unlink()

    write_json(
        staging / LENGTHS,
        Lengths(
            source=labels.source,
            registry=labels.registry,
            tokenizer=tokenizer,
            runs=distribution_of(settling.tokens, settling.human_turns),
            pool=distribution_of(settling.pool_tokens, settling.pool_human_turns),
        ),
    )
    reach = reach_of(labels, settling, reach_tokens)
    write_json(staging / REACH, reach)
    with (staging / HAND_CHECK).open("w", encoding="utf-8") as sink:
        append(sink, [refreshed(where, record, settling) for where, record in sampled])

    contenders = contenders_of(lines_of(staging / SUMMARIES, RunSummary), tiers)
    write_json(
        staging / SHORTLIST,
        shortlist_of(
            labels.source, labels.registry, labels.pillar, caps, tiers.ran, contenders
        ),
    )

    return settling, reach

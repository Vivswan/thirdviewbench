"""The headline and the rank over the scores, and the file they go into: the agentic column averaged over the profiles with chat beside it, the buckets of overlapping intervals, the comparability every run is held to, and score.yaml.

The runs are scored in setting and profile order whatever --runs' order, one seeded stream
resampling them in turn, so the same inputs give the same bytes. Every refusal names a run by its
place among --runs and a kind, never a tier file's hash or a model's name.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from random import Random

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.root import GroupedId, Setting, TierName
from thirdviewbench.contracts.score import (
    SCORING_VERSION,
    TIE_BREAK_POINT,
    Column,
    Headline,
    Interval,
    RankBucket,
    Ranked,
    ScoreFile,
)
from thirdviewbench.contracts.votes import Modality
from thirdviewbench.data.build.folder.documents import yaml_bytes
from thirdviewbench.run.replay.store import land_bytes
from thirdviewbench.score.pass_lines import PASS_LINES
from thirdviewbench.score.read import Panel, RunFolder
from thirdviewbench.score.score import (
    RESAMPLES,
    Scored,
    interval_of,
    percent,
    picks_of,
    score_of,
)
from thirdviewbench.score.util import ScoreError

# The file a scoring run writes under --out.
SCORE_FILE = "score.yaml"

# The seed the bootstrap resamples under when --seed names none.
DEFAULT_SEED = 20261229

# The setting the headline is over, and the one whose column stands beside it, never averaged in.
HEADLINE_SETTING: Setting = "agentic"
BESIDE_SETTING: Setting = "chat"


@dataclass(frozen=True)
class Settled:
    """What a scoring run is settled under beyond the runs.

    Attributes:
        panel: the judges and the modalities named.
        seed: the seed the bootstrap resamples under.
        tier: whose rows the run writes, by the tier's folder name: the public and private tiers' rank, the personal tier's do not.
    """

    panel: Panel
    seed: int
    tier: TierName


@dataclass(frozen=True)
class Row:
    """One model's headline as the buckets read it.

    Attributes:
        model: the model as NAME:model.
        score: the published headline score.
        interval: its published interval.
        tie_break: the published win rate at TIE_BREAK_POINT, averaged over the agentic profiles.
    """

    model: GroupedId
    score: float
    interval: Interval
    tie_break: float


def comparable(runs: Sequence[RunFolder]) -> None:
    """Refuse runs that do not compare.

    Another tier file or mode than the first run's, a setting and profile covered twice, agentic
    runs naming other models than the first agentic run's, a chat run naming a model no agentic
    run names, or no agentic run at all.

    Raises:
        ScoreError: any of those, by the runs' places among --runs.
    """

    first = runs[0].plan
    covered: dict[tuple[Setting, str], int] = {}
    for place, run in enumerate(runs, 1):
        if run.plan.tier_sha256 != first.tier_sha256:
            raise ScoreError(
                f"--runs: run {place} of {len(runs)}: another tier file than run 1"
            )

        if run.plan.harness != first.harness:
            raise ScoreError(f"--runs: run {place} names another mode than run 1")

        key = (run.plan.setting, run.plan.rule.name)
        if key in covered:
            raise ScoreError(
                f"--runs: run {place} covers the setting and profile of run {covered[key]} again"
            )

        covered[key] = place

    agentic = [
        place
        for place, run in enumerate(runs, 1)
        if run.plan.setting == HEADLINE_SETTING
    ]
    if not agentic:
        raise ScoreError(
            f"--runs: no run covers the {HEADLINE_SETTING} setting, which the headline is over"
        )

    lead = agentic[0]
    models = set(runs[lead - 1].models)
    for place in agentic[1:]:
        if set(runs[place - 1].models) != models:
            raise ScoreError(f"--runs: run {place} names other models than run {lead}")

    for place, run in enumerate(runs, 1):
        if run.plan.setting != HEADLINE_SETTING and not set(run.models) <= models:
            raise ScoreError(
                f"--runs: run {place} names a model no {HEADLINE_SETTING} run names"
            )


def scored_runs(runs: Sequence[RunFolder], settled: Settled) -> list[Scored]:
    """Every score: the runs in setting and profile order, each resampled once from the seeded stream for all its models and modalities."""

    rng = Random(settled.seed)
    found = []
    for run in sorted(runs, key=lambda run: (run.plan.setting, run.plan.rule.name)):
        picks = picks_of(len(run.scored_trajectories()), rng)
        found.extend(
            score_of(run, model, modality, picks)
            for model in run.models
            for modality in settled.panel.modalities
        )

    return found


def column_of(scores: Sequence[Scored]) -> Column:
    """A setting's column: the scores averaged with equal weight over its profiles, the interval over the replicates averaged at the same index, and the per-profile sub-scores."""

    exact = sum((one.exact for one in scores), Fraction(0)) / len(scores)
    replicates = [
        sum((one.replicates[index] for one in scores), Fraction(0)) / len(scores)
        for index in range(RESAMPLES)
    ]
    by_profile = {
        one.score.profile: percent(one.exact)
        for one in sorted(scores, key=lambda one: one.score.profile)
    }

    return Column(
        score=percent(exact), interval=interval_of(replicates), by_profile=by_profile
    )


def tie_break_of(scores: Sequence[Scored]) -> float:
    """The win rate at TIE_BREAK_POINT averaged over the profiles with a cell there, published; none there is zero."""

    rates = [
        one.at_points[TIE_BREAK_POINT]
        for one in scores
        if TIE_BREAK_POINT in one.at_points
    ]
    if not rates:
        return percent(Fraction(0))

    return percent(sum(rates, Fraction(0)) / len(rates))


def by_model(
    scores: Sequence[Scored], setting: Setting, modality: Modality
) -> dict[str, list[Scored]]:
    """The scores of one setting under one modality, per model."""

    found: dict[str, list[Scored]] = {}
    for one in scores:
        if one.score.setting == setting and one.score.modality == modality:
            found.setdefault(one.score.model, []).append(one)

    return found


def headline_of(
    scores: Sequence[Scored], modality: Modality
) -> tuple[list[Headline], list[Row]]:
    """One modality's headline rows in model order, the agentic column with chat beside it, and the rows the buckets read."""

    agentic = by_model(scores, HEADLINE_SETTING, modality)
    beside = by_model(scores, BESIDE_SETTING, modality)
    columns = [(model, column_of(agentic[model])) for model in sorted(agentic)]
    headlines = [
        Headline(
            model=model,
            agentic=column,
            chat=column_of(beside[model]) if model in beside else None,
        )
        for model, column in columns
    ]
    rows = [
        Row(model, column.score, column.interval, tie_break_of(agentic[model]))
        for model, column in columns
    ]

    return headlines, rows


def bucket_of(rank: int, group: Sequence[Row]) -> RankBucket:
    """One bucket: its members by score, then the tie-break, then name, each after the first flagged when it shares the score before it."""

    members = sorted(group, key=lambda row: (-row.score, -row.tie_break, row.model))

    return RankBucket(
        rank=rank,
        models=[
            Ranked(
                model=row.model,
                score=row.score,
                tie_break=row.tie_break,
                tied=index > 0 and row.score == members[index - 1].score,
            )
            for index, row in enumerate(members)
        ],
    )


def buckets_of(rows: Sequence[Row]) -> list[RankBucket]:
    """The rank buckets: the connected runs of overlapping intervals, closed on the published scale, the highest run first, each rank one more than the models before it."""

    groups: list[list[Row]] = []
    reach = Fraction(-1)
    for row in sorted(
        rows, key=lambda row: (row.interval.low, row.interval.high, row.model)
    ):
        if groups and row.interval.low <= reach:
            groups[-1].append(row)
        else:
            groups.append([row])
        reach = max(reach, Fraction(row.interval.high))

    buckets = []
    rank = 1
    for group in reversed(groups):
        buckets.append(bucket_of(rank, group))
        rank += len(group)

    return buckets


def profiles_of(runs: Sequence[RunFolder]) -> dict[Setting, list[str]]:
    """Per setting covered, the profiles its column averages, in name order."""

    found: dict[Setting, set[str]] = {}
    for run in runs:
        found.setdefault(run.plan.setting, set()).add(run.plan.rule.name)

    return {setting: sorted(found[setting]) for setting in sorted(found)}


def score_file(runs: Sequence[RunFolder], settled: Settled) -> ScoreFile:
    """The file over the runs: what the scores are comparable within, every score, the headline per modality, and the buckets per modality for the public and private tiers' rows, none for the personal tier's.

    Raises:
        ScoreError: the runs do not compare.
    """

    comparable(runs)
    modalities = settled.panel.modalities
    scores = sorted(
        scored_runs(runs, settled),
        key=lambda one: (
            modalities.index(one.score.modality),
            one.score.setting,
            one.score.profile,
            one.score.model,
        ),
    )
    headline: dict[Modality, list[Headline]] = {}
    ranks: dict[Modality, list[RankBucket]] = {}
    for modality in modalities:
        headline[modality], rows = headline_of(scores, modality)
        ranks[modality] = buckets_of(rows)

    first = runs[0].plan

    return ScoreFile(
        scoring_version=SCORING_VERSION,
        pass_lines=PASS_LINES,
        mode=first.harness,
        tier_sha256=first.tier_sha256,
        seed=settled.seed,
        resamples=RESAMPLES,
        tier=settled.tier,
        judges=[f"{judge.endpoint}:{judge.id}" for judge in settled.panel.judges],
        modalities=list(modalities),
        profiles=profiles_of(runs),
        scores=[one.score for one in scores],
        headline=headline,
        ranks=None if settled.tier == "personal" else ranks,
    )


def write_score(out: GivenFolder, file: ScoreFile) -> None:
    """score.yaml under --out, written whole through the tier's YAML writer: the contract's field order, block sequences indented under their keys as the fleet's yamllint reads them, read back before it is trusted, so the same file gives the same bytes.

    Raises:
        OSError: the folder cannot be made or the file cannot be written.
        UnwritableError: the loader reads something else back than was written.
    """

    land_bytes(out.path / SCORE_FILE, yaml_bytes(file))

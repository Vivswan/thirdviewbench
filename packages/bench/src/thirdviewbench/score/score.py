"""The score over judged cells: each cell's verdicts and its point on the grid, the win rate per point and its equal-weight average, the four outcomes of skim by facts with the no-answer count, and the seeded bootstrap interval.

A rate is an exact fraction until it is published, rounded once to two decimals on the scale 0 to
100, so a tie between two scores is a tie as the reader sees it. The pillar sub-scores are held
back at one named seam, which refuses, until the owner's word.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import ceil, sqrt
from random import Random
from typing import NoReturn

from thirdviewbench.contracts.score import (
    ABSOLUTE_DISTANCES,
    DISTANCE_POINTS,
    SESSION_ALONE,
    CellRate,
    Interval,
    ProfileScore,
    Verdict,
)
from thirdviewbench.contracts.votes import Modality
from thirdviewbench.score.pass_lines import facts_pass, skim_passes
from thirdviewbench.score.read import Judged, RunFolder
from thirdviewbench.score.util import HeldBackError
from thirdviewbench.workers import GroupedModel

# The bootstrap: the resamples of the trajectories behind every interval, and the two percentiles its ends are, by nearest rank: the ceil(p * n)-th smallest of the n replicates that have the statistic, counted from one.
RESAMPLES = 1000
LOW_END = Fraction(1, 40)
HIGH_END = Fraction(39, 40)

# The decimals a published share keeps.
DECIMALS = 2

# The edges between neighbouring absolute distances, each their geometric mean: a measured distance below an edge bins to the distance under it. The session alone is no distance and has no edge.
EDGES = tuple(sqrt(lower * upper) for lower, upper in pairwise(ABSOLUTE_DISTANCES))

# Why the pillar seam refuses.
PILLARS_HELD_BACK = "pillar sub-scores are held back until the owner's word: nothing is computed per pillar and no pillar column is printed"

# The trajectories a resample picks, by their positions among the run's trajectories with a scored cell.
type Picks = Sequence[Sequence[int]]


@dataclass(frozen=True)
class Scored:
    """One score with what the headline reads beyond the record.

    Attributes:
        score: the record.
        exact: the score before publication, a fraction of one.
        at_points: per point with a cell, the win rate before publication.
        replicates: the score per resample, in the resamples' order, which the headline averages replicate by replicate.
    """

    score: ProfileScore
    exact: Fraction
    at_points: dict[int, Fraction]
    replicates: tuple[Fraction, ...]


def point_of(aimed: int, measured: int) -> int:
    """The grid point a cell counts under.

    A cell aimed at the session alone counts there, whatever the session's length measured. One aimed at an absolute
    distance counts under it when the record measured it, else under the bin of the measured distance: the absolute
    distance under the first edge above it, the last one past every edge.
    """

    if aimed == SESSION_ALONE:
        return SESSION_ALONE

    if aimed in ABSOLUTE_DISTANCES and measured == aimed:
        return aimed

    for point, edge in zip(ABSOLUTE_DISTANCES, EDGES, strict=False):
        if measured < edge:
            return point

    return ABSOLUTE_DISTANCES[-1]


def verdict_of(cell: Judged) -> Verdict:
    """One cell's verdict under the pass lines: a cell that answered nothing fails both."""

    position = cell.cell.position

    return Verdict(
        session_sha256=position.session_sha256,
        query=position.query,
        direction=position.direction,
        aimed=position.distance,
        measured=cell.measured,
        skim=cell.answered and skim_passes(cell.skim),
        facts=cell.answered and facts_pass(cell.facts),
        no_answer=not cell.answered,
    )


def percent(share: Fraction) -> float:
    """A share published on the scale 0 to 100, rounded once to DECIMALS."""

    return float(round(share * 100, DECIMALS))


def win_rate(verdicts: Sequence[Verdict]) -> Fraction:
    """The share of the cells whose sample beat the baseline under skim."""

    return Fraction(sum(1 for verdict in verdicts if verdict.skim), len(verdicts))


def by_point(judged: Iterable[tuple[int, Verdict]]) -> dict[int, list[Verdict]]:
    """The verdicts per grid point, the points in grid order and only those with a cell."""

    found: dict[int, list[Verdict]] = {}
    for point in DISTANCE_POINTS:
        verdicts = [verdict for at, verdict in judged if at == point]
        if verdicts:
            found[point] = verdicts

    return found


def averaged(rates: Mapping[int, Fraction]) -> Fraction:
    """The win rates averaged with equal weight over the points present."""

    return sum(rates.values(), Fraction(0)) / len(rates)


def picks_of(trajectories: int, rng: Random) -> list[list[int]]:
    """RESAMPLES picks of the trajectories with replacement, each as many as there are, from the seeded stream in order: a run's models and modalities share one resampling, so their intervals pair."""

    return [
        [int(rng.random() * trajectories) for _ in range(trajectories)]
        for _ in range(RESAMPLES)
    ]


def interval_of(samples: Sequence[Fraction]) -> Interval:
    """The bootstrap interval over the replicates that have the statistic: the nearest-rank percentiles at LOW_END and HIGH_END, each the ceil(p * n)-th smallest replicate counted from one, published."""

    ordered = sorted(samples)
    count = len(ordered)

    return Interval(
        low=percent(ordered[ceil(LOW_END * count) - 1]),
        high=percent(ordered[ceil(HIGH_END * count) - 1]),
    )


def cell_rate(
    point: int, verdicts: Sequence[Verdict], replicates: Sequence[Fraction]
) -> CellRate:
    """One point's record: its cells, the win rate with its interval, the four outcomes, the no-answer count and the verdicts."""

    return CellRate(
        point=point,
        cells=len(verdicts),
        rate=percent(win_rate(verdicts)),
        interval=interval_of(replicates),
        win=sum(1 for verdict in verdicts if verdict.skim and verdict.facts),
        over_compressed=sum(
            1 for verdict in verdicts if verdict.skim and not verdict.facts
        ),
        wall_of_text=sum(
            1 for verdict in verdicts if not verdict.skim and verdict.facts
        ),
        both_fail=sum(
            1 for verdict in verdicts if not verdict.skim and not verdict.facts
        ),
        no_answer=sum(1 for verdict in verdicts if verdict.no_answer),
        verdicts=list(verdicts),
    )


def resampled(
    groups: Sequence[Sequence[tuple[int, Verdict]]], picks: Picks
) -> tuple[list[Fraction], dict[int, list[Fraction]]]:
    """Per resample the score over the picked trajectories' cells, and per point the win rates of the resamples with a cell there."""

    scores = []
    at_points: dict[int, list[Fraction]] = {point: [] for point in DISTANCE_POINTS}
    for pick in picks:
        rates = {
            point: win_rate(verdicts)
            for point, verdicts in by_point(
                [judged for index in pick for judged in groups[index]]
            ).items()
        }
        for point, rate in rates.items():
            at_points[point].append(rate)
        scores.append(averaged(rates))

    return scores, at_points


def score_of(
    run: RunFolder, model: GroupedModel, modality: Modality, picks: Picks
) -> Scored:
    """The model's score under the run and the modality: every scored cell's verdict at its point, the win rate per point averaged with equal weight, and the intervals over the picks.

    The picks index the run's scored trajectories, as RunFolder.scored_trajectories lists them.
    """

    judged = [
        (point_of(cell.cell.position.distance, cell.measured), verdict_of(cell))
        for cell in run.judged[model, modality]
    ]
    groups = [
        [
            (point, verdict)
            for point, verdict in judged
            if verdict.session_sha256 == trajectory
        ]
        for trajectory in run.scored_trajectories()
    ]

    points = by_point(judged)
    at_points = {point: win_rate(verdicts) for point, verdicts in points.items()}
    replicates, replicate_points = resampled(groups, picks)
    # The model's name as the plan spells it, NAME:model, a record's own figure.
    named = run.plan.models[run.models.index(model)]
    score = ProfileScore(
        model=named,
        profile=run.plan.rule.name,
        setting=run.plan.setting,
        modality=modality,
        trajectories=len(groups),
        score=percent(averaged(at_points)),
        interval=interval_of(replicates),
        points=[
            cell_rate(point, verdicts, replicate_points[point] or [at_points[point]])
            for point, verdicts in points.items()
        ],
    )

    return Scored(score, averaged(at_points), at_points, tuple(replicates))


def pillar_scores(_scores: Sequence[ProfileScore]) -> NoReturn:
    """The seam where a score would be grouped by pillar: held back until the owner's word.

    Raises:
        HeldBackError: always, by the kind alone.
    """

    raise HeldBackError(PILLARS_HELD_BACK)

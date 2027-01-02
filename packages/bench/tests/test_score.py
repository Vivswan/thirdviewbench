"""The score over judged cells: the win rate per point and its equal-weight average, the bin of a measured distance off its aimed one, the four outcomes with the no-answer count, the seeded interval, and the held-back pillar seam."""

from fractions import Fraction
from pathlib import Path
from random import Random

import pytest
from helpers.score import JUDGES, MODEL_A, MODEL_B, TRAJECTORIES

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.score import DISTANCE_POINTS, Interval, ProfileScore
from thirdviewbench.score.read import Panel, read_run
from thirdviewbench.score.score import (
    RESAMPLES,
    Scored,
    interval_of,
    percent,
    picks_of,
    pillar_scores,
    point_of,
    score_of,
)
from thirdviewbench.score.util import HeldBackError
from thirdviewbench.workers import GroupedModel

PANEL = Panel(JUDGES, ("image",))
SEED = 2026


def given(root: Path, folder: str) -> GivenFolder:
    """A composed run as --runs would give it."""

    return GivenFolder(Given(f"runs/{folder}"), root / folder)


def scored(root: Path, folder: str, model: GroupedModel, seed: int = SEED) -> Scored:
    """One model's score over a composed run under the image modality, the bootstrap seeded."""

    run = read_run(given(root, folder), PANEL)
    picks = picks_of(len(run.scored_trajectories()), Random(seed))

    return score_of(run, model, "image", picks)


def outcomes(
    score: ProfileScore,
) -> list[tuple[int, int, float, int, int, int, int, int]]:
    """Per point: the point, its cells, the win rate, and the four outcomes with the no-answer count."""

    return [
        (
            point.point,
            point.cells,
            point.rate,
            point.win,
            point.over_compressed,
            point.wall_of_text,
            point.both_fail,
            point.no_answer,
        )
        for point in score.points
    ]


@pytest.mark.parametrize(
    ("aimed", "measured", "point"),
    [
        (32_000, 32_000, 32_000),
        (32_000, 80_000, 128_000),
        (32_000, 50_000, 32_000),
        (128_000, 70_000, 128_000),
        (0, 20_000, 0),
        (0, 0, 0),
        (5_000, 5_000, 8_000),
        (20_000, 20_000, 32_000),
        (900_000, 2_000_000, 900_000),
        (8_000, 600_000, 900_000),
    ],
    ids=[
        "aimed-and-measured-agree",
        "measured-past-the-edge-bins-up",
        "measured-short-of-the-edge-stays",
        "measured-below-its-point-bins-down-to-it",
        "the-session-alone-counts-there-whatever-its-length",
        "the-session-alone-measured-nothing",
        "off-grid-below-the-first-edge",
        "off-grid-above-the-first-edge",
        "past-the-last-point",
        "at-the-last-edge-bins-up",
    ],
)
def test_a_cell_counts_under_its_aimed_point_or_the_nearest_point_in_log_distance(
    aimed: int, measured: int, point: int
) -> None:
    """The session alone is its own point, counted whatever the session's length measured.

    The edges between the absolute distances sit at their geometric means, 16000, 64000, about 226274 and 600000 tokens,
    so a measured distance at or past one bins to the higher distance, and an aimed distance counts only when the
    record measured it.
    """

    assert point_of(aimed, measured) == point


def test_the_score_is_the_win_rate_averaged_with_equal_weight_over_the_points(
    score_runs: Path,
) -> None:
    """Model A under the named profile: the skim passes per point are 3, 3, 1, 2, 1 and 2 of 3, so the win rates average to two thirds, published as 66.67, with the breakdown and the no-answer count per point as the composer's letters say."""

    found = scored(score_runs, "agentic-named", MODEL_A)

    assert found.exact == Fraction(2, 3)
    assert (found.score.model, found.score.profile, found.score.setting) == (
        "example:model-a",
        "example/named",
        "agentic",
    )
    assert (found.score.modality, found.score.trajectories, found.score.score) == (
        "image",
        3,
        66.67,
    )
    assert outcomes(found.score) == [
        (0, 3, 100.0, 3, 0, 0, 0, 0),
        (8_000, 3, 100.0, 3, 0, 0, 0, 0),
        (32_000, 3, 33.33, 1, 0, 2, 0, 0),
        (128_000, 3, 66.67, 1, 1, 1, 0, 0),
        (400_000, 3, 33.33, 1, 0, 0, 2, 1),
        (900_000, 3, 66.67, 2, 0, 0, 1, 1),
    ]
    assert found.at_points == {
        0: Fraction(1),
        8_000: Fraction(1),
        32_000: Fraction(1, 3),
        128_000: Fraction(2, 3),
        400_000: Fraction(1, 3),
        900_000: Fraction(2, 3),
    }


def test_the_breakdown_names_each_cell_by_its_verdicts_and_a_no_answer_cell_fails_both(
    score_runs: Path,
) -> None:
    """At 400k the failed generation and at 900k the blank reply are no-answer cells, both-fail with no vote; the even split and the tie at 32k are walls of text, skim failing with facts passing."""

    found = scored(score_runs, "agentic-named", MODEL_A)
    verdicts = {
        point.point: [
            (verdict.session_sha256, verdict.skim, verdict.facts, verdict.no_answer)
            for verdict in point.verdicts
        ]
        for point in found.score.points
    }

    assert verdicts[32_000] == [
        (TRAJECTORIES[0], True, True, False),
        (TRAJECTORIES[1], False, True, False),
        (TRAJECTORIES[2], False, True, False),
    ]
    assert verdicts[128_000] == [
        (TRAJECTORIES[0], True, True, False),
        (TRAJECTORIES[1], True, False, False),
        (TRAJECTORIES[2], False, True, False),
    ]
    assert verdicts[400_000] == [
        (TRAJECTORIES[0], True, True, False),
        (TRAJECTORIES[1], False, False, False),
        (TRAJECTORIES[2], False, False, True),
    ]
    assert verdicts[900_000] == [
        (TRAJECTORIES[0], True, True, False),
        (TRAJECTORIES[1], True, True, False),
        (TRAJECTORIES[2], False, False, True),
    ]


def test_a_measured_distance_off_its_aimed_one_moves_the_cell_to_its_bin_with_both_stored(
    score_runs: Path,
) -> None:
    """Model A under the rules profile aims one cell at 32k that measured 80k: the 32k point keeps two cells, the 128k point takes four, and the moved cell's verdict carries both distances; model B over the same contexts moves the same cell."""

    for model in (MODEL_A, MODEL_B):
        found = scored(score_runs, "agentic-rules", model)
        by_point = {point.point: point for point in found.score.points}

        assert [point.cells for point in found.score.points] == [3, 3, 2, 4, 3, 3]
        assert [
            (verdict.aimed, verdict.measured) for verdict in by_point[128_000].verdicts
        ] == [
            (128_000, 128_000),
            (128_000, 128_000),
            (32_000, 80_000),
            (128_000, 128_000),
        ]
        assert found.exact == Fraction(5, 6)
        assert found.score.score == 83.33


def test_two_models_may_share_a_score_while_their_win_rates_differ_at_a_point(
    score_runs: Path,
) -> None:
    """Model A and model B both score two thirds under the named profile, A winning two of three at 900k and B none: the tie the rank breaks there."""

    a = scored(score_runs, "agentic-named", MODEL_A)
    b = scored(score_runs, "agentic-named", MODEL_B)

    assert a.exact == b.exact == Fraction(2, 3)
    assert (a.at_points[900_000], b.at_points[900_000]) == (Fraction(2, 3), Fraction(0))


def test_the_interval_is_a_seeded_bootstrap_over_trajectories_and_holds_the_score(
    score_runs: Path,
) -> None:
    """The same seed gives the same ends twice, another seed may move them, every end is on the published scale around the score, and the points carry intervals of their own."""

    first = scored(score_runs, "agentic-named", MODEL_A)
    again = scored(score_runs, "agentic-named", MODEL_A)
    other = scored(score_runs, "agentic-named", MODEL_A, seed=7)

    assert first.score == again.score
    assert len(first.replicates) == RESAMPLES
    assert first.replicates == again.replicates
    assert first.replicates != other.replicates
    assert first.score.interval.low <= first.score.score <= first.score.interval.high
    for point in first.score.points:
        assert point.interval.low <= point.rate <= point.interval.high
    assert all(
        Fraction(0) <= replicate <= Fraction(1) for replicate in first.replicates
    )


def test_the_interval_ends_are_the_nearest_rank_percentiles() -> None:
    """Nearest rank reads the ceil(p * n)-th smallest replicate, counted from one: with 25 zeros among 1000 the low end is the 25th, a zero, where rounding p * (n - 1) read the 26th, a one; over four replicates the ends are the first and the fourth."""

    assert interval_of([Fraction(0)] * 25 + [Fraction(1)] * 975) == Interval(
        low=0.0, high=100.0
    )
    assert interval_of([Fraction(k, 4) for k in range(4)]) == Interval(
        low=0.0, high=75.0
    )
    assert interval_of([Fraction(1, 3)]) == Interval(low=33.33, high=33.33)


def test_picks_resample_whole_trajectories_with_replacement_from_one_stream() -> None:
    """Every resample picks as many trajectories as there are, with replacement, from the seeded stream in order, so a run's models share one resampling."""

    picks = picks_of(3, Random(SEED))

    assert len(picks) == RESAMPLES
    assert all(len(pick) == 3 and set(pick) <= {0, 1, 2} for pick in picks)
    assert picks == picks_of(3, Random(SEED))
    assert any(len(set(pick)) < 3 for pick in picks)


@pytest.mark.parametrize(
    ("share", "published"),
    [
        (Fraction(2, 3), 66.67),
        (Fraction(1), 100.0),
        (Fraction(0), 0.0),
        (Fraction(1, 8), 12.5),
    ],
)
def test_a_share_is_published_on_the_scale_0_to_100_at_two_decimals(
    share: Fraction, published: float
) -> None:
    """The exact fraction rounds once, at publication, so two thirds reads 66.67 and an eighth 12.5."""

    assert percent(share) == published


def test_the_pillar_sub_scores_are_held_back_at_a_named_seam(score_runs: Path) -> None:
    """Nothing is computed per pillar until the owner's word: the one function that would group by pillar refuses by kind, so no caller adds a pillar column quietly."""

    found = scored(score_runs, "agentic-named", MODEL_A)

    with pytest.raises(HeldBackError, match=r"^pillar sub-scores are held back"):
        pillar_scores([found.score])


def test_the_grid_is_the_owners_six_points_the_session_alone_first() -> None:
    """The grid is the owner's decision, not the scorer's: the session alone at 0, then 8k, 32k, 128k, 400k and 900k tokens; a point moved here is a new scoring version, and every run and score file names the moved grid."""

    assert DISTANCE_POINTS == (0, 8_000, 32_000, 128_000, 400_000, 900_000)

"""The paired session-cluster bootstrap: whole sessions with replacement under a fixed seed, a resample with no positive taken again, the weights handed to the delta, and the refusals that keep it from spinning."""

import numpy as np
import pytest
from helpers.tune import synthetic

from thirdviewbench.data.tune.ap import average_precision
from thirdviewbench.data.tune.bootstrap import paired_bootstrap, session_index
from thirdviewbench.data.tune.constants import OVERALL


def test_sessions_are_indexed_in_order_of_first_appearance() -> None:
    """Each unit maps to its session's index, so a taken session weights every unit of it."""

    distinct, index = session_index(["b", "a", "b", "c", "a"])

    assert distinct == ["b", "a", "c"]
    assert index.tolist() == [0, 1, 0, 2, 1]


def test_the_same_seed_gives_the_same_resamples_and_the_weights_are_whole_sessions() -> (
    None
):
    """Under one seed the bootstrap repeats exactly; every weight is an integer count shared by a session's units."""

    reading = synthetic(1)
    seen = []

    def delta_of(weight: np.ndarray) -> float:
        seen.append(weight.copy())
        return float(weight.sum())

    first = paired_bootstrap(reading.sessions, reading.truth[OVERALL], delta_of, 20, 7)
    second = paired_bootstrap(reading.sessions, reading.truth[OVERALL], delta_of, 20, 7)

    assert first == second
    for weight in seen:
        assert np.array_equal(weight, weight.astype(int))
        by_session = {}
        for session, count in zip(reading.sessions, weight, strict=True):
            assert by_session.setdefault(session, count) == count


def test_a_resample_with_no_positive_is_taken_again_and_counted() -> None:
    """With two sessions and the positives all in one, a quarter of the resamples hold none; those are taken again, never scored."""

    sessions = tuple(["with"] * 10 + ["without"] * 10)
    truth = np.array([True] * 10 + [False] * 10)

    result = paired_bootstrap(
        sessions, truth, lambda weight: float((weight * truth).sum()), 200, 3
    )

    assert result.retaken > 0
    assert result.resamples == 200
    assert result.sessions == 2
    assert result.low > 0


def test_the_retake_bound_keeps_ten_empty_resamples_at_b_one_and_refuses_eleven() -> (
    None
):
    """Codex's boundary: with one positive session in twenty, a seed whose first ten resamples hold no positive is kept with ten retaken, and one whose first eleven hold none is refused.

    The seeds were searched once under the generator the bootstrap uses.
    """

    sessions = tuple(f"s{index}" for index in range(20) for _ in range(2))
    truth = np.array([index < 2 for index in range(40)])

    kept = paired_bootstrap(sessions, truth, lambda _weight: 1.0, 1, 25778)
    assert kept.retaken == 10
    assert kept.resamples == 1

    with pytest.raises(
        ValueError, match=r"11 resamples held no positive against 1 kept"
    ):
        paired_bootstrap(sessions, truth, lambda _weight: 1.0, 1, 20228)


def test_identical_readings_give_no_positive_delta() -> None:
    """P(delta > 0) is the share of replicates strictly above zero, so the incumbent against itself reads 0."""

    reading = synthetic(1)
    truth = reading.truth[OVERALL]
    probability = reading.probability[OVERALL]

    def delta_of(weight: np.ndarray) -> float:
        first = average_precision(truth, probability, weight)
        second = average_precision(truth, probability, weight)
        assert first is not None
        assert second is not None
        return first - second

    result = paired_bootstrap(reading.sessions, truth, delta_of, 50, 1)

    assert result.probability_positive == 0.0
    assert result.mean_delta == 0.0


def test_an_empty_split_an_all_negative_split_or_no_resample_is_refused() -> None:
    """Each would spin or allocate nothing; each is named before the loop starts."""

    with pytest.raises(ValueError, match="needs a unit"):
        paired_bootstrap((), np.array([], dtype=bool), lambda _: 0.0, 10, 1)

    with pytest.raises(ValueError, match="needs a positive, and the split has none"):
        paired_bootstrap(("a", "b"), np.array([False, False]), lambda _: 0.0, 10, 1)

    with pytest.raises(ValueError, match="keeps one resample at least, not 0"):
        paired_bootstrap(("a", "b"), np.array([True, False]), lambda _: 0.0, 0, 1)


def test_a_delta_within_the_tolerance_of_zero_is_no_win() -> None:
    """1/20 - 1/25 - 0.01 is 1.73e-18 in floating point; a replicate at that delta is a tie, so P(delta > 0) reads 0, not 1."""

    sessions = ("a", "b")
    truth = np.array([True, False])

    tie = paired_bootstrap(sessions, truth, lambda _: 1 / 20 - 1 / 25 - 0.01, 20, 1)
    win = paired_bootstrap(sessions, truth, lambda _: 1e-6, 20, 1)

    assert tie.probability_positive == 0.0
    assert tie.mean_delta != 0.0
    assert win.probability_positive == 1.0

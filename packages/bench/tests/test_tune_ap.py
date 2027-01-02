"""The average precision, the threshold rates, the Brier score and the Bernoulli KL, pinned by hand on small arrays.

The tie-group rule and the no-positive case the protocol asks for, the clamp that keeps a sum of
perfect steps at 1, and the weight rule the bootstrap rests on.
"""

import numpy as np
import pytest

from thirdviewbench.contracts.tune.score import ViewScore
from thirdviewbench.data.tune.ap import (
    average_precision,
    bernoulli_kl,
    brier,
    precision_recall_at,
)


def test_a_tie_group_is_one_step_and_reads_lower_than_the_untied_order() -> None:
    """Two units at one probability, a positive and a negative, form one step whose precision is 1/2; split into two steps the positive would read 1 or 1/2 by order, which no ranking by probability can decide."""

    truth = np.array([True, False, True])
    tied = average_precision(truth, np.array([0.9, 0.9, 0.5]))

    assert tied == pytest.approx(0.5 * 0.5 + 0.5 * (2 / 3))
    assert average_precision(truth, np.array([0.9, 0.8, 0.5])) == pytest.approx(
        0.5 * 1 + 0.5 * (2 / 3)
    )
    assert average_precision(truth, np.array([0.8, 0.9, 0.5])) == pytest.approx(
        0.5 * 0.5 + 0.5 * (2 / 3)
    )


def test_no_positive_is_none_and_never_zero() -> None:
    """A split with no positive has no average precision; a zero would read as a score."""

    assert average_precision(np.array([False, False]), np.array([0.9, 0.1])) is None
    assert average_precision(np.array([], dtype=bool), np.array([])) is None


def test_a_refused_positive_at_zero_ranks_last_and_still_counts() -> None:
    """A positive scored 0.0 for a refusal is not dropped: it forms the last step, at the precision of the whole, so the recall it costs shows in the figure."""

    truth = np.array([True, False, False, True])
    probability = np.array([0.9, 0.6, 0.3, 0.0])

    assert average_precision(truth, probability) == pytest.approx(
        0.5 * 1.0 + 0.5 * (2 / 4)
    )


def test_twenty_perfect_steps_sum_to_exactly_one_and_the_record_takes_it() -> None:
    """Codex's case: twenty distinct positives above one negative summed step by step to 1.0000000000000002 in floating point, which the ViewScore record's [0, 1] bound refused; the clamp returns exactly 1.0 and the record takes it."""

    truth = np.array([True] * 20 + [False])
    probability = np.array([1 - index / 100 for index in range(20)] + [0.1])

    figure = average_precision(truth, probability)

    assert figure == 1.0
    assert (
        ViewScore(
            view="find",
            runs=1,
            ap_overall=figure,
            measured_leaves=[],
            ap_leaves=None,
            ap_comb=figure,
            brier=None,
            leaves=[],
        ).ap_overall
        == 1.0
    )


@pytest.mark.parametrize(
    ("truth", "probability", "weight"),
    [
        ([True, False], [0.5, 0.9], [2, 1]),
        ([True, False, True], [0.3, 0.3, 0.8], [1, 3, 2]),
        ([False, True, True, False], [0.1, 0.2, 0.2, 0.9], [2, 2, 1, 1]),
    ],
)
def test_an_integer_weight_reads_as_that_many_copies_of_the_unit(
    truth: list[bool], probability: list[float], weight: list[int]
) -> None:
    """A cluster bootstrap's resample is a multiset of units; weighting a unit n times is the same figure as listing it n times."""

    repeated_truth = np.repeat(np.array(truth), weight)
    repeated_probability = np.repeat(np.array(probability), weight)

    assert average_precision(
        np.array(truth), np.array(probability), np.array(weight)
    ) == pytest.approx(average_precision(repeated_truth, repeated_probability))


def test_a_zero_weight_unit_is_out_of_the_resample() -> None:
    """A unit of a session not taken carries weight 0 and neither ranks nor counts, so a step of such units alone divides by nothing."""

    truth = np.array([False, True, True])
    probability = np.array([0.99, 0.5, 0.1])

    assert average_precision(truth, probability, np.array([0, 1, 1])) == pytest.approx(
        1.0
    )


def test_precision_and_recall_at_a_threshold_read_the_threshold_as_yes() -> None:
    """A unit exactly at the threshold reads as yes, as the audit's own threshold does; precision is None when nothing reaches, recall None with no positive."""

    truth = np.array([True, True, False, False])
    probability = np.array([0.5, 0.2, 0.5, 0.1])

    assert precision_recall_at(truth, probability, 0.5) == (0.5, 0.5)
    assert precision_recall_at(truth, probability, 0.9) == (None, 0.0)
    assert precision_recall_at(np.array([False]), np.array([0.9]), 0.5) == (0.0, None)


def test_the_brier_score_is_the_mean_squared_gap() -> None:
    """The informational Brier score of the overall."""

    assert brier(np.array([True, False]), np.array([0.8, 0.3])) == pytest.approx(
        (0.04 + 0.09) / 2
    )
    assert brier(np.array([], dtype=bool), np.array([])) is None


def test_the_bernoulli_kl_is_directed_and_finite_at_the_clips() -> None:
    """KL(p || q) is not KL(q || p): 0.8 against 0.2 reads 0.8 ln 4 + 0.2 ln (1/4) = 0.6 ln 4, the reverse the same figure by symmetry of these two, while 0.9 against 0.5 and 0.5 against 0.9 differ; clipping keeps a probability of 0 or 1 finite."""

    forward = bernoulli_kl(np.array([0.9]), np.array([0.5]), 0.01, 0.99)[0]
    backward = bernoulli_kl(np.array([0.5]), np.array([0.9]), 0.01, 0.99)[0]
    extreme = bernoulli_kl(np.array([1.0]), np.array([0.0]), 0.01, 0.99)

    assert forward == pytest.approx(0.9 * np.log(0.9 / 0.5) + 0.1 * np.log(0.1 / 0.5))
    assert backward == pytest.approx(0.5 * np.log(0.5 / 0.9) + 0.5 * np.log(0.5 / 0.1))
    assert forward != pytest.approx(backward)
    assert np.isfinite(extreme).all()
    assert extreme[0] == pytest.approx(0.99 * np.log(99) + 0.01 * np.log(1 / 99))

"""Readings: the per-unit mean over runs, the guard on mixed units, and the self-test's two transforms, the lift a true positive control."""

from dataclasses import replace

import numpy as np
import pytest
from helpers.tune import synthetic

from thirdviewbench.data.tune.constants import OVERALL
from thirdviewbench.data.tune.reading import (
    inverted,
    lifted,
    mean_of,
    same_prompts,
    same_units,
)


def test_the_mean_reading_averages_each_unit_question_by_question() -> None:
    """A 2-run reading is the mean of the per-unit probabilities, computed before any AP, never a mean of APs."""

    one = synthetic(1)
    two = synthetic(2)

    mean = mean_of([one, two])

    for question in one.questions:
        assert mean.probability[question] == pytest.approx(
            (one.probability[question] + two.probability[question]) / 2
        )
    assert mean.truth is one.truth
    assert mean.sessions == one.sessions


def test_readings_over_different_units_or_truths_are_refused() -> None:
    """A mean, a pairing or a bootstrap over two different splits would compare nothing; the guard names the call and the question."""

    one = synthetic(1)
    other = synthetic(1, units=40)
    wrong_truth = synthetic(1)
    wrong_truth.truth[OVERALL][0] = not wrong_truth.truth[OVERALL][0]

    with pytest.raises(ValueError, match="find over different units"):
        same_units([one, other], "mean")

    with pytest.raises(ValueError, match="find disagree on the truth of question 1"):
        same_units([one, wrong_truth], "mean")


def test_readings_asked_under_different_prompts_files_are_refused_by_call_and_view() -> (
    None
):
    """A mean, a KL, a gate or a sealed verdict over readings asked under two prompts files would combine two instruments into one figure; the guard names the call and the view, never a hash."""

    one = synthetic(1)
    other = replace(one, prompts_sha256="f" * 64)

    with pytest.raises(ValueError) as refusal:
        mean_of([one, other])
    assert (
        str(refusal.value)
        == "mean: readings of find asked under different prompts files"
    )

    with pytest.raises(ValueError) as refusal:
        same_prompts([one, other], "kl")
    assert (
        str(refusal.value) == "kl: readings of find asked under different prompts files"
    )
    assert "f" * 64 not in str(refusal.value)
    assert (
        mean_of([one, replace(one, probability=dict(one.probability))]).prompts_sha256
        == one.prompts_sha256
    )


def test_inverted_flips_every_probability() -> None:
    """The self-test's inverted control is 1 - p on the overall and every leaf alike."""

    reading = synthetic(1)

    flipped = inverted(reading)

    for question in reading.questions:
        assert flipped.probability[question] == pytest.approx(
            1 - reading.probability[question]
        )


def test_lifted_puts_every_positive_above_the_highest_negative() -> None:
    """A positive at 0.1 trailing a negative at 0.9 is set to 0.9 plus the amount, capped at 1, so the control ranks every positive first; a positive already higher stays, negatives and leaves are untouched."""

    reading = synthetic(1)
    positive = reading.truth[OVERALL]
    reading.probability[OVERALL][~positive] = 0.2
    reading.probability[OVERALL][np.flatnonzero(~positive)[0]] = 0.9
    reading.probability[OVERALL][positive] = 0.1
    reading.probability[OVERALL][np.flatnonzero(positive)[0]] = 0.98

    better = lifted(reading, 0.05)

    assert better.probability[OVERALL][positive].min() == pytest.approx(0.95)
    assert better.probability[OVERALL][np.flatnonzero(positive)[0]] == pytest.approx(
        0.98
    )
    assert better.probability[OVERALL][~positive] == pytest.approx(
        reading.probability[OVERALL][~positive]
    )
    assert better.probability["too_long"] is reading.probability["too_long"]
    assert lifted(reading, 0.5).probability[OVERALL][positive].max() == 1.0

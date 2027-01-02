"""The objective's arithmetic, pinned by hand with its constants stated.

The measured-leaf floor, the 0.70/0.30 combination weighted by positives, the mean over figures,
the length penalty at 0.02, a multi-unit KL table, the KL penalty at 0.02 stratified half and
half, and the refusals that replace a raw lookup error.
"""

import math

import numpy as np
import pytest
from helpers.tune import LEAVES, synthetic

from thirdviewbench.contracts.tune.score import KlPenalty, SectionScore
from thirdviewbench.data.tune.ap import average_precision
from thirdviewbench.data.tune.constants import FIND, OVERALL, Stratum
from thirdviewbench.data.tune.formulas import mean_of
from thirdviewbench.data.tune.reading import Reading
from thirdviewbench.data.tune.score import (
    ap_comb_of,
    ap_leaves_of,
    kl_of,
    kl_penalty,
    len_excess_of,
    measured_leaves_of,
    no_kl,
    section_ap_under,
    section_score,
    tag_of,
    tune_score,
    val_score,
)


def test_measured_leaves_need_three_positives() -> None:
    """The frozen list takes a leaf at 3 positives and over; the synthetic split has 12, 10, 8, ... positives per leaf, so the fifth leaf has 4 and the sixth 2."""

    reading = synthetic(1)

    measured = measured_leaves_of(reading.truth, LEAVES)

    assert measured == [
        "too_long",
        "said_twice",
        "wrong_device",
        "too_dense",
        "in_pieces",
    ]


@pytest.mark.parametrize(
    ("positives", "tag"),
    [
        (0, "unmeasured"),
        (1, "anecdotal"),
        (2, "anecdotal"),
        (3, "measured"),
        (9, "measured"),
    ],
)
def test_the_tag_a_leaf_earns(positives: int, tag: str) -> None:
    """0 unmeasured, 1 to 2 anecdotal, 3 and over measured."""

    assert tag_of(positives) == tag


def test_ap_comb_weights_the_overall_at_seventy_and_the_leaves_at_thirty_or_is_the_overall_alone() -> (
    None
):
    """With no measured leaf AP_comb is AP_overall; with no positive it is None."""

    assert ap_comb_of(0.8, 0.5) == pytest.approx(0.70 * 0.8 + 0.30 * 0.5)
    assert ap_comb_of(0.8, None) == pytest.approx(0.8)
    assert ap_comb_of(None, 0.5) is None


def test_ap_leaves_weights_each_measured_leaf_by_its_positives_by_hand() -> None:
    """Two leaves pinned by hand: too_long with 2 positives at AP 1, said_twice with 1 positive at AP 1/2, weighted (2 * 1 + 1 * 1/2) / 3; a leaf the reading lacks is refused by name."""

    reading = synthetic(1, units=8)
    reading.truth["too_long"][:] = [
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    reading.truth["said_twice"][:] = [
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    reading.probability["too_long"][:] = [0.9, 0.1, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1]
    reading.probability["said_twice"][:] = [0.7, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    short = Reading(
        view=FIND,
        sessions=reading.sessions,
        uuids=reading.uuids,
        truth={k: v for k, v in reading.truth.items() if k != "restated_rule"},
        probability=reading.probability,
        answered=reading.answered,
        prompts_sha256=reading.prompts_sha256,
    )

    assert ap_leaves_of(reading, ["too_long", "said_twice"]) == pytest.approx(
        (2 * 1.0 + 1 * 0.5) / 3
    )
    assert ap_leaves_of(reading, ["many_questions"]) is None
    with pytest.raises(ValueError, match="no reading of the leaf restated_rule"):
        ap_leaves_of(short, ["restated_rule"])


def test_the_mean_over_figures_is_undefined_when_one_is() -> None:
    """The section's AP_comb is the mean over its views' figures, one figure its own, None when a figure is None."""

    assert mean_of([0.6, 0.8]) == pytest.approx(0.7)
    assert mean_of([0.6]) == pytest.approx(0.6)
    assert mean_of([0.6, None]) is None


def test_the_length_excess_is_the_share_over_round_zero_and_never_a_cap() -> None:
    """Under or at Round 0's characters the excess is 0; over it the share, with no limit."""

    assert len_excess_of(900, 1000) == 0.0
    assert len_excess_of(1000, 1000) == 0.0
    assert len_excess_of(1500, 1000) == pytest.approx(0.5)
    assert len_excess_of(3000, 1000) == pytest.approx(2.0)


def test_the_kl_over_negatives_matches_a_hand_computed_table() -> None:
    """Six negatives with (new, incumbent) at (0.5, 0.5), (0.9, 0.5), (0.2, 0.8), (1.0, 0.0), (0.3, 0.3) and (0.6, 0.4).

    The mean of 0, 0.9 ln 1.8 + 0.1 ln 0.2, 0.2 ln 0.25 + 0.8 ln 4, 0.98 ln 99 after clipping to
    [0.01, 0.99], 0, and 0.2 ln 1.5; the positives' probabilities count for nothing, and the
    direction matters.
    """

    incumbent = synthetic(1, units=8)
    new = synthetic(1, units=8)
    negatives = np.flatnonzero(~incumbent.truth[OVERALL])
    pairs = [(0.5, 0.5), (0.9, 0.5), (0.2, 0.8), (1.0, 0.0), (0.3, 0.3), (0.6, 0.4)]
    for index, (p, q) in zip(negatives, pairs, strict=True):
        new.probability[OVERALL][index] = p
        incumbent.probability[OVERALL][index] = q
    new.probability[OVERALL][incumbent.truth[OVERALL]] = 1.0
    incumbent.probability[OVERALL][incumbent.truth[OVERALL]] = 0.0

    expected = (
        0.0
        + (0.9 * math.log(1.8) + 0.1 * math.log(0.2))
        + (0.2 * math.log(0.25) + 0.8 * math.log(4))
        + 0.98 * math.log(99)
        + 0.0
        + 0.2 * math.log(1.5)
    ) / 6

    assert kl_of(new, incumbent) == pytest.approx(expected)
    assert kl_of(new, incumbent) != pytest.approx(kl_of(incumbent, new))
    assert kl_of(incumbent, incumbent) == 0.0


def test_a_stratum_with_no_negative_is_refused_rather_than_scored_zero() -> None:
    """The mean over no negative is undefined; scoring it 0 would hand the other stratum half the weight."""

    reading = synthetic(1)
    reading.truth[OVERALL][:] = True

    with pytest.raises(ValueError, match="find: the split has no negative"):
        kl_of(reading, reading)


def test_the_kl_penalty_is_stratified_half_and_half() -> None:
    """KL_neg is 0.5 random plus 0.5 keyword, each stratum's the find call's figure; the by-view figure is the hand table's mean."""

    incumbent = {FIND: synthetic(1)}
    moved = {FIND: synthetic(1)}
    negatives = ~incumbent[FIND].truth[OVERALL]
    moved[FIND].probability[OVERALL][negatives] = 0.9
    incumbent[FIND].probability[OVERALL][negatives] = 0.5

    penalty = kl_penalty(
        FIND,
        {"random": moved, "keyword": incumbent},
        {"random": incumbent, "keyword": incumbent},
    )

    figure = 0.9 * math.log(1.8) + 0.1 * math.log(0.2)
    assert penalty.by_view[FIND]["random"] == pytest.approx(figure)
    assert penalty.by_view[FIND]["keyword"] == 0.0
    assert penalty.by_stratum["random"] == pytest.approx(figure)
    assert penalty.by_stratum["keyword"] == 0.0
    assert penalty.value == pytest.approx(0.5 * figure + 0.5 * 0.0)


def test_a_missing_stratum_or_call_is_refused_by_name() -> None:
    """A candidate short of Tune_keyword, or of its find call on a stratum, is named, never a raw lookup error."""

    reading = {FIND: synthetic(1)}

    with pytest.raises(ValueError, match="the candidate: no Tune_keyword readings"):
        kl_penalty(FIND, {"random": reading}, {"random": reading, "keyword": reading})

    with pytest.raises(
        ValueError, match="the incumbent: no find reading on Tune_random"
    ):
        kl_penalty(
            FIND,
            {"random": reading, "keyword": reading},
            {"random": {}, "keyword": reading},
        )

    with pytest.raises(ValueError, match="find: no run count of find"):
        section_score(FIND, reading, {}, [], "ab" * 32, 1, 1)


def test_tune_score_and_val_score_follow_the_locked_formulas_with_their_constants_stated() -> (
    None
):
    """Tune_score = 0.5 AP_comb(random) + 0.5 AP_comb(keyword) - 0.02 len_excess - 0.02 KL_neg; Val_score = AP_comb(Val) - 0.02 len_excess; a missing stratum is refused by name."""

    random = synthetic(1)
    keyword = synthetic(2, units=40)
    measured = measured_leaves_of(random.truth, LEAVES)
    scores: dict[Stratum, SectionScore] = {
        "random": section_score(
            FIND, {FIND: random}, {FIND: 1}, measured, "ab" * 32, 1200, 1000
        ),
        "keyword": section_score(
            FIND, {FIND: keyword}, {FIND: 1}, measured, "cd" * 32, 1200, 1000
        ),
    }
    penalty = KlPenalty(
        by_view={FIND: {"random": 0.25, "keyword": 0.25}},
        by_stratum={"random": 0.25, "keyword": 0.25},
        value=0.25,
    )

    tune = tune_score(FIND, scores, penalty)
    val = val_score(FIND, scores["random"])
    random_ap_comb = scores["random"].ap_comb
    keyword_ap_comb = scores["keyword"].ap_comb
    assert random_ap_comb is not None
    assert keyword_ap_comb is not None

    assert scores["random"].len_excess == pytest.approx(0.2)
    assert tune.score == pytest.approx(
        0.5 * random_ap_comb + 0.5 * keyword_ap_comb - 0.02 * 0.2 - 0.02 * 0.25
    )
    assert val.score == pytest.approx(random_ap_comb - 0.02 * 0.2)
    with pytest.raises(ValueError, match="find: no Tune_keyword score"):
        tune_score(FIND, {"random": scores["random"]}, penalty)


def test_a_section_score_carries_every_leaf_row_with_its_tag_and_threshold_rates() -> (
    None
):
    """Every leaf of the vocabulary is reported with (n_l, tag, AP_l, P@0.5, R@0.5), the unmeasured ones included, and the overall's Brier score beside them."""

    reading = synthetic(1)
    reading.probability["many_questions"][:] = 0.0

    score = section_score(
        FIND, {FIND: reading}, {FIND: 1}, ["too_long"], "ab" * 32, 1000, 1000
    )
    rows = {row.leaf: row for row in score.views[0].leaves}
    view = score.views[0]
    too_long = rows["too_long"]

    assert len(rows) == 10
    assert rows["too_long"].tag == "measured"
    assert rows["point_last"].positives == 2
    assert rows["point_last"].tag == "anecdotal"
    assert rows["many_questions"].tag == "unmeasured"
    assert rows["many_questions"].average_precision is None
    assert rows["many_questions"].precision is None
    assert rows["many_questions"].recall is None
    assert rows["too_long"].threshold == 0.5
    assert view.brier is not None
    assert 0 <= view.brier <= 1
    assert view.ap_overall is not None
    assert too_long.average_precision is not None
    assert score.ap_comb == pytest.approx(
        0.70 * view.ap_overall + 0.30 * too_long.average_precision
    )


def test_tune_score_refuses_a_stratum_with_no_positive() -> None:
    """A Tune stratum with no positive has no AP_comb and no score."""

    empty = synthetic(1)
    empty.truth[OVERALL][:] = False
    for leaf in empty.questions[1:]:
        empty.truth[leaf][:] = False
    score = section_score(FIND, {FIND: empty}, {FIND: 1}, [], "ab" * 32, 1000, 1000)

    assert score.ap_comb is None
    with pytest.raises(ValueError, match="Tune_random has no positive"):
        tune_score(FIND, {"random": score, "keyword": score}, no_kl(FIND))


def test_a_replicate_with_no_measured_leaf_positive_falls_back_to_ap_overall() -> None:
    """Inside a replicate the frozen leaves with n_l(b) >= 1 count, weighted by n_l(b).

    A weight vector that drops every positive of the measured leaf in_pieces, 4 of the 12 overall
    positives, keeps the other 8, so AP_comb(b) is a defined AP_overall(b).
    """

    reading = synthetic(1)
    reading.probability["too_long"][:2] = [1.0, 0.0]
    weight = np.zeros(reading.units)
    weight[0] = 1
    weight[1] = 1
    no_leaf = np.ones(reading.units)
    no_leaf[reading.truth["in_pieces"]] = 0

    assert ap_leaves_of(
        reading, ["too_long", "many_questions"], weight
    ) == pytest.approx(1.0)
    assert ap_leaves_of(reading, ["many_questions"], weight) is None
    assert float((no_leaf * reading.truth[OVERALL]).sum()) == 8
    fallback = section_ap_under({FIND: reading}, ["in_pieces"], no_leaf)
    assert fallback is not None
    assert fallback == pytest.approx(
        average_precision(reading.truth[OVERALL], reading.probability[OVERALL], no_leaf)
    )

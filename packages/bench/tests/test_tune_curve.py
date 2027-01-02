"""The curve: round 0 from Round 0's own scores, a point per played round, Val empty where the pick never advanced, the Sealed column filled by the replay, and the table."""

from pathlib import Path

import pytest
from helpers.tune import (
    INCUMBENT_SCORE,
    KL_STUB,
    STEP,
    log_of,
    loop_stub,
    round0_stub,
    truths_of,
)

from thirdviewbench.data.tune.constants import FIND, LAMBDA_KL
from thirdviewbench.data.tune.report.curve import points_of, table_of, with_sealed

TRUTH = truths_of(48)


def test_points_follow_the_log_and_the_table_prints_them(tmp_path: Path) -> None:
    """Each row carries the round, Tune, Val and outcome, no version, a stored word; a lost pick has no Val; the Sealed column stays empty until filled."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    round0 = round0_stub()
    rounds = log_of(tmp_path, ["accepted", "lost", "rejected"], loop, round0)

    points = points_of(round0, rounds=rounds)
    filled = with_sealed(points, {(0, FIND): 0.5, (1, FIND): 0.7})
    table = table_of(filled)

    by_key = {(point.round, point.section): point for point in points}
    assert len(points) == 4
    assert by_key[(0, FIND)].outcome == "baseline"
    assert by_key[(0, FIND)].tune_score == round0.tune[FIND].score
    assert by_key[(1, FIND)].val_score == pytest.approx(INCUMBENT_SCORE + STEP)
    assert by_key[(1, FIND)].outcome == "accepted"
    assert by_key[(2, FIND)].val_score is None
    assert by_key[(2, FIND)].outcome == "rejected"
    assert by_key[(2, FIND)].tune_score == pytest.approx(0.5 + LAMBDA_KL * KL_STUB)
    assert by_key[(3, FIND)].val_score == pytest.approx(INCUMBENT_SCORE + STEP - STEP)
    assert by_key[(3, FIND)].outcome == "rejected"
    assert {point.sealed_ap_comb for point in filled} == {0.5, 0.7, None}
    assert table.startswith("find\n")
    assert "  accepted" in table
    assert table.count("\n") == 6


def test_every_played_round_adds_a_point_after_round_zero(tmp_path: Path) -> None:
    """Three losses freeze the section after three rounds; the curve holds round 0 and the three played rounds, each with the baseline's version as the incumbent never moved."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    rounds = log_of(tmp_path, ["lost", "lost", "lost"], loop)

    points = points_of(round0_stub(), rounds=rounds)

    assert [point.round for point in points] == [0, 1, 2, 3]
    assert [point.outcome for point in points] == [
        "baseline",
        "rejected",
        "rejected",
        "rejected",
    ]

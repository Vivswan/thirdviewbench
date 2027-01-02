"""The gate's self-test.

On a synthetic baseline the same control is rejected, the inverted control is rejected and the
lifted control is accepted, a positive trailing a negative included; a baseline already at the
ceiling cannot pass the lifted control, and says so rather than passing vacuously.
"""

import numpy as np
from helpers.tune import loop_stub, round0_stub, synthetic

from thirdviewbench.data.tune.constants import FIND, OVERALL
from thirdviewbench.data.tune.prepare.selftest import selftest_of, text_of


def test_the_three_controls_come_out_as_they_must() -> None:
    """Same rejected, inverted rejected, lifted accepted, under the loop's seed and resamples."""

    find = synthetic(1)
    loop = loop_stub(find.truth, resamples=200)

    test = selftest_of(FIND, loop, round0_stub(), {FIND: find}, 0.3)

    assert test.passes
    assert test.loop == loop.id
    assert test.section == FIND
    assert {name: result.verdict for name, result in test.controls.items()} == {
        "same": "rejected",
        "inverted": "rejected",
        "lifted": "accepted",
    }
    assert test.controls["same"].delta == 0.0
    assert test.controls["inverted"].delta < 0
    assert test.controls["lifted"].delta > 0
    assert "self-test passes" in text_of(test)


def test_a_positive_trailing_a_high_negative_is_still_lifted_over_it() -> None:
    """Antigravity's case: a positive at 0.1 under a negative at 0.9 would stay under it with a 0.05 additive lift; the control sets every positive above the highest negative, so the lifted control accepts while the other two still reject."""

    find = synthetic(1)
    positive = find.truth[OVERALL]
    find.probability[OVERALL][np.flatnonzero(positive)[0]] = 0.1
    find.probability[OVERALL][np.flatnonzero(~positive)[0]] = 0.9
    loop = loop_stub(find.truth, resamples=100)

    test = selftest_of(FIND, loop, round0_stub(), {FIND: find}, 0.05)

    assert test.controls["lifted"].verdict == "accepted"
    assert test.passes


def test_a_baseline_at_the_ceiling_reports_the_lifted_control_failing() -> None:
    """With AP_overall already 1, no lift clears the floor; the self-test fails on that control and says so."""

    find = synthetic(1)
    find.probability[OVERALL][:] = find.truth[OVERALL].astype(float)
    for leaf in find.questions[1:]:
        find.probability[leaf][:] = find.truth[leaf].astype(float)
    loop = loop_stub(find.truth, resamples=100)

    test = selftest_of(FIND, loop, round0_stub(), {FIND: find}, 0.3)

    assert not test.passes
    assert test.controls["lifted"].verdict == "rejected"
    assert test.controls["lifted"].delta == 0.0
    assert test.controls["same"].passes and test.controls["inverted"].passes
    assert "lifted: expected accepted, got rejected" in text_of(test)

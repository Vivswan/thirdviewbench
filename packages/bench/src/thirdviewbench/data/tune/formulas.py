"""The locked arithmetic every record is held to, in one place.

AP_comb from the find call's figures and from its leaf rows, the find section's mean over its one
call, the length excess, Tune_score and Val_score, the gate's floor and word. The records'
validators, the scoring and the log all compute through these, so a figure that disagrees with
its parts is refused wherever it is read.
"""

from collections.abc import Sequence

from thirdviewbench.data.tune.constants import (
    DELTA_FLOOR,
    LAMBDA_KL,
    LAMBDA_LEN,
    LEAVES_WEIGHT,
    OVERALL_WEIGHT,
    TUNE_WEIGHT,
    Verdict,
)
from thirdviewbench.data.tune.util import close


def same_figure(figure: float | None, expected: float | None) -> bool:
    """Whether a stored figure is the expected one: both undefined, or both defined and equal within the tolerance."""

    if figure is None or expected is None:
        return figure is None and expected is None

    return close(figure, expected)


def mean_of(figures: Sequence[float | None]) -> float | None:
    """The equal mean of the figures, None when any is undefined or there is none."""

    defined = [figure for figure in figures if figure is not None]
    if not defined or len(defined) != len(figures):
        return None

    return sum(defined) / len(defined)


def ap_comb_of(ap_overall: float | None, ap_leaves: float | None) -> float | None:
    """AP_comb: the overall's weight times AP_overall plus the leaves' weight times AP_leaves, AP_overall alone when no leaf is measured, None when the split has no positive."""

    if ap_overall is None:
        return None

    if ap_leaves is None:
        return ap_overall

    return OVERALL_WEIGHT * ap_overall + LEAVES_WEIGHT * ap_leaves


def leaves_ap_of(
    rows: Sequence[tuple[str, int, float | None]], measured: Sequence[str]
) -> float | None:
    """AP_leaves from the leaf rows, each a leaf, its positives and its average precision: the measured leaves' average precision weighted by their positives, over the measured leaves with a positive; None when none has one."""

    by_leaf = {leaf: (positives, precision) for leaf, positives, precision in rows}
    total = 0.0
    weights = 0
    for leaf in measured:
        positives, precision = by_leaf[leaf]
        if positives == 0 or precision is None:
            continue

        total += positives * precision
        weights += positives

    if weights == 0:
        return None

    return total / weights


def len_excess_of(chars: int, chars_round0: int) -> float:
    """The soft length penalty's excess: how far the find section's characters are over Round 0's, as a share, 0 at or under."""

    return max(0.0, chars / chars_round0 - 1)


def tune_formula(
    ap_random: float, ap_keyword: float, len_excess: float, kl: float
) -> float:
    """Tune_score: the equal mean of the strata's AP_comb, less the length penalty and the KL penalty."""

    return (
        TUNE_WEIGHT * ap_random
        + TUNE_WEIGHT * ap_keyword
        - LAMBDA_LEN * len_excess
        - LAMBDA_KL * kl
    )


def val_formula(ap_comb: float, len_excess: float) -> float:
    """Val_score: AP_comb on Val less the length penalty."""

    return ap_comb - LAMBDA_LEN * len_excess


def delta_floor_of(section_run_spread: float) -> float:
    """The floor a Val_score delta clears: the larger of DELTA_FLOOR and section_run_spread."""

    return max(DELTA_FLOOR, section_run_spread)


def word_of(clears_delta: bool, clears_bootstrap: bool) -> Verdict:
    """The verdict the two checks give: accepted when the delta clears and the bootstrap clears."""

    if clears_delta and clears_bootstrap:
        return "accepted"

    return "rejected"

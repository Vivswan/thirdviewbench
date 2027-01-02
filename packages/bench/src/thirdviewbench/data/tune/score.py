"""The objective.

The find call's AP_comb over the overall and the frozen measured leaves, the find section's mean
over its one call, the soft length penalty anchored to Round 0, the trust-region KL penalty on
Tune negatives, and Tune_score and Val_score from them, every formula the one in formulas.py that
the records hold themselves to.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from thirdviewbench.contracts.questions import Name
from thirdviewbench.contracts.tune.score import (
    KlPenalty,
    LeafRow,
    SectionScore,
    TuneScore,
    ValScore,
    ViewScore,
)
from thirdviewbench.data.tune.ap import (
    average_precision,
    bernoulli_kl,
    brier,
    precision_recall_at,
)
from thirdviewbench.data.tune.constants import (
    CLIP_HIGH,
    CLIP_LOW,
    MEASURED_POSITIVES,
    OVERALL,
    REPORT_THRESHOLD,
    STRATA,
    VIEWS_OF,
    Section,
    Stratum,
    Tag,
    View,
)
from thirdviewbench.data.tune.formulas import (
    ap_comb_of,
    len_excess_of,
    mean_of,
    tune_formula,
    val_formula,
)
from thirdviewbench.data.tune.reading import Reading, comparable


def tag_of(positives: int) -> Tag:
    """The tag a leaf's positives earn: unmeasured at none, anecdotal below the floor, measured at it and over."""

    if positives == 0:
        return "unmeasured"

    if positives < MEASURED_POSITIVES:
        return "anecdotal"

    return "measured"


def measured_leaves_of(
    truth: Mapping[str, np.ndarray], leaves: Sequence[str]
) -> list[str]:
    """The vocabulary's `leaves` with positives at or over the floor in the split, in the vocabulary's order: the list the loop freezes per split."""

    return [leaf for leaf in leaves if int(truth[leaf].sum()) >= MEASURED_POSITIVES]


def require_leaves(reading: Reading, measured: Sequence[str]) -> None:
    """Refuse a measured leaf the reading does not carry.

    Raises:
        ValueError: a leaf is outside the reading's questions.
    """

    unknown = [leaf for leaf in measured if leaf not in reading.truth]
    if unknown:
        raise ValueError(f"{reading.view}: no reading of the leaf {', '.join(unknown)}")


def weighted_positives(
    reading: Reading, question: str, weight: np.ndarray | None
) -> float:
    """The question's positives in the reading, each counted by its weight."""

    if weight is None:
        return float(reading.positives(question))

    return float((weight * reading.truth[question]).sum())


def ap_leaves_of(
    reading: Reading, measured: Sequence[str], weight: np.ndarray | None = None
) -> float | None:
    """AP_leaves: the measured leaves' average precision weighted by their positives, over the leaves with a positive under the weight; None when none has one.

    Raises:
        ValueError: a measured leaf is outside the reading.
    """

    require_leaves(reading, measured)
    total = 0.0
    weights = 0.0
    for leaf in measured:
        positives = weighted_positives(reading, leaf, weight)
        if positives == 0:
            continue

        precision = average_precision(
            reading.truth[leaf], reading.probability[leaf], weight
        )
        if precision is None:
            raise ValueError("a measured leaf with a positive has no average precision")

        total += positives * precision
        weights += positives

    if weights == 0:
        return None

    return total / weights


def view_ap(
    reading: Reading, measured: Sequence[str], weight: np.ndarray | None = None
) -> tuple[float | None, float | None, float | None]:
    """The find call's AP_overall, AP_leaves and AP_comb under the weight."""

    ap_overall = average_precision(
        reading.truth[OVERALL], reading.probability[OVERALL], weight
    )
    ap_leaves = ap_leaves_of(reading, measured, weight)

    return ap_overall, ap_leaves, ap_comb_of(ap_overall, ap_leaves)


def section_ap_under(
    readings: Mapping[View, Reading],
    measured: Sequence[str],
    weight: np.ndarray | None,
) -> float | None:
    """The find section's AP_comb from its call's reading under the weight: what a bootstrap replicate reads."""

    return mean_of(
        [view_ap(reading, measured, weight)[2] for reading in readings.values()]
    )


def leaf_rows(reading: Reading, threshold: float = REPORT_THRESHOLD) -> list[LeafRow]:
    """Every leaf of the reading: its positives, tag, average precision, and precision and recall at the threshold."""

    rows = []
    questions: tuple[Name, ...] = reading.questions
    for leaf in questions[1:]:
        positives = reading.positives(leaf)
        precision, recall = precision_recall_at(
            reading.truth[leaf], reading.probability[leaf], threshold
        )
        rows.append(
            LeafRow(
                view=reading.view,
                leaf=leaf,
                positives=positives,
                tag=tag_of(positives),
                average_precision=average_precision(
                    reading.truth[leaf], reading.probability[leaf]
                ),
                precision=precision,
                recall=recall,
                threshold=threshold,
            )
        )

    return rows


def view_score(reading: Reading, measured: Sequence[str], runs: int) -> ViewScore:
    """The find call's score on a split: its three figures, the overall's Brier score, and every leaf's row."""

    ap_overall, ap_leaves, ap_comb = view_ap(reading, measured)

    return ViewScore(
        view=reading.view,
        runs=runs,
        ap_overall=ap_overall,
        measured_leaves=list(measured),
        ap_leaves=ap_leaves,
        ap_comb=ap_comb,
        brier=brier(reading.truth[OVERALL], reading.probability[OVERALL]),
        leaves=leaf_rows(reading),
    )


def require_views(
    section: Section, readings: Mapping[View, object], runs: Mapping[View, object]
) -> None:
    """Refuse a section short of its call's reading or its run count.

    Raises:
        ValueError: the find call is missing from either table.
    """

    missing = [view for view in VIEWS_OF[section] if view not in readings]
    if missing:
        raise ValueError(f"{section}: no reading of {', '.join(missing)}")

    missing = [view for view in VIEWS_OF[section] if view not in runs]
    if missing:
        raise ValueError(f"{section}: no run count of {', '.join(missing)}")


def section_score(
    section: Section,
    readings: Mapping[View, Reading],
    runs: Mapping[View, int],
    measured: Sequence[str],
    units_sha256: str,
    chars: int,
    chars_round0: int,
) -> SectionScore:
    """The find section's score on a split: the find call's score, the find section's AP_comb, and the length penalty's parts.

    Args:
        section: the find section.
        readings: under the find call, its reading on the split.
        runs: under the find call, how many runs the reading is the mean of.
        measured: the split's frozen measured leaves of the find section.
        units_sha256: the split's units file, by its sha256.
        chars: the characters of the find section's question texts.
        chars_round0: the baseline's characters of the find section.

    Raises:
        ValueError: the find call has no reading or no run count.
    """

    require_views(section, readings, runs)
    views = [
        view_score(readings[view], measured, runs[view]) for view in VIEWS_OF[section]
    ]
    first = readings[VIEWS_OF[section][0]]

    return SectionScore(
        section=section,
        units=first.units,
        units_sha256=units_sha256,
        positives=first.positives(OVERALL),
        views=views,
        ap_comb=mean_of([view.ap_comb for view in views]),
        chars=chars,
        chars_round0=chars_round0,
        len_excess=len_excess_of(chars, chars_round0),
    )


def kl_of(new: Reading, incumbent: Reading) -> float:
    """The mean over the split's negatives of the Bernoulli KL of the new overall from the incumbent's, both clipped.

    Raises:
        ValueError: the readings are over different units or asked under different prompts files, or the split has no negative, over which the mean is undefined.
    """

    comparable([new, incumbent], "kl")
    negatives = new.negatives()
    if not negatives.any():
        raise ValueError(
            f"{new.view}: the split has no negative, so KL_neg is undefined on it"
        )

    divergence = bernoulli_kl(
        new.probability[OVERALL][negatives],
        incumbent.probability[OVERALL][negatives],
        CLIP_LOW,
        CLIP_HIGH,
    )

    return float(divergence.mean())


def require_strata(
    section: Section, readings: Mapping[Stratum, Mapping[View, Reading]], whose: str
) -> None:
    """Refuse readings short of a stratum or of the find call.

    Raises:
        ValueError: a stratum or the find call is missing, named with whose readings they are.
    """

    missing = [stratum for stratum in STRATA if stratum not in readings]
    if missing:
        raise ValueError(f"{whose}: no Tune_{', Tune_'.join(missing)} readings")

    for stratum in STRATA:
        views = [view for view in VIEWS_OF[section] if view not in readings[stratum]]
        if views:
            raise ValueError(
                f"{whose}: no {', '.join(views)} reading on Tune_{stratum}"
            )


def kl_penalty(
    section: Section,
    new: Mapping[Stratum, Mapping[View, Reading]],
    incumbent: Mapping[Stratum, Mapping[View, Reading]],
) -> KlPenalty:
    """KL_neg of a candidate on Tune: the find call's KL on each stratum, the find section's mean over its one call there, then the equal mean over the two strata.

    Raises:
        ValueError: a stratum or the find call is missing on either side, or a stratum has no negative.
    """

    require_strata(section, new, "the candidate")
    require_strata(section, incumbent, "the incumbent")
    by_view = {
        view: {
            stratum: kl_of(new[stratum][view], incumbent[stratum][view])
            for stratum in STRATA
        }
        for view in VIEWS_OF[section]
    }
    by_stratum = {
        stratum: float(np.mean([by_view[view][stratum] for view in VIEWS_OF[section]]))
        for stratum in STRATA
    }

    return KlPenalty(
        by_view=by_view,
        by_stratum=by_stratum,
        value=float(np.mean([by_stratum[stratum] for stratum in STRATA])),
    )


def no_kl(section: Section) -> KlPenalty:
    """The incumbent's own KL penalty: 0 throughout."""

    return KlPenalty(
        by_view={view: dict.fromkeys(STRATA, 0.0) for view in VIEWS_OF[section]},
        by_stratum=dict.fromkeys(STRATA, 0.0),
        value=0.0,
    )


def tune_score(
    section: Section, strata: Mapping[Stratum, SectionScore], kl: KlPenalty
) -> TuneScore:
    """Tune_score: the equal mean of the strata's AP_comb, less the length penalty and the KL penalty.

    Raises:
        ValueError: a stratum is missing or has no positive, so no AP_comb, or the strata disagree on the length excess.
    """

    missing = [stratum for stratum in STRATA if stratum not in strata]
    if missing:
        raise ValueError(f"{section}: no Tune_{', Tune_'.join(missing)} score")

    excesses = {strata[stratum].len_excess for stratum in STRATA}
    if len(excesses) != 1:
        raise ValueError(f"{section}: the Tune strata carry different length excesses")

    figures: list[float] = []
    for stratum in STRATA:
        ap_comb = strata[stratum].ap_comb
        if ap_comb is None:
            raise ValueError(
                f"{section}: Tune_{stratum} has no positive, so no AP_comb"
            )

        figures.append(ap_comb)

    score = tune_formula(figures[0], figures[1], excesses.pop(), kl.value)

    return TuneScore(section=section, strata=dict(strata), kl=kl, score=score)


def val_score(section: Section, val: SectionScore) -> ValScore:
    """Val_score: AP_comb on Val less the length penalty.

    Raises:
        ValueError: Val has no positive, so no AP_comb.
    """

    if val.ap_comb is None:
        raise ValueError(f"{section}: Val has no positive, so no AP_comb")

    return ValScore(
        section=section, val=val, score=val_formula(val.ap_comb, val.len_excess)
    )

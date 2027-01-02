"""The Val gate of the find section, pure arithmetic over Val scores and readings, and the Tune selection before it.

A candidate advances to Val only when its Tune_score strictly beats the incumbent's, and is
accepted only when its Val_score clears the incumbent's by more than the noise and the paired
bootstrap of the Val_score delta backs it. Every threshold goes through the one comparison
helper.
"""

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from thirdviewbench.contracts.refusal import file_place
from thirdviewbench.contracts.tune.gate import (
    Bootstrap,
    GateReading,
    GateVerdict,
    Selection,
    TuneEntry,
)
from thirdviewbench.contracts.tune.loop import Round0
from thirdviewbench.contracts.tune.score import ValScore
from thirdviewbench.data.tune.bootstrap import paired_bootstrap
from thirdviewbench.data.tune.constants import (
    ACCEPT_PROBABILITY,
    LAMBDA_LEN,
    OVERALL,
    VIEWS_OF,
    Section,
    View,
)
from thirdviewbench.data.tune.formulas import delta_floor_of, word_of
from thirdviewbench.data.tune.reading import Reading, comparable
from thirdviewbench.data.tune.score import section_ap_under
from thirdviewbench.data.tune.util import above, at_least, cell, now, yes_no


def delta_under(
    candidate: Mapping[View, Reading],
    incumbent: Mapping[View, Reading],
    measured: Sequence[str],
    penalty_gap: float,
) -> Callable[[np.ndarray], float | None]:
    """The replicate's Val_score delta, candidate less incumbent, as a function of the unit weights: the AP_comb delta under the weights, less the gap between the two length penalties, which is the same in every replicate and never cancels.

    Args:
        candidate: under the find call, the candidate's reading.
        incumbent: under the find call, the incumbent's reading.
        measured: the frozen measured leaves.
        penalty_gap: LAMBDA_LEN times the candidate's length excess less the incumbent's.

    Raises:
        ValueError: a view's two readings are over different units or asked under different prompts files.
    """

    for view in candidate:
        comparable([candidate[view], incumbent[view]], f"delta {view}")

    def delta_of(weight: np.ndarray) -> float | None:
        new = section_ap_under(candidate, measured, weight)
        old = section_ap_under(incumbent, measured, weight)
        if new is None or old is None:
            return None

        return new - old - penalty_gap

    return delta_of


def bootstrap_of(
    candidate: Mapping[View, Reading],
    incumbent: Mapping[View, Reading],
    measured: Sequence[str],
    scores: Mapping[str, ValScore],
    resamples: int,
    seed: int,
) -> Bootstrap:
    """The paired bootstrap of the Val_score delta over the split's sessions."""

    first = next(iter(candidate.values()))
    gap = LAMBDA_LEN * (
        scores["candidate"].val.len_excess - scores["incumbent"].val.len_excess
    )

    return paired_bootstrap(
        first.sessions,
        first.truth[OVERALL],
        delta_under(candidate, incumbent, measured, gap),
        resamples,
        seed,
    )


def gate_of(
    section: Section,
    round0: Round0,
    measured: Sequence[str],
    scores: Mapping[str, ValScore],
    candidate: Mapping[View, Reading],
    incumbent: Mapping[View, Reading],
    resamples: int,
    seed: int,
) -> GateReading:
    """The gate's reading of one candidate against the incumbent on Val, every number written.

    Args:
        section: the find section.
        round0: Round 0's record, for the spreads.
        measured: Val's frozen measured leaves of the find section.
        scores: the candidate's, the incumbent's and the baseline's Val scores, by those names.
        candidate: under the find call, the candidate's Val reading.
        incumbent: under the find call, the incumbent's Val reading.
        resamples: the loop's bootstrap resamples.
        seed: the loop's bootstrap seed.

    Raises:
        ValueError: the readings are over different units or asked under different prompts files.
    """

    for view in VIEWS_OF[section]:
        comparable([candidate[view], incumbent[view]], f"gate {view}")

    delta = scores["candidate"].score - scores["incumbent"].score
    spread = round0.sections[section].spread
    floor = delta_floor_of(spread)
    bootstrap = bootstrap_of(candidate, incumbent, measured, scores, resamples, seed)

    return GateReading(
        candidate_val=scores["candidate"],
        incumbent_val=scores["incumbent"],
        baseline_val=scores["baseline"],
        delta=delta,
        section_run_spread=spread,
        delta_floor=floor,
        clears_delta=above(delta, floor),
        bootstrap=bootstrap,
        accept_probability=ACCEPT_PROBABILITY,
        clears_bootstrap=at_least(bootstrap.probability_positive, ACCEPT_PROBABILITY),
        verdict=word_of(
            above(delta, floor),
            at_least(bootstrap.probability_positive, ACCEPT_PROBABILITY),
        ),
    )


def gate_reasons(reading: GateReading) -> list[str]:
    """Why the gate said no, read off the reading's own clears and figures: the delta against its floor, the bootstrap against its bar; none for a yes."""

    reasons = []
    if not reading.clears_delta:
        reasons.append(
            f"delta {reading.delta:+.4f} does not clear the floor {cell(reading.delta_floor)}"
        )

    if not reading.clears_bootstrap:
        reasons.append(
            f"P(delta > 0) {cell(reading.bootstrap.probability_positive)} is under "
            f"{reading.accept_probability}"
        )

    return reasons


def selection_of(
    loop: str,
    number: int,
    section: Section,
    incumbent: TuneEntry,
    candidates: Sequence[TuneEntry],
) -> Selection:
    """The Tune selection: the candidate with the highest Tune_score, the first listed on a tie, named by its file, advancing to Val only when it strictly beats the incumbent's.

    Raises:
        ValueError: no candidate, or one file listed twice.
    """

    if not candidates:
        raise ValueError(f"{section}: no candidate to select among")

    shas = [entry.candidate.sha256 for entry in candidates]
    if len(set(shas)) != len(shas):
        raise ValueError(f"{section}: a candidate file is listed twice")

    picked = max(candidates, key=lambda entry: entry.tune.score)
    advances = above(picked.tune.score, incumbent.tune.score)

    return Selection(
        loop=loop,
        round=number,
        written_at=now(),
        section=section,
        incumbent=incumbent,
        candidates=list(candidates),
        picked=picked.candidate,
        advances=advances,
    )


def selection_words(selection: Selection) -> str:
    """What the selection says, read off its pick and its advance: the picked file by its name and its Tune_score against the incumbent's, and whether the round goes to Val."""

    picked = max(selection.candidates, key=lambda entry: entry.tune.score)
    scores = (
        f"scores {cell(picked.tune.score)} on Tune, "
        f"{'over' if selection.advances else 'not over'} the incumbent's "
        f"{cell(selection.incumbent.tune.score)}"
    )
    if selection.advances:
        return f"{file_place(selection.picked.path)} {scores}"

    return (
        f"the best candidate {file_place(selection.picked.path)} {scores}; the round is "
        "rejected with no Val call"
    )


def text_of(verdict: GateVerdict) -> str:
    """The verdict as text: the scores, the delta against its floor, the bootstrap, the reasons, the verdict last."""

    reading = verdict.reading
    bootstrap = reading.bootstrap
    lines = [
        (
            f"round {verdict.round} {verdict.section}: "
            f"{file_place(verdict.candidate.path)} against "
            f"{file_place(verdict.incumbent.path)} on Val, "
            f"{reading.candidate_val.val.units} units, "
            f"{reading.candidate_val.val.positives} positives"
        ),
        (
            f"Val_score candidate {cell(reading.candidate_val.score)}, incumbent "
            f"{cell(reading.incumbent_val.score)}, baseline {cell(reading.baseline_val.score)}"
        ),
        (
            f"delta {reading.delta:+.4f}, floor {cell(reading.delta_floor)} "
            f"(section_run_spread {cell(reading.section_run_spread)}), clears "
            f"{yes_no(reading.clears_delta)}"
        ),
        (
            f"bootstrap P(delta > 0) {cell(bootstrap.probability_positive)} over "
            f"{bootstrap.resamples} resamples of {bootstrap.sessions} sessions, "
            f"{bootstrap.retaken} taken again, mean {bootstrap.mean_delta:+.4f} "
            f"[{bootstrap.low:+.4f}, {bootstrap.high:+.4f}], clears "
            f"{yes_no(reading.clears_bootstrap)}"
        ),
    ]
    lines.extend(f"failed: {reason}" for reason in gate_reasons(reading))
    lines.append(f"verdict: {reading.verdict}")

    return "\n".join(lines) + "\n"

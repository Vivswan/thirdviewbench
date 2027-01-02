"""The gate's self-test at Round 0 on the baseline's own Val records, three controls.

The incumbent against itself rejects, against its scores inverted rejects, and against a
known-better synthetic candidate, every positive's overall set above the highest negative's,
accepts.
"""

from collections.abc import Mapping

from thirdviewbench.contracts.tune.gate import ControlResult, SelfTest
from thirdviewbench.contracts.tune.loop import Loop, Round0
from thirdviewbench.contracts.tune.words import Control, Verdict
from thirdviewbench.data.tune.constants import VIEWS_OF, Section, View
from thirdviewbench.data.tune.gate import gate_of
from thirdviewbench.data.tune.reading import Reading, inverted, lifted
from thirdviewbench.data.tune.score import section_score, val_score
from thirdviewbench.data.tune.util import cell, now

# What the gate must say of each control.
EXPECTED: dict[Control, Verdict] = {
    "same": "rejected",
    "inverted": "rejected",
    "lifted": "accepted",
}


def controls_of(
    baseline: Mapping[View, Reading], amount: float
) -> dict[Control, dict[View, Reading]]:
    """The three synthetic candidates' readings from the baseline's, keyed by view."""

    return {
        "same": dict(baseline),
        "inverted": {view: inverted(reading) for view, reading in baseline.items()},
        "lifted": {view: lifted(reading, amount) for view, reading in baseline.items()},
    }


def selftest_of(
    section: Section,
    loop: Loop,
    round0: Round0,
    baseline: Mapping[View, Reading],
    amount: float,
) -> SelfTest:
    """The self-test of the find section: each control gated against the baseline as incumbent and baseline alike, under the baseline's own characters, so the length penalty is 0 throughout, and under the loop's seed and resamples.

    Args:
        section: the find section.
        loop: the loop, for the seed, the resamples, the reading runs, the characters and Val's measured leaves.
        round0: Round 0's record, for the spreads.
        baseline: the baseline's Val reading under the policy, keyed by view.
        amount: how far above the highest negative each positive's overall is set in the lifted control.
    """

    measured = loop.splits["val"].measured_leaves[section]
    runs = {view: loop.reading_runs[view] for view in VIEWS_OF[section]}
    chars = loop.chars[section]
    units_sha256 = loop.splits["val"].units_sha256
    baseline_val = val_score(
        section,
        section_score(section, baseline, runs, measured, units_sha256, chars, chars),
    )

    results: dict[Control, ControlResult] = {}
    for control, readings in controls_of(baseline, amount).items():
        candidate_val = val_score(
            section,
            section_score(
                section, readings, runs, measured, units_sha256, chars, chars
            ),
        )
        scores = {
            "candidate": candidate_val,
            "incumbent": baseline_val,
            "baseline": baseline_val,
        }
        reading = gate_of(
            section,
            round0,
            measured,
            scores,
            readings,
            baseline,
            loop.resamples,
            loop.seed,
        )
        results[control] = ControlResult(
            expected=EXPECTED[control],
            verdict=reading.verdict,
            delta=reading.delta,
            probability_positive=reading.bootstrap.probability_positive,
            passes=reading.verdict == EXPECTED[control],
        )

    return SelfTest(
        loop=loop.id,
        written_at=now(),
        section=section,
        amount=amount,
        controls=results,
        passes=all(result.passes for result in results.values()),
    )


def text_of(test: SelfTest) -> str:
    """The self-test as text: one line per control, the result last."""

    lines = [f"{test.section}: self-test, lift {test.amount:g}"]
    lines.extend(
        f"{control}: expected {result.expected}, got {result.verdict}, delta "
        f"{result.delta:+.4f}, P(delta > 0) {cell(result.probability_positive)}, "
        f"{'passes' if result.passes else 'FAILS'}"
        for control, result in test.controls.items()
    )
    lines.append(f"self-test {'passes' if test.passes else 'FAILS'}")

    return "\n".join(lines) + "\n"

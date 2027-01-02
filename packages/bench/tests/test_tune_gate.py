"""The Val gate and the Tune selection.

The bootstrap resamples Val_score deltas with the length penalty in, the incumbent against itself
is rejected, a lifted candidate accepted, a delta of exactly the floor rejected, and a pick named
by its file.
"""

import json
from collections.abc import Mapping

import numpy as np
import pytest
from helpers.tune import (
    LEAVES,
    SHA,
    candidate_file,
    loop_stub,
    reading_stub,
    round0_stub,
    synthetic,
    tune_entry_stub,
    val_score_stub,
)

from thirdviewbench.contracts.tune.gate import GateReading, GateVerdict
from thirdviewbench.contracts.tune.inputs import FileRecord
from thirdviewbench.contracts.tune.loop import Round0
from thirdviewbench.contracts.tune.score import ValScore
from thirdviewbench.data.tune.bootstrap import paired_bootstrap
from thirdviewbench.data.tune.constants import FIND, OVERALL, RESAMPLES, SEED, View
from thirdviewbench.data.tune.formulas import word_of
from thirdviewbench.data.tune.gate import (
    bootstrap_of,
    delta_under,
    gate_of,
    gate_reasons,
    selection_of,
    selection_words,
    text_of,
)
from thirdviewbench.data.tune.reading import Reading, lifted
from thirdviewbench.data.tune.score import measured_leaves_of, section_score, val_score


def val_of(readings: Mapping[View, Reading], chars: int = 1000) -> ValScore:
    """A Val score on the synthetic split under Round 0's characters of 1000."""

    measured = measured_leaves_of(readings[FIND].truth, LEAVES)

    return val_score(
        FIND, section_score(FIND, readings, {FIND: 1}, measured, SHA, chars, 1000)
    )


def gated(
    candidate: Mapping[View, Reading],
    incumbent: Mapping[View, Reading],
    round0: Round0 | None = None,
    chars: int = 1000,
) -> GateReading:
    """The gate's reading of a candidate against an incumbent that is also the baseline."""

    frame = round0 or round0_stub()
    scores = {"candidate": val_of(candidate, chars), "incumbent": val_of(incumbent)}
    scores["baseline"] = scores["incumbent"]

    return gate_of(
        FIND,
        frame,
        measured_leaves_of(incumbent[FIND].truth, LEAVES),
        scores,
        candidate,
        incumbent,
        200,
        1,
    )


def test_the_bootstrap_resamples_val_score_deltas_with_the_length_penalty_in() -> None:
    """Codex's case: positives lifted by 0.3 and the text grown from 1000 to 3000 characters pays 0.02 * 2 = 0.04 in every replicate.

    So P(delta > 0) is the share of bare AP_comb deltas over 0.04, under the loop's seed, and
    lower than the bare share.
    """

    reading = synthetic(1)
    better = lifted(reading, 0.3)
    measured = measured_leaves_of(reading.truth, LEAVES)
    scores = {
        "candidate": val_of({FIND: better}, 3000),
        "incumbent": val_of({FIND: reading}),
    }

    penalized = bootstrap_of({FIND: better}, {FIND: reading}, measured, scores, 400, 1)
    bare = paired_bootstrap(
        reading.sessions,
        reading.truth[OVERALL],
        delta_under({FIND: better}, {FIND: reading}, measured, 0.0),
        400,
        1,
    )
    shifted = paired_bootstrap(
        reading.sessions,
        reading.truth[OVERALL],
        delta_under({FIND: better}, {FIND: reading}, measured, 0.04),
        400,
        1,
    )

    assert scores["candidate"].val.len_excess == pytest.approx(2.0)
    assert penalized == shifted
    assert penalized.probability_positive < bare.probability_positive
    assert penalized.mean_delta == pytest.approx(bare.mean_delta - 0.04)


def test_the_incumbent_against_itself_is_rejected_on_the_delta_and_the_bootstrap() -> (
    None
):
    """Delta 0 does not clear the floor and no replicate is above zero; the reading names both."""

    reading = synthetic(1)

    verdict = gated({FIND: reading}, {FIND: reading})

    assert verdict.verdict == "rejected"
    assert verdict.delta == 0.0
    assert verdict.delta_floor == 0.01
    assert verdict.bootstrap.probability_positive == 0.0
    assert [reason.split(" ")[0] for reason in gate_reasons(verdict)] == [
        "delta",
        "P(delta",
    ]


def test_a_lifted_candidate_is_accepted_with_every_number_written() -> None:
    """Every positive's overall over the highest negative clears the floor, the bootstrap backs it, and the reading carries the scores it used."""

    reading = synthetic(1)
    better = lifted(reading, 0.3)

    verdict = gated({FIND: better}, {FIND: reading})

    assert verdict.verdict == "accepted"
    assert gate_reasons(verdict) == []
    assert verdict.clears_delta and verdict.clears_bootstrap
    assert verdict.bootstrap.probability_positive >= 0.85
    assert verdict.bootstrap.resamples == 200
    assert verdict.section_run_spread == 0.0
    assert verdict.delta == pytest.approx(
        verdict.candidate_val.score - verdict.incumbent_val.score
    )


def test_a_delta_of_exactly_the_floor_is_rejected_and_a_raised_floor_holds() -> None:
    """Val_score 0.05 against 0.04 is a delta of 0.010000000000000002 in floating point and must not clear the strict floor 0.01; a Round 0 section spread of 0.9 raises the floor to 0.9."""

    reading = synthetic(1)
    better = lifted(reading, 0.3)
    measured = measured_leaves_of(reading.truth, LEAVES)
    exact = {
        "candidate": val_score_stub(0.05),
        "incumbent": val_score_stub(0.04),
        "baseline": val_score_stub(0.04),
    }

    at_floor = gate_of(
        FIND, round0_stub(), measured, exact, {FIND: better}, {FIND: reading}, 50, 1
    )
    raised = gated({FIND: better}, {FIND: reading}, round0_stub(section_spread=0.9))

    assert at_floor.delta == pytest.approx(0.01)
    assert not at_floor.clears_delta
    assert (
        gate_reasons(at_floor)[0]
        == f"delta {at_floor.delta:+.4f} does not clear the floor 0.0100"
    )
    assert raised.delta_floor == 0.9
    assert raised.verdict == "rejected"


def test_a_longer_candidate_pays_the_length_penalty_in_its_val_score() -> None:
    """Val_score = AP_comb - 0.02 len_excess, len_excess the share over Round 0's characters."""

    reading = synthetic(1)

    val = val_of({FIND: reading}, chars=1500)

    assert val.val.len_excess == pytest.approx(0.5)
    assert val.val.ap_comb is not None
    assert val.score == pytest.approx(val.val.ap_comb - 0.02 * 0.5)


def test_the_selection_names_its_pick_by_file_and_advances_only_strictly_above() -> (
    None
):
    """Two candidates named alike scoring 0.4 then 0.6 pick the 0.6 file by sha256; equal to the incumbent is a rejected round; one file twice is refused."""

    incumbent = tune_entry_stub("baseline", score=0.5)
    low = tune_entry_stub("same-name", score=0.4)
    high = tune_entry_stub("same-name", score=0.6).model_copy(
        update={"candidate": candidate_file("same-name", sha="ee" * 32)}
    )

    picked = selection_of("cd" * 32, 1, FIND, incumbent, [low, high])
    equal = selection_of(
        "cd" * 32, 1, FIND, incumbent, [tune_entry_stub("c", score=0.5)]
    )

    assert picked.picked.sha256 == "ee" * 32
    assert picked.advances
    assert picked.round == 1
    assert not equal.advances
    assert "no Val call" in selection_words(equal)
    with pytest.raises(ValueError, match="listed twice"):
        selection_of("cd" * 32, 1, FIND, incumbent, [low, low])
    with pytest.raises(ValueError, match="no candidate"):
        selection_of("cd" * 32, 1, FIND, incumbent, [])


def test_the_verdict_text_names_the_round_and_the_word() -> None:
    """The text a gate prints ends with the verdict."""

    loop = loop_stub(synthetic(1).truth)
    verdict = GateVerdict(
        loop=loop.id,
        round=2,
        written_at="2026-01-01T00:00:00+00:00",
        section=FIND,
        candidate=candidate_file("c"),
        incumbent=loop.baseline,
        baseline=loop.baseline,
        selection=FileRecord(path="s.json", sha256=SHA),
        validation=FileRecord(path="v.json", sha256=SHA),
        incumbent_pinned=loop.round0,
        baseline_pinned=loop.round0,
        candidate_runs={},
        incumbent_runs={},
        reading=reading_stub(accepted=True),
    )

    text = text_of(verdict)

    assert text.startswith("round 2 find: c")
    assert text.endswith("verdict: accepted\n")


def tied_recipe() -> tuple[Reading, Reading]:
    """Codex's round-2 recipe: two 25-unit sessions with one positive each, the baseline tied throughout, the candidate tying each positive at the top with 19 and 0 negatives, no measured leaf."""

    baseline = synthetic(1, units=50, sessions=("a",) * 25 + ("b",) * 25)
    for question in baseline.questions:
        baseline.truth[question][:] = False
        baseline.probability[question][:] = 0.5
    baseline.truth[OVERALL][[0, 25]] = True
    candidate = baseline.probability[OVERALL].copy()
    candidate[:] = 0.1
    candidate[:20] = 0.9
    candidate[25] = 0.9
    better = Reading(
        view=FIND,
        sessions=baseline.sessions,
        uuids=baseline.uuids,
        truth=baseline.truth,
        probability={**baseline.probability, OVERALL: candidate},
        answered=baseline.answered,
        prompts_sha256=baseline.prompts_sha256,
    )

    return baseline, better


def test_a_replicate_delta_within_the_tolerance_of_zero_is_a_tie_never_a_win() -> None:
    """Codex's recipe under the locked seed and resamples, 1000 to 1500 characters: a resample of session a alone gives 1/20 - 1/25 - 0.01, zero up to 1.73e-18, and must not count; the gate rejects at 1485/2000, never 2000/2000."""

    baseline, better = tied_recipe()
    scores = {
        "candidate": val_of({FIND: better}, 1500),
        "incumbent": val_of({FIND: baseline}),
    }
    scores["baseline"] = scores["incumbent"]
    assert scores["candidate"].val.len_excess == pytest.approx(0.5)

    verdict = gate_of(
        FIND,
        round0_stub(),
        [],
        scores,
        {FIND: better},
        {FIND: baseline},
        RESAMPLES,
        SEED,
    )

    assert verdict.bootstrap.probability_positive == 1485 / 2000
    assert verdict.verdict == "rejected"
    assert not verdict.clears_bootstrap
    weight = np.array([1] * 25 + [0] * 25)
    tie = delta_under({FIND: better}, {FIND: baseline}, [], 0.01)(weight)
    assert tie is not None
    assert abs(tie) < 1e-12
    assert tie != 0.0


def test_the_word_is_what_the_two_checks_give() -> None:
    """Accepted only when the delta clears and the bootstrap clears."""

    assert word_of(True, True) == "accepted"
    assert word_of(False, True) == "rejected"
    assert word_of(True, False) == "rejected"
    assert word_of(False, False) == "rejected"


def test_a_gate_record_whose_figures_disagree_with_their_parts_is_refused_at_read() -> (
    None
):
    """Codex's altered AP_comb: a gate record read back with its candidate AP_comb, the find call's AP_comb, its AP_leaves or its Val_score changed while the parts stand is refused by the record, so no later command takes the altered gain."""

    reading = synthetic(1)
    gate = gated({FIND: lifted(reading, 0.3)}, {FIND: reading})
    whole = gate.model_dump()
    assert gate.model_validate(whole).verdict == "accepted"

    def refused(edit: dict, problem: str) -> None:
        tampered = json.loads(json.dumps(whole))
        candidate = tampered["candidate_val"]
        for key, value in edit.items():
            target = candidate
            parts = key.split(".")
            for part in parts[:-1]:
                target = target[int(part)] if part.isdigit() else target[part]
            target[parts[-1]] = value
        with pytest.raises(ValueError, match=problem):
            type(gate).model_validate(tampered)

    refused({"val.ap_comb": 0.15}, "is not the mean over the views")
    refused({"val.views.0.ap_comb": 0.15}, "is not what the figures give")
    refused(
        {"val.views.0.ap_leaves": 0.15},
        "is not what the measured leaves' rows give",
    )
    refused({"score": 0.15}, "is not what the formula gives")
    refused({"val.len_excess": 0.5}, "is not what the characters give")


def test_a_probability_of_exactly_eighty_five_hundredths_clears_inside_the_gate() -> (
    None
):
    """Codex's short regression: the tied recipe at 1500 characters under 20 resamples; a seed with 17 wins reads P = 0.85 and is accepted, one with 16 is rejected by the bar alone."""

    baseline, better = tied_recipe()
    scores = {
        "candidate": val_of({FIND: better}, 1500),
        "incumbent": val_of({FIND: baseline}),
    }
    scores["baseline"] = scores["incumbent"]
    found = {}
    for seed in range(1, 300):
        reading = gate_of(
            FIND,
            round0_stub(),
            [],
            scores,
            {FIND: better},
            {FIND: baseline},
            20,
            seed,
        )
        wins = round(reading.bootstrap.probability_positive * 20)
        if wins in (16, 17) and wins not in found:
            found[wins] = reading
        if len(found) == 2:
            break

    assert set(found) == {16, 17}, "no seed under 300 gave both 16 and 17 wins of 20"
    assert found[17].bootstrap.probability_positive == 0.85
    assert found[17].verdict == "accepted"
    assert found[16].verdict == "rejected"
    assert gate_reasons(found[16]) == ["P(delta > 0) 0.8000 is under 0.85"]

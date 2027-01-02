"""Round 0's noise reading under the locked rule.

view_run_spread over the find call's single runs, its branch decided by runs 1 and 2 with its list
exactly 2 or 3, section_run_spread over the three pairings once it reads 2 runs and over its
single runs at one, and no list ever sliced.
"""

import pytest
from helpers.tune import LEAVES, synthetic

from thirdviewbench.contracts.refusal import Place
from thirdviewbench.data.tune.constants import FIND
from thirdviewbench.data.tune.reading import mean_of
from thirdviewbench.data.tune.score import measured_leaves_of, view_ap
from thirdviewbench.data.tune.spreads import (
    baseline_reading,
    baseline_tune_reading,
    exact_reading,
    noise_of,
    section_noise,
    view_noise,
)


def test_a_call_whose_two_runs_agree_reads_run_one_with_spread_zero() -> None:
    """Spread 0 over runs 1 and 2: run 1 is the incumbent reading, the list exactly the baseline's 2."""

    run = synthetic(1)
    measured = measured_leaves_of(run.truth, LEAVES)

    noise = view_noise(FIND, [run, run], measured)

    assert noise.reading_runs == 1
    assert noise.single_run_spread == 0.0
    assert noise.spread == 0.0
    assert noise.runs == 2


def test_a_call_whose_two_runs_differ_lists_a_third_and_reads_a_two_run_mean() -> None:
    """Two differing runs are refused until a third is listed; with three, the first two deciding, the call reads a 2-run mean and view_run_spread is over the three single runs."""

    runs = [synthetic(seed) for seed in (1, 2, 3)]
    measured = measured_leaves_of(runs[0].truth, LEAVES)

    with pytest.raises(ValueError, match=r"find: runs 1 and 2 spread .* lists a third"):
        view_noise(FIND, runs[:2], measured)

    noise = view_noise(FIND, runs, measured)
    singles: list[float] = []
    for run in runs:
        single = view_ap(run, measured)[0]
        assert single is not None
        singles.append(single)
    assert noise.reading_runs == 2
    assert noise.single_run_spread == pytest.approx(abs(singles[0] - singles[1]))
    assert noise.spread == pytest.approx(max(singles) - min(singles))


def test_a_list_outside_its_branch_is_refused_never_sliced() -> None:
    """Three runs whose first two agree, or four runs, are refused by count; an unsolicited run never switches the branch."""

    run = synthetic(1)
    other = synthetic(2)
    measured = measured_leaves_of(run.truth, LEAVES)

    with pytest.raises(
        ValueError,
        match="find: runs 1 and 2 agree, so it reads run 1 and lists the baseline's 2",
    ):
        view_noise(FIND, [run, run, other], measured)

    with pytest.raises(ValueError, match="find: 4 baseline runs listed"):
        view_noise(FIND, [run, other, run, other], measured)


def test_the_section_spreads_over_its_singles_at_one_run_and_its_pairings_at_two() -> (
    None
):
    """At one run the section's figures are its two single runs' AP_comb; switched, they are its three pairings', pairing k reading run pair k."""

    runs = [synthetic(seed) for seed in (1, 2, 3)]
    measured = measured_leaves_of(runs[0].truth, LEAVES)

    single = section_noise(FIND, {FIND: runs[:2]}, {FIND: 1}, measured)
    paired = section_noise(FIND, {FIND: runs}, {FIND: 2}, measured)

    assert [tuple(pairing.runs) for pairing in single.pairings] == [(1,), (2,)]
    assert single.varied == []
    first_ap_comb = view_ap(runs[0], measured)[2]
    second_ap_comb = view_ap(runs[1], measured)[2]
    assert first_ap_comb is not None
    assert second_ap_comb is not None
    assert single.spread == pytest.approx(abs(first_ap_comb - second_ap_comb))
    assert [tuple(pairing.runs) for pairing in paired.pairings] == [
        (1, 2),
        (1, 3),
        (2, 3),
    ]
    assert paired.varied == [FIND]
    assert paired.pairings[1].figure == pytest.approx(
        view_ap(mean_of([runs[0], runs[2]]), measured)[2]
    )
    figures: list[float] = []
    for pairing in paired.pairings:
        assert pairing.figure is not None
        figures.append(pairing.figure)
    assert paired.spread == pytest.approx(max(figures) - min(figures))


def test_noise_of_sets_the_reading_runs_the_section_then_uses() -> None:
    """The call's noise fixes the runs it reads; the section's noise is computed under that count, and a call with no runs is refused."""

    runs = [synthetic(seed) for seed in (1, 2, 3)]
    measured = {FIND: measured_leaves_of(runs[0].truth, LEAVES)}

    views, sections = noise_of({FIND: [runs[0], runs[0]]}, measured)
    switched_views, switched_sections = noise_of({FIND: runs}, measured)

    assert {view: noise.reading_runs for view, noise in views.items()} == {FIND: 1}
    assert set(sections) == {FIND}
    assert sections[FIND].varied == []
    assert switched_views[FIND].reading_runs == 2
    assert switched_sections[FIND].varied == [FIND]
    with pytest.raises(ValueError, match="no baseline Val runs of find"):
        noise_of({}, measured)


def test_every_reading_lists_exactly_the_runs_it_reads() -> None:
    """A candidate lists exactly the policy's runs; the baseline's Val list holds exactly its branch's count, 2 or 3, and reads run 1 or runs 1 and 2; any other count is refused by file and call."""

    runs = [synthetic(seed) for seed in (1, 2, 3)]

    assert exact_reading(runs[:2], 2, FIND, Place("runs.json")).probability[
        "pushback"
    ] == pytest.approx(mean_of(runs[:2]).probability["pushback"])
    with pytest.raises(
        ValueError,
        match=r"runs\.json: 3 find runs listed where the reading is the mean of 2",
    ):
        exact_reading(runs, 2, FIND, Place("runs.json"))

    assert baseline_reading(runs, FIND, 2, Place("runs.json")).probability[
        "pushback"
    ] == pytest.approx(mean_of(runs[:2]).probability["pushback"])
    with pytest.raises(
        ValueError, match="2 baseline find runs listed where its branch lists 3"
    ):
        baseline_reading(runs[:2], FIND, 2, Place("runs.json"))
    assert baseline_reading(runs[:2], FIND, 1, Place("runs.json")).probability[
        "pushback"
    ] == pytest.approx(runs[0].probability["pushback"])
    with pytest.raises(
        ValueError, match="3 baseline find runs listed where its branch lists 2"
    ):
        baseline_reading(runs, FIND, 1, Place("runs.json"))


def test_the_baselines_tune_list_holds_between_the_reading_runs_and_vals_count() -> (
    None
):
    """The Round-0 case: a baseline Tune record listing 2 runs under a 1-run policy reads run 1 alone; a list of 3 where Val lists 3 reads the first 2 under a 2-run policy.

    Fewer listed than read, or more than Val lists, are refused by call and count.
    """

    runs = [synthetic(seed, units=12) for seed in (1, 2, 3)]

    read = baseline_tune_reading(runs[:2], FIND, 1, 2, Place("runs.json"))
    assert (
        read.probability["pushback"] is runs[0].probability["pushback"]
        or (read.probability["pushback"] == runs[0].probability["pushback"]).all()
    )
    two = baseline_tune_reading(runs, FIND, 2, 3, Place("runs.json"))
    assert (
        two.probability["pushback"] == mean_of(runs[:2]).probability["pushback"]
    ).all()
    with pytest.raises(
        ValueError,
        match=r"runs.json: 1 baseline find runs listed where the view reads 2 and its Val list holds 3",
    ):
        baseline_tune_reading(runs[:1], FIND, 2, 3, Place("runs.json"))
    with pytest.raises(
        ValueError,
        match=r"runs.json: 3 baseline find runs listed where the view reads 1 and its Val list holds 2",
    ):
        baseline_tune_reading(runs, FIND, 1, 2, Place("runs.json"))

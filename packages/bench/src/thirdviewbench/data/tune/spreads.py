"""Round 0's noise reading on Val, both branches of the locked rule, and the runs policy every later reading follows exactly.

view_run_spread is the most minus the least of AP_overall over the find call's single baseline
runs. The call lists the baseline's 2 runs: when runs 1 and 2 agree it reads run 1 from here on;
when they differ it reads the mean of 2 runs, for the baseline and every candidate, and lists
exactly 3 baseline runs.

section_run_spread is over the three 2-run pairings (1,2), (1,3), (2,3) once the call is in the
2-run branch, pairing k reading run pair k; at one run the find section spreads over its single runs.
A list longer or shorter than the branch takes is refused, never sliced.
"""

from collections.abc import Mapping, Sequence

from thirdviewbench.contracts.refusal import Place
from thirdviewbench.contracts.tune.score import Pairing, SectionNoise, ViewNoise
from thirdviewbench.data.tune.constants import (
    BASELINE_RUNS,
    PAIRINGS,
    SWITCHED_RUNS,
    TWO_RUNS,
    VIEWS,
    VIEWS_OF,
    Section,
    View,
)
from thirdviewbench.data.tune.formulas import mean_of as section_mean
from thirdviewbench.data.tune.reading import Reading, comparable, mean_of
from thirdviewbench.data.tune.score import view_ap
from thirdviewbench.data.tune.util import above


def spread_of(figures: Sequence[float | None]) -> float:
    """The most minus the least of the figures.

    Raises:
        ValueError: fewer than two figures are defined, so no spread can be read.
    """

    defined = [figure for figure in figures if figure is not None]
    if len(defined) < 2:
        raise ValueError("a spread needs two defined figures")

    return max(defined) - min(defined)


def listed_runs(reading_runs: int) -> int:
    """How many baseline runs the find call lists under its reading: 2 at one run, 3 once switched."""

    return BASELINE_RUNS if reading_runs == 1 else SWITCHED_RUNS


def exact_reading(
    readings: Sequence[Reading], runs: int, view: View, where: Place
) -> Reading:
    """The reading of a call that lists exactly the runs it reads: the mean of exactly `runs` listed readings.

    Raises:
        ValueError: the readings are over different units or asked under different prompts files, or more or fewer runs are listed than the find call reads.
    """

    comparable(readings, where)
    if len(readings) != runs:
        raise ValueError(
            f"{where}: {len(readings)} {view} runs listed where the reading is the mean "
            f"of {runs}"
        )

    return mean_of(list(readings))


def baseline_reading(
    readings: Sequence[Reading], view: View, reading_runs: int, where: Place
) -> Reading:
    """The baseline's Val reading of the find call: its list holds exactly the runs its branch takes, and the reading is run 1, or the mean of runs 1 and 2, as the locked rule names them.

    Raises:
        ValueError: the readings are over different units or asked under different prompts files, or the list is longer or shorter than the branch takes.
    """

    comparable(readings, where)
    expected = listed_runs(reading_runs)
    if len(readings) != expected:
        raise ValueError(
            f"{where}: {len(readings)} baseline {view} runs listed where its branch lists "
            f"{expected}"
        )

    return mean_of(list(readings[:reading_runs]))


def baseline_tune_reading(
    readings: Sequence[Reading],
    view: View,
    reading_runs: int,
    val_runs: int,
    where: Place,
) -> Reading:
    """The baseline's Tune reading of the find call, the first of its listed runs as on Val: run 1, or the mean of runs 1 and 2.

    The list holds at least the runs the call reads and at most the runs the baseline's Val lists
    for it; every listed file is pinned by hash all the same.

    Raises:
        ValueError: the readings are over different units or asked under different prompts files, fewer runs are listed than the call reads, or more than its Val list holds.
    """

    comparable(readings, where)
    if len(readings) < reading_runs or len(readings) > val_runs:
        raise ValueError(
            f"{where}: {len(readings)} baseline {view} runs listed where the view reads "
            f"{reading_runs} and its Val list holds {val_runs}; a baseline Tune list holds "
            "between the two"
        )

    return mean_of(list(readings[:reading_runs]))


def view_noise(
    view: View, readings: Sequence[Reading], measured: Sequence[str]
) -> ViewNoise:
    """The find call's noise: runs 1 and 2 decide the branch; agreeing, the call lists exactly 2 and reads run 1; differing, it lists exactly 3 and reads a 2-run mean. view_run_spread is over every listed single run.

    Raises:
        ValueError: the readings are over different units or asked under different prompts files, the list is not 2 or 3 runs, runs 1 and 2 differ with no third run, or agree with one.
    """

    comparable(readings, f"noise {view}")
    if len(readings) not in (BASELINE_RUNS, SWITCHED_RUNS):
        raise ValueError(
            f"{view}: {len(readings)} baseline runs listed where the find call lists "
            f"{BASELINE_RUNS}, or {SWITCHED_RUNS} once its first two differ"
        )

    per_run = [view_ap(reading, measured)[0] for reading in readings]
    decision = spread_of(per_run[:TWO_RUNS])
    switched = above(decision, 0.0)
    if switched and len(readings) != SWITCHED_RUNS:
        raise ValueError(
            f"{view}: runs 1 and 2 spread {decision:.4f}, so it reads a 2-run mean and "
            f"lists a third baseline run to pair over; {len(readings)} listed"
        )

    if not switched and len(readings) != BASELINE_RUNS:
        raise ValueError(
            f"{view}: runs 1 and 2 agree, so it reads run 1 and lists the baseline's "
            f"{BASELINE_RUNS} runs; {len(readings)} listed"
        )

    return ViewNoise(
        view=view,
        runs=len(readings),
        ap_overall_per_run=per_run,
        single_run_spread=decision,
        reading_runs=TWO_RUNS if switched else 1,
        spread=spread_of(per_run),
    )


def pairing_reading(
    readings: Sequence[Reading], reading_runs: int, pair: tuple[int, int]
) -> Reading:
    """The call's reading in one pairing: the mean of the pair's runs once it reads 2 runs, run 1 at one.

    Raises:
        ValueError: the runs are over different units or asked under different prompts files.
    """

    comparable(readings, "pairing")
    if reading_runs == 1:
        return readings[0]

    return mean_of([readings[number - 1] for number in pair])


def section_noise(
    section: Section,
    readings: Mapping[View, Sequence[Reading]],
    reading_runs: Mapping[View, int],
    measured: Sequence[str],
) -> SectionNoise:
    """The find section's noise: AP_comb per pairing once its call reads 2 runs, pairing k reading pair k; at one run the find section spreads over its single runs.

    Raises:
        ValueError: a call's runs are over different units or asked under different prompts files.
    """

    for view in VIEWS_OF[section]:
        comparable(readings[view], f"noise {view}")

    two_run = [view for view in VIEWS_OF[section] if reading_runs[view] == TWO_RUNS]
    pairings = []
    if two_run:
        for pair in PAIRINGS:
            figures = [
                view_ap(
                    pairing_reading(readings[view], reading_runs[view], pair), measured
                )[2]
                for view in VIEWS_OF[section]
            ]
            pairings.append(Pairing(runs=list(pair), figure=section_mean(figures)))
    else:
        single = VIEWS_OF[section][0]
        for number, reading in enumerate(readings[single], 1):
            figures = [view_ap(reading, measured)[2]]
            pairings.append(Pairing(runs=[number], figure=section_mean(figures)))

    return SectionNoise(
        section=section,
        varied=two_run,
        pairings=pairings,
        spread=spread_of([pairing.figure for pairing in pairings]),
    )


def noise_of(
    readings: Mapping[View, Sequence[Reading]],
    measured: Mapping[Section, Sequence[str]],
) -> tuple[dict[View, ViewNoise], dict[Section, SectionNoise]]:
    """Round 0's noise over the baseline's Val runs: the find call's, then the find section's under the reading runs the call's noise sets.

    Args:
        readings: under the find call, the baseline's reading of each Val run in run order.
        measured: Val's frozen measured leaves, keyed by section.

    Raises:
        ValueError: the call has no runs, its runs are over different units or asked under different prompts files, or its list does not fit its branch.
    """

    missing = [view for view in VIEWS if view not in readings]
    if missing:
        raise ValueError(f"no baseline Val runs of {', '.join(missing)}")

    for view in VIEWS:
        comparable(readings[view], f"noise {view}")

    views = {
        view: view_noise(view, readings[view], measured[section])
        for section in VIEWS_OF
        for view in VIEWS_OF[section]
    }
    reading_runs = {view: noise.reading_runs for view, noise in views.items()}
    sections = {
        section: section_noise(section, readings, reading_runs, measured[section])
        for section in VIEWS_OF
    }

    return views, sections

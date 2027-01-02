"""The commands end to end on hand-written records in the audit's shape, under one loop whose every record is written once at the place the loop gives it, each step called as a function with keyword arguments.

The plays are tests/helpers/tune_loop.py's, which the command tree's tests play through the tree:
Round 0 freezing the loop, the Tune-only locks, the self-test, a round's bundle, validation, Tune
selection and Val gate in the round's order, a winner that paid a KL penalty and the round after
it against that winner, a second acceptance, the freeze, the trade-off, the lock, the sealed
replay and the curve; and the refusals at the loop's edges, each one ValueError opening with the
step's own name.
"""

from pathlib import Path

from helpers.tune_loop import (
    FUNCTIONS,
    edges_refuse_what_does_not_belong,
    loop_end_to_end,
    loop_with_the_shadow_left_to_later,
    round_zero_reads_the_find_overall_as_the_run_declares_it,
    round_zero_refuses_what_does_not_belong,
)


def test_the_loop_end_to_end(tmp_path: Path) -> None:
    """The whole loop in order: the locks once before Round 0, the self-test, round 1 accepting better, round 2 accepting best against it, three losses freezing the section, the lock, the passing replay, and the locked loop playing no round."""

    loop_end_to_end(FUNCTIONS, tmp_path / "work")


def test_the_loops_edges_refuse_what_does_not_belong(tmp_path: Path) -> None:
    """A Runs record listing no find run, one listing more runs than the baseline's Val list holds, Val runs under another file, and the Round-0 runs in another order are each refused by file."""

    edges_refuse_what_does_not_belong(FUNCTIONS, tmp_path / "work")


def test_round_zero_refuses_what_does_not_belong(tmp_path: Path) -> None:
    """A Val Runs record on the sealed units file, a root under a held-out path, a units file given as a template, and two Tune strata on one units file are each refused by file or by bytes, before a line is read."""

    round_zero_refuses_what_does_not_belong(FUNCTIONS, tmp_path / "work")


def test_the_loop_with_the_shadow_left_to_later(tmp_path: Path) -> None:
    """Locks on refusals alone choose no shadow model, round 1 selects without one, and the shadow step chooses carbon once from the pinned Tune runs."""

    loop_with_the_shadow_left_to_later(FUNCTIONS, tmp_path / "work")


def test_round_zero_reads_the_find_overall_as_the_run_declares_it(
    tmp_path: Path,
) -> None:
    """The baseline's Val AP_overall is the average precision of the object question's reply probability over the listed units."""

    round_zero_reads_the_find_overall_as_the_run_declares_it(
        FUNCTIONS, tmp_path / "work"
    )

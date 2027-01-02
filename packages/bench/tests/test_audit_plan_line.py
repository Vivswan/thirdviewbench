"""The audit's estimate: the dry run's counts said on stderr as one line before the first paid call, over the hand-written logs with the stand-in workers."""

from pathlib import Path

import pytest
from helpers.audit import FORBIDDEN_CLASSIFY, LOGS, options

from thirdviewbench.data.audit.run import Workers, audit, plan, plan_line


def test_the_first_line_said_is_the_plan_and_names_what_the_dry_run_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run's first line on stderr is the plan line, one line, equal to the dry run's over the same options: the units the run then audits, and the calls it makes at the least, one more per unit whose object is not none."""

    run = options(tmp_path / "out", paths=(LOGS / "one.jsonl",))
    planned = plan(run)
    capsys.readouterr()

    counts = audit(run)

    first, *rest = capsys.readouterr().err.splitlines()
    assert first == plan_line(planned)
    assert first == (
        f"plan: {planned.sessions} sessions, {planned.selected} selected, "
        f"{planned.units} units for {planned.grown + planned.growth + planned.gaps} turns, "
        f"{planned.grown} grown, {planned.growth} growth, {planned.gaps} gaps, "
        f"{planned.calls} calls at least"
    )
    assert [line for line in rest if line.startswith("plan:")] == []
    assert planned.units == counts.turns
    assert planned.calls == counts.calls - counts.positives


def test_the_plan_line_is_said_before_the_first_request_reaches_the_classify_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A classify stand-in that fails the run on its first request ends the run on that request, and the plan line is on stderr already: said before the first paid call, not after the run."""

    run = options(tmp_path / "out", workers=Workers(classify=FORBIDDEN_CLASSIFY))
    planned = plan(run)
    capsys.readouterr()

    with pytest.raises(AssertionError, match="a classify call was made"):
        audit(run)

    assert capsys.readouterr().err.splitlines()[0] == plan_line(planned)
    assert planned.calls > 0

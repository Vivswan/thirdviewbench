"""Root draft's ramp: the sessions in flight climb from --ramp-start toward --workers by the window rule.

A 429 that crosses a window halves them to the floor, the cap file beside the records file caps
them from the start, and the report says where the ramp went.
"""

import json
from pathlib import Path

import pytest
from helpers.audit import StillClock
from helpers.root_draft import (
    LOG_B,
    LOGS,
    MODELS_ARGV,
    SESSION_B,
    options,
    query_request,
    scripted,
)

from thirdviewbench.cli import build_parser
from thirdviewbench.data.build.draft.options import Options
from thirdviewbench.data.build.draft.records import CapMove, RampReport, Report
from thirdviewbench.data.build.draft.run import draft, plan
from thirdviewbench.retry import Retry


def ramp_lines(err: str) -> list[str]:
    """The ramp's lines among a run's stderr."""

    return [line for line in err.splitlines() if line.startswith("ramp: ")]


def test_a_429_crossing_the_window_halves_the_width_to_the_floor_and_the_report_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One session under --workers 8 whose first drafter ask is refused with a 429 carrying a Retry-After of 61 seconds: the resend's wait crosses the one-minute window, which closes pressed over the line, and the width halves from 8 to the floor of 4.

    The report records the start, the floor, the ceiling, the end, one window, one halving, one
    window at the floor and the one pressed call, and the stderr line says it by window and
    figures alone. A ramp that counted sessions, or never closed a window without an event,
    would keep 8.
    """

    scripted(
        tmp_path,
        monkeypatch,
        {query_request(SESSION_B, "a"): {"status": 429, "times": 1, "retry_after": 61}},
    )
    out = tmp_path / "records.jsonl"
    clock = StillClock()

    report = draft(
        options(
            out,
            paths=(LOG_B,),
            clock=clock.clock(),
            workers=8,
            retry=Retry(retries=1, backoff=1.0, cap=120.0, uniform=max),
        )
    )

    assert report.ramp is not None
    assert report.ramp.model_dump(exclude={"calls"}) == {
        "start": 8,
        "floor": 4,
        "ceiling": 8,
        "end": 4,
        "peak": 1,
        "windows": 1,
        "halved": 1,
        "at_floor": 1,
        "pressed": 1,
        "cap_changes": [],
    }
    assert report.ramp.calls >= 1
    assert len(report.kept) == 1
    lines = ramp_lines(capsys.readouterr().err)
    assert len(lines) == 1
    assert lines[0].startswith("ramp: window 1, ")
    assert lines[0].endswith(
        " 1 refused on 429, 0 held, width 8 -> 4, halved, pressed over the line"
    )
    assert str(tmp_path) not in lines[0]


@pytest.mark.parametrize("named", [False, True], ids=["beside --out", "--cap-file"])
def test_the_cap_file_caps_the_width_from_the_start_and_a_word_in_it_is_refused_by_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], named: bool
) -> None:
    """A cap file holding 6, the records file's name with .cap beside it or the one --cap-file names, caps the width at 6 before the first session, said once by window and figures and recorded as one move.

    The same file holding a word is refused by kind, the run completing under the ceiling with
    no move recorded and the line naming neither the path nor the word.
    """

    (tmp_path / "elsewhere").mkdir()

    def run(out: Path, text: str) -> tuple[Report, list[str]]:
        cap_file = out.with_suffix(".cap")
        if named:
            cap_file = tmp_path / "elsewhere" / "live.cap"
        cap_file.write_text(text, encoding="utf-8")
        changes: dict[str, object] = {"workers": 8}
        if named:
            changes["cap_file"] = cap_file
        report = draft(options(out, paths=(LOG_B,), **changes))
        return report, ramp_lines(capsys.readouterr().err)

    capped, capped_lines = run(tmp_path / "records.jsonl", "6\n")
    worded, worded_lines = run(tmp_path / "again.jsonl", "many\n")

    assert capped.ramp is not None and worded.ramp is not None
    assert (capped.ramp.cap_changes, capped.ramp.start, capped.ramp.end) == (
        [CapMove(window=1, before=8, after=6)],
        8,
        6,
    )
    assert capped_lines == ["ramp: cap 8 -> 6 from the cap file at window 1"]
    assert (worded.ramp.cap_changes, worded.ramp.end, len(worded.kept)) == ([], 8, 1)
    assert worded_lines == [
        "ramp: the cap file holds no integer at window 1; cap 8 stands"
    ]
    assert all(
        str(tmp_path) not in line and "many" not in line for line in worded_lines
    )


def test_a_ramp_start_below_the_floor_is_held_to_it_and_the_run_flies(
    tmp_path: Path,
) -> None:
    """--ramp-start 2 under --workers 8 starts at the floor of 4, held there before the ramp is built, so the run flies and its report says start 4.

    A start handed below the floor would pass the dry run and fail the real draft after its
    first report write.
    """

    out = tmp_path / "records.jsonl"

    report = draft(options(out, paths=(LOG_B,), workers=8, ramp_start=2))

    assert report.ramp is not None
    assert (
        report.ramp.start,
        report.ramp.floor,
        report.ramp.ceiling,
        len(report.kept),
    ) == (
        4,
        4,
        8,
        1,
    )


def test_a_dry_run_has_no_ramp_and_a_resume_may_change_the_ramp_start(
    tmp_path: Path,
) -> None:
    """A dry run flies nothing, so its report carries no ramp; --ramp-start is a pacing flag, so a rerun under another start over the same records file is accepted, its settings saying the new start.

    A start recorded among the shaping settings would refuse every retuned resume.
    """

    out = tmp_path / "records.jsonl"

    planned = plan(options(out, paths=(LOG_B,), ramp_start=2))
    first = draft(options(out, paths=(LOG_B,), ramp_start=2))
    again = draft(options(out, paths=(LOG_B,), ramp_start=3))

    assert planned.ramp is None
    assert (first.settings.ramp_start, again.settings.ramp_start) == (2, 3)
    assert (len(first.kept), len(again.kept), again.done) == (1, 0, 1)
    assert (
        Report.model_validate_json(
            out.with_suffix(".report.json").read_text(encoding="utf-8")
        ).settings.ramp_start
        == 3
    )


def test_the_command_line_takes_the_ramp_flags_and_refuses_a_start_below_one(
    tmp_path: Path,
) -> None:
    """--ramp-start and --cap-file reach the parser, a start below one is a usage error, and the options refuse one past the parser too, so no run starts a ramp at nothing."""

    base = [
        "root",
        "draft",
        "--log-folder",
        str(LOGS),
        "--out",
        str(tmp_path / "records.jsonl"),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        *MODELS_ARGV,
        "--dry-run",
    ]

    args = build_parser().parse_args(
        [*base, "--ramp-start", "3", "--cap-file", str(tmp_path / "live.cap")]
    )
    with pytest.raises(SystemExit):
        build_parser().parse_args([*base, "--ramp-start", "0"])
    with pytest.raises(ValueError, match="--ramp-start is one or more"):
        options(tmp_path / "records.jsonl", ramp_start=0)

    assert (args.ramp_start, args.cap_file) == (3, tmp_path / "live.cap")
    assert Options.__dataclass_fields__["ramp_start"].default == 8
    assert json.loads(json.dumps(RampReport.model_json_schema()))["required"] == [
        "start",
        "floor",
        "ceiling",
        "end",
        "peak",
        "windows",
        "halved",
        "at_floor",
        "calls",
        "pressed",
        "cap_changes",
    ]

"""Root draft's --sessions-only over a survey's picks: every pick of both lists a session line with no trajectory and no call, in the picks' order under several workers.

Beside it, the lines that refuse a model, a group or a cap next to the flag, and the dry run's plan.
"""

from dataclasses import replace
from pathlib import Path

import pytest
from helpers.endpoint import ENDPOINT_ARGV
from helpers.picks import (
    HAYSTACK_1,
    HAYSTACK_2,
    LICENSE,
    UPSTREAM_1,
    UPSTREAM_2,
    argv_of,
    picked_lines,
    picks_options,
    surveyed,
)
from helpers.root_draft import (
    EXPECTED_REPORT,
    FORBIDDEN_SCRIPTS,
    LOG_A,
    LOGS_FLAGS,
    PICKS_MODELS_ARGV,
    records_of,
)

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.survey.shortlist import ShortlistCaps
from thirdviewbench.data.build.draft import cli as draft_cli
from thirdviewbench.data.build.draft.options import Options
from thirdviewbench.data.build.draft.records import PicksReport, PickTally, Report
from thirdviewbench.data.build.draft.run import (
    draft,
    plan,
)

# The caps that leave one trajectory pick beside one haystack pick.
ONE_AND_ONE = ShortlistCaps(trajectories=1, haystack=1)

# The plan line of a sessions-only run over the one-and-one shortlist: the trajectories list is written, not drafted.
SESSIONS_ONLY_PLAN = (
    "plan: source an unregistered source, revision files on disk, 1 trajectory pick(s) "
    "to write without a trajectory, 1 haystack pick(s) to write, 0 pick(s) refused at the door"
)


def test_sessions_only_writes_every_pick_as_a_session_line_with_no_trajectory_and_no_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under --sessions-only the trajectories list's pick is written as the haystack pick is: a line with no trajectory and no call, by source id in walk order, no model, no group and no cap named, every posting stand-in failing on its first request.

    The report's picks block says so and counts each list's lines by the provenance's kind, so
    the trajectories tally's one line is the pick written without a trajectory and the count line
    adds up; the data thread's staging holds every pick before any drafting.
    """

    out = tmp_path / "records.jsonl"
    given = picks_options(
        tmp_path,
        out,
        caps=ONE_AND_ONE,
        sessions_only=True,
        scripts=FORBIDDEN_SCRIPTS,
        workers=4,
    )

    report = draft(given)

    records = records_of(out)
    assert [
        (r.source_id, r.trajectory, r.picked.kind) for r in records if r.picked
    ] == [
        (HAYSTACK_1, None, "haystack"),
        (UPSTREAM_1, None, "trajectory"),
    ]
    assert (report.kept, report.stacked, report.selected) == (
        [],
        [HAYSTACK_1, UPSTREAM_1],
        [HAYSTACK_1, UPSTREAM_1],
    )
    assert (report.estimate.models, report.measured.models) == ({}, {})
    assert (
        report.settings.drafters,
        report.settings.scorers,
        report.settings.pilot_scorers,
        report.settings.embedder,
        report.settings.endpoints,
        report.settings.max_calls,
    ) == ([], [], [], None, [], None)
    assert report.picks == PicksReport(
        trajectories=PickTally(picks=1, lines=1, problems=0),
        haystack=PickTally(picks=1, lines=1, problems=0),
        caps=ONE_AND_ONE,
        sessions_only=True,
        redone=0,
        unread=None,
    )
    err = capsys.readouterr().err
    assert picked_lines(err) == [
        SESSIONS_ONLY_PLAN,
        (
            "picks: trajectories: 1 line(s), 0 problem(s), 1 pick(s), cap 1; "
            "haystack: 1 line(s), 0 problem(s), 1 pick(s), cap 1"
        ),
    ]

    again = draft(replace(given, scripts=FORBIDDEN_SCRIPTS))
    assert (again.done, again.selected, again.stacked) == (2, [], [])
    assert out.read_text(encoding="utf-8") == "".join(
        r.model_dump_json() + "\n" for r in records
    )

    # A resume that only drops the pick the tightened cap left out flies no session, so it records no ramp; the first run's flight did.
    (tmp_path / "tight").mkdir()
    tightened = draft(
        picks_options(
            tmp_path / "tight",
            out,
            caps=ShortlistCaps(trajectories=1, haystack=0),
            sessions_only=True,
            scripts=FORBIDDEN_SCRIPTS,
            workers=4,
        )
    )
    assert (report.ramp is not None, again.ramp, tightened.ramp) == (True, None, None)
    assert [r.source_id for r in records_of(out)] == [UPSTREAM_1]


def test_sessions_only_keeps_the_picks_order_under_several_workers(
    tmp_path: Path,
) -> None:
    """The whole pinned shortlist, two picks of each list, under four workers: the lines and the report's stacked list stand in walk order.

    A sessions-only run goes one session at a time, there being no call to overlap; a flight
    of four writing in completion order could put a later pick first.
    """

    out = tmp_path / "records.jsonl"

    report = draft(
        picks_options(
            tmp_path, out, sessions_only=True, scripts=FORBIDDEN_SCRIPTS, workers=4
        )
    )

    walk = [HAYSTACK_1, UPSTREAM_1, HAYSTACK_2, UPSTREAM_2]
    assert [r.source_id for r in records_of(out)] == walk
    assert (report.stacked, report.selected, report.kept) == (walk, walk, [])
    assert all(r.trajectory is None for r in records_of(out))
    assert report.settings.workers == 4


def test_sessions_only_takes_no_model_no_group_and_no_cap_on_the_line_and_the_dry_run_says_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A sessions-only line names the picks and the license alone: no model flag, no endpoint group and no --max-calls, which the parser no longer requires; the run takes the flag on its picks input with no models.

    A dry run's plan says the trajectories list is written, not drafted.

    A line that drafts still needs its three models and a group: their absence is a usage error
    naming the flag.
    """

    folder, _ = surveyed(tmp_path, ONE_AND_ONE)
    license_file = tmp_path / "LICENSE.md"
    license_file.write_text(LICENSE, encoding="utf-8")
    taken: list[Options] = []

    def stand_in_plan(given: Options) -> Report:
        taken.append(given)
        return Report.model_validate_json(EXPECTED_REPORT)

    monkeypatch.setattr(draft_cli, "plan", stand_in_plan)
    line = [
        "root",
        "draft",
        "--out",
        str(tmp_path / "records.jsonl"),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
    ]
    picks = ["--picks", str(folder), "--license", str(license_file), "--sessions-only"]

    args = build_parser().parse_args([*line, *picks, "--dry-run"])
    args.run(args)
    (given,) = taken
    assert given.picks is not None
    assert (given.picks.sessions_only, given.sessions_only, given.models()) == (
        True,
        True,
        None,
    )
    assert (
        given.drafters,
        given.scorers,
        given.pilot_scorers,
        given.embedder,
        given.endpoints,
    ) == ((), (), (), None, {})

    with pytest.raises(SystemExit) as calling:
        args = build_parser().parse_args(
            [
                *line,
                "--picks",
                str(folder),
                "--license",
                str(license_file),
                "--max-calls",
                "9",
            ]
        )
        args.run(args)
    assert calling.value.code == 2
    assert (
        "--drafters: required to run; --sessions-only, which makes no call, takes none"
        in capsys.readouterr().err
    )

    out = tmp_path / "dry" / "records.jsonl"
    report = plan(
        picks_options(
            tmp_path / "dry",
            out,
            caps=ONE_AND_ONE,
            sessions_only=True,
            scripts=FORBIDDEN_SCRIPTS,
        )
    )

    assert picked_lines(capsys.readouterr().err) == [SESSIONS_ONLY_PLAN]
    assert report.picks is not None
    assert (report.picks.sessions_only, report.selected) == (
        True,
        [HAYSTACK_1, UPSTREAM_1],
    )


@pytest.mark.parametrize(
    ("models", "flags", "fragment"),
    [
        (
            True,
            ("{logs}", *LOGS_FLAGS, "--sessions-only"),
            "--sessions-only needs --picks",
        ),
        (
            True,
            (
                "--picks",
                "{folder}",
                "--license",
                "{license}",
                "--sessions-only",
                "--max-calls",
                "9",
            ),
            "--max-calls: --sessions-only makes no call",
        ),
        (
            True,
            ("--picks", "{folder}", "--license", "{license}", "--sessions-only"),
            "--drafters: --sessions-only makes no call",
        ),
        (
            False,
            (
                *ENDPOINT_ARGV,
                "--picks",
                "{folder}",
                "--license",
                "{license}",
                "--sessions-only",
            ),
            "is named by no model",
        ),
    ],
    ids=[
        "sessions only without picks",
        "sessions only with a cap",
        "sessions only with the models on their group",
        "sessions only with a group alone",
    ],
)
def test_a_sessions_only_line_refuses_a_cap_a_model_or_a_group_and_needs_the_picks(
    models: bool,
    flags: tuple[str, ...],
    fragment: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--sessions-only makes no call, so a cap or a model beside it is a usage error naming that flag, exit 2, before any read; a group alone is the parser's own pairing refusal, naming --endpoint; and the flag needs the picks input."""

    folder = tmp_path / "survey"
    folder.mkdir()
    license_file = tmp_path / "LICENSE.md"
    license_file.write_text(LICENSE, encoding="utf-8")
    values = {"logs": str(LOG_A), "folder": str(folder), "license": str(license_file)}
    filled = [flag.format(**values) for flag in flags]
    line = argv_of(tmp_path, *filled)
    if not models:
        line = [*argv_of(tmp_path)[: -len(PICKS_MODELS_ARGV)], *filled]

    with pytest.raises(SystemExit) as refused:
        args = build_parser().parse_args(line)
        args.run(args)

    assert refused.value.code == 2
    err = capsys.readouterr().err
    assert fragment in err
    assert "--endpoint" in err or models

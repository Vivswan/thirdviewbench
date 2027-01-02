"""Root draft --picks over a --sources-dir registry: the shortlist's source looked up in the public registry merged with each directory's, through the survey's own loader.

The folders are recorded in the report's picks settings, and the flag is refused beside the
logs.
"""

import json
from pathlib import Path

import pytest
from helpers.audit import RETRY
from helpers.code import CODE
from helpers.picks import LICENSE, argv_of, picks_input
from helpers.root_draft import (
    EXPECTED_REPORT,
    FORBIDDEN_SCRIPTS,
    LOG_A,
    LOGS_FLAGS,
    MODELS_ARGV,
)
from helpers.sources_dir import written_dir

from thirdviewbench.cli import build_parser
from thirdviewbench.data.audit.call.tokens import counter_of
from thirdviewbench.data.build.draft import cli as draft_cli
from thirdviewbench.data.build.draft.input import (
    RefusedSession,
    Session,
    pick_sessions,
    read_picks,
)
from thirdviewbench.data.build.draft.options import Options
from thirdviewbench.data.build.draft.records import Report
from thirdviewbench.data.build.draft.run import plan
from thirdviewbench.data.survey.run import Options as SurveyOptions
from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources.loader import registries
from thirdviewbench.data.survey.sources.registry import SOURCES

DIR_SOURCE = "example-dir-set"


def surveyed_dir(tmp_path: Path) -> tuple[Path, Path]:
    """A sources directory under tmp_path and the survey's output folder over its one source, as a --sources-dir source is staged."""

    folder = written_dir(tmp_path)
    source = registries([folder])[DIR_SOURCE]
    survey(
        SurveyOptions(
            code=CODE,
            source=source,
            sources_dirs=(folder,),
            out=tmp_path / "out",
            tokenizer="words",
            workers=2,
        )
    )

    return folder, tmp_path / "out"


def test_the_shortlists_source_is_looked_up_in_the_public_registry_merged_with_each_sources_dir_registry(
    tmp_path: Path,
) -> None:
    """A shortlist naming a source only a --sources-dir registry holds is refused under the public registry alone, by the file and the field, and read through the merged registry: its picks come through the door as sessions, the folders recorded as given.

    Before, the picks input knew the public registry alone, so a run over a --sources-dir
    source stopped at the shortlist.
    """

    folder, out = surveyed_dir(tmp_path)
    shortlist = json.loads((out / "shortlist.json").read_text(encoding="utf-8"))
    assert shortlist["source"] == DIR_SOURCE
    picks_count = sum(
        len(shortlist[name]["picks"])
        for name in ("trajectory_candidates", "haystack_candidates")
    )
    assert picks_count >= 1
    public_only = picks_input(tmp_path, out, registries([])[next(iter(SOURCES))])

    with pytest.raises(ValueError) as refused:
        read_picks(public_only)

    assert str(refused.value) == (
        f"{out}/shortlist.json: source: in neither the public registry nor a --sources-dir registry"
    )
    assert str(folder) not in str(refused.value)

    merged = registries([folder])
    given = picks_input(tmp_path, out, merged[DIR_SOURCE])
    given = given.__class__(
        folder=given.folder,
        license=given.license,
        sources=merged,
        sources_dirs=(str(folder),),
    )
    picks = read_picks(given)
    handed = list(
        pick_sessions(picks, RETRY, (), counter_of("words", 1), settled=set())
    )

    assert (picks.source.name, picks.sources_dirs) == (DIR_SOURCE, (str(folder),))
    assert [h for h in handed if isinstance(h, RefusedSession)] == []
    assert len([h for h in handed if isinstance(h, Session)]) == picks_count


def test_the_command_line_takes_sources_dir_under_picks_records_the_folders_and_refuses_the_flag_beside_the_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--sources-dir DIR` under --picks reaches the run as the merged registry and the folder as typed, which the report's picks settings record, and the plan line names a directory source as one, never by its name.

    Beside the logs it is a usage error naming the flag; a folder that is not there is the
    converter's refusal.
    """

    folder, out = surveyed_dir(tmp_path)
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
        "--picks",
        str(out),
        "--license",
        str(license_file),
        "--sources-dir",
        f"{folder}/",
        "--sessions-only",
        "--dry-run",
    ]

    args = build_parser().parse_args(line)
    args.run(args)

    (given,) = taken
    assert given.picks is not None
    assert DIR_SOURCE in given.picks.sources
    # The folder as typed, the trailing slash kept, never the converter's normalized path.
    assert given.picks.sources_dirs == (f"{folder}/",)

    report = plan(
        Options(
            **{
                **{name: getattr(given, name) for name in given.__dataclass_fields__},
                "scripts": FORBIDDEN_SCRIPTS,
            }
        )
    )
    assert report.settings.picks is not None
    assert report.settings.picks.sources_dirs == [f"{folder}/"]
    plan_said = [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("plan: ")
    ]
    assert plan_said[-1].startswith(
        "plan: source a --sources-dir source, revision files on disk, "
    )
    assert DIR_SOURCE not in plan_said[-1]

    with pytest.raises(SystemExit) as beside_logs:
        args = build_parser().parse_args(
            argv_of(tmp_path, str(LOG_A), *LOGS_FLAGS, "--sources-dir", str(folder))
        )
        args.run(args)
    assert beside_logs.value.code == 2
    assert "--sources-dir needs --picks" in capsys.readouterr().err

    with pytest.raises(SystemExit) as no_folder:
        build_parser().parse_args(
            [
                *line[: line.index("--sources-dir")],
                "--sources-dir",
                str(license_file),
                "--sessions-only",
            ]
        )
    assert no_folder.value.code == 2
    assert "--sources-dir: no folder there" in capsys.readouterr().err
    assert MODELS_ARGV

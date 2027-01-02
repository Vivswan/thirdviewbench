"""root draft over a set of logs: --source names the source every record of the logs door is under, one name per door."""

import argparse
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.root_draft import (
    EXPECTED_RECORDS,
    EXPECTED_REPORT,
    FORBIDDEN_SCRIPTS,
    LOG_A,
    LOG_B,
    LOGS,
    PICKS_MODELS_ARGV,
    QUEUES,
    UPSTREAM_A,
    folder_given,
    options,
    records_of,
)

from thirdviewbench.arguments import GivenFile, Resolved
from thirdviewbench.cli import build_parser
from thirdviewbench.data.build.draft import census
from thirdviewbench.data.build.draft import cli as draft_cli
from thirdviewbench.data.build.draft import logs as logs_module
from thirdviewbench.data.build.draft.options import DoorError, Options
from thirdviewbench.data.build.draft.records import Report
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.build.draft.writer import report_path

# The logs door's line with its format and no source, for the pins that give the source themselves.
LOGS_ARGV_WITHOUT_SOURCE = [*PICKS_MODELS_ARGV, "--log-format", "claude-code"]

# A source name the folder rule refuses, the capitals and the space, whose text no refusal may repeat.
PLANTED_NAME = "Example Person"


def line(tmp_path: Path, *flags: str) -> list[str]:
    """A root draft line with the required flags and the ones given."""

    return [
        "root",
        "draft",
        "--out",
        str(tmp_path / "records.jsonl"),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        *flags,
    ]


def refused(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """The usage error a line ends on, exit 2, as stderr says it."""

    with pytest.raises(SystemExit) as refusal:
        args = build_parser().parse_args(argv)
        args.run(args)
    assert refusal.value.code == 2

    return capsys.readouterr().err


def test_a_source_outside_the_folder_rule_is_refused_by_the_flag_and_the_kind_never_the_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A --source root build could not write as a folder under sources/ is argparse's own refusal, naming the flag and the rule, the value given never on the line."""

    err = refused(
        line(
            tmp_path,
            str(LOG_A),
            *LOGS_ARGV_WITHOUT_SOURCE,
            "--source",
            PLANTED_NAME,
        ),
        capsys,
    )

    assert "argument --source: no source name: lowercase letters" in err
    assert PLANTED_NAME not in err


def test_the_source_is_required_with_session_logs_and_refused_under_the_picks_and_staging_doors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One door, one source: session logs read through a worker format need --source, since their records name no source of their own; a survey's picks and a staged tier name theirs, so the flag beside either is a usage error naming it."""

    missing = refused(line(tmp_path, str(LOG_A), *LOGS_ARGV_WITHOUT_SOURCE), capsys)
    assert "--source is required with session logs" in missing

    license_file = tmp_path / "LICENSE.md"
    license_file.write_text("An example license.\n", encoding="utf-8")
    picks = refused(
        line(
            tmp_path,
            *PICKS_MODELS_ARGV,
            "--picks",
            str(tmp_path),
            "--license",
            str(license_file),
            "--max-calls",
            "9",
            "--source",
            "reader",
        ),
        capsys,
    )
    assert "--source needs session logs" in picks

    staging = refused(
        line(
            tmp_path,
            str(tmp_path),
            *PICKS_MODELS_ARGV,
            "--log-format",
            "staging",
            "--source",
            "reader",
        ),
        capsys,
    )
    assert "--source: no source name under --log-format staging" in staging


def test_every_record_of_the_logs_door_is_under_the_source_the_flag_names_and_a_rerun_under_another_is_refused(
    tmp_path: Path,
) -> None:
    """The flag's value is the source everywhere the logs door writes one: every record's source block and the report's settings; a resume under another name would mix two sources in one file, so it is refused as other settings."""

    out = tmp_path / "records.jsonl"
    draft(options(out, source="example-tier"))

    records = records_of(out)
    assert [record.source.name for record in records] == ["example-tier"] * 2
    report = Report.model_validate_json(report_path(out).read_bytes())
    assert report.settings.source == "example-tier"

    with pytest.raises(ValueError, match="other settings, source"):
        draft(options(out, source="other-tier"))


def test_a_queues_line_with_no_logs_takes_no_source_at_the_options_own_boundary(
    tmp_path: Path,
) -> None:
    """The contract holds where the parser is not in front of it: a queues input with no personal log under it reads no session log, so a source given beside it is refused at Options, and none required, whatever reading the options carry."""

    out = tmp_path / "records.jsonl"

    with pytest.raises(DoorError, match="--source needs session logs"):
        options(out, paths=(), queues=QUEUES, source="reader")

    assert options(out, paths=(), queues=QUEUES).source is None


def list_given(path: Path, lines: list[str]) -> GivenFile:
    """A list file written at `path` with the lines given, as --log-list hands it on."""

    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")

    return GivenFile(str(path), Resolved(path.resolve()))


def test_a_log_folder_is_walked_once_in_path_order_and_a_folder_named_outright_is_refused_by_its_position(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The folder form is the flag's, never a path's shape.

    --log-folder yields the two sessions in path order, the same lines the logs named outright
    yield, the set's count said before the estimate and kept in the report; a folder named
    outright is refused by its position with the flag to use, before any call.
    """

    out = tmp_path / "records.jsonl"
    report = draft(options(out, paths=(), log_folder=folder_given(LOGS)))

    assert out.read_text(encoding="utf-8") == EXPECTED_RECORDS
    assert report.logs == 2
    err = capsys.readouterr().err
    assert err.index("set: 2 log(s)") < err.index("estimate: 2 session(s)")

    with pytest.raises(
        ValueError, match=r"^path 1: a folder; a folder of logs is --log-folder$"
    ):
        draft(
            options(tmp_path / "again.jsonl", paths=(LOGS,), scripts=FORBIDDEN_SCRIPTS)
        )


def test_a_log_list_names_one_log_per_line_and_a_line_that_is_no_regular_file_is_refused_by_its_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The list file is the chunk file the command now reads itself.

    One path per line, blank lines and lines opening with # passed over, a log named on the
    line and in the list read once, every entry stat'ed once per discovery; a line naming a
    folder or nothing is refused by the flag and the line's number, never the path, before
    any call.
    """

    out = tmp_path / "records.jsonl"
    listing = list_given(
        tmp_path / "logs.txt",
        ["# the two hand-written logs", "", str(LOG_A), str(LOG_B)],
    )
    stats = {"stat": 0}
    found = logs_module.found_at

    def counted(path: Path) -> object:
        stats["stat"] += 1
        return found(path)

    monkeypatch.setattr(logs_module, "found_at", counted)
    report = draft(options(out, paths=(LOG_A,), log_list=listing))

    assert out.read_text(encoding="utf-8") == EXPECTED_RECORDS
    assert report.logs == 2
    # One stat per entry, the set discovered once: the one log named outright at its turn, the two listed lines where the list is read.
    assert stats == {"stat": 3}

    broken = list_given(tmp_path / "broken.txt", [str(LOG_A), "", str(LOGS)])
    with pytest.raises(ValueError, match=r"^--log-list line 3: not a regular file$"):
        draft(
            options(
                tmp_path / "again.jsonl",
                paths=(),
                log_list=broken,
                scripts=FORBIDDEN_SCRIPTS,
            )
        )


def test_the_set_forms_are_one_door_chosen_by_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One door, four forms, each chosen by its flag.

    A folder or a list file needs session logs read through a worker format, so either beside
    --picks or under --log-format staging is a usage error naming it, the two together are one
    too, and the parser's own types refuse a file for the folder and a folder for the list,
    each by the flag and the kind.
    """

    license_file = tmp_path / "LICENSE.md"
    license_file.write_text("An example license.\n", encoding="utf-8")
    listing = tmp_path / "logs.txt"
    listing.write_text(f"{LOGS / 'a'}\n", encoding="utf-8")
    logs = ["--log-format", "claude-code", "--source", "reader"]
    picks = [
        "--picks",
        str(tmp_path),
        "--license",
        str(license_file),
        "--max-calls",
        "9",
    ]
    cases = [
        (
            [*PICKS_MODELS_ARGV, *picks, "--log-folder", str(LOGS)],
            "--log-folder needs session logs",
        ),
        (
            [
                *PICKS_MODELS_ARGV,
                *logs,
                "--log-folder",
                str(LOGS),
                "--log-list",
                str(listing),
            ],
            "--log-folder and --log-list: one of them",
        ),
        (
            [
                str(tmp_path),
                *PICKS_MODELS_ARGV,
                "--log-format",
                "staging",
                "--log-list",
                str(listing),
            ],
            "--log-list: no list of logs under --log-format staging",
        ),
        (
            [*PICKS_MODELS_ARGV, *logs, "--log-folder", str(listing)],
            "argument --log-folder: not a folder",
        ),
        (
            [*PICKS_MODELS_ARGV, *logs, "--log-list", str(LOGS)],
            "argument --log-list: not a file",
        ),
    ]
    for flags, words in cases:
        assert words in refused(line(tmp_path, *flags), capsys), words


def test_the_set_is_discovered_once_for_both_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The census and the writing pass walk one list of logs: the discovery runs once per run, so a log that appears between the two passes is no session of the run and the count said is the count drafted from."""

    calls: list[int] = []
    discovered = census.set_logs

    def counted(*args: object, **kwargs: object) -> object:
        found = discovered(*args, **kwargs)
        calls.append(len(found))
        return found

    monkeypatch.setattr(census, "set_logs", counted)
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), log_folder=folder_given(LOGS)))

    assert calls == [2]


@pytest.mark.parametrize("form", ["named outright", "the folder", "the list file"])
def test_a_queues_line_takes_relay_patterns_with_logs_given_by_any_form_and_refuses_them_with_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    form: str,
) -> None:
    """Under --queues the question "are session logs given" has one answer across the three raw forms: --relay-patterns passes the door with logs given by any of them and is refused by its flag with none."""

    taken: list[Options] = []

    def stand_in_plan(given: Options) -> Report:
        taken.append(given)
        return Report.model_validate_json(EXPECTED_REPORT)

    monkeypatch.setattr(draft_cli, "plan", stand_in_plan)
    patterns = tmp_path / "patterns.json"
    patterns.write_text('[{"match": "starts", "text": "x"}]', encoding="utf-8")
    listing = tmp_path / "logs.txt"
    listing.write_text(f"{LOG_A}\n{LOG_B}\n", encoding="utf-8")
    logs = ["--log-format", "claude-code", "--source", "reader"]
    queued = ["--queues", str(QUEUES), "--relay-patterns", str(patterns), "--dry-run"]
    forms = {
        "named outright": [str(LOG_A), str(LOG_B)],
        "the folder": ["--log-folder", str(LOGS)],
        "the list file": ["--log-list", str(listing)],
    }

    args = build_parser().parse_args(
        line(tmp_path, *PICKS_MODELS_ARGV, *logs, *forms[form], *queued)
    )
    args.run(args)
    (given,) = taken
    assert given.reading is not None and given.reading.relay_patterns is not None

    none = refused(line(tmp_path, *PICKS_MODELS_ARGV, *queued), capsys)
    assert "--relay-patterns needs session logs" in none


def test_a_relative_list_line_is_under_the_lists_own_folder_never_the_process_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A list travels with its folder: a relative line names the log beside the list, and a file of the same name at the process cwd, the control, is never read."""

    folder = tmp_path / "set"
    folder.mkdir()
    shutil.copy(LOG_A, folder / "one.jsonl")
    listing = list_given(folder / "logs.txt", ["one.jsonl"])
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "one.jsonl").write_text("", encoding="utf-8")
    monkeypatch.chdir(elsewhere)
    out = tmp_path / "records.jsonl"

    report = draft(options(out, paths=(), log_list=listing))

    assert (report.logs, report.kept) == (1, [UPSTREAM_A])


def test_a_missing_path_named_outright_is_refused_up_front_by_its_position_as_a_list_line_is(
    tmp_path: Path,
) -> None:
    """One rule for every entry of the set: a path named outright with nothing at it is refused by its position before any call and before the report, as a list line naming it is refused by its number."""

    out = tmp_path / "records.jsonl"
    missing = tmp_path / "missing.jsonl"

    with pytest.raises(ValueError, match=r"^path 2: not a regular file$"):
        draft(options(out, paths=(LOG_A, missing), scripts=FORBIDDEN_SCRIPTS))

    broken = list_given(tmp_path / "broken.txt", [str(missing)])
    with pytest.raises(ValueError, match=r"^--log-list line 1: not a regular file$"):
        draft(options(out, paths=(), log_list=broken, scripts=FORBIDDEN_SCRIPTS))
    assert not report_path(out).exists()


def test_a_missing_path_named_outright_is_refused_before_a_missing_list_line(
    tmp_path: Path,
) -> None:
    """The set is refused in walk order, the paths named outright before the list's lines: with nothing at path 1 and nothing at the list's one line, the refusal names path 1, the first entry the walk would number, never the line."""

    out = tmp_path / "records.jsonl"
    missing = tmp_path / "missing.jsonl"
    broken = list_given(tmp_path / "broken.txt", [str(missing)])

    with pytest.raises(ValueError, match=r"^path 1: not a regular file$"):
        draft(
            options(out, paths=(missing,), log_list=broken, scripts=FORBIDDEN_SCRIPTS)
        )


def test_a_path_no_system_call_takes_is_refused_by_its_place_like_a_missing_file(
    tmp_path: Path,
) -> None:
    """A list line or a path named outright holding a NUL byte reaches no stat: it is no regular file, refused by the flag and the line, or by the path's position, never by the interpreter's own words."""

    out = tmp_path / "records.jsonl"
    broken = list_given(tmp_path / "broken.txt", [str(LOG_A), "nul\0byte"])
    with pytest.raises(ValueError, match=r"^--log-list line 2: not a regular file$"):
        draft(options(out, paths=(), log_list=broken, scripts=FORBIDDEN_SCRIPTS))

    with pytest.raises(ValueError, match=r"^path 1: not a regular file$"):
        draft(options(out, paths=(Path("nul\0byte"),), scripts=FORBIDDEN_SCRIPTS))


def test_a_resume_credits_no_record_of_another_source(tmp_path: Path) -> None:
    """The report beside a records file vouches for the run that wrote the report, not for the lines.

    A second source's report copied beside a first source's records must not let a resume under
    the second source credit the first's lines by hash; the record is refused by line and field
    before anything is counted or kept.
    """

    first = tmp_path / "first" / "records.jsonl"
    first.parent.mkdir()
    draft(options(first, source="source-a"))
    second = tmp_path / "second" / "records.jsonl"
    second.parent.mkdir()
    draft(options(second, source="source-b"))
    shutil.copy(report_path(second), report_path(first))

    with pytest.raises(
        ValueError,
        match=r"^records\.jsonl: line 1: source: another source than --source names: a new --out$",
    ):
        draft(options(first, source="source-b", scripts=FORBIDDEN_SCRIPTS))


@pytest.mark.parametrize("given", ["Example Person", "a" * 65])
def test_a_source_outside_the_folder_rule_is_refused_at_the_options_own_boundary(
    tmp_path: Path, given: str
) -> None:
    """The folder rule holds where the parser is not in front of it.

    A source with capitals, a space or past 64 characters is refused by the flag and the rule's
    fixed words, the text given never in them, as the name is made: the name's own ValueError,
    no door rule's.
    """

    with pytest.raises(
        ValueError, match=r"^--source: no source name: lowercase letters"
    ) as refusal:
        options(tmp_path / "records.jsonl", source=given)

    assert (type(refusal.value), given in str(refusal.value)) == (ValueError, False)


def test_a_name_given_as_a_bare_str_is_refused_at_the_options_own_boundary(
    tmp_path: Path,
) -> None:
    """Options holds a source as FolderName alone, the type made by parsing under the folder rule: a bare str in the field, which no parse held, is refused by the flag, so an unparsed name cannot sit in a run's options."""

    with pytest.raises(TypeError, match=r"^--source: a FolderName"):
        replace(options(tmp_path / "records.jsonl"), source="reader")


def test_the_source_parser_is_the_rule_registered_by_its_own_name() -> None:
    """The name root check holds to the folder rule is parsed by a function the parser registers directly, so the refusal census reads it by its own name; it refuses by its role and the rule, never the text."""

    assert draft_cli.source_name("reader") == "reader"
    with pytest.raises(
        argparse.ArgumentTypeError, match=r"^no source name: lowercase letters"
    ):
        draft_cli.source_name("Bad Name")

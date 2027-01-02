"""thirdviewbench audit report over several sets side by side: a column group per run in every block, the one-set form as before, the spread across a set's runs, and the refusals a set of unlike runs or a mixed command line meets."""

import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest
from helpers.audit import QUESTIONS, QUESTIONS_FILE

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.calibration import FigureReason, Report, VersionReport
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.data.audit.call.classify import shipped as classify_prompts
from thirdviewbench.data.audit.call.questions import names_of
from thirdviewbench.data.audit.report import (
    CHOSEN_WIDTH,
    COUNT_WIDTH,
    PRECISION_WIDTH,
    RATE_WIDTH,
    REFUSED_WIDTH,
    THRESHOLDS,
    columns_of,
    overall_f1,
    spread_of,
)
from thirdviewbench.workers import PACKAGE

DATA = PACKAGE / "tests" / "data" / "calibration"
RECORDS = DATA / "records.jsonl"

# The questions file every record of the data was asked under: the tests' set.
SHA = QUESTIONS.sha256

# The prompts file the calibration data's runs were asked under, prompts/classify.yaml, as its counts.json names it.
PROMPTS_SHA = classify_prompts().sha256
UNITS = DATA / "units.jsonl"
EXPECTED_TABLE = (DATA / "report.txt").read_text(encoding="utf-8")
EXPECTED_JSON = (DATA / "report.json").read_text(encoding="utf-8")

# The first record's probability of the reply class as written, 0.95, and the two it is lowered to for two more runs of the same set: under 0.7 and under 0.9, so the runs part at 0.7 and 0.9 and agree at 0.5.
LOWERED = (0.6, 0.8)

# The spread of the overall f1 across the three runs, by hand. At 0.7 the first run's 1.0000 stands against the run lowered under it, 0.6667, where the first record's positive falls below
# the threshold; at 0.9 and 0.95 the lowered runs reach no unit, so the first run's figure stands alone.
SPREAD_AT_07 = 0.3333

# The question rows of the table, by the name each opens with: the overall, the ten leaves, and the two choice questions' class rows.
ROWS = (
    "pushback ",
    "too_long ",
    "said_twice ",
    "wrong_device ",
    "too_dense ",
    "in_pieces ",
    "point_last ",
    "hard_words ",
    "unmarked_guess ",
    "many_questions ",
    "restated_rule ",
    "object=",
    "fixed_after=",
)

# Two runs over 41 positives and 7 negatives, by their true and false positives: find f1s of 76/86 and 70/82, which differ by 0.0301 as computed and by 0.0300 once each is rounded, the one side and the other of the loop's limit.
BOUNDARY_UNITS = (41, 7)
BOUNDARY_RUNS = ((38, 7), (35, 6))
BOUNDARY_SESSION = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"


def reported(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[str, str]:
    """One run of the report command: what it printed and what it wrote to stderr."""

    args = build_parser().parse_args(
        ["audit", "report", "--questions", str(QUESTIONS_FILE), *argv]
    )
    args.run(args)
    captured = capsys.readouterr()

    return captured.out, captured.err


def set_flags(*runs: tuple[str, Path, Path]) -> list[str]:
    """The --set flags for the runs, each a name, a records file and a units file."""

    return [
        flag
        for name, records, units in runs
        for flag in ("--set", name, str(records), str(units))
    ]


def with_reply_probability(text: str, value: float) -> str:
    """The records with the first one's object question putting `value` on the reply class, the class still chosen."""

    first, rest = text.split("\n", 1)
    record = json.loads(first)
    record["find"]["answers"]["object"]["probabilities"]["reply"] = value

    return json.dumps(record) + "\n" + rest


def beside(records: Path) -> Path:
    """The records file with the data's run record copied beside it, as the audit leaves them."""

    shutil.copyfile(DATA / "counts.json", records.with_name("counts.json"))

    return records


def three_runs(tmp_path: Path) -> list[Path]:
    """The records as written and twice with the first record's reply probability lowered, three runs of one set."""

    text = RECORDS.read_text(encoding="utf-8")
    runs = [RECORDS]
    for value in LOWERED:
        path = tmp_path / f"run-{value}" / "records.jsonl"
        path.parent.mkdir()
        path.write_text(with_reply_probability(text, value), encoding="utf-8")
        runs.append(beside(path))

    return runs


def by_version(report: Report) -> dict[tuple[str, str], list[VersionReport]]:
    """The report's blocks per version, the runs in order under each."""

    groups: dict[tuple[str, str], list[VersionReport]] = {}
    for block in report.versions:
        key = (block.tokenizer, block.reader_rule)
        groups.setdefault(key, []).append(block)

    return groups


def single_table(
    records: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> str:
    """The one-set table over `records`, the run's own figures to read a group against."""

    out = tmp_path / "single.json"
    table, _ = reported(
        [str(records), "--units", str(UNITS), "--out", str(out)], capsys
    )

    return table


def rows_of(table: str, prefixes: tuple[str, ...]) -> list[str]:
    """The table's lines opening with one of `prefixes`, in order."""

    return [line for line in table.splitlines() if line.startswith(prefixes)]


def questions_header(lines: Sequence[str]) -> str:
    """The questions table's header among the table's lines: the one opening with the question column over the yes column, not a version's header."""

    return next(
        line for line in lines if line.startswith("question ") and " yes " in line
    )


@pytest.mark.parametrize("count", [2, 3], ids=["two sets", "three sets"])
def test_several_sets_print_every_block_with_a_column_group_per_set(
    count: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every row of the questions table carries one group of cells per set, adjacent in the command line's order under a line of the sets' names, each group that set's own figures, and a third set is one more group under the same code.

    The sets read records that differ, the first record's reply probability lowered per set, so
    a group filled from another set's figures would show against that set's one-set table.
    """

    names = ["tune", "holdout", "synthetic"][:count]
    records = three_runs(tmp_path)[:count]
    out = tmp_path / "report.json"
    flags = set_flags(*zip(names, records, [UNITS] * count, strict=True))

    table, _ = reported([*flags, "--out", str(out)], capsys)
    singles = [single_table(path, tmp_path, capsys) for path in records]

    report = Report.model_validate_json(out.read_text(encoding="utf-8"))
    columns = columns_of(report, names_of(QUESTIONS.texts))
    lines = table.splitlines()
    names_width = columns.question
    group = (
        2 * COUNT_WIDTH
        + REFUSED_WIDTH
        + CHOSEN_WIDTH
        + PRECISION_WIDTH
        + RATE_WIDTH * 4
    )

    assert lines[:count] == [
        f"set {name}: units 7, sha256 {report.sets[0].units_sha256}, recorded 6, missing 1"
        for name in names
    ]
    assert [run.name for run in report.sets] == names
    assert [block.set for block in report.versions] == names * 2

    header = questions_header(lines)
    assert lines[lines.index(header) - 1] == " " * names_width + "".join(
        f"{name:>{group}}" for name in names
    )
    single_header = questions_header(singles[0].splitlines())
    assert header == single_header + single_header[names_width:] * (count - 1)

    for index, single in enumerate(singles):
        own = slice(names_width + group * index, names_width + group * (index + 1))
        assert [
            row[:names_width] + row[own] for row in rows_of(table, ROWS)
        ] == rows_of(single, ROWS)
        assert [
            line
            for line in lines
            if line.startswith(f"mean leaf pr-auc, {names[index]}:")
        ] == [
            line.replace("mean leaf pr-auc:", f"mean leaf pr-auc, {names[index]}:")
            for line in rows_of(single, ("mean leaf pr-auc",))
        ]

    assert all(len(row) == names_width + group * count for row in rows_of(table, ROWS))
    assert not any(line.startswith("spread") for line in lines)


def test_a_version_carried_by_one_run_keeps_its_labels_in_a_report_of_several(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whether a block shows its runs' labels is the report's run count, not the version's: two sets under different reader rules give blocks one run carries, each still labelled over its one group.

    The label stands in the block's header and under its mean line, so every block names its
    owner.
    """

    lines = RECORDS.read_text(encoding="utf-8").split("\n")
    lines[0] = lines[0].replace(
        '"reader_rule": "2026-12-26.1"', '"reader_rule": "2000-01-01.1"', 1
    )
    other = beside(tmp_path / "other.jsonl")
    other.write_text("\n".join(lines), encoding="utf-8")
    out = tmp_path / "report.json"

    table, _ = reported(
        [
            *set_flags(("tune", RECORDS, UNITS), ("holdout", other, UNITS)),
            "--out",
            str(out),
        ],
        capsys,
    )

    report = Report.model_validate_json(out.read_text(encoding="utf-8"))
    columns = columns_of(report, names_of(QUESTIONS.texts))
    group = (
        2 * COUNT_WIDTH
        + REFUSED_WIDTH
        + CHOSEN_WIDTH
        + PRECISION_WIDTH
        + RATE_WIDTH * 4
    )
    printed = table.splitlines()
    moved = (
        f", sha256 {SHA}, prompts file sha256 {PROMPTS_SHA}, tokenizer words, "
        "reader rule earlier, recorded 1 "
        f"(holdout), question texts {report.versions[-1].question_texts.find} characters"
    )
    alone = next(number for number, line in enumerate(printed) if line.endswith(moved))
    headers = [line for line in printed if line.startswith("questions file ")]

    assert [(block.set, block.reader_rule) for block in report.versions][-1] == (
        "holdout",
        "2000-01-01.1",
    )
    assert printed[alone + 2] == " " * columns.question + f"{'holdout':>{group}}"
    assert printed[alone + 3].startswith("question ")
    assert any(
        line.startswith("mean leaf pr-auc, holdout:") for line in printed[alone:]
    )
    assert headers[0].startswith(
        f"questions file 1 of the report, sha256 {SHA}, prompts file sha256 "
        f"{PROMPTS_SHA}, tokenizer words, "
        "reader rule earlier, recorded 4 (tune), 3 (holdout)"
    )


def test_one_set_under_set_prints_the_one_set_table_and_the_one_set_form_names_the_records_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One set is the one-set case of the same shape: given as --set it prints the one-set table unchanged, with no name line, and given as the records file with --units it is named after the records file in the JSON, which the table never shows."""

    out = tmp_path / "report.json"
    table, _ = reported(
        [*set_flags(("tune", RECORDS, UNITS)), "--out", str(out)], capsys
    )
    named = Report.model_validate_json(out.read_text(encoding="utf-8"))

    positional, _ = reported(
        [str(RECORDS), "--units", str(UNITS), "--out", str(out)], capsys
    )
    by_file = Report.model_validate_json(out.read_text(encoding="utf-8"))

    assert (table, positional) == (EXPECTED_TABLE, EXPECTED_TABLE)
    assert [(run.name, run.run) for run in named.sets] == [("tune", 1)]
    assert [(run.name, run.run) for run in by_file.sets] == [("records", 1)]
    assert {block.set for block in by_file.versions} == {"records"}
    assert all(block.spread is None for block in named.versions + by_file.versions)


def test_three_runs_of_one_set_carry_the_spread_of_their_figures_and_one_run_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three runs of one set, the same units file and versions, carry on each block the spread of the overall f1 across them, per threshold, the most minus the least over the runs that have the figure, None under two.

    The spread is read against the three single-run reports' figures recomputed before rounding,
    so a spread read off rounded figures would show, and the 0.7 value and the runs at 0.9 are
    also pinned by hand. The spread line prints once per set under the block, and a set run once
    prints none and carries None.
    """

    runs = three_runs(tmp_path)
    out = tmp_path / "report.json"
    singles = []
    for records in runs:
        reported([str(records), "--units", str(UNITS), "--out", str(out)], capsys)
        singles.append(Report.model_validate_json(out.read_text(encoding="utf-8")))

    flags = set_flags(*(("tune", records, UNITS) for records in runs))
    table, _ = reported([*flags, "--out", str(out)], capsys)
    report = Report.model_validate_json(out.read_text(encoding="utf-8"))

    for key, blocks in by_version(report).items():
        single_blocks = [by_version(single)[key][0] for single in singles]
        spreads = [block.spread for block in blocks]
        assert all(spread == spreads[0] for spread in spreads)
        spread = spreads[0]
        assert spread is not None
        assert spread.runs == 3

        figures = [
            [overall_f1(block, threshold) for threshold in THRESHOLDS]
            for block in single_blocks
        ]
        for index, rate in enumerate(spread.overall_f1):
            values = [run[index] for run in figures if run[index] is not None]
            expected = round(max(values) - min(values), 4) if len(values) >= 2 else None
            assert (rate.runs, rate.spread) == (len(values), expected)

    first = by_version(report)[("words", "2026-12-26.1")][0]
    assert first.spread is not None
    assert [
        (rate.threshold, rate.runs, rate.spread) for rate in first.spread.overall_f1
    ] == [
        (0.5, 3, 0.0),
        (0.7, 3, SPREAD_AT_07),
        (0.9, 1, None),
        (0.95, 1, None),
    ]
    assert (
        f"spread, tune over 3 runs, overall f1: @0.5 0.0000 over 3 @0.7 {SPREAD_AT_07:.4f} over 3 "
        "@0.9 - over 1 @0.95 - over 1\n"
    ) in table
    # Once per block some run has records under: the third version has none in any run, so its header stands alone.
    assert table.count("spread, tune over 3 runs, overall f1:") == 2
    assert [run.run for run in report.sets] == [1, 2, 3]
    assert "set tune run 2: units 7" in table


def test_a_spread_is_read_from_the_unrounded_figures_and_rounded_once() -> None:
    """Two runs whose f1s are 38/43 and 35/41 differ by 0.0301 before rounding and by 0.0300 after it, the one side and the other of the loop's limit: the spread is read from the figures as computed and rounded once, so it lands at 0.0301."""

    figures = [[38 / 43, None, 1.0, 0.5], [35 / 41, 0.5, None, 0.5]]

    spreads = spread_of(figures, THRESHOLDS)

    assert [(rate.threshold, rate.runs, rate.spread) for rate in spreads] == [
        (0.5, 2, 0.0301),
        (0.7, 1, None),
        (0.9, 1, None),
        (0.95, 2, 0.0),
    ]
    assert round(round(38 / 43, 4) - round(35 / 41, 4), 4) == 0.03


def boundary_uuid(index: int) -> str:
    """The uuid of the boundary set's unit `index`, in the shape the contract holds a unit's ids to."""

    return f"0d0d{index:04x}-0000-4000-8000-000000000000"


def boundary_set(tmp_path: Path) -> tuple[list[Path], Path]:
    """The two runs' records files and their units file: each unit a copy of the first record where the route said the reply and of the third where it said none, the find call alone, the units in the file's order with the positives first."""

    lines = RECORDS.read_text(encoding="utf-8").splitlines()
    said_reply = json.loads(lines[0])
    said_none = json.loads(lines[2])
    positives, negatives = BOUNDARY_UNITS

    units = tmp_path / "units.jsonl"
    units.write_text(
        "".join(
            json.dumps(
                {
                    "session": BOUNDARY_SESSION,
                    "uuid": boundary_uuid(index),
                    "label": "positive" if index < positives else "negative",
                    "leaves": ["too_long"] if index < positives else [],
                    "choices": {"object": "reply", "fixed_after": "yes"}
                    if index < positives
                    else {"object": "none"},
                }
            )
            + "\n"
            for index in range(positives + negatives)
        ),
        encoding="utf-8",
    )

    runs = []
    for number, (true_positives, false_positives) in enumerate(BOUNDARY_RUNS, 1):
        records = tmp_path / f"run-{number}" / "records.jsonl"
        records.parent.mkdir()
        lines_out = []
        for index in range(positives + negatives):
            said_yes = (
                index < true_positives
                if index < positives
                else index - positives < false_positives
            )
            record = {**(said_reply if said_yes else said_none)}
            record["session_id"] = BOUNDARY_SESSION
            record["uuid"] = boundary_uuid(index)
            lines_out.append(json.dumps(record))
        records.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
        runs.append(beside(records))

    return runs, units


def test_the_report_spreads_the_figures_as_computed_where_the_rounded_ones_meet_the_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Through the report itself, two runs whose f1s round to 0.8837 and 0.8537 carry a spread of 0.0301, the figures as computed, where a spread read off the rounded block figures would print 0.0300 and miss the loop's limit of 0.03.

    The figure is carried in the JSON and in the table's spread line.
    """

    runs, units = boundary_set(tmp_path)
    out = tmp_path / "report.json"

    table, _ = reported(
        [
            *set_flags(*(("boundary", records, units) for records in runs)),
            "--out",
            str(out),
        ],
        capsys,
    )

    report = Report.model_validate_json(out.read_text(encoding="utf-8"))
    blocks = report.versions
    assert [round(overall_f1(block, 0.5), 4) for block in blocks] == [0.8837, 0.8537]
    assert all(
        [(rate.threshold, rate.runs, rate.spread) for rate in block.spread.overall_f1]
        == [(threshold, 2, 0.0301) for threshold in THRESHOLDS]
        for block in blocks
        if block.spread is not None
    )
    assert all(block.spread is not None for block in blocks)
    assert "spread, boundary over 2 runs, overall f1: @0.5 0.0301 over 2 " in table


def test_a_run_of_a_set_unlike_its_first_is_refused_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A later run of a set under other versions, or against another units file, would spread figures of two sets: each is refused naming the set, the run and both sides, and nothing is written."""

    lines = RECORDS.read_text(encoding="utf-8").split("\n")
    lines[0] = lines[0].replace(
        '"reader_rule": "2026-12-26.1"', '"reader_rule": "2000-01-01.1"', 1
    )
    other_version = beside(tmp_path / "other-version.jsonl")
    other_version.write_text("\n".join(lines), encoding="utf-8")
    other_units = tmp_path / "other-units.jsonl"
    other_units.write_text(
        "".join(UNITS.read_text(encoding="utf-8").splitlines(keepends=True)[1:]),
        encoding="utf-8",
    )
    out = tmp_path / "report.json"

    with pytest.raises(SystemExit) as versions:
        reported(
            [
                *set_flags(("tune", RECORDS, UNITS), ("tune", other_version, UNITS)),
                "--out",
                str(out),
            ],
            capsys,
        )

    with pytest.raises(SystemExit) as units:
        reported(
            [
                *set_flags(("tune", RECORDS, UNITS), ("tune", RECORDS, other_units)),
                "--out",
                str(out),
            ],
            capsys,
        )

    assert str(versions.value) == (
        "audit report: set tune run 2: its records carry other versions than run 1's: the "
        "runs of a set share their versions"
    )
    assert str(units.value) == (
        "audit report: set tune run 2: reads another units file than run 1: the runs of a "
        "set share one units file"
    )
    assert not out.exists()


@pytest.mark.parametrize(
    ("argv", "reason"),
    [
        (
            ["--set", "tune", "{records}", "{units}"],
            "--out: several sets write their report where --out says",
        ),
        (
            ["{records}", "--set", "tune", "{records}", "{units}", "--out", "{out}"],
            "--set names its own records and units",
        ),
        (
            ["--units", "{units}", "--out", "{out}"],
            "a records file with --units, or one --set or more",
        ),
        (["{records}", "--out", "{out}"], "the records file needs --units"),
        (
            ["--set", "tune", "{records}", "{missing}", "--out", "{out}"],
            "not a file",
        ),
        (
            ["--set", "tune", "{records}", "{copy}", "--out", "{copy}"],
            "names an input of the report",
        ),
        (
            ["--set", "tune", "{records}", "{bad_units}", "--out", "{out}"],
            "--set tune: ",
        ),
        (
            ["--set", "", "{records}", "{units}", "--out", "{out}"],
            "--set: a set's NAME is a word, not blank",
        ),
        (
            ["--set", "  ", "{records}", "{units}", "--out", "{out}"],
            "--set: a set's NAME is a word, not blank",
        ),
    ],
    ids=[
        "several sets without --out",
        "the records beside --set",
        "--units without the records",
        "the records without --units",
        "a --set naming a missing file",
        "--out at a set's units file",
        "a set's units file outside the contract",
        "an empty set name",
        "a blank set name",
    ],
)
def test_the_command_line_refuses_a_mixed_or_incomplete_set_form_before_any_read(
    argv: list[str], reason: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The two forms are one set as the records file with --units, or sets as --set, never mixed or half given, and the guards over --out and the inputs hold for every set's files.

    Each fault is refused at the usage exit, named, with nothing written.
    """

    out = tmp_path / "report.json"
    bad_units = tmp_path / "bad-units.jsonl"
    bad_units.write_text("not a unit\n", encoding="utf-8")
    copy = tmp_path / "units.jsonl"
    copy.write_bytes(UNITS.read_bytes())
    filled = [
        arg.format(
            records=RECORDS,
            units=UNITS,
            out=out,
            missing=tmp_path / "none.jsonl",
            bad_units=bad_units,
            copy=copy,
        )
        for arg in argv
    ]

    with pytest.raises(SystemExit) as refusal:
        reported(filled, capsys)

    assert (refusal.value.code, reason in capsys.readouterr().err) == (2, True)
    assert not out.exists()


def report_json(**changes: object) -> dict[str, object]:
    """The expected one-set report as a dict, with top-level fields changed."""

    return {**json.loads(EXPECTED_JSON), **changes}


@pytest.mark.parametrize(
    ("case", "place", "reason"),
    [
        ("a run listed twice", "sets.1", FigureReason.RUN_LISTED_TWICE),
        (
            "a block of an unlisted run",
            "versions.0",
            FigureReason.BLOCK_OF_UNLISTED_RUN,
        ),
        (
            "a figure over more runs than the set has",
            "versions.0.spread",
            FigureReason.RUNS_PAST_THE_SET,
        ),
    ],
)
def test_the_report_contract_refuses_a_run_listed_twice_a_stray_block_a_blank_name_and_a_spread_past_its_runs(
    case: str, place: str, reason: FigureReason
) -> None:
    """A writer that listed a run twice, wrote a block for a run it did not list, named a set with nothing, or spread a figure over more runs than the set has would land as a plausible report; the contract refuses each where the schema alone could not."""

    base = report_json()
    sets = base["sets"]
    versions = base["versions"]
    changed = {
        "a run listed twice": report_json(sets=[*sets, *sets]),
        "a block of an unlisted run": report_json(
            versions=[{**versions[0], "set": "elsewhere"}, *versions[1:]]
        ),
        "a figure over more runs than the set has": report_json(
            versions=[
                {
                    **versions[0],
                    "spread": {
                        "runs": 2,
                        "overall_f1": [
                            {"threshold": 0.5, "runs": 3, "spread": 0.0},
                            {"threshold": 0.7, "runs": 1, "spread": None},
                            {"threshold": 0.9, "runs": 1, "spread": None},
                            {"threshold": 0.95, "runs": 1, "spread": None},
                        ],
                    },
                },
                *versions[1:],
            ]
        ),
    }[case]

    with pytest.raises(RefusalError) as refusal:
        Report.model_validate(changed)

    assert refusal.value.kinds() == [("value_error", reason)]
    assert refusal.value.problems() == [f"{place}: {reason}"]

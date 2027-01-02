"""The audit report's average precision: the threshold-free figure beside the rates, pinned by hand on small sets and through the report over the hand-written records.

The ranking's rules each against their mutation: tied scores one step, so neither the optimistic
nor the pessimistic order; a refused or missing unit one step below every answered one, so a
missed positive lowers the figure where a refused negative costs nothing; None with no positive
unit; the sum of precisions at the steps where recall rises, so no one threshold's figure; the
macro mean over the leaves with a figure, rounded once; and the thresholds the rates are read at
as a report option.
"""

import re
from pathlib import Path

import pytest
from helpers.audit import QUESTIONS, QUESTIONS_FILE

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.calibration import (
    FigureReason,
    MeanAveragePrecision,
    QuestionReport,
    Report,
)
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.data.audit.call.questions import names_of
from thirdviewbench.data.audit.records.records import read_records
from thirdviewbench.data.audit.report import (
    Scores,
    SetRun,
    average_precision,
    question_report,
    rates_of,
    report_of,
    run_beside,
    table_of,
)
from thirdviewbench.data.audit.walk.units import read_units
from thirdviewbench.workers import PACKAGE

# The tests' set's names, which the table prints a stored question or class by.
NAMES = names_of(QUESTIONS.texts)

DATA = PACKAGE / "tests" / "data" / "calibration"
RECORDS = read_records(DATA / "records.jsonl")
UNITS = read_units(DATA / "units.jsonl")
AUDIT = run_beside(DATA / "records.jsonl")
TABLE = (DATA / "report.txt").read_text(encoding="utf-8")

# Two positives and two negatives apart in score: the figure the rates at any one threshold never give.
SPREAD = [(True, 0.9), (False, 0.6), (True, 0.4), (False, 0.2)]


def question(report: Report, name: str, block: int = 0) -> QuestionReport:
    """One yes-or-no question's row of one block."""

    found = next(q for q in report.versions[block].questions if q.name == name)
    assert isinstance(found, QuestionReport)

    return found


@pytest.mark.parametrize(
    ("ranked", "below", "expected"),
    [
        ([(True, 0.8), (True, 0.8), (False, 0.8)], [], 2 / 3),
        ([(False, 0.8), (True, 0.8), (True, 0.8)], [], 2 / 3),
        ([(True, 0.9), (False, 0.5)], [True], 0.5 + 0.5 * 2 / 3),
        ([(True, 0.9), (False, 0.5)], [False], 1.0),
        ([(True, 0.9), (True, 0.0)], [False], 1.0),
        ([(False, 0.9)], [True], 0.5),
        ([], [True], 1.0),
        ([(False, 0.9)], [], None),
        ([], [False], None),
        ([], [], None),
        (SPREAD, [], 0.5 + 0.5 * 2 / 3),
        (list(reversed(SPREAD)), [], 0.5 + 0.5 * 2 / 3),
    ],
    ids=[
        "a three-way tie at the top is one step at two thirds",
        "the same tie given in another order",
        "a positive below all lowers the figure",
        "a negative below all costs nothing",
        "a positive at zero ranks above the units below all",
        "a positive below all under one negative is a half",
        "a positive below all and nothing ranked is one",
        "no positive ranked",
        "no positive below",
        "nothing at all",
        "two positives and two negatives apart",
        "the same four given in reverse",
    ],
)
def test_the_average_precision_sums_the_precision_at_each_step_where_recall_rises_ties_one_step_the_unranked_below_all(
    ranked: list[tuple[bool, float]], below: list[bool], expected: float | None
) -> None:
    """The average precision is the sum, over the steps holding a positive, of the step's share of all positives times the precision through that step; None when no unit is a positive.

    Each distinct probability is one step and the unranked units one step below every ranked one.

    The three-way tie at the top gives two thirds, where the optimistic order gives one and the
    pessimistic seven twelfths; a positive below all lowers the figure where a negative there
    costs nothing, and a positive scored zero ranks above them both; the input's order changes
    nothing.
    """

    found = average_precision(ranked, below)

    if expected is None:
        assert found is None
    else:
        assert found == pytest.approx(expected)


@pytest.mark.parametrize("positives", [10, 11, 12])
def test_the_average_precision_of_a_perfect_ranking_is_exactly_one_however_many_positives(
    positives: int,
) -> None:
    """A perfect ranking of n positives scored 1/n to n/n sums n shares of 1/n: exactly one, which the contract's upper bound takes; a float sum of eleven elevenths lands past one and the report would refuse its own row."""

    ranked = [(True, k / positives) for k in range(1, positives + 1)]
    scores = Scores(rated=list(ranked), ranked=ranked, below=[], refusals=0)

    precision = average_precision(ranked, [])
    row = question_report("x", scores, precision, [0.5])

    assert (precision, row.average_precision) == (1.0, 1.0)


def test_the_average_precision_is_no_one_thresholds_figure() -> None:
    """Two positives and two negatives apart in score give an average precision of five sixths, which is none of the recall, precision or f1 at any threshold the rates are read at: a figure computed at one threshold would land on one of those."""

    precision = average_precision(SPREAD, [])
    assert precision is not None

    figures = {
        figure
        for threshold in (0.5, 0.7, 0.9, 0.95, 0.3, 0.1)
        for rates in [
            rates_of(
                [(truth, score >= threshold) for truth, score in SPREAD], threshold
            )
        ]
        for figure in (rates.recall, rates.precision, rates.f1)
        if figure is not None
    }

    assert round(precision, 4) == 0.8333
    assert round(precision, 4) not in {round(figure, 4) for figure in figures}


def test_the_report_carries_the_average_precision_per_row_and_the_macro_mean_as_computed_by_hand() -> (
    None
):
    """Over the hand-written records, each pushback and leaf row carries its average precision and each block the macro mean over its leaves with one, in the JSON and in the table.

    By hand, first block: the pushback ranks the two positives first, 1.0, too_long has the
    third unit's false alarm at 0.6 between the positives at 0.8 and 0.5, 0.8333, the restated
    rule 1.0, so the macro mean is 0.9167 over two. Second block: the pushback ranks the
    negative at 0.7 above the positive at 0.5, 0.5. A leaf with no positive is a dash.
    """

    report = report_of([SetRun("calibration", 1, RECORDS, UNITS, AUDIT)])

    by_hand = {
        "pushback": 1.0,
        "too_long": 0.8333,
        "restated_rule": 1.0,
        "said_twice": None,
    }
    assert {key: question(report, key).average_precision for key in by_hand} == by_hand
    assert question(report, "pushback", 1).average_precision == 0.5
    assert [block.mean_average_precision for block in report.versions] == [
        MeanAveragePrecision(leaves=2, mean=0.9167),
        MeanAveragePrecision(leaves=1, mean=1.0),
    ]
    assert table_of(report, NAMES) == TABLE
    assert "mean leaf pr-auc: 0.9167 over 2\n" in TABLE
    assert "mean leaf pr-auc: 1.0000 over 1\n" in TABLE
    assert re.search(
        r"^too_long\s+2\s+1\s+1\s+-\s+0\.8333\s+1\.0000/0\.6667/0\.8000 1/0",
        TABLE,
        re.MULTILINE,
    )
    assert re.search(r"^said_twice\s+0!\s+3\s+1\s+-\s+-\s+-/-/-", TABLE, re.MULTILINE)
    assert "chosen  pr-auc" in TABLE
    assert "pr-auc the average precision over the units ranked by probability" in TABLE
    with pytest.raises(RefusalError) as undefined:
        QuestionReport(
            name="x",
            positives=1,
            negatives=0,
            refusals=0,
            rates=[],
            average_precision=None,
        )
    assert undefined.value.kinds() == [
        ("value_error", FigureReason.AVERAGE_PRECISION_UNDEFINED)
    ]
    with pytest.raises(RefusalError) as over_no_leaf:
        MeanAveragePrecision(leaves=0, mean=0.5)
    assert over_no_leaf.value.kinds() == [("value_error", FigureReason.MEAN_UNDEFINED)]


def test_a_positive_unit_with_no_record_ranks_below_every_answered_unit_and_lowers_the_figure_alone() -> (
    None
):
    """A positive the units file lists that no record covers counts among all positives and sits one step below every answered unit with the refusals, in every block, while the rates, read over the answered units alone, stand.

    The find call's pushback falls from 1.0 to 0.8667: two thirds from the ranked positives and a
    fifth from the bottom step of five.

    A missing negative there changes nothing, which the data holds as its control.
    """

    units = read_units(DATA / "units.jsonl")
    missing = units.units[-1]
    units.units[-1] = missing.model_copy(
        update={"label": "positive", "leaves": ["too_long"]}
    )

    control = report_of([SetRun("calibration", 1, RECORDS, UNITS, AUDIT)])
    report = report_of([SetRun("calibration", 1, RECORDS, units, AUDIT)])

    before = question(control, "pushback")
    after = question(report, "pushback")
    assert (before.average_precision, after.average_precision) == (1.0, 0.8667)
    assert after.model_dump(exclude={"average_precision"}) == before.model_dump(
        exclude={"average_precision"}
    )
    assert (
        question(report, "too_long").average_precision,
        question(report, "pushback", 1).average_precision,
    ) == (0.7556, 0.5833)
    assert [unit.uuid for unit in report.sets[0].missing] == [missing.uuid]


def test_the_thresholds_are_a_report_option_with_rates_and_counts_at_each_beside_the_average_precision(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--thresholds names the probabilities the rates are read at, in the given order, each with its counts and f1 beside the average precision, which does not move.

    A value repeated by value, 0 and -0 alike, or out of range is refused at the usage exit;
    two values apart in the seventh place are two, each under its own label in the header and
    the legend, where a label rounded to six places would show one.

    At 0.2 the find call's pushback row shows the third unit as a false alarm, its reply class
    at 0.3 under a chosen none: the raw probability the cliff once zeroed.
    """

    records = tmp_path / "records.jsonl"
    records.write_bytes((DATA / "records.jsonl").read_bytes())
    (tmp_path / "counts.json").write_bytes((DATA / "counts.json").read_bytes())
    out = tmp_path / "report.json"
    argv = [
        "audit",
        "report",
        "--questions",
        str(QUESTIONS_FILE),
        str(records),
        "--units",
        str(DATA / "units.jsonl"),
    ]

    args = build_parser().parse_args(
        [*argv, "--out", str(out), "--thresholds", "0.2", "0.5"]
    )
    args.run(args)
    table = capsys.readouterr().out
    report = Report.model_validate_json(out.read_text(encoding="utf-8"))
    repeated = build_parser().parse_args(
        [*argv, "--out", str(out), "--thresholds", "0", "-0"]
    )
    with pytest.raises(SystemExit) as twice:
        repeated.run(repeated)
    with pytest.raises(SystemExit) as outside:
        build_parser().parse_args([*argv, "--thresholds", "1.5"])
    errors = capsys.readouterr().err
    close = build_parser().parse_args(
        [*argv, "--out", str(out), "--thresholds", "0.5", "0.5000001"]
    )
    close.run(close)
    close_table = capsys.readouterr().out
    close_report = Report.model_validate_json(out.read_text(encoding="utf-8"))

    pushback = question(report, "pushback")
    assert report.thresholds == [0.2, 0.5]
    assert [rates.threshold for rates in pushback.rates] == [0.2, 0.5]
    assert [(r.false_positives, r.precision, r.f1) for r in pushback.rates] == [
        (1, 0.6667, 0.8),
        (0, 1.0, 1.0),
    ]
    assert pushback.average_precision == 1.0
    assert "thresholds 0.2 0.5, recall/precision/f1" in table
    assert re.search(r"pr-auc\s+@0\.2\s+@0\.5\n", table)
    assert (twice.value.code, outside.value.code) == (2, 2)
    assert "--thresholds: 0.0 given twice" in errors
    assert "not a probability from 0 to 1" in errors
    assert close_report.thresholds == [0.5, 0.5000001]
    assert "thresholds 0.5 0.5000001, recall" in close_table
    assert re.search(r"pr-auc\s+@0\.5\s+@0\.5000001\n", close_table)
    assert [len(q.rates) for q in close_report.versions[0].questions[:1]] == [2]

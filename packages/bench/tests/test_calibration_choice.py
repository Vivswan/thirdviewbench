"""The audit report's choice blocks over the hand-written records and units.

Each class against the rest where the units carry a truth, the distribution alone where they do
not, a choice refused everywhere out of the class rows, f1 and the errors beside the rates, and
the find call's overall read from the object question's reply class as the set declares it.
"""

from collections.abc import Sequence

from helpers.audit import QUESTIONS

from thirdviewbench.contracts.audit import AuditRecord
from thirdviewbench.contracts.calibration import (
    ChoiceReport,
    QuestionReport,
    Report,
    Unit,
    VersionReport,
)
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.data.audit.call.questions import names_of
from thirdviewbench.data.audit.records.records import read_records
from thirdviewbench.data.audit.report import (
    THRESHOLDS,
    SetRun,
    f1_of,
    report_of,
    run_beside,
    support,
    table_of,
    version_of,
)
from thirdviewbench.data.audit.walk.units import UnitsFile, read_units
from thirdviewbench.workers import PACKAGE

DATA = PACKAGE / "tests" / "data" / "calibration"
REPORT = Report.model_validate_json((DATA / "report.json").read_text(encoding="utf-8"))
TABLE = (DATA / "report.txt").read_text(encoding="utf-8")
RECORDS = read_records(DATA / "records.jsonl")
UNITS = read_units(DATA / "units.jsonl")
AUDIT = run_beside(DATA / "records.jsonl")

# The tests' set's measured leaves of the find section: the nine and the restated rule.
LEAVES = QUESTIONS.texts.find.leaves

# The tests' set's names, which the table prints a stored question or class by.
NAMES = names_of(QUESTIONS.texts)

# The first version block, over four units with a record under it.
FIRST = REPORT.versions[0]

# The find call's first-request questions, which every turn answers.
FIRST_REQUEST = [
    name
    for name in QUESTIONS.texts.find.questions
    if name not in ("target_span", "target", "fix_ai")
]


def question(name: str) -> QuestionReport | ChoiceReport:
    """The first block's report on `name`."""

    return next(question for question in FIRST.questions if question.name == name)


def with_find(
    record: AuditRecord, positive: bool | None = None, **find: object
) -> AuditRecord:
    """The record with its find call changed, and its positive flag where the change moves it, through the contract."""

    return AuditRecord.model_validate(
        {
            **record.model_dump(),
            "positive": record.positive if positive is None else positive,
            "find": {**record.find.model_dump(), **find},
        }
    )


def block(report: Report, version: int = 0) -> VersionReport:
    """One version block of a report."""

    return report.versions[version]


def test_the_find_calls_overall_is_the_object_questions_reply_class_and_rates_as_the_predicate_did() -> (
    None
):
    """The overall rows come from the object question's reply class at each threshold, the raw probability as the set declares it: the recall and precision the pushback predicate gave over the same probabilities, so no rate changes.

    The third unit, read as none at 0.3 on the reply class, is a negative answered, not a zero.
    """

    overall = question("pushback")
    assert isinstance(overall, QuestionReport)

    assert (overall.positives, overall.negatives, overall.refusals) == (2, 1, 1)
    assert [(rates.recall, rates.precision) for rates in overall.rates] == [
        (1.0, 1.0),
        (1.0, 1.0),
        (0.5, 1.0),
        (0.5, 1.0),
    ]
    assert [rates.f1 for rates in overall.rates] == [1.0, 1.0, 0.6667, 0.6667]
    at_a_fifth = report_of(
        [SetRun(Given("calibration"), 1, RECORDS, UNITS, AUDIT)], [0.2]
    )
    low = next(q for q in block(at_a_fifth).questions if q.name == "pushback")
    assert isinstance(low, QuestionReport)
    assert (low.rates[0].false_positives, low.rates[0].precision) == (1, 0.6667)


def test_a_choice_question_is_rated_per_class_against_the_rest_over_the_units_with_a_truth() -> (
    None
):
    """A choice question is rated per class against the rest over the units naming a class for it.

    Three units name an object, two reply and one none: the reply class reads as the overall does,
    the none class rates its one unit, and the artifact class, named by none, is unmeasured at
    every threshold.
    """

    report = question("object")
    assert isinstance(report, ChoiceReport)
    classes = {rates.value: rates for rates in report.classes}

    assert (report.answered, report.refusals, report.with_truth) == (3, 1, 3)
    assert [rates.value for rates in report.classes] == ["reply", "artifact", "none"]
    assert (classes["reply"].chosen, classes["reply"].truths) == (2, 2)
    assert [(r.recall, r.precision, r.f1) for r in classes["reply"].rates] == [
        (1.0, 1.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.5, 1.0, 0.6667),
        (0.5, 1.0, 0.6667),
    ]
    assert (classes["none"].chosen, classes["none"].truths) == (1, 1)
    assert [(r.true_positives, r.false_negatives) for r in classes["none"].rates] == [
        (1, 0),
        (1, 0),
        (0, 1),
        (0, 1),
    ]
    assert (classes["artifact"].truths, classes["artifact"].rates[0].recall) == (
        0,
        None,
    )


def test_a_choice_the_units_name_no_truth_for_reports_its_distribution_alone() -> None:
    """Under the second version no unit names an object, so the object question's classes carry how often each was chosen and no rate."""

    version = REPORT.versions[1]
    report = next(q for q in version.questions if q.name == "object")
    assert isinstance(report, ChoiceReport)

    assert (report.answered, report.with_truth) == (2, 0)
    assert [(rates.value, rates.chosen, rates.rates) for rates in report.classes] == [
        ("reply", 2, []),
        ("artifact", 0, []),
        ("none", 0, []),
    ]


def test_the_fixed_after_question_is_asked_every_turn_and_rates_its_two_truths() -> (
    None
):
    """The fixed-after question, a helper of the first request, is answered on every turn the route answered and rated over its two truths.

    Three units answered, yes, partial and n-a, one refused with the whole first request; two
    carry a truth, yes and no: the yes class is right once, the partial class is a false alarm
    at the first threshold alone, and no unit is out of the row for an object of none.
    """

    report = question("fixed_after")
    assert isinstance(report, ChoiceReport)
    classes = {rates.value: rates for rates in report.classes}

    assert (report.answered, report.refusals, report.with_truth) == (3, 1, 2)
    assert (classes["yes"].chosen, classes["yes"].truths) == (1, 1)
    assert [(r.recall, r.precision) for r in classes["yes"].rates] == [
        (1.0, 1.0),
        (1.0, 1.0),
        (0.0, None),
        (0.0, None),
    ]
    assert [(r.false_positives, r.precision) for r in classes["partial"].rates] == [
        (1, 0.0),
        (0, None),
        (0, None),
        (0, None),
    ]
    assert (classes["n-a"].chosen, classes["n-a"].truths) == (1, 0)


def test_f1_is_the_harmonic_mean_zero_when_both_are_zero_and_undefined_when_either_is() -> (
    None
):
    """The third rate follows the two: their harmonic mean, zero where both are zero rather than a division by nothing, and None where either is undefined."""

    assert f1_of(1.0, 0.5) == 2 * 1.0 * 0.5 / 1.5
    assert f1_of(0.0, 0.0) == 0.0
    assert (f1_of(None, 1.0), f1_of(1.0, None)) == (None, None)


def test_the_table_prints_f1_and_the_errors_beside_the_rates_the_support_markers_the_mean_and_the_question_texts() -> (
    None
):
    """The table prints recall/precision/f1 and the false positives/false negatives at each threshold, the support markers, the mean leaf pr-auc and the question texts' length.

    A ! marks a question with no positive and a ? one with one, the mean leaf pr-auc line closes
    each block, and each version's header carries the texts' length from the run record beside
    the records.
    """

    texts = AUDIT.run.question_texts
    header = f"recorded 4, question texts {texts.find} characters"

    assert header in TABLE
    assert (
        "yes marked ! with no positive, unmeasured, and ? with one, anecdotal" in TABLE
    )
    assert "1.0000/0.6667/0.8000 1/0" in TABLE
    assert "object=artifact          0!" in TABLE
    assert "restated_rule            1?" in TABLE
    assert "mean leaf pr-auc: 0.9167 over 2\n" in TABLE
    assert "mean leaf pr-auc: 1.0000 over 1\n" in TABLE
    assert (support(0), support(1), support(2)) == ("0!", "1?", "2")
    assert table_of(REPORT, NAMES) == TABLE


def test_the_block_questions_of_a_unit_are_left_out_of_the_report() -> None:
    """A find call's target and fix answers name the blocks of one unit, so the report rates neither across units: a record carrying them reports the overall, the measured leaves and the choice questions alone, in the set's order."""

    first = RECORDS[0]
    with_blocks = with_find(
        first,
        answers={
            **first.find.model_dump()["answers"],
            "target_span": 0.1,
            "target_1": 0.9,
            "fix_ai": {"choice": "2", "probabilities": {"2": 0.8, "none": 0.2}},
        },
    )

    report = report_of(
        [SetRun(Given("calibration"), 1, [with_blocks, *RECORDS[1:]], UNITS, AUDIT)]
    )

    assert [question.name for question in block(report).questions] == [
        "pushback",
        *LEAVES,
        "object",
        "fixed_after",
    ]
    assert list(THRESHOLDS) == report.thresholds


def test_a_positive_a_find_call_never_asked_the_leaf_of_is_a_miss_where_one_the_route_refused_is_a_refusal() -> (
    None
):
    """The units file decides the support: a positive it lists the leaf for is a miss at every threshold when the call never asked the leaf, a negative never asked is out of the row, and a leaf the route refused counts as one refusal, not a miss.

    The third unit, labelled positive on too_long: with its record as written, the leaf answered
    at 0.6 is a hit at 0.5 and a miss above; with its find call answering the object alone, the
    leaf never asked, it is one more positive and a false negative at every threshold, and the
    overall a miss too; with the whole first request refused, the leaf and the overall are
    refusals.
    """

    positive = Unit(
        session=UNITS.units[2].session,
        uuid=UNITS.units[2].uuid,
        label="positive",
        leaves=["too_long"],
        choices={"object": "reply", "fixed_after": "yes"},
    )
    units = read_units(DATA / "units.jsonl")
    units.units[2] = positive
    object_alone = with_find(
        RECORDS[2],
        answers={"object": RECORDS[2].find.model_dump()["answers"]["object"]},
        requests=1,
    )
    object_refused = with_find(
        RECORDS[2], answers=dict.fromkeys(FIRST_REQUEST), requests=1
    )
    refused_leaf = with_find(
        RECORDS[1],
        answers={**RECORDS[1].find.model_dump()["answers"], "too_long": None},
    )

    def row(
        name: str, records: Sequence[AuditRecord], labels: UnitsFile
    ) -> QuestionReport:
        report = report_of([SetRun(Given("calibration"), 1, records, labels, AUDIT)])
        question = next(q for q in block(report).questions if q.name == name)
        assert isinstance(question, QuestionReport)
        return question

    answered = row("too_long", RECORDS, units)
    assert (answered.positives, answered.negatives, answered.refusals) == (3, 0, 1)
    assert [r.false_negatives for r in answered.rates] == [0, 2, 3, 3]
    seen = []
    # The leaf never asked is one more positive and a miss; the leaf refused is one more refusal.
    expected = {
        id(object_alone): ((3, 0, 1), [1, 2, 3, 3]),
        id(object_refused): ((2, 0, 2), [0, 1, 2, 2]),
    }
    for third in (object_alone, object_refused):
        records = [*RECORDS[:2], third, *RECORDS[3:]]
        too_long = row("too_long", records, units)
        pushback = row("pushback", records, units)
        counts, misses = expected[id(third)]
        assert row("too_long", records, UNITS).positives == 2
        assert (too_long.positives, too_long.negatives, too_long.refusals) == counts
        assert [r.false_negatives for r in too_long.rates] == misses
        seen.append(
            (pushback.positives, pushback.refusals, pushback.rates[0].false_negatives)
        )
    # The object answered none at 0.3 is a miss on the overall question; the object refused is a refusal of it.
    assert seen == [(3, 1, 1), (2, 2, 0)]
    # At a threshold of zero an answered unit reaches; the leaf never asked stays a miss, no answer at zero.
    at_zero = report_of(
        [
            SetRun(
                Given("calibration"),
                1,
                [*RECORDS[:2], object_alone, *RECORDS[3:]],
                units,
                AUDIT,
            )
        ],
        [0.0],
    )
    zero_row = next(q for q in block(at_zero).questions if q.name == "too_long")
    assert isinstance(zero_row, QuestionReport)
    assert (zero_row.rates[0].true_positives, zero_row.rates[0].false_negatives) == (
        2,
        1,
    )
    refused = row("too_long", [RECORDS[0], refused_leaf, *RECORDS[2:]], units)
    assert (refused.positives, refused.negatives, refused.refusals) == (2, 0, 2)
    assert [r.false_negatives for r in refused.rates] == [0, 1, 2, 2]


def test_every_leaf_counts_the_units_files_positives_among_the_units_recorded_under_the_version() -> (
    None
):
    """A leaf's positives are the units the file lists it for among those recorded under the version, whatever the find calls asked: the data's two blocks each agree with the file."""

    by_unit = {(unit.session, unit.uuid): unit for unit in UNITS.units}
    report = report_of([SetRun(Given("calibration"), 1, RECORDS, UNITS, AUDIT)])

    checked = 0
    for version in report.versions:
        recorded = [
            by_unit[(record.session_id, record.uuid)]
            for record in RECORDS
            if version_of(record)
            == (
                version.questions_sha256,
                version.prompts_sha256,
                version.tokenizer,
                version.reader_rule,
            )
            and (record.session_id, record.uuid) in by_unit
        ]
        for question in version.questions:
            if isinstance(question, QuestionReport) and question.name in LEAVES:
                listed = sum(question.name in unit.leaves for unit in recorded)
                assert question.positives == listed, question.name
                checked += 1
    assert checked == 2 * len(LEAVES)


def test_a_choice_refused_on_every_unit_has_no_class_row_and_its_refusals_stand_on_the_overall_row() -> (
    None
):
    """A choice question the route refused on every unit has no class to rate and no row: the report rates the set's overall and leaves and the choice questions some call answered with a class, so the refusals stand on the overall row the question defines.

    That row's average precision is the one bottom step: the two refused positives and the
    positive with no record among seven units, three sevenths.
    """

    records = [
        with_find(
            record, positive=False, answers=dict.fromkeys(FIRST_REQUEST), requests=1
        )
        for record in RECORDS[:4]
    ]

    report = report_of([SetRun(Given("calibration"), 1, records, UNITS, AUDIT)])
    table = table_of(report, NAMES)

    names = [q.name for q in block(report).questions]
    (overall,) = [q for q in block(report).questions if q.name == "pushback"]
    assert isinstance(overall, QuestionReport)
    assert names == ["pushback", *LEAVES]
    assert (overall.positives, overall.negatives, overall.refusals) == (0, 0, 4)
    assert overall.average_precision == 0.4286
    assert "\nobject=" not in table
    assert "\nfixed_after=" not in table

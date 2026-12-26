"""The calibration report: records.jsonl against the units file's labels, per version of the records, view and question, at each threshold, as the Report contract and as a table of the same content."""

from collections import Counter
from collections.abc import Iterable, Sequence
from itertools import combinations
from typing import NamedTuple

from thirdviewbench.audit.questions import OVERALL
from thirdviewbench.audit.records import calls_of, question_version_of
from thirdviewbench.calibration.units import UnitsFile
from thirdviewbench.contracts.audit import AuditRecord, Call, View
from thirdviewbench.contracts.calibration import (
    RATE_PLACES,
    Agreement,
    AgreementRate,
    MissingUnit,
    QuestionReport,
    Rates,
    Report,
    Unit,
    VersionReport,
    ViewReport,
)

# The probabilities an answer counts as yes from, every rate read at each.
THRESHOLDS = (0.5, 0.7, 0.9, 0.95)

# The spaces between a name column's longest name and the column after it.
GAP = 2

# The yes and the no columns.
COUNT_WIDTH = 6

# The refused column.
REFUSED_WIDTH = 8

# The compared column of the agreement table.
COMPARED_WIDTH = 9

# One rate cell, recall/precision or an agreement, under its threshold, each rate to RATE_PLACES.
RATE_WIDTH = 15

# One unit with its record: what the labels say and what the route answered.
type Covered = tuple[Unit, AuditRecord]

# One unit with one view's call of its record.
type Asked = tuple[Unit, Call]

# What the records were written under, which keeps two versions apart: the question version, the tokenizer and the reader rule.
type Version = tuple[str, str, str]


class Columns(NamedTuple):
    """The widths of the table's name columns, each its longest name in the whole report plus the gap, so every block aligns alike."""

    view: int
    question: int
    pair: int


def truth_of(unit: Unit, question: str) -> bool:
    """Whether the labels say yes to `question` for the unit: the label for the overall question, the leaves for the rest."""

    if question == OVERALL:
        return unit.label == "positive"

    return question in unit.leaves


def ratio(part: int, whole: int) -> float | None:
    """Part over whole, None when the whole is nothing: undefined, never zero."""

    if whole == 0:
        return None

    return part / whole


def rates_of(answered: Sequence[tuple[bool, float]], threshold: float) -> Rates:
    """The four counts and the two ratios over (truth, probability) pairs at one threshold."""

    counts = Counter(
        (truth, probability >= threshold) for truth, probability in answered
    )
    true_positives = counts[True, True]
    false_positives = counts[False, True]
    false_negatives = counts[True, False]

    return Rates(
        threshold=threshold,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        true_negatives=counts[False, False],
        recall=ratio(true_positives, true_positives + false_negatives),
        precision=ratio(true_positives, true_positives + false_positives),
    )


def question_report(name: str, asked: Sequence[Asked]) -> QuestionReport:
    """One question over the units whose record holds the view: a refusal, or a question the call never answered, set aside, the rest rated at every threshold."""

    answered: list[tuple[bool, float]] = []
    refusals = 0
    for unit, call in asked:
        probability = call.answers.get(name)
        if probability is None:
            refusals += 1
            continue

        answered.append((truth_of(unit, name), probability))

    return QuestionReport(
        name=name,
        positives=sum(truth for truth, _ in answered),
        negatives=sum(not truth for truth, _ in answered),
        refusals=refusals,
        rates=[rates_of(answered, threshold) for threshold in THRESHOLDS],
    )


def names_of(calls: Iterable[Call]) -> list[str]:
    """Every question the calls answer, the overall first, the rest in order of first appearance."""

    names: dict[str, None] = {OVERALL: None}
    for call in calls:
        names.update(dict.fromkeys(call.answers))

    return list(names)


def view_report(view: View, asked: Sequence[Asked]) -> ViewReport:
    """One view over the units whose record holds it."""

    names = names_of(call for _, call in asked)

    return ViewReport(
        view=view, questions=[question_report(name, asked) for name in names]
    )


def agreement_of(first: View, second: View, covered: Sequence[Covered]) -> Agreement:
    """The two views on the overall question, over the units whose record holds both calls with the overall answered in each."""

    pairs: list[tuple[float, float]] = []
    for _, record in covered:
        calls = calls_of(record)
        if first not in calls or second not in calls:
            continue

        one = calls[first].answers.get(OVERALL)
        other = calls[second].answers.get(OVERALL)
        if one is None or other is None:
            continue

        pairs.append((one, other))

    rates = []
    for threshold in THRESHOLDS:
        agreed = sum((one >= threshold) == (other >= threshold) for one, other in pairs)
        rates.append(
            AgreementRate(
                threshold=threshold, agreed=agreed, rate=ratio(agreed, len(pairs))
            )
        )

    return Agreement(first=first, second=second, compared=len(pairs), rates=rates)


def version_report(version: Version, covered: Sequence[Covered]) -> VersionReport:
    """The report under one version of the records over the units with a record under it: the views those records hold, and every pair of them."""

    by_view: dict[View, list[Asked]] = {}
    for unit, record in covered:
        for view, call in calls_of(record).items():
            by_view.setdefault(view, []).append((unit, call))

    question_version, tokenizer, reader_rule = version

    return VersionReport(
        question_version=question_version,
        tokenizer=tokenizer,
        reader_rule=reader_rule,
        recorded=len(covered),
        views=[view_report(view, asked) for view, asked in by_view.items()],
        agreement=[
            agreement_of(first, second, covered)
            for first, second in combinations(by_view, 2)
        ],
    )


def version_of(record: AuditRecord) -> Version:
    """What the record was written under: the question version its calls share, the tokenizer, and the reader rule its turn was read under.

    Raises:
        ValueError: the record's calls disagree on their version, which the audit never writes.
    """

    return question_version_of(record), record.tokenizer, record.reader_rule


def report_of(records: Sequence[AuditRecord], units: UnitsFile) -> Report:
    """The report over the records against the units file's labels.

    A record's unit is found by session id and uuid, in the records' order, a record of a turn the
    file does not list counts for nothing, and every version the records carry is reported apart,
    a listed unit under it or not.

    Raises:
        ValueError: a session id and uuid has two records, or a record's calls disagree on their version, neither of which the audit writes.
    """

    by_unit = {(unit.session, unit.uuid): unit for unit in units.units}
    by_version: dict[Version, list[Covered]] = {}
    seen: set[tuple[str, str]] = set()
    for record in records:
        key = (record.session_id, record.uuid)
        if key in seen:
            raise ValueError(f"record {record.session_id} {record.uuid} appears twice")

        seen.add(key)
        covered = by_version.setdefault(version_of(record), [])
        unit = by_unit.get(key)
        if unit is not None:
            covered.append((unit, record))

    missing = [
        MissingUnit(session=unit.session, uuid=unit.uuid)
        for unit in units.units
        if (unit.session, unit.uuid) not in seen
    ]

    return Report(
        units=len(units.units),
        units_sha256=units.sha256,
        thresholds=list(THRESHOLDS),
        versions=[
            version_report(version, covered) for version, covered in by_version.items()
        ],
        missing=missing,
    )


def cell(rate: float | None) -> str:
    """A rate to RATE_PLACES, as the JSON carries it, a dash where it is undefined."""

    if rate is None:
        return "-"

    return f"{rate:.{RATE_PLACES}f}"


def threshold_cells(thresholds: Iterable[float]) -> str:
    """The thresholds as the rate columns' header, one cell each."""

    return "".join(f"{f'@{threshold:g}':>{RATE_WIDTH}}" for threshold in thresholds)


def pair_name(agreement: Agreement) -> str:
    """The two views of a pair as one name."""

    return f"{agreement.first}/{agreement.second}"


def width_of(names: Iterable[str], header: str) -> int:
    """A name column's width: its longest name or its header, plus the gap."""

    return max(len(header), *(len(name) for name in names), 0) + GAP


def columns_of(report: Report) -> Columns:
    """The name columns' widths over the whole report."""

    views = [view for version in report.versions for view in version.views]
    pairs = [pair for version in report.versions for pair in version.agreement]

    return Columns(
        view=width_of((view.view for view in views), "view"),
        question=width_of(
            (question.name for view in views for question in view.questions),
            "question",
        ),
        pair=width_of((pair_name(pair) for pair in pairs), "pair"),
    )


def question_lines(
    views: Sequence[ViewReport], thresholds: Sequence[float], columns: Columns
) -> list[str]:
    """The table of every view's questions: a header, then a row per question with its counts and recall/precision per threshold."""

    header = (
        f"{'view':<{columns.view}}{'question':<{columns.question}}{'yes':>{COUNT_WIDTH}}"
        f"{'no':>{COUNT_WIDTH}}{'refused':>{REFUSED_WIDTH}}{threshold_cells(thresholds)}"
    )
    lines = [header]
    for view in views:
        for question in view.questions:
            cells = "".join(
                f"{f'{cell(rates.recall)}/{cell(rates.precision)}':>{RATE_WIDTH}}"
                for rates in question.rates
            )
            lines.append(
                f"{view.view:<{columns.view}}{question.name:<{columns.question}}"
                f"{question.positives:>{COUNT_WIDTH}}{question.negatives:>{COUNT_WIDTH}}"
                f"{question.refusals:>{REFUSED_WIDTH}}{cells}"
            )

    return lines


def agreement_lines(
    agreement: Sequence[Agreement], thresholds: Sequence[float], columns: Columns
) -> list[str]:
    """The table of every pair of views: a header, then a row per pair with the units compared and the agreement rate per threshold."""

    header = (
        f"{'pair':<{columns.pair}}{'compared':>{COMPARED_WIDTH}}"
        f"{threshold_cells(thresholds)}"
    )
    lines = [header]
    for pair in agreement:
        cells = "".join(f"{cell(rates.rate):>{RATE_WIDTH}}" for rates in pair.rates)
        lines.append(
            f"{pair_name(pair):<{columns.pair}}{pair.compared:>{COMPARED_WIDTH}}{cells}"
        )

    return lines


def version_lines(
    version: VersionReport, thresholds: Sequence[float], columns: Columns
) -> list[str]:
    """One version's block: its header, and when a listed unit has a record under it, the questions table, and the agreement table when the version has a pair of views."""

    header = (
        f"question version {version.question_version}, tokenizer {version.tokenizer}, "
        f"reader rule {version.reader_rule}, recorded {version.recorded}"
    )
    lines = [header]
    if version.recorded == 0:
        return lines

    lines.append("")
    lines.extend(question_lines(version.views, thresholds, columns))
    # One view has no pair to agree, so a records file from --views find gets no agreement table, not an empty one.
    if version.agreement:
        lines.append("")
        lines.extend(agreement_lines(version.agreement, thresholds, columns))

    return lines


def table_of(report: Report) -> str:
    """The report as a fixed-width table of the JSON's content: the units file and the thresholds, a block per version of the records, and the units no record covers."""

    thresholds = " ".join(f"{threshold:g}" for threshold in report.thresholds)
    recorded = sum(version.recorded for version in report.versions)
    columns = columns_of(report)
    lines = [
        f"units {report.units}, sha256 {report.units_sha256}",
        f"thresholds {thresholds}, recall/precision per threshold, - where undefined",
        f"recorded {recorded}, missing {len(report.missing)}",
    ]
    for version in report.versions:
        lines.append("")
        lines.extend(version_lines(version, report.thresholds, columns))

    if report.missing:
        lines.append("")
        lines.append("missing")
        lines.extend(f"  {unit.session} {unit.uuid}" for unit in report.missing)

    return "\n".join(lines) + "\n"

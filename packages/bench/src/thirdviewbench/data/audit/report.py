"""The audit report: records.jsonl against the units file's labels, per version of the records and question, at each threshold and over the ranked probabilities, as the Report contract and as a table of the same content."""

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

from thirdviewbench.contracts.audit import Answered, AuditRecord, Chosen, Counts
from thirdviewbench.contracts.calibration import (
    RATE_PLACES,
    ChoiceReport,
    ClassRates,
    MeanAveragePrecision,
    MissingUnit,
    QuestionReport,
    Rates,
    Report,
    SetReport,
    Spread,
    ThresholdSpread,
    Unit,
    VersionReport,
)
from thirdviewbench.contracts.questions import (
    FIX_AI,
    OVERALL,
    ClassName,
    Measured,
    Name,
    Overall,
)
from thirdviewbench.contracts.refusal import (
    Given,
    RefusalError,
    key_place,
    known_place,
    member_place,
    refuse,
    set_place,
)
from thirdviewbench.contracts.sessions import READER_RULE
from thirdviewbench.data.audit.call.questions import (
    Shipped,
    chosen,
    overall_of,
)
from thirdviewbench.data.audit.records.records import require_offered
from thirdviewbench.data.audit.walk.units import UnitsFile, off_the_choices
from thirdviewbench.readers.json_line import JsonLineError, loaded_json
from thirdviewbench.readers.refused import FileRefusalError, why
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import is_there, regular_bytes

# The probabilities an answer counts as yes from, every rate read at each, without --thresholds.
THRESHOLDS = (0.5, 0.7, 0.9, 0.95)

# The spaces between a name column's longest name and the column after it.
GAP = 2

# The yes and the no columns.
COUNT_WIDTH = 6

# The refused column.
REFUSED_WIDTH = 8

# The chosen column, a choice question's class count, a dash for a yes-or-no question.
CHOSEN_WIDTH = 7

# The pr-auc column, a yes-or-no question's average precision, a dash for a choice question's class.
PRECISION_WIDTH = 8

# One rate cell, recall/precision/f1 and the false positives/false negatives beside them, under its threshold, each rate to RATE_PLACES.
RATE_WIDTH = 27

# One unit with its record: what the labels say and what the route answered.
type Covered = tuple[Unit, AuditRecord]

# What a record was written under, which the report never merges across: the questions file's sha256, the prompts file's sha256, the tokenizer and the reader rule.
type Version = tuple[str, str, str, str]

# One figure per threshold of one run, None where the run has none there, which a spread is read across runs of.
type Figures = Sequence[float | None]


class SetRun(NamedTuple):
    """One run of one set as the command line gave it: the set's name as given, which run of it this is, its records, its units file, and counts.json whole, the audit's record of the run.

    counts.json carries the question texts' lengths, what the set measures and the find call's
    offer, every class at its count.
    """

    name: Given
    run: int
    records: Sequence[AuditRecord]
    units: UnitsFile
    audit: Counts


class Columns(NamedTuple):
    """The width of the table's name column, its longest name in the whole report plus the gap, so every block aligns alike."""

    question: int


class RowCounts(NamedTuple):
    """The count cells of one row of the questions table: the labels' yes and no, the refusals, how often the route chose the class, None for a yes-or-no question, and the average precision, None for a class; the line prints a dash for None."""

    yes: int
    no: int
    refused: int
    chose: int | None
    precision: float | None


class Scores(NamedTuple):
    """What one yes-or-no question row reads off the units with a record.

    Attributes:
        rated: the (truth, probability) pairs the thresholds rate: the answered units, and a never-asked positive with no probability, a miss at every threshold.
        ranked: the pairs the average precision ranks: the answered units.
        below: the truths of the units the average precision puts one step below every ranked one: refused, never asked, or listed with no record.
        refusals: the units the route refused the question for.
    """

    rated: list[tuple[bool, float | None]]
    ranked: list[tuple[bool, float]]
    below: list[bool]
    refusals: int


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


def f1_of(recall: float | None, precision: float | None) -> float | None:
    """The harmonic mean of recall and precision, zero when both are, None when either is undefined."""

    if recall is None or precision is None:
        return None

    if recall + precision == 0:
        return 0.0

    return 2 * recall * precision / (recall + precision)


def rates_of(answered: Sequence[tuple[bool, bool]], threshold: float) -> Rates:
    """The four counts and the three ratios over (truth, reached) pairs at one threshold."""

    counts = Counter(answered)
    true_positives = counts[True, True]
    false_positives = counts[False, True]
    false_negatives = counts[True, False]
    recall = ratio(true_positives, true_positives + false_negatives)
    precision = ratio(true_positives, true_positives + false_positives)

    return Rates(
        threshold=threshold,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        true_negatives=counts[False, False],
        recall=recall,
        precision=precision,
        f1=f1_of(recall, precision),
    )


def was_asked(answers: Mapping[str, Answered], name: str) -> bool:
    """Whether the call asked `name` at all, by its key: a question a call never asked is no refusal."""

    return name in answers


def probability_of(answers: Mapping[str, Answered], name: str) -> float | None:
    """A yes-or-no question's probability from a call's answers, None for a refusal or a choice."""

    answer = answers.get(name)

    return answer if isinstance(answer, float) else None


def asked_as(name: str, overall: Overall) -> str:
    """The key a question row reads a call by: the overall row through the question the set declares, any other row by its own name."""

    if name == OVERALL:
        return overall.question

    return name


def read(answers: Mapping[str, Answered], name: str, overall: Overall) -> float | None:
    """A question row's probability from a call: the overall row's as the set declares it, any other row's by its name."""

    if name == OVERALL:
        return overall_of(answers, overall)

    return probability_of(answers, name)


def scores_of(
    name: str, covered: Sequence[Covered], missing: Sequence[Unit], overall: Overall
) -> Scores:
    """One yes-or-no question row's scores over the units with a record and the units no record covers.

    The support is the units file's: a unit the labels say yes to that the call never asked the
    question of is a miss at every threshold, a threshold of zero included, never absent, and
    one the labels say no to and never asked is out of the rates; both, the refusals and the
    units with no record rank below every answered unit, so a missed positive lowers the average
    precision as it lowers the recall.
    """

    rated: list[tuple[bool, float | None]] = []
    ranked: list[tuple[bool, float]] = []
    below = [truth_of(unit, name) for unit in missing]
    refusals = 0
    key = asked_as(name, overall)
    for unit, record in covered:
        truth = truth_of(unit, name)
        if not was_asked(record.find.answers, key):
            below.append(truth)
            if truth:
                rated.append((True, None))
            continue

        probability = read(record.find.answers, name, overall)
        if probability is None:
            refusals += 1
            below.append(truth)
            continue

        rated.append((truth, probability))
        ranked.append((truth, probability))

    return Scores(rated, ranked, below, refusals)


def average_precision(
    ranked: Sequence[tuple[bool, float]], below: Sequence[bool]
) -> float | None:
    """The average precision: the sum, over the steps of the ranking holding a positive, of the step's share of all positives times the precision through that step; None with no positive.

    The ranked units sort by probability, highest first, each distinct probability one step, and
    the units below them are one step under all.
    """

    positives = sum(truth for truth, _ in ranked) + sum(below)
    if positives == 0:
        return None

    steps: dict[float | None, list[bool]] = {}
    for truth, probability in sorted(ranked, key=lambda pair: pair[1], reverse=True):
        steps.setdefault(probability, []).append(truth)
    steps[None] = list(below)

    # Exact over the counts: a float sum of eleven elevenths lands past 1, which the contract refuses.
    total = Fraction(0)
    seen = 0
    found = 0
    for truths in steps.values():
        seen += len(truths)
        found += sum(truths)
        if any(truths):
            total += Fraction(sum(truths), positives) * Fraction(found, seen)

    return float(total)


def question_report(
    name: str, scores: Scores, precision: float | None, thresholds: Sequence[float]
) -> QuestionReport:
    """One yes-or-no question row: the labels' yes and no among the rated units, the refusals, the rates at every threshold, and the average precision as computed, rounded by the contract."""

    return QuestionReport(
        name=name,
        positives=sum(truth for truth, _ in scores.rated),
        negatives=sum(not truth for truth, _ in scores.rated),
        refusals=scores.refusals,
        rates=[
            rates_of(
                [
                    (truth, probability is not None and probability >= threshold)
                    for truth, probability in scores.rated
                ],
                threshold,
            )
            for threshold in thresholds
        ],
        average_precision=precision,
    )


def class_rates(
    value: str,
    name: str,
    answered: Sequence[tuple[Unit, Chosen]],
    thresholds: Sequence[float],
) -> ClassRates:
    """One class of a choice question against the rest: chosen how often, named how often, and rated over the units with a truth."""

    with_truth = [(unit, answer) for unit, answer in answered if name in unit.choices]
    rates = []
    if with_truth:
        rates = [
            rates_of(
                [
                    (
                        unit.choices[name] == value,
                        chosen({name: answer}, name, threshold) == value,
                    )
                    for unit, answer in with_truth
                ],
                threshold,
            )
            for threshold in thresholds
        ]

    return ClassRates(
        value=value,
        chosen=sum(answer.choice == value for _, answer in answered),
        truths=sum(unit.choices.get(name) == value for unit, _ in answered),
        rates=rates,
    )


def choice_report(
    name: Name,
    classes: Iterable[ClassName],
    covered: Sequence[Covered],
    thresholds: Sequence[float],
) -> ChoiceReport:
    """One choice question over the units with a record: a unit the find call never asked it of left out, the refusals set aside and counted, each class against the rest.

    The classes are the ones the find calls offered, then any class a unit names that they never
    offered, held to the offer before any record is read, which the call can only miss.
    """

    answered: list[tuple[Unit, Chosen]] = []
    refusals = 0
    for unit, record in covered:
        if not was_asked(record.find.answers, name):
            continue

        answer = record.find.answers.get(name)
        if isinstance(answer, Chosen):
            answered.append((unit, answer))
        else:
            refusals += 1

    values: dict[ClassName, None] = dict.fromkeys(classes)
    for unit, _ in answered:
        if name in unit.choices:
            values.setdefault(unit.choices[name], None)

    return ChoiceReport(
        name=name,
        answered=len(answered),
        refusals=refusals,
        with_truth=sum(name in unit.choices for unit, _ in answered),
        classes=[class_rates(value, name, answered, thresholds) for value in values],
    )


def offered_classes(covered: Sequence[Covered]) -> dict[Name, dict[ClassName, None]]:
    """Per choice question some find call answered with a class, in order of first appearance, the classes the route offered, in the order offered: a Chosen answer carries one probability per class of its question."""

    offered: dict[Name, dict[ClassName, None]] = {}
    for _, record in covered:
        for name, answer in record.find.answers.items():
            if isinstance(answer, Chosen):
                offered.setdefault(name, {}).update(dict.fromkeys(answer.probabilities))

    return offered


def refuse_off_the_offer(
    units: Iterable[Unit], offer: Mapping[str, Collection[str]]
) -> None:
    """Refuse the report when a unit's choice names the fix question, no choice question of the find call, or a class the question never offers: the dry run's judgment over the offer counts.json declares.

    Whether or not the find call answered, each unit is named by its ids and each fault by the
    key's place.

    Raises:
        ValueError: one line per fault, in the units file's order.
    """

    reasons = [
        f"unit {unit.session} {unit.uuid}: {fault}"
        for unit in units
        for fault in off_the_choices(unit, offer)
    ]
    if reasons:
        raise ValueError("\n".join(reasons))


def questions_of(
    covered: Sequence[Covered],
    missing: Sequence[Unit],
    measured: Measured,
    thresholds: Sequence[float],
) -> tuple[list[QuestionReport | ChoiceReport], MeanAveragePrecision]:
    """The rows over the units with a record: the overall row, the measured leaves with the macro mean of their average precision, computed once and rounded once, then the choice questions over the find call's own offer, the fix question apart."""

    offered = offered_classes(covered)
    questions: list[QuestionReport | ChoiceReport] = []
    precisions = []
    for name in (OVERALL, *measured.leaves):
        scores = scores_of(name, covered, missing, measured.overall)
        precision = average_precision(scores.ranked, scores.below)
        questions.append(question_report(name, scores, precision, thresholds))
        if name != OVERALL and precision is not None:
            precisions.append(precision)
    questions.extend(
        choice_report(name, classes, covered, thresholds)
        for name, classes in offered.items()
        if name != FIX_AI
    )
    mean = sum(precisions) / len(precisions) if precisions else None

    return questions, MeanAveragePrecision(leaves=len(precisions), mean=mean)


def unrounded_f1(rates: Rates) -> float | None:
    """The f1 of the rates' counts before the rounding the contract applies, so a spread over runs is read off the figures as computed."""

    yes = rates.true_positives

    return f1_of(
        ratio(yes, yes + rates.false_negatives),
        ratio(yes, yes + rates.false_positives),
    )


def overall_f1(block: VersionReport, threshold: float) -> float | None:
    """The block's f1 on the overall question at one threshold before the contract's rounding, None where it is undefined or the overall is no yes-or-no question."""

    overall = next(question for question in block.questions if question.name == OVERALL)
    if not isinstance(overall, QuestionReport):
        return None

    return unrounded_f1(
        next(rates for rates in overall.rates if rates.threshold == threshold)
    )


def version_report(
    version: Version,
    covered: Sequence[Covered],
    missing: Sequence[Unit],
    run: SetRun,
    thresholds: Sequence[float],
) -> VersionReport:
    """The report under one version of one run's records over the units with a record under it, read by what the run's record says the set measures.

    The block holds the question rows, the macro mean of the measured leaves' average precision,
    and the question texts' length from the run's record. The units no record covers rank below
    every answered unit in each row's average precision. The spread is left for report_of, which
    sees the set's other runs.
    """

    questions_sha256, prompts_sha256, tokenizer, reader_rule = version
    questions, mean = questions_of(
        covered, missing, run.audit.run.measured["find"], thresholds
    )

    return VersionReport(
        set=run.name,
        run=run.run,
        questions_sha256=questions_sha256,
        prompts_sha256=prompts_sha256,
        tokenizer=tokenizer,
        reader_rule=reader_rule,
        recorded=len(covered),
        question_texts=run.audit.run.question_texts,
        questions=questions,
        mean_average_precision=mean,
        spread=None,
    )


def version_of(record: AuditRecord) -> Version:
    """What the record was written under: the questions file's sha256 its find call was asked under, the prompts file's sha256, the tokenizer, and the reader rule its turn was read under."""

    return (
        record.questions_sha256,
        record.prompts_sha256,
        record.tokenizer,
        record.reader_rule,
    )


def run_beside(path: Path) -> Counts:
    """The audit's own record of the run in counts.json beside the records file at `path`: the question texts' lengths, what the set measures, and the find call's choice offer, every class at its count.

    Raises:
        ValueError: no counts.json is beside the records, or it cannot be read, is no JSON or is outside the contract, one line naming the file by its name, the place and the kind, never its text.
    """

    counts = path.with_name("counts.json")
    if not is_there(counts):
        raise ValueError(
            f"{path.name} has no counts.json beside it, the audit's record of the run, which "
            "carries the question texts' lengths and what the set measures"
        )

    try:
        data = regular_bytes(counts)
    except OSError as unread:
        refuse(ValueError(f"{counts.name}: {why(unread)}"))

    try:
        written = loaded_json(data)
        return validated(written, Counts)
    except FileRefusalError as error:
        refuse(ValueError(f"{error}"))
    except (JsonLineError, RefusalError) as error:
        refuse(ValueError(f"{counts.name}: {error}"))


def versions_of(
    run: SetRun, thresholds: Sequence[float]
) -> tuple[dict[Version, VersionReport], list[MissingUnit]]:
    """One run's blocks, per version its records carry in order of first appearance, and the units of its file no record covers.

    A record's unit is found by session id and uuid, in the records' order, a record of a turn the
    file does not list counts for nothing, and every version the records carry is reported apart,
    a listed unit under it or not. The records' question set is the run record's: the audit
    writes one per records file, and the record's lengths and measured leaves are the set's. The
    units no record covers are the run's, so each block ranks them below its answered units.

    Raises:
        ValueError: a unit's choice off the find call's offer, two records for one session id and uuid, which the audit never writes, or a record asked under another version or file than the run record says.
    """

    refuse_off_the_offer(run.units.units, run.audit.choices)
    by_unit = {(unit.session, unit.uuid): unit for unit in run.units.units}
    by_version: dict[Version, list[Covered]] = {}
    seen: set[tuple[str, str]] = set()
    asked_under = (run.audit.run.questions_sha256, run.audit.run.prompts_sha256)
    for number, record in enumerate(run.records, 1):
        version = version_of(record)
        at = key_place(set_place(run.name, run.run), number)
        if version[:2] != asked_under:
            raise ValueError(
                f"{at}: asked under another questions file or prompts file than the run "
                "record beside the records says"
            )

        key = (record.session_id, record.uuid)
        if key in seen:
            raise ValueError(f"{at}: a record of its turn stands twice")

        require_offered(record.find.answers, run.audit.choices, at)
        seen.add(key)
        covered = by_version.setdefault(version, [])
        unit = by_unit.get(key)
        if unit is not None:
            covered.append((unit, record))

    missing = [
        unit for unit in run.units.units if (unit.session, unit.uuid) not in seen
    ]
    versions = {
        version: version_report(version, covered, missing, run, thresholds)
        for version, covered in by_version.items()
    }

    return versions, [
        MissingUnit(session=unit.session, uuid=unit.uuid) for unit in missing
    ]


def same_set(
    first: SetRun,
    later: SetRun,
    carried: Iterable[Version],
    expected: Iterable[Version],
) -> None:
    """Refuse a later run of a set that reads another units file or carries other versions than the set's first run, since a spread across them would compare two sets.

    Args:
        first: the set's first run, which the set's units file and versions are read from.
        later: a run of the same name after it.
        carried: the versions the later run's records carry.
        expected: the versions the first run's records carry.

    Raises:
        ValueError: the units files or the versions differ, the set and both runs named.
    """

    if later.units.sha256 != first.units.sha256:
        raise ValueError(
            f"{set_place(later.name, later.run)}: reads another units file than run 1: the runs of a set "
            "share one units file"
        )

    if set(carried) != set(expected):
        raise ValueError(
            f"{set_place(later.name, later.run)}: its records carry other versions than run 1's: the runs "
            "of a set share their versions"
        )


def spread_of(
    figures: Sequence[Figures], thresholds: Sequence[float]
) -> list[ThresholdSpread]:
    """Per threshold, the most minus the least of a figure over the runs that have it there, the figures as computed, so the spread is rounded once as the contract writes it and never read off rounded figures."""

    spreads = []
    for index, threshold in enumerate(thresholds):
        values = [value for run in figures if (value := run[index]) is not None]
        spread = max(values) - min(values) if len(values) >= 2 else None
        spreads.append(
            ThresholdSpread(threshold=threshold, runs=len(values), spread=spread)
        )

    return spreads


def overall_f1_of(block: VersionReport, thresholds: Sequence[float]) -> Figures:
    """The block's f1 on the overall question per threshold, before the contract's rounding."""

    return [overall_f1(block, threshold) for threshold in thresholds]


def spread_across(
    blocks: Sequence[VersionReport], thresholds: Sequence[float]
) -> Spread | None:
    """How far the runs of one set under one version disagree, None for a single run: the spread of the f1 on the overall question, per threshold."""

    if len(blocks) < 2:
        return None

    return Spread(
        runs=len(blocks),
        overall_f1=spread_of(
            [overall_f1_of(block, thresholds) for block in blocks], thresholds
        ),
    )


def with_spreads(
    blocks: Sequence[VersionReport], thresholds: Sequence[float]
) -> list[VersionReport]:
    """The blocks of one version across the runs, each carrying the spread across its set's runs there, in the runs' order."""

    by_set: dict[str, list[VersionReport]] = {}
    for block in blocks:
        by_set.setdefault(block.set, []).append(block)

    spreads = {name: spread_across(group, thresholds) for name, group in by_set.items()}

    return [block.model_copy(update={"spread": spreads[block.set]}) for block in blocks]


def report_of(
    runs: Sequence[SetRun], thresholds: Sequence[float] = THRESHOLDS
) -> Report:
    """The report over the runs of the sets, each run's records against its units file's labels at `thresholds`, with the spread across a set's runs where it has more than one.

    The versions come in order of first appearance across the runs, the runs in order under each.

    Raises:
        ValueError: a unit is off the find call's offer, a run holds a record twice, which the audit never writes, or a later run of a set reads another units file or other versions than its first.
    """

    per_run: list[dict[Version, VersionReport]] = []
    sets = []
    first: dict[str, tuple[SetRun, dict[Version, VersionReport]]] = {}
    for run in runs:
        blocks, missing = versions_of(run, thresholds)
        per_run.append(blocks)
        sets.append(
            SetReport(
                name=run.name,
                run=run.run,
                units=len(run.units.units),
                units_sha256=run.units.sha256,
                missing=missing,
            )
        )
        if run.name in first:
            earlier, theirs = first[run.name]
            same_set(earlier, run, blocks, theirs)
        first.setdefault(run.name, (run, blocks))

    order: dict[Version, None] = {}
    for blocks in per_run:
        order.update(dict.fromkeys(blocks))

    return Report(
        sets=sets,
        thresholds=list(thresholds),
        versions=[
            block
            for version in order
            for block in with_spreads(
                [blocks[version] for blocks in per_run if version in blocks], thresholds
            )
        ],
    )


def cell(rate: float | None) -> str:
    """A rate to RATE_PLACES, as the JSON carries it, a dash where it is undefined."""

    if rate is None:
        return "-"

    return f"{rate:.{RATE_PLACES}f}"


def rates_cell(rates: Rates) -> str:
    """One threshold's cell of a question row: recall/precision/f1, then the false positives/false negatives."""

    ratios = f"{cell(rates.recall)}/{cell(rates.precision)}/{cell(rates.f1)}"

    return f"{ratios} {rates.false_positives}/{rates.false_negatives}"


def label(threshold: float) -> str:
    """A threshold as the table names it: its shortest round-trip spelling, so two thresholds the report tells apart read apart."""

    return repr(threshold)


def threshold_cells(thresholds: Iterable[float]) -> str:
    """The thresholds as the rate columns' header, one cell each."""

    return "".join(
        f"{f'@{label(threshold)}':>{RATE_WIDTH}}" for threshold in thresholds
    )


def dash_cells(thresholds: Iterable[float]) -> str:
    """One dash per threshold, where a row has no rate to show."""

    return "".join(f"{'-':>{RATE_WIDTH}}" for _ in thresholds)


def row_names(
    question: QuestionReport | ChoiceReport, shipped: Shipped, number: int
) -> list[str]:
    """The names a question takes in the table: its own for a yes-or-no question, one per class for a choice question, which the report lists only once some call answered it with a class.

    A name is the shipped set's member equal to the stored one, else the question's number in the
    block, and a class the question's shipped class equal to it, else the class's number.
    """

    name = member_place(question.name, shipped.questions, "question", number)
    if isinstance(question, QuestionReport):
        return [str(name)]

    classes = shipped.classes.get(question.name, ())

    return [
        f"{name}={member_place(rates.value, classes, 'class', place)}"
        for place, rates in enumerate(question.classes, 1)
    ]


def width_of(names: Iterable[str], header: str) -> int:
    """A name column's width: its longest name or its header, plus the gap."""

    return max(len(header), *(len(name) for name in names), 0) + GAP


def columns_of(report: Report, shipped: Shipped) -> Columns:
    """The name column's width over the whole report."""

    return Columns(
        question=width_of(
            (
                name
                for version in report.versions
                for number, question in enumerate(version.questions, 1)
                for name in row_names(question, shipped, number)
            ),
            "question",
        ),
    )


def support(yes: int) -> str:
    """The positive support as the table prints it: marked ! at none, unmeasured, and ? at one, anecdotal, so neither reads as a rate."""

    if yes == 0:
        return "0!"

    return "1?" if yes == 1 else str(yes)


def question_cells(
    counts: RowCounts, rates: Sequence[Rates], thresholds: Sequence[float]
) -> str:
    """One run's part of a question row: the counts, the average precision, and a cell per threshold of the report's, a dash where no unit carries a truth."""

    chosen = "-" if counts.chose is None else str(counts.chose)
    cells = "".join(f"{rates_cell(rate):>{RATE_WIDTH}}" for rate in rates)
    if not rates:
        cells = dash_cells(thresholds)

    return (
        f"{support(counts.yes):>{COUNT_WIDTH}}{counts.no:>{COUNT_WIDTH}}"
        f"{counts.refused:>{REFUSED_WIDTH}}{chosen:>{CHOSEN_WIDTH}}"
        f"{cell(counts.precision):>{PRECISION_WIDTH}}{cells}"
    )


def question_parts(
    question: QuestionReport | ChoiceReport,
    thresholds: Sequence[float],
    shipped: Shipped,
    number: int,
) -> list[tuple[str, str]]:
    """A yes-or-no question's row, or a choice question's row per class: its name as row_names gives it and one run's cells, the labels' yes and no, the refusals, how often the route chose the class, and a yes-or-no question's average precision.

    A choice question refused on every unit has no row: the report lists a choice question
    once some call answered it with a class, and its refusals stand on the overall row where it
    defines the overall.
    """

    if isinstance(question, QuestionReport):
        counts = RowCounts(
            question.positives,
            question.negatives,
            question.refusals,
            None,
            question.average_precision,
        )
        (name,) = row_names(question, shipped, number)
        return [(name, question_cells(counts, question.rates, thresholds))]

    return [
        (
            name,
            question_cells(
                RowCounts(
                    rates.truths,
                    question.with_truth - rates.truths,
                    question.refusals,
                    rates.chosen,
                    None,
                ),
                rates.rates,
                thresholds,
            ),
        )
        for name, rates in zip(
            row_names(question, shipped, number), question.classes, strict=True
        )
    ]


def question_table(
    block: VersionReport, thresholds: Sequence[float], shipped: Shipped
) -> dict[str, str]:
    """One run's cells per row of the questions table, by row name, in the block's order."""

    return {
        name: cells
        for number, question in enumerate(block.questions, 1)
        for name, cells in question_parts(question, thresholds, shipped, number)
    }


def merged[Key](
    tables: Sequence[Mapping[Key, str]], blank: str
) -> list[tuple[Key, str]]:
    """The rows of the runs' tables side by side: every row any run has, in order of first appearance, each run's cells or the blank where it lacks the row."""

    keys: dict[Key, None] = {}
    for table in tables:
        keys.update(dict.fromkeys(table))

    return [(key, "".join(table.get(key, blank) for table in tables)) for key in keys]


def set_header(labels: Sequence[str] | None, indent: int, group: int) -> list[str]:
    """The runs' labels over their column groups, one line, or none for a single-run report, whose table carries no label."""

    if labels is None:
        return []

    return [" " * indent + "".join(f"{label:>{group}}" for label in labels)]


def question_lines(
    blocks: Sequence[VersionReport],
    labels: Sequence[str] | None,
    thresholds: Sequence[float],
    columns: Columns,
    shipped: Shipped,
) -> list[str]:
    """The table of the questions across the runs: the runs' labels over their groups, none for a single-run report, a header, then a row per question or per class of a choice question.

    Each row carries each run's counts and recall/precision/f1 and the errors per threshold.
    """

    group = (
        2 * COUNT_WIDTH
        + REFUSED_WIDTH
        + CHOSEN_WIDTH
        + PRECISION_WIDTH
        + RATE_WIDTH * len(thresholds)
    )
    blank = (
        f"{'-':>{COUNT_WIDTH}}{'-':>{COUNT_WIDTH}}{'-':>{REFUSED_WIDTH}}"
        f"{'-':>{CHOSEN_WIDTH}}{'-':>{PRECISION_WIDTH}}{dash_cells(thresholds)}"
    )
    header = (
        f"{'yes':>{COUNT_WIDTH}}{'no':>{COUNT_WIDTH}}{'refused':>{REFUSED_WIDTH}}"
        f"{'chosen':>{CHOSEN_WIDTH}}{'pr-auc':>{PRECISION_WIDTH}}"
        f"{threshold_cells(thresholds)}"
    )
    lines = set_header(labels, columns.question, group)
    lines.append(f"{'question':<{columns.question}}" + header * len(blocks))
    tables = [question_table(block, thresholds, shipped) for block in blocks]
    for name, cells in merged(tables, blank):
        lines.append(f"{name:<{columns.question}}{cells}")

    return lines


def threshold_figures(figures: Iterable[tuple[float, float | None, int]]) -> str:
    """Figures per threshold as one line's cells: the threshold, the figure, and the runs it is over."""

    return " ".join(
        f"@{label(threshold)} {cell(figure)} over {count}"
        for threshold, figure, count in figures
    )


def mean_precision_line(block: VersionReport, label: str | None) -> str:
    """The macro mean of the measured leaves' average precision, with the leaves it is over, under the run's label when there are several."""

    named = "" if label is None else f", {label}"
    mean = block.mean_average_precision

    return f"mean leaf pr-auc{named}: {cell(mean.mean)} over {mean.leaves}"


def spread_lines(blocks: Sequence[VersionReport]) -> list[str]:
    """The spread across each set's runs under the version, once per set that has one: the f1 on the overall question per threshold."""

    lines = []
    seen: set[str] = set()
    for block in blocks:
        spread = block.spread
        if spread is None or block.set in seen:
            continue

        seen.add(block.set)
        lines.append(
            f"spread, {block.set} over {spread.runs} runs, overall f1: "
            + threshold_figures(
                (rate.threshold, rate.spread, rate.runs) for rate in spread.overall_f1
            )
        )

    return lines


def version_header(
    blocks: Sequence[VersionReport], labels: Sequence[str] | None, number: int
) -> str:
    """One version's header: the version by its number among the report's, the file by its hash, the tokenizer and the reader rule by their closed sets, the units recorded per run, and the question texts' length.

    The version's number is its order of first appearance; an earlier reader rule is said as
    earlier; each run's recorded count carries its run's label unless the report has one run.
    """

    first = blocks[0]
    if labels is None:
        recorded = str(first.recorded)
    else:
        recorded = ", ".join(
            f"{block.recorded} ({label})"
            for block, label in zip(blocks, labels, strict=True)
        )
    rule = known_place(first.reader_rule, (READER_RULE,), "earlier")

    return (
        f"questions file {number} of the report, sha256 {first.questions_sha256}, "
        f"prompts file sha256 {first.prompts_sha256}, "
        f"tokenizer {first.tokenizer}, reader rule {rule}, "
        f"recorded {recorded}, question texts {first.question_texts.find} characters"
    )


def version_lines(
    blocks: Sequence[VersionReport],
    labels: Sequence[str] | None,
    thresholds: Sequence[float],
    columns: Columns,
    number: int,
    shipped: Shipped,
) -> list[str]:
    """One version's block across the runs that carry it: its header, and when a listed unit has a record under it in some run, the questions table, each run's mean line and the spreads.

    Args:
        blocks: the version's block of each run that carries it, in the runs' order.
        labels: the label of each block's run, or None for a report of one run, whose table carries no label anywhere, however many versions it holds.
        thresholds: the report's thresholds, the rate columns.
        columns: the name columns' widths over the whole report.
        number: the version's number among the report's, in order of first appearance.
        shipped: the set's names, which a stored question or class prints as when equal to one, else by its number.
    """

    lines = [version_header(blocks, labels, number)]
    if all(block.recorded == 0 for block in blocks):
        return lines

    labelled = list(zip(blocks, labels or [None] * len(blocks), strict=True))
    lines.append("")
    lines.extend(question_lines(blocks, labels, thresholds, columns, shipped))
    lines.append("")
    lines.extend(mean_precision_line(block, label) for block, label in labelled)
    lines.extend(spread_lines(blocks))

    return lines


def run_labels(report: Report) -> dict[tuple[str, int], str]:
    """Each run's label in the table: the set's name, with the run's number where the set has several runs."""

    runs = Counter(run.name for run in report.sets)

    return {
        (run.name, run.run): f"{run.name} run {run.run}"
        if runs[run.name] > 1
        else run.name
        for run in report.sets
    }


def grouped_versions(report: Report) -> list[list[VersionReport]]:
    """The report's blocks grouped by version, in the report's order, the runs in order within each."""

    groups: dict[Version, list[VersionReport]] = {}
    for block in report.versions:
        key = (
            block.questions_sha256,
            block.prompts_sha256,
            block.tokenizer,
            block.reader_rule,
        )
        groups.setdefault(key, []).append(block)

    return list(groups.values())


def set_lines(report: Report, labels: Mapping[tuple[str, int], str]) -> list[str]:
    """The opening lines on the runs: for one run its units file and what was recorded and missing, on separate lines as before, and one line per run naming it when there are several."""

    recorded = Counter[tuple[str, int]]()
    for block in report.versions:
        recorded[block.set, block.run] += block.recorded

    if len(report.sets) == 1:
        (run,) = report.sets
        return [
            f"units {run.units}, sha256 {run.units_sha256}",
            f"recorded {recorded[run.name, run.run]}, missing {len(run.missing)}",
        ]

    return [
        f"set {labels[run.name, run.run]}: units {run.units}, sha256 {run.units_sha256}, "
        f"recorded {recorded[run.name, run.run]}, missing {len(run.missing)}"
        for run in report.sets
    ]


def missing_lines(report: Report, labels: Mapping[tuple[str, int], str]) -> list[str]:
    """The units no record covers, per run that has any, under the run's label when there are several."""

    lines = []
    for run in report.sets:
        if not run.missing:
            continue

        named = "" if len(report.sets) == 1 else f", {labels[run.name, run.run]}"
        lines.append("")
        lines.append(f"missing{named}")
        lines.extend(f"  {unit.session} {unit.uuid}" for unit in run.missing)

    return lines


def table_of(report: Report, shipped: Shipped) -> str:
    """The report as a fixed-width table of the JSON's content: the runs' units files and the thresholds, a block per version of the records with the runs side by side, and the units no record covers."""

    thresholds = " ".join(label(threshold) for threshold in report.thresholds)
    columns = columns_of(report, shipped)
    labels = run_labels(report)
    opening = set_lines(report, labels)
    lines = [
        *opening[: len(opening) - 1 if len(report.sets) == 1 else len(opening)],
        f"thresholds {thresholds}, recall/precision/f1 and false positives/false negatives per threshold, - where undefined",
        "yes marked ! with no positive, unmeasured, and ? with one, anecdotal",
        "pr-auc the average precision over the units ranked by probability, ties one step, a refusal or a unit with no record below all, - with no positive",
    ]
    if len(report.sets) == 1:
        lines.append(opening[-1])

    several = len(report.sets) > 1
    for number, blocks in enumerate(grouped_versions(report), 1):
        lines.append("")
        lines.extend(
            version_lines(
                blocks,
                [labels[block.set, block.run] for block in blocks] if several else None,
                report.thresholds,
                columns,
                number,
                shipped,
            )
        )

    lines.extend(missing_lines(report, labels))

    return "\n".join(lines) + "\n"

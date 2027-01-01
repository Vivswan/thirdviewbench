"""The scan leaf's run: the chain in order, the walk to the hit list, the phrase selection, the judgement and the fold to the pairs table, the figures around the kept pairs to the report, and the three files published whole under --out."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.scan import (
    POPULATION,
    Counts,
    HitRow,
    LabelRow,
    PairRow,
    ScanReport,
)
from thirdviewbench.contracts.sessions import LogFormat, RelayPattern
from thirdviewbench.data.scan.boundary import guarded
from thirdviewbench.data.scan.context import context_report
from thirdviewbench.data.scan.hits import Root, Walked, walk_hits
from thirdviewbench.data.scan.logs import (
    READERS,
    Line,
    Reader,
    ReplyLine,
    neighbours_of,
    read_log,
)
from thirdviewbench.data.scan.pairs import (
    Judged,
    Key,
    Located,
    fold_copies,
    judged,
    labels_by_key,
    labels_check,
    pair_rows,
    selected,
)
from thirdviewbench.data.scan.shape import shape_of
from thirdviewbench.readers.refused import why

# The three files under --out, written in this order.
HITS = "hits.tsv"
PAIRS = "pairs.tsv"
REPORT = "report.json"

# The suffix a file is written under before it replaces the one in place.
PART = ".part"

# How a refusal names the output folder, the flag that gave it.
OUT = "--out"


@dataclass(frozen=True)
class Options:
    """One run's command line: the roots in flag order, the three term groups in file order, the labels when given, the folder the three files go into, the format adapter every log is read through, and the relay patterns, none without --relay-patterns."""

    roots: tuple[Root, ...]
    keywords: tuple[str, ...]
    phrases: tuple[str, ...]
    next_turn: tuple[str, ...]
    labels: tuple[LabelRow, ...] | None
    out: Path
    log_format: LogFormat
    patterns: tuple[RelayPattern, ...]

    @property
    def reader(self) -> Reader:
        """The adapter the logs are read through."""

        return READERS[self.log_format]


@dataclass(frozen=True)
class Around:
    """What the report reads around one kept pair: the text of the reply before and after its turn, the context size of the reply before, and whether the next reader turn holds a next-turn term."""

    before: str | None
    after: str | None
    before_context: int | None
    again: bool


@dataclass
class Gathered:
    """What the report stage read from the logs of the kept pairs: around each pair in kept order, every reply's context size, and the logs read."""

    arounds: list[Around] = field(default_factory=list)
    all_contexts: list[int] = field(default_factory=list)
    sessions: int = 0


@dataclass(frozen=True)
class Scanned:
    """What a run hands back: the report as written, and every refusal of the walk as one line, for stderr."""

    report: ScanReport
    refused: list[str]


def holds_term(text: str, terms: Sequence[str]) -> bool:
    """Whether the text holds a term, matched lowercase as the walk matched the keywords."""

    low = text.lower()

    return any(term in low for term in terms)


def around_of(
    lines: Sequence[Line], pair: Located, next_turn: Sequence[str], reader: Reader
) -> Around:
    """What sits around the pair's turn in its log."""

    found = neighbours_of(lines, pair.hit.turn.index, reader)
    before = None
    before_context = None
    if found.before is not None:
        before = found.before.text
        before_context = found.before.context

    after = None
    if found.after is not None:
        after = found.after.text

    again = found.next_reader is not None and holds_term(
        found.next_reader.text, next_turn
    )

    return Around(before, after, before_context, again)


def reply_contexts(lines: Sequence[Line]) -> list[int]:
    """The context size of every reply with text and a usage in the log, as the base rate counts them."""

    sizes = []
    for line in lines:
        if not isinstance(line, ReplyLine) or line.text.strip() == "":
            continue

        if line.context > 0:
            sizes.append(line.context)

    return sizes


def gathered(
    kept: Sequence[Located], next_turn: Sequence[str], reader: Reader
) -> Gathered:
    """Each log of the kept pairs read once more through `reader`: what sits around each pair, and the context size of every reply.

    Raises:
        ValueError: a log the walk read cannot be read now, by its place and the error's kind.
    """

    by_path: dict[Path, list[Located]] = {}
    for pair in kept:
        by_path.setdefault(pair.hit.path, []).append(pair)

    found: dict[Key, Around] = {}
    result = Gathered(sessions=len(by_path))
    for path, pairs in by_path.items():
        try:
            lines = read_log(path, reader).lines
        except OSError as error:
            refuse(ValueError(f"{pairs[0].hit.log}: {why(error)}"))

        for pair in pairs:
            found[pair.key] = around_of(lines, pair, next_turn, reader)
        result.all_contexts.extend(reply_contexts(lines))

    result.arounds = [found[pair.key] for pair in kept]

    return result


def week_of(timestamp: str) -> str:
    """The ISO week of a timestamp, YYYY-Www."""

    year, week, _ = datetime.fromisoformat(timestamp).isocalendar()

    return f"{year}-W{week:02d}"


def counts_of(
    walked: Walked,
    phrase_rows: int,
    judgement: Judged,
    kept: Sequence[Located],
    arounds: Sequence[Around],
    keywords: Sequence[str],
) -> Counts:
    """The counts over the chain."""

    folds = Counter(row.fold for row in judgement.located if row.fold is not None)
    weeks = Counter(week_of(row.hit.row.timestamp) for row in kept)
    prefixes = [
        row.hit.row.prefix.lower()
        for row, around in zip(kept, arounds, strict=True)
        if around.before is not None
    ]

    return Counts(
        logs=walked.logs,
        logs_refused=walked.logs_refused,
        lines_refused=walked.lines_refused,
        human_turns=walked.human_turns,
        hits=len(walked.hits),
        phrase_rows=phrase_rows,
        relay=judgement.relay,
        located=len(judgement.located),
        pairs=len(kept),
        folded_copies=folds["copy"],
        folded_resends=folds["resend"],
        corrected_again=sum(1 for around in arounds if around.again),
        per_week=dict(sorted(weeks.items())),
        per_keyword=[
            sum(1 for prefix in prefixes if keyword in prefix) for keyword in keywords
        ],
    )


def report_of(
    options: Options,
    walked: Walked,
    phrase_rows: int,
    judgement: Judged,
    kept: Sequence[Located],
) -> ScanReport:
    """The report over the chain: the counts, the figures around the kept pairs, and the labels check under --labels, every figure over the kept pairs."""

    found = gathered(kept, options.next_turn, options.reader)
    replies_before = [
        around.before for around in found.arounds if around.before is not None
    ]
    replies_after = [
        around.after for around in found.arounds if around.after is not None
    ]
    both = [
        (around.before, around.after)
        for around in found.arounds
        if around.before is not None and around.after is not None
    ]
    failing = [
        around.before_context
        for around in found.arounds
        if around.before_context is not None
    ]

    labels = None
    if options.labels is not None:
        labels = labels_check(options.labels, judgement.located, kept)

    return ScanReport(
        population=POPULATION,
        counts=counts_of(
            walked, phrase_rows, judgement, kept, found.arounds, options.keywords
        ),
        shape=shape_of(replies_before, replies_after, both),
        context=context_report(failing, found.all_contexts, found.sessions),
        labels=labels,
    )


def tsv_of(model: type[BaseModel], rows: Sequence[BaseModel]) -> str:
    """The rows as a TSV: the contract's columns as the header, then one line per row."""

    lines = ["\t".join(model.model_fields)]
    lines.extend(
        "\t".join(str(value) for value in row.model_dump().values()) for row in rows
    )

    return "\n".join(lines) + "\n"


def publish(path: Path, content: str) -> None:
    """The content at `path`, written whole: a part file beside it, then moved into place, so a write that stops short leaves the file before it."""

    part = path.with_name(path.name + PART)
    try:
        part.write_text(content, encoding="utf-8")
        part.replace(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def scan(options: Options) -> Scanned:
    """Run the chain and publish the three files under --out, each whole, in order: hits.tsv, pairs.tsv, report.json.

    Raises:
        ValueError: a root or a folder under it cannot be listed, a log the walk read cannot be read by the report stage, or --out or a file under it cannot be written, each by place and kind and never by path.
    """

    walked = walk_hits(options.roots, options.keywords, options.reader)
    phrase_rows = selected(walked.hits, options.phrases)
    judgement = judged(phrase_rows, options.log_format, options.patterns)
    kept = fold_copies(judgement.located)
    rows = pair_rows(kept, labels_by_key(options.labels or ()))
    report = report_of(options, walked, len(phrase_rows), judgement, kept)

    guarded(OUT, lambda: options.out.mkdir(parents=True, exist_ok=True))
    hits = tsv_of(HitRow, [hit.row for hit in walked.hits])
    guarded(f"{OUT}: {HITS}", lambda: publish(options.out / HITS, hits))
    guarded(
        f"{OUT}: {PAIRS}", lambda: publish(options.out / PAIRS, tsv_of(PairRow, rows))
    )
    body = report.model_dump_json(indent=2) + "\n"
    guarded(f"{OUT}: {REPORT}", lambda: publish(options.out / REPORT, body))

    return Scanned(report, walked.refused)

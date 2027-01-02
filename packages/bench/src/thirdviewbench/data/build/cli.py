"""The root branch of the command tree: build, check, embed, continue and the draft leaf's own module, their runners, registered by the shared command module.

`thirdviewbench root build <root> (--from RECORDS | --dry-run RECORDS...) [--report FILE]`,
`thirdviewbench root check <root> [--near-duplicate COSINE] [--report FILE]`, `thirdviewbench root embed
<root> --model NAME:ID <endpoint groups> [flags]` and `thirdviewbench root continue <root> --compactors NAME:ID[:WINDOW]...
--prompts FILE <endpoint groups> [flags]`; the draft leaf mounts here from its own module.
"""

import argparse
import os
import re
import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path

from pydantic import BaseModel

from thirdviewbench.arguments import (
    MODEL_ID,
    NEEDLE_FILE,
    NO_MODEL_ID,
    ONE_GROUP,
    WORKER_FAILURES,
    Commands,
    GivenFolder,
    ModelFlag,
    add_endpoint_groups,
    at_least_one,
    cosine,
    count,
    file,
    folder_as_given,
    given_existing_folder,
    given_output_folder,
    grouped_model,
    main_checkout,
    output_file,
    output_folder,
    placed_at,
    refusal,
)
from thirdviewbench.client import credentials_of
from thirdviewbench.code import CodeError
from thirdviewbench.contracts.build import BuildReport, CheckReport
from thirdviewbench.contracts.continuations import ContinuePrompts
from thirdviewbench.contracts.refusal import Given, RefusalError, refuse
from thirdviewbench.contracts.root import (
    HEAD_TAIL,
    HEAD_TAIL_VERSION,
    TIER_NAMES,
    Truncation,
)
from thirdviewbench.contracts.store import TIER_FILE
from thirdviewbench.data.audit.call.chat import SAID_WIDTH, RetriedKind
from thirdviewbench.data.build.build.build import (
    dry_run,
    dry_run_problems,
    dry_run_summary,
    problem_line,
    summary_of,
    write,
)
from thirdviewbench.data.build.check.readers import one_line
from thirdviewbench.data.build.check.run import check
from thirdviewbench.data.build.continuations.compaction import Compactor
from thirdviewbench.data.build.continuations.continuations import (
    DEFAULT_PARALLEL,
    ContinueOptions,
    clean_line,
    continue_tier,
)
from thirdviewbench.data.build.draft.cli import add_draft
from thirdviewbench.data.build.embed.embed import DEFAULT_WINDOW, Options, embed
from thirdviewbench.data.build.queues import QUOTAS, QueuesError, written
from thirdviewbench.data.build.queues import Options as QueueOptions
from thirdviewbench.data.build.text.truncation import REFERENCE, TRUNCATION_FLAGS
from thirdviewbench.data.survey.cli import sources_dir
from thirdviewbench.data.survey.sources.loader import RegistryError, registries
from thirdviewbench.data.survey.sources.registry import DOMAIN_WEIGHTS
from thirdviewbench.readers.needles import STORE_KINDS, Needles, read_needles
from thirdviewbench.readers.question_sets import SetSource, read_set
from thirdviewbench.readers.refused import FileRefusalError, os_words, why
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import is_file_at, is_folder_at
from thirdviewbench.retry import RETRY, Retry
from thirdviewbench.workers import GroupedModel

# The parser's probe's words for a text the system takes no call on, one with a NUL byte.
UNUSABLE = "not a usable path"

# Where a held session's record goes when --work names no folder: under the main checkout, beside the audit's working files.
WORK_UNDER_MAIN = "work/continue"

# A compactor's window after its last colon: a run of ASCII digits, so a digit of another script is part of the id.
WINDOW = re.compile(r"[0-9]+")


def line_out(text: str) -> None:
    """One stdout line: the text with its line breaks folded and its other characters as they are, so a flag's text as typed never splits a line."""

    print(one_line(text))


def line_err(text: str) -> None:
    """One stderr line, folded as line_out folds."""

    print(one_line(text), file=sys.stderr)


def as_is(line: str) -> str | None:
    """A line printed as the command words it, the printer of every command but the one with a check of its own."""

    return line


def end_on_problems(
    problems: list[str], where: str, *, said: Callable[[str], str | None] = as_is
) -> None:
    """Each problem on its own stderr line and the count last, every line through `said` then line_err, then exit 1; nothing at all when there is none.

    Args:
        problems: one line each, as the command words them.
        where: what the count closes with after "problem(s)": under a tier.
        said: the command's printer, what every line passes before it is printed, None for a line it keeps back; the line as it is for every command but root continue, whose lines pass its check.
    """

    if not problems:
        return

    for line in [*problems, f"{len(problems)} problem(s) {where}"]:
        printed = said(line)
        if printed is not None:
            line_err(printed)
    raise SystemExit(1)


def tier_refusal(report: Given, root: Given, resolved: Path, tier: Path) -> str | None:
    """Why the report's place stands wrong against the tier: under it, where the run would overwrite its own files or root check would find it, or above it, which the build would make a folder of; None when it is clear of both.

    Said with the flags' text as given; the question is asked over the two paths the caller
    resolved once.
    """

    if resolved.is_relative_to(tier):
        return f"{report} sits under the tier {root}"

    if tier.is_relative_to(resolved):
        return f"{report} is above the tier {root}"

    return None


def report_refusal(
    report: Given,
    root: Given,
    resolved: Path,
    tier: Path,
    records: Path | None,
    kind: type[BaseModel],
) -> str | None:
    """Why --report cannot go where it points: a folder, the input itself, a place under or above the tier, as tier_refusal has them, or a file that is no report of this command.

    Each is said with the flags' text as given, never a resolved path. A report of this command
    already there, its own earlier run's, is written over; any other file the write would replace
    is refused.

    Args:
        report: the report's path as typed.
        root: the tier as given.
        resolved: the report's path resolved, by the caller, under its own guard; the run makes its folder and writes there.
        tier: the tier resolved, by the caller, under its own guard.
        records: the input as given, None for a command without one.
        kind: the report's contract, which a file already at the place is read under.
    """

    if is_folder_at(resolved):
        return f"{report} is a folder"

    if records is not None and resolved == records.resolve():
        return f"{report} is the input"

    against_tier = tier_refusal(report, root, resolved, tier)
    if against_tier is not None:
        return against_tier

    if is_file_at(resolved) and not reads_as(resolved, kind):
        return f"{report} is a file that is no report of this command"

    return None


def reads_as(path: Path, kind: type[BaseModel]) -> bool:
    """Whether the file reads as a record of the kind: an earlier report of the command, which a run writes over; a file of any other shape or one that cannot be read is not."""

    try:
        kind.model_validate_json(path.read_bytes())
    except OSError, ValueError:
        return False

    return True


def report_path_of(
    args: argparse.Namespace,
    root: Given,
    records: Path | None,
    kind: type[BaseModel],
) -> Path | None:
    """--report resolved once, so the guard, the folder and the write see one place, None when the flag was not given; a place that would harm ends the command as a usage error before the run.

    A tier or a report no path can be made of, one with a NUL byte, names its own flag; a
    refusal's line folds a line break the flags' text holds. Made on the path as given, a '..' in
    it left an empty source folder under the tier.
    """

    if args.report is None:
        return None

    try:
        tier = Path(root).resolve()
    except ValueError:
        args.command.error(one_line(f"root: {UNUSABLE}"))

    try:
        resolved = Path(args.report).resolve()
    except ValueError:
        args.command.error(one_line(f"--report: {UNUSABLE}"))

    refused = report_refusal(args.report, root, resolved, tier, records, kind)
    if refused is not None:
        args.command.error(one_line(f"--report: {refused}"))

    return resolved


def write_report(path: Path, report: BaseModel, command: str) -> None:
    """The report as JSON at the path, its folder made; a write that fails is exit 1 by the command's name and the error's kind, the run's own writes left as they are."""

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except OSError as failure:
        line_err(f"{command}: --report: {os_words(failure)}")
        raise SystemExit(1) from failure


@contextmanager
def ending_on(command: str) -> Generator[None]:
    """A run's OS error or ValueError ended on one stderr line by the command's name, exit 1: the OS error by its kind's words, the other by its own text."""

    try:
        yield
    except OSError as failure:
        line_err(f"{command}: {os_words(failure)}")
        raise SystemExit(1) from failure
    except ValueError as error:
        line_err(f"{command}: {error}")
        raise SystemExit(1) from error


def run_dry_build(args: argparse.Namespace, truncation: Truncation) -> None:
    """The dry run over args.dry_run's files against the tier at args.root: one stdout line per file, one stderr line per problem opened by the file's position with the count last, exit 1 on any, nothing written."""

    with ending_on("root build"):
        outcomes = dry_run(args.dry_run, args.root, truncation)

    count = len(outcomes)
    for position, outcome in enumerate(outcomes, 1):
        line_out(dry_run_summary(position, count, outcome))

    problems = [
        line
        for position, outcome in enumerate(outcomes, 1)
        for line in dry_run_problems(position, count, outcome)
    ]
    end_on_problems(
        problems, f"over {count} file(s), nothing written under {args.root.given}"
    )


def run_root_build(args: argparse.Namespace) -> None:
    """Build the tier at args.root from the records at args.records under the truncation the three tool-output flags declare, or under --dry-run say what the landing of each file given would refuse and write nothing.

    The summary goes to stdout, one line per problem to stderr with the count last, exit 1 on any,
    and the report as JSON to --report when given, problems included. The report's place and the
    flags' combination are refused before the run, so a bad one never costs a build, and a report
    that cannot be written after one is exit 1 with the tier left as written. A dry run prints one
    stdout line per file and opens every stderr line with the file's position.
    """

    if args.dry_run is not None and args.report is not None:
        args.command.error(
            one_line("--report: a dry run writes nothing, the report included")
        )

    report_path = report_path_of(args, args.root.given, args.records, BuildReport)
    try:
        truncation = validated(
            {
                "name": HEAD_TAIL,
                "version": HEAD_TAIL_VERSION,
                "threshold": args.tool_output_threshold,
                "head": args.tool_output_head,
                "tail": args.tool_output_tail,
            },
            Truncation,
        )
    except RefusalError as error:
        args.command.error(
            one_line(f"{TRUNCATION_FLAGS}: {'; '.join(error.problems())}")
        )

    if args.dry_run is not None:
        run_dry_build(args, truncation)
        return

    with ending_on("root build"):
        report = write(args.records, args.root, truncation)

    if report_path is not None:
        write_report(report_path, report, "root build")

    if report.problems:
        for problem in report.problems:
            line_err(problem_line(problem))
        line_err(
            f"{len(report.problems)} problem(s), nothing written under {args.root.given}"
        )
        raise SystemExit(1)

    for line in summary_of(report):
        line_out(line)


def run_root_queues(args: argparse.Namespace) -> None:
    """Build the queues artifact at --out from the staged tiers, the survey folder and the check reports, one per tier: one line per bucket on stdout with its counts, exit 1 on a refusal by its position and kind.

    Every line goes through line_out or line_err, the parser error through one_line.
    """

    try:
        sources = registries(args.sources_dir)
    except (RegistryError, CodeError) as error:
        args.command.error(one_line(f"--sources-dir: {error}"))

    options = QueueOptions(
        tiers=[tier.path for tier in args.tiers],
        survey=args.survey.path,
        reports=tuple(args.report),
        sources=sources,
        quotas=QUOTAS,
        domain_weights=DOMAIN_WEIGHTS,
        out=args.out,
    )
    try:
        artifact = written(options)
    except OSError as failure:
        line_err(f"root queues: {os_words(failure)}")
        raise SystemExit(1) from failure
    except QueuesError as error:
        line_err(f"root queues: {error}")
        raise SystemExit(1) from error

    for queue in artifact.queues:
        # The bucket by its three closed words, never the record's own text.
        bucket = "/".join(
            part
            for part in (queue.tier, queue.pillar, queue.domain)
            if part is not None
        )
        line_out(
            f"{bucket}: {len(queue.items)} queued, quota {queue.quota}, {queue.dropped} dropped"
        )
    reasons = [item.reason for item in artifact.left_out]
    line_out(
        f"left out: {len(reasons)}, {reasons.count('no domain')} without a domain, "
        f"{reasons.count('no quota')} without a quota"
    )


def run_root_check(args: argparse.Namespace) -> None:
    """Check the tier at args.root: one line per check on stdout, the phase first, one per problem on stderr with the count last, exit 1 on any; every line through line_out or line_err.

    The report goes as JSON to --report when given, the sessions the near-duplicate pairs drop in
    it, written before the problems are read, so a refused check leaves its record; the tier's
    spelling as typed is what the report and every line carry, never a resolved path, a line
    break in it folded on every line, an OS error's place included, and kept in the report; the
    tier's identity in the report is its resolved folder's name, and whether the pairs were checked.
    """

    report_path = report_path_of(args, args.root.given, None, CheckReport)
    try:
        checked = check(args.root, args.near_duplicate)
    except OSError as failure:
        line_err(f"root check: {os_words(failure)}")
        raise SystemExit(1) from failure

    if report_path is not None:
        if checked.tier not in TIER_NAMES:
            line_err("root check: --report: the root is not named for a tier")
            raise SystemExit(2)

        report = CheckReport(
            root=args.root.given,
            tier=checked.tier,
            phase=checked.phase,
            near_duplicate=checked.threshold,
            pairs_checked=checked.pairs_checked,
            dropped=checked.dropped,
        )
        write_report(report_path, report, "root check")

    for outcome in checked.outcomes:
        line_out(f"{outcome.name}: {outcome.covered}")

    problems = [
        f"{outcome.name}: {problem}"
        for outcome in checked.outcomes
        for problem in outcome.problems
    ]
    end_on_problems(problems, f"under {args.root.given}")


def run_root_embed(args: argparse.Namespace) -> None:
    """Fill the embeddings table of every source under args.root: one line per source on stdout, one per problem on stderr with the count last, exit 1 on any."""

    options = Options(
        root=args.root,
        model=args.model,
        endpoints=args.endpoints,
        window=args.window,
        retry=Retry(retries=args.retries, backoff=args.backoff, cap=args.backoff_cap),
    )

    try:
        outcomes = embed(options)
    except OSError as failure:
        line_err(f"root embed: {os_words(failure)}")
        raise SystemExit(1) from failure
    except ValueError as error:
        line_err(f"root embed: {error}")
        raise SystemExit(1) from error

    for outcome in outcomes:
        line_out(
            f"{outcome.source}: {outcome.rows} row(s), {outcome.added} added, "
            f"{outcome.replaced} replaced, {outcome.cut} cut, {outcome.calls} call(s)"
        )

    problems = [problem for outcome in outcomes for problem in outcome.problems]
    end_on_problems(problems, f"under {args.root.given}")


def compactor(text: str) -> Compactor:
    """A compactor as NAME:model[:window]: a model as grouped_model reads one, and after its last colon a whole number, the window in tokens each request stays within, which Compactor lowers to the model's cap.

    The cap is the model's input limit over its count ratio, the largest measured among posts at
    or above a tenth of the limit, the limit alone for a model with no measurement, and none for a
    model the table lacks, which stays uncapped. An id that ends in a colon and digits is read as
    windowed, so such a model names its window outright.
    """

    model = grouped_model(text)
    head, colon, tail = model.id.rpartition(":")
    if not colon or WINDOW.fullmatch(tail) is None:
        return Compactor(model.endpoint, model.id)

    if MODEL_ID.fullmatch(head) is None:
        raise argparse.ArgumentTypeError(NO_MODEL_ID)

    if int(tail) < 1:
        raise argparse.ArgumentTypeError("a window is one token or more")

    return Compactor(model.endpoint, head, int(tail))


def prompts_file(text: str) -> SetSource[ContinuePrompts]:
    """The prompts file at `text`, read here so a malformed file is the flag's usage error before any call, by the file's name, the place and the kind."""

    try:
        return read_set(Path(text), ContinuePrompts)
    except OSError as unread:
        refuse(refusal(why(unread)))
    except FileRefusalError as error:
        refuse(argparse.ArgumentTypeError(f"{error}"))


def default_work() -> GivenFolder:
    """The work folder of a run that names none: WORK_UNDER_MAIN under the main checkout, through the same guard as a named one, said by its name under the checkout and never by the resolved path. Asked only when a run needs it, since it asks git.

    Raises:
        argparse.ArgumentTypeError: the folder cannot be used, in the guard's own fixed words, for the command's own printer to place at --work; the parser's error path is not used after the parse.
    """

    return GivenFolder(
        Given(WORK_UNDER_MAIN), output_folder(str(main_checkout() / WORK_UNDER_MAIN))
    )


def retried_clause(retried_by_kind: Mapping[RetriedKind, int]) -> str:
    """The per-source line's tail for the retried calls, `, <n> retried (<kind> <count>, ...)` with the kinds in the flags' order; nothing when no call was retried, so that line reads as before."""

    if not retried_by_kind:
        return ""

    listed = ", ".join(f"{kind} {count}" for kind, count in retried_by_kind.items())

    return f", {sum(retried_by_kind.values())} retried ({listed})"


def rejudged_clause(rejudged: int) -> str:
    """The per-source line's tail for the landed rows the re-judge held, `, <n> landed row(s) re-judged and held`; nothing at zero, so that line reads as before."""

    if not rejudged:
        return ""

    return f", {rejudged} landed row(s) re-judged and held"


def pointed_needles() -> Needles | None:
    """The needle file NEEDLE_FILE names, read with the store's kinds, None when the variable is unset or empty: what a held reason's route line is scrubbed through and every row's strings are held to, with no flag of the command's own.

    Every refusal is in fixed words for the command's own printer, never the parser's error
    path, which prints unchecked: a variable naming no file is refused by the variable and the
    kind, in the words the parser's file type uses; a stat the system refuses is the errno's
    words, placed at the variable.

    Raises:
        OSError: the file cannot be seen or read, placed at the variable.
        ValueError: the variable names no file; or a line of the file is no entry, by the variable, the line and the kind.
    """

    text = os.environ.get(NEEDLE_FILE)
    if not text:
        return None
    path = Path(text)
    with placed_at(NEEDLE_FILE):
        is_file = is_file_at(path)
    if not is_file:
        raise ValueError(f"{NEEDLE_FILE}: not a file")

    with placed_at(NEEDLE_FILE):
        return read_needles(path, STORE_KINDS, NEEDLE_FILE)


def run_root_continue(args: argparse.Namespace) -> None:
    """Fill the continuations file of every source under args.root through the two stages, and print the run.

    One line per source on stdout, then per compactor the count ratio its posts measured
    against the cap table, the report's name under the work folder, and tier.yaml's line last;
    one line per problem on stderr with the count last, exit 1 on any.

    A source's line carries its retried calls by kind and the landed rows the re-judge held,
    each clause only when its count is above zero. A count ratio line names, per compactor the
    cap table holds, the largest ratio at or above a tenth of the row's limit beside the table's
    figure, the largest overall and the largest provider count seen; a ratio over the table's,
    or a count over the limit on a post the window admits, is a problem line at the session's
    row. The configured credentials are read once
    here, from the groups' flags and this process's environment, for the asker's clients and
    for the check every record and every printed line pass. The one printer: every line this
    command prints, a source's, the tier file's, a problem, the count and a refusal's, passes
    printed(), clean_line() over the needles and the credentials as far as they were read when
    the line is printed, and a line clean_line() keeps back is not printed at all. The
    credentials are read first, before the needle file, so the printer's set is complete before
    any refusal can print (the needle reader refuses in fixed words, the place and the kind,
    never a line's text, so what the order guards is a credential spelled like those fixed
    words); and no refusal after the parse goes through the parser's own error
    path, which prints the usage and the message unchecked: the needle file's refusal is a
    ValueError and the default work folder's the guard's own ArgumentTypeError, each printed
    here through printed(), exit 1; and main()'s interruption notice, the one line printed
    outside this function, asks printed() too, through the namespace's `said`.
    """

    compactors: list[Compactor] = args.compactors
    needles: Needles | None = None
    credentials: frozenset[str] = frozenset()

    def printed(line: str) -> str | None:
        return clean_line(line, needles, credentials)

    # main() asks this printer for the interruption notice, so a stop after the reads is held to the same set; before the reads the set is empty and the notice is the fixed words.
    args.said = printed

    def out(line: str) -> None:
        cleaned = printed(line)
        if cleaned is not None:
            line_out(cleaned)

    def err(line: str) -> None:
        cleaned = printed(line)
        if cleaned is not None:
            line_err(cleaned)

    try:
        credentials = credentials_of(args.endpoints.values(), os.environ)
        needles = pointed_needles()
        options = ContinueOptions(
            root=args.root,
            compactors=compactors,
            reviewers=args.reviewers
            or [GroupedModel(model.endpoint, model.id) for model in compactors],
            endpoints=args.endpoints,
            prompts=args.prompts,
            work=args.work or default_work(),
            parallel=args.parallel,
            retry=Retry(
                retries=args.retries, backoff=args.backoff, cap=args.backoff_cap
            ),
            needles=needles,
            credentials=credentials,
        )
        filled = continue_tier(options)
    except OSError as failure:
        err(f"root continue: {os_words(failure)}")
        raise SystemExit(1) from failure
    except ValueError as error:
        err(f"root continue: {error}")
        raise SystemExit(1) from error
    except argparse.ArgumentTypeError as error:
        err(one_line(f"root continue: --work: {error}"))
        raise SystemExit(1) from error

    for outcome in filled.outcomes:
        out(
            f"{outcome.source}: {outcome.sessions} session(s), {outcome.kept} kept, "
            f"{outcome.landed} landed, {outcome.held} held, {outcome.calls} call(s)"
            f"{retried_clause(outcome.retried_by_kind)}"
            f"{rejudged_clause(outcome.rejudged)}"
        )
    for line in filled.ratios:
        out(line)
    out(f"report: {filled.report} under {options.work.given}")
    pinned = "pinned" if filled.pinned else "unchanged"
    out(f"{TIER_FILE}: continuations {pinned}")

    problems = [
        *(problem for outcome in filled.outcomes for problem in outcome.problems),
        *filled.problems,
    ]
    end_on_problems(problems, f"under {args.root.given}", said=printed)


def add_root(commands: Commands) -> None:
    """The root branch: root build, root check, root embed, root continue, and the draft action's own module.

    `thirdviewbench root build <root> (--from RECORDS | --dry-run RECORDS...) [--report FILE]
    [--tool-output-threshold TOKENS] [--tool-output-head TOKENS] [--tool-output-tail TOKENS]`,
    `root check <root> [--near-duplicate COSINE] [--report FILE]`,
    `root embed <root> --model NAME:ID <endpoint groups> [flags]` and `root continue <root>
    --compactors NAME:ID[:WINDOW]... [--reviewers NAME:ID...] --prompts FILE <endpoint groups> [flags]`.
    """

    parser = commands.add_parser(
        "root", help="one data tier, store/data/<tier>, by what sits under it on disk"
    )
    actions = parser.add_subparsers(title="actions", required=True)

    build_action = actions.add_parser(
        "build",
        help="the tier's files from session records: each source's sessions and tasks tables and tier.yaml, staged whole or nothing and moved into place in an order a rerun completes",
    )
    build_action.add_argument(
        "root",
        type=folder_as_given,
        help="the tier to write under, store/data/<tier>, made when missing under a data folder that is there",
    )
    records = build_action.add_mutually_exclusive_group(required=True)
    records.add_argument(
        "--from",
        dest="records",
        type=file,
        metavar="RECORDS",
        help="the session records, one JSON Lines record per session, as the build contract has them",
    )
    records.add_argument(
        "--dry-run",
        action="extend",
        nargs="+",
        type=file,
        metavar="RECORDS",
        help="the records files a chain of landings would take in this order, each held as its landing would be against the tier as the files before it would leave it: every refusal by file position, line and kind, nothing written, exit 1 on any",
    )
    build_action.add_argument(
        "--report",
        type=Given,
        metavar="FILE",
        help="where the build report goes as JSON, the counts, the session id per source id and any problems (default: none)",
    )
    build_action.add_argument(
        "--tool-output-threshold",
        type=at_least_one,
        default=REFERENCE.threshold,
        metavar="TOKENS",
        help="the most tokens, under the tier's tokenizer, a tool output keeps whole; one over it is stored as its head, its tail and the dropped count, which a reader shows as a marker between them (default: %(default)s)",
    )
    build_action.add_argument(
        "--tool-output-head",
        type=count,
        default=REFERENCE.head,
        metavar="TOKENS",
        help="the most tokens of a cut tool output's start that are kept (default: %(default)s)",
    )
    build_action.add_argument(
        "--tool-output-tail",
        type=count,
        default=REFERENCE.tail,
        metavar="TOKENS",
        help="the most tokens of a cut tool output's end that are kept; with the head, at most the threshold (default: %(default)s)",
    )
    build_action.set_defaults(run=run_root_build)

    check_action = actions.add_parser(
        "check",
        help=(
            "the tier against the layout and its contracts, git's ignore rules, the tiers beside "
            "it, its embeddings files, and its tier.yaml, under the phase its files put it in: "
            "sessions until a pointer is there, then trajectories; the continuations line holds "
            "each row to its session's style and each checkpoint to its trajectory's facts, a "
            "fact stated and absent from the checkpoint's input a problem line"
        ),
    )
    check_action.add_argument(
        "root", type=given_existing_folder, help="the tier, store/data/<tier>"
    )
    check_action.add_argument(
        "--near-duplicate",
        type=cosine,
        metavar="COSINE",
        help="the cosine above which two sessions' vectors are near duplicates, within the tier and against the tiers beside it (default: tier.yaml's, else the pairs go unchecked, which the sessions phase refuses)",
    )
    check_action.add_argument(
        "--report",
        type=Given,
        metavar="FILE",
        help="where the check report goes as JSON: the phase, the cosine, and the sessions the near-duplicate pairs drop, each with the one kept (default: none)",
    )
    check_action.set_defaults(run=run_root_check)

    queues_action = actions.add_parser(
        "queues",
        help=(
            "one deduplicated, diversity-ordered queue per bucket from the staged shortlist: the "
            "sessions-first tiers' sessions and embeddings tables, each source's shortlist and "
            "root check's report of each tier's dropped; the artifact the draft consumes"
        ),
    )
    queues_action.description = (
        "Inside a bucket each source takes its share of the quota by the locked weights with "
        "water-filling under the cap of half the quota, and farthest-first traversal over the "
        "embeddings orders every survivor from the top-ranked one, the shortlist rank the "
        "tie-break; the private research pillar queues one bucket per domain under its share "
        "of the pillar's quota. The quotas are the owner's: public 6, 6, 4, 2 and 2 by pillar; "
        "private coding 300, research 300, data 200, assistant 100 and chat 100."
    )
    queues_action.add_argument(
        "tiers",
        type=given_existing_folder,
        nargs="+",
        metavar="TIER",
        help="the staged tiers, <staging>/public and <staging>/private, each read for its sessions and embeddings tables",
    )
    queues_action.add_argument(
        "--survey",
        type=given_existing_folder,
        required=True,
        metavar="DIR",
        help="the survey folder, one folder per source holding its shortlist.json",
    )
    queues_action.add_argument(
        "--report",
        type=file,
        required=True,
        action="append",
        metavar="FILE",
        help="root check's report over a staged tier's sessions phase, one per tier given, whose dropped sessions no queue holds",
    )
    queues_action.add_argument(
        "--sources-dir",
        type=sources_dir,
        action="append",
        default=[],
        metavar="DIR",
        help="a sources tree loaded beside the public registry, for that tree's sources' pillar and weight; repeatable",
    )
    queues_action.add_argument(
        "--out",
        type=output_file,
        required=True,
        metavar="FILE",
        help="where the queues artifact goes as JSON, where git ignores",
    )
    queues_action.set_defaults(run=run_root_queues)
    add_draft(actions)

    embed_action = actions.add_parser(
        "embed",
        help="each source's embeddings table: the sessions whose human and assistant turns have no row under the model carrying their digest, the turns embedded through the embed call less the source's shared lines, the table rewritten whole",
    )
    embed_action.description = (
        "A source's shared lines are read from the human and assistant turns of the sessions its table "
        "holds: a line measured after trimming, of 20 characters or more, that at least two sessions and "
        "at least a fifth of the source's sessions with such a turn hold. A source under three such sessions strips "
        "nothing, and a text the strip would empty goes raw. A row carries the sha256 of the text it "
        "embeds: a rerun skips a session whose text stands, embeds one whose text moved again and "
        "replaces its row, and adds a row for one with none; the table's rows are ordered by model and "
        "session, so two tiers of the same sessions hold the same bytes whatever the fills that made them."
    )
    embed_action.add_argument(
        "root", type=given_existing_folder, help="the tier, store/data/<tier>"
    )
    embed_action.add_argument(
        "--model",
        type=grouped_model,
        action=ModelFlag,
        required=True,
        metavar="NAME:ID",
        help=(
            "the embedding model as NAME:model, the endpoint group's name, a colon and the id it "
            "knows, asked through that group's POST /embeddings whatever its --api; a model the encoding table does "
            "not know sends each text whole, its limit the route's to refuse"
        ),
    )
    add_endpoint_groups(
        embed_action,
        "URL/embeddings whatever the group's --api",
        f"{ONE_GROUP} --model fast:example-embedding",
        RETRY,
        call="an embed call",
        on=WORKER_FAILURES,
        past_cap="is a budget hold: the request is recorded with hold set and a rerun asks it again",
    )
    embed_action.add_argument(
        "--window",
        type=at_least_one,
        default=DEFAULT_WINDOW,
        metavar="N",
        help=f"requests in flight at once (default: {DEFAULT_WINDOW})",
    )
    embed_action.set_defaults(run=run_root_embed)

    continue_action = actions.add_parser(
        "continue",
        help=(
            "each source's continuations file: every session without a current row summarised in rolling "
            "windows by the compactor of its harness family under the prompts file's edited compaction prompt, "
            "each checkpoint reviewed by a model of another family, the heading and fact-leak checks over them, "
            "the rows written whole and tier.yaml pinned to the prompts"
        ),
    )
    continue_action.description = (
        "Stage 1 sends a window's turns and the checkpoint before them, then the style's prompt, and keeps "
        "the reply when it carries the style's headings in order; stage 2 sends the checkpoint's text, then "
        "the reviewer's prompt, and keeps the edit when it keeps every heading line. Either check reruns its "
        "stage once; a second failure, a fact of the session's trajectory the text states and its input does "
        "not, or a reply the route did not give, holds the session: no row, and its record under --work. "
        "The record's reason carries the route's own error line for a status the retries leave alone, its "
        f"first line cut at {SAID_WIDTH} characters and held to the needle file {NEEDLE_FILE} names and to the "
        "endpoint groups' configured credentials, and a reply with no text its stop word, held the same, and "
        "block kinds. A row whose text carries a needle of that file or a configured credential holds the "
        "session too, said by the row's field and what it carries, the needle's kind and id or the endpoint's "
        "credential, never the text; a header value counts as a credential by its header's name, one of the "
        "credential headers --headers-env names, never by its shape, and the key value and the two variables' "
        "names always do; a rerun re-judges every "
        "landed row against the file and the credentials before its new work, "
        "and a row carrying one leaves the table for its session to be continued again. Every held record and "
        f"every printed line pass the same check. {NEEDLE_FILE} unset or empty names no file: no needle gate; the "
        "credentials gate every run."
    )
    continue_action.add_argument(
        "root",
        type=given_existing_folder,
        help="the tier, store/data/<tier>, with its tier.yaml",
    )
    continue_action.add_argument(
        "--compactors",
        nargs="+",
        type=compactor,
        action=ModelFlag,
        required=True,
        metavar="NAME:ID[:WINDOW]",
        help=(
            "the stage-1 models, each as NAME:model on its endpoint group, with after its last colon the "
            "window in tokens each posted request stays within, the pass's turns with the checkpoint before "
            "them and the prompt in the tier's tokenizer's count; the window is capped at the model's input "
            "limit over its count ratio, the largest measured among posts at or above a tenth of the limit, "
            "from the table WINDOW_CAPS in the code, a model without a measurement capped at the limit "
            "alone, so none means the cap for a model the "
            "table holds and one pass over the whole session for a model the table lacks, which is uncapped; "
            "a turn that cannot fit beside the prompt alone holds the session before any call, and one that "
            "cannot fit beside the prompt and the checkpoint before its pass holds before that pass, the "
            "earlier checkpoints kept; a session takes the compactor of its session model's family, claude, "
            "gpt/o1/o3/o4/codex or gemini by the id's opening, else one dealt to it by the tier's seed, the "
            "unmatched sessions split evenly"
        ),
    )
    continue_action.add_argument(
        "--reviewers",
        nargs="+",
        type=grouped_model,
        action=ModelFlag,
        metavar="NAME:ID",
        help=(
            "the stage-2 models, each as NAME:model; a session takes one of another family than its "
            "compactor's, dealt by the seed, else its compactor itself, reviewers of the compactor's own "
            "family included (default: the compactors)"
        ),
    )
    continue_action.add_argument(
        "--prompts",
        type=prompts_file,
        required=True,
        metavar="FILE",
        help=(
            "the prompts file: per style its compaction prompt edited to ask for no final outcome, with the "
            "product, its version, the provenance, the original's hash and the headings, and the reviewer's "
            "prompt; tier.yaml pins the prompts by the sha256 of their texts, which every row stands under"
        ),
    )
    continue_action.add_argument(
        "--work",
        type=given_output_folder,
        metavar="DIR",
        help=(
            "where a held session's record goes, as <tier>/<source>/<session>.json, beside the run's "
            f"report, <tier>/continue-<UTC stamp>.json, where git ignores (default: {WORK_UNDER_MAIN} "
            "under the main checkout)"
        ),
    )
    continue_action.add_argument(
        "--parallel",
        type=at_least_one,
        default=DEFAULT_PARALLEL,
        metavar="N",
        help=f"sessions continued at once, each session's calls one after another (default: {DEFAULT_PARALLEL})",
    )
    add_endpoint_groups(
        continue_action,
        "URL/chat/completions, or URL/responses under --api responses",
        f"{ONE_GROUP} --compactors fast:example-compactor:200000 --prompts FILE",
        RETRY,
        call="a compaction or review call",
        on=WORKER_FAILURES,
        past_cap="holds the session: no row, its record under --work, and a rerun asks it again",
    )
    continue_action.set_defaults(run=run_root_continue)

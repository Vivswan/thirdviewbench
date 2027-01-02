"""The audit branch of the command tree: run and report, their argument types and their runners, with the scan and the tune leaves mounted from their own modules, registered by the shared command module.

`thirdviewbench audit run <path>... [--out DIR] [flags]` and `thirdviewbench audit report
<records.jsonl> --units FILE [--out FILE]`; the branch reads in pipeline order: scan, run, report,
tune.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from thirdviewbench.arguments import (
    CLASSIFY_CALL,
    CLASSIFY_FAILURES,
    ONE_GROUP,
    OUT_UNDER_MAIN,
    RUN_PAUSES,
    STORE_UNDER_MAIN,
    STORE_VARIABLE,
    Commands,
    ModelFlag,
    add_endpoint_groups,
    add_log_format_flags,
    at_least_one,
    count,
    file,
    grouped_model,
    main_checkout,
    output_file,
    output_folder,
    placed_at,
    probability,
    refusal,
    session_store,
    shipped_read,
    why,
)
from thirdviewbench.code import CodeError, pinned_code
from thirdviewbench.contracts.refusal import Given, refuse
from thirdviewbench.contracts.sessions import WORKER_FORMATS
from thirdviewbench.data.audit.call.classify import CLASSIFY_PROMPTS
from thirdviewbench.data.audit.call.classify import shipped as classify_prompts
from thirdviewbench.data.audit.call.questions import (
    QuestionSource,
    names_of,
    question_source,
)
from thirdviewbench.data.audit.records.records import read_records
from thirdviewbench.data.audit.report import (
    THRESHOLDS,
    SetRun,
    label,
    report_of,
    run_beside,
    table_of,
)
from thirdviewbench.data.audit.run import (
    DEFAULT_BLOCK_GATE,
    DEFAULT_PARALLEL,
    DEFAULT_PARALLEL_CAP,
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW,
    Options,
    audit,
    dry_run,
    plan_line,
    plan_of,
    unit_lines,
)
from thirdviewbench.data.audit.walk.known import KnownPair, read_known
from thirdviewbench.data.audit.walk.units import UnitsFile, read_units
from thirdviewbench.data.audit.walk.walk import Reading
from thirdviewbench.data.scan.cli import add_scan
from thirdviewbench.data.tune.cli import add_tune
from thirdviewbench.readers.refused import FileRefusalError, one_line
from thirdviewbench.retry import RETRY, Retry
from thirdviewbench.workers import StaleGeneratedError, WorkerError


def default_out() -> Path:
    """The --out of a run that names none: OUT_UNDER_MAIN under the main checkout, through the same guard as a named one. Asked only when a run needs it, since it asks git."""

    return output_folder(str(main_checkout() / OUT_UNDER_MAIN))


def known_pairs(text: str) -> list[KnownPair]:
    """The known pairs of the TSV at `text`, read here so a dry run refuses a missing or malformed file too."""

    try:
        return read_known(Path(text))
    except OSError as unread:
        refuse(refusal(why(unread)))
    except FileRefusalError as error:
        refuse(argparse.ArgumentTypeError(f"{error}"))


def units_file(text: str) -> UnitsFile:
    """The units file at `text`, read here so a dry run refuses a missing or malformed file too."""

    try:
        return read_units(Path(text))
    except OSError as unread:
        refuse(refusal(why(unread)))
    except FileRefusalError as error:
        refuse(argparse.ArgumentTypeError(f"{error}"))


def questions_file(text: str) -> QuestionSource:
    """The question set of the file at `text`, read here so a dry run refuses a missing or malformed file too."""

    try:
        return question_source(Path(text))
    except OSError as unread:
        refuse(refusal(why(unread)))
    except FileRefusalError as error:
        refuse(argparse.ArgumentTypeError(f"{error}"))


def print_plan(options: Options, list_units: bool) -> None:
    """The report mode's output on stdout: under `list_units` one line per turn to audit and per listed unit the paths do not hold, then the plan line."""

    plans = dry_run(options)
    if list_units:
        for line in unit_lines(plans):
            print(line)
    print(plan_line(plan_of(plans)))


def run_audit(args: argparse.Namespace) -> None:
    """Audit the sessions under args.paths and print the counts as JSON, or under --dry-run, the report mode, print the plan line, under --list-units one line per unit it counts before it, and nothing else."""

    if args.parallel_cap < args.parallel:
        args.command.error(
            f"--parallel-cap {args.parallel_cap} is below --parallel {args.parallel}"
        )
    if args.list_units and not args.dry_run:
        args.command.error("--list-units: takes --dry-run, whose units it lists")
    if args.model is None and not args.dry_run:
        args.command.error(
            "--model: required to run; --dry-run, which constructs no client, takes none"
        )

    out = args.out
    if out is None:
        try:
            out = default_out()
        except argparse.ArgumentTypeError as error:
            args.command.error(f"--out: {error}")

    store = session_store(args.store, args.command)

    questions = args.questions
    code = pinned_code(args.command)
    prompts = shipped_read(args.command, classify_prompts, CLASSIFY_PROMPTS)

    options = Options(
        prompts=prompts,
        paths=args.paths,
        out=out,
        store=store,
        known=args.known,
        units=args.units,
        model=args.model,
        endpoints=args.endpoints,
        reading=Reading(args.log_format, args.relay_patterns),
        code=code,
        threshold=args.threshold,
        block_gate=args.block_gate,
        limit=args.limit,
        parallel=args.parallel,
        parallel_cap=args.parallel_cap,
        classify_window=args.classify_window,
        questions=questions,
        retry=Retry(retries=args.retries, backoff=args.backoff, cap=args.backoff_cap),
    )

    try:
        if args.dry_run:
            print_plan(options, args.list_units)
            return
        result = audit(options)
    except StaleGeneratedError as error:
        args.command.error(f"{error}")
    except (OSError, ValueError, WorkerError, CodeError) as ended:
        raise SystemExit(f"audit run: {one_line(ended)}") from ended

    print(result.model_dump_json(indent=2))


class SetFiles(NamedTuple):
    """One run of one set as the command line names it: the set's name as given, which run of it this is, and its two input files."""

    name: Given
    run: int
    records: Path
    units: Path


def set_files(args: argparse.Namespace) -> list[SetFiles]:
    """The runs of the sets the command line names, in its order: each --set with its name, numbered among the runs of that name, or the one records file with --units as a set named after the records file, its stem.

    Raises:
        argparse.ArgumentTypeError: the two forms are mixed, neither is given, the records come without --units, a --set's NAME is blank, or a --set names a file that is not there.
    """

    if args.sets is None and args.records is None:
        raise argparse.ArgumentTypeError(
            "a records file with --units, or one --set or more"
        )

    if args.sets is not None and (args.records is not None or args.units is not None):
        raise argparse.ArgumentTypeError(
            "--set names its own records and units, so the records and --units are not given beside it"
        )

    if args.sets is None:
        if args.units is None:
            raise argparse.ArgumentTypeError("the records file needs --units")

        return [SetFiles(args.records.stem, 1, args.records, args.units)]

    runs: list[SetFiles] = []
    counts: dict[str, int] = {}
    for name, records, units in args.sets:
        if name.strip() == "":
            raise argparse.ArgumentTypeError("--set: a set's NAME is a word, not blank")

        counts[name] = counts.get(name, 0) + 1
        runs.append(SetFiles(name, counts[name], file(records), file(units)))

    return runs


def set_run(run: SetFiles, units: UnitsFile) -> SetRun:
    """One run of a set as the report takes it: its records, its units file, and the audit's own record of the run beside the records, which carries the question texts' length.

    Raises:
        OSError: the records cannot be read.
        ValueError: the records file is outside the contract, or no counts.json is beside it.
    """

    records = read_records(run.records)

    return SetRun(run.name, run.run, records, units, run_beside(run.records))


def report_inputs(runs: Sequence[SetFiles], questions: Path) -> list[Path]:
    """Every file the report reads, the one list the output check runs over: each run's records, units and the run record beside the records, and the questions file.

    A new input flag joins this list and is protected with the rest.
    """

    return [
        *(
            path
            for run in runs
            for path in (run.records, run.units, run.records.with_name("counts.json"))
        ),
        questions,
    ]


def same_file(first: Path, second: Path) -> bool:
    """Whether two paths name one existing file: the same device and inode, which a hard link shares where the resolved paths differ; False where either is missing."""

    try:
        a, b = first.stat(), second.stat()
    except OSError:
        return False

    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def require_out_outside(
    out: Path, inputs: Sequence[Path], command: argparse.ArgumentParser
) -> None:
    """Refuse an output that names an input of the report, by its resolved path or by the file itself, before any input is read: the command never writes over what it reads."""

    if out in {path.resolve() for path in inputs} or any(
        same_file(out, path) for path in inputs
    ):
        command.error("--out: names an input of the report")


def run_audit_report(args: argparse.Namespace) -> None:
    """Report each set's records against the labels of its units file, side by side: the table on stdout, the same content as JSON at args.out, report.json beside the records when none is given and the one set is given as the records file with --units.

    The output is refused as an input of the report before any input is read, so neither a
    malformed input nor a read of one comes before that refusal.
    """

    try:
        runs: list[SetFiles] = set_files(args)
    except argparse.ArgumentTypeError as error:
        args.command.error(f"{error}")

    # By value, not by spelling: 0.5000001 and 0.5000002 are two thresholds, 0 and -0 one.
    twice = sorted({t for t in args.thresholds if args.thresholds.count(t) > 1})
    if twice:
        args.command.error(
            f"--thresholds: {', '.join(label(t) for t in twice)} given twice"
        )

    out = args.out
    if out is None and args.records is None:
        args.command.error("--out: several sets write their report where --out says")
    if out is None:
        try:
            out = output_file(str(args.records.with_name("report.json")))
        except argparse.ArgumentTypeError as error:
            args.command.error(f"--out: {error}")

    require_out_outside(out, report_inputs(runs, args.questions), args.command)
    questions = shipped_read(
        args.command, lambda: question_source(args.questions), "--questions"
    )

    read = []
    for run in runs:
        flag = "--units" if args.sets is None else f"--set {run.name}"
        try:
            units = read_units(run.units)
        except OSError as unread:
            args.command.error(f"{flag}: {why(unread)}")
        except FileRefusalError as error:
            args.command.error(f"{flag}: {error}")

        read.append((run, units))

    try:
        report = report_of(
            [set_run(run, units) for run, units in read], args.thresholds
        )
        with placed_at("--out"):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as ended:
        raise SystemExit(f"audit report: {one_line(ended)}") from ended

    print(table_of(report, names_of(questions.texts)), end="")


def add_audit_run(actions: Commands) -> None:
    """The run action: `thirdviewbench audit run <path>... [--out DIR] [flags]`."""

    run_action = actions.add_parser(
        "run",
        help="one record per reader turn of the session logs: the find call's questions over the turn with the AI's work on both sides",
    )
    run_action.description = (
        "A run names its model and its endpoint; every other default is the normal run, which "
        "a rerun under the same flags and the same code resumes. A flag is a deviation from it. "
        "Every record names the code the run ran under, a clean clone by its tree id over the "
        "code paths or an installed distribution by its version and hash: a clone with an "
        "uncommitted path under packages/bench/src/thirdviewbench, packages/gateway/src, scripts "
        "or the dependency and worker configuration files is refused before any call, a dry run "
        "included, and a records file written under another code is refused as another --out."
    )
    run_action.add_argument(
        "paths",
        nargs="+",
        type=Path,
        metavar="path",
        help="a session JSONL, or a folder walked for every *.jsonl under it, the agent-*.jsonl subagent logs left aside under --log-format claude-code",
    )
    add_log_format_flags(
        run_action, "the turn's whole text, trimmed", choices=WORKER_FORMATS
    )
    run_action.add_argument(
        "--out",
        type=output_folder,
        help=(
            "where records.jsonl and counts.json go: outside the repository, or inside it where "
            "git ignores. A rerun resumes after the turns already there, and audits a turn again "
            "when the log's window after it is longer than its record's, more AI blocks after it "
            "or the reader's next turn come since; an equal or shorter window keeps the record. "
            "A records file written under another code is refused, so a rerun after a commit "
            "under the code paths takes a new --out, the default being one folder across "
            f"worktrees (default: {OUT_UNDER_MAIN} under the main checkout, the normal run)"
        ),
    )
    run_action.add_argument(
        "--store",
        metavar="DIR",
        help=(
            "where the flagged logs' copies go, one folder every run shares, <sha256>.jsonl per "
            "copy and sessions.jsonl indexing them, under --out's rule: outside the repository, "
            "or inside it where git ignores; under --out is fine, as the default is. Unset, "
            f"{STORE_VARIABLE} from the environment names it; empty, in either spelling, selects "
            "the default, an empty flag over a set variable. counts.json records it as given "
            f"(default: {STORE_UNDER_MAIN} under the main checkout)"
        ),
    )
    run_action.add_argument(
        "--known",
        type=known_pairs,
        help="a TSV of known pairs (columns session, turn_idx, turn_uuid8) for the recall check",
    )
    run_action.add_argument(
        "--units",
        type=units_file,
        metavar="FILE",
        help=(
            "the calibration's units file, one {session, uuid, label, leaves} per line, with the "
            "reader's choices (object, fixed_after) where given: the run covers the listed turns "
            "alone, and refuses a unit the paths do not hold before any call"
        ),
    )
    run_action.add_argument(
        "--questions",
        type=questions_file,
        required=True,
        metavar="FILE",
        help=(
            "the question set as a YAML file: its overall, measured leaves and the texts of every "
            "question and class; the run asks in its words and shape, records the file's sha256, "
            "and refuses to resume records of another"
        ),
    )
    run_action.add_argument(
        "--model",
        type=grouped_model,
        action=ModelFlag,
        metavar="NAME:ID",
        help=(
            "classify's model as NAME:model, the endpoint group's name, a colon and the id it "
            "knows, asked through that group's API, POST /chat/completions or, under --api "
            "responses, POST /responses; a records file written "
            "under another group or model is refused; required unless --dry-run, which "
            "constructs no client"
        ),
    )
    add_endpoint_groups(
        run_action,
        "URL/chat/completions, or URL/responses under --api responses",
        f"{ONE_GROUP} --model fast:example-model",
        RETRY,
        call=CLASSIFY_CALL,
        on=CLASSIFY_FAILURES,
        past_cap=RUN_PAUSES,
        required=False,
    )
    run_action.add_argument(
        "--threshold",
        type=probability,
        default=DEFAULT_THRESHOLD,
        help=(
            "a turn is positive when the find call's overall, as the question set declares it, "
            "is at or above it: the raw probability, whatever class a choice question chose "
            f"(default: {DEFAULT_THRESHOLD})"
        ),
    )
    run_action.add_argument(
        "--block-gate",
        type=probability,
        default=DEFAULT_BLOCK_GATE,
        metavar="PROBABILITY",
        help=(
            "the find call's overall at or above which its block request goes, the per-block "
            "and fix questions in a second request; a turn below it has its first request alone. "
            "A records file written under another is refused by a run and read by --dry-run "
            f"(default: {DEFAULT_BLOCK_GATE})"
        ),
    )
    run_action.add_argument(
        "--limit", type=count, help="the first n sessions with a turn left to audit"
    )
    run_action.add_argument(
        "--parallel",
        type=at_least_one,
        default=DEFAULT_PARALLEL,
        metavar="N",
        help=(
            "sessions in flight at once at the start, each with classify calls of its own. "
            "Doubled per clean minute until the first minute with a call refused on a 429 or "
            "held, then raised by two per clean minute, up to --parallel-cap; halved when over "
            f"two percent of a minute's calls were refused or held, never below one (default: {DEFAULT_PARALLEL})"
        ),
    )
    run_action.add_argument(
        "--parallel-cap",
        type=at_least_one,
        default=DEFAULT_PARALLEL_CAP,
        metavar="N",
        help=f"the most sessions in flight at once (default: {DEFAULT_PARALLEL_CAP})",
    )
    run_action.add_argument(
        "--classify-window",
        type=at_least_one,
        default=DEFAULT_WINDOW,
        metavar="N",
        help=(
            "classify requests in flight at once within one session, each an endpoint call under "
            f"the retry policy, the records kept in request order (default: {DEFAULT_WINDOW})"
        ),
    )
    run_action.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "the report mode: walk the paths and count what a run would do over the records as "
            "they stand, read under any reader rule, code pin, threshold and block gate they "
            "carry, send nothing, "
            "write nothing, construct no client, so --model and the endpoint group are not "
            "needed; the plan line goes to stdout (units, grown, growth, gaps, and the listed "
            "units the paths do not hold by kind, which a run refuses), the growth notices "
            "and the walk's to stderr"
        ),
    )
    run_action.add_argument(
        "--list-units",
        action="store_true",
        help=(
            "with --dry-run alone: on stdout before the plan line, one line per turn to audit "
            "and per listed unit the paths do not hold, the plan line's grown, growth, gaps and "
            "listed-units figures one line each (never its units figure, which counts windows): "
            "`unit <session id> <uuid> turn <index>: grown|growth|gap` for the chosen sessions' "
            "turns in selection order and by turn index within a session, then "
            "`unit <session id> <uuid>: <kind>` for a listed unit the paths do not hold, under "
            "the kind the plan line counts it by; the ids and the index are the records' own "
            "numbers, never a path or a text"
        ),
    )
    run_action.set_defaults(run=run_audit)


def add_audit_report(actions: Commands) -> None:
    """The report action: `thirdviewbench audit report <records.jsonl> --units FILE [--out FILE]`, or `--set NAME RECORDS UNITS` repeated with `--out FILE`."""

    report_action = actions.add_parser(
        "report",
        help=(
            "recall, precision and f1 at each threshold, the average precision over the ranked "
            "probabilities and the refusals, per question and questions file of the records, over "
            "the units; each set's run record, counts.json beside its records file, is read too, "
            "for what the set measures and the length of its question texts, and a set is refused "
            "when it is missing, malformed, or names another questions file than the records carry"
        ),
    )
    report_action.add_argument(
        "records",
        type=file,
        nargs="?",
        help="the audit's records.jsonl, its run record counts.json read beside it, one set named after the file, with --units; or none, with --set",
    )
    report_action.add_argument(
        "--questions",
        type=file,
        required=True,
        metavar="FILE",
        help=(
            "the question set whose names the table prints a stored question or class by; "
            "any other name prints by its number; the records may be of another file; read "
            "after the output is checked against every input"
        ),
    )
    report_action.add_argument(
        "--units",
        type=file,
        metavar="FILE",
        help="the calibration's units file, one {session, uuid, label, leaves} per line, with the reader's choices (object, fixed_after) where given: the labels the records are read against",
    )
    report_action.add_argument(
        "--thresholds",
        type=probability,
        nargs="+",
        default=list(THRESHOLDS),
        metavar="PROBABILITY",
        help=(
            "the probabilities an answer counts as yes from, the rates and counts read at each, "
            f"in this order (default: {' '.join(label(t) for t in THRESHOLDS)})"
        ),
    )
    report_action.add_argument(
        "--out",
        type=output_file,
        metavar="FILE",
        help=(
            "where the report goes as JSON, the table's content: outside the repository, or inside it "
            "where git ignores, never an input (default: report.json beside the records, when the "
            "one set is given as the records file; required with --set)"
        ),
    )
    report_action.add_argument(
        "--set",
        dest="sets",
        action="append",
        nargs=3,
        metavar=("NAME", "RECORDS", "UNITS"),
        help=(
            "one set, its records file, with its run record counts.json read beside it, and its "
            "units file, side by side with the others in every block; the same NAME again is "
            "another run of that set, which shares its units file and versions, and the spread "
            "across the runs is printed beside their blocks"
        ),
    )
    report_action.set_defaults(run=run_audit_report)


def add_audit(commands: Commands) -> None:
    """The audit branch, in pipeline order: scan, run, report and tune.

    `thirdviewbench audit scan --root LABEL=PATH ...` over a reader's logs, `thirdviewbench audit
    run <path>...` over the session logs, `thirdviewbench audit report <records.jsonl>` over the
    records it wrote, and `thirdviewbench audit tune <phase> <leaf>` over the question set's loop.
    """

    parser = commands.add_parser(
        "audit",
        help="the session logs, in pipeline order: scan, the keyword scan over a reader's logs; run, one record per reader turn; report, the records against the reader's labels; tune, the question set's loop by phase",
    )
    actions = parser.add_subparsers(title="actions", required=True)

    add_scan(actions)
    add_audit_run(actions)
    add_audit_report(actions)
    add_tune(actions)

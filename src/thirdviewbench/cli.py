"""The thirdviewbench command: one argparse tree, one branch per stage of the benchmark."""

import argparse
import math
import sys
from pathlib import Path
from typing import Protocol

from thirdviewbench.audit.known import KnownPair, read_known
from thirdviewbench.audit.records import read_records
from thirdviewbench.audit.retry import Retry
from thirdviewbench.audit.run import (
    DEFAULT_MODEL,
    DEFAULT_PARALLEL,
    DEFAULT_PARALLEL_CAP,
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW,
    Options,
    audit,
    plan,
)
from thirdviewbench.calibration.report import report_of, table_of
from thirdviewbench.calibration.units import UnitsFile, read_units
from thirdviewbench.contracts.emit import emit
from thirdviewbench.git import GitError, git, toplevel
from thirdviewbench.root.check import UsageError, check
from thirdviewbench.workers import ROOT, WorkerError

# The retry settings as classify defaults them, the audit's defaults too.
RETRY = Retry()

# The audit's --out when none is given: the normal run's, under the main checkout's private tier.
OUT_UNDER_MAIN = Path("private") / "audit"

# The most retries a flag may ask for: past it a call spends hours on one request.
MOST_RETRIES = 100


class Commands(Protocol):
    """What a branch needs of the subparsers action, which argparse gives no public name."""

    def add_parser(self, name: str, *, help: str) -> argparse.ArgumentParser: ...


def main_checkout() -> Path:
    """The main checkout's top level, which every worktree of this repository shares, so a run from a pinned worktree writes beside the runs before it. ROOT when git cannot say."""

    asked = git(ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if asked.returncode != 0:
        return ROOT

    return Path(asked.stdout.strip()).parent


def checkout_holding(path: Path) -> Path | None:
    """The top level of the git checkout `path` sits in, or None outside any. Asked from the nearest part of the path that exists, since the path may not yet, which must be a folder for anything to be made under it."""

    nearest = next(parent for parent in [path, *path.parents] if parent.exists())
    if not nearest.is_dir():
        raise argparse.ArgumentTypeError(
            f"{nearest} is a file, so nothing can be made under it"
        )

    try:
        return toplevel(nearest)
    except GitError as error:
        raise argparse.ArgumentTypeError(
            f"git could not say which checkout holds {path}: {error}"
        ) from error


def refuse_tracked(folder: Path, asked: str, text: str) -> None:
    """Refuse `text` when `folder` sits in a git checkout where git would track `asked`, the folder itself with a slash or a file under it. Outside any checkout nothing is asked."""

    checkout = checkout_holding(folder)
    if checkout is None:
        return

    answer = git(checkout, "check-ignore", "-q", "--", asked)
    if answer.returncode == 0:
        return

    if answer.returncode == 1:
        raise argparse.ArgumentTypeError(
            f"{text} sits inside the checkout {checkout} where git would track it. Pick a folder "
            "outside any checkout, or one git ignores, such as work/audit."
        )

    raise argparse.ArgumentTypeError(
        f"git could not answer whether it ignores {text}: {answer.stderr.strip()}"
    )


def output_folder(text: str) -> Path:
    """The --out folder, resolved. Inside a git checkout only where git ignores, since measured data must never land where git would track it, whichever checkout a run is started from."""

    path = Path(text).resolve()
    if path.exists() and not path.is_dir():
        raise argparse.ArgumentTypeError(f"{text} is a file, not a folder")

    # Asked with a trailing slash, so git reads the path as a folder whether or not it exists yet. A bare name
    # that does not exist matches no folder-only rule, /work/ and !/data/public/ alike, and a file under the
    # folder would be answered by a rule over that one name, not for the rest the run writes.
    refuse_tracked(path, f"{path}/", text)

    return path


def names_a_folder(text: str) -> bool:
    """Whether a raw --out names a folder: it ends in a separator, or its last part is empty, a dot or two dots, which resolving would drop."""

    return text.endswith("/") or text.rsplit("/", 1)[-1] in {"", ".", ".."}


def output_file(text: str) -> Path:
    """A file --out: named as a file, resolved whole first, a link at its name included, never a folder, in a folder output_folder takes, and itself where git ignores, since a folder git ignores can hold a file it tracks."""

    if names_a_folder(text):
        raise argparse.ArgumentTypeError(f"{text} names a folder, not a file")

    path = Path(text).resolve()
    if path.is_dir():
        raise argparse.ArgumentTypeError(f"{text} is a folder, not a file")

    folder = output_folder(str(path.parent))
    file = folder / path.name
    refuse_tracked(folder, str(file), text)

    return file


def default_out() -> Path:
    """The --out of a run that names none: OUT_UNDER_MAIN under the main checkout, through the same guard as a named one. Asked only when a run needs it, since it asks git."""

    return output_folder(str(main_checkout() / OUT_UNDER_MAIN))


def folder(text: str) -> Path:
    """A folder that is there."""

    path = Path(text)
    if path.is_dir():
        return path

    raise argparse.ArgumentTypeError(f"{text} is not a folder")


def file(text: str) -> Path:
    """A file that is there."""

    path = Path(text)
    if path.is_file():
        return path

    raise argparse.ArgumentTypeError(f"{text} is not a file")


def known_pairs(text: str) -> list[KnownPair]:
    """The known pairs of the TSV at `text`, read here so a dry run refuses a missing or malformed file too."""

    try:
        return read_known(Path(text))
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def units_file(text: str) -> UnitsFile:
    """The units file at `text`, read here so a dry run refuses a missing or malformed file too."""

    try:
        return read_units(Path(text))
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def probability(text: str) -> float:
    """A number from 0 to 1."""

    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not a probability from 0 to 1")

    return value


def count(text: str) -> int:
    """A whole number, zero or more."""

    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text} is below zero")

    return value


def at_least_one(text: str) -> int:
    """A whole number, one or more."""

    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is below one")

    return value


def retries(text: str) -> int:
    """A number of retries, from zero to MOST_RETRIES."""

    value = int(text)
    if not 0 <= value <= MOST_RETRIES:
        raise argparse.ArgumentTypeError(
            f"{text} is not from 0 to {MOST_RETRIES} retries"
        )

    return value


def seconds(text: str) -> float:
    """A finite number of seconds, zero or more, never a negative zero, which the worker's grammar refuses."""

    value = float(text)
    if not math.isfinite(value) or math.copysign(1.0, value) < 0:
        raise argparse.ArgumentTypeError(f"{text} is not a number of seconds")

    return value


def run_emit(args: argparse.Namespace) -> None:
    """Write the schema modules into args.out and print each path written."""

    for path in emit(args.out):
        print(path)


def run_audit(args: argparse.Namespace) -> None:
    """Audit the sessions under args.paths, or under --dry-run count what a run would do, and print the result as JSON."""

    if args.parallel_cap < args.parallel:
        args.command.error(
            f"--parallel-cap {args.parallel_cap} is below --parallel {args.parallel}"
        )

    out = args.out
    if out is None:
        try:
            out = default_out()
        except argparse.ArgumentTypeError as error:
            args.command.error(f"--out: {error}")

    options = Options(
        paths=args.paths,
        out=out,
        known=args.known,
        units=args.units,
        model=args.model,
        threshold=args.threshold,
        limit=args.limit,
        views=args.views,
        parallel=args.parallel,
        parallel_cap=args.parallel_cap,
        classify_window=args.classify_window,
        render_window=args.render_window,
        retry=Retry(retries=args.retries, backoff=args.backoff, cap=args.backoff_cap),
    )

    try:
        result = plan(options) if args.dry_run else audit(options)
    except (OSError, ValueError, WorkerError) as error:
        raise SystemExit(f"audit: {error}") from error

    print(result.model_dump_json(indent=2))


def run_calibration_report(args: argparse.Namespace) -> None:
    """Report the records at args.records against the labels of the units file at args.units: the table on stdout, the same content as JSON at args.out, report.json beside the records when none is given, its folder made when missing.

    The output is refused as an input of the report before either input is read, so neither a
    malformed input nor a read of one comes before that refusal.
    """

    out = args.out
    if out is None:
        try:
            out = output_file(str(args.records.with_name("report.json")))
        except argparse.ArgumentTypeError as error:
            args.command.error(f"--out: {error}")

    if out in {args.records.resolve(), args.units.resolve()}:
        args.command.error(f"--out {out} is an input of the report")

    try:
        units = read_units(args.units)
    except (OSError, ValueError) as error:
        args.command.error(f"--units: {error}")

    try:
        report = report_of(read_records(args.records), units)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        raise SystemExit(f"calibration report: {error}") from error

    print(table_of(report), end="")


def run_root_check(args: argparse.Namespace) -> None:
    """Check the tier at args.root: one line per check on stdout, one per problem on stderr with the count last, exit 1 on any."""

    try:
        outcomes = check(args.root, args.release)
    except UsageError as error:
        print(f"root check: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    except OSError as error:
        print(f"root check: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    for outcome in outcomes:
        print(f"{outcome.name}: {outcome.covered}")

    problems = [
        f"{outcome.name}: {problem}"
        for outcome in outcomes
        for problem in outcome.problems
    ]
    if not problems:
        return

    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"{len(problems)} problem(s) under {args.root}", file=sys.stderr)
    raise SystemExit(1)


def add_audit(commands: Commands) -> None:
    """The audit branch: `thirdviewbench audit <path>... [--out DIR] [flags]`."""

    parser = commands.add_parser(
        "audit",
        help="one record per human turn of the session logs: eleven yes-or-no questions, up to three classify calls",
    )
    parser.description = (
        "The defaults are the normal run, so a bare command with the logs resumes it. "
        "A flag is a deviation from it."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        metavar="path",
        help="a session JSONL, or a folder walked for every *.jsonl under it but the agent-*.jsonl subagent logs",
    )
    parser.add_argument(
        "--out",
        type=output_folder,
        help=(
            "where records.jsonl, sessions/ (flagged logs copied whole, named by session id and content "
            "hash), renders/ (a folder per log) and counts.json go: outside the repository, or inside it "
            "where git ignores. A rerun resumes after the turns already there "
            f"(default: {OUT_UNDER_MAIN} under the main checkout, the normal run)"
        ),
    )
    parser.add_argument(
        "--known",
        type=known_pairs,
        help="a TSV of known pairs (columns session8, turn_idx, turn_uuid8) for the recall check",
    )
    parser.add_argument(
        "--units",
        type=units_file,
        metavar="FILE",
        help=(
            "the calibration's units file, one {session, uuid, label, leaves} per line: the run "
            "covers the listed turns alone, and refuses a unit the paths do not hold before any call"
        ),
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"classify's model (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--threshold",
        type=probability,
        default=DEFAULT_THRESHOLD,
        help=f"a turn is positive when the find call's overall probability reaches it (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--limit", type=count, help="the first n sessions with a turn left to audit"
    )
    parser.add_argument(
        "--views",
        choices=["find", "text", "both"],
        default="both",
        help=(
            "the prediction calls, a ladder: find asks the find call alone, one request per turn "
            "and no render; text asks the second view too; both renders the reply for the third "
            "(default: both)"
        ),
    )
    parser.add_argument(
        "--parallel",
        type=at_least_one,
        default=DEFAULT_PARALLEL,
        metavar="N",
        help=(
            "sessions in flight at once at the start, each with classify and render workers of its "
            "own. Raised by one after each session that needed no retry, up to --parallel-cap, halved "
            f"when a turn fails on a 429 (default: {DEFAULT_PARALLEL})"
        ),
    )
    parser.add_argument(
        "--parallel-cap",
        type=at_least_one,
        default=DEFAULT_PARALLEL_CAP,
        metavar="N",
        help=f"the most sessions in flight at once (default: {DEFAULT_PARALLEL_CAP})",
    )
    parser.add_argument(
        "--classify-window",
        type=at_least_one,
        default=DEFAULT_WINDOW,
        metavar="N",
        help=(
            "classify requests in flight at once within one session, each a gateway call under the "
            f"retry policy, the records kept in request order (default: {DEFAULT_WINDOW})"
        ),
    )
    parser.add_argument(
        "--render-window",
        type=at_least_one,
        default=DEFAULT_WINDOW,
        metavar="N",
        help=(
            "replies rendering at once within one session, each in a browser context of its own "
            f"(default: {DEFAULT_WINDOW})"
        ),
    )
    parser.add_argument(
        "--retries",
        type=retries,
        default=RETRY.retries,
        metavar="N",
        help=(
            "classify's retries after the first attempt of a call, on 429, 408, 5xx, a connection "
            f"error or a timeout, never another 4xx (default: {RETRY.retries}, six calls in all)"
        ),
    )
    parser.add_argument(
        "--backoff",
        type=seconds,
        default=RETRY.backoff,
        metavar="SECONDS",
        help=(
            "the base of classify's wait before a retry, doubled per retry, each wait picked "
            f"uniformly from zero to the base, decimals allowed (default: {RETRY.backoff:g})"
        ),
    )
    parser.add_argument(
        "--backoff-cap",
        type=seconds,
        default=RETRY.cap,
        metavar="SECONDS",
        help=(
            "the cap on any one wait. A Retry-After past it is a budget hold: the whole run pauses "
            f"once until that time, then the held call goes again (default: {RETRY.cap:g})"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="walk and count sessions and turns, send nothing, write nothing",
    )
    parser.set_defaults(run=run_audit, command=parser)


def add_calibration(commands: Commands) -> None:
    """The calibration branch: `thirdviewbench calibration report <records.jsonl> --units FILE [--out FILE]`."""

    parser = commands.add_parser(
        "calibration", help="the classifier against the reader's labels"
    )
    actions = parser.add_subparsers(title="actions", required=True)

    report_action = actions.add_parser(
        "report",
        help=(
            "recall and precision at each threshold, the refusals and the agreement between views, "
            "per view, question and version of the records, over the units"
        ),
    )
    report_action.add_argument("records", type=file, help="the audit's records.jsonl")
    report_action.add_argument(
        "--units",
        type=file,
        metavar="FILE",
        required=True,
        help="the calibration's units file, one {session, uuid, label, leaves} per line: the labels the records are read against",
    )
    report_action.add_argument(
        "--out",
        type=output_file,
        metavar="FILE",
        help=(
            "where the report goes as JSON, the table's content: outside the repository, or inside it "
            "where git ignores, never an input (default: report.json beside the records)"
        ),
    )
    report_action.set_defaults(run=run_calibration_report, command=report_action)


def add_root(commands: Commands) -> None:
    """The root branch: `thirdviewbench root check <root> [--release NAME]`."""

    parser = commands.add_parser(
        "root", help="one data tier, data/<tier>, by what sits under it on disk"
    )
    actions = parser.add_subparsers(title="actions", required=True)

    check_action = actions.add_parser(
        "check",
        help="the tier against the layout and its contracts, git's ignore rules, the tiers beside it, and its release file",
    )
    check_action.add_argument("root", type=folder, help="the tier, data/<tier>")
    check_action.add_argument(
        "--release",
        metavar="NAME",
        help="the release file under releases/ to check, implied when the folder holds one release file",
    )
    check_action.set_defaults(run=run_root_check)


def build_parser() -> argparse.ArgumentParser:
    """The command tree: `thirdviewbench contracts emit [--out DIR]`, `thirdviewbench audit <path>... [--out DIR]`, `thirdviewbench calibration report <records.jsonl> --units FILE`, and `thirdviewbench root check <root>`."""

    root = argparse.ArgumentParser(
        prog="thirdviewbench",
        description="The benchmark's commands, one branch per stage.",
    )
    commands = root.add_subparsers(title="commands", required=True)

    contracts = commands.add_parser(
        "contracts", help="the record shapes shared with the bun scripts"
    )
    actions = contracts.add_subparsers(title="actions", required=True)

    emit_action = actions.add_parser(
        "emit", help="write one JSON Schema module per bun script"
    )
    emit_action.add_argument(
        "--out",
        type=Path,
        default=Path("generated"),
        help="the directory the modules go into (default: generated)",
    )
    emit_action.set_defaults(run=run_emit)

    add_audit(commands)
    add_calibration(commands)
    add_root(commands)

    return root


def main() -> None:
    """Run the thirdviewbench command named on the command line."""

    args = build_parser().parse_args()
    args.run(args)

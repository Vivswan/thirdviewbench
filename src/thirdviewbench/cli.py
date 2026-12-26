"""The thirdviewbench command: one argparse tree, one branch per stage of the benchmark."""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Protocol

from thirdviewbench.audit.known import KnownPair, read_known
from thirdviewbench.audit.run import (
    DEFAULT_MODEL,
    DEFAULT_THRESHOLD,
    Options,
    audit,
    plan,
)
from thirdviewbench.contracts.emit import emit
from thirdviewbench.root.check import UsageError, check
from thirdviewbench.workers import ROOT, WorkerError


class Commands(Protocol):
    """What a branch needs of the subparsers action, which argparse gives no public name."""

    def add_parser(self, name: str, *, help: str) -> argparse.ArgumentParser: ...


def output_folder(text: str) -> Path:
    """The --out folder, resolved. Inside this repository only where git ignores, since measured data must never land where git would track it."""

    path = Path(text).resolve()
    if path.exists() and not path.is_dir():
        raise argparse.ArgumentTypeError(f"{text} is a file, not a folder")

    if not path.is_relative_to(ROOT):
        return path

    # Asked with a trailing slash, so git reads the path as a folder whether or not it exists yet. A bare name
    # that does not exist matches no folder-only rule, /work/ and !/data/public/ alike, and a file under the
    # folder would be answered by a rule over that one name, not for the rest the run writes.
    asked = subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "-q", "--", f"{path}/"],
        check=False,
        capture_output=True,
    )
    if asked.returncode == 0:
        return path

    if asked.returncode == 1:
        raise argparse.ArgumentTypeError(
            f"{text} sits inside the repository where git would track it. Pick a folder outside "
            "the repository, or one git ignores, such as work/audit."
        )

    reason = asked.stderr.decode(errors="replace").strip()
    raise argparse.ArgumentTypeError(
        f"git could not answer whether it ignores {text}: {reason}"
    )


def folder(text: str) -> Path:
    """A folder that is there."""

    path = Path(text)
    if path.is_dir():
        return path

    raise argparse.ArgumentTypeError(f"{text} is not a folder")


def known_pairs(text: str) -> list[KnownPair]:
    """The known pairs of the TSV at `text`, read here so a dry run refuses a missing or malformed file too."""

    try:
        return read_known(Path(text))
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


def run_emit(args: argparse.Namespace) -> None:
    """Write the schema modules into args.out and print each path written."""

    for path in emit(args.out):
        print(path)


def run_audit(args: argparse.Namespace) -> None:
    """Audit the sessions under args.paths, or under --dry-run count what a run would do, and print the result as JSON."""

    options = Options(
        paths=args.paths,
        out=args.out,
        known=args.known,
        model=args.model,
        threshold=args.threshold,
        limit=args.limit,
        views=args.views,
    )

    try:
        result = plan(options) if args.dry_run else audit(options)
    except (OSError, ValueError, WorkerError) as error:
        raise SystemExit(f"audit: {error}") from error

    print(result.model_dump_json(indent=2))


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
    """The audit branch: `thirdviewbench audit <path>... --out DIR [flags]`."""

    parser = commands.add_parser(
        "audit",
        help="one record per human turn of the session logs: eleven yes-or-no questions, three classify calls",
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
        required=True,
        help=(
            "where records.jsonl, sessions/ (flagged logs copied whole, named by session id and content "
            "hash), renders/ and counts.json go: outside the repository, or inside it where git ignores, "
            "such as work/audit. A rerun resumes after the turns already there."
        ),
    )
    parser.add_argument(
        "--known",
        type=known_pairs,
        help="a TSV of known pairs (columns session8, turn_idx, turn_uuid8) for the recall check",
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
        choices=["text", "both"],
        default="both",
        help="the prediction calls. text asks the second view alone, both renders the reply for the third too (default: both)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="walk and count sessions and turns, send nothing, write nothing",
    )
    parser.set_defaults(run=run_audit)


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
    """The command tree: `thirdviewbench contracts emit [--out DIR]`, `thirdviewbench audit <path>... --out DIR`, and `thirdviewbench root check <root>`."""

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
    add_root(commands)

    return root


def main() -> None:
    """Run the thirdviewbench command named on the command line."""

    args = build_parser().parse_args()
    args.run(args)

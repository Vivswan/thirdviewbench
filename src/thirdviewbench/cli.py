"""The thirdviewbench command: one argparse tree, one branch per stage of the benchmark."""

import argparse
from pathlib import Path

from thirdviewbench.contracts.emit import emit


def run_emit(args: argparse.Namespace) -> None:
    """Write the schema modules into args.out and print each path written."""

    for path in emit(args.out):
        print(path)


def build_parser() -> argparse.ArgumentParser:
    """The command tree: `thirdviewbench contracts emit [--out DIR]`."""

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

    return root


def main() -> None:
    """Run the thirdviewbench command named on the command line."""

    args = build_parser().parse_args()
    args.run(args)

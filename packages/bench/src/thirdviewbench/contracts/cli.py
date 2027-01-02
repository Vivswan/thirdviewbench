"""The contracts branch of the command tree: `thirdviewbench contracts emit [--out DIR]`, its one action's runner and the place its OS error line names, registered by the shared command module."""

import argparse
import sys
from pathlib import Path

from thirdviewbench.arguments import Commands, GivenFolder, given_output_folder, why
from thirdviewbench.contracts.emit import emit
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.workers import GENERATED, from_root

# Where the emit lands with no --out, from any working directory: the gateway's generated/, spelled from the repository's root as every line names it.
DEFAULT_OUT = GivenFolder(Given(str(from_root(GENERATED))), GENERATED)


def emit_place(out: GivenFolder, error: OSError) -> str:
    """Where an OS error of the emit happened, as a line says it: a module under --out by the folder's typed spelling, else the flag alone, for an error naming the folder itself or a parent of it."""

    if error.filename is None:
        return "--out"

    named = Path(str(error.filename))
    if named.parent != out.path:
        return "--out"

    return out.as_given(named.name)


def run_emit(args: argparse.Namespace) -> None:
    """Write the schema modules under args.out and print each file written, spelled under --out as it was typed.

    An OS error on the way is one line of its own, the module's typed place and the errno's words, exit 1, with
    whatever was written before it left in place.
    """

    try:
        written = emit(args.out.path)
    except OSError as error:
        print(
            f"contracts emit: {emit_place(args.out, error)}: {why(error)}",
            file=sys.stderr,
        )
        raise SystemExit(1) from error

    for path in written:
        print(args.out.as_given(path.name))


def add_contracts(commands: Commands) -> None:
    """The contracts branch: `thirdviewbench contracts emit [--out DIR]`, one action, the record shapes as JSON Schema modules for the bun scripts."""

    contracts = commands.add_parser(
        "contracts", help="the record shapes shared with the bun scripts"
    )
    actions = contracts.add_subparsers(title="actions", required=True)

    emit_action = actions.add_parser(
        "emit", help="write one JSON Schema module per bun script"
    )
    emit_action.add_argument(
        "--out",
        type=given_output_folder,
        default=DEFAULT_OUT,
        help="the directory the modules go into, named in every line as typed: outside the repository, or inside it where git ignores (default: packages/gateway/generated)",
    )
    emit_action.set_defaults(run=run_emit)

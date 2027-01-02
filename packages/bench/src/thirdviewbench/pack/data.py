"""The pack's data action: `thirdviewbench pack data --store DIR --needles FILE [--kinds KINDS]`, the upload's plan over the store's tier trees and the needle scan over every source, printed with nothing written, and the action's parser.

One line per file of the plan under data/, its place (a source's file by the source's position
among the tier's sources and its name, every other file by its path under the store, which is
its path in the hub repository), its byte count and its sha256, in the order the upload commits
them, then the count. An entry at the store's boundary that is no folder of the layout, a tier missing under
data/, a file where a tier folder belongs, a file outside the layout, or a needle met in a source's
table or source.yaml refuses the whole plan, one line per problem by place and kind, nothing
printed of the plan, exit 1. The run archives under runs/ are the upload's alone.

The scan reads the identifier kinds and figure unless --kinds names others, the kinds no stored
session or task may carry; a provenance phrase is an agent transcript's by nature and is read by
name alone.
"""

import argparse

from thirdviewbench.arguments import (
    NEEDLE_FILE,
    Commands,
    file,
    given_existing_folder,
    needle_file,
    needle_kinds,
    placed_at,
)
from thirdviewbench.contracts.pack import DATA_FOLDER
from thirdviewbench.data.build.check.readers import one_line
from thirdviewbench.pack.needles import scanned, source_files
from thirdviewbench.pack.plan import (
    PlanRefusalError,
    failed,
    plan_line,
    planned_files,
    refused,
)
from thirdviewbench.readers.needles import KINDS, NEEDLES, STORE_KINDS, read_needles
from thirdviewbench.readers.refused import one_line as reason_line

# How the needle file is refused at the parser when neither the flag nor the pointer names one: the scan runs before every upload, so a run without a file is no run.
NO_NEEDLE_FILE = f"not given, and {NEEDLE_FILE} is unset or empty"


def run_data(args: argparse.Namespace) -> None:
    """Plan and scan the tier trees under args.store: the needle file read first, the plan over data/ gathered whole, every source scanned, then one line per file and the counts on stdout; exit 1 on a refusal, one line per problem, or on a failed read."""

    try:
        with placed_at(NEEDLES):
            needles = read_needles(args.needles, args.kinds)
        plan = planned_files(args.store, (DATA_FOLDER,))
        problems = scanned(plan, needles)
    except ValueError as refusal:
        refused("pack data", [reason_line(refusal)], f"under {args.store.given}")
    except PlanRefusalError as refusal:
        refused("pack data", refusal.problems, f"under {args.store.given}")
    except OSError as failure:
        failed("pack data", failure)

    if problems:
        refused("pack data", problems, f"under {args.store.given}")

    for item in plan:
        print(plan_line("pack data", item))
    total = sum(item.size for item in plan)
    print(
        one_line(
            f"pack data: {len(plan)} file(s), {total} byte(s) under {args.store.given}, "
            f"no needle in {source_files(plan)} source file(s)"
        )
    )


def needle_default(args: argparse.Namespace, command: argparse.ArgumentParser) -> None:
    """The check after the parse for the needle file: --needles as given, else the file NEEDLE_FILE names, refused at the parser when neither names one, so no scan runs without a file; and the store's kinds when --kinds is not given."""

    args.needles = needle_file(args.needles, command)
    if args.needles is None:
        command.error(f"--needles: {NO_NEEDLE_FILE}")

    if args.kinds is None:
        args.kinds = frozenset(STORE_KINDS)


def add_needle_flags(parser: argparse.ArgumentParser) -> None:
    """The scan's two flags, the same on pack data and pack upload: the typed needle file, the pointer's when not given, and the kinds to narrow it to; the check after the parse settles both."""

    parser.add_argument(
        "--needles",
        type=file,
        metavar="FILE",
        help=(
            "the typed needle file, one JSON object per line, its id, kind and value, which no uploaded text may "
            "carry: a hit is said by the file, the row or line, the column and the entry's kind and id, never the "
            f"value, and the file's path reaches no line. Private, never in the repository (default: the file "
            f"{NEEDLE_FILE} names; neither given, the command stops before any read)"
        ),
    )
    parser.add_argument(
        "--kinds",
        type=needle_kinds,
        metavar="KIND,...",
        help=(
            f"the kinds of needle the scan reads from the file, comma-separated, of {', '.join(KINDS)} "
            "(default: the identifier kinds and figure; provenance only by name)"
        ),
    )
    parser.after_parse.append(needle_default)


def add_pack_data(actions: Commands) -> None:
    """The data action of the pack branch: `thirdviewbench pack data --store DIR --needles FILE [--kinds KINDS]`."""

    parser = actions.add_parser(
        "data",
        help=(
            "the upload's plan over store/data: every tier's files of the layout by place (a source's file by "
            "the source's position, every other by its path under the store), size and sha256, and the needle "
            "scan over every source's tables and source.yaml; nothing sent, nothing written"
        ),
    )
    parser.add_argument(
        "--store",
        type=given_existing_folder,
        required=True,
        metavar="DIR",
        help="the store, the mirror of the hub dataset repository: data/<tier> under it for every tier, each listed as root check lists it",
    )
    add_needle_flags(parser)
    parser.set_defaults(run=run_data)

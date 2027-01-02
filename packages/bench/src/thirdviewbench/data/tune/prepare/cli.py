"""The prepare phase: `thirdviewbench audit tune prepare {locks,round0,shadow,selftest}`, the records before Round 1, each leaf's parser and runner, registered by one line in the tune node."""

import argparse
from pathlib import Path

from thirdviewbench.arguments import Commands, file, given_output_folder, refusing
from thirdviewbench.data.tune.commands import (
    DEFAULT_AMOUNT,
    locks,
    round0,
    selftest,
    shadow,
)

# Where the phase's leaves sit in the tree, which every refusal line opens with.
NODE = "audit tune prepare"


def run_locks(args: argparse.Namespace) -> None:
    """The locks leaf: the Tune-only locks under args.root, from the flags as the library takes them."""

    with refusing(NODE, "locks"):
        locks(
            root=Path(args.root.given),
            baseline=args.baseline,
            tune=args.tune,
            shadow=args.shadow,
            shadow_refused=args.shadow_refused,
        )


def run_round0(args: argparse.Namespace) -> None:
    """The round0 leaf: the loop frozen under the locks at args.root."""

    with refusing(NODE, "round0"):
        round0(
            root=Path(args.root.given),
            baseline=args.baseline,
            val=args.val,
            sealed_units=args.sealed_units,
            template=args.template,
        )


def run_shadow(args: argparse.Namespace) -> None:
    """The shadow leaf: the shadow model chosen once from the pairs given."""

    with refusing(NODE, "shadow"):
        shadow(loop=args.loop, shadow=args.shadow)


def run_selftest(args: argparse.Namespace) -> None:
    """The selftest leaf: the gate's three controls."""

    with refusing(NODE, "selftest"):
        selftest(loop=args.loop, val=args.val, amount=args.amount)


def add_locks(actions: Commands) -> None:
    """locks: the Tune-only locks, once, before Round 0."""

    parser = actions.add_parser(
        "locks",
        help="the shadow-model lock from the baseline's Tune runs, once, before Round 0",
    )
    parser.add_argument(
        "--root",
        type=given_output_folder,
        required=True,
        help="the artifacts root, fresh: outside the repository, or inside it where git ignores",
    )
    parser.add_argument(
        "--baseline",
        type=file,
        required=True,
        help="the baseline question set file, which fixes the loop's vocabulary: its leaves, its overall and the auxiliary questions a candidate keeps",
    )
    parser.add_argument(
        "--tune",
        nargs=2,
        required=True,
        metavar="STRATUM=RUNS",
        help="random=RUNS keyword=RUNS: the baseline's Tune Runs records",
    )
    parser.add_argument(
        "--shadow",
        nargs=3,
        action="append",
        default=[],
        metavar=("NAME", "random=RUNS", "keyword=RUNS"),
        help="a shadow model by name with the baseline's Tune runs under it, repeatable, the first named winning a tie; with none, every model's refusal is given instead",
    )
    parser.add_argument(
        "--shadow-refused",
        action="append",
        default=[],
        metavar="NAME=FILE",
        help="a shadow model the route refused, by name, with the runner's refusal file, repeatable; the shadow leaf chooses the model later",
    )
    parser.set_defaults(run=run_locks)


def add_round0(actions: Commands) -> None:
    """round0: freeze the loop."""

    parser = actions.add_parser(
        "round0",
        help="freeze the loop: splits, pins, the locked seed and resamples, noise, baseline scores",
    )
    parser.add_argument(
        "--root",
        type=given_output_folder,
        required=True,
        help="the artifacts root, holding the locks and nothing else yet: outside the repository, or inside it where git ignores",
    )
    parser.add_argument(
        "--baseline",
        type=file,
        required=True,
        help="the baseline question set file, the locks' own, which fixes the loop's vocabulary frozen here",
    )
    parser.add_argument(
        "--val",
        type=file,
        required=True,
        help="the baseline's Runs record on Val",
    )
    parser.add_argument(
        "--sealed-units",
        type=file,
        required=True,
        help="the sealed units file, read for its sha256 and sessions alone",
    )
    parser.add_argument(
        "--template",
        action="append",
        default=[],
        metavar="NAME=FILE",
        required=True,
        help="proposer=FILE, trimmer=FILE and merger=FILE, each once, pinned for the loop; the package's shipped templates are no default here, so all three are named",
    )
    parser.set_defaults(run=run_round0)


def add_shadow(actions: Commands) -> None:
    """shadow: the shadow choice once, after locks that left it open."""

    parser = actions.add_parser(
        "shadow",
        help="choose the shadow model once, after locks that recorded the route's refusals, from the loop's pinned baseline Tune runs and the pairs given",
    )
    parser.add_argument("--loop", type=file, required=True, help="the loop record")
    parser.add_argument(
        "--shadow",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "random=RUNS", "keyword=RUNS"),
        help="a shadow model by name with the baseline's Tune runs under it, repeatable, the first named winning a tie",
    )
    parser.set_defaults(run=run_shadow)


def add_selftest(actions: Commands) -> None:
    """selftest: the gate's three controls on the baseline's Val records."""

    parser = actions.add_parser(
        "selftest",
        help="the gate's three controls on the baseline's Round-0 Val records",
    )
    parser.add_argument("--loop", type=file, required=True, help="the loop record")
    parser.add_argument(
        "--val",
        type=file,
        required=True,
        help="the baseline's Round-0 Runs record on Val",
    )
    parser.add_argument(
        "--amount",
        default=str(DEFAULT_AMOUNT),
        help=f"how far over the highest negative each positive's overall is set, in (0, 1] (default {DEFAULT_AMOUNT})",
    )
    parser.set_defaults(run=run_selftest)


def add_prepare(phases: Commands) -> None:
    """The prepare node: the four leaves that make the records before Round 1, in the order the data thread runs them."""

    parser = phases.add_parser(
        "prepare",
        help=(
            "before Round 1: locks, the Tune-only locks; round0, the loop frozen under them; "
            "shadow, the shadow model chosen once when the locks left it open; selftest, the "
            "gate's three controls"
        ),
    )
    actions = parser.add_subparsers(title="actions", required=True)

    add_locks(actions)
    add_round0(actions)
    add_shadow(actions)
    add_selftest(actions)

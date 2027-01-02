"""The report phase: `thirdviewbench audit tune report {tradeoff,lock,replay,curve}`, the steps after the loop froze, each leaf's parser and runner, registered by one line in the tune node."""

import argparse

from thirdviewbench.arguments import Commands, file, refusing
from thirdviewbench.data.tune.commands import curve, lock, replay, tradeoff

# Where the phase's leaves sit in the tree, which every refusal line opens with.
NODE = "audit tune report"


def run_tradeoff(args: argparse.Namespace) -> None:
    """The tradeoff leaf: the winner's recall and precision grid, once the loop froze."""

    with refusing(NODE, "tradeoff"):
        tradeoff(loop=args.loop, candidate=args.candidate)


def run_lock(args: argparse.Namespace) -> None:
    """The lock leaf: the lock written once the loop froze."""

    with refusing(NODE, "lock"):
        lock(loop=args.loop, operating_threshold=args.operating_threshold)


def run_replay(args: argparse.Namespace) -> None:
    """The replay leaf: the sealed set scored once under the lock."""

    with refusing(NODE, "replay"):
        replay(loop=args.loop, sealed=args.sealed, questions=args.questions)


def run_curve(args: argparse.Namespace) -> None:
    """The curve leaf: the table, its Sealed column from the replay when given."""

    with refusing(NODE, "curve"):
        curve(loop=args.loop, replay=args.replay)


def add_tradeoff(actions: Commands) -> None:
    """tradeoff: the winner's recall and precision grid, once the loop froze."""

    parser = actions.add_parser(
        "tradeoff",
        help="the winner's recall and precision grid on Tune and Val, once the loop froze",
    )
    parser.add_argument("--loop", type=file, required=True, help="the loop record")
    parser.add_argument(
        "--candidate",
        type=file,
        required=True,
        help="the winner's Candidate record, with Val runs",
    )
    parser.set_defaults(run=run_tradeoff)


def add_lock(actions: Commands) -> None:
    """lock: write the lock once the loop froze."""

    parser = actions.add_parser("lock", help="write the lock once the loop froze")
    parser.add_argument("--loop", type=file, required=True, help="the loop record")
    parser.add_argument(
        "--operating-threshold",
        metavar="VALUE",
        required=True,
        help="the Stage 3 operating threshold the classifier ships with",
    )
    parser.set_defaults(run=run_lock)


def add_replay(actions: Commands) -> None:
    """replay: score the sealed set once under the lock."""

    parser = actions.add_parser(
        "replay", help="score the sealed set once under the lock"
    )
    parser.add_argument("--loop", type=file, required=True, help="the loop record")
    parser.add_argument(
        "--sealed", type=file, required=True, help="the SealedRuns record"
    )
    parser.add_argument(
        "--questions",
        type=file,
        required=True,
        help="the question set file whose names a reason prints a leaf by; any other prints by its position",
    )
    parser.set_defaults(run=run_replay)


def add_curve(actions: Commands) -> None:
    """curve: print the table."""

    parser = actions.add_parser("curve", help="print the curve")
    parser.add_argument("--loop", type=file, required=True, help="the loop record")
    parser.add_argument(
        "--replay", type=file, help="the Replay record, for the Sealed column"
    )
    parser.set_defaults(run=run_curve)


def add_report(phases: Commands) -> None:
    """The report node: the four leaves after the loop froze, in the order the data thread runs them."""

    parser = phases.add_parser(
        "report",
        help=(
            "after the loop froze: tradeoff reads the winner's recall and precision grid, "
            "lock writes the lock, replay scores the sealed set once under it, curve prints the "
            "table"
        ),
    )
    actions = parser.add_subparsers(title="actions", required=True)

    add_tradeoff(actions)
    add_lock(actions)
    add_replay(actions)
    add_curve(actions)

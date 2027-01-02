"""The round phase: `thirdviewbench audit tune round {brief,validate,select,gate,rounds}`, one round in the order the data thread plays it, each leaf's parser and runner, registered by one line in the tune node."""

import argparse

from thirdviewbench.arguments import Commands, file, refusing
from thirdviewbench.data.tune.commands import (
    brief,
    gate,
    rounds_append,
    rounds_status,
    rounds_verify,
    select,
    validate,
)
from thirdviewbench.data.tune.constants import REPORT_THRESHOLD

# Where the phase's leaves sit in the tree, which every refusal line opens with.
NODE = "audit tune round"


def run_brief(args: argparse.Namespace) -> None:
    """The brief leaf: the round's one bundle."""

    with refusing(NODE, "brief"):
        brief(
            loop=args.loop,
            incumbent=args.incumbent,
            salt_file=args.salt_file,
            questions=args.questions,
            threshold=args.threshold,
        )


def run_validate(args: argparse.Namespace) -> None:
    """The validate leaf: one attempt at a proposer's output."""

    with refusing(NODE, "validate"):
        validate(
            loop=args.loop,
            baseline=args.baseline,
            candidate=args.candidate,
            tags=args.tags,
        )


def run_select(args: argparse.Namespace) -> None:
    """The select leaf: the validated candidates scored on Tune and one picked, once per round."""

    with refusing(NODE, "select"):
        select(loop=args.loop, incumbent=args.incumbent, candidate=args.candidate)


def run_gate(args: argparse.Namespace) -> None:
    """The gate leaf: the Val gate on the round's pick, once per round."""

    with refusing(NODE, "gate"):
        gate(loop=args.loop, incumbent=args.incumbent, candidate=args.candidate)


def run_rounds_append(args: argparse.Namespace) -> None:
    """The rounds append leaf: the next round from its records, one line on the log."""

    with refusing(NODE, "rounds append"):
        rounds_append(loop=args.loop)


def run_rounds_status(args: argparse.Namespace) -> None:
    """The rounds status leaf: where the loop stands."""

    with refusing(NODE, "rounds status"):
        rounds_status(loop=args.loop)


def run_rounds_verify(args: argparse.Namespace) -> None:
    """The rounds verify leaf: every picked candidate file re-hashed."""

    with refusing(NODE, "rounds verify"):
        rounds_verify(loop=args.loop)


def add_brief(actions: Commands) -> None:
    """brief: write the round's bundle."""

    parser = actions.add_parser("brief", help="write the round's one bundle")
    parser.add_argument("--loop", type=file, required=True, help="the loop record")
    parser.add_argument(
        "--incumbent",
        type=file,
        required=True,
        help="the incumbent's Candidate record",
    )
    parser.add_argument(
        "--salt-file",
        type=file,
        required=True,
        help="the per-loop salt, outside the bundle",
    )
    parser.add_argument(
        "--questions",
        type=file,
        required=True,
        help="the question set file whose names the briefs print a question or a leaf by; any other prints by its position",
    )
    parser.add_argument(
        "--threshold",
        default=str(REPORT_THRESHOLD),
        help=f"the error table's threshold, in [0, 1] (default {REPORT_THRESHOLD})",
    )
    parser.set_defaults(run=run_brief)


def add_validate(actions: Commands) -> None:
    """validate: check a proposer's output."""

    parser = actions.add_parser("validate", help="check a proposer's output")
    parser.add_argument("--loop", type=file, required=True, help="the loop record")
    parser.add_argument(
        "--baseline",
        type=file,
        required=True,
        help="the question set the proposer was given, the incumbent",
    )
    parser.add_argument(
        "--candidate",
        type=file,
        required=True,
        help="the proposer's question set file",
    )
    parser.add_argument(
        "--tags", type=file, required=True, help="the proposer's Tags record"
    )
    parser.set_defaults(run=run_validate)


def add_select(actions: Commands) -> None:
    """select: score candidates on Tune and select."""

    parser = actions.add_parser(
        "select", help="score candidates on Tune and select, once per round"
    )
    parser.add_argument("--loop", type=file, required=True, help="the loop record")
    parser.add_argument(
        "--incumbent",
        type=file,
        required=True,
        help="the incumbent's Candidate record",
    )
    parser.add_argument(
        "--candidate",
        type=file,
        action="append",
        required=True,
        help="a Candidate record, repeatable",
    )
    parser.set_defaults(run=run_select)


def add_gate(actions: Commands) -> None:
    """gate: the Val gate on the round's admitted candidate."""

    parser = actions.add_parser(
        "gate",
        help="the Val gate on the round's selected and validated candidate, once per round",
    )
    parser.add_argument("--loop", type=file, required=True, help="the loop record")
    parser.add_argument(
        "--incumbent",
        type=file,
        required=True,
        help="the incumbent's Candidate record, with Val runs",
    )
    parser.add_argument(
        "--candidate",
        type=file,
        required=True,
        help="the candidate's Candidate record, with Val runs",
    )
    parser.set_defaults(run=run_gate)


def add_rounds(actions: Commands) -> None:
    """rounds: append to, show and verify the log, three leaves under one node."""

    parser = actions.add_parser("rounds", help="the rounds log")
    log_actions = parser.add_subparsers(title="actions", required=True)

    append = log_actions.add_parser(
        "append", help="append the next round from its records"
    )
    append.add_argument("--loop", type=file, required=True, help="the loop record")
    append.set_defaults(run=run_rounds_append)

    status = log_actions.add_parser("status", help="where the loop stands")
    status.add_argument("--loop", type=file, required=True, help="the loop record")
    status.set_defaults(run=run_rounds_status)

    verify = log_actions.add_parser(
        "verify", help="re-hash every picked candidate file"
    )
    verify.add_argument("--loop", type=file, required=True, help="the loop record")
    verify.set_defaults(run=run_rounds_verify)


def add_round(phases: Commands) -> None:
    """The round node: the five leaves of one round, in the order the data thread plays them."""

    parser = phases.add_parser(
        "round",
        help=(
            "one round, in order: brief writes the bundle, validate checks each proposer's "
            "output, select scores the validated candidates on Tune and picks one, gate runs "
            "the Val gate on the pick, rounds appends to, shows and verifies the log"
        ),
    )
    actions = parser.add_subparsers(title="actions", required=True)

    add_brief(actions)
    add_validate(actions)
    add_select(actions)
    add_gate(actions)
    add_rounds(actions)

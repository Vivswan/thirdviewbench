"""The tune node: `thirdviewbench audit tune {prepare,round,report} <leaf>`, the loop's hand-driven steps by phase, registered by one line in the audit branch."""

from thirdviewbench.arguments import Commands
from thirdviewbench.data.tune.prepare.cli import add_prepare
from thirdviewbench.data.tune.report.cli import add_report
from thirdviewbench.data.tune.round.cli import add_round


def add_tune(actions: Commands) -> None:
    """The tune node of the audit branch: three phases, each a node of leaves, the leaves the loop's steps in the order the data thread runs them; the node alone is a usage error, as any node without its action."""

    parser = actions.add_parser(
        "tune",
        help=(
            "the question set's tune loop under one loop record, by phase: prepare writes the "
            "locks and freezes the loop, round plays one round from the bundle to the log, "
            "report reads the trade-offs, writes the lock and replays the sealed set"
        ),
    )
    phases = parser.add_subparsers(title="phases", required=True)

    add_prepare(phases)
    add_round(phases)
    add_report(phases)

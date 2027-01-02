"""The thirdviewbench command: one argparse tree, one branch per stage of the benchmark."""

import argparse
import sys

from thirdviewbench.arguments import Parser
from thirdviewbench.contracts.cli import add_contracts
from thirdviewbench.data.audit.cli import add_audit
from thirdviewbench.data.build.cli import add_root
from thirdviewbench.data.survey.cli import add_survey
from thirdviewbench.pack.cli import add_pack
from thirdviewbench.profile.cli import add_profile
from thirdviewbench.profile.graders.cli import add_grade
from thirdviewbench.readers.refused import os_words
from thirdviewbench.run.cli import add_run
from thirdviewbench.score.calibrate import add_calibrate
from thirdviewbench.score.cli import add_score
from thirdviewbench.stopping import StoppedError, exit_at_once, stopping_on_signal
from thirdviewbench.workers import ended_at_once


def build_parser() -> argparse.ArgumentParser:
    """The command tree, one branch per stage, each branch's module registering its own commands below; `thirdviewbench --help` lists them with their help, and `thirdviewbench COMMAND --help` each command's flags.

    Every command that calls a model takes named endpoint groups, `--endpoint NAME --base-url URL
    --api-key-env VAR [--headers-env VAR]` repeated per endpoint, and names each model as
    NAME:model on one of them.
    """

    root = Parser(
        prog="thirdviewbench",
        description="The benchmark's commands, one branch per stage.",
    )
    # The usage names the position: the eleven command names as one brace group no longer fit the tree's 100 columns beside the prog, and the listing below carries each name with its help.
    commands = root.add_subparsers(title="commands", required=True, metavar="COMMAND")

    add_contracts(commands)
    add_audit(commands)
    add_survey(commands)
    add_root(commands)
    add_profile(commands)
    add_grade(commands)
    add_run(commands)
    add_score(commands)
    add_calibrate(commands)
    add_pack(commands)

    return root


def place_of(command: argparse.ArgumentParser | None) -> str:
    """The command's name as a line says it, its parser's prog without the program's own, or the program's name while the parse has reached no command."""

    if command is None:
        return "thirdviewbench"

    return command.prog.removeprefix("thirdviewbench ")


def main() -> None:
    """Run the thirdviewbench command named on the command line.

    An OS error no nearer boundary worded, a stat the system refused among them, ends the run on
    one line, the command's name and the errno's kind, exit 1, never a traceback. SIGINT or
    SIGTERM ends it on one line, the command's name and "interrupted", and the shell's exit for
    the signal, 130 or 143: the first SIGINT lets a run's units in flight end and their outcomes
    land, and the exit is the interpreter's own; a second, or SIGTERM, ends the run at once,
    every finally block of the run run first, every worker process still alive terminated, since
    a worker leads a session of its own that a terminal's interrupt never reaches, and the
    process ended through exit_at_once after the notice, so a thread, a transport or a pool the
    abandoned calls left behind is joined by nothing and a child they left is sent SIGTERM, not
    orphaned. That arm ends the process itself, so under
    the tests it is reached in a child alone. A command with a printer of its own, root
    continue, which holds every line it prints to the needles and the configured credentials,
    sets it on its namespace as `said`, and the interruption notice passes it too, so a
    credential spelled like the notice's words is withheld there as everywhere; the cleanup and
    the signal's exit, 128 plus the signal's number, stay here. The OS error line here is
    printed as is, never through `said`: it is the place and the errno's kind with no value in
    it; root continue's own handler words every OS error of its run and the parser's reads
    refuse through argparse, so from that command this handler is the output streams' route.
    """

    command = None
    args = None
    try:
        with stopping_on_signal():
            args = build_parser().parse_args()
            command = getattr(args, "command", None)
            args.run(args)
    except OSError as failure:
        print(f"{place_of(command)}: {os_words(failure)}", file=sys.stderr)
        raise SystemExit(1) from failure
    except StoppedError as stopped:
        if not stopped.drained:
            ended_at_once()
        notice = f"{place_of(command)}: interrupted"
        said = getattr(args, "said", None) if args is not None else None
        line = said(notice) if said is not None else notice
        if line is not None:
            print(line, file=sys.stderr)
        if stopped.drained:
            raise SystemExit(128 + stopped.signum) from None
        exit_at_once(128 + stopped.signum)

"""The command run through main() in a child process, under the stand-ins the suite's in-process tests use where a call is made, so a test sends the child a real stop signal and reads what the command left.

`python -m helpers.command_child <stand-ins> -- <argv>...` from the tests folder: the stand-ins are
`none`, `audit` (the classify stand-in and the word count in place of the audit's workers and
tokenizer, as under_stand_ins puts them), `audit-sessions` (the same with the sessions stand-in
in place of the sessions worker too), `draft` (the draft and embed call stand-ins in place of
the draft's scripts, as the root draft helper's options put them), `draft-sessions` (the same
with the sessions stand-in too), `embed` (the embed stand-in in place of the fill's call),
`continue-stop:<signal>` (the continue fill's asker sending the child the named signal from
its second call) or `run-stop:<signal>` (run's retry sleep sending it from the retrying call), `embed-thread-left`
(the embed stand-in with a non-daemon thread left blocked for good), `embed-child-left` (the
same with a child process left running) or `embed-asleep` (an embed call that marks its arrival
and sleeps past every bound, for the pin of the dump below);
every form reads the planted code pin the conftest
gives every command line. Then sys.argv is the program's name and the argv, and main() runs.

The child dumps every thread's stack to stderr on DUMP_SIGNAL, through faulthandler, so a test
whose child is still running at its bound asks where the child stands before it kills it.
"""

import faulthandler
import signal
import sys
from collections.abc import Callable
from dataclasses import replace
from functools import partial

from helpers.audit import SESSIONS_STAND_IN, WORDS, WORKERS
from helpers.code import CODE
from helpers.continuation import stopping_asker
from helpers.embed import asleep as embed_asleep
from helpers.embed import child_left as embed_child_left
from helpers.embed import stand_in as embed_stand_in
from helpers.embed import thread_left as embed_thread_left
from helpers.replay import stopping_calling
from helpers.root_draft import SCRIPTS

import thirdviewbench.code
from thirdviewbench.cli import main
from thirdviewbench.data.audit import cli as audit_cli
from thirdviewbench.data.audit.run import Options as AuditOptions
from thirdviewbench.data.build import cli as build_cli
from thirdviewbench.data.build.continuations.continuations import (
    ContinueCalls,
    ContinueOptions,
)
from thirdviewbench.data.build.draft import cli as draft_cli
from thirdviewbench.data.build.draft.options import Options as DraftOptions
from thirdviewbench.data.build.embed import embedder
from thirdviewbench.data.build.embed.embed import Calls
from thirdviewbench.data.build.embed.embed import Options as EmbedOptions
from thirdviewbench.run.replay import run as replay_run


def audit_stand_ins() -> None:
    """The audit command's options with the classify stand-in and the word count."""

    audit_cli.Options = partial(AuditOptions, workers=WORKERS, tokenizer=WORDS)


def audit_sessions_stand_ins() -> None:
    """The audit command's options with the sessions and classify stand-ins and the word count."""

    workers = replace(WORKERS, sessions=SESSIONS_STAND_IN)
    audit_cli.Options = partial(AuditOptions, workers=workers, tokenizer=WORDS)


def draft_stand_ins() -> None:
    """The draft command's options with the draft and embed calls as stand-ins."""

    draft_cli.Options = partial(DraftOptions, scripts=SCRIPTS)


def draft_sessions_stand_ins() -> None:
    """The draft command's options with the sessions worker a stand-in beside the draft and embed calls."""

    scripts = replace(SCRIPTS, sessions=SESSIONS_STAND_IN)
    draft_cli.Options = partial(DraftOptions, scripts=scripts)


def embed_stand_ins(call: embedder.Embed) -> None:
    """The fill's options with `call` in the embed call's place: the embed stand-in, the one that leaves a non-daemon thread behind, the one that leaves a child process behind, or the one that sleeps past every bound."""

    build_cli.Options = partial(EmbedOptions, calls=Calls(embed=call))


def continue_stop_stand_ins(signum: signal.Signals) -> None:
    """The continue command's options with the stop pins' asker: its first call held, its second sending this process `signum` from its own frame."""

    calls = ContinueCalls(asker=stopping_asker(signum))
    build_cli.ContinueOptions = partial(ContinueOptions, calls=calls)


def run_stop_stand_ins(signum: signal.Signals) -> None:
    """The run command's calling with the stop pins' sleep: this process sent `signum` from the retrying call's own frame."""

    replay_run.calling_of = stopping_calling(signum)


# The signal on which the child writes every thread's stack to its stderr: no stop signal, and one the commands never handle.
DUMP_SIGNAL = signal.SIGUSR1

# The stand-in sets by the name the command line gives.
STAND_IN_SETS: dict[str, Callable[[], None]] = {
    "none": lambda: None,
    "audit": audit_stand_ins,
    "audit-sessions": audit_sessions_stand_ins,
    "draft": draft_stand_ins,
    "draft-sessions": draft_sessions_stand_ins,
    "embed": partial(embed_stand_ins, embed_stand_in),
    "embed-thread-left": partial(embed_stand_ins, embed_thread_left),
    "embed-child-left": partial(embed_stand_ins, embed_child_left),
    "embed-asleep": partial(embed_stand_ins, embed_asleep),
}

# The stand-in sets that send the command a stop from inside one of its calls, by the name the command line gives before the signal's.
STOP_SETS: dict[str, Callable[[signal.Signals], None]] = {
    "continue-stop": continue_stop_stand_ins,
    "run-stop": run_stop_stand_ins,
}


def run(stand_ins: str, argv: list[str]) -> None:
    """main() over `argv` under the named stand-ins and the planted code pin, every thread's stack dumped to stderr on DUMP_SIGNAL; a stop set's name carries the signal's name after a colon, `run-stop:SIGTERM`."""

    name, _, sent = stand_ins.partition(":")
    if sent:
        STOP_SETS[name](signal.Signals[sent])
    else:
        STAND_IN_SETS[name]()
    thirdviewbench.code.code_of = lambda: CODE
    faulthandler.register(DUMP_SIGNAL, file=sys.stderr, all_threads=True, chain=False)
    sys.argv = ["thirdviewbench", *argv]
    main()


if __name__ == "__main__":
    separator = sys.argv.index("--")
    run(sys.argv[separator - 1], sys.argv[separator + 1 :])

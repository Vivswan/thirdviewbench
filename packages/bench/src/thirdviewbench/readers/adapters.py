"""The format adapters' facts every reader shares, one row per --log-format value: a new adapter sets its flags and its stop table here, and no reader grows a branch on the format's name."""

from typing import NamedTuple, get_args

from thirdviewbench.contracts.claude_code import CLAUDE_CODE_MARKERS
from thirdviewbench.contracts.codex import CODEX_MARKERS
from thirdviewbench.contracts.refusal import RuleError
from thirdviewbench.contracts.sessions import (
    ContradictingEnd,
    LogFormat,
    RosterReason,
    StopTable,
)

# The stop table of a format whose rows declare no stop reason: the worker writes no stop word under it, and a word that reached a tail anyway would be in neither list, counted by the word.
NO_STOP_REASONS = StopTable(
    contradicting_stop_reasons={}, shape_deciding_stop_reasons=[]
)


class Adapter(NamedTuple):
    """What the readers hold alike about one adapter.

    Attributes:
        keys_by_content: the session key is derived from the log's content, its first record, so two logs can derive one key and the prefix rule holds them: the collision checks of the scan, the audit and the draft, and the store's record rule.
        subagents_apart: a folder walk leaves the agent-*.jsonl subagent transcripts aside, the harness naming them so and the worker reading their records as sidechain, which yield no turn.
        harness_relays: the scan's structural relay rules of that harness apply, a subagent transcript, its own tags, a role opener.
        stop_reasons: the harness's stop table, the contract's own: the words under which a closing text is no report and the words that leave the shape deciding,
            read by the worker's adapter of this format for the session's end and by the survey for a tail's stop word, one in neither list counted by the word.
        worker: the sessions worker, packages/gateway/src/sessions.mts, reads the log, so the format is one of the contract's WorkerFormat; False for the staged tier, which root draft reads in-process, its identity, model and facts stored.
    """

    keys_by_content: bool
    subagents_apart: bool
    harness_relays: bool
    stop_reasons: StopTable
    worker: bool


def every_end_worded(rows: dict[LogFormat, Adapter]) -> dict[LogFormat, Adapter]:
    """The rows, once every end of contracts/sessions.py has a stop reason in some row's table: refused where the tables are gathered, before any worker reads a log, so no end is vocabulary no reader reaches.

    Raises:
        RuleError: an end with no word in any table, by the field and the kind.
    """

    ends = {
        stop.end
        for row in rows.values()
        for stop in row.stop_reasons.contradicting_stop_reasons.values()
    }
    if ends != set(get_args(ContradictingEnd)):
        raise RuleError(("stop_reasons",), RosterReason.END_UNLISTED)

    return rows


# Under codex the key is the rollout's session_meta id and a subagent's rollout is told apart by the worker from that line's source, so a walk hands it every file; the generic row format declares no stop reason.
# The staged tier's session id is stored on its index line, so no key is derived and no relay rule applies.
ADAPTERS: dict[LogFormat, Adapter] = every_end_worded(
    {
        "claude-code": Adapter(
            keys_by_content=False,
            subagents_apart=True,
            harness_relays=True,
            stop_reasons=CLAUDE_CODE_MARKERS.stop_reasons,
            worker=True,
        ),
        "generic": Adapter(
            keys_by_content=True,
            subagents_apart=False,
            harness_relays=False,
            stop_reasons=NO_STOP_REASONS,
            worker=True,
        ),
        "codex": Adapter(
            keys_by_content=False,
            subagents_apart=False,
            harness_relays=False,
            stop_reasons=CODEX_MARKERS.stop_reasons,
            worker=True,
        ),
        "staging": Adapter(
            keys_by_content=False,
            subagents_apart=False,
            harness_relays=False,
            stop_reasons=NO_STOP_REASONS,
            worker=False,
        ),
    }
)

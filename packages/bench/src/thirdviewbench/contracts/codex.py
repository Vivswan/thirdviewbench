"""The markers Codex CLI writes into its rollouts that a reader judges by a table, the one roster both readers hold to: today its stop table alone.

The sessions worker's adapter (packages/gateway/src/sessions/codex.mts) reads its emission under generated/, as
the Claude Code adapter reads contracts/claude_code.py's, and the survey counts a codex tail's stop
word by this table through readers/adapters.py.

A rollout has no stop-reason field of its own. The word on the tail is the last usable response
item's status as the log spells it, the status member of a response_item's payload, which codex
persists on a message or a call as the Responses API sent it (codex-rs/protocol/src/models.rs at
rust-v0.180.0, the source the adapter is read against); the adapter synthesizes no word. The
table's ground is the Responses API reference's status vocabulary, as the Claude Code table's is
the Claude API's page on stop reasons: a response object's status is one of completed, failed,
in_progress, cancelled, queued or incomplete, and an output message item's one of in_progress,
completed or incomplete. in_progress and queued are never a final state, so they stand in neither
list, and one on a tail is counted by the word, as is any word of another stream.

Beside an incomplete status the reference writes incomplete_details.reason, its own word for why
the output is incomplete, max_output_tokens among them. The adapter reads it from the item beside
the status onto the tail's incomplete_reason, and the survey counts it as a fact beside the cut's.
codex-rs at rust-v0.180.0 persists no incomplete_details on any item, its models.rs having no such
member and dropping an unknown key, so today the reason reaches a tail from a rollout another
writer produced, never from Codex CLI's own.
"""

from pydantic import ConfigDict, Field

from thirdviewbench.contracts.refusal import Contract
from thirdviewbench.contracts.sessions import ContradictingStop, StopTable


class CodexMarkers(Contract):
    """What Codex CLI writes into a rollout that the readers judge by a table, each as the log spells it."""

    model_config = ConfigDict(extra="forbid")

    stop_reasons: StopTable = Field(
        description=(
            "The item statuses read for the session's end, as the rollout spells them under a response item's status, "
            "the Responses API reference's status vocabulary: completed leaves the shape deciding; incomplete, the "
            "status of an output cut short, reads a closing text to report_cut, with incomplete_details.reason counted "
            "beside it where the item carries one; failed and cancelled, under which the response did not complete, "
            "read it to report_discarded. in_progress and queued, never a final state, are in neither list, and one on "
            "a tail, or any word of another stream, is counted by the survey by the word."
        )
    )


# The roster, as the Responses API reference spells each status and codex persists it on an item: each row's ground is
# the reference's own word on the status. completed stands on every finished message and call of the hand-written
# rollout (packages/gateway/tests/data/sessions/codex/rollout.jsonl) and on every finished item of the two `codex exec --json` event
# streams read as controls, posttrainbench's and another source's codex-shaped streams; no stream read carried
# another word on a finished item (in_progress stands there on a started item, failed as a command's outcome), so the
# other rows rest on the reference alone.
CODEX_MARKERS = CodexMarkers(
    stop_reasons=StopTable(
        contradicting_stop_reasons={
            "incomplete": ContradictingStop(
                end="report_cut",
                fact="report cut at an incomplete item",
                documented=(
                    "a status of the Responses API reference's response object and of its output message item: "
                    "the response is incomplete, incomplete_details saying why"
                ),
            ),
            "failed": ContradictingStop(
                end="report_discarded",
                fact="report discarded: a failed item",
                documented=(
                    "a status of the Responses API reference's response object: the model failed to generate the "
                    "response, its error object saying why"
                ),
            ),
            "cancelled": ContradictingStop(
                end="report_discarded",
                fact="report discarded: a cancelled item",
                documented=(
                    "a status of the Responses API reference's response object: a background response cancelled "
                    "through its cancel endpoint before it completed"
                ),
            ),
        },
        shape_deciding_stop_reasons=["completed"],
    ),
)

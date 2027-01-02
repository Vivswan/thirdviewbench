"""The markers Claude Code writes into its own session logs, the one roster both readers hold to.

The sessions worker's adapter (packages/gateway/src/sessions/claude-code.mts) reads its emission under generated/,
as it reads every other shape the bun scripts take.

Each entry is a string the harness itself writes, so it is quoted as the log spells it. The survey's
format reader (data/survey/sources/formats/claude_code.py) drives that worker and reads no roster of
its own, counting a stop word's fact by the stop table of the format the tail was read under, this
roster's for a Claude Code log through readers/adapters.py: one reader, one rule set.
"""

from pydantic import ConfigDict, Field

from thirdviewbench.contracts.refusal import Contract
from thirdviewbench.contracts.root import NonEmpty
from thirdviewbench.contracts.sessions import ContradictingStop, StopTable


class ClaudeCodeMarkers(Contract):
    """What Claude Code writes in the user's place, in an assistant's place, around the user's words, and under a queued command, each as the log spells it."""

    model_config = ConfigDict(extra="forbid")

    synthetic_user_prefixes: list[NonEmpty] = Field(
        description="How a row Claude Code wrote in the user's place opens its words: a command, a hook's output, a notification, a memory, an editor event. Such words are no turn."
    )
    harness_openings: list[NonEmpty] = Field(
        description="How a relay from another Claude session opens the words, before the tag that wraps it. Such words are no turn."
    )
    harness_tags: list[NonEmpty] = Field(
        description="The names of the tags a relayed message opens with, each matched to its attributes or its close, so a longer tag name is another tag. Such words are no turn."
    )
    continuation_prefix: NonEmpty = Field(
        description="How a compaction's continuation opens when no flag marks the row. Such words are no turn."
    )
    interrupt_markers: list[NonEmpty] = Field(
        description="The whole words of a row an interrupt leaves. Such a row is no turn."
    )
    reminder_open: NonEmpty = Field(
        description="The tag that opens a span the harness injects into the user's words, cut before the words are read."
    )
    reminder_close: NonEmpty = Field(
        description="The tag that closes a cut span; an opening with no closing after it is kept."
    )
    api_error_flag: NonEmpty = Field(
        description="The flag on an assistant row the API failed on, which is no reply."
    )
    api_error_prefix: NonEmpty = Field(
        description="How an older log opens an assistant text when the API failed and no flag marks the row, colon included, so a reply about API errors stays a reply."
    )
    synthetic_model: NonEmpty = Field(
        description="The model name of an assistant row Claude Code wrote itself, no reply."
    )
    attachment_type: NonEmpty = Field(
        description="The type of a row that logs what was queued while the assistant worked; a queued prompt is read under this type alone."
    )
    queued_command: NonEmpty = Field(
        description="The attachment type of a command queued while the assistant worked."
    )
    prompt_mode: NonEmpty = Field(
        description="The command mode under which a queued command is a prompt the user typed."
    )
    peer_origin: NonEmpty = Field(
        description="The origin kind of a queued prompt from another session or agent, no turn of the user's."
    )
    whitespace: NonEmpty = Field(
        description=(
            "The characters a boundary of the words is made of, the ECMAScript WhiteSpace and LineTerminator sets: "
            "what the sessions reader's trim strips at both ends, and what may stand between a relayed tag's name "
            "and its attributes. One rule on both sides, where Python's own whitespace would differ."
        )
    )
    stop_reasons: StopTable = Field(
        description=(
            "The stop reasons of the Claude API's page on handling stop reasons, by the word as the API spells it: "
            "five under which a closing text is no report, the output cut, discarded or declined, each with its end and "
            "the fact the survey counts; four that leave the shape deciding, end_turn and stop_sequence the model's own "
            "endings, tool_use and pause_turn a turn the harness goes on with. The sessions worker reads the last "
            "reply's stop_reason against the five for the session's end, and the survey counts a word in neither list "
            "by the word."
        )
    )


# The roster, as Claude Code spells each marker today.
CLAUDE_CODE_MARKERS = ClaudeCodeMarkers(
    synthetic_user_prefixes=[
        "<command-name>",
        "<command-message>",
        "<local-command-caveat>",
        "<local-command-stdout>",
        "<local-command-stderr>",
        "<bash-input>",
        "<bash-stdout>",
        "<bash-stderr>",
        "<task-notification>",
        "<user-memory-input>",
        "<ide_opened_file>",
        "<ide_selection>",
        "<post-tool-use-hook>",
    ],
    harness_openings=["Another Claude session sent a message:"],
    harness_tags=["teammate-message"],
    continuation_prefix="This session is being continued from a previous conversation",
    interrupt_markers=[
        "[Request interrupted by user]",
        "[Request interrupted by user for tool use]",
    ],
    reminder_open="<system-reminder>",
    reminder_close="</system-reminder>",
    api_error_flag="isApiErrorMessage",
    api_error_prefix="API Error:",
    synthetic_model="<synthetic>",
    attachment_type="attachment",
    queued_command="queued_command",
    prompt_mode="prompt",
    peer_origin="peer",
    whitespace=(
        "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009"
        "\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
    ),
    stop_reasons=StopTable(
        contradicting_stop_reasons={
            "max_tokens": ContradictingStop(
                end="report_cut",
                fact="report cut at the token limit",
                documented="the output reached max_tokens or the model's maximum",
            ),
            "model_context_window_exceeded": ContradictingStop(
                end="report_cut",
                fact="report cut at the context window",
                documented="treat the response as truncated",
            ),
            "server_timeout": ContradictingStop(
                end="report_cut",
                fact="report cut at the server timeout",
                documented="the request ended at the server's timeout, under the resumable messages beta",
            ),
            "refusal": ContradictingStop(
                end="report_refused",
                fact="report refused",
                documented="the model declined the request",
            ),
            "schema_enforcement_failed": ContradictingStop(
                end="report_discarded",
                fact="report discarded by schema enforcement",
                documented="discard the response, and do not run its tool calls",
            ),
        },
        shape_deciding_stop_reasons=[
            "end_turn",
            "stop_sequence",
            "tool_use",
            "pause_turn",
        ],
    ),
)

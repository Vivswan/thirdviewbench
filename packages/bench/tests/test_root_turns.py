"""The human and assistant turns of a stored session, read off its row's messages in the lean form through the boilerplate strip: every message of those two kinds the strip leaves with words, trimmed, in order, joined by one blank line.

A system turn and a tool result are skipped by their stored kind, a turn of harness lines alone
passed over, and a cut tool output shown with its marker where a reader shows one.
"""

from thirdviewbench.contracts.store import Cut, Message
from thirdviewbench.contracts.survey.run import DERIVED_KIND, MessageRole
from thirdviewbench.data.build.text.turns import (
    human_and_assistant_turns,
    part_of,
    shown,
)

# A line the harness writes the same every time, hand-written here as the strip's table spells it: the strip drops it from any turn.
HARNESS_LINE = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def message(role: MessageRole, text: str, cut: Cut | None = None) -> Message:
    """One lean message under the role with the text, and the cut where given, which makes it a tool result whatever the role."""

    return Message(
        role=role,
        kind="tool_result" if cut is not None else DERIVED_KIND[role],
        text=text,
        cut=cut,
        tool_calls=[],
    )


def result(text: str) -> Message:
    """A tool's result returned under the user role, as a harness logs one, whole."""

    return Message(role="user", kind="tool_result", text=text, cut=None, tool_calls=[])


def test_the_turns_are_every_human_and_assistant_message_with_text_in_order_trimmed() -> (
    None
):
    """What would drift silently: a tool result under the user role or a system turn embedded as the session's words, a blank turn's paragraph, or the turns' surrounding whitespace.

    A session of human, tool_result, assistant, human turns gives the three non-tool turns in
    order, each trimmed, joined by one blank line; a session with no such turn yields None.
    """

    messages = [
        message("system", "Be brief."),
        message("user", "  Show me the folder.  "),
        result("a.txt\nb.txt\n"),
        message("assistant", "Two files: a.txt and b.txt."),
        message("user", "  "),
        message("user", "And the other one."),
    ]

    assert human_and_assistant_turns(messages) == (
        "Show me the folder.\n\nTwo files: a.txt and b.txt.\n\nAnd the other one."
    )
    assert human_and_assistant_turns(messages[:1]) is None
    assert human_and_assistant_turns([messages[0], messages[2], messages[4]]) is None
    assert human_and_assistant_turns([]) is None


def test_a_harness_line_reaches_no_turn_and_a_turn_of_harness_lines_alone_is_skipped() -> (
    None
):
    """What would drift silently: a harness line embedded among the session's words, or a turn the strip empties standing as an empty paragraph.

    The strip runs before the join, so the line goes from a turn and a turn made of it alone is
    passed over for the next message with words.
    """

    messages = [
        message("user", f"{HARNESS_LINE}\n"),
        message("assistant", "Ready."),
        message("user", f"Fix the build.\n{HARNESS_LINE}\n"),
    ]

    assert human_and_assistant_turns(messages) == "Ready.\n\nFix the build."
    assert human_and_assistant_turns(messages[:1]) is None
    assert human_and_assistant_turns([message("user", f"  {HARNESS_LINE}  ")]) is None


def test_a_cut_tool_output_shows_its_head_the_marker_and_its_tail_and_is_no_turn_to_embed() -> (
    None
):
    """What would drift silently: a cut output read as its head alone, or the marker's count lost, where a reader shows it; or a cut output, a tool result by its kind whatever its role, embedded as a turn."""

    cut = message("tool", "head\n", Cut(tail="\ntail", dropped_tokens=7))

    assert shown(part_of(cut)) == "head\n\n[... 7 tokens dropped ...]\n\ntail"
    assert shown(part_of(message("user", "whole"))) == "whole"
    assert (
        human_and_assistant_turns(
            [message("user", "x", Cut(tail="y", dropped_tokens=1))]
        )
        is None
    )

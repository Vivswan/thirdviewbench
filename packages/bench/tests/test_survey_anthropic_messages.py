"""The Anthropic Messages reader over the hand-written body and its refusals.

The system prompt a system turn, an in-list system message a system turn at its position, text
blocks joined, a tool_use block a call carrying its input whole, a tool_result block a tool result
under the user role with the words beside it, the think block read as nothing, an image as empty,
and every refusal by position and kind, never by the body's text.

What would drift silently: a thinking block would read as the reply's words, a tool_result's
content list would lose its text blocks, a tool_use's input would be rendered instead of carried,
a message with a key the API never accepted would read with that key unread, a system message
inside messages would be refused as a fourth role or read as the user's words, and a block of a
type the API adds tomorrow would pass as nothing.
"""

import json
import re
from pathlib import Path

import pytest

from thirdviewbench.data.survey.sources.formats import anthropic_messages
from thirdviewbench.data.survey.sources.records import RowShapeError

DATA = Path(__file__).parent / "data" / "survey" / "formats"

# A path a body plants where a value, a key or a kind belongs: no refusal below carries it.
PLANTED = "/example/planted-text"

# The think block's words in the body and the stream, which reach no turn.
HIDDEN = "hidden reasoning about /example/path"

# The prefix every refusal of the first message shares: the source and the body's name as given.
WHERE = "example: body message 0"

# The reply the body's assistant turns and the message document carry.
CALL = ("bash", {"command": "ls -a"})
TEXT = "Listing /example/path now."


def body() -> dict[str, object]:
    """The hand-written body with every block kind, fresh for each test."""

    return json.loads((DATA / "anthropic-messages" / "body.json").read_text("utf-8"))


def plain(turn: tuple[object, ...]) -> tuple[object, ...]:
    """A turn as a plain tuple: its calls as name-and-arguments pairs in a list, its kind kept when the reader told one."""

    role, text, calls, *told = turn

    return (role, text, [tuple(item) for item in calls], *told)


def turns(document: object) -> list[tuple[object, ...]]:
    """The body's turns, each as a plain tuple."""

    return [
        plain(turn) for turn in anthropic_messages.turns_in(document, "body", "example")
    ]


def message(content: object, role: str = "user") -> dict[str, object]:
    """One message of the role with the content."""

    return {"role": role, "content": content}


def with_message(content: object, role: str = "user") -> dict[str, object]:
    """A body of one message."""

    return {
        "model": "example/model-a",
        "max_tokens": 8,
        "messages": [message(content, role)],
    }


def result(content: object = "a b", **fields: object) -> dict[str, object]:
    """A tool_result block with the content and any further field."""

    return {
        "type": "tool_result",
        "tool_use_id": "toolu_example_1",
        "content": content,
        **fields,
    }


def test_the_body_reads_as_turns_with_every_block_kind_in_its_place() -> None:
    """The system prompt opens as the system turn; an assistant message's text blocks join and its tool_use blocks are calls with their input whole.

    A user message with a tool_result block is a tool result whose text is the result's words and
    the words beside it in block order; the think block, thinking and redacted_thinking, and an
    image read as nothing; a tool_result without content is an empty result.
    """

    read = turns(body())

    assert read == [
        ("system", "Answer in one line.", []),
        ("user", "List /example/path.", []),
        ("assistant", TEXT, [CALL]),
        ("user", "a b\nNow describe it.", [], "tool_result"),
        ("assistant", "Two entries, a and b.", [("bash", {"command": "cat a"})]),
        ("user", "plain result\nsecond result", [], "tool_result"),
        ("assistant", "Done.", []),
        ("user", "", [], "tool_result"),
    ]
    assert HIDDEN in json.dumps(body())
    assert all(HIDDEN not in str(text) for _, text, *_ in read)
    assert all("an opaque body" not in str(text) for _, text, *_ in read)


def test_an_in_list_system_message_reads_as_a_system_turn_beside_the_top_level_field() -> (
    None
):
    """The SDK's third message member, a system message inside messages, reads as a system turn at its position.

    The API's in-list spelling of the system prompt comes after the top-level field's turn where the
    body carries both, first where it carries the member alone; its content a text or text blocks
    alone joined, as the field's, an image among them refused where a tool result passes one. The
    reply keeps the two roles: a document with the system role is refused by turn_of, which the
    stream assembler and the plain reply share.
    """

    both = {
        **with_message("List it."),
        "system": "Answer in one line.",
        "messages": [
            message("List it."),
            message(
                [
                    {"type": "text", "text": "Also: be terse."},
                    {"type": "text", "text": "No lists."},
                ],
                "system",
            ),
            message("a b", "assistant"),
        ],
    }
    assert turns(both) == [
        ("system", "Answer in one line.", []),
        ("user", "List it.", []),
        ("system", "Also: be terse.\nNo lists.", []),
        ("assistant", "a b", []),
    ]

    alone = with_message("Be terse.", "system")
    alone["messages"].append(message("List it."))
    assert turns(alone) == [("system", "Be terse.", []), ("user", "List it.", [])]

    with pytest.raises(
        RowShapeError, match=r"^example: body: role is one the format does not define$"
    ):
        anthropic_messages.turn_of(
            {"role": "system", "content": [], "stop_reason": "end_turn"},
            "body",
            "example",
        )


def test_the_reply_document_reads_through_the_same_turn_reader_with_its_stop_word() -> (
    None
):
    """The message document, the API's reply, reads as the assistant's turn through the body's own turn reader, its stop_reason the stop word and no second word; a document still open, stop_reason null, gives none."""

    document = json.loads((DATA / "sse" / "anthropic-complete.json").read_text("utf-8"))

    assert plain(anthropic_messages.turn_of(document, "body", "example")) == (
        "assistant",
        TEXT,
        [CALL],
    )
    assert anthropic_messages.stop_of(document, "body", "example") == ("tool_use", None)
    assert anthropic_messages.stop_of(
        {**document, "stop_reason": None}, "body", "example"
    ) == (None, None)


@pytest.mark.parametrize(
    ("content", "text"),
    [
        ("plain", "plain"),
        (
            [result("x"), result([{"type": "text", "text": "y"}, {"type": "image"}])],
            "x\ny",
        ),
        ([{"type": "text", "text": "before"}, result("x")], "before\nx"),
        ([{"type": "tool_result", "tool_use_id": "toolu_example_1"}], ""),
        ([{"type": "image", "source": {"type": "base64"}}], ""),
    ],
    ids=["a text", "two results", "words before", "no content", "an image alone"],
)
def test_a_user_message_s_content_forms_read_as_their_words(
    content: object, text: str
) -> None:
    """A text is itself; the texts of tool_result blocks and the text blocks beside them join in block order, an image among a result's blocks nothing; a tool_result without content is empty; an image alone is an empty user turn, no result."""

    kind = ("tool_result",) if "tool_result" in json.dumps(content) else ()

    assert turns(with_message(content)) == [("user", text, [], *kind)]


@pytest.mark.parametrize(
    ("document", "line"),
    [
        (PLANTED, "example: body is str, not dict"),
        ({"model": "m"}, "example: body has no messages"),
        ({"messages": PLANTED}, "example: body messages is str, not list"),
        ({"messages": [PLANTED]}, f"{WHERE} is str, not dict"),
        (
            {"messages": [{"role": "user", "content": "x", PLANTED: 1}]},
            f"{WHERE} carries a key outside the format",
        ),
        (
            {"messages": [{"role": PLANTED, "content": "x"}]},
            f"{WHERE}: role is one the format does not define",
        ),
        (
            {"messages": [{"role": 5, "content": "x"}]},
            f"{WHERE}'s role is int, not str",
        ),
        ({"messages": [{"role": "user"}]}, f"{WHERE} has no content"),
        ({"messages": [{"content": "x"}]}, f"{WHERE} has no role"),
        ({"messages": [message(5)]}, f"{WHERE}'s content is int, not str or list"),
        ({"messages": [message([PLANTED])]}, f"{WHERE} block 0 is str, not dict"),
        ({"messages": [message([{"text": "x"}])]}, f"{WHERE} block 0 has no type"),
        (
            {"messages": [message([{"type": 5}])]},
            f"{WHERE} block 0's type is int, not str",
        ),
        (
            {"messages": [message([{"type": PLANTED}])]},
            f"{WHERE} block 0: type is one the format does not define",
        ),
        ({"messages": [message([{"type": "text"}])]}, f"{WHERE} block 0 has no text"),
        (
            {"messages": [message([{"type": "text", "text": None}])]},
            f"{WHERE} block 0's text is NoneType, not str",
        ),
        (
            {
                "messages": [
                    message(
                        [{"type": "tool_use", "name": " ", "input": {}}], "assistant"
                    )
                ]
            },
            f"{WHERE} block 0's name is empty",
        ),
        (
            {
                "messages": [
                    message([{"type": "tool_use", "name": "bash"}], "assistant")
                ]
            },
            f"{WHERE} block 0 has no input",
        ),
        (
            {
                "messages": [
                    message(
                        [{"type": "tool_use", "name": "bash", "input": PLANTED}],
                        "assistant",
                    )
                ]
            },
            f"{WHERE} block 0's input is str, not dict",
        ),
        (
            {"messages": [message([result({"a": 1})])]},
            f"{WHERE} block 0's content is dict, not str or list",
        ),
        (
            {"messages": [message([result([{"type": PLANTED}])])]},
            f"{WHERE} block 0 content block 0: type is one the format does not define",
        ),
        ({"system": 5, "messages": []}, "example: body system is int, not str or list"),
        (
            {"system": [{"type": PLANTED, "text": "x"}], "messages": []},
            "example: body system block 0: type is one the format does not define",
        ),
        (
            {"system": [{"type": "text"}], "messages": []},
            "example: body system block 0 has no text",
        ),
        (
            {"system": [{"type": "thinking", "thinking": PLANTED}], "messages": []},
            "example: body system block 0: type is one the format does not define",
        ),
        (
            {
                "messages": [
                    message([result([{"type": "thinking", "thinking": PLANTED}])])
                ]
            },
            f"{WHERE} block 0 content block 0: type is one the format does not define",
        ),
        (
            {"messages": [{"role": "system", "content": "x", PLANTED: 1}]},
            f"{WHERE} carries a key outside the format",
        ),
        ({"messages": [{"role": "system"}]}, f"{WHERE} has no content"),
        (
            {"messages": [message(5, "system")]},
            f"{WHERE}'s content is int, not str or list",
        ),
        (
            {
                "messages": [
                    message(
                        [{"type": "tool_use", "name": "bash", "input": {}}], "system"
                    )
                ]
            },
            f"{WHERE} block 0: type is one the format does not define",
        ),
        (
            {
                "messages": [
                    message([{"type": "image", "source": {"type": "base64"}}], "system")
                ]
            },
            f"{WHERE} block 0: type is one the format does not define",
        ),
        (
            {
                "system": [{"type": "image", "source": {"type": "base64"}}],
                "messages": [],
            },
            "example: body system block 0: type is one the format does not define",
        ),
    ],
    ids=[
        "no mapping",
        "no messages",
        "messages that are no list",
        "a message that is no mapping",
        "a key outside the format",
        "a role outside the format",
        "a role that is no text",
        "no content",
        "no role",
        "a content of another kind",
        "a block that is no mapping",
        "a block without a type",
        "a type that is no text",
        "a type outside the format",
        "a text block without text",
        "a text block with a null text",
        "a blank tool name",
        "a tool_use without input",
        "an input that is no mapping",
        "a result content that is a mapping",
        "a result block of another type",
        "a system of another kind",
        "a system block of another type",
        "a system block without text",
        "a think block in the system prompt",
        "a think block in a result",
        "a system message with a key outside the format",
        "a system message without content",
        "a system message content of another kind",
        "a tool_use block in a system message",
        "an image block in a system message",
        "an image block in the system field",
    ],
)
def test_a_body_outside_the_format_is_refused_by_position_and_kind_never_by_its_text(
    document: object, line: str
) -> None:
    """Each refusal is one line naming the source, the message, block or key's position and the kind, carrying nothing the body planted where a value, a key or a kind belongs, and each is the house's RowShapeError."""

    with pytest.raises(RowShapeError, match=f"^{re.escape(line)}$") as refused:
        turns(document)

    assert "planted" not in str(refused.value)


def test_the_planted_text_check_fails_on_a_line_that_carries_it() -> None:
    """The positive control of the leak check above: a refusal carrying the planted text fails the same assertion."""

    with pytest.raises(AssertionError):
        assert "planted" not in f"example: body message 0 is {PLANTED}"


@pytest.mark.parametrize(
    ("document", "line"),
    [
        ({"type": "message"}, "example: body has no stop_reason"),
        ({"stop_reason": 5}, "example: body's stop_reason is int, not str"),
        ({"stop_reason": "end_turn", "content": []}, "example: body has no role"),
    ],
    ids=[
        "no stop_reason",
        "a stop_reason that is no text",
        "a document without a role",
    ],
)
def test_a_document_outside_the_message_shape_is_refused_by_place_and_kind(
    document: dict[str, object], line: str
) -> None:
    """The stop reader and the turn reader refuse a document outside the message shape by its place and the kind: an absent stop_reason is a shape the API never writes, where null is the open stream's."""

    with pytest.raises(RowShapeError, match=f"^{re.escape(line)}$"):
        if "role" in line:
            anthropic_messages.turn_of(document, "body", "example")
        else:
            anthropic_messages.stop_of(document, "body", "example")

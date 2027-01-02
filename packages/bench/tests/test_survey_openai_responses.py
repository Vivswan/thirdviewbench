"""The Responses conversation reader over hand-written items: role records through the chat reader, a response as one assistant turn of its texts and calls, a call's output as a tool turn, and the reader's own refusals by place and kind, never by text.

What would drift silently: a response's reasoning item carries an encrypted body and would read
as text, a second message or call in one response would be dropped, a call's arguments would be
rendered instead of carried as the source gave them, a payload field absent from an item would
read as an empty turn where the format writes it always, an assistant message or a reasoning item
a harness stored back without the fields the API fills would be refused whole, a custom tool call
would go unread, and an item or an output item of a kind the format does not define would pass as
a turn without text. The shared chat reader's own cases are read once elsewhere: a developer
record in tests/test_survey_provider_bodies.py, a record without content in
tests/test_survey_formats.py, and the shape helpers' refusals in tests/test_survey_formats.py and
tests/test_survey_refusal_places.py.
"""

import json
import re
import typing

import pytest
import typing_extensions
from openai.types.responses import (
    ResponseOutputMessageParam,
    ResponseOutputTextParam,
    ResponseReasoningItemParam,
    ResponseUserInputContentParam,
)
from pydantic import TypeAdapter

from thirdviewbench.data.survey.sources.formats import openai_responses
from thirdviewbench.data.survey.sources.records import (
    ARGUMENTS_MALFORMED,
    RowShapeError,
    turns_of,
)

# A path and a token an item plants where a value or a kind belongs: no refusal below carries either.
PLANTED = "/home/example/secret sk-example-A9bX7c0"

# A text holding a line separator inside it, written as its escape so the file stays ASCII: it must reach the turn whole.
SEPARATED = "a\u2028b"

# The two records every conversation opens with, in the shape the chat format shares.
SYSTEM = {"role": "system", "content": "be brief"}
USER = {"role": "user", "content": "fix it"}

# The prefix every refusal of the list shares: the source and the list's name as given.
WHERE = "example: messages message 0"

# The one line every request input outside the SDK's shape is refused with.
OUTSIDE_INPUT = "example: input item 0 is outside the Responses input's shape"


def response(*items: object) -> dict[str, object]:
    """A response object with the output items given, the rest of its fields as the API answers them."""

    return {
        "id": "resp-example-1",
        "object": "response",
        "model": "example/model-a",
        "status": "completed",
        "created_at": 1767225600,
        "completed_at": 1767225601,
        "output": list(items),
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        "reasoning": {"effort": "medium", "summary": None},
        "tools": [],
        "error": None,
        "incomplete_details": None,
    }


def reasoning() -> dict[str, object]:
    """A reasoning item: an encrypted body and an empty summary, which reads as nothing."""

    return {
        "id": "rs-example-1",
        "type": "reasoning",
        "summary": [],
        "content": [],
        "encrypted_content": "an opaque body",
    }


def call(command: str, call_id: str = "call-1") -> dict[str, object]:
    """A function call item of the shell tool with the command, its arguments JSON held in a string."""

    return {
        "id": "fc-example-1",
        "type": "function_call",
        "call_id": call_id,
        "name": "bash",
        "arguments": json.dumps({"command": command}),
        "status": "completed",
    }


def message(*texts: str) -> dict[str, object]:
    """A message item of the texts, one output_text part each."""

    return {
        "id": "msg-example-1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": "final_answer",
        "content": [
            {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
            for text in texts
        ],
    }


def result(output: object, call_id: str = "call-1") -> dict[str, object]:
    """A function call's output item."""

    return {"type": "function_call_output", "call_id": call_id, "output": output}


def without(item: dict[str, object], key: str) -> dict[str, object]:
    """The item with the key absent."""

    return {name: value for name, value in item.items() if name != key}


def plain(turn: tuple[object, ...]) -> tuple[object, ...]:
    """A turn as a plain tuple: its calls as name-and-arguments pairs in a list, its kind kept when the reader told one."""

    role, text, calls, *told = turn

    return (role, text, [tuple(item) for item in calls], *told)


def turns(items: object) -> list[tuple[object, ...]]:
    """The items as turns, each as a plain tuple."""

    return [
        plain(turn) for turn in openai_responses.turns_in(items, "messages", "example")
    ]


def test_the_list_reads_as_turns_in_order_with_calls_carried_whole_and_reasoning_read_as_nothing() -> (
    None
):
    """The opening records, a response of a reasoning item and a call, the call's output, and a response of one message read as five turns in order: the arguments decoded as the source gave them, the reasoning read as nothing, the output a tool turn."""

    items = [
        SYSTEM,
        USER,
        response(reasoning(), call("ls -a")),
        result("a b"),
        response(message("done")),
    ]

    assert turns(items) == [
        ("system", "be brief", []),
        ("user", "fix it", []),
        ("assistant", "", [("bash", {"command": "ls -a"})]),
        ("tool", "a b", []),
        ("assistant", "done", []),
    ]


def test_a_reasoning_item_is_the_model_s_hidden_reasoning_and_reads_as_nothing() -> (
    None
):
    """A reasoning item is the API's own item for the model's hidden reasoning, an encrypted body and a summary: no words of the reply, so it alone among the output items reads as nothing, and none of its text reaches the turn."""

    hidden = {
        **reasoning(),
        "encrypted_content": PLANTED,
        "summary": [{"type": "summary_text", "text": PLANTED}],
    }

    assert turns([response(hidden, message("done"))]) == [("assistant", "done", [])]
    assert turns([response(hidden)]) == [("assistant", "", [])]


def test_a_line_separator_inside_a_text_reaches_the_turn_whole() -> None:
    """A message part's text and a record's content holding a literal line separator reach their turns whole: the reader splits no text."""

    items = [{"role": "user", "content": SEPARATED}, response(message(SEPARATED))]

    assert turns(items) == [("user", SEPARATED, []), ("assistant", SEPARATED, [])]


@pytest.mark.parametrize(
    ("part", "line"),
    [
        ({"type": "input_text"}, f"{WHERE} part 0 has no text"),
        (
            {"type": "input_text", "text": None},
            f"{WHERE} part 0's text is NoneType, not str",
        ),
    ],
    ids=["absent", "null"],
)
def test_a_record_s_text_bearing_part_without_text_is_refused_before_the_chat_reader(
    part: dict[str, object], line: str
) -> None:
    """A user record whose input_text part lacks its text, or holds it null, would read as an empty turn through the chat reader.

    The input path refuses it first, by position when absent and by kind when null; an image part,
    bearing no text, passes.
    """

    with pytest.raises(RowShapeError, match=f"^{re.escape(line)}$"):
        turns([{"role": "user", "content": [part]}])

    assert turns([{"role": "user", "content": [{"type": "input_image"}]}]) == [
        ("user", "", [])
    ]


def test_a_response_of_several_messages_and_calls_is_one_turn_of_them_all() -> None:
    """Two message items' texts join with a newline and two calls stand in order in the one turn; an empty output is an empty tool turn, and a record's null content a turn without text by the chat reader's rule."""

    items = [
        response(
            message("first"),
            call("ls", "call-1"),
            message("second"),
            call("pwd", "call-2"),
        ),
        result("a", "call-1"),
        result("", "call-2"),
        {"role": "user", "content": None},
    ]

    assert turns(items) == [
        (
            "assistant",
            "first\nsecond",
            [("bash", {"command": "ls"}), ("bash", {"command": "pwd"})],
        ),
        ("tool", "a", []),
        ("tool", "", []),
        ("user", "", []),
    ]


def test_a_call_whose_arguments_are_no_json_is_kept_as_the_text_in_a_response_and_a_request_alike() -> (
    None
):
    """A function call whose arguments text holds no JSON reads through the chat reader's arguments_of in both places the format carries one, a response's output and a request's input.

    The call is kept with the text as its arguments, marked for the shared check, which records
    ARGUMENTS_MALFORMED once; the kept text reaches no line and no word of the problem.
    """

    item = {
        "type": "function_call",
        "call_id": "call-1",
        "name": "bash",
        "arguments": PLANTED,
    }
    kept = [("assistant", "", [("bash", PLANTED)])]

    output = openai_responses.turns_in(
        [response({**call("ls"), "arguments": PLANTED})], "messages", "example"
    )
    read, problems = openai_responses.input_turns([item], "input", "example")

    assert [plain(turn) for turn in output] == kept
    assert ([plain(turn) for turn in read], problems) == (kept, ())
    assert turns_of(output, "coding", "example").problems == (ARGUMENTS_MALFORMED,)
    assert turns_of(read, "coding", "example").problems == (ARGUMENTS_MALFORMED,)
    for word in PLANTED.split():
        assert word not in ARGUMENTS_MALFORMED


def test_turn_of_carries_a_call_s_arguments_decoded_and_marks_a_result_under_the_user_role() -> (
    None
):
    """One item alone reads the same: a response's call as its name and decoded arguments, a record through the chat reader, which marks a user-role record carrying a call id as a tool result, and an output as a tool turn."""

    assert plain(
        openai_responses.turn_of(response(call("echo done")), "m", "example")
    ) == (
        "assistant",
        "",
        [("bash", {"command": "echo done"})],
    )
    assert plain(openai_responses.turn_of(USER, "m", "example")) == (
        "user",
        "fix it",
        [],
    )
    assert plain(
        openai_responses.turn_of(
            {"role": "user", "content": "a b", "tool_call_id": "call-1"}, "m", "example"
        )
    ) == ("user", "a b", [], "tool_result")
    assert plain(openai_responses.turn_of(result("x"), "m", "example")) == (
        "tool",
        "x",
        [],
    )


@pytest.mark.parametrize(
    ("item", "absent", "null"),
    [
        (
            {"object": "response", "output": []},
            f"{WHERE} has no output",
            f"{WHERE}'s output is NoneType, not list",
        ),
        (
            response(call("ls")),
            f"{WHERE} output item 0 has no arguments",
            f"{WHERE} output item 0's arguments is NoneType, not str",
        ),
        (
            response(
                {**message("x"), "content": [{"type": "output_text", "text": "x"}]}
            ),
            f"{WHERE} output item 0 part 0 has no text",
            f"{WHERE} output item 0 part 0's text is NoneType, not str",
        ),
    ],
    ids=["a response's output", "a call's arguments", "a part's text"],
)
def test_a_payload_field_absent_is_refused_by_place_and_null_by_kind(
    item: dict[str, object], absent: str, null: str
) -> None:
    """A payload field the format always writes, at each of the three depths the reader walks, in a pair.

    Absent, the item is refused by its position and the field's name, never read as an empty
    turn; null, which the format never writes, by the field's kind.
    """

    field = absent.rsplit(" ", 1)[1]
    if " part 0" in absent:
        edited = {**item, "output": [{**item["output"][0], "content": [{}]}]}
        part = {"type": "output_text", "text": "x"}
        edited["output"][0]["content"] = [without(part, field)]
        nulled = {
            **item,
            "output": [{**item["output"][0], "content": [{**part, field: None}]}],
        }
    elif " output item 0" in absent:
        inner = item["output"][0]
        edited = {**item, "output": [without(inner, field)]}
        nulled = {**item, "output": [{**inner, field: None}]}
    else:
        edited = without(item, field)
        nulled = {**item, field: None}

    with pytest.raises(RowShapeError, match=f"^{re.escape(absent)}$"):
        turns([edited])
    with pytest.raises(RowShapeError, match=f"^{re.escape(null)}$"):
        turns([nulled])


@pytest.mark.parametrize(
    ("items", "line"),
    [
        (
            [{"id": "x", PLANTED: True}],
            f"{WHERE} is an item of a kind the format does not define",
        ),
        (
            [response(reasoning(), {"type": PLANTED})],
            f"{WHERE} output item 1: type is one the format does not define",
        ),
        (
            [response({**call("ls"), "name": "", "id": PLANTED})],
            f"{WHERE} output item 0's name is empty",
        ),
        (
            [response({**call("ls"), "arguments": "[1]", "id": PLANTED})],
            f"{WHERE} output item 0's arguments is no JSON object",
        ),
        (
            [response({**message("x"), "content": [{"type": PLANTED, "text": "x"}]})],
            f"{WHERE} output item 0 part 0: type is one the format does not define",
        ),
    ],
    ids=[
        "an item of another kind",
        "an output item of another type",
        "a call without a name",
        "arguments that are no JSON object",
        "a content part of another type",
    ],
)
def test_an_item_outside_the_format_is_refused_by_place_and_kind_never_by_its_text(
    items: object, line: str
) -> None:
    """The reader's own refusals of the stored list, each one line naming the source, the item by its position and its kind, and each the house's RowShapeError.

    An item, an output item or a content part of a kind the format does not define, a call
    without a name and arguments that are no JSON object; the line carries nothing an item
    planted where a value, an id or a kind belongs, and every item plants it, the positive
    control.
    """

    with pytest.raises(RowShapeError, match=f"^{re.escape(line)}$") as refused:
        turns(items)

    assert PLANTED in json.dumps(items)
    for word in PLANTED.split():
        assert word not in str(refused.value)


def test_a_request_s_input_items_read_as_the_api_documents_them_and_an_unread_type_is_a_problem() -> (
    None
):
    """A raw request's input, which the stored list's reader refuses at its first reasoning item, a function_call item it reads as the assistant's call, reads through input_turns.

    A developer record the system turn, input_text and output_text parts, a function_call item the
    assistant's turn of its call with the arguments decoded, its output a tool turn, a reasoning
    item nothing, and an item of a type the reader does not read nothing with the one problem
    recorded once; the planted value of the unread item and the reasoning reaches no turn and no
    problem.

    An item of an id alone is the API's item reference, which the SDK admits and this reader does
    not read: the one problem, no turn, its other keys unread.

    An item is placed by the member its type names, never by the fields it carries: the API's
    additional_tools item carries a role and no content and is the tool definitions a harness adds
    mid-conversation, nothing and no problem, never a message.
    """

    unread = {
        "type": "web_search_call",
        "id": "ws-example-1",
        "status": "completed",
        "action": {"type": "search", "query": PLANTED},
    }
    items = [
        {"role": "developer", "content": [{"type": "input_text", "text": "cfg"}]},
        {"role": "user", "content": [{"type": "input_text", "text": "fix it"}]},
        {**reasoning(), "summary": [{"type": "summary_text", "text": PLANTED}]},
        call("ls -a"),
        result("a b"),
        {**message("done"), "status": "completed"},
        unread,
        result("c", "call-2"),
    ]

    read, problems = openai_responses.input_turns(items, "input", "example")

    assert [plain(turn) for turn in read] == [
        ("system", "cfg", []),
        ("user", "fix it", []),
        ("assistant", "", [("bash", {"command": "ls -a"})]),
        ("tool", "a b", []),
        ("assistant", "done", []),
        ("tool", "c", []),
    ]
    assert problems == ("input item of a type not read",)
    assert PLANTED not in repr((read, problems))

    read, problems = openai_responses.input_turns(
        [item for item in items if item is not unread], "input", "example"
    )
    assert len(read) == 6
    assert problems == ()

    reference = [{"id": "msg-example-9", PLANTED: True}]
    assert openai_responses.input_turns(reference, "input", "example") == (
        [],
        ("input item of a type not read",),
    )

    placed_by_type = [
        {
            "type": "additional_tools",
            "role": "developer",
            "tools": [
                {"type": "function", "name": "edit", "parameters": None, "strict": None}
            ],
        },
    ]
    assert openai_responses.input_turns(placed_by_type, "input", "example") == ([], ())

    assert plain(openai_responses.turn_of(call("pwd"), "m", "example")) == (
        "assistant",
        "",
        [("bash", {"command": "pwd"})],
    )


@pytest.mark.parametrize(
    "items",
    [
        [
            {
                "type": ["message"],
                "role": "assistant",
                "content": [{"type": "output_text", "text": PLANTED}],
            }
        ],
        [{"object": "response", "model": PLANTED, "output": []}],
        [{"type": PLANTED, "id": "x"}],
        [
            {
                "type": "function_call_output",
                "call_id": "c",
                "output": [
                    {
                        "type": "input_video_reference",
                        "execution": "client",
                        "video_id": PLANTED,
                    }
                ],
            }
        ],
        [{"type": "function_call", "name": "bash", "call_id": PLANTED}],
    ],
    ids=[
        "a type that is a list beside a role",
        "a response object among the input",
        "an item type the SDK does not define",
        "a video reference in a call's output",
        "a call without arguments",
    ],
)
def test_a_request_input_outside_the_api_s_shape_is_refused_by_position_and_kind(
    items: object,
) -> None:
    """The SDK's own input item model is the admitted shape: an item outside it is refused by the item's position and the one kind, never by its text.

    A shape the API never wrote, or a part a container does not admit, a video reference in a
    call's output among them.

    The SDK admits a call whose arguments are no JSON, which the reader then keeps as the text
    under the shared check's word. A type that is a list, which no mapping can key, is refused the
    same way: the stored forms are looked up by a text type alone, never by the value as given.
    Every item plants the value as a text, an id or a kind, the positive control of the leak check.
    """

    with pytest.raises(RowShapeError, match=f"^{re.escape(OUTSIDE_INPUT)}$") as refused:
        openai_responses.input_turns(items, "input", "example")

    assert PLANTED in json.dumps(items)
    for word in PLANTED.split():
        assert word not in str(refused.value)


def test_a_custom_tool_call_and_its_output_read_as_the_assistant_s_call_and_a_tool_turn() -> (
    None
):
    """The API's custom tool call, a call whose input is the text the model wrote, reads as the assistant's turn of that call with the input as its arguments, and its output as a tool turn of its words, a text or its input_text parts' texts joined.

    A blank name is refused by position; an output of a part kind the SDK does not admit is outside
    the input's shape; the stored list's reader keeps refusing the item kind, as its callers pin.
    """

    call = {
        "type": "custom_tool_call",
        "call_id": "call-9",
        "name": "edit",
        "input": "a+b",
    }
    texts = {
        "type": "custom_tool_call_output",
        "call_id": "call-9",
        "output": [
            {"type": "input_text", "text": "ok"},
            {
                "type": "input_image",
                "image_url": "/example/image.png",
                "detail": "auto",
            },
            {"type": "input_text", "text": "more"},
        ],
    }
    plain_output = {
        "type": "custom_tool_call_output",
        "call_id": "call-9",
        "output": "done",
    }

    read, problems = openai_responses.input_turns(
        [USER, call, texts, plain_output], "input", "example"
    )

    assert [plain(turn) for turn in read] == [
        ("user", "fix it", []),
        ("assistant", "", [("edit", "a+b")]),
        ("tool", "ok\nmore", []),
        ("tool", "done", []),
    ]
    assert problems == ()

    with pytest.raises(RowShapeError, match=r"^example: input item 0's name is empty$"):
        openai_responses.input_turns([{**call, "name": " "}], "input", "example")
    with pytest.raises(RowShapeError, match=f"^{re.escape(OUTSIDE_INPUT)}$") as refused:
        openai_responses.input_turns(
            [{**plain_output, "output": [{"type": PLANTED}]}], "input", "example"
        )
    for word in PLANTED.split():
        assert word not in str(refused.value)
    with pytest.raises(
        RowShapeError,
        match=r"^example: messages message 0 is an item of a kind the format does not define$",
    ):
        turns([call])


def required_of(form: object) -> set[str]:
    """The keys a TypedDict marks Required."""

    return {
        key
        for key, hint in typing.get_type_hints(form, include_extras=True).items()
        if typing.get_origin(hint) in (typing.Required, typing_extensions.Required)
    }


def test_a_stored_assistant_message_and_reasoning_item_read_without_the_fields_the_api_fills() -> (
    None
):
    """An assistant message a harness stored back without its id and status and with output_text parts without annotations, and a reasoning item without its id and summary, read as the API's own forms do.

    The SDK's input item model is tried first and admits the full forms and the easy assistant
    text; the stored forms are the SDK's members with those fields alone optional, pinned key for
    key against the SDK; a stored message without content, with a part of a kind outside the
    format or a reasoning summary of another kind stays outside the input's shape, the planted
    values in no line.
    """

    stored = {
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "output_text", "text": "done"},
            {"type": "refusal", "refusal": "No more."},
        ],
    }
    hidden = [
        {"type": "reasoning", "encrypted_content": PLANTED},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": PLANTED}]},
    ]

    read, problems = openai_responses.input_turns(
        [
            USER,
            *hidden,
            stored,
            {"type": "message", "role": "assistant", "content": "ok"},
        ],
        "input",
        "example",
    )

    assert [plain(turn) for turn in read] == [
        ("user", "fix it", []),
        ("assistant", "done\nNo more.", []),
        ("assistant", "ok", []),
    ]
    assert problems == ()
    assert PLANTED not in repr(read)
    assert openai_responses.input_turns([message("done")], "input", "example") == (
        openai_responses.input_turns(
            [{**stored, "content": stored["content"][:1]}], "input", "example"
        )
    )

    for item in (
        {"type": "message", "role": "assistant", "id": PLANTED},
        {"type": "message", "role": "assistant", "content": [{"type": PLANTED}]},
        {
            "type": "message",
            "role": "assistant",
            "id": PLANTED,
            "content": [{"type": "output_text"}],
        },
        {"type": "reasoning", "summary": PLANTED},
    ):
        assert PLANTED in json.dumps(item)
        with pytest.raises(
            RowShapeError, match=f"^{re.escape(OUTSIDE_INPUT)}$"
        ) as refused:
            openai_responses.input_turns([item], "input", "example")
        for word in PLANTED.split():
            assert word not in str(refused.value)

    for form, member, filled in (
        (openai_responses.StoredMessage, ResponseOutputMessageParam, {"id", "status"}),
        (openai_responses.StoredOutputText, ResponseOutputTextParam, {"annotations"}),
        (
            openai_responses.StoredReasoning,
            ResponseReasoningItemParam,
            {"id", "summary"},
        ),
    ):
        assert set(typing.get_type_hints(form)) == set(typing.get_type_hints(member))
        assert required_of(member) - required_of(form) == filled
        assert required_of(form) <= required_of(member)


def test_a_request_input_reads_the_api_s_other_documented_forms() -> None:
    """A function_call_output's output in its list form reads its input_text parts' texts, an input_image part nothing.

    An assistant message's refusal part reads as its words, the model's refusal being its reply, in
    the request input and in a response's output alike; an input_file part passes as nothing. The
    stored list's reader holds a call output to text alone, so the list form is its refusal by kind.
    """

    listed = {
        "type": "function_call_output",
        "call_id": "call-1",
        "output": [
            {"type": "input_text", "text": "ok"},
            {"type": "input_image", "image_url": "/example/image.png"},
            {"type": "input_text", "text": "more"},
        ],
    }
    refusing = {
        "type": "message",
        "id": "msg-example-2",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "refusal", "refusal": "Unable to comply."}],
    }
    filed = {"role": "user", "content": [{"type": "input_file", "file_id": "f-1"}]}

    read, problems = openai_responses.input_turns(
        [listed, refusing, filed], "input", "example"
    )

    assert [plain(turn) for turn in read] == [
        ("tool", "ok\nmore", []),
        ("assistant", "Unable to comply.", []),
        ("user", "", []),
    ]
    assert problems == ()
    assert turns(
        [response({**message("x"), "content": [{"type": "refusal", "refusal": "No."}]})]
    ) == [("assistant", "No.", [])]
    with pytest.raises(
        RowShapeError, match=f"^{re.escape(WHERE)}'s output is list, not str$"
    ):
        turns([listed])


def test_the_api_s_media_parts_pass_as_wordless_with_the_text_beside_them_kept() -> (
    None
):
    """The Responses API's media parts, audio in a call's output and audio and video references in a user message, each in the forms the SDK's own models admit, pass as wordless parts as an image does, the text beside them kept whole.

    The examples are held to the SDK's user content model in the pin itself, so they stay the API's
    forms by construction.
    """

    audio_file = {"type": "input_audio", "file_id": "file-example"}
    audio_data = {"type": "input_audio", "audio_url": "data:audio/wav;base64,aGk="}
    video_id = {
        "type": "input_video_reference",
        "execution": "client",
        "video_id": "video-example",
    }
    video_file = {
        "type": "input_video_reference",
        "execution": "server",
        "file_id": "file-example-2",
    }
    for part in (audio_file, audio_data, video_id, video_file):
        TypeAdapter(ResponseUserInputContentParam).validate_python(part)

    media = [
        {
            "type": "function_call_output",
            "call_id": "call-1",
            "output": [{"type": "input_text", "text": "listen"}, audio_file],
        },
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "a"},
                audio_data,
                video_id,
                video_file,
                {"type": "input_text", "text": "b"},
            ],
        },
    ]

    read, problems = openai_responses.input_turns(media, "input", "example")

    assert [plain(turn) for turn in read] == [
        ("tool", "listen", []),
        ("user", "a\nb", []),
    ]
    assert problems == ()

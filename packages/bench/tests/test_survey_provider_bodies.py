"""The three provider dialects as one family over hand-written bodies and documents.

The form by the body's markers under the closed rule, a request's turns through the dialect's own
reader, each plain document's reply in the stop form, and every refusal by position and kind, never
by the body's text.

What would drift silently: a Responses body's instructions or text input would drop the system
prompt or the user's words, a developer message would meet the shared role check's refusal, a stop
word outside the contract's grammar would reach a record, a chat body carrying max_tokens would read
under the Messages reader and be refused by its system role, a body of the shared shape would be
guessed a dialect, and a body or a document of a fourth dialect would read as one of the three.
"""

import json
import re
import types
import typing
from collections.abc import Callable
from pathlib import Path

import pytest
import typing_extensions
from anthropic.types import ContentBlockParam, MessageParam, ToolParam
from anthropic.types.message_create_params import MessageCreateParamsBase
from openai.types.chat import (
    ChatCompletionContentPartParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageParam,
    ChatCompletionMessageToolCallUnionParam,
)
from openai.types.chat.completion_create_params import CompletionCreateParamsBase
from openai.types.responses import ResponseInputItemParam

from thirdviewbench.data.survey.sources.formats import (
    anthropic_messages,
    openai_messages,
    openai_responses,
    provider_bodies,
)
from thirdviewbench.data.survey.sources.records import (
    ARGUMENTS_MALFORMED,
    MESSAGE_WITHOUT_CONTENT,
    RowShapeError,
    turns_of,
)

DATA = Path(__file__).parent / "data" / "survey" / "formats"

# A path a body plants where a value, a key or a kind belongs: no refusal below carries it.
PLANTED = "/example/planted-text"

# The reply every plain document under tests/data/survey/formats/sse carries: one text and one call.
TEXT = "Listing /example/path now."
CALL = ("bash", {"command": "ls -a"})

# A chat body's messages in the shape the chat and Responses readers share.
DEVELOPER = {"role": "developer", "content": "cfg"}
USER = {"role": "user", "content": "fix it"}

# A body of messages and max_tokens, the two keys the chat and Messages APIs share, for one marker at a time on top.
SHARED_KEYS: dict[str, object] = {"model": "m", "max_tokens": 8, "messages": [USER]}


def marked(**fields: object) -> dict[str, object]:
    """The shared body with the fields on top."""

    return {**SHARED_KEYS, **fields}


def with_message(message: dict[str, object]) -> dict[str, object]:
    """The shared body with the message after the user's."""

    return marked(messages=[USER, message])


def with_part(kind: object) -> dict[str, object]:
    """The shared body with one user message of one content part of the kind."""

    return marked(messages=[{"role": "user", "content": [{"type": kind}]}])


# Each route of the marker rule: the name, the body and the form it reads as.
ROUTES: list[tuple[str, dict[str, object], str]] = [
    ("input", {"input": []}, "responses"),
    (
        "every key",
        {"input": [], "messages": [], "max_tokens": 1, "system": "s"},
        "responses",
    ),
    *[
        (f"the {key} key", marked(**{key: 1}), "anthropic_messages")
        for key in sorted(provider_bodies.ANTHROPIC_KEYS)
    ],
    (
        "a tool with an input_schema",
        marked(tools=[{"name": "bash", "input_schema": {}}]),
        "anthropic_messages",
    ),
    *[
        (f"a {kind} block", with_part(kind), "anthropic_messages")
        for kind in sorted(provider_bodies.ANTHROPIC_BLOCK_TYPES)
    ],
    *[
        (f"the {key} key", marked(**{key: 1}), "chat_completions")
        for key in sorted(provider_bodies.CHAT_KEYS)
    ],
    (
        "a function tool",
        marked(tools=[{"type": "function", "function": {"name": "bash"}}]),
        "chat_completions",
    ),
    *[
        (
            f"a message with {key}",
            with_message({"role": "user", "content": "x", key: 1}),
            "chat_completions",
        )
        for key in sorted(provider_bodies.CHAT_MESSAGE_KEYS)
    ],
    *[
        (
            f"a {role} message",
            with_message({"role": role, "content": "x"}),
            "chat_completions",
        )
        for role in sorted(provider_bodies.CHAT_ROLES)
    ],
    *[
        (f"a {kind} part", with_part(kind), "chat_completions")
        for kind in sorted(provider_bodies.CHAT_PART_TYPES)
    ],
    (
        "a null content",
        with_message({"role": "assistant", "content": None}),
        "chat_completions",
    ),
    (
        "messages without max_tokens",
        {"model": "m", "messages": [USER]},
        "chat_completions",
    ),
    ("messages alone", {"messages": []}, "chat_completions"),
    (
        "the shared shape",
        marked(
            messages=[
                {"role": "system", "content": "s"},
                USER,
                {"role": "assistant", "content": [{"type": "text", "text": "a"}]},
            ]
        ),
        "undeclared",
    ),
    ("messages and max_tokens alone", {"messages": [], "max_tokens": 1}, "undeclared"),
    ("messages that are no list", {"messages": "x", "max_tokens": 1}, "undeclared"),
    ("tools that are no list", marked(tools={"input_schema": {}}), "undeclared"),
    (
        "a role that is no text",
        with_message({"role": ["tool"], "content": "x"}),
        "undeclared",
    ),
    ("a part type that is no text", with_part(["image"]), "undeclared"),
]


def document(name: str) -> dict[str, object]:
    """A plain document under the sse data folder."""

    return json.loads((DATA / "sse" / name).read_text("utf-8"))


def plain(turn: tuple[object, ...]) -> tuple[object, ...]:
    """A turn as a plain tuple: its calls as name-and-arguments pairs in a list, its kind kept when the reader told one."""

    role, text, calls, *told = turn

    return (role, text, [tuple(item) for item in calls], *told)


def request(body: object) -> tuple[str, list[tuple[object, ...]], tuple[str, ...]]:
    """The body's dialect, turns and problems, each turn a plain tuple."""

    read = provider_bodies.request_turns(body, "body", "example")

    return read.form, [plain(turn) for turn in read.turns], read.problems


def reply(body: object) -> tuple[object, ...]:
    """The document's reply with its turn a plain tuple."""

    read = provider_bodies.reply_of(body, "body", "example")

    return (read.dialect, plain(read.turn), read.stop_reason, read.incomplete_reason)


@pytest.mark.parametrize(
    ("body", "form"),
    [(body, form) for _, body, form in ROUTES],
    ids=[name for name, *_ in ROUTES],
)
def test_the_form_is_told_by_each_api_s_markers_in_the_rule_s_order(
    body: dict[str, object], form: str
) -> None:
    """Each row of the rule, one marker at a time, tells the form; a body of the shared shape with max_tokens is undeclared.

    The Responses API's input first; then a body of messages is the Messages API's by any one
    marker of its own, a request key, a tool's input_schema or a block kind, else the chat API's by
    any one of its own, a request key, a function tool, a message key, a role, a null content or a
    part kind, else the chat API's where max_tokens is absent. The rule is closed: a body carrying
    both APIs' markers is refused, as its own pin holds. The scan judges shapes and refuses none:
    messages, tools, a role or a part type of another kind are no marker, and the reader refuses
    them after.
    """

    assert provider_bodies.request_form(body, "body", "example") == form


@pytest.mark.parametrize(
    ("read", "line"),
    [
        (lambda: request(PLANTED), "example: body is str, not dict"),
        (
            lambda: request({"model": PLANTED, PLANTED: []}),
            "example: body is a body outside the three dialects",
        ),
        (
            lambda: request({"model": "m", "max_tokens": 8}),
            "example: body is a body outside the three dialects",
        ),
        (lambda: reply(PLANTED), "example: body is str, not dict"),
        (
            lambda: reply({"object": PLANTED, "type": PLANTED}),
            "example: body is a document outside the three dialects",
        ),
        (
            lambda: reply({"error": {"message": PLANTED, "type": "server_error"}}),
            "example: body is a document outside the three dialects",
        ),
    ],
    ids=[
        "a request that is no mapping",
        "a request of a fourth dialect",
        "max_tokens without messages",
        "a document that is no mapping",
        "a document of a fourth dialect",
        "an error document",
    ],
)
def test_a_body_or_document_outside_the_three_is_refused_by_place_never_by_its_keys(
    read: Callable[[], object], line: str
) -> None:
    """A fourth dialect tomorrow, a request without one of the three keys or a document without one of the three discriminators, is refused by the body's place and the kind, its keys and values in no line.

    An error document, which carries no reply, among them.
    """

    with pytest.raises(RowShapeError, match=f"^{re.escape(line)}$") as refused:
        read()

    assert "planted" not in str(refused.value)


def test_each_plain_document_gives_its_reply_in_the_stop_form() -> None:
    """The three plain documents give the dialect, the assistant's turn through the dialect's reader and the stop form the Tail carries: finish_reason, status with incomplete_details.reason, stop_reason.

    A Responses document cut at its token limit carries the reason beside its status, and a chat
    document still open carries no word.
    """

    assert reply(document("chat-complete.json")) == (
        "chat_completions",
        ("assistant", "The file is at /example/path.", [CALL]),
        "tool_calls",
        None,
    )
    assert reply(document("responses-complete.json")) == (
        "responses",
        ("assistant", TEXT, [CALL]),
        "completed",
        None,
    )
    assert reply(document("anthropic-complete.json")) == (
        "anthropic_messages",
        ("assistant", TEXT, [CALL]),
        "tool_use",
        None,
    )

    cut = {
        **document("responses-complete.json"),
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
    }
    assert reply(cut)[2:] == ("incomplete", "max_output_tokens")

    chat = document("chat-complete.json")
    chat["choices"][0]["finish_reason"] = None
    assert reply(chat)[2:] == (None, None)


def test_a_stop_word_outside_the_contract_s_grammar_is_refused_by_kind() -> None:
    """A finish_reason, status or reason outside StopWord's grammar, a path or a word past the bound, is refused naming the document and the kind, never the value, where a word at the bound passes.

    The Tail would refuse it by position, so the reader refuses it first.
    """

    chat = document("chat-complete.json")
    chat["choices"][0]["finish_reason"] = PLANTED
    with pytest.raises(
        RowShapeError,
        match=r"^example: body's stop reason is outside the stop word form$",
    ) as refused:
        reply(chat)
    assert "planted" not in str(refused.value)

    responses = document("responses-complete.json")
    responses["incomplete_details"] = {"reason": "a" * 65}
    with pytest.raises(
        RowShapeError,
        match=r"^example: body's incomplete reason is outside the stop word form$",
    ):
        reply(responses)

    responses["incomplete_details"] = {"reason": "a" * 64}
    assert reply(responses)[3] == "a" * 64


def test_a_request_reads_through_its_dialect_s_reader() -> None:
    """A chat body's messages read through the chat reader, its developer message the system turn.

    A Responses body's instructions open as the system turn and its input reads as items through the
    Responses reader's input_turns, a reasoning item nothing and an item of another type the one
    problem, or as one user turn for the text shorthand, a null instructions as nothing; a Messages
    body reads through its reader, the system prompt first.
    """

    assert request({"model": "m", "messages": [DEVELOPER, USER]}) == (
        "chat_completions",
        [("system", "cfg", []), ("user", "fix it", [])],
        (),
    )
    assert request(
        {
            "model": "m",
            "instructions": "be brief",
            "input": [
                DEVELOPER,
                USER,
                {
                    "type": "reasoning",
                    "id": "rs-1",
                    "summary": [],
                    "encrypted_content": PLANTED,
                },
                {"type": "function_call_output", "call_id": "call-1", "output": "a b"},
                {
                    "type": "computer_call",
                    "id": "cu-1",
                    "call_id": "call-2",
                    "action": {"type": "screenshot"},
                    "pending_safety_checks": [],
                    "status": "completed",
                },
            ],
        }
    ) == (
        "responses",
        [
            ("system", "be brief", []),
            ("system", "cfg", []),
            ("user", "fix it", []),
            ("tool", "a b", []),
        ],
        ("input item of a type not read",),
    )
    assert request({"model": "m", "instructions": None, "input": "fix it"}) == (
        "responses",
        [("user", "fix it", [])],
        (),
    )

    body = json.loads((DATA / "anthropic-messages" / "body.json").read_text("utf-8"))
    dialect, turns, problems = request(body)
    assert dialect == "anthropic_messages"
    assert problems == ()
    assert turns[:2] == [
        ("system", "Answer in one line.", []),
        ("user", "List /example/path.", []),
    ]


def test_a_chat_body_carrying_max_tokens_reads_as_chat_by_its_own_markers() -> None:
    """A chat body still carrying max_tokens, the key the Messages API requires, reads under the chat reader by any marker of its own, its tool calls and refusal read.

    The markers: a tool message, a tool_calls key, an assistant's refusal part, a developer role, a
    function tool or a chat-only request key.

    Before the markers such a body read under the Messages reader and was refused by its system
    role at message 0, the largest refusal class of the first research survey.
    """

    call = {
        "id": "call-1",
        "type": "function",
        "function": {"name": "bash", "arguments": "{}"},
    }
    messages = [
        {"role": "system", "content": "cfg"},
        USER,
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "content": "a b", "tool_call_id": "call-1"},
    ]

    assert request({"model": "m", "max_tokens": 8, "messages": messages}) == (
        "chat_completions",
        [
            ("system", "cfg", []),
            ("user", "fix it", []),
            ("assistant", "", [("bash", {})]),
            ("tool", "a b", []),
        ],
        (),
    )
    refusing = {
        "role": "assistant",
        "content": [{"type": "refusal", "refusal": "Unable."}],
    }
    assert request({"model": "m", "max_tokens": 8, "messages": [USER, refusing]}) == (
        "chat_completions",
        [("user", "fix it", []), ("assistant", "Unable.", [])],
        (),
    )
    for body in (
        {"model": "m", "max_tokens": 8, "messages": [DEVELOPER, USER]},
        {
            "model": "m",
            "max_tokens": 8,
            "stream_options": {"include_usage": True},
            "messages": [USER],
        },
        {
            "model": "m",
            "max_tokens": 8,
            "tools": [
                {"type": "function", "function": {"name": "bash", "parameters": {}}}
            ],
            "messages": [USER],
        },
    ):
        assert request(body)[0] == "chat_completions"


def test_a_body_of_the_shared_shape_reads_the_same_under_both_readers_with_its_form_undeclared() -> (
    None
):
    """A body of messages and max_tokens with no marker of either API reads through the Messages reader with its form undeclared.

    System, user and assistant texts and text parts give the turns the chat reader gives the same
    body, no problem, and no dialect's name; a null assistant content, the chat API's own, is a
    chat marker, so the one message shape the two readers turn apart leaves the residue and reads
    as chat. The form is the adapter's counted fact beside its harness word, never a guess at a
    dialect, and the word is outside the Dialect type; the negative control is the same body with
    one marker of each API.
    """

    body = {
        "model": "m",
        "max_tokens": 8,
        "messages": [
            {"role": "system", "content": "cfg"},
            USER,
            {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
        ],
    }

    form, turns, problems = request(body)

    assert (form, problems) == ("undeclared", ())
    assert turns == [
        ("system", "cfg", []),
        ("user", "fix it", []),
        ("assistant", "done", []),
    ]
    assert turns == request({"model": "m", "messages": body["messages"]})[1]
    assert turns == [
        plain(turn) for turn in anthropic_messages.turns_in(body, "body", "example")
    ]
    assert provider_bodies.UNDECLARED not in typing.get_args(
        provider_bodies.Dialect.__value__
    )
    assert request({**body, "system": "top"})[0] == "anthropic_messages"
    assert request({**body, "seed": 1})[0] == "chat_completions"
    nulled = {
        **body,
        "messages": [*body["messages"], {"role": "assistant", "content": None}],
    }
    assert request(nulled) == ("chat_completions", [*turns, ("assistant", "", [])], ())


@pytest.mark.parametrize(
    "body",
    [
        marked(
            system=PLANTED,
            messages=[
                USER,
                {"role": "tool", "content": "a b", "tool_call_id": "call-1"},
            ],
        ),
        marked(system=PLANTED, seed=7),
        marked(
            system=PLANTED, tools=[{"type": "function", "function": {"name": "bash"}}]
        ),
        marked(
            stop_sequences=[PLANTED],
            messages=[USER, {"role": "assistant", "content": None, "tool_calls": []}],
        ),
        marked(
            thinking={"type": "enabled"},
            messages=[USER, {"role": "developer", "content": "x"}],
        ),
    ],
    ids=[
        "a system field and a tool message",
        "a system field and a seed",
        "a system field and a function tool",
        "stop sequences and a tool_calls key",
        "thinking and a developer role",
    ],
)
def test_a_body_carrying_markers_of_both_apis_is_refused_by_position_whichever_markers_they_are(
    body: dict[str, object],
) -> None:
    """A body with a Messages marker and a chat marker at once, a shape neither API accepts, is refused by the body's position as a body of two dialects.

    Whichever marker each is, a request key, a tool or a message's key or role; the planted values
    in no line.
    """

    with pytest.raises(
        RowShapeError, match=r"^example: body is a body of two dialects$"
    ) as refused:
        request(body)

    assert "planted" not in str(refused.value)


@pytest.mark.parametrize(
    ("read", "line"),
    [
        (
            lambda: request({"messages": PLANTED}),
            "example: body messages is str, not list",
        ),
        (
            lambda: request({"instructions": 5, "input": []}),
            "example: body instructions is int, not str",
        ),
        (lambda: request({"input": 5}), "example: body input is int, not list"),
        (lambda: reply({"object": "chat.completion"}), "example: body has no choices"),
        (
            lambda: reply({"object": "chat.completion", "choices": []}),
            "example: body has no choice 0",
        ),
        (
            lambda: reply({"object": "chat.completion", "choices": [PLANTED]}),
            "example: body choice 0 is str, not dict",
        ),
        (
            lambda: reply({"object": "chat.completion", "choices": [{"message": {}}]}),
            "example: body choice 0 has no finish_reason",
        ),
        (
            lambda: reply(
                {"object": "chat.completion", "choices": [{"finish_reason": "stop"}]}
            ),
            "example: body choice 0 has no message",
        ),
        (
            lambda: reply({"object": "response", "output": []}),
            "example: body has no status",
        ),
        (
            lambda: reply({"object": "response", "output": [], "status": None}),
            "example: body's status is NoneType, not str",
        ),
        (
            lambda: reply({"object": "response", "output": [], "status": "completed"}),
            "example: body has no incomplete_details",
        ),
        (
            lambda: reply(
                {
                    "object": "response",
                    "output": [],
                    "status": "incomplete",
                    "incomplete_details": PLANTED,
                }
            ),
            "example: body's incomplete_details is str, not dict",
        ),
        (
            lambda: reply(
                {
                    "object": "response",
                    "output": [],
                    "status": "incomplete",
                    "incomplete_details": {},
                }
            ),
            "example: body's incomplete_details has no reason",
        ),
    ],
    ids=[
        "chat messages that are no list",
        "instructions that are no text",
        "an input of another kind",
        "a completion without choices",
        "a completion with no choice",
        "a choice that is no mapping",
        "a choice without finish_reason",
        "a choice without message",
        "a response without status",
        "a null status",
        "a response without incomplete_details",
        "incomplete_details that are no mapping",
        "incomplete_details without reason",
    ],
)
def test_a_field_the_dialect_always_writes_is_refused_by_place_when_absent_and_by_kind_otherwise(
    read: Callable[[], object], line: str
) -> None:
    """Each field a request or a document always carries, absent, is refused by the body's place and the field's name, never read as an empty turn or an open reply; of another kind, by the kind; the planted value in no line."""

    with pytest.raises(RowShapeError, match=f"^{re.escape(line)}$") as refused:
        read()

    assert "planted" not in str(refused.value)


def test_a_document_short_of_its_terminal_event_reads_the_streaming_call_as_cut_where_the_plain_reader_keeps_it_unparsed() -> (
    None
):
    """A chat completion whose last call still streams its arguments reads by the cut reader with the fragment as the call's arguments, a plain text under CALL_CUT, the word that says why.

    The plain reader keeps the same fragment marked for the shared check, which records the
    arguments word in place of it. A document with its calls settled reads the same both ways
    with no problem; one whose message omits its content field for the streaming call marks the
    omission for the check on the cut path as on every other.
    """

    cut = document("chat-complete.json")
    cut["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = (
        '{"command": '
    )
    cut["choices"][0]["finish_reason"] = None
    fragment = (
        "assistant",
        "The file is at /example/path.",
        [("bash", '{"command": ')],
    )

    assert reply(cut)[1] == fragment
    whole_read = provider_bodies.reply_of(cut, "body", "example")
    assert turns_of([whole_read.turn], "coding", "example").problems == (
        ARGUMENTS_MALFORMED,
    )

    read, problems = provider_bodies.cut_reply_of(cut, "body", "example")
    assert (read.dialect, plain(read.turn), read.stop_reason) == (
        "chat_completions",
        fragment,
        None,
    )
    assert problems == ("call with arguments cut short",)
    assert turns_of([read.turn], "coding", "example").problems == ()

    omitted = document("chat-complete.json")
    del omitted["choices"][0]["message"]["content"]
    omitted["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{"
    omitted["choices"][0]["finish_reason"] = None
    read, problems = provider_bodies.cut_reply_of(omitted, "body", "example")
    assert (plain(read.turn), problems) == (
        ("assistant", "", [("bash", "{")]),
        ("call with arguments cut short",),
    )
    assert type(read.turn[2][0][1]) is str
    assert turns_of([read.turn], "coding", "example").problems == (
        MESSAGE_WITHOUT_CONTENT,
    )

    whole = document("chat-complete.json")
    read, problems = provider_bodies.cut_reply_of(whole, "body", "example")
    assert (plain(read.turn), problems) == (reply(whole)[1], ())


def test_a_chat_request_s_messages_are_held_to_the_sdk_s_message_params_per_role() -> (
    None
):
    """A chat request's message is admitted exactly as the SDK's param for its role admits it.

    A user message without content and a tool message without its call id are refused by position
    and kind, where the assistant's call message without content reads marked for the shared
    check, which records its problem; the request's own problems are none.

    A call whose name is no text sits in a field pydantic validates lazily, and is refused the
    same way: the seam runs the validation to its end.
    """

    call = {
        "id": "call-1",
        "type": "function",
        "function": {"name": "bash", "arguments": "{}"},
    }

    lazy = {
        "id": "call-2",
        "type": "function",
        "function": {"name": 5, "arguments": "{}"},
    }
    for message in (
        {"role": "user", "tool_calls": [call]},
        {"role": "tool", "content": "a b"},
        {"role": "developer"},
        {"role": "assistant", "tool_calls": [lazy]},
    ):
        with pytest.raises(
            RowShapeError,
            match=r"^example: body message 1 is outside the chat completions message's shape$",
        ):
            request({"model": "m", "messages": [USER, message]})

    read = provider_bodies.request_turns(
        {"model": "m", "messages": [USER, {"role": "assistant", "tool_calls": [call]}]},
        "body",
        "example",
    )
    assert ([plain(turn) for turn in read.turns], read.problems) == (
        [("user", "fix it", []), ("assistant", "", [("bash", {})])],
        (),
    )
    assert turns_of(read.turns, "coding", "example").problems == (
        MESSAGE_WITHOUT_CONTENT,
    )


# The annotation wrappers a param's discriminator sits under in the SDK's TypedDicts.
WRAPPERS = {
    typing.Annotated,
    typing.Required,
    typing.NotRequired,
    typing_extensions.Required,
    typing_extensions.NotRequired,
}


def literals(annotation: object) -> set[str]:
    """The string literals an annotation admits, through Required, Annotated and Optional wrappers."""

    origin = typing.get_origin(annotation)
    if origin in WRAPPERS:
        return literals(typing.get_args(annotation)[0])

    if origin is typing.Literal:
        return set(typing.get_args(annotation))

    if origin in (typing.Union, types.UnionType):
        return set().union(
            *(
                literals(arg)
                for arg in typing.get_args(annotation)
                if arg is not type(None)
            )
        )

    return set()


def kinds_of(union: object, key: str) -> set[str]:
    """Every value the key's literal takes across the SDK union's members."""

    return set().union(
        *(
            literals(typing.get_type_hints(member, include_extras=True)[key])
            for member in typing.get_args(union)
        )
    )


def test_the_readers_place_every_member_of_the_sdk_s_unions_and_no_other() -> None:
    """The readers dispatch on the member the SDK's union names, so their tables must cover the union exactly: the Responses input items by type, read or counted, disjoint; the chat message roles; the chat tool call kinds.

    A member the SDK adds tomorrow turns this red until it is placed, the negative control a planted
    kind.
    """

    inputs = kinds_of(ResponseInputItemParam, "type")
    assert openai_responses.READ_INPUT | openai_responses.UNREAD_INPUT_KINDS == inputs
    assert openai_responses.READ_INPUT & openai_responses.UNREAD_INPUT_KINDS == set()
    assert set(openai_messages.READ_ROLES) == kinds_of(
        ChatCompletionMessageParam, "role"
    )
    assert {openai_messages.FUNCTION, openai_messages.CUSTOM} == kinds_of(
        ChatCompletionMessageToolCallUnionParam, "type"
    )
    assert openai_responses.READ_INPUT | openai_responses.UNREAD_INPUT_KINDS != (
        inputs | {"planted_tomorrow"}
    )


def keys_of(params: object) -> set[str]:
    """The keys a params TypedDict declares."""

    return set(typing.get_type_hints(params))


def part_kinds(annotation: object) -> set[str]:
    """The type words of the content parts an annotation admits, through its wrappers, unions and iterables down to each part's TypedDict."""

    if typing_extensions.is_typeddict(annotation):
        return literals(typing.get_type_hints(annotation, include_extras=True)["type"])

    return set().union(*(part_kinds(arg) for arg in typing.get_args(annotation)))


def content_kinds(union: object) -> set[str]:
    """The part or block type words every member of a message union admits in its content."""

    return set().union(
        *(
            part_kinds(typing.get_type_hints(member, include_extras=True)["content"])
            for member in typing.get_args(union)
        )
    )


def test_the_router_s_marker_tables_are_the_two_sdks_own_differences() -> None:
    """Each marker table is exactly what one SDK's params define and the other's do not.

    The request keys of each API beyond the shared ones, temperature and top_p left out of the chat
    table as the Messages API's earlier top-level fields; the chat message keys beyond role and
    content; the chat roles beyond the Messages API's three; the part and block kinds beyond the
    shared text part, read off every role's content annotation, the assistant's refusal part among
    the chat kinds where the user content union alone lacks it; and each API's tool key. A key or
    a kind one SDK adds tomorrow turns this red until it is placed, the negative control a planted
    key.
    """

    anthropic_keys = keys_of(MessageCreateParamsBase)
    chat_keys = keys_of(CompletionCreateParamsBase)
    assert anthropic_keys - chat_keys == provider_bodies.ANTHROPIC_KEYS
    assert (
        chat_keys - anthropic_keys - {"temperature", "top_p"}
        == provider_bodies.CHAT_KEYS
    )
    assert {"temperature", "top_p"} <= chat_keys - anthropic_keys
    assert anthropic_keys - chat_keys != provider_bodies.ANTHROPIC_KEYS | {
        "planted_tomorrow"
    }

    message_keys = set().union(
        *(keys_of(member) for member in typing.get_args(ChatCompletionMessageParam))
    )
    assert message_keys - {"role", "content"} == provider_bodies.CHAT_MESSAGE_KEYS
    assert set().union(
        *(keys_of(member) for member in typing.get_args(MessageParam))
    ) == {"role", "content"}
    assert kinds_of(MessageParam, "role") == {"user", "assistant", "system"}
    assert (
        kinds_of(ChatCompletionMessageParam, "role") - kinds_of(MessageParam, "role")
        == provider_bodies.CHAT_ROLES
    )

    parts = content_kinds(ChatCompletionMessageParam)
    blocks = content_kinds(MessageParam)
    assert (parts & blocks, parts - blocks, blocks - parts) == (
        {"text"},
        provider_bodies.CHAT_PART_TYPES,
        provider_bodies.ANTHROPIC_BLOCK_TYPES,
    )
    assert blocks == kinds_of(ContentBlockParam, "type")
    assert parts - kinds_of(ChatCompletionContentPartParam, "type") == {"refusal"}

    function_tool = keys_of(ChatCompletionFunctionToolParam)
    tool = keys_of(ToolParam)
    assert provider_bodies.CHAT_TOOL_KEY in function_tool - tool
    assert provider_bodies.ANTHROPIC_TOOL_KEY in tool - function_tool


def test_a_custom_tool_call_reads_through_the_request_path_as_a_call_with_its_input_text() -> (
    None
):
    """The SDK's custom tool call member, admitted by the chat message params, reads as a call with its name and its input text as the model wrote it, the house Arguments admitting a text; the legacy function_call field reads as one call more."""

    custom = {
        "id": "call-3",
        "type": "custom",
        "custom": {"name": "edit", "input": "a+b"},
    }
    legacy = {
        "role": "assistant",
        "content": None,
        "function_call": {"name": "bash", "arguments": "{}"},
    }

    read = provider_bodies.request_turns(
        {
            "model": "m",
            "messages": [USER, {"role": "assistant", "tool_calls": [custom]}, legacy],
        },
        "body",
        "example",
    )
    assert (read.form, [plain(turn) for turn in read.turns], read.problems) == (
        "chat_completions",
        [
            ("user", "fix it", []),
            ("assistant", "", [("edit", "a+b")]),
            ("assistant", "", [("bash", {})]),
        ],
        (),
    )
    assert turns_of(read.turns, "coding", "example").problems == (
        MESSAGE_WITHOUT_CONTENT,
    )


@pytest.mark.parametrize("kind", [[], {}], ids=["a list", "a mapping"])
def test_a_plain_reply_s_part_type_of_another_kind_is_refused_by_place_never_hashed(
    kind: object,
) -> None:
    """A chat completion document whose message content carries a part with a type that is no text is refused by the part's place and kind on the plain reply path, as on the stored path.

    The type is held to text before any lookup, so a stored value of another kind reaches no
    traceback.
    """

    document = {
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": [{"type": kind, "text": "x"}],
                },
                "finish_reason": "stop",
            }
        ],
    }

    with pytest.raises(
        RowShapeError,
        match=r"^example: body choice 0 message's content's part type is (list|dict), not str$",
    ):
        reply(document)

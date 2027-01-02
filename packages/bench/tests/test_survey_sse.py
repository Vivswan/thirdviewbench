"""The streamed replies of the three dialects assembled through the provider SDKs' own accumulators and read as the plain documents.

Each complete stream gives the turn and the stop word its plain document gives, a cut stream what
accumulated under the partial document's own words, a failed stream its error's kind and never its
message, and every refusal by the event's position and kind.

What would drift silently: a stream's words would be assembled by a rule of this tree's instead of
the SDK's, a [DONE] or a message_stop never read would pass as complete, an error's message would
reach a line, an event the SDK does not define would pass as nothing, a Messages stream opening
with its keepalive or a Responses stream failing before it was created would be refused whole, a
gateway's empty-string finish_reason would refuse every chunk of its streams, and a client would be
built to read a stored body.
"""

import json
import re
import warnings
from collections.abc import Callable
from pathlib import Path

import anthropic
import pydantic
import pytest

from thirdviewbench.data.survey.sources.formats import provider_bodies, sse
from thirdviewbench.data.survey.sources.records import RowShapeError
from thirdviewbench.workers import PACKAGE

DATA = Path(__file__).parent / "data" / "survey" / "formats" / "sse"
SOURCE = PACKAGE / "src" / "thirdviewbench"

# A path a stream plants where a value, a kind or a message belongs: no refusal and no reply below carries it.
PLANTED = "/example/planted-text"

# The think block's words in the Messages stream, which reach no turn.
HIDDEN = "hidden reasoning about /example/path"

# The reply the Responses and Messages streams carry whole, and the words every cut stream stops inside.
TEXT = "Listing /example/path now."
CALL = ("bash", {"command": "ls -a"})

# The provider client classes, each a constructor reading a key from the environment: one module under src calls one, the provider client's home, so every other module reads stored bodies alone and the SDKs' accumulators are the pure functions used.
CLIENT_HOME = "client.py"
CLIENTS = re.compile(
    r"\b(?:Async)?(?:OpenAI|AzureOpenAI|Anthropic|AnthropicBedrock|AnthropicVertex|AnthropicFoundry)\("
)


def stream(name: str) -> str:
    """A hand-written stream under the data folder."""

    return (DATA / f"{name}.sse").read_text("utf-8")


def document(name: str) -> dict[str, object]:
    """A hand-written plain document under the data folder."""

    return json.loads((DATA / f"{name}.json").read_text("utf-8"))


def plain(turn: tuple[object, ...]) -> tuple[object, ...]:
    """A turn as a plain tuple: its calls as name-and-arguments pairs in a list, its kind kept when the reader told one."""

    role, text, calls, *told = turn

    return (role, text, [tuple(item) for item in calls], *told)


def read(text: str) -> tuple[object, ...]:
    """The stream's reply flattened: dialect, turn, stop reason, incomplete reason, ending, failure, problems."""

    reply = sse.reply_of(text, "body", "example")

    return (
        reply.reply.dialect,
        plain(reply.reply.turn),
        reply.reply.stop_reason,
        reply.reply.incomplete_reason,
        reply.ending,
        reply.failure,
        reply.problems,
    )


def events(name: str) -> list[str]:
    """A hand-written stream's events, each with its event and data lines, split at the blank lines, the trailing empty piece dropped."""

    return stream(name).split("\n\n")[:-1]


def joined(parts: list[str]) -> str:
    """Events joined back into a stream, the final blank line restored."""

    return "\n\n".join(parts) + "\n\n"


def refused(read_one: Callable[[], object], line: str) -> None:
    """The call refuses with the one line, the house's RowShapeError, and the planted path's words stand in no part of it."""

    with pytest.raises(RowShapeError, match=f"^{re.escape(line)}$") as caught:
        read_one()

    assert "planted" not in str(caught.value)


@pytest.mark.parametrize("dialect", ["chat", "responses", "anthropic"])
def test_a_complete_stream_assembles_into_the_turn_and_stop_word_its_plain_document_gives(
    dialect: str,
) -> None:
    """The control of the mechanism.

    The stream assembled through the SDK's accumulator and read as a document gives the dialect, the
    turn and the stop form the hand-written plain document of the same reply gives, and ends
    complete with no failure; the Messages stream's think block reaches no turn.
    """

    expected = provider_bodies.reply_of(
        document(f"{dialect}-complete"), "body", "example"
    )

    assert read(stream(f"{dialect}-complete")) == (
        expected.dialect,
        plain(expected.turn),
        expected.stop_reason,
        expected.incomplete_reason,
        "complete",
        None,
        (),
    )
    assert expected.turn[1] == TEXT or dialect == "chat"
    assert dialect != "anthropic" or HIDDEN in stream("anthropic-complete")
    assert HIDDEN not in str(expected.turn)


def test_a_cut_stream_is_what_accumulated_under_the_partial_document_s_own_words() -> (
    None
):
    """A stream ending before its terminal event is cut, the stop word what the partial document carries: the chat completion's null finish_reason, with its final event dropped for want of its blank line, as the standard says.

    The Responses object's in_progress status, with the message item done and the call in flight
    left out, the state keeping the partial snapshot private; the Messages document's null
    stop_reason.
    """

    assert read(stream("chat-cut")) == (
        "chat_completions",
        ("assistant", "The file ", []),
        None,
        None,
        "cut",
        None,
        (),
    )
    assert "is at /example/path." in stream("chat-cut")

    assert read(stream("responses-cut")) == (
        "responses",
        ("assistant", TEXT, []),
        "in_progress",
        None,
        "cut",
        None,
        (),
    )
    assert '"name":"bash"' in stream("responses-cut")

    assert read(stream("anthropic-cut")) == (
        "anthropic_messages",
        ("assistant", "Listing ", []),
        None,
        None,
        "cut",
        None,
        (),
    )


@pytest.mark.parametrize(
    ("dialect", "stop", "failure"),
    [
        ("chat", None, "server_error"),
        ("responses", "failed", "server_error"),
        ("anthropic", None, "overloaded_error"),
    ],
)
def test_a_failed_stream_counts_its_error_s_kind_and_carries_its_message_in_no_field(
    dialect: str, stop: str | None, failure: str
) -> None:
    """A chat data carrying an error, a response.failed event and a Messages error event fail the stream: the reply is what accumulated, the stop word the document's, and the failure the error's own kind word.

    The error's message, which carries the planted path, stands in no field of the reply.
    """

    text = stream(f"{dialect}-failed")
    reply = read(text)

    assert PLANTED in text
    assert reply[1] == (
        "assistant",
        "Listing " if dialect != "chat" else "The file ",
        [],
    )
    assert reply[2:] == (stop, None, "failed", failure, ())
    assert "planted" not in repr(reply)


def test_an_error_without_its_kind_word_counts_as_the_event_s_own_kind() -> None:
    """An error object naming no type or code counts under the event's own kind, error, and a failed response without an error object under its status, failed: a counted word either way, never a refusal of the whole stream for a word the API left out."""

    chat = stream("chat-failed").replace(',"type":"server_error"', "")
    assert read(chat)[4:6] == ("failed", "error")

    responses = stream("responses-complete").split("\n\n")[:2]
    error = json.dumps(
        {
            "type": "error",
            "code": None,
            "message": PLANTED,
            "param": None,
            "sequence_number": 2,
        }
    )
    assert read("\n\n".join([*responses, f"event: error\ndata: {error}", ""]))[4:6] == (
        "failed",
        "error",
    )

    failed = stream("responses-failed")
    without = re.sub(
        r'"error":\{"code":"server_error","message":"[^"]*"\}', '"error":null', failed
    )
    assert without != failed
    assert read(without)[4:6] == ("failed", "failed")


@pytest.mark.parametrize(
    ("text", "line"),
    [
        (
            f"event: {PLANTED}\ndata: {{}}\n\n",
            "example: body opens with an event outside the three dialects",
        ),
        (
            "data: [DONE]\n\n",
            "example: body opens with an event outside the three dialects",
        ),
        (
            f'data: {{"object": "{PLANTED}"}}\n\n',
            "example: body opens with an event outside the three dialects",
        ),
        (
            f'event: error\ndata: {{"type": "error", "error": {{"type": "{PLANTED}"}}}}\n\n',
            "example: body opens with an event outside the three dialects",
        ),
        ("", "example: body holds no event"),
        (": a comment alone\n\n", "example: body holds no event"),
        (f"data: {PLANTED}\n", "example: body holds no event"),
    ],
    ids=[
        "a fourth dialect's event name",
        "the sentinel alone",
        "an unnamed event of another object",
        "an error before any opening",
        "an empty body",
        "a comment alone",
        "one event without its blank line",
    ],
)
def test_a_stream_opening_outside_the_three_dialects_is_refused_by_kind(
    text: str, line: str
) -> None:
    """The first event tells the dialect under a closed rule: an opening outside it, a fourth dialect tomorrow among them, is refused by kind, its name and data in no line; a body with no dispatched event holds no stream."""

    refused(lambda: sse.reply_of(text, "body", "example"), line)


def test_a_stream_s_dialect_is_told_by_its_opening_event_past_leading_pings_and_lines_outside_the_standard() -> (
    None
):
    """A Messages stream opening with one or two ping events, its keepalive, reads as without them; pings alone are a Messages stream ending before its opening event, refused by that kind.

    Lines before the first event that are no field of the standard, a status line and a header a
    capture kept, or a bare word, the decoder passes over by the standard's own rules, so a
    Responses or a chat stream behind them reads as without them; an error event first stays
    outside the three, as before. The opening event keeps its position: an unnamed event past two
    pings whose data is no JSON is refused as event 2.
    """

    ping = 'event: ping\ndata: {"type": "ping"}\n\n'
    anthropic_stream = stream("anthropic-complete")

    assert read(ping + anthropic_stream) == read(anthropic_stream)
    assert read(ping + ping + anthropic_stream) == read(anthropic_stream)
    refused(
        lambda: sse.reply_of(ping + ping, "body", "example"),
        "example: body ends before its opening event",
    )
    refused(
        lambda: sse.reply_of(f"{ping}{ping}data: {{{PLANTED}\n\n", "body", "example"),
        "example: body event 2: malformed JSON",
    )

    for name, lines in (
        ("responses-complete", "HTTP/1.1 200 OK\ncontent-type: text/event-stream\n\n"),
        ("responses-complete", "foo\n"),
        ("chat-complete", "HTTP/1.1 200 OK\n"),
    ):
        assert read(lines + stream(name)) == read(stream(name))
    refused(
        lambda: sse.reply_of(
            f'event: error\ndata: {{"type": "error", "error": {{"type": "{PLANTED}"}}}}\n\n',
            "body",
            "example",
        ),
        "example: body opens with an event outside the three dialects",
    )


def test_a_responses_terminal_event_before_any_lifecycle_event_ends_the_stream_with_the_response_it_carries() -> (
    None
):
    """A Responses stream whose first event is response.failed, a response that failed before it was created, is failed with its error's kind and the reply the event's response carries.

    A response.completed event alone reads as the whole stream does, the response whole in it.

    The SDK's state refuses either as out of order, which a stream opening past response.created
    still is, as the order pins hold.
    """

    failed = events("responses-failed")[-1]
    assert failed.startswith("event: response.failed\n")
    reply = read(joined([failed]))
    assert reply[0] == "responses"
    assert reply[2:] == ("failed", None, "failed", "server_error", ())
    assert PLANTED in failed
    assert "planted" not in repr(reply)

    completed = events("responses-complete")[-1]
    assert completed.startswith("event: response.completed\n")
    assert read(joined([completed])) == read(stream("responses-complete"))


def gateway_chunk(delta: dict[str, object], finish: object) -> str:
    """A chat chunk as one gateway writes it: the choices first, usage beside the documented keys, the choice exactly delta, finish_reason and index."""

    return "data: " + json.dumps(
        {
            "choices": [{"delta": delta, "finish_reason": finish, "index": 0}],
            "created": 1767225600,
            "id": "chatcmpl-example-3",
            "model": "example/model-a",
            "object": "chat.completion.chunk",
            "usage": None,
        }
    )


def test_a_gateway_s_empty_finish_reason_reads_as_the_documented_null_at_the_chunk_boundary() -> (
    None
):
    """A gateway writes finish_reason as the empty string on every chunk before the terminal one, where the documented stream carries null; the reader reads it as that null at the chunk boundary, nowhere else.

    The 85-shape stream, a first chunk of role and content under the empty string through to a
    terminal stop, reads complete with its words and the stop word; the 2-shape, one chunk of role
    and a whole tool call under tool_calls at event 0, reads complete with the call; the terminal
    word stands and a stream cut among empty-string chunks carries none. The red control: the raw
    first chunk is outside the SDK's model, and a finish word outside the literal is still refused.
    """

    opening = gateway_chunk({"role": "assistant", "content": ""}, "")
    words = [
        gateway_chunk({"content": piece}, "") for piece in ("The file ", "is here.")
    ]
    terminal = gateway_chunk({}, "stop")
    done = "data: [DONE]"

    assert read(joined([opening, *words, terminal, done])) == (
        "chat_completions",
        ("assistant", "The file is here.", []),
        "stop",
        None,
        "complete",
        None,
        (),
    )
    assert read(joined([opening, *words]))[2:] == (None, None, "cut", None, ())

    call = {
        "index": 0,
        "id": "call_example_4",
        "type": "function",
        "function": {"name": "bash", "arguments": '{"command": "ls -a"}'},
    }
    assert read(
        joined(
            [
                gateway_chunk(
                    {"role": "assistant", "tool_calls": [call]}, "tool_calls"
                ),
                done,
            ]
        )
    ) == (
        "chat_completions",
        ("assistant", "", [CALL]),
        "tool_calls",
        None,
        "complete",
        None,
        (),
    )

    with pytest.raises(pydantic.ValidationError):
        sse.CHAT_CHUNK.validate_python(json.loads(opening.removeprefix("data: ")))
    refused(
        lambda: sse.reply_of(
            joined(
                [gateway_chunk({"role": "assistant", "content": ""}, PLANTED), done]
            ),
            "body",
            "example",
        ),
        "example: body event 0 is outside the chat completions stream's shape",
    )


def test_an_event_outside_the_sdk_s_model_is_refused_by_position_and_kind_and_a_new_field_rides_through() -> (
    None
):
    """Each event is held to the SDK's own event model.

    A value outside it or an event type the SDK does not define is refused by the event's position
    and the dialect's kind, never by its text, so a new event tomorrow is refused by construction
    until the SDK knows it; a field added to a known event rides through, the reply unchanged and
    the field's value in no part of it.
    """

    chat = stream("chat-complete")
    refused(
        lambda: sse.reply_of(
            chat.replace(
                '"finish_reason":"tool_calls"', f'"finish_reason":"{PLANTED}"'
            ),
            "body",
            "example",
        ),
        "example: body event 6 is outside the chat completions stream's shape",
    )

    responses = stream("responses-complete").split("\n\n")
    made_up = json.dumps(
        {"type": "response.made_up", "sequence_number": 1, "item": PLANTED}
    )
    refused(
        lambda: sse.reply_of(
            "\n\n".join(
                [
                    responses[0],
                    f"event: response.made_up\ndata: {made_up}",
                    *responses[1:],
                ]
            ),
            "body",
            "example",
        ),
        "example: body event 1 is outside the Responses stream's shape",
    )

    anthropic = stream("anthropic-complete").split("\n\n")
    refused(
        lambda: sse.reply_of(
            "\n\n".join(
                [
                    anthropic[0],
                    f'event: made_up\ndata: {{"type": "made_up", "index": "{PLANTED}"}}',
                    *anthropic[1:],
                ]
            ),
            "body",
            "example",
        ),
        "example: body event 1 is outside the Messages stream's shape",
    )

    grown = (
        chat.replace(
            '"delta":{"content":"The file "}',
            f'"delta":{{"content":"The file "}},"new_field_tomorrow":"{PLANTED}"',
        ),
        stream("responses-complete").replace(
            '"delta":"Listing "', f'"delta":"Listing ","new_field_tomorrow":"{PLANTED}"'
        ),
        stream("anthropic-complete").replace(
            '"index":1,"delta":{"type":"text_delta","text":"Listing "}',
            f'"index":1,"new_field_tomorrow":"{PLANTED}","delta":{{"type":"text_delta","text":"Listing "}}',
        ),
    )
    for dialect, text in zip(("chat", "responses", "anthropic"), grown, strict=True):
        assert PLANTED in text
        assert read(text) == read(stream(f"{dialect}-complete"))
        assert "planted" not in repr(read(text))


@pytest.mark.parametrize(
    ("build", "line"),
    [
        (
            lambda: "\n\n".join(stream("responses-complete").split("\n\n")[1:]),
            "example: body event 0 is outside the stream's order",
        ),
        (
            lambda: stream("anthropic-complete").replace(
                '"index":1,"delta":{"type":"text_delta","text":"Listing "}',
                '"index":5,"delta":{"type":"text_delta","text":"Listing "}',
            ),
            "example: body event 7 is outside the stream's order",
        ),
        (
            lambda: stream("anthropic-complete").replace(
                '"partial_json":"\\"ls -a\\"}"', f'"partial_json":"{PLANTED}"'
            ),
            "example: body event 12 is outside the stream's order",
        ),
        (
            lambda: stream("chat-complete").replace(
                "data: [DONE]", f"data: {{{PLANTED}"
            ),
            "example: body event 8: malformed JSON",
        ),
        (
            lambda: joined(
                [
                    events("chat-complete")[0],
                    events("chat-complete")[3].replace(
                        ',"function":{"name":"bash","arguments":""}', ""
                    ),
                ]
            ),
            "example: body event 1 is outside the stream's order",
        ),
    ],
    ids=[
        "a Responses stream opening past response.created",
        "a block delta before its block",
        "a tool's partial JSON that does not parse",
        "a data that is no JSON",
        "a call's delta before its function",
    ],
)
def test_a_stream_outside_the_accumulator_s_order_is_refused_by_position_and_kind(
    build: Callable[[], str], line: str
) -> None:
    """What the SDK's accumulator raises on a stream outside its order, a call's delta before its function among them, is the house's refusal by the event's position and the kind.

    The SDK's own words, which quote the event, are in no line.
    """

    refused(lambda: sse.reply_of(build(), "body", "example"), line)


def test_a_messages_stream_s_events_pass_fail_and_read_in_the_sdk_s_order() -> None:
    """The complete Messages stream carries a ping event and a comment line, which read past.

    An event with no name passes as the SDK's stream passes it, its words reaching no turn; an
    event named message is read like any, as the SDK reads it, its words reaching the turn; an
    error event with no data fails the stream under the event's own kind, judged before the
    empty-data pass as the SDK judges it.
    """

    complete = stream("anthropic-complete")
    delta = json.dumps(
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": " more"},
        }
    )
    unnamed = complete.replace(
        "event: message_delta\n", f"data: {delta}\n\nevent: message_delta\n"
    )
    named = complete.replace(
        "event: message_delta\n",
        f"event: message\ndata: {delta}\n\nevent: message_delta\n",
    )
    emptied = complete.replace(
        'event: message_stop\ndata: {"type":"message_stop"}', "event: error\ndata:"
    )

    assert "event: ping\n" in complete
    assert ": keepalive comment\n" in complete
    assert complete not in (unnamed, named, emptied)
    assert read(unnamed) == read(complete)
    assert read(named)[1] == ("assistant", TEXT + " more", [CALL])
    assert read(emptied)[4:6] == ("failed", "error")


def test_a_chat_call_still_streaming_its_arguments_when_the_stream_ends_is_carried_as_a_fragment() -> (
    None
):
    """A chat stream cut or failed while a call streams its arguments keeps its ending and failure.

    The call is carried with the fragment as its arguments, unparsed, and the chat reader's problem
    recorded; a call whose arguments completed before the end reads as a settled call with no
    problem.
    """

    chunks = events("chat-complete")
    error = json.dumps({"error": {"message": PLANTED, "type": "server_error"}})
    text = "The file is at /example/path."

    for count, fragment in ((4, ""), (5, '{"command": ')):
        cut = read(joined(chunks[:count]))
        failed = read(joined([*chunks[:count], f"data: {error}"]))
        assert cut == (
            "chat_completions",
            ("assistant", text, [("bash", fragment)]),
            None,
            None,
            "cut",
            None,
            ("call with arguments cut short",),
        )
        assert failed[1:] == (cut[1], None, None, "failed", "server_error", cut[6])

    settled = read(joined(chunks[:6]))
    assert settled[1] == ("assistant", text, [CALL])
    assert settled[4:] == ("cut", None, ())
    assert read(joined([*chunks[:6], f"data: {error}"]))[4:] == (
        "failed",
        "server_error",
        (),
    )


def test_the_sdk_s_serializer_prints_no_stored_value() -> None:
    """A value of another shape inside the accumulated message once made pydantic's serializer warn with the value in its words.

    A tool's input streamed as a JSON string, or a chat delta's annotations as a string: the models
    serialize with warnings off, so the Messages case is the reader's refusal by position and kind
    and the chat case reads, and neither warns. The positive control: the same model serialized
    with the SDK's default warns with the value.
    """

    anthropic_stream = (
        stream("anthropic-complete")
        .replace(
            '"partial_json":"{\\"command\\": "',
            f'"partial_json":{json.dumps(json.dumps(PLANTED))}',
        )
        .replace('"partial_json":"\\"ls -a\\"}"', '"partial_json":""')
    )
    chat_stream = stream("chat-complete").replace(
        '"delta":{"content":"The file "}',
        f'"delta":{{"content":"The file ","annotations":"{PLANTED}"}}',
    )
    assert PLANTED in anthropic_stream
    assert PLANTED in chat_stream

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(
            RowShapeError, match=r"^example: body block 2's input is str, not dict$"
        ):
            sse.reply_of(anthropic_stream, "body", "example")
        assert read(chat_stream) == read(stream("chat-complete"))
    assert [
        str(warning.message) for warning in caught if "planted" in str(warning.message)
    ] == []

    model = anthropic.types.Message.construct(
        content=[{"type": "tool_use", "id": "t", "name": "bash", "input": PLANTED}]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.to_dict()
    assert any("planted" in str(warning.message) for warning in caught)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sse.dumped(model)
    assert caught == []


def test_a_cut_responses_stream_keeps_one_item_per_output_index_as_the_sdk_s_state_does() -> (
    None
):
    """Two response.output_item.done events for one output index on a cut stream leave one item, the later, in the document, as the SDK's state keys its done items, never two."""

    parts = events("responses-cut")
    done = [
        part
        for part in parts
        if "response.output_item.done" in part and '"type":"message"' in part
    ]
    assert len(done) == 1
    again = done[0].replace("Listing /example/path now.", "Listing again.")
    duplicated = joined([*parts[:11], again, *parts[11:]])

    assert read(duplicated)[1] == ("assistant", "Listing again.", [])


def test_no_provider_client_is_built_under_the_tree_but_in_its_one_home() -> None:
    """The SDKs' accumulators are pure functions over parsed events, and no module under src but the provider client's home calls a provider client's constructor, which reads a key from the environment and reaches the network.

    The census over every module's text, with a planted constructor failing it.
    """

    found = [
        str(path.relative_to(SOURCE))
        for path in sorted(SOURCE.rglob("*.py"))
        if CLIENTS.search(path.read_text("utf-8"))
    ]

    assert found == [CLIENT_HOME]
    assert CLIENTS.search('client = AsyncAnthropic(api_key="example")') is not None


def test_a_first_chunk_that_omits_its_content_for_the_call_it_streams_keeps_the_cut_reply() -> (
    None
):
    """A chat stream whose first chunk carries an assistant tool call and no content key, the API's form for a call-only reply, cut or failed while the arguments stream.

    The reply keeps its ending, failure and fragment as the call-turn form, with empty and partial
    arguments alike; the same stream with content null reads the same.

    A first chunk of any other role with a call and no content key is refused by position on cut and
    failed streams alike, as the complete form is: the API lets the assistant alone omit it.
    """

    error = json.dumps({"error": {"message": PLANTED, "type": "server_error"}})

    def chunk(delta: dict[str, object]) -> str:
        return "data: " + json.dumps(
            {
                "id": "chatcmpl-example-2",
                "object": "chat.completion.chunk",
                "created": 1767225600,
                "model": "example/model-a",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        )

    for fragment in ("", '{"command": '):
        call = {
            "index": 0,
            "id": "call_example_2",
            "type": "function",
            "function": {"name": "bash", "arguments": fragment},
        }
        for delta in (
            {"role": "assistant", "tool_calls": [call]},
            {"role": "assistant", "content": None, "tool_calls": [call]},
        ):
            cut = read(joined([chunk(delta)]))
            failed = read(joined([chunk(delta), f"data: {error}"]))
            assert cut[1:] == (
                ("assistant", "", [("bash", fragment)]),
                None,
                None,
                "cut",
                None,
                ("call with arguments cut short",),
            )
            assert failed[1:] == (cut[1], None, None, "failed", "server_error", cut[6])

    for role in ("developer", "user", "tool"):
        call = {
            "index": 0,
            "id": "call_example_3",
            "type": "function",
            "function": {"name": "scan", "arguments": "{"},
        }
        for text in (
            joined([chunk({"role": role, "tool_calls": [call]})]),
            joined([chunk({"role": role, "tool_calls": [call]}), f"data: {error}"]),
        ):
            refused(
                lambda text=text: sse.reply_of(text, "body", "example"),
                "example: body choice 0 message has no content",
            )


def test_an_event_s_name_alone_decides_nothing_past_the_first_and_its_data_type_decides_all() -> (
    None
):
    """Past the first event, an unfamiliar event name over data of a type the SDK defines reads as that data in every dialect, as the SDKs read names no further.

    A data type the SDK does not define under a familiar name is refused by position and kind: the
    two are told apart by construction.
    """

    chat = events("chat-complete")
    named = joined([chat[0], "event: made_up\n" + chat[1], *chat[2:]])
    assert read(named) == read(stream("chat-complete"))
    refused(
        lambda: sse.reply_of(
            joined(
                [
                    chat[0],
                    chat[1].replace(
                        '"object":"chat.completion.chunk"',
                        '"object":"chat.completion.made_up"',
                    ),
                    *chat[2:],
                ]
            ),
            "body",
            "example",
        ),
        "example: body event 1 is outside the chat completions stream's shape",
    )

    responses = events("responses-complete")
    assert read(
        joined(
            [
                *responses[:6],
                responses[6].replace(
                    "event: response.output_text.delta\n", "event: response.made_up\n"
                ),
                *responses[7:],
            ]
        )
    ) == read(stream("responses-complete"))
    refused(
        lambda: sse.reply_of(
            joined(
                [
                    *responses[:6],
                    responses[6].replace(
                        '"type":"response.output_text.delta"',
                        '"type":"response.made_up"',
                    ),
                    *responses[7:],
                ]
            ),
            "body",
            "example",
        ),
        "example: body event 6 is outside the Responses stream's shape",
    )

    anthropic_events = events("anthropic-complete")
    delta = next(
        index
        for index, part in enumerate(anthropic_events)
        if '"text":"Listing "' in part
    )
    assert read(
        joined(
            [
                *anthropic_events[:delta],
                anthropic_events[delta].replace(
                    "event: content_block_delta\n", "event: made_up\n"
                ),
                *anthropic_events[delta + 1 :],
            ]
        )
    ) == read(stream("anthropic-complete"))
    refused(
        lambda: sse.reply_of(
            joined(
                [
                    *anthropic_events[:delta],
                    anthropic_events[delta].replace(
                        '"type":"content_block_delta"', '"type":"made_up"'
                    ),
                    *anthropic_events[delta + 1 :],
                ]
            ),
            "body",
            "example",
        ),
        f"example: body event {delta} is outside the Messages stream's shape",
    )

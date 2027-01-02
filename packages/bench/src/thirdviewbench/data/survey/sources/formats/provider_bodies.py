"""The three provider API dialects as one family, so no adapter branches on a dialect's name.

Which form a body is in, by its markers under a closed rule, the turns a request body reads into
through the dialect's own reader, and the reply a response document gives, its assistant turn and
its stop word in the house's stop form.

A request body's form is read under a closed rule of markers: the Responses API's input names its
dialect; a body of messages is the Messages API's by a marker of that API, a request key of its own,
a tool with an input_schema or a content block of a kind of its own, else the chat API's by a marker
of that API, a request key, a message key, a role or a content part of its own, else, lacking
max_tokens, which the Messages API requires, the chat API's. A body of messages and max_tokens with
no marker of either API reads under the Messages reader, which the chat reader equals on such a
body, and its form is undeclared: a counted fact, `form undeclared` in the adapter's facts beside
the source's harness word, never a guess at a dialect and never a refusal. A body with neither
input nor messages is outside the three, and one carrying markers of both APIs, a shape neither
accepts, is refused by position as a body of two dialects. A response
document's dialect is its own discriminator, the two OpenAI APIs' object and the Messages API's type. The stop form is
the sessions contract's Tail's: a stop word in StopWord's grammar, the dialect's own vocabulary,
finish_reason, status or stop_reason, for the adapter to judge by the stop table of its format,
and the Responses API's incomplete_details.reason beside it; a word outside the grammar is refused
by kind and reaches no record.
"""

import re
from collections.abc import Callable
from typing import Literal, NamedTuple

from openai.types.chat import ChatCompletionMessageParam
from pydantic import TypeAdapter

from thirdviewbench.contracts.sessions import STOP_WORD, STOP_WORD_LENGTH
from thirdviewbench.data.survey.sources.formats import (
    anthropic_messages,
    openai_messages,
    openai_responses,
)
from thirdviewbench.data.survey.sources.formats.openai_messages import (
    admitted_data,
    field_of,
)
from thirdviewbench.data.survey.sources.records import RowShapeError, Turn, typed

# The three dialects, named by their APIs: OpenAI's Chat Completions and Responses, Anthropic's Messages.
type Dialect = Literal["chat_completions", "responses", "anthropic_messages"]

# What a request body reads as: one of the three dialects, or undeclared for a body of messages and max_tokens, the two keys the chat and Messages APIs share, with no marker of either.
# The undeclared form is a counted fact, `form undeclared` in an adapter's facts beside the source's harness word, never a guess at a dialect and never a refusal: such a body reads the same under both readers.
UNDECLARED = "undeclared"
type Form = Dialect | Literal["undeclared"]

# The reader of a body whose form is undeclared: the Messages reader, which the chat reader equals on a body of the shared shape, every message a text or text parts under one of the three roles, and whose refusals name the format, never a dialect.
SHARED: Dialect = "anthropic_messages"

# The markers that tell a body of messages apart, each a key or a shape one API defines and the other does not; the census in tests pins every table against the two SDKs, so a key or a kind added tomorrow is red until it is placed.
# The Messages API's request keys beyond the ones it shares with the chat API.
ANTHROPIC_KEYS = frozenset(
    {
        "cache_control",
        "container",
        "diagnostics",
        "inference_geo",
        "output_config",
        "speed",
        "stop_sequences",
        "system",
        "thinking",
        "user_profile_id",
        "workspace_id",
    }
)
# The chat API's request keys beyond the shared ones, less temperature and top_p: the Messages API's earlier top-level sampling fields, which its stored bodies carry.
CHAT_KEYS = frozenset(
    {
        "audio",
        "frequency_penalty",
        "function_call",
        "functions",
        "logit_bias",
        "logprobs",
        "max_completion_tokens",
        "modalities",
        "moderation",
        "n",
        "parallel_tool_calls",
        "prediction",
        "presence_penalty",
        "prompt_cache_key",
        "prompt_cache_options",
        "prompt_cache_retention",
        "reasoning_effort",
        "response_format",
        "safety_identifier",
        "seed",
        "stop",
        "store",
        "stream_options",
        "top_logprobs",
        "user",
        "verbosity",
        "web_search_options",
    }
)
# The keys a chat message carries beyond role and content, which a Messages message never does, and the chat roles beyond the three the Messages API defines.
# A null content, the chat API's own for an assistant message, is a marker too, the Messages API requiring every content.
CHAT_MESSAGE_KEYS = frozenset(
    {"audio", "function_call", "name", "refusal", "tool_call_id", "tool_calls"}
)
CHAT_ROLES = frozenset({"developer", "function", "tool"})
CONTENT = "content"
# The key a tool carries in each API: the chat API's function tool its function, the Messages API's tool its input_schema.
CHAT_TOOL_KEY = "function"
ANTHROPIC_TOOL_KEY = "input_schema"
# The content part and block types each API defines beyond the text part both share, the chat parts across every role's content, the assistant's refusal part among them.
CHAT_PART_TYPES = frozenset({"file", "image_url", "input_audio", "refusal"})
ANTHROPIC_BLOCK_TYPES = frozenset(
    {
        "bash_code_execution_tool_result",
        "code_execution_tool_result",
        "container_upload",
        "document",
        "image",
        "redacted_thinking",
        "search_result",
        "server_tool_use",
        "text_editor_code_execution_tool_result",
        "thinking",
        "tool_result",
        "tool_search_tool_result",
        "tool_use",
        "web_fetch_tool_result",
        "web_search_tool_result",
    }
)
# The two keys the chat and Messages APIs share: the messages, and max_tokens, which the Messages API requires and the chat API deprecated, so a body of messages without it is the chat API's.
MESSAGES = "messages"
MAX_TOKENS = "max_tokens"

# The discriminator a response document of each dialect carries: the key and its word.
DOCUMENT_KINDS: dict[tuple[str, str], Dialect] = {
    ("object", "chat.completion"): "chat_completions",
    ("object", "response"): "responses",
    ("type", "message"): "anthropic_messages",
}

# The Responses API's two request fields beside its input: the system prompt as a text, and the input's shorthand, one text standing for one user message.
INSTRUCTIONS = "instructions"
INPUT = "input"

# The stop word's grammar, the contract's, compiled once.
WORD_FORM = re.compile(STOP_WORD)

# A chat completions request's message held to the SDK's own union of message params, one per role, so what each role may omit or carry is exactly what the SDK admits: the assistant's content beside its tool calls, a tool message's call id.
CHAT_MESSAGE: TypeAdapter[ChatCompletionMessageParam] = TypeAdapter(
    ChatCompletionMessageParam
)
CHAT_SHAPE = "the chat completions message's shape"


class Request(NamedTuple):
    """A request body read: its form, the dialect it read under or undeclared, its turns in order, and the problems of the kept run, the Responses reader's UNREAD_INPUT among them."""

    form: Form
    turns: list[Turn]
    problems: tuple[str, ...]


class Reply(NamedTuple):
    """A response document read: its dialect, the assistant's turn, and the stop form as the Tail carries it, stop_reason and incomplete_reason."""

    dialect: Dialect
    turn: Turn
    stop_reason: str | None
    incomplete_reason: str | None


class Readers(NamedTuple):
    """One dialect's readers: a request body's turns, a response document's assistant turn, the turn of a document short of its terminal event with its problems, and the document's stop word and incomplete reason."""

    request_turns: Callable[
        [dict[str, object], str, str], tuple[list[Turn], tuple[str, ...]]
    ]
    reply_turn: Callable[[object, str, str], Turn]
    cut_reply_turn: Callable[[object, str, str], tuple[Turn, tuple[str, ...]]]
    stop_of: Callable[[object, str, str], tuple[str | None, str | None]]


def chat_request_turns(
    body: dict[str, object], what: str, source: str
) -> tuple[list[Turn], tuple[str, ...]]:
    """A chat completions body's messages as turns, in order, through the chat reader, each held to the SDK's own message param for its role first, and no problem of the reading's own.

    An assistant call message without its content field reaches the shared check marked, which
    records it.
    """

    messages = typed(
        field_of(body, "messages", what, source), list, f"{what} messages", source
    )
    held = [
        admitted_data(
            CHAT_MESSAGE, typed(message, dict, where, source), where, CHAT_SHAPE, source
        )
        for index, message in enumerate(messages)
        for where in (f"{what} message {index}",)
    ]

    return openai_messages.chat_turns(held, what, source), ()


def responses_request_turns(
    body: dict[str, object], what: str, source: str
) -> tuple[list[Turn], tuple[str, ...]]:
    """A Responses body's turns, in order, and the kept run's problems.

    Its instructions as the system turn where the body carries them, then its input, one user turn
    for the text shorthand, else the items through the Responses reader's input_turns, whose
    problems these are.
    """

    turns: list[Turn] = []
    instructions = body.get(INSTRUCTIONS)
    if instructions is not None:
        text = typed(instructions, str, f"{what} {INSTRUCTIONS}", source)
        turns.append(("system", text, []))

    items = field_of(body, INPUT, what, source)
    if isinstance(items, str):
        turns.append(("user", items, []))
        return turns, ()

    read, problems = openai_responses.input_turns(items, f"{what} {INPUT}", source)

    return [*turns, *read], problems


def anthropic_request_turns(
    body: dict[str, object], what: str, source: str
) -> tuple[list[Turn], tuple[str, ...]]:
    """A Messages body's turns through its reader, and no problem."""

    return anthropic_messages.turns_in(body, what, source), ()


def responses_cut_turn(
    document: object, what: str, source: str
) -> tuple[Turn, tuple[str, ...]]:
    """A Responses document short of its terminal event as the assistant's turn, and no problem: the item in flight is already out of the document."""

    return openai_responses.turn_of(document, what, source), ()


def anthropic_cut_turn(
    document: object, what: str, source: str
) -> tuple[Turn, tuple[str, ...]]:
    """A Messages document short of its terminal event as the assistant's turn, and no problem: a tool_use block still streaming carries the input its partial JSON gave."""

    return anthropic_messages.turn_of(document, what, source), ()


# The readers by dialect, after the functions they name.
DIALECTS: dict[Dialect, Readers] = {
    "chat_completions": Readers(
        chat_request_turns,
        openai_messages.reply_turn,
        openai_messages.cut_reply_turn,
        openai_messages.stop_of,
    ),
    "responses": Readers(
        responses_request_turns,
        openai_responses.turn_of,
        responses_cut_turn,
        openai_responses.stop_of,
    ),
    "anthropic_messages": Readers(
        anthropic_request_turns,
        anthropic_messages.turn_of,
        anthropic_cut_turn,
        anthropic_messages.stop_of,
    ),
}


def mappings(value: object) -> list[dict[str, object]]:
    """The mappings in a list, for a marker scan that judges shapes and refuses none: a value of another kind is no marker and is the reader's to refuse."""

    if not isinstance(value, list):
        return []

    return [item for item in value if isinstance(item, dict)]


def tools_carry(body: dict[str, object], key: str) -> bool:
    """Whether a tool of the body carries the key, the chat API's function or the Messages API's input_schema."""

    return any(key in tool for tool in mappings(body.get("tools")))


def kinds_in(body: dict[str, object]) -> set[str]:
    """The type words of the content parts and blocks across the body's messages, where a message's content is a list, for the marker scan; a type that is no text is none."""

    kinds: set[str] = set()
    for message in mappings(body.get(MESSAGES)):
        for part in mappings(message.get("content")):
            kind = part.get("type")
            if isinstance(kind, str):
                kinds.add(kind)

    return kinds


def anthropic_marked(body: dict[str, object]) -> bool:
    """Whether a body of messages carries a marker of the Messages API: a request key of its own, a tool with an input_schema, or a content block of a kind of its own."""

    if ANTHROPIC_KEYS & body.keys() or tools_carry(body, ANTHROPIC_TOOL_KEY):
        return True

    return bool(ANTHROPIC_BLOCK_TYPES & kinds_in(body))


def chat_marked(body: dict[str, object]) -> bool:
    """Whether a body of messages carries a marker of the chat API: a request key of its own, a function tool, a message key, role or null content of its own, or a content part of a kind of its own."""

    if CHAT_KEYS & body.keys() or tools_carry(body, CHAT_TOOL_KEY):
        return True

    for message in mappings(body.get(MESSAGES)):
        role = message.get("role")
        if (
            CHAT_MESSAGE_KEYS & message.keys()
            or (isinstance(role, str) and role in CHAT_ROLES)
            or (CONTENT in message and message[CONTENT] is None)
        ):
            return True

    return bool(CHAT_PART_TYPES & kinds_in(body))


def request_form(body: dict[str, object], what: str, source: str) -> Form:
    """The request body's form under the closed rule of markers.

    The Responses API's input names its dialect. A body of messages is the Messages API's by a
    marker of its own, else the chat API's by a marker of its own or by max_tokens absent, else
    undeclared, the shared reading with its fact.

    Raises:
        RowShapeError: the body carries neither input nor messages, or markers of both APIs, a shape neither accepts, named by the body's position.
    """

    if INPUT in body:
        return "responses"

    if MESSAGES not in body:
        raise RowShapeError(f"{source}: {what} is a body outside the three dialects")

    anthropic, chat = anthropic_marked(body), chat_marked(body)
    if anthropic and chat:
        raise RowShapeError(f"{source}: {what} is a body of two dialects")

    if anthropic:
        return "anthropic_messages"

    if chat or MAX_TOKENS not in body:
        return "chat_completions"

    return UNDECLARED


def document_dialect(document: dict[str, object], what: str, source: str) -> Dialect:
    """The response document's dialect by its discriminator, the closed rule of DOCUMENT_KINDS.

    Raises:
        RowShapeError: the document carries none of the three.
    """

    for (key, word), dialect in DOCUMENT_KINDS.items():
        if document.get(key) == word:
            return dialect

    raise RowShapeError(f"{source}: {what} is a document outside the three dialects")


def stop_word(value: str, what: str, source: str) -> str:
    """The value as a stop word, held to the contract's StopWord grammar.

    Raises:
        RowShapeError: the value is outside the grammar, by kind and never by the value.
    """

    if len(value) > STOP_WORD_LENGTH or not WORD_FORM.fullmatch(value):
        raise RowShapeError(f"{source}: {what} is outside the stop word form")

    return value


def request_turns(body: object, what: str, source: str) -> Request:
    """The request body's form, its turns through that dialect's reader, the shared reader's for an undeclared form, and the kept run's problems."""

    document = typed(body, dict, what, source)
    form = request_form(document, what, source)
    readers = DIALECTS[SHARED if form == UNDECLARED else form]
    turns, problems = readers.request_turns(document, what, source)

    return Request(form, turns, problems)


def readers_of(
    document: object, what: str, source: str
) -> tuple[dict[str, object], Dialect, Readers]:
    """The response document as a mapping, its dialect by its discriminator, and that dialect's readers."""

    mapping = typed(document, dict, what, source)
    dialect = document_dialect(mapping, what, source)

    return mapping, dialect, DIALECTS[dialect]


def stop_form(
    readers: Readers, mapping: dict[str, object], what: str, source: str
) -> tuple[str | None, str | None]:
    """The document's stop word and incomplete reason through the dialect's reader, each held to the stop word's grammar."""

    stop, reason = readers.stop_of(mapping, what, source)
    if stop is not None:
        stop = stop_word(stop, f"{what}'s stop reason", source)
    if reason is not None:
        reason = stop_word(reason, f"{what}'s incomplete reason", source)

    return stop, reason


def reply_of(document: object, what: str, source: str) -> Reply:
    """The response document's reply: its dialect, the assistant's turn through that dialect's reader, and its stop word and incomplete reason, each held to the stop word's grammar."""

    mapping, dialect, readers = readers_of(document, what, source)
    stop, reason = stop_form(readers, mapping, what, source)

    return Reply(dialect, readers.reply_turn(mapping, what, source), stop, reason)


def cut_reply_of(
    document: object, what: str, source: str
) -> tuple[Reply, tuple[str, ...]]:
    """The reply of a response document short of its terminal event, its stream cut or failed, and the problems of that reading.

    The dialect's reading of an unfinished reply, a chat call still streaming its arguments carried
    with the fragment and CALL_CUT recorded, and the stop form the partial document carries.
    """

    mapping, dialect, readers = readers_of(document, what, source)
    stop, reason = stop_form(readers, mapping, what, source)
    turn, problems = readers.cut_reply_turn(mapping, what, source)

    return Reply(dialect, turn, stop, reason), problems

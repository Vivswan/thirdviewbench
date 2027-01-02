"""The Anthropic Messages API body as the survey's turns, and its message document, the API's reply, read alone.

The system prompt one system turn, each message its text blocks joined, a tool_use block a call with
its input as the body carries it, a tool_result block a tool result under the user role, the think
block read as nothing, every refusal by position and kind.

A streamed reply is assembled by the sse module into the message shape this reader reads, so one
turn reader serves the request body's messages and the response's own message. The think block,
thinking and redacted_thinking, is the model's hidden reasoning, read as nothing as the Responses
reader reads a reasoning item; an image block,
bearing no words, reads as empty as the chat reader reads an image part; a block of a type outside
the table is refused by its position, so a kind the API adds tomorrow is red until it is mapped. A
body's message is held to the API's own form, the SDK's three message members and their two keys: a
user or assistant message reads through turn_of, a system message, the API's in-list spelling of the
system prompt, reads as a system turn at its position beside the top-level system field, and a
message with a third key or a fourth role is refused by position, so a chat body that reaches this
reader is refused loudly by its tool role or its tool_calls key, never read with its calls unread.
"""

from thirdviewbench.data.survey.sources.formats.openai_messages import field_of
from thirdviewbench.data.survey.sources.records import (
    Call,
    RowShapeError,
    Turn,
    nonempty,
    typed,
)

# The two roles turn_of reads, the reply's own and a body's user and assistant messages; the body's third member, the system message, reads in turns_in and never as a reply.
ROLES = frozenset({"user", "assistant"})
SYSTEM = "system"

# The keys a body's message carries, the API's own; one with another key is a shape the API never accepted.
MESSAGE_KEYS = frozenset({"role", "content"})

# The block types by what each reads as: text its words, tool_use a call, tool_result a result under the user role, the think block and an image nothing.
TEXT = "text"
TOOL_USE = "tool_use"
TOOL_RESULT = "tool_result"
IMAGE = "image"
WORDLESS = frozenset({"thinking", "redacted_thinking", IMAGE})

# A content is a text or a list of blocks, under a message, the system prompt and a tool_result alike.
TEXT_OR_BLOCKS = (str, list)

# The block kinds a text content passes over as nothing: the image a tool result may carry; the system prompt, the top-level field and the in-list message alike, is text blocks alone, as the SDK admits it.
IMAGE_AMONG_TEXT = frozenset({IMAGE})
TEXT_ALONE: frozenset[str] = frozenset()

# The kind a tool result's turn tells beyond its user role.
RESULT_KIND = "tool_result"


def block_kind(block: object, what: str, source: str) -> tuple[dict[str, object], str]:
    """The block as a mapping with its type, present and text."""

    mapping = typed(block, dict, what, source)
    kind = typed(field_of(mapping, "type", what, source), str, f"{what}'s type", source)

    return mapping, kind


def text_blocks(
    content: object, what: str, blocks: str, source: str, wordless: frozenset[str]
) -> str:
    """A content of text blocks as one text: the string itself, or each text block's text joined by a newline, a block of a wordless kind among them nothing; the system prompt's and a tool result's content.

    Raises:
        RowShapeError: a block is of a type beyond text and the wordless kinds, named by its position.
    """

    listed = typed(content, TEXT_OR_BLOCKS, what, source)
    if isinstance(listed, str):
        return listed

    texts = []
    for index, raw in enumerate(listed):
        where = f"{blocks} {index}"
        block, kind = block_kind(raw, where, source)
        if kind == TEXT:
            texts.append(
                typed(
                    field_of(block, "text", where, source),
                    str,
                    f"{where}'s text",
                    source,
                )
            )
        elif kind not in wordless:
            raise RowShapeError(
                f"{source}: {where}: type is one the format does not define"
            )

    return "\n".join(texts)


def call_of(block: dict[str, object], what: str, source: str) -> Call:
    """A tool_use block as a call: its name, never blank, and its input, one mapping as the body carries it, both present and neither null."""

    name = nonempty(field_of(block, "name", what, source), f"{what}'s name", source)
    arguments = typed(
        field_of(block, "input", what, source), dict, f"{what}'s input", source
    )

    return name, arguments


def result_text(block: dict[str, object], what: str, source: str) -> str:
    """A tool_result block's content as text: nothing where the block carries none, the API leaving it optional, else a text or text blocks through text_blocks."""

    if "content" not in block:
        return ""

    return text_blocks(
        block["content"],
        f"{what}'s content",
        f"{what} content block",
        source,
        IMAGE_AMONG_TEXT,
    )


def blocks_of(
    content: object, what: str, source: str
) -> tuple[list[str], list[Call], bool]:
    """A message's content read block by block: the texts in order, a tool result's content among them, the calls in order, and whether a tool_result block stood among the blocks.

    Raises:
        RowShapeError: a block is of a type outside the table, named by its position.
    """

    listed = typed(content, TEXT_OR_BLOCKS, f"{what}'s content", source)
    if isinstance(listed, str):
        return [listed], [], False

    texts: list[str] = []
    calls: list[Call] = []
    results = False
    for index, raw in enumerate(listed):
        where = f"{what} block {index}"
        block, kind = block_kind(raw, where, source)
        if kind == TEXT:
            texts.append(
                typed(
                    field_of(block, "text", where, source),
                    str,
                    f"{where}'s text",
                    source,
                )
            )
        elif kind == TOOL_USE:
            calls.append(call_of(block, where, source))
        elif kind == TOOL_RESULT:
            texts.append(result_text(block, where, source))
            results = True
        elif kind not in WORDLESS:
            raise RowShapeError(
                f"{source}: {where}: type is one the format does not define"
            )

    return texts, calls, results


def turn_of(message: object, what: str, source: str) -> Turn:
    """One message as a turn.

    Its role, one of the API's two, its texts joined by a newline, its tool_use blocks as calls, and
    the tool_result kind where such a block stands under the user role, the result's words and the
    words beside it one text in block order.

    Raises:
        RowShapeError: the role is one the API does not define.
    """

    mapping = typed(message, dict, what, source)
    role = typed(field_of(mapping, "role", what, source), str, f"{what}'s role", source)
    if role not in ROLES:
        raise RowShapeError(f"{source}: {what}: role is one the format does not define")

    texts, calls, results = blocks_of(
        field_of(mapping, "content", what, source), what, source
    )
    text = "\n".join(texts)
    if role == "user" and results:
        return role, text, calls, RESULT_KIND

    return role, text, calls


def system_turn(system: object, what: str, source: str) -> Turn:
    """The system prompt as the system turn: a text, or text blocks alone joined by a newline, as the SDK admits the field."""

    return SYSTEM, text_blocks(system, what, f"{what} block", source, TEXT_ALONE), []


def system_message_turn(message: dict[str, object], what: str, source: str) -> Turn:
    """An in-list system message as a system turn: its content a text or text blocks alone, as the top-level system field reads, present and of those kinds."""

    content = field_of(message, "content", what, source)
    text = text_blocks(
        content, f"{what}'s content", f"{what} block", source, TEXT_ALONE
    )

    return SYSTEM, text, []


def turns_in(body: object, what: str, source: str) -> list[Turn]:
    """The body's turns in order: the system prompt first where the body carries one, then each message, held to the API's two keys: a system message a system turn, the rest through turn_of.

    The top-level system field and an in-list system message each give a system turn in order, the
    API admitting both at once.

    Raises:
        RowShapeError: a message carries a key outside the format, named by its position and never by the key.
    """

    document = typed(body, dict, what, source)
    turns = []
    if "system" in document:
        turns.append(system_turn(document["system"], f"{what} system", source))

    messages = typed(
        field_of(document, "messages", what, source), list, f"{what} messages", source
    )
    for index, raw in enumerate(messages):
        where = f"{what} message {index}"
        message = typed(raw, dict, where, source)
        if not set(message) <= MESSAGE_KEYS:
            raise RowShapeError(f"{source}: {where} carries a key outside the format")

        if message.get("role") == SYSTEM:
            turns.append(system_message_turn(message, where, source))
        else:
            turns.append(turn_of(message, where, source))

    return turns


def stop_of(message: object, what: str, source: str) -> tuple[str | None, str | None]:
    """The reply's stop word in the house's stop form: its stop_reason, present in every message document and null while a stream is open, and no second word, the API's stop_sequence being the text matched, never a reason."""

    document = typed(message, dict, what, source)
    word = field_of(document, "stop_reason", what, source)
    if word is None:
        return None, None

    return typed(word, str, f"{what}'s stop_reason", source), None

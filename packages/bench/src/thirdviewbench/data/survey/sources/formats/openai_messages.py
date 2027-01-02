"""The OpenAI chat completions message list, as the sets that ship it in one JSON column write it, and the chat completion document, the API's reply.

Each message read into a turn for the shared role check, each tool call as its name and its
arguments decoded, or kept as the text where it holds no JSON, the reply its first choice's
message read the same way with its finish_reason as the stop word.

The developer role, the chat API's later spelling of the system prompt, reads as the system role
here, and the Responses reader shares this turn reader, so no adapter of either dialect carries
the mapping.
"""

from collections.abc import Iterable

from pydantic import TypeAdapter, ValidationError

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.survey.run import Arguments
from thirdviewbench.data.survey.sources.records import (
    Call,
    Contentless,
    RowShapeError,
    Turn,
    Unparsed,
    Wordless,
    category_of,
    marks_result,
    nonempty,
    parsed_json,
    text_of,
    typed,
)
from thirdviewbench.readers.json_text import MALFORMED, json_value

# The format's own marking of a tool's result: the id of the call it answers, on a tool-role message in the chat completions API and on a user-role one in a set that writes results under the user.
RESULT_ID = "tool_call_id"

# The chat API's six message roles, the SDK's message param members, and the role each reads as.
# A developer message is the system prompt under the API's later name, a function message the legacy tool result, and the shared role check knows the four.
# The census in tests pins the keys against the SDK's union, so a role the SDK adds tomorrow is red until it is placed.
SYSTEM = "system"
ASSISTANT = "assistant"
TOOL = "tool"
READ_ROLES = {
    "developer": SYSTEM,
    SYSTEM: SYSTEM,
    "user": "user",
    ASSISTANT: ASSISTANT,
    TOOL: TOOL,
    "function": TOOL,
}

# The SDK's two tool call members by their type, a function call and a custom tool call, the stored lists' calls carrying no type being function calls; the legacy function_call field of an assistant message is one function call more.
# The census pins the two against the SDK's union.
FUNCTION = "function"
CUSTOM = "custom"
LEGACY_CALL = "function_call"

# The two content part types of a chat message that carry the model's words, each under its own key; a part of another type, an image, bears none.
# The Responses reader forwards a record's judged parts under the Responses API's two text types, so those read here too; a part of any other type, an image, an audio, a file, bears no words.
WORDED_PARTS = {
    "text": "text",
    "refusal": "refusal",
    "input_text": "text",
    "output_text": "text",
}
REFUSAL = "refusal"

# The problem recorded on the reply of a stream cut or failed while a call was streaming its arguments: the call is carried with the fragment as its arguments, unparsed.
CALL_CUT = "call with arguments cut short"


def admitted[T](
    adapter: TypeAdapter[T], value: object, where: str, shape: str, source: str
) -> T:
    """The value as the SDK's own model admits it, the one seam every provider body passes before a reader reads it.

    The SDK's model is the admitted shape, so a shape the API adds tomorrow needs the SDK alone, and
    pydantic's words, its input_value among them, reach no line.

    Raises:
        RowShapeError: the value is outside the model, by the place and the shape's name.
    """

    try:
        return adapter.validate_python(value)
    except ValidationError:
        refuse(RowShapeError(f"{source}: {where} is outside {shape}"))


def plain(value: object) -> object:
    """A validated value as plain data.

    Pydantic validates an Iterable field lazily, handing an iterator whose elements validate as they
    are read, so the walk reads every one inside the seam that refuses, and a mapping or a sequence
    comes back as a dict or a list of plain values.
    """

    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}

    if isinstance(value, str | bytes) or not isinstance(value, Iterable):
        return value

    return [plain(item) for item in value]


def admitted_data[T](
    adapter: TypeAdapter[T], value: object, where: str, shape: str, source: str
) -> dict[str, object]:
    """The value as the SDK's own param model admits it, as plain data with only the keys the model declares.

    The validated value is walked whole, so a field pydantic validates lazily validates inside this
    seam; a value outside the model is refused by the place and the shape's name, never by
    pydantic's words.

    Raises:
        RowShapeError: the value is outside the model.
    """

    try:
        return plain(adapter.validate_python(value))
    except ValidationError:
        refuse(RowShapeError(f"{source}: {where} is outside {shape}"))


def field_of(item: dict[str, object], key: str, what: str, source: str) -> object:
    """The item's value under the key, a null included: a key the format always writes, absent, is a shape the format did not write, refused by the item's place.

    Raises:
        RowShapeError: the item has no such key.
    """

    if key not in item:
        raise RowShapeError(f"{source}: {what} has no {key}")

    return item[key]


def arguments_of(raw: object, what: str, source: str) -> Arguments:
    """A call's arguments as the source serialized them: the JSON object decoded, or the text itself, Unparsed, where it holds no JSON at all, a stream cut mid-way among them, for the shared check to record.

    A complete text past a bound of the loader is no such text: it is refused by the place and the
    kind, as a text of another JSON value is, so a call never carries arguments the loader would
    not parse and the kept text never reaches a line.

    Raises:
        RowShapeError: the arguments are no text, JSON past the loader's bounds, or a JSON value that is no object, named with the source and what they were, never with the text.
    """

    text = typed(raw, str, what, source)
    try:
        arguments = json_value(text)
    except ValueError as error:
        kind = category_of(error)
        if kind != MALFORMED:
            refuse(RowShapeError(f"{source}: {what}: {kind}"))

        return Unparsed(text)

    if not isinstance(arguments, dict):
        raise RowShapeError(f"{source}: {what} is no JSON object")

    return arguments


def function_call_of(raw: object, what: str, source: str) -> Call:
    """A function call's name and its arguments through arguments_of, the name never blank, the function a mapping."""

    function = typed(raw, dict, f"{what}'s function", source)
    name = nonempty(function.get("name"), f"{what}'s name", source)

    return name, arguments_of(function.get("arguments"), f"{what}'s arguments", source)


def call_of(raw: object, what: str, source: str) -> Call:
    """One tool call by the SDK's member its type names: a function call's function, name and arguments decoded; a custom tool call's custom, name and input as the text the model wrote; a call without a type the function form the stored lists carry.

    Raises:
        RowShapeError: the call's type names no member the reader has placed.
    """

    call = typed(raw, dict, what, source)
    kind = call.get("type", FUNCTION)
    if kind == FUNCTION:
        return function_call_of(call.get("function"), what, source)

    if kind == CUSTOM:
        custom = typed(call.get("custom"), dict, f"{what}'s custom", source)
        name = nonempty(custom.get("name"), f"{what}'s name", source)
        return name, typed(custom.get("input"), str, f"{what}'s input", source)

    raise RowShapeError(
        f"{source}: {what} is a call of a kind the reader has not placed"
    )


def part_text(part: object, what: str, source: str) -> str | None:
    """A content part's words: a text part's text, a refusal part's refusal, a part without a type read as a text part; None for a part of another type, an image, or a worded part without its key, which bears no words.

    A part's type is held to text before it is looked up, and its words to text, so either of
    another kind is refused by the part's place and kind.
    """

    mapping = typed(part, dict, f"{what}'s part", source)
    kind = mapping.get("type")
    key = "text"
    if kind is not None:
        kind = typed(kind, str, f"{what}'s part type", source)
        key = WORDED_PARTS.get(kind)

    if key is None:
        return None

    words = mapping.get(key)
    if words is None:
        return None

    return typed(words, str, f"{what}'s part {key}", source)


def content_text(raw: object, what: str, source: str) -> str:
    """The content as one text: the string itself, the parts' words joined by a newline, or empty for null; a part without words is left out, and the text is Wordless then, for the shared check to record the part, never a refusal and never silence."""

    if not isinstance(raw, list):
        return text_of(raw, what, source)

    texts = [part_text(part, what, source) for part in raw]
    words = [text for text in texts if text is not None]
    text = "\n".join(words)
    if len(words) == len(texts):
        return text

    return Wordless(text)


def message_of(raw: object, what: str, source: str) -> tuple[object, str, list[Call]]:
    """One message: its role as the column holds it, its words as text, and each tool call's name and arguments, for an adapter that reads the calls before the shared check.

    The words are the content's, a message-level refusal, the API's other place for the model's
    refusal, joined after them. The calls are the tool calls and the legacy function_call, one
    call more. An assistant message with calls may omit its content field, as the API lets that
    one message carry its content null or not at all, and reads as a call turn whose words are
    Contentless, for the shared check to record the omission. Any other message without the field
    is refused by its position.
    """

    message = typed(raw, dict, what, source)
    raw_calls = message.get("tool_calls")
    if raw_calls is None:
        raw_calls = []

    calls = [
        call_of(call, f"{what}'s tool call", source)
        for call in typed(raw_calls, list, f"{what}'s tool calls", source)
    ]
    if message.get(LEGACY_CALL) is not None:
        calls.append(
            function_call_of(message[LEGACY_CALL], f"{what}'s function call", source)
        )

    words = []
    omitted = (
        bool(calls) and "content" not in message and message.get("role") == ASSISTANT
    )
    if not omitted:
        content = field_of(message, "content", what, source)
        words.append(content_text(content, f"{what}'s content", source))

    if message.get(REFUSAL) is not None:
        words.append(typed(message[REFUSAL], str, f"{what}'s refusal", source))

    wordless = any(isinstance(word, Wordless) for word in words)
    text = "\n".join(word for word in words if word)
    if omitted:
        text = Contentless(text)
    if wordless:
        text = Wordless(text)

    return message.get("role"), text, calls


def turn_of(raw: object, what: str, source: str) -> Turn:
    """One message as a turn.

    Its role as the column holds it, a developer role read as the system role and a function role as
    the tool role, its content as text, every tool call as its name and arguments, and its kind
    where the format marks one beyond the role.

    An assistant message with tool calls may omit its content field and reads as a call turn without text; any other message without the field is refused by its position.

    A user-role message carrying a tool_call_id that is neither null nor blank is a tool result,
    never the human: the id is the format's own marking of a result, whatever role the set wrote
    it under; a null or blank one, which a uniform schema writes on every message, marks nothing.
    """

    message = typed(raw, dict, what, source)
    role, content, calls = message_of(message, what, source)
    if isinstance(role, str):
        role = READ_ROLES.get(role, role)

    if role == "user" and marks_result(message.get(RESULT_ID)):
        return role, content, calls, "tool_result"

    return role, content, calls


def chat_turns(messages: object, what: str, source: str) -> list[Turn]:
    """The messages as turns, in order, each named by its position in the list, refused by the list's name unless it is a list."""

    return [
        turn_of(message, f"{what} message {index}", source)
        for index, message in enumerate(typed(messages, list, what, source))
    ]


def turns_in(serialized: str, what: str, source: str) -> list[Turn]:
    """The JSON column's messages as turns, in order, refused by name unless the text is a JSON list of messages of this shape."""

    return chat_turns(parsed_json(serialized, what, source), what, source)


def choice_of(completion: object, what: str, source: str) -> dict[str, object]:
    """A chat completion document's first choice, the one a request without n writes: the document a mapping, its choices a list whose first entry is a mapping, each refused by the document's place otherwise.

    Raises:
        RowShapeError: the choices list is empty.
    """

    document = typed(completion, dict, what, source)
    choices = typed(
        field_of(document, "choices", what, source), list, f"{what}'s choices", source
    )
    if not choices:
        raise RowShapeError(f"{source}: {what} has no choice 0")

    return typed(choices[0], dict, f"{what} choice 0", source)


def reply_turn(completion: object, what: str, source: str) -> Turn:
    """The chat completion document's reply as the assistant's turn: its first choice's message, present, through turn_of."""

    choice = choice_of(completion, what, source)
    message = field_of(choice, "message", f"{what} choice 0", source)

    return turn_of(message, f"{what} choice 0 message", source)


def settled(call: object) -> bool:
    """Whether a tool call's arguments are one JSON object, the call complete: a fragment is the call still streaming when its stream was cut; arguments of another kind are the reader's to refuse."""

    function = call.get("function") if isinstance(call, dict) else None
    arguments = function.get("arguments") if isinstance(function, dict) else None
    if not isinstance(arguments, str):
        return True

    try:
        return isinstance(json_value(arguments), dict)
    except ValueError:
        return False


def cut_reply_turn(
    completion: object, what: str, source: str
) -> tuple[Turn, tuple[str, ...]]:
    """The reply of a chat completion whose stream ended before its terminal event, as the assistant's turn and the problems.

    Reply_turn's reading, the message read whole through turn_of, except that the last tool call
    still streaming its arguments is carried with the fragment as a plain text and CALL_CUT
    recorded, the word that says why, in place of the shared check's; an omitted content field
    marks the turn as on every other path.
    """

    choice = choice_of(completion, what, source)
    where = f"{what} choice 0 message"
    message = typed(
        field_of(choice, "message", f"{what} choice 0", source), dict, where, source
    )
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or not calls or settled(calls[-1]):
        return reply_turn(completion, what, source), ()

    role, text, read, *told = turn_of(message, where, source)
    # The tool calls come first among the read calls, the legacy function_call after them.
    streaming = len(calls) - 1
    name, fragment = read[streaming]
    read[streaming] = (name, str(fragment))

    return (role, text, read, *told), (CALL_CUT,)


def stop_of(
    completion: object, what: str, source: str
) -> tuple[str | None, str | None]:
    """The reply's stop word in the house's stop form: its first choice's finish_reason, present in every document and null while a stream is open, and no second word, which the chat API does not write."""

    choice = choice_of(completion, what, source)
    word = field_of(choice, "finish_reason", f"{what} choice 0", source)
    if word is None:
        return None, None

    return typed(word, str, f"{what} choice 0's finish_reason", source), None

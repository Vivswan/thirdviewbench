"""The OpenAI Responses conversation list as a harness stores it, and the API's own request input.

The records with a role in the shape the chat format shares, each response object one assistant turn
of its texts and calls, each function call an assistant turn of its call, each function call's
output a tool turn.

The records with a role go through the chat reader, which the Responses input form shares,
which marks a tool result stored under the user role and reads a developer record as the system
role, so one reader reads a conversation of either format. A call carries the source's own arguments decoded, never a rendering. The payload fields the
format always writes, a response's output, an output item's type, a message item's content and its
parts' type and text, a call's name and arguments, a call output's output, are refused by the item's
position when absent, since no empty turn stands in for one, and by their kind when null, since the
format writes none of them null; a record's content keeps the chat reader's rule, where a null is a
turn without text. A response's reasoning items carry an encrypted body and an empty summary here,
so none is read, and a response's status is never read as completion by the turn reader: stop_of
reads it, with incomplete_details.reason beside it, as the reply's stop word in the house's stop form.
A request body's input goes through input_turns, each item held to the SDK's own input item model
before it is read, so the API's admitted shapes are the SDK's, except that an assistant message or
a reasoning item a harness stored back without the fields the API fills on its own, the message's
id and status and its text parts' annotations, the reasoning item's id and summary, is held to its
stored form, the SDK's member with those fields optional; it reads a custom tool call as the
assistant's call with its input text and the call's output as a tool turn, drops a reasoning item
as the think block and an additional_tools item as the tool definitions it is, and keeps a run
whose input holds an item the SDK admits and this module does not read, the API's other tool calls
and their outputs, with UNREAD_INPUT recorded once; turns_in, the stored list's reader, keeps
refusing those, as its callers pin.
"""

from collections.abc import Iterable
from typing import Literal, Required, TypedDict

from openai.types.responses import ResponseInputItemParam, ResponseOutputRefusalParam
from openai.types.responses.response_output_text_param import Annotation, Logprob
from openai.types.responses.response_reasoning_item_param import Content, Summary
from pydantic import TypeAdapter

from thirdviewbench.data.survey.sources.formats.openai_messages import (
    admitted_data,
    arguments_of,
    field_of,
)
from thirdviewbench.data.survey.sources.formats.openai_messages import (
    turn_of as record_turn,
)
from thirdviewbench.data.survey.sources.records import (
    Call,
    RowShapeError,
    Turn,
    nonempty,
    typed,
)

# How an item is told apart, since the list mixes three shapes: a call's output by its type, a response object by its object field, a record by its role; the roles their turns take are the tool's and the model's.
CALL_OUTPUT = "function_call_output"
TOOL = "tool"
RESPONSE = "response"
ASSISTANT = "assistant"

# A response's output items by type. A reasoning item is the API's own item for the model's hidden reasoning, an encrypted body and an empty summary with no words of the reply, so it alone reads as nothing; the rest is the turn or refused.
REASONING = "reasoning"
FUNCTION_CALL = "function_call"
MESSAGE = "message"

# A message item's content holds output_text parts and refusal parts, the model's words either way, each under its own key; a part of another type is refused rather than read as nothing, since its words would go unread.
OUTPUT_TEXT = "output_text"
REFUSAL = "refusal"

# The part types of a record's content: the text-bearing ones must carry their text, present and never null, before the chat reader reads the record, which would read a part without text as empty.
# A refusal part's words become its text; an image or a file part passes, bearing no words; one of another type is refused.
TEXT_PARTS = ("input_text", "output_text", "text")
WORDLESS_PARTS = ("input_image", "input_file", "input_audio", "input_video_reference")

# A request's input item held to the SDK's own union of input item params, so the API's admitted shapes, its media parts among them, are exactly the SDK's.
# The problem recorded once on a kept run whose input holds an item the SDK admits and this module does not read, so the unread share is on record and the run stays surveyable.
INPUT_ITEM: TypeAdapter[ResponseInputItemParam] = TypeAdapter(ResponseInputItemParam)
INPUT_SHAPE = "the Responses input's shape"
UNREAD_INPUT = "input item of a type not read"

# The SDK's input item members by their type, each placed: the seven this reader reads and the rest, each the one problem.
# The seven: a message in the API's four forms, a function call and its output, a custom tool call and its output, and the two read as nothing.
# The two read as nothing: the reasoning item, the think block, and additional_tools, a list of tool definitions a harness adds mid-conversation, no words of the conversation in either.
# The two members the API lets omit their type, the message shorthand and the item reference, are told apart by the role the shorthand carries.
# The census in tests pins the two lists against the SDK's union, so a member the SDK adds tomorrow is red until it is placed.
CUSTOM_CALL = "custom_tool_call"
CUSTOM_OUTPUT = "custom_tool_call_output"
ADDITIONAL_TOOLS = "additional_tools"
WORDLESS_INPUT = frozenset({REASONING, ADDITIONAL_TOOLS})
READ_INPUT = frozenset(
    {MESSAGE, FUNCTION_CALL, CALL_OUTPUT, CUSTOM_CALL, CUSTOM_OUTPUT, *WORDLESS_INPUT}
)
ITEM_REFERENCE = "item_reference"
UNREAD_INPUT_KINDS = frozenset(
    {
        "apply_patch_call",
        "apply_patch_call_output",
        "clock_call",
        "clock_call_output",
        "code_interpreter_call",
        "compaction",
        "compaction_trigger",
        "computer_call",
        "computer_call_output",
        "configuration_update",
        "current_time_reminder",
        "file_search_call",
        "image_generation_call",
        ITEM_REFERENCE,
        "local_shell_call",
        "local_shell_call_output",
        "mcp_approval_request",
        "mcp_approval_response",
        "mcp_call",
        "mcp_list_tools",
        "program",
        "program_output",
        "reasoning_deadline",
        "shell_call",
        "shell_call_output",
        "tool_search_call",
        "tool_search_output",
        "video_metadata_call",
        "video_metadata_call_output",
        "video_read_call",
        "video_read_call_output",
        "web_search_call",
    }
)

# The part types of an admitted item that carry the model's or the user's words, each under its own key; every other part the SDK admits, an image, a file, an audio or a video, is wordless and read as nothing.
WORDED_PARTS = {"input_text": "text", "output_text": "text", "refusal": "refusal"}


class StoredOutputText(TypedDict, total=False):
    """An output_text part as a harness stores it back into the input: the SDK's part, its annotations, which the API fills on its own, optional."""

    type: Required[Literal["output_text"]]
    text: Required[str]
    annotations: Iterable[Annotation]
    logprobs: Iterable[Logprob]


class StoredMessage(TypedDict, total=False):
    """An assistant message item as a harness stores it back: the SDK's output message, its id and status, which the API fills on its own, optional, its text parts in their stored form."""

    type: Required[Literal["message"]]
    role: Required[Literal["assistant"]]
    content: Required[Iterable[StoredOutputText | ResponseOutputRefusalParam]]
    id: str
    status: Literal["in_progress", "completed", "incomplete"]
    phase: Literal["commentary", "final_answer"] | None


class StoredReasoning(TypedDict, total=False):
    """A reasoning item as a harness stores it back: the SDK's item, its id and summary, which the API fills on its own, optional."""

    type: Required[Literal["reasoning"]]
    id: str
    summary: Iterable[Summary]
    content: Iterable[Content]
    encrypted_content: str | None
    status: Literal["in_progress", "completed", "incomplete"]


# The stored forms by the type of the item they admit, each tried after the SDK's own model refused the item; the census in tests pins each against its SDK member, the same keys and the named fields alone made optional.
STORED_FORMS: dict[str, TypeAdapter[StoredMessage] | TypeAdapter[StoredReasoning]] = {
    MESSAGE: TypeAdapter(StoredMessage),
    REASONING: TypeAdapter(StoredReasoning),
}


def call_of(item: dict[str, object], what: str, source: str) -> Call:
    """One function call item's name and its arguments through the chat reader's arguments_of, decoded or kept as the text where it holds no JSON: the name never blank, both present and neither null."""

    name = nonempty(field_of(item, "name", what, source), f"{what}'s name", source)
    arguments = arguments_of(
        field_of(item, "arguments", what, source), f"{what}'s arguments", source
    )

    return name, arguments


def message_text(item: dict[str, object], what: str, source: str) -> str:
    """A message item's text: its output_text parts' texts and its refusal parts' refusals joined by a newline, each part's type and words present and never null.

    Raises:
        RowShapeError: the content is absent or no list, a part is no mapping, lacks its type or words or has either null, or is of a type other than output_text and refusal, named by the part's position.
    """

    parts = typed(
        field_of(item, "content", what, source), list, f"{what}'s content", source
    )
    texts = []
    for index, raw in enumerate(parts):
        where = f"{what} part {index}"
        part = typed(raw, dict, where, source)
        kind = typed(
            field_of(part, "type", where, source), str, f"{where}'s type", source
        )
        if kind == OUTPUT_TEXT:
            key = "text"
        elif kind == REFUSAL:
            key = REFUSAL
        else:
            raise RowShapeError(
                f"{source}: {where}: type is one the format does not define"
            )

        texts.append(
            typed(field_of(part, key, where, source), str, f"{where}'s {key}", source)
        )

    return "\n".join(texts)


def response_turn(response: dict[str, object], what: str, source: str) -> Turn:
    """A response object as the assistant's turn: its message items' texts joined by a newline, its function calls in order, its reasoning items read as nothing.

    Raises:
        RowShapeError: the output is absent or no list, an item no mapping, without a type or with a null one, or of a type the format does not define, named by its position.
    """

    texts = []
    calls = []
    output = typed(
        field_of(response, "output", what, source), list, f"{what}'s output", source
    )
    for index, raw in enumerate(output):
        where = f"{what} output item {index}"
        item = typed(raw, dict, where, source)
        kind = typed(
            field_of(item, "type", where, source), str, f"{where}'s type", source
        )
        if kind == REASONING:
            continue

        if kind == FUNCTION_CALL:
            calls.append(call_of(item, where, source))
        elif kind == MESSAGE:
            texts.append(message_text(item, where, source))
        else:
            raise RowShapeError(
                f"{source}: {where}: type is one the format does not define"
            )

    return ASSISTANT, "\n".join(texts), calls


def judged_content(content: object, what: str, source: str) -> object:
    """A record's content with its parts judged before the chat reader reads them.

    A text-bearing part must carry its text, a refusal part's refusal becomes its text, the model's
    refusal being its reply, an image, a file, an audio or a video part is left out, bearing no
    words, so the texts beside it join as the chat reader joins texts.

    A content that is no list is the chat reader's to judge.

    Raises:
        RowShapeError: a part is no mapping or lacks its type; a text-bearing part lacks its text or holds it null; a refusal part lacks its refusal; a part is of a type outside the format, by the part's position.
    """

    if not isinstance(content, list):
        return content

    parts = []
    for index, raw in enumerate(content):
        where = f"{what} part {index}"
        part = typed(raw, dict, where, source)
        kind = typed(
            field_of(part, "type", where, source), str, f"{where}'s type", source
        )
        if kind in TEXT_PARTS:
            typed(field_of(part, "text", where, source), str, f"{where}'s text", source)
            parts.append(part)
        elif kind == REFUSAL:
            words = field_of(part, REFUSAL, where, source)
            parts.append(
                {**part, "text": typed(words, str, f"{where}'s refusal", source)}
            )
        elif kind not in WORDLESS_PARTS:
            raise RowShapeError(
                f"{source}: {where}: type is one the format does not define"
            )

    return parts


def words_of(content: object) -> str:
    """An admitted item's content or output as its words: the text itself, or its worded parts' words joined by a newline, the SDK's other parts, bearing no words, read as nothing."""

    if isinstance(content, str):
        return content

    words: list[str] = []
    if not isinstance(content, list):
        return ""

    for part in content:
        if not isinstance(part, dict):
            continue

        key = WORDED_PARTS.get(part.get("type"))
        text = part.get(key) if key is not None else None
        if isinstance(text, str):
            words.append(text)

    return "\n".join(words)


def turn_of(raw: object, what: str, source: str) -> Turn:
    """One item of the list as a turn: its role, its text, each call's name and arguments as the source gave them, and the kind the chat reader marks on a record beyond its role.

    A function call's output is a tool turn of its output text, present and never null; a function
    call is the assistant's turn of that one call; a record with a role goes through the chat
    reader, its content parts judged first; a response object, by its object field, is the
    assistant's turn.

    Raises:
        RowShapeError: the item is no mapping, lacks a field the format writes, or is of a kind the format does not define.
    """

    item = typed(raw, dict, what, source)
    if item.get("type") == CALL_OUTPUT:
        output = typed(
            field_of(item, "output", what, source), str, f"{what}'s output", source
        )
        return TOOL, output, []

    if item.get("type") == FUNCTION_CALL:
        return ASSISTANT, "", [call_of(item, what, source)]

    if "role" in item:
        record = dict(item)
        if "content" in record:
            record["content"] = judged_content(record["content"], what, source)
        return record_turn(record, what, source)

    if item.get("object") == RESPONSE:
        return response_turn(item, what, source)

    raise RowShapeError(
        f"{source}: {what} is an item of a kind the format does not define"
    )


def turns_in(items: object, what: str, source: str) -> list[Turn]:
    """The list's items as turns, in order, refused by name unless it is a list of items of this shape."""

    return [
        turn_of(item, f"{what} message {index}", source)
        for index, item in enumerate(typed(items, list, what, source))
    ]


def admitted_item(
    item: dict[str, object], where: str, source: str
) -> dict[str, object]:
    """The item held to the SDK's own input item model, or, an assistant message or a reasoning item outside it, to its stored form.

    A harness stores the API's output back into its input without the fields the API fills on its
    own, and the SDK's members mark those required; the stored form is the member with them
    optional, so the shapes admitted are the SDK's and the stored ones alone.

    Raises:
        RowShapeError: the item is outside the SDK's model and has no stored form, its type no text among them, or is outside it, by position and the one kind.
    """

    try:
        return admitted_data(INPUT_ITEM, item, where, INPUT_SHAPE, source)
    except RowShapeError:
        kind = item.get("type")
        stored = STORED_FORMS.get(kind) if isinstance(kind, str) else None
        if stored is None:
            raise

        return admitted_data(stored, item, where, INPUT_SHAPE, source)


def input_turns(
    items: object, what: str, source: str
) -> tuple[list[Turn], tuple[str, ...]]:
    """A request body's input items as turns, in order, and the kept run's problems.

    Each item is held to the SDK's own input item model first, or to its stored form, so what the
    API admits is exactly what the SDK admits and what a harness stores back, and an item outside
    both is refused by position and kind. The admitted item is then placed by the member its type
    names, never by the fields it carries: a message, in any of the API's four forms, goes through
    the chat reader with its worded parts' words as its content, a developer record the system
    turn; a function call is the assistant's turn of its call, a custom tool call the assistant's
    turn of its call with the input text the model wrote; either call's output a tool turn of its
    words; a reasoning item is the think block and an additional_tools item the tool definitions,
    nothing; every other member the SDK admits is nothing, with UNREAD_INPUT recorded once.

    Raises:
        RowShapeError: the item's type names a member the reader has not placed.
    """

    turns: list[Turn] = []
    unread = False
    for index, raw in enumerate(typed(items, list, what, source)):
        where = f"{what} item {index}"
        item = admitted_item(typed(raw, dict, where, source), where, source)
        kind = item.get("type")
        if kind is None:
            kind = MESSAGE if "role" in item else ITEM_REFERENCE

        if kind in WORDLESS_INPUT:
            continue

        if kind in (CALL_OUTPUT, CUSTOM_OUTPUT):
            turns.append((TOOL, words_of(item["output"]), []))
        elif kind == FUNCTION_CALL:
            turns.append((ASSISTANT, "", [call_of(item, where, source)]))
        elif kind == CUSTOM_CALL:
            name = nonempty(item["name"], f"{where}'s name", source)
            turns.append((ASSISTANT, "", [(name, item["input"])]))
        elif kind == MESSAGE:
            record = {**item, "content": words_of(item["content"])}
            turns.append(record_turn(record, where, source))
        elif kind in UNREAD_INPUT_KINDS:
            unread = True
        else:
            raise RowShapeError(
                f"{source}: {where} is an input item of a kind the reader has not placed"
            )

    return turns, (UNREAD_INPUT,) if unread else ()


def stop_of(response: object, what: str, source: str) -> tuple[str | None, str | None]:
    """The response's stop word in the house's stop form: its status, the Responses API's vocabulary the codex stop table reads, and incomplete_details.reason beside it where the response carries one.

    Both keys in every response object, the status never null, the details null unless the output
    was cut short.
    """

    document = typed(response, dict, what, source)
    status = typed(
        field_of(document, "status", what, source), str, f"{what}'s status", source
    )
    details = field_of(document, "incomplete_details", what, source)
    if details is None:
        return status, None

    where = f"{what}'s incomplete_details"
    reason = field_of(typed(details, dict, where, source), "reason", where, source)

    return status, typed(reason, str, f"{what}'s incomplete reason", source)

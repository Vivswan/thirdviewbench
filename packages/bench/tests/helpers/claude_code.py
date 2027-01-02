"""What the Claude Code format's test modules share: a session row of a kind, an assistant row as Claude Code writes one per block of a response, and the text and tool-result blocks, hand-written as the worker reads them."""


def entry(kind: str, content: object, **more: object) -> dict[str, object]:
    """A session row of the kind, its content under the message, the fields the format fixes beside them, and `more` on the row; no identity, which the driver mints."""

    return {
        "parentUuid": None,
        "isSidechain": False,
        "userType": "external",
        "type": kind,
        "message": {"role": kind, "content": content},
        **more,
    }


def reply(
    content: object, response: object, stop: object = None, **more: object
) -> dict[str, object]:
    """An assistant row whose message carries the response's id and stop reason, as Claude Code writes one row per block of a response."""

    row = entry("assistant", content, **more)
    row["message"] = {
        "id": response,
        "type": "message",
        "role": "assistant",
        "model": "example-model",
        "content": content,
        "stop_reason": stop,
    }

    return row


def text(words: object) -> dict[str, object]:
    """A text block."""

    return {"type": "text", "text": words}


def result(content: object) -> dict[str, object]:
    """A tool_result block answering the one call."""

    return {"type": "tool_result", "tool_use_id": "toolu-1", "content": content}

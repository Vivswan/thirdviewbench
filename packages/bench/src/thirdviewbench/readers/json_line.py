"""One JSON Lines file read as its readers read it: its lines by number under one of two rules, and each line by the standard parser with every refusal decided at the token.

The units file, an index and the input records go through lines_of, which skips a line of JSON
whitespace alone. A stored session log, the writer's own file, goes through every_line_of, which
skips nothing, since the writer leaves no blank line and one there is corruption. A byte order mark,
another encoding, a lone surrogate escape, a nesting, an integer or a numeral past the loader's
bounds, NaN or an infinity, and a key given twice in one object are each refused as the one kind
json_invalid, never as a Python exception, so no writer stores a null for a number, no value hides
behind a repeated key from a later rule, and no two inputs take one id. Each refusal is decided
where its token stands, by the loader's scan over the text for the depth, by the parser's hooks at
the number, the constant and the object as each is read, and by the escape as written in the text,
never by a walk over the parsed document. The document then goes under its contract through
validated().
"""

import re
from collections.abc import Iterator

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.readers.json_text import json_value

# The one kind a line that is no JSON is refused as, in the words every reader prints.
JSON_INVALID = "json_invalid"

# JSON's whitespace besides LF, the splitter: a line of these alone is blank to lines_of; a vertical tab or a form feed is not.
JSON_BLANK = b" \t\r"

# A surrogate's \u escape in the text, begun by an unescaped backslash: a high one with the low one that may follow it, or a low one on its own; the second group is empty for a high one left alone.
SURROGATE_ESCAPE = re.compile(
    r"(?<!\\)(?:\\\\)*\\u(d[89ab][0-9a-f]{2}|d[c-f][0-9a-f]{2})(?:\\u(d[c-f][0-9a-f]{2}))?",
    re.IGNORECASE,
)
HIGH_SURROGATE = re.compile(r"d[89ab]", re.IGNORECASE)


class JsonLineError(ValueError):
    """A line that is no JSON to pydantic's parser, named by kind alone."""

    def __init__(self) -> None:
        super().__init__(JSON_INVALID)


def every_line_of(data: bytes) -> Iterator[tuple[int, bytes]]:
    """Each line of a file the writer wrote itself, a stored session log, with its number from one: split on LF alone, as an editor counts, the empty line after a final LF dropped and nothing else skipped, so a blank line is no JSON at its number."""

    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()

    return enumerate(lines, 1)


def lines_of(data: bytes) -> Iterator[tuple[int, bytes]]:
    """Each line of the units file, an index or the input records that may hold a document, with its number: every_line_of's lines with a line of JSON whitespace alone, space, tab or CR, skipped and its number used up.

    A CRLF line keeps its CR, which the parser reads as whitespace. A line of any other bytes, a vertical
    tab, a form feed or a U+00A0 space alone among them, is yielded and is no JSON at its number.
    """

    for number, line in every_line_of(data):
        if line.strip(JSON_BLANK) == b"":
            continue

        yield number, line


def unrepeated(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """The object's pairs as a mapping, a key given twice refused where the object closes: a repeated key is the one way a value hides from a later rule, and the house's YAML reader refuses one too.

    Raises:
        JsonLineError: a key is given twice.
    """

    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise JsonLineError()

    return mapping


def lone_surrogate(text: str) -> bool:
    """Whether a surrogate escape in the text stands alone: a high one without the low one after it, or a low one by itself, since a high one before it would have taken it.

    A code point no writer can store, read where the escape is written, since the parser would
    keep it.
    """

    for match in SURROGATE_ESCAPE.finditer(text):
        high = HIGH_SURROGATE.match(match.group(1)) is not None
        if not high or match.group(2) is None:
            return True

    return False


def loaded_json(line: bytes | str) -> object:
    """The line's one JSON document, every refusal decided at the token.

    Raises:
        JsonLineError: the line is not UTF-8 or opens with a byte order mark, is no JSON to the parser or past the loader's bounds, holds a lone surrogate escape, NaN, an infinity or a numeral past the range, or gives a key twice in one object.
    """

    try:
        text = line.decode("utf-8") if isinstance(line, bytes) else line
    except UnicodeDecodeError:
        refuse(JsonLineError())

    if lone_surrogate(text):
        raise JsonLineError()

    try:
        return json_value(text, object_pairs_hook=unrepeated)
    except JsonLineError:
        raise
    except ValueError:
        refuse(JsonLineError())

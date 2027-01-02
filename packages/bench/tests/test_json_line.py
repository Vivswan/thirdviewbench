"""The two line rules of the JSON Lines readers, at their home: lines_of, shared by the units, index and records readers, skips a line of JSON whitespace alone; every_line_of, the stored log's, skips none, since the writer leaves no blank line.

The index reader's pins are in tests/test_root_layout.py (its whitespace) and tests/test_root_problems.py (its refused lines), the units reader's in tests/test_calibration.py.
parse_file and the stored log's reader, the survey's messages_of, are pinned here.
"""

from functools import partial
from pathlib import Path

import pytest

from thirdviewbench.contracts.build import Problem
from thirdviewbench.data.build.build.records import cut_kept, parse_file
from thirdviewbench.data.build.text.truncation import REFERENCE
from thirdviewbench.data.survey.sources.records import LogError, messages_of
from thirdviewbench.readers.json_line import (
    JsonLineError,
    every_line_of,
    lines_of,
    loaded_json,
)
from thirdviewbench.readers.json_text import DIGITS, NESTING
from thirdviewbench.workers import PACKAGE

# The build's own keep under the reference truncation, which parse_file reads every record through.
KEEP = partial(cut_kept, truncation=REFERENCE)

# The hand-written input records, four lines, which each shape below rewrites.
RECORDS = PACKAGE / "tests" / "data" / "root-build" / "records.jsonl"

# A two-turn log as the JSON Lines layout stored it, the same with a blank line between the turns, which no writer
# leaves, and a log of a blank line alone.
TWO_TURNS = (
    b'{"role":"user","text":"hi","tool_calls":[],"kind":"human","provenance":"recorded"}\n'
    b'{"role":"assistant","text":"hello","tool_calls":[],"kind":"assistant","provenance":"recorded"}\n'
)
GAPPED = TWO_TURNS.replace(b"\n", b"\n\n", 1)
BLANK_ONLY = b" \t\n"


def test_lines_of_skips_json_whitespace_lines_counts_them_and_yields_every_other_line() -> (
    None
):
    """The shared rule in one place: split on LF alone, so a CRLF line keeps its CR, and a line of JSON whitespace alone, space, tab or CR, skipped with its number used up.

    A line of a vertical tab, a form feed or a U+00A0 space alone is yielded at its number, where it is no JSON.
    """

    data = b'{"a": 1}\r\n \t\r\n\n\x0b\n\x0c\n' + "\u00a0\n".encode() + b'{"b": 2}\n'

    lines = list(lines_of(data))

    assert lines == [
        (1, b'{"a": 1}\r'),
        (4, b"\x0b"),
        (5, b"\x0c"),
        (6, "\u00a0".encode()),
        (7, b'{"b": 2}'),
    ]
    assert loaded_json(lines[0][1]) == {"a": 1}
    for _, line in lines[1:4]:
        with pytest.raises(JsonLineError):
            loaded_json(line)


def test_every_line_of_skips_nothing_but_the_empty_line_after_the_final_lf() -> None:
    """The strict rule in one place: a blank line keeps its number and is yielded, so a reader of the writer's own file refuses it as no JSON there; only the empty line a final LF leaves is no line."""

    assert list(every_line_of(b'{"a": 1}\r\n \t\n\n{"b": 2}\n')) == [
        (1, b'{"a": 1}\r'),
        (2, b" \t"),
        (3, b""),
        (4, b'{"b": 2}'),
    ]


@pytest.mark.parametrize(
    "content",
    [RECORDS.read_bytes().replace(b"\n", b"\r\n"), RECORDS.read_bytes() + b" \t\n\n"],
    ids=["CRLF endings", "blank lines after the last record"],
)
def test_parse_file_keeps_the_same_records_under_crlf_or_trailing_blank_lines(
    content: bytes, tmp_path: Path
) -> None:
    """The build's reader shares the rule: a CRLF ending and blank lines after the last record are no line's problem, and every record is kept at its number as from the committed file; a blank line was a not_a_record problem here once."""

    path = tmp_path / "records.jsonl"
    path.write_bytes(content)

    assert parse_file(path, KEEP) == parse_file(RECORDS, KEEP)


def test_parse_file_names_a_no_break_space_line_by_its_number_counting_the_blank_before_it(
    tmp_path: Path,
) -> None:
    """The same rule's other half at the build's reader: a line holding a U+00A0 space alone is one not_a_record problem, json_invalid, at its number, which counts the blank line before it; the records before both are kept."""

    path = tmp_path / "records.jsonl"
    path.write_bytes(RECORDS.read_bytes() + b"\n" + "\u00a0\n".encode())

    kept, problems = parse_file(path, KEEP)

    assert [one.line for one in kept] == [1, 2, 3, 4]
    assert problems == [
        Problem(
            line=6,
            source=None,
            source_id=None,
            name="not_a_record",
            detail="json_invalid",
        )
    ]


@pytest.mark.parametrize(
    ("data", "line"),
    [(BLANK_ONLY, 1), (GAPPED, 2)],
    ids=["a blank line alone", "a blank line between two turns"],
)
def test_a_stored_log_with_a_blank_line_is_no_log_to_the_check(
    data: bytes, line: int
) -> None:
    """The stored log keeps the strict rule: messages_of, the survey's stored log reader, refuses a blank line as json_invalid at its number, where the shared rule would skip it.

    The control, two turns with no blank line, reads whole.
    """

    with pytest.raises(LogError, match=f"line {line}: json_invalid"):
        messages_of(data)

    assert [message.role for message in messages_of(TWO_TURNS)] == ["user", "assistant"]


@pytest.mark.parametrize(
    "line",
    [b"NaN", b"Infinity", b"-Infinity", b"1e309", b'{"a": [1, NaN]}', b'{"a": 1e309}'],
    ids=[
        "NaN",
        "Infinity",
        "negative Infinity",
        "a numeral past the range",
        "NaN nested",
        "the range nested",
    ],
)
def test_a_number_json_cannot_write_back_is_refused_as_no_json(line: bytes) -> None:
    """NaN, an infinity, or a numeral the parser can only read as one, would be stored as null by every writer: the loader refuses the line as the one kind, wherever it is in the document, and every reader through it inherits the rule."""

    with pytest.raises(JsonLineError):
        loaded_json(line)

    assert loaded_json(b'{"a": 1.5, "b": [2, 3.25]}') == {"a": 1.5, "b": [2, 3.25]}


@pytest.mark.parametrize(
    "line",
    [
        b'{"x":1e309,"x":0}',
        b'{"x":NaN,"x":0}',
        b'{"x":0,"x":1e309}',
        b'{"a":{"x":Infinity},"a":{}}',
        b'{"x":0,"x":1}',
        b'{"a":{"x":0,"x":1}}',
    ],
    ids=[
        "an overflow behind a repeated key",
        "a NaN behind a repeated key",
        "an overflow after a repeated key",
        "an infinity in an object a repeated key replaces",
        "a repeated key with finite values",
        "a repeated key nested",
    ],
)
def test_a_repeated_key_and_any_number_it_would_hide_are_refused_as_no_json(
    line: bytes,
) -> None:
    """A key given twice lets the first value vanish behind the second before any rule after the parse could see it: the loader refuses the repeated key itself, and an overflow or a NaN under either key is refused where it stands, so no walk is needed.

    Without this {"x":1e309,"x":0} read as {"x": 0}, and a tree answer hid an overflow the same way.
    """

    with pytest.raises(JsonLineError):
        loaded_json(line)

    assert loaded_json(b'{"x":0,"y":{"x":1}}') == {"x": 0, "y": {"x": 1}}


@pytest.mark.parametrize(
    ("line", "refused"),
    [
        (b'"\\ud800"', True),
        (b'"\\udc00"', True),
        (b'{"\\ud83d\\ude00": "\\\\ud800"}', False),
        (b'"\\uD83D\\uDE00 \\\\\\ud800"', True),
    ],
    ids=[
        "a high surrogate alone",
        "a low surrogate alone",
        "a pair as a key and an escaped backslash before plain text",
        "a pair then a lone one after an escaped backslash",
    ],
)
def test_a_lone_surrogate_escape_is_refused_where_it_is_written(
    line: bytes, refused: bool
) -> None:
    """A surrogate escape without its partner is a code point no writer can store: the loader refuses it where the escape is written, while a proper pair and an escaped backslash followed by the letters pass.

    Without this the standard parser kept the lone code point.
    """

    if refused:
        with pytest.raises(JsonLineError):
            loaded_json(line)
    else:
        assert loaded_json(line) == {"\U0001f600": "\\ud800"}


@pytest.mark.parametrize(
    "line",
    [b"[" * (NESTING + 1) + b"]" * (NESTING + 1), b"1" * (DIGITS + 1)],
    ids=["nested past the bound", "an integer past the digits"],
)
def test_a_line_past_the_loader_s_bounds_is_refused_as_no_json_on_every_interpreter(
    line: bytes,
) -> None:
    """A line nested past NESTING levels or holding an integer past DIGITS digits is json_invalid under the loader's bounds, and one at the bound reads.

    json's own limits refused the first on CPython 3.13 alone and the second by the interpreter's
    digit setting.
    """

    with pytest.raises(JsonLineError):
        loaded_json(line)

    assert loaded_json(b"[" * NESTING + b"]" * NESTING) is not None

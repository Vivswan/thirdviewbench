"""The survey's side of the JSON loader: a refusal names the source, the place and the kind and never the text, the streamed array holds the same bound, the shape tag reads the same on every interpreter, and rendered takes a value the loader admits.

What would drift silently: a dataset's text can hold anything, and before the loader a 10,000-deep
text crashed through a public adapter on CPython 3.13 and parsed on 3.14, so the same stored set
read differently per interpreter. The number helper every adapter reads a figure through is
held here too: a finite number, never a flag.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.survey import PINNED

from thirdviewbench.data.survey.rules.filters import is_json_value
from thirdviewbench.data.survey.sources.formats import json_files, jsonl, otel_genai
from thirdviewbench.data.survey.sources.records import (
    RowShapeError,
    number,
    parsed_json,
    rendered,
)
from thirdviewbench.readers.json_text import (
    DIGITS,
    LONG_INTEGER,
    MALFORMED,
    NESTED,
    NESTING,
)
from thirdviewbench.testing import reading

SOURCE = "example-source"

# A path-shaped text a dataset's JSON may hold where a value belongs: no refusal below carries it.
PLANTED = "/listed/user/path/traj-42"


def nested(levels: int, inner: str = "1") -> str:
    """A JSON array nested `levels` deep around `inner`."""

    return "[" * levels + inner + "]" * levels


def deep_value(levels: int, leaf: object, key: str | None = None) -> object:
    """`leaf` under `levels` containers: mappings under `key` when one is given, lists otherwise."""

    value = leaf
    for _ in range(levels):
        value = [value] if key is None else {key: value}

    return value


def chain_of(error: BaseException) -> list[str]:
    """The texts of the error and of every cause and context behind it."""

    texts = []
    seen: BaseException | None = error
    while seen is not None:
        texts.append(str(seen))
        seen = seen.__cause__ or seen.__context__

    return texts


def refused(read: Callable[[], object], line: str) -> None:
    """read() raises a ValueError whose whole text is `line`, the planted path on no line of it or of the errors behind it."""

    with pytest.raises(ValueError, match=f"^{re.escape(line)}$") as error:
        read()

    assert all(PLANTED not in text for text in chain_of(error.value))


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        (nested(NESTING + 1, json.dumps(PLANTED)), NESTED),
        (f'["{PLANTED}", {"1" * (DIGITS + 1)}]', LONG_INTEGER),
        (f'["{PLANTED}", NaN]', MALFORMED),
        (f'["{PLANTED}"', MALFORMED),
    ],
    ids=["deep", "long-integer", "nan", "cut"],
)
def test_a_refusal_names_the_source_the_place_and_the_kind_never_the_text(
    text: str, kind: str
) -> None:
    """A path planted in the text stands in no refusal of the seam, nor behind it as a cause, through parsed_json, the JSON line reader by its byte, and the span reader by its line."""

    refused(
        lambda: parsed_json(text, "row 3 trajectory", SOURCE),
        f"{SOURCE}: row 3 trajectory: {kind}",
    )
    refused(
        lambda: jsonl.parsed(
            reading(
                PINNED,
            ),
            23,
            text.encode("utf-8"),
        ),
        f"the line at byte 23: {kind}",
    )
    refused(
        lambda: otel_genai.span_at(
            reading(
                PINNED,
            ),
            2,
            text.encode("utf-8"),
        ),
        f"line 2: {kind}",
    )


def test_the_planted_path_check_fails_on_a_line_that_carries_it() -> None:
    """The positive control of the leak check: a refusal carrying the planted path fails it."""

    def leaking() -> None:
        raise RowShapeError(f"{SOURCE}: {PLANTED}")

    with pytest.raises(AssertionError):
        refused(leaking, f"{SOURCE}: {PLANTED}")


def test_a_span_s_arguments_past_the_bounds_are_refused_never_kept_as_text() -> None:
    """A span's tool arguments that are no JSON, NaN included, are the text as written, a JSON object is the object, and a text past the loader's bounds is refused by place and kind: kept as written it would hide a value the loader refuses."""

    assert otel_genai.arguments_of("not json", "span 1", SOURCE) == "not json"
    assert otel_genai.arguments_of("NaN", "span 1", SOURCE) == "NaN"
    assert otel_genai.arguments_of('{"a": 1}', "span 1", SOURCE) == {"a": 1}

    refused(
        lambda: otel_genai.arguments_of(
            nested(NESTING + 1, json.dumps(PLANTED)), "span 1", SOURCE
        ),
        f"{SOURCE}: span 1: {NESTED}",
    )


def test_the_streamed_array_holds_the_bound_counting_its_own_level(
    tmp_path: Path,
) -> None:
    """An array file streamed element by element is one document: an element NESTING - 1 deep reads, one NESTING deep is past the bound with the outer array counted, refused by the group's position and the kind, the path on no line."""

    within = tmp_path / "within.json"
    within.write_text("[" + nested(NESTING - 1) + "]")
    past = tmp_path / "past.json"
    past.write_text("[" + nested(NESTING, json.dumps(PLANTED)) + "]")

    assert list(
        json_files.elements_of(reading(PINNED, str(within)), str(within), "group 1")
    ) == [deep_value(NESTING - 1, 1)]
    refused(
        lambda: list(
            json_files.elements_of(reading(PINNED, str(past)), str(past), "group 1")
        ),
        f"group 1: {NESTED}",
    )


@pytest.mark.parametrize(
    ("element", "kind"),
    [("NaN", "malformed or cut JSON"), ("1" * (DIGITS + 1), "malformed or cut JSON")],
    ids=["nan", "long-integer"],
)
def test_the_streamed_array_s_refusal_carries_no_parser_words_behind_it(
    tmp_path: Path, element: str, kind: str
) -> None:
    """Yajl's error quotes an excerpt of the file, so the streamed array's refusal is raised outside the handler: the planted path beside a NaN or a 4,301-digit integer stands in no line and in no cause or context behind the refusal."""

    path = tmp_path / "streamed.json"
    path.write_text(f'["{PLANTED}", {element}]')

    refused(
        lambda: list(
            json_files.elements_of(reading(PINNED, str(path)), str(path), "group 1")
        ),
        f"group 1: {kind}",
    )


def test_a_reply_nested_past_the_bound_is_no_json_value_on_every_interpreter() -> None:
    """The shape tag followed the interpreter under json's own reading, which parsed a 10,000-deep reply on CPython 3.14 and not on 3.13; under the loader's bound a reply NESTING deep is one JSON value and one deeper is none."""

    assert (is_json_value(nested(NESTING)), is_json_value(nested(NESTING + 1))) == (
        True,
        False,
    )


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("plain", "plain"),
        (5, "5"),
        (None, "null"),
        (True, "true"),
        (2.5, "2.5"),
        ({"a": 1, "b": "x"}, "a=1, b=x"),
        ({"a": [1, {"b": 2}], "c": {}}, "a=1, b=2, c="),
        ([[], 1, [2, [3]]], ", 1, 2, 3"),
        ({"k": {"k": {"k": "v"}}}, "k=k=k=v"),
        (deep_value(NESTING, "v", "k"), "k=" * NESTING + "v"),
        (deep_value(NESTING, "v"), "v"),
    ],
    ids=[
        "string",
        "int",
        "null",
        "bool",
        "float",
        "mapping",
        "mixed",
        "lists",
        "keys-chained",
        "mappings-at-nesting",
        "lists-at-nesting",
    ],
)
def test_rendered_folds_a_value_the_loader_admits_without_recursion(
    value: object, text: str
) -> None:
    """The flat key=value text of a decoded value, an empty container an empty part, and a value NESTING levels deep rendered where a recursive fold met the interpreter's limit near 500 levels."""

    assert rendered(value) == text


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        (PLANTED, "str, not a number"),
        (True, "bool, not a number"),
        (None, "NoneType, not a number"),
        (float("inf"), "not finite"),
        (float("nan"), "not finite"),
    ],
    ids=["a text", "a flag", "null", "an infinity", "a NaN"],
)
def test_a_recorded_number_is_a_finite_number_and_never_a_flag_refused_by_kind_never_by_value(
    value: object, kind: str
) -> None:
    """A text, a flag, which Python counts as a number, a null and a float that is no finite number are each refused by the field and the kind, the value in no line.

    An integer and a finite float pass as they are, so every adapter reading a figure holds it
    to one rule.
    """

    with pytest.raises(RowShapeError, match=f"^{SOURCE}: score is {kind}$") as refused:
        number(value, "score", SOURCE)

    assert PLANTED not in str(refused.value)
    assert (number(3, "score", SOURCE), number(0.5, "score", SOURCE)) == (3, 0.5)

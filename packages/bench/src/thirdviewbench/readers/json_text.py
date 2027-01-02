"""One JSON text read under the repository's bounds, NESTING levels, DIGITS digits and float's range, the same on every interpreter: the depth read off the text before any parse, the digits and the range at the number by json's own hooks.

Every reader of untrusted JSON, a dataset's text, a model's reply, an operator's file or the tool's
own records, comes through json_value, and no decoder leaves the module: a caller's hooks ride on
json_value, so the depth scan runs before every parse. The loader is the tree's one json seam:
parsing is bounded here, and writing passes through as dumps and dump, JSONDecodeError beside
them, so the census that no other module under src imports json stays free of call analysis.
json's own limits follow the interpreter: its C scanner raises RecursionError first at depth 9,999
on CPython 3.13 and near 65,000 on 3.14, where the real thread stack is the guard, int reads at
most sys.get_int_max_str_digits digits, and float reads a numeral past its range as an infinity,
which pydantic's JSON writer stores back as null. The bounds are held here, and nothing stands on
those.

The depth is read off the text and never off the parsed value or by another parser. json keeps the
last of repeated keys, so a value under a repeated key is gone before any walk sees it; ijson's C
backend exits the process on a 4,301-digit integer beside 1,025 brackets, and its integers are
64-bit; orjson reads an integer past 64 bits as a double and, as a validator, refuses texts json
accepts. The scan is RFC 8259's lexical rule and refuses nothing of its own: the depth is the
running count of brackets and braces opened minus closed outside string literals, a string runs
from a quote to the next unescaped quote or the text's end, and a backslash takes exactly the one
character after it, every escape beginning that way. On every character json's scanner reads, its
own depth equals that count, so an admitted text keeps the scanner at or under NESTING and a
RecursionError cannot arise.
"""

import json as _json
import math
import re
from collections.abc import Callable
from functools import cache
from itertools import accumulate

from thirdviewbench.contracts.refusal import refuse

# The bounds every JSON text is read under, whatever the interpreter.
NESTING = 1024
DIGITS = 4300

# The kinds a text is refused as, each the tail of a place-and-kind line and never a word of the text.
NESTED = f"JSON nested past {NESTING} levels"
LONG_INTEGER = f"an integer past {DIGITS} digits"
INTERPRETER_INTEGER = "an integer past the interpreter's digit limit"
FLOAT_RANGE = "a number outside float's range"
MALFORMED = "malformed JSON"

# json's writers and its error class, passed through unchanged: what a module reaches of json that is no parse, imported from here so that no module but this one imports json.
dumps = _json.dumps
dump = _json.dump
JSONDecodeError = _json.JSONDecodeError

# A backslash with the one byte it takes, every escape beginning that way; dropped first, so the quotes left are the unescaped ones.
ESCAPES = re.compile(rb"\\.", re.DOTALL)

# Every byte but a quote, a bracket or a brace, deleted once the escapes are gone: what remains is the lexical rule's own alphabet.
NOISE = bytes(sorted(set(range(256)) - set(b'"[]{}')))

# Over what remains: a string literal from a quote to the next quote or the end, or one bracket or brace outside a literal, the named group.
TOKENS = re.compile(rb'"[^"]*(?:"|\Z)|(?P<bracket>[\[\]{}])')

# What a bracket or brace outside a literal does to the depth.
STEPS = {b"[": 1, b"{": 1, b"]": -1, b"}": -1}


class JSONTextError(ValueError):
    """A JSON text refused under the bounds, by its kind alone.

    Nested past NESTING levels; an integer past DIGITS digits, or past the interpreter's own lower
    limit; a number outside float's range; or NaN or an infinity, which RFC 8259 admits neither of,
    as malformed.
    """

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


def nesting_of(data: bytes) -> int:
    """The nesting of a JSON text's UTF-8 bytes by the lexical rule: the running count of brackets and braces opened minus closed outside string literals, at its highest; 0 for a text with no container.

    Three passes of C, the escapes dropped, the noise deleted, the remainder tokenized, since every
    escape and every bracket is one ASCII byte in UTF-8.
    """

    reduced = ESCAPES.sub(b"", data).translate(None, NOISE)
    brackets = (
        STEPS[token.group()]
        for token in TOKENS.finditer(reduced)
        if token.lastgroup == "bracket"
    )

    return max(accumulate(brackets), default=0)


def nested_past(text: str, levels: int) -> bool:
    """Whether the text's nesting exceeds `levels`: a text with at most `levels` opening brackets and braces in all, inside its strings too, is within them before any pass, every level opening with one; any other text is read by nesting_of."""

    data = text.encode("utf-8", "surrogatepass")
    if data.count(b"[") + data.count(b"{") <= levels:
        return False

    return nesting_of(data) > levels


def counted_int(numeral: str) -> int:
    """The parse_int hook: the integer, its digits counted before int reads them, so the bound decides and never the interpreter's.

    Raises:
        JSONTextError: more than DIGITS digits, or more than the interpreter reads where its own limit is set below DIGITS, each by its kind.
    """

    if len(numeral.lstrip("-")) > DIGITS:
        raise JSONTextError(LONG_INTEGER)

    try:
        return int(numeral)
    except ValueError:
        refuse(JSONTextError(INTERPRETER_INTEGER))


def finite_float(numeral: str) -> float:
    """The parse_float hook: the numeral as a float, refused when float reads it as an infinity, which no writer stores back but as null.

    Raises:
        JSONTextError: the numeral is outside float's range, by its kind.
    """

    value = float(numeral)
    if math.isinf(value):
        raise JSONTextError(FLOAT_RANGE)

    return value


def no_constant(word: str) -> object:
    """The parse_constant hook: NaN, Infinity and -Infinity refused as malformed, since RFC 8259 admits neither and no writer can store one back.

    Raises:
        JSONTextError: always.
    """

    del word
    raise JSONTextError(MALFORMED)


# The object_pairs_hook a caller may pass: json's pairs of one object, to whatever the caller makes of them.
type PairsHook = Callable[[list[tuple[str, object]]], object]


@cache
def _decoder(object_pairs_hook: PairsHook | None = None) -> _json.JSONDecoder:
    """Json's decoder under the bounds, the digit, the float and the constant hooks fixed and a caller's pairs hook beside them, one per hook and built once.

    Private: a decoder that left the module would parse without json_value's depth scan.
    """

    return _json.JSONDecoder(
        parse_int=counted_int,
        parse_float=finite_float,
        parse_constant=no_constant,
        object_pairs_hook=object_pairs_hook,
    )


def json_value(text: str, object_pairs_hook: PairsHook | None = None) -> object:
    """The text's one JSON value under the bounds, read by json's decoder with the loader's three hooks and a caller's pairs hook; the nesting is decided first, so a text past NESTING is nested whatever else it is.

    The line reader's refusal of a repeated key rides on its object_pairs_hook here, since no
    decoder leaves the module.

    Raises:
        JSONTextError: the text is nested past NESTING levels, holds an integer past DIGITS digits or past the interpreter's lower limit, a number outside float's range, or NaN or an infinity, each by its kind.
        json.JSONDecodeError: the text is no JSON to json's own parser, said by its words and the character, never the text.
    """

    if nested_past(text, NESTING):
        raise JSONTextError(NESTED)

    return _decoder(object_pairs_hook).decode(text)

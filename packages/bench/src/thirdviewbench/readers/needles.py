"""The typed needle file: one JSON object per line, its id, kind and value, as the privacy tooling writes it and every holder in the package reads it.

The kinds, an entry's id, the read that holds a file to the shape and narrows it to the kinds a
holder reads, and the match over a text. Every holder in the package reads the file through this
module, the draft's gate today, so the same entry has the same id everywhere and a hit is named by
kind and id, never by value.

The match is the privacy tooling's rule, its patterns ported one for one onto the regex package,
the one library here with a script property and a lookbehind of any length. An identifier, a
name, an email, a handle, a path or a host, is met as a whole token: no Latin letter or digit
touches its Latin edge, a combining mark belongs to the letter before it, a CJK neighbour is no
glue, and the m ending an ANSI colour code is no letter. A provenance phrase or a figure is met as
a substring. Every text is read in NFC, case-insensitive, as written and, where it holds
percent-encoding or source escapes, as decoded, each reading counted on its own.
"""

import hashlib
import unicodedata
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Annotated, Literal, get_args
from urllib.parse import unquote

import regex
from pydantic import StringConstraints

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.root import SHA256_HEX
from thirdviewbench.readers.json_line import JsonLineError, lines_of, loaded_json

# The flag every command takes the file by; one naming it otherwise hands its own to the reader.
NEEDLES = "--needles"

# The kinds an entry may carry, in the file's order, and the ones that name a person or a machine, met as whole tokens, in the same order.
NeedleKind = Literal["name", "email", "handle", "path", "host", "provenance", "figure"]
KINDS: tuple[NeedleKind, ...] = get_args(NeedleKind)
IDENTIFIER_KINDS: tuple[NeedleKind, ...] = ("name", "email", "handle", "path", "host")

# The kinds the store's scan reads unless --kinds names others: the identifiers and a figure, which no stored session or task may carry, and not provenance, whose phrases an agent transcript carries by nature.
STORE_KINDS: tuple[NeedleKind, ...] = (*IDENTIFIER_KINDS, "figure")

# How a line naming no kind is refused: the kinds listed, so the line says what the file knows.
NO_KIND = f"names no kind of {', '.join(KINDS)}"

# An entry's fields, in the file's order, and nothing else.
FIELDS = ("id", "kind", "value")

# An id: the sha256 over the kind, a line feed and the value, whole, the same on every machine; the anchored form is the figure pattern a record field carries.
NEEDLE_ID = SHA256_HEX
NeedleId = Annotated[str, StringConstraints(pattern=rf"^{NEEDLE_ID}$")]

# A value that is no one line.
LINE_BREAK = regex.compile(r"\r\n|\r|\n")

# A Latin letter or a digit, the characters that bound an identifier's edge, and a combining mark, which belongs to the letter before it.
LATIN_WORD = regex.compile(r"[\p{Script=Latin}\p{N}]")
MARK = regex.compile(r"\p{M}")

# Before an identifier's Latin edge: no Latin letter or digit, marks on it or not, unless that letter is the m ending an ANSI colour code behind its ESC, the raw byte or its ^[ spelling; after it: no Latin letter, digit or mark.
ANSI_BEFORE = r"(?<=(?-i:(?:\x1b|\^\[)\[[0-9;:]*m))"
BEFORE = rf"(?:(?<![\p{{Script=Latin}}\p{{N}}]\p{{M}}*)|{ANSI_BEFORE})"
AFTER = r"(?![\p{Script=Latin}\p{N}\p{M}])"

# A source or JSON escape, each consumed from its own backslash, so an escaped backslash is one escape and the letter after it none: a braced or four-digit \u, \x, an octal up to \377, or a one-letter escape.
ESCAPE = regex.compile(
    r"\\(?:u\{([0-9A-Fa-f]{1,6})\}|u([0-9A-Fa-f]{4})|x([0-9A-Fa-f]{2})"
    r"|([0-3][0-7]{2}|[0-7]{1,2})|([nrtfbvae\\\"'/]))"
)

# The character each one-letter escape spells.
LETTER_ESCAPES = {
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "f": "\f",
    "b": "\b",
    "v": "\v",
    "a": "\x07",
    "e": "\x1b",
    "\\": "\\",
    '"': '"',
    "'": "'",
    "/": "/",
}

# The last code point an escape may spell.
LAST_POINT = 0x10FFFF


@dataclass(frozen=True)
class Entry:
    """One needle: the id a hit names it by, the kind of thing it is, and the value to find, which no line ever carries."""

    id: NeedleId
    kind: NeedleKind
    value: str


def needle_id(kind: str, value: str) -> str:
    """The id of a kind and value, the same on every machine, so a hit named by it needs no copy of the file."""

    return hashlib.sha256(f"{kind}\n{value}".encode()).hexdigest()


def pattern_of(entry: Entry) -> regex.Pattern[str]:
    """The entry's pattern over a reading in NFC: its value, under Unicode case-insensitive matching, and for an identifier kind bounded at each Latin edge past any combining mark, so a login is never met inside a longer word."""

    value = unicodedata.normalize("NFC", entry.value)
    escaped = regex.escape(value)
    if entry.kind not in IDENTIFIER_KINDS:
        return regex.compile(escaped, regex.IGNORECASE)

    letters = [char for char in value if not MARK.fullmatch(char)]
    before = BEFORE if letters and LATIN_WORD.fullmatch(letters[0]) else ""
    after = AFTER if letters and LATIN_WORD.fullmatch(letters[-1]) else ""

    return regex.compile(f"{before}{escaped}{after}", regex.IGNORECASE)


def escape_decoded(text: str) -> str:
    """The text with its source and JSON escapes decoded, an escape no rule names left as written."""

    def spelled(match: regex.Match[str]) -> str:
        braced, four, hexed, octal, letter = match.groups()
        point = next((hex for hex in (braced, four, hexed) if hex is not None), None)
        if point is not None:
            code = int(point, 16)
            return match.group(0) if code > LAST_POINT else chr(code)

        if octal is not None:
            return chr(int(octal, 8))

        return LETTER_ESCAPES[letter]

    return ESCAPE.sub(spelled, text)


def readings(text: str) -> tuple[str, ...]:
    """The text as written and, when it holds percent-encoding or escapes, as decoded, each in NFC: a separator, a CJK letter or an identifier spelled that way is read as the character it spells, and an encoded Latin letter is glue as a plain one is."""

    texts = [text]
    if "%" in text:
        texts.append(unquote(text, errors="replace"))
    if "\\" in text:
        texts.append(escape_decoded(text))

    return tuple(
        dict.fromkeys(unicodedata.normalize("NFC", reading) for reading in texts)
    )


@dataclass(frozen=True)
class Needles:
    """The file as a holder reads it: the sha256 of its bytes, the one thing of it a report carries; the entries of the kinds read, in file order; and those kinds."""

    sha256: str
    entries: tuple[Entry, ...]
    kinds: frozenset[NeedleKind]

    @property
    def by_kind(self) -> dict[NeedleKind, tuple[Entry, ...]]:
        """The entries under each kind read, in the file's order of kinds, a kind with none under an empty tuple."""

        return {
            kind: tuple(entry for entry in self.entries if entry.kind == kind)
            for kind in KINDS
            if kind in self.kinds
        }

    @cached_property
    def patterns(self) -> tuple[tuple[Entry, regex.Pattern[str]], ...]:
        """Each entry with its pattern, built once on first use."""

        return tuple((entry, pattern_of(entry)) for entry in self.entries)

    def met_in(self, text: str) -> Entry | None:
        """The first entry met in the text's first reading that holds one, the readings in their order and the entries in the file's; None when no reading holds one."""

        for reading in readings(text):
            for entry, pattern in self.patterns:
                if pattern.search(reading):
                    return entry

        return None


@dataclass(frozen=True)
class Met:
    """What a text was met carrying, in the words every place says it by: `the needle <kind> <id>`, or `the endpoint's credential`; never the value, never a variable's name."""

    words: str


def met(text: str, needles: Needles | None, credentials: Collection[str]) -> Met | None:
    """The first thing `text` carries, a configured credential before a needle: a credential's value or its variable's name in any reading of the text, else the first needle entry met; None when it carries none, and under no needles none but a credential.

    The one check every kept or printed text passes: a maker's line, a row's strings at the
    row's maker, a held record's strings at its writer, a printed line at its printer. A
    credential is matched as written, case and all, as a key is and as its variable's name is
    spelled; the readings are the text's own forms, not a control-sequence-stripped one.
    """

    for reading in readings(text):
        if any(secret in reading for secret in credentials):
            return Met("the endpoint's credential")

    if needles is None:
        return None
    entry = needles.met_in(text)

    return None if entry is None else Met(f"the needle {entry.kind} {entry.id}")


def fields_fault(record: dict[object, object]) -> str | None:
    """Why the object has not an entry's fields, in fixed words, None when it has them: the three and no other."""

    if set(record) - set(FIELDS):
        return "carries a field no entry has"

    return next((f"has no {field}" for field in FIELDS if field not in record), None)


def values_fault(kind: object, value: object, id: object) -> str | None:
    """Why the three fields make no entry, in fixed words, None when they do: the kind one of KINDS, the value one non-empty line, the id its kind and value's; never a word of the fields' own."""

    if not isinstance(kind, str) or kind not in KINDS:
        return NO_KIND

    if not isinstance(value, str) or value == "":
        return "has no value"

    if LINE_BREAK.search(value):
        return "holds a line break in its value"

    if id != needle_id(kind, value):
        return "carries an id that is not its kind and value's"

    return None


def parsed(document: object) -> Entry | str:
    """The line's document as an entry, or why it is none in fixed words."""

    if not isinstance(document, dict):
        return "not a JSON object"

    fault = fields_fault(document)
    if fault is None:
        fault = values_fault(document["kind"], document["value"], document["id"])
    if fault is not None:
        return fault

    return Entry(document["id"], document["kind"], document["value"])


def entries_in(data: bytes, flag: str) -> Iterator[tuple[int, Entry]]:
    """Each line of the file's bytes as its entry with its number, a blank line skipped and its number used up.

    Raises:
        ValueError: a line that is no entry, by the flag, its number and the fault's kind, never its text.
    """

    for number, line in lines_of(data):
        try:
            document = loaded_json(line)
        except JsonLineError:
            refuse(
                ValueError(
                    f"{flag}: line {number}: not a needle entry: not a JSON object"
                )
            )

        match parsed(document):
            case Entry() as entry:
                yield number, entry
            case fault:
                raise ValueError(f"{flag}: line {number}: not a needle entry: {fault}")


def read_needles(
    path: Path, kinds: Collection[NeedleKind], flag: str = NEEDLES
) -> Needles:
    """The file at `path`, every line held to the shape and the entries of `kinds` kept, with the sha256 of its bytes.

    Raises:
        OSError: the file cannot be read; the caller places it at its flag.
        ValueError: a line that is no entry, or that repeats one, by the flag, its number and the fault's kind, never its text; or no entry of the kinds read, which would gate nothing.
    """

    data = path.read_bytes()
    entries: list[Entry] = []
    seen: dict[tuple[str, str], int] = {}
    for number, entry in entries_in(data, flag):
        earlier = seen.setdefault((entry.kind, entry.value), number)
        if earlier != number:
            raise ValueError(
                f"{flag}: line {number}: not a needle entry: repeats line {earlier}"
            )

        if entry.kind in kinds:
            entries.append(entry)

    if not entries:
        raise ValueError(f"{flag}: no entry of the kinds read")

    return Needles(hashlib.sha256(data).hexdigest(), tuple(entries), frozenset(kinds))

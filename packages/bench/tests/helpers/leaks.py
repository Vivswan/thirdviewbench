"""The composition shapes the leak scan's property is generated over, declared once for the module's own proof and the table's product pin.

A public URL before a form, a boundary and text after it, the form as written and percent-encoded,
a kind's severity by KIND_ORDER, and the bound a composition is held to.
"""

from collections.abc import Callable, Sequence
from urllib.parse import quote

from thirdviewbench.pack.leaks import (
    KIND_ORDER,
    OUTSIDE,
    Kind,
    parsed,
    readings,
    spans_of,
)

# PREFIXES: a public URL before a form: its authority, so the form stands as user information before an at sign, its path at the end and after a segment, a query value, the fragment
# and a Markdown link's target; a new place is one line here. A segment ending in a scheme character is no place: glued onto the form's scheme it is another scheme to the browser.
PREFIXES: list[tuple[str, str]] = [
    ("in-the-authority", "https://"),
    ("in-the-path", "https://example.com/"),
    ("in-the-path-after-a-segment", "https://example.com/a/"),
    ("in-a-query-value", "https://example.com/?next="),
    ("in-the-fragment", "https://example.com/#"),
    ("in-a-markdown-links-target", "[link](https://example.com/"),
]

# SUFFIXES: what follows a form: nothing, a segment, a public host after a closing parenthesis, a comma, a semicolon, a closing bracket, a double quote, an at sign or a Markdown emphasis mark,
# another query pair, and a word after an em dash or a right quotation mark, at which the house step ends a host; a new boundary is one line here.
SUFFIXES: list[tuple[str, str]] = [
    ("at-the-end", ""),
    ("before-a-segment", "/b"),
    ("before-a-parenthesis-and-a-host", ")example.org"),
    ("before-a-comma-and-a-host", ",example.org"),
    ("before-a-semicolon-and-a-host", ";example.org"),
    ("before-a-bracket-and-a-host", "]example.org"),
    ("before-a-double-quote-and-a-host", '"example.org'),
    ("before-an-at-sign-and-a-host", "@example.com/"),
    ("before-another-pair", "&lang=en"),
    ("before-emphasis-and-a-host", "**example.org"),
    ("before-an-em-dash-and-a-word", "\u2014here"),
    ("before-a-right-quotation-mark-and-a-word", "\u201dhere"),
]

# ENCODINGS: a form as written, and percent-encoded whole, as a URL carries another one in a query value or in its user information.
ENCODINGS: list[tuple[str, Callable[[str], str]]] = [
    ("as-written", lambda x: x),
    ("percent-encoded", lambda x: quote(x, safe="")),
]


def severity(kind: Kind | None) -> int:
    """A kind's place in KIND_ORDER, the gravest first, and one past the end for None, so every refusal is graver than a pass."""

    return len(KIND_ORDER) if kind is None else KIND_ORDER.index(kind)


def unreadable(glued: str) -> bool:
    """Whether the browser reads no URL from one of the candidates of `glued`, the form with its boundary glued on, over the readings: a host closed by `]`, the floor's evidence."""

    return any(
        parsed(reading[start:stop]) is None
        for reading in readings(glued)
        for start, stop in spans_of(reading)
    )


def held(found: Kind | None, kind: Kind, glued: str) -> bool:
    """Whether a composition's kind `found` meets the bound of the form's own `kind`: refused, at least as grave by severity, or at least as grave as outside the URL form where the browser reads no URL from a candidate of the glued form, the floor.

    A host closed by `]` is one the browser will not read, so the text is refused fail closed by
    whatever other candidate it holds, outside the URL form or a graver kind, never by the form's
    own and never by a path alone.
    """

    if found is None:
        return False

    if severity(found) <= severity(kind):
        return True

    return unreadable(glued) and severity(found) <= severity(OUTSIDE)


def compositions(
    rows: Sequence[tuple[str, str, Kind]],
    encodings: list[tuple[str, Callable[[str], str]]],
    suffixes: list[tuple[str, str]],
) -> list[tuple[str, str, Kind, str]]:
    """Every row after every prefix and before each suffix given, under each encoding given: the case's id, the composed text, the row's kind, the bound the composed text is held to, and the form with its suffix glued on, which the floor parses."""

    return [
        (
            f"{where}-{then}-{encoding}-{name}",
            prefix + encode(text) + suffix,
            kind,
            text + suffix,
        )
        for name, text, kind in rows
        for where, prefix in PREFIXES
        for then, suffix in suffixes
        for encoding, encode in encodings
    ]

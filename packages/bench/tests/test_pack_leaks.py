"""The leak scan under the URL form: the composition property, the span rule, the house step and the drive letters, each pinned by the kind the browser's reading gives.

The composition property is generated over FORMS and the helpers' PREFIXES, SUFFIXES and ENCODINGS,
one collected item per boundary, so a new form, a new place or a new boundary is one line and every
composition of it is a cell: a public URL before a leak form, a boundary and text after it, the form
as written and percent-encoded, is refused by a kind at least as grave as the form's own, or outside
the URL form where the browser will not read the composed candidate, a host closed by `]`. The forms
are the ones the parser refuses, a private host, a credential and a file URL, under a one-letter
scheme too, and a credential pair; never a bare path, which inside a public URL's path is the URL's
own, and no longer a drive letter before a public host, the host `example.com` to the browser. Each
form alone is pinned by its own kind first, the positive control of the property's bound, and a
composition of two public URLs is the negative control, failing the bound through the same
comparison.

The rest pins what the hand rules of rounds twenty-two to twenty-five read otherwise: where a span
ends and where a scheme token opens (SPANS), the house step over the parsed host (HOUSE_HOSTS) and
the texts it decides (HOSTS), and the drive letters (DRIVE_LETTERS).
"""

import time
from functools import partial

import pytest
from helpers.cells import checked_cells
from helpers.leaks import ENCODINGS, PREFIXES, SUFFIXES, compositions, held, severity

from thirdviewbench.pack.leaks import (
    OUTSIDE,
    Kind,
    house_host,
    leak_kind,
    readings,
    spans_of,
)

# FORMS: the leak forms a public URL may hold, each with the kind it is refused by alone: a private host by name, by address and under a one-letter scheme,
# a credential as user information, under a one-letter scheme and as a pair, a file URL with one and three slashes and the file root with one and three slashes.
FORMS: list[tuple[str, str, Kind]] = [
    ("a-loopback-name", "http://localhost:8000/a", "a private host"),
    ("a-bare-loopback-name", "http://localhost", "a private host"),
    ("a-loopback-address", "http://127.0.0.1/", "a private host"),
    ("a-loopback-name-under-a-one-letter-scheme", "x://localhost", "a private host"),
    ("a-loopback-name-under-a-drive-letter", "C://localhost/x", "a private host"),
    ("user-information", "https://user:pw@example.org/", "a credential"),
    (
        "user-information-under-a-one-letter-scheme",
        "x://user:pw@example.org/",
        "a credential",
    ),
    ("a-credential-pair", "token=" + "a" * 16, "a credential"),
    ("a-file-url-with-one-slash", "file:/etc/hosts", "a file URL"),
    ("a-file-url-with-three-slashes", "file:///etc/hosts", "a file URL"),
    ("the-file-root-with-one-slash", "file:/", "a file URL"),
    ("the-file-root-with-three-slashes", "file:///", "a file URL"),
]

# SPANS: where the form's candidates lie in a text: from a scheme token to the first whitespace or quote, every maximal token its own candidate, a host before its port and a scheme after a list's
# hyphen or number among them, a token inside a scheme none.
SPANS: list[tuple[str, str, list[str]]] = [
    (
        "a-nested-url-is-a-second-candidate",
        "https://example.com/http://localhost:8000/a",
        [
            "https://example.com/http://localhost:8000/a",
            "http://localhost:8000/a",
            "localhost:8000/a",
        ],
    ),
    (
        "a-span-runs-to-whitespace-through-a-closer-and-a-host",
        "[link](https://example.com/http://localhost)example.org next",
        [
            "https://example.com/http://localhost)example.org",
            "http://localhost)example.org",
        ],
    ),
    (
        "a-quote-ends-a-span",
        '{"url":"https://example.com","path":"/opt/example/config.json"}',
        ["https://example.com"],
    ),
    ("a-backquote-ends-a-span", "see `http://localhost` here", ["http://localhost"]),
    (
        "a-no-break-space-ends-a-span",
        "see http://example.com\u00a0here",
        ["http://example.com"],
    ),
    (
        "a-token-inside-a-scheme-is-none",
        "https://example.com/prefix-file:/",
        ["https://example.com/prefix-file:/", "prefix-file:/"],
    ),
    (
        "a-token-after-an-underscore-is-a-candidate",
        "__http://localhost__.example.org",
        ["http://localhost__.example.org"],
    ),
    (
        "a-token-after-a-colon-is-a-candidate",
        "example:file:///etc/hosts",
        ["example:file:///etc/hosts", "file:///etc/hosts"],
    ),
    (
        "a-host-and-port-is-a-token-of-its-own",
        "http://localhost:8000/a",
        ["http://localhost:8000/a", "localhost:8000/a"],
    ),
    (
        "a-token-after-a-lists-hyphen-is-a-candidate",
        "-http://localhost:8000",
        ["http://localhost:8000", "localhost:8000"],
    ),
    (
        "a-token-after-a-lists-number-is-a-candidate",
        "1.http://localhost",
        ["http://localhost"],
    ),
    (
        "a-token-after-a-hyphen-in-a-public-urls-path-is-a-candidate",
        "https://example.com/-http://localhost",
        ["https://example.com/-http://localhost", "http://localhost"],
    ),
]

# HOUSE_HOSTS: the parser's hostname and the host the house step reads from it: an address literal as it is; the host mapped whole before it is split, so a full-width or ideographic period is a
# period; a label read whole, its context code point in its context and a percent-encoded or upper-case letter decoded and mapped; and a host ended at the first code point IDNA2008 does not admit,
# empty when that is the first.
HOUSE_HOSTS: list[tuple[str, str, str]] = [
    ("a-public-name", "example.com", "example.com"),
    ("an-address-literal", "[::1]", "[::1]"),
    ("an-address-before-a-closer", "127.0.0.1)", "127.0.0.1"),
    ("a-name-before-emphasis-and-a-name", "localhost**example.org", "localhost"),
    ("a-name-before-a-closer-and-a-name", "localhost)example.org", "localhost"),
    ("a-name-before-a-comma", "example.com,", "example.com"),
    ("an-em-dash-and-a-word-as-punycode", "example.xn--comhere-416c", "example.com"),
    ("a-right-quotation-mark-as-punycode", "xn--localhost-tc0e", "localhost"),
    ("a-greek-question-mark-as-a-semicolon", "example.com;here", "example.com"),
    ("a-zero-width-space-gone", "example.comhere", "example.comhere"),
    ("an-underscore-after-a-name", "localhost__.example.org", "localhost"),
    ("an-underscore-inside-a-label", "my_site.example.com", "my"),
    ("two-leading-underscores", "__service.local", ""),
    ("a-snowman-as-punycode", "xn--n3h", ""),
    ("an-opaque-host-in-upper-case", "Users", "users"),
    (
        "an-opaque-host-percent-encoded",
        "b%C3%BCcher.example.com",
        "b\u00fccher.example.com",
    ),
    (
        "an-internationalized-name-as-punycode",
        "xn--bcher-kva.example.com",
        "b\u00fccher.example.com",
    ),
    (
        "a-middle-dot-between-two-l-as-punycode",
        "example.xn--pll-mga.local",
        "example.pl\u00b7l.local",
    ),
    ("a-middle-dot-out-of-context", "xn--ab-0ea.example.com", "a"),
    ("a-trailing-hyphen", "example.com-", "example.com-"),
    ("a-trailing-period", "example.com.", "example.com."),
    (
        "an-ideographic-period-in-an-opaque-host",
        "example.com%E3%80%82local",
        "example.com.local",
    ),
    (
        "a-fullwidth-period-in-an-opaque-host",
        "example.com%EF%BC%8Elocal",
        "example.com.local",
    ),
    (
        "a-halfwidth-ideographic-period-in-an-opaque-host",
        "example.com%EF%BD%A1local",
        "example.com.local",
    ),
    (
        "an-ideographic-period-inside-a-public-name",
        "example%E3%80%82com",
        "example.com",
    ),
]

# HOSTS: the texts the house step decides, each with the kind the browser's reading gives under it: a word glued to a public host by a code point IDNA2008 disallows is prose and the URL passes;
# one glued by a code point the browser drops, a zero-width space, is one host, unregistrable, refused; a bold or struck private host is the private host; a symbol or an underscore opening a host
# leaves none, refused; a middle dot between two l is a letter in its context; a percent-encoded letter is its letter; the step's one known miss, a registrable name glued to a private one by an underscore, is recorded.
HOSTS: list[tuple[str, str, Kind | None]] = [
    (
        "an-em-dash-and-a-word-after-a-public-host",
        "see https://example.com\u2014here",
        None,
    ),
    (
        "a-right-quotation-mark-and-a-word-after-a-public-host",
        "see https://example.com\u201dhere",
        None,
    ),
    (
        "the-greek-question-mark-and-a-word-after-a-public-host",
        "see https://example.com\u037ehere",
        None,
    ),
    (
        "a-zero-width-space-and-a-word-after-a-public-host",
        "see https://example.com\u200bhere",
        "a private host",
    ),
    (
        "a-closer-and-a-public-host-after-a-public-host",
        "https://example.com)example.org",
        None,
    ),
    (
        "an-em-dash-and-a-word-after-a-loopback-name",
        "http://localhost\u2014here",
        "a private host",
    ),
    (
        "emphasis-and-a-public-host-after-a-loopback-name",
        "**http://localhost**example.org",
        "a private host",
    ),
    (
        "underscores-and-a-public-host-after-a-loopback-name",
        "__http://localhost__.example.org",
        "a private host",
    ),
    (
        "a-closer-and-a-public-host-after-a-loopback-name",
        "http://localhost)example.org",
        "a private host",
    ),
    ("a-closer-and-an-at-sign-after-a-loopback-name", "http://localhost)@", OUTSIDE),
    ("an-internationalized-public-host", "https://b\u00fccher.example.com/", None),
    (
        "an-internationalized-public-host-in-upper-case",
        "https://B\u00dcCHER.example.com/",
        None,
    ),
    (
        "an-internationalized-public-host-percent-encoded",
        "https://b%C3%BCcher.example.com/",
        None,
    ),
    ("a-percent-encoded-letter-in-a-public-host", "https://exa%6dple.com/", None),
    (
        "a-middle-dot-between-two-l-in-a-public-host",
        "https://l\u00b7l.example.com/",
        None,
    ),
    (
        "a-middle-dot-between-two-l-in-a-local-host",
        "http://example.pl\u00b7l.local",
        "a private host",
    ),
    ("a-trailing-hyphen-after-a-public-host", "http://example.com-", "a private host"),
    ("a-soft-hyphen-inside-a-public-host", "http://exam\u00adple.com/", None),
    ("two-cjk-letters-as-a-host", "http://\u4f8b\u5b50", "a private host"),
    ("two-hebrew-letters-as-a-host", "http://\u05d0\u05d1", "a private host"),
    ("a-snowman-host", "http://\u2603", "a private host"),
    ("a-snowman-host-under-local", "http://\u2603.local", "a private host"),
    ("a-single-label-host", "http://intranet/", "a private host"),
    ("a-host-under-a-corporate-suffix", "https://myhost.corp/", "a private host"),
    (
        "an-underscore-host-under-a-public-suffix",
        "https://my_site.example.com/",
        "a private host",
    ),
    (
        "two-leading-underscores-in-a-local-host",
        "http://__service.local/",
        "a private host",
    ),
    (
        "a-loopback-name-before-a-comma-and-a-public-host",
        "https://localhost,example.com/",
        "a private host",
    ),
    # Round twenty-six's read: the labels were split before the mapping, so the opaque host `example.com`, an ideographic period and `local` read as `example.com` and the local host packed.
    (
        "an-ideographic-period-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com\u3002local/",
        "a private host",
    ),
    (
        "an-ideographic-period-inside-a-public-host-under-a-one-letter-scheme",
        "x://example\u3002com/",
        None,
    ),
    # The step's known miss, recorded: the registrable name before the underscore is the host read, and the browser connects to the whole.
    (
        "a-registrable-name-glued-to-a-local-one-by-underscores",
        "http://example.com__app.local/",
        None,
    ),
]

# DRIVE_LETTERS: a one-letter scheme with one separator is a URL with no host to the parser, prose there, and a drive path to the shell; before a doubled slash it is scheme and host to the browser,
# a public host packing and a private one refused, whatever the shell would read; a drive letter with nothing after its slashes has no host and is the shell's drive path.
DRIVE_LETTERS: list[tuple[str, str, Kind | None]] = [
    ("a-drive-path-with-a-forward-slash", "C:/Users/example/notes.txt", "a path"),
    ("a-drive-path-with-backslashes", "C:\\Users\\example\\notes.txt", "a path"),
    ("a-lower-case-drive-path-with-one-slash", "x:/localhost", "a path"),
    ("a-drive-letter-before-a-public-host", "C://example.com/notes.txt", None),
    (
        "a-drive-letter-before-a-public-host-and-a-folder",
        "D://example.org/folder/data.txt",
        None,
    ),
    (
        "a-drive-letter-before-a-doubled-slash",
        "C://Users/example/notes.txt",
        "a private host",
    ),
    ("a-drive-letter-before-a-loopback-name", "C://localhost/x", "a private host"),
    ("a-one-letter-scheme-before-a-doubled-slash", "x://localhost", "a private host"),
    ("a-drive-letter-with-nothing-after-its-slashes", "Z://", "a path"),
]


@pytest.mark.parametrize(
    ("text", "kind"),
    [(text, kind) for _, text, kind in FORMS],
    ids=[name for name, _, _ in FORMS],
)
def test_each_form_alone_is_refused_by_its_own_kind(text: str, kind: Kind) -> None:
    """The property's bound, pinned: each form alone is refused by the kind its row names, so a composition is held to a measured kind and never to a pass."""

    assert leak_kind(text) == kind


def held_as(text: str, kind: Kind, candidate: str) -> None:
    """One composition against the bound: the text's kind holds the form's own, or the floor's where the browser reads no URL from the glued candidate."""

    assert held(leak_kind(text), kind, candidate)


@pytest.mark.parametrize(
    ("then", "suffix"), SUFFIXES, ids=[then for then, _ in SUFFIXES]
)
def test_a_public_url_holding_a_form_is_refused_at_least_as_gravely(
    then: str, suffix: str
) -> None:
    """The composition property, one item per boundary: every form after every prefix under each encoding, the composed text refused at least as gravely as the form alone.

    At least the held form's own kind by KIND_ORDER, or at least as grave as outside the URL form
    where the browser reads no URL from the glued form's candidates. Every scheme token at a boundary is a whole-span candidate and the gravest kind names the text,
    so `https://example.com/http://localhost:8000/a`, round twenty-two's leak, is a private host
    whatever its outer URL; a loopback closed by `]` is a host the browser will not read, and the
    text is refused fail closed by whatever else it holds.
    """

    checked_cells(
        (cell, partial(held_as, text, kind, candidate))
        for cell, text, kind, candidate in compositions(
            FORMS, ENCODINGS, [(then, suffix)]
        )
    )


def test_a_long_word_with_no_colon_is_scanned_in_one_pass() -> None:
    """The span finder over a 32,768-letter word, a hex or base64 token a reply may hold, consumes the run once: no span and under ten milliseconds, where a scan restarting at every letter took 730 ms, round twenty-six's read."""

    word = "a" * 32768
    started = time.perf_counter()
    spans = list(spans_of(word))
    taken = time.perf_counter() - started

    assert spans == []
    assert taken < 0.01


def test_the_bound_fails_on_a_public_url_holding_a_public_url() -> None:
    """The negative control: a public URL holding a public URL packs, and held to a private host's kind it fails the property's comparison, whether or not the browser reads the glued candidate."""

    composed = PREFIXES[1][1] + "https://docs.example.com/guide"

    assert leak_kind(composed) is None
    assert severity(leak_kind(composed)) > severity("a private host")
    assert not held(
        leak_kind(composed), "a private host", "https://docs.example.com/guide"
    )
    assert not held(leak_kind(composed), "a private host", "http://localhost]")


@pytest.mark.parametrize(
    ("text", "candidates"),
    [(text, candidates) for _, text, candidates in SPANS],
    ids=[name for name, _, _ in SPANS],
)
def test_a_candidate_runs_from_a_scheme_token_to_whitespace_or_a_quote(
    text: str, candidates: list[str]
) -> None:
    """The span rule as SPANS pins it over the text as written: the candidates handed whole to the parser, in order, no peel and no cut inside one.

    Before the form, the span was cut at a closer, a comma, a Markdown delimiter or a character
    outside the URL characters, and each cut lost a craft; a token inside a scheme, `file:` in
    `prefix-file:`, opened a candidate the browser never reads; round twenty-six's read found a
    lookbehind on every scheme character dropping a scheme after a list's hyphen or number.
    """

    reading = readings(text)[0]

    assert [reading[start:stop] for start, stop in spans_of(reading)] == candidates


@pytest.mark.parametrize(
    ("hostname", "host"),
    [(hostname, host) for _, hostname, host in HOUSE_HOSTS],
    ids=[name for name, _, _ in HOUSE_HOSTS],
)
def test_the_house_step_ends_a_host_at_the_first_code_point_idna2008_disallows(
    hostname: str, host: str
) -> None:
    """The house step over the parser's hostname, as HOUSE_HOSTS pins it: the labels decoded and mapped as the browser maps them, read whole by the idna library's IDNA2008 tables, and the host ended at the first disallowed code point.

    Rounds twenty-four and twenty-five judged labels incomplete, character by character in the raw
    text; the step judges the parsed label whole, so a context code point and a percent-encoded
    letter are read in their label.
    """

    assert house_host(hostname) == host


@pytest.mark.parametrize(
    ("text", "kind"),
    [(text, kind) for _, text, kind in HOSTS],
    ids=[name for name, _, _ in HOSTS],
)
def test_a_text_is_refused_by_the_kind_the_houses_host_gives(
    text: str, kind: Kind | None
) -> None:
    """The texts the house step decides, by the kind the browser's reading gives under it: a bold loopback is refused and a glued em dash passes, the hub's reason that the house fails closed on leaks before it fails closed on prose.

    Before the step, under the form alone, `**http://localhost**example.org` was the public host
    `localhost**example.org` and `see https://example.com` with an em dash and `here` the private
    host `example.xn--comhere-416c`.
    """

    assert leak_kind(text) == kind


@pytest.mark.parametrize(
    ("text", "kind"),
    [(text, kind) for _, text, kind in DRIVE_LETTERS],
    ids=[name for name, _, _ in DRIVE_LETTERS],
)
def test_a_drive_letter_is_the_browsers_scheme_before_a_doubled_slash_and_a_path_before_one(
    text: str, kind: Kind | None
) -> None:
    """The drive letters as DRIVE_LETTERS pins them: one separator a path, the parser reading no host; a doubled slash the browser's URL, `C://Users/example/notes.txt` the private host `Users` and `C://example.com/notes.txt` the public `example.com`.

    Before the form the drive letter carried the shell's reading beside the browser's and
    `C://example.com/notes.txt` was a path; the browser is the one reader of a URL.
    """

    assert leak_kind(text) == kind

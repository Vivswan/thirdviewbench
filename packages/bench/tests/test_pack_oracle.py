"""The URL oracle: per named case of rounds fourteen to twenty-six, what the render worker's Chromium parses, ada-url's reading beside it, equal on every row, the house's host beside both, and the kind the text is refused by.

ORACLE's Chromium columns are copied by hand from the output of packages/bench/tests/helpers/url-oracle.mts,
`new URL(text)` evaluated in the bootstrap's Chromium over the table's candidates, no page loaded
and no network:

    uv run --no-sync python -c "import json, sys; sys.path.insert(0, 'packages/bench/tests');
    from test_pack_oracle import ORACLE; print(json.dumps([row[2] for row in ORACLE]))"
    | bun packages/bench/tests/helpers/url-oracle.mts

Chromium 161.0.8219.4 read the rows below. The two parsers agree on every row: the same href and
hostname, or, in a special scheme's hostname alone, Chromium's %2A for an asterisk ada-url keeps
(`localhost%2A%2Aexample.org`), one host either way and the one host character it encodes. Measured over every text of the leak tables and their
compositions, that is the one difference the rows hold; three more stand outside them and are the
lead's: Chromium reads a space in a special host, percent-encoded (`example%20app.local`) or a
no-break space mapped to one, as %20 where the standard and ada-url throw; it reads `http://[::1]`
followed by a zero-width space, a word joiner or a byte order mark where ada-url throws; and it
serializes `file:////b` as `file:///b` where ada-url keeps the slashes. A row where the two
disagree is a finding to the lead, never a departure; the rows where the house's host differs from
the parser's are the disallowed-code-point rows, the house step's own work.
"""

import ada_url
import pytest

from thirdviewbench.pack.leaks import (
    Kind,
    gravest,
    leak_kind,
    parsed,
    readings,
    spans_of,
    urls_in,
)

# What the Chromium columns hold where `new URL` threw.
THROWS = "throws"

# SPECIAL: the standard's special schemes, in whose hostname Chromium 161 writes an asterisk as %2A where ada-url keeps it, the one serialization difference the oracle admits; an opaque host keeps the asterisk in both.
SPECIAL = ("http:", "https:", "ws:", "wss:", "ftp:", "file:")

# ORACLE: per named case, the text as the archive would hold it, the candidate the form decided it by, Chromium's href and hostname of that candidate or THROWS, the house's host read from the
# parser's, and the kind. Rounds twenty-two to twenty-six's crafts first, then the earlier rounds' pins.
ORACLE: list[tuple[str, str, str, str, str, str, Kind | None]] = [
    (
        "a-loopback-url-in-a-public-urls-path",
        "https://example.com/http://localhost:8000/a",
        "http://localhost:8000/a",
        "http://localhost:8000/a",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "a-user-information-url-in-a-public-urls-path",
        "https://example.com/https://user:pw@example.org/",
        "https://user:pw@example.org/",
        "https://user:pw@example.org/",
        "example.org",
        "example.org",
        "a credential",
    ),
    (
        "a-file-url-in-a-public-urls-path",
        "https://example.com/file:///etc/hosts",
        "file:///etc/hosts",
        "file:///etc/hosts",
        "",
        "",
        "a file URL",
    ),
    (
        "a-percent-encoded-loopback-url-in-a-public-urls-path",
        "https://example.com/http%3A%2F%2Flocalhost",
        "http://localhost",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "the-file-root-with-one-slash",
        "file:/",
        "file:/",
        "file:///",
        "",
        "",
        "a file URL",
    ),
    (
        "the-file-root-with-three-slashes",
        "file:///",
        "file:///",
        "file:///",
        "",
        "",
        "a file URL",
    ),
    (
        "a-loopback-name-under-a-one-letter-scheme",
        "x://localhost",
        "x://localhost",
        "x://localhost",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "user-information-under-a-one-letter-scheme",
        "x://user:pw@example.org/",
        "x://user:pw@example.org/",
        "x://user:pw@example.org/",
        "example.org",
        "example.org",
        "a credential",
    ),
    (
        "a-drive-letter-before-a-doubled-slash",
        "C://Users/example/notes.txt",
        "C://Users/example/notes.txt",
        "c://Users/example/notes.txt",
        "Users",
        "users",
        "a private host",
    ),
    (
        "a-drive-letter-before-a-public-host",
        "C://example.com/notes.txt",
        "C://example.com/notes.txt",
        "c://example.com/notes.txt",
        "example.com",
        "example.com",
        None,
    ),
    (
        "a-loopback-link-target-before-a-closer-and-a-public-host",
        "[link](https://example.com/http://localhost)example.org",
        "http://localhost)example.org",
        "http://localhost)example.org/",
        "localhost)example.org",
        "localhost",
        "a private host",
    ),
    (
        "a-loopback-in-a-public-urls-path-before-a-comma-and-a-public-host",
        "https://example.com/http://localhost,example.org",
        "http://localhost,example.org",
        "http://localhost,example.org/",
        "localhost,example.org",
        "localhost",
        "a private host",
    ),
    (
        "a-public-url-before-an-em-dash-and-a-word",
        "see https://example.com\u2014here",
        "https://example.com\u2014here",
        "https://example.xn--comhere-416c/",
        "example.xn--comhere-416c",
        "example.com",
        None,
    ),
    (
        "a-public-url-before-a-right-quotation-mark-and-a-word",
        "see https://example.com\u201dhere",
        "https://example.com\u201dhere",
        "https://example.xn--comhere-636c/",
        "example.xn--comhere-636c",
        "example.com",
        None,
    ),
    (
        "a-file-root-after-a-segment-ending-in-a-scheme-character",
        "https://example.com/prefix-file:/",
        "https://example.com/prefix-file:/",
        "https://example.com/prefix-file:/",
        "example.com",
        "example.com",
        None,
    ),
    (
        "emphasis-and-a-public-host-after-a-loopback-name",
        "**http://localhost**example.org",
        "http://localhost**example.org",
        "http://localhost%2A%2Aexample.org/",
        "localhost%2A%2Aexample.org",
        "localhost",
        "a private host",
    ),
    (
        "a-snowman-host",
        "http://\u2603",
        "http://\u2603",
        "http://xn--n3h/",
        "xn--n3h",
        "",
        "a private host",
    ),
    (
        "two-cjk-letters-as-a-host",
        "http://\u4f8b\u5b50",
        "http://\u4f8b\u5b50",
        "http://xn--fsqu00a/",
        "xn--fsqu00a",
        "\u4f8b\u5b50",
        "a private host",
    ),
    (
        "an-internationalized-public-host",
        "https://b\u00fccher.example.com/",
        "https://b\u00fccher.example.com/",
        "https://xn--bcher-kva.example.com/",
        "xn--bcher-kva.example.com",
        "b\u00fccher.example.com",
        None,
    ),
    (
        "the-greek-question-mark-and-a-word-after-a-public-url",
        "see https://example.com\u037ehere",
        "https://example.com\u037ehere",
        "https://example.com;here/",
        "example.com;here",
        "example.com",
        None,
    ),
    (
        "a-zero-width-space-and-a-word-after-a-public-url",
        "see https://example.com\u200bhere",
        "https://example.com\u200bhere",
        "https://example.comhere/",
        "example.comhere",
        "example.comhere",
        "a private host",
    ),
    (
        "a-middle-dot-between-two-l-in-a-local-host",
        "http://example.pl\u00b7l.local",
        "http://example.pl\u00b7l.local",
        "http://example.xn--pll-mga.local/",
        "example.xn--pll-mga.local",
        "example.pl\u00b7l.local",
        "a private host",
    ),
    (
        "a-middle-dot-between-two-l-in-a-public-host",
        "https://l\u00b7l.example.com/",
        "https://l\u00b7l.example.com/",
        "https://xn--ll-0ea.example.com/",
        "xn--ll-0ea.example.com",
        "l\u00b7l.example.com",
        None,
    ),
    (
        "underscores-and-a-public-host-after-a-loopback-name",
        "__http://localhost__.example.org",
        "http://localhost__.example.org",
        "http://localhost__.example.org/",
        "localhost__.example.org",
        "localhost",
        "a private host",
    ),
    (
        "a-trailing-hyphen-after-a-public-host",
        "http://example.com-",
        "http://example.com-",
        "http://example.com-/",
        "example.com-",
        "example.com-",
        "a private host",
    ),
    (
        "a-percent-encoded-letter-in-a-public-host",
        "https://exa%6dple.com/",
        "https://exa%6dple.com/",
        "https://example.com/",
        "example.com",
        "example.com",
        None,
    ),
    (
        "an-internationalized-public-host-percent-encoded",
        "https://b%C3%BCcher.example.com/",
        "https://b%C3%BCcher.example.com/",
        "https://xn--bcher-kva.example.com/",
        "xn--bcher-kva.example.com",
        "b\u00fccher.example.com",
        None,
    ),
    (
        "an-ideographic-period-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com\u3002local/",
        "x://example.com\u3002local/",
        "x://example.com%E3%80%82local/",
        "example.com%E3%80%82local",
        "example.com.local",
        "a private host",
    ),
    (
        "an-ideographic-period-percent-encoded-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com%E3%80%82local/",
        "x://example.com%E3%80%82local/",
        "x://example.com%E3%80%82local/",
        "example.com%E3%80%82local",
        "example.com.local",
        "a private host",
    ),
    (
        "a-fullwidth-period-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com\uff0elocal/",
        "x://example.com\uff0elocal/",
        "x://example.com%EF%BC%8Elocal/",
        "example.com%EF%BC%8Elocal",
        "example.com.local",
        "a private host",
    ),
    (
        "a-fullwidth-period-percent-encoded-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com%EF%BC%8Elocal/",
        "x://example.com%EF%BC%8Elocal/",
        "x://example.com%EF%BC%8Elocal/",
        "example.com%EF%BC%8Elocal",
        "example.com.local",
        "a private host",
    ),
    (
        "a-halfwidth-ideographic-period-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com\uff61local/",
        "x://example.com\uff61local/",
        "x://example.com%EF%BD%A1local/",
        "example.com%EF%BD%A1local",
        "example.com.local",
        "a private host",
    ),
    (
        "a-halfwidth-ideographic-period-percent-encoded-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com%EF%BD%A1local/",
        "x://example.com%EF%BD%A1local/",
        "x://example.com%EF%BD%A1local/",
        "example.com%EF%BD%A1local",
        "example.com.local",
        "a private host",
    ),
    (
        "an-ideographic-period-inside-a-public-host-under-a-one-letter-scheme",
        "x://example\u3002com/",
        "x://example\u3002com/",
        "x://example%E3%80%82com/",
        "example%E3%80%82com",
        "example.com",
        None,
    ),
    (
        "an-ideographic-period-percent-encoded-inside-a-public-host-under-a-one-letter-scheme",
        "x://example%E3%80%82com/",
        "x://example%E3%80%82com/",
        "x://example%E3%80%82com/",
        "example%E3%80%82com",
        "example.com",
        None,
    ),
    (
        "a-loopback-after-a-list-hyphen",
        "-http://localhost:8000",
        "http://localhost:8000",
        "http://localhost:8000/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "user-information-after-a-plus",
        "+https://user:pw@example.org/",
        "https://user:pw@example.org/",
        "https://user:pw@example.org/",
        "example.org",
        "example.org",
        "a credential",
    ),
    (
        "a-loopback-after-a-list-number",
        "1.http://localhost",
        "http://localhost",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "the-file-root-after-a-hyphen",
        "-file:/",
        "file:/",
        "file:///",
        "",
        "",
        "a file URL",
    ),
    (
        "a-loopback-after-a-hyphen-in-a-public-urls-path",
        "https://example.com/-http://localhost",
        "http://localhost",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "a-closer-and-an-at-sign-after-a-loopback-name",
        "http://localhost)@",
        "http://localhost)@",
        "throws",
        "throws",
        "",
        "a URL outside the URL form",
    ),
    (
        "an-underscore-in-a-local-host",
        "http://example_app.local",
        "http://example_app.local",
        "http://example_app.local/",
        "example_app.local",
        "example",
        "a private host",
    ),
    (
        "a-soft-hyphen-inside-a-loopback-name",
        "http://local\u00adhost",
        "http://local\u00adhost",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "a-zero-width-space-inside-a-loopback-name",
        "http://local\u200bhost",
        "http://local\u200bhost",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "a-hex-and-empty-part-loopback-address",
        "http://0x7f.0x.0x.1",
        "http://0x7f.0x.0x.1",
        "http://127.0.0.1/",
        "127.0.0.1",
        "127.0.0.1",
        "a private host",
    ),
    (
        "a-tab-inside-the-slash-run",
        "http:/\t/localhost",
        "http://localhost",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "a-line-feed-before-the-slash-run",
        "http:\n//localhost",
        "http://localhost",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "a-line-feed-before-a-bracketed-literal",
        "http://\n[::1]",
        "http://[::1]",
        "http://[::1]/",
        "[::1]",
        "[::1]",
        "a private host",
    ),
    (
        "a-line-feed-inside-a-file-url",
        "file:\n//server",
        "file://server",
        "file://server/",
        "server",
        "server",
        "a file URL",
    ),
    (
        "a-bar-inside-a-password",
        "http://user:p|w@example.com",
        "http://user:p|w@example.com",
        "http://user:p%7Cw@example.com/",
        "example.com",
        "example.com",
        "a credential",
    ),
    (
        "a-continuation-inside-a-loopback-url",
        "https://localhost\\\n.com",
        "https://localhost\\.com",
        "https://localhost/.com",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "a-line-feed-inside-a-query-token",
        "https://example.com?token=abcdefgh\nijklmnop",
        "https://example.com?token=abcdefghijklmnop",
        "https://example.com/?token=abcdefghijklmnop",
        "example.com",
        "example.com",
        "a credential",
    ),
    (
        "a-loopback-name-in-typographic-quotes",
        "\u201chttp://localhost\u201d",
        "http://localhost\u201d",
        "http://xn--localhost-tc0e/",
        "xn--localhost-tc0e",
        "localhost",
        "a private host",
    ),
    (
        "a-tab-inside-a-loopback-name",
        "http://local\thost",
        "http://localhost",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "a-line-feed-inside-a-loopback-name-with-a-port",
        "http://local\nhost:80/",
        "http://localhost:80/",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "three-slashes-before-a-loopback-name",
        "http:///localhost",
        "http:///localhost",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "four-slashes-before-a-loopback-address",
        "https:////127.0.0.1",
        "https:////127.0.0.1",
        "https://127.0.0.1/",
        "127.0.0.1",
        "127.0.0.1",
        "a private host",
    ),
    (
        "backslashes-before-a-loopback-name",
        "http:\\\\localhost",
        "http:\\\\localhost",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "an-upper-case-scheme-and-loopback-name",
        "HTTP://LOCALHOST",
        "HTTP://LOCALHOST",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "a-loopback-address-in-two-parts",
        "http://127.1",
        "http://127.1",
        "http://127.0.0.1/",
        "127.0.0.1",
        "127.0.0.1",
        "a private host",
    ),
    (
        "a-loopback-address-in-hex",
        "http://0x7f000001",
        "http://0x7f000001",
        "http://127.0.0.1/",
        "127.0.0.1",
        "127.0.0.1",
        "a private host",
    ),
    (
        "a-bare-loopback-ipv6-literal",
        "http://[::1]",
        "http://[::1]",
        "http://[::1]/",
        "[::1]",
        "[::1]",
        "a private host",
    ),
    (
        "a-loopback-name-with-a-trailing-period",
        "http://localhost.",
        "http://localhost.",
        "http://localhost./",
        "localhost.",
        "localhost.",
        "a private host",
    ),
    (
        "a-loopback-name-after-a-scheme-with-no-slash",
        "http:localhost",
        "http:localhost",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "a-bare-decimal-after-a-scheme-with-no-slash",
        "https:443",
        "https:443",
        "https://0.0.1.187/",
        "0.0.1.187",
        "0.0.1.187",
        "a private host",
    ),
    (
        "an-ideographic-period-in-a-local-host",
        "https://example\u3002local/",
        "https://example\u3002local/",
        "https://example.local/",
        "example.local",
        "example.local",
        "a private host",
    ),
    (
        "a-percent-encoded-loopback-name",
        "http://%6c%6f%63%61%6c%68%6f%73%74/",
        "http://%6c%6f%63%61%6c%68%6f%73%74/",
        "http://localhost/",
        "localhost",
        "localhost",
        "a private host",
    ),
    (
        "a-percent-encoded-public-host",
        "http://%65xample.com/",
        "http://%65xample.com/",
        "http://example.com/",
        "example.com",
        "example.com",
        None,
    ),
    (
        "an-ipv4-mapped-literal",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:7f00:1]/",
        "[::ffff:7f00:1]",
        "[::ffff:7f00:1]",
        "a private host",
    ),
    (
        "a-public-host-after-three-slashes",
        "https:///etc/hosts",
        "https:///etc/hosts",
        "https://etc/hosts",
        "etc",
        "etc",
        "a private host",
    ),
    (
        "a-sixty-four-character-label",
        "https://example.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "https://example.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "https://example.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/",
        "example.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "example.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "a private host",
    ),
    (
        "a-null-byte-in-a-percent-encoded-host",
        "http://%00example.com/",
        "http://%00example.com/",
        "throws",
        "throws",
        "",
        "a URL outside the URL form",
    ),
    (
        "an-unbalanced-bracket",
        "http://[::1",
        "http://[::1",
        "throws",
        "throws",
        "",
        "a URL outside the URL form",
    ),
    (
        "a-zone-id-in-a-literal",
        "http://[fe80::1%25eth0]:8080/",
        "http://[fe80::1%25eth0]:8080/",
        "throws",
        "throws",
        "",
        "a URL outside the URL form",
    ),
    (
        "a-scheme-before-a-word",
        "Note:/etc/passwd",
        "Note:/etc/passwd",
        "note:/etc/passwd",
        "",
        "",
        "a path",
    ),
    (
        "a-port-above-the-range",
        "https://example.com:65536/",
        "https://example.com:65536/",
        "throws",
        "throws",
        "",
        "a URL outside the URL form",
    ),
    (
        "a-drive-path-with-a-forward-slash",
        "C:/Users/example/notes.txt",
        "C:/Users/example/notes.txt",
        "c:/Users/example/notes.txt",
        "",
        "",
        "a path",
    ),
    (
        "a-loopback-before-a-comma-and-a-public-host",
        "https://localhost,example.com/",
        "https://localhost,example.com/",
        "https://localhost,example.com/",
        "localhost,example.com",
        "localhost",
        "a private host",
    ),
    (
        "a-loopback-before-an-em-dash-and-a-word",
        "http://localhost\u2014here",
        "http://localhost\u2014here",
        "http://xn--localhosthere-4n6g/",
        "xn--localhosthere-4n6g",
        "localhost",
        "a private host",
    ),
    (
        "a-soft-hyphen-inside-a-public-host",
        "http://exam\u00adple.com/",
        "http://exam\u00adple.com/",
        "http://example.com/",
        "example.com",
        "example.com",
        None,
    ),
]


def decided(text: str) -> tuple[str, str]:
    """The candidate the form decided `text` by and the house's host of it: the gravest refusing span over the readings, the first among equals, else the first span, and the empty host of a prose span, `Note:/etc/passwd`."""

    spans = [span for reading in readings(text) for span in urls_in(reading)]
    kind = gravest(span.kind for span in spans)
    for span in spans:
        if span.kind == kind:
            return span.candidate, span.host or ""

    for reading in readings(text):
        for start, stop in spans_of(reading):
            return reading[start:stop], ""

    return "", ""


def with_host(url: ada_url.URL, hostname: str) -> str:
    """ada-url's serialized reading of a URL with `hostname` in place of its hostname component alone: what precedes the host and what follows it stay byte for byte, an empty `?` or `#` among them."""

    credentials = ""
    if url.username or url.password:
        password = f":{url.password}" if url.password else ""
        credentials = f"{url.username}{password}@"
    head = f"{url.protocol}//{credentials}"
    assert url.href.startswith(head + url.hostname)

    return head + hostname + url.href[len(head) + len(url.hostname) :]


def agrees(candidate: str, href: str, hostname: str) -> bool:
    """Whether ada-url reads `candidate` as Chromium's `href` and `hostname` say, or throws where Chromium threw.

    The same href and hostname agree. The one difference admitted is Chromium's %2A for an asterisk
    in a special scheme's hostname, the one host character it percent-encodes: the hostnames are
    compared with it decoded, and the hrefs with ada-url's hostname component alone written as
    Chromium wrote it; an opaque host and the user information are compared as they are.
    """

    url = parsed(candidate)
    if href == THROWS:
        return url is None

    if url is None:
        return False

    if (url.href, url.hostname) == (href, hostname):
        return True

    if url.protocol not in SPECIAL or "%2A" not in hostname:
        return False

    return (
        url.hostname == hostname.replace("%2A", "*")
        and with_host(url, hostname) == href
    )


@pytest.mark.parametrize(
    ("text", "candidate", "href", "hostname", "house", "kind"),
    [row[1:] for row in ORACLE],
    ids=[row[0] for row in ORACLE],
)
def test_every_named_case_parses_alike_in_chromium_and_ada_url(
    text: str, candidate: str, href: str, hostname: str, house: str, kind: Kind | None
) -> None:
    """The oracle pin: the form hands the parser the recorded candidate whole, ada-url reads it as Chromium 161 did, the house step reads the recorded host from the parser's, and the text is refused by the recorded kind.

    Rounds twenty-two to twenty-five recorded departures where a hand rule ended a host before the
    browser would; under the form there is none, and the house's host beside the parser's is the
    one place the two differ, at a code point IDNA2008 disallows.
    """

    assert decided(text) == (candidate, house)
    assert agrees(candidate, href, hostname)
    assert leak_kind(text) == kind


def test_the_oracle_comparison_fails_on_a_planted_reading() -> None:
    """The comparison's controls: green on the same reading, on %2A for an asterisk in a special scheme's hostname, an empty `?` or `#` kept, and on an opaque host kept as written; red on a reading Chromium did not give and on an opaque host decoded."""

    assert agrees("http://localhost", "http://localhost/", "localhost")
    assert agrees("http://a**b", "http://a%2A%2Ab/", "a%2A%2Ab")
    assert agrees("x://a%2Ab/", "x://a%2Ab/", "a%2Ab")
    assert agrees("http://a%2Ab@a*b/", "http://a%2Ab@a%2Ab/", "a%2Ab")
    for tail in ("?", "#", "?#"):
        assert agrees(f"http://a*b/{tail}", f"http://a%2Ab/{tail}", "a%2Ab")
        assert not agrees(f"http://a*b/{tail}", "http://a%2Ab/", "a%2Ab")
    assert not agrees("http://localhost", "http://localhost/", "example.com")
    assert not agrees("http://a**b", "http://a%2A%2Ab/", "a%2Ab")
    assert not agrees("x://a*b/", "x://a%2Ab/", "a%2Ab")
    assert not agrees("http://localhost", THROWS, THROWS)
    assert not agrees("http://[::1", "http://[::1]/", "[::1]")

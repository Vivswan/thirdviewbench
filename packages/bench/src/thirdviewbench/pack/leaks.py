"""The shapes an archived field may not carry: a credential, a private host, a URL outside the URL form, a file URL and a path, each refused by the field and the kind, never the value.

A plain public URL is the model's own words and passes. The owner's rule governs the module: a
reader or a parser is never written by hand without the written case against the library that
would do it; the standard library or a maintained library at its latest version does the reading,
wrapped by the house's refusal form.

THE URL FORM, the hub's ruling of round twenty-six. The browser is the one reader of a URL: what
a reader of the archive clicks or pastes is what the browser parses, so the house asks the
browser's parser and nothing else where a URL ends and what its host is. A candidate URL is the
span at its broadest, from a scheme token to the first whitespace or quote, handed whole to
ada-url, the WHATWG URL Standard's parser; every scheme token inside a span starts its own
whole-span candidate, so `https://example.com/http://localhost:8000/a` yields the second candidate
`http://localhost:8000/a`, round twenty-two's real leak; the parser's own host is classified by the
tables, ipaddress for an address and publicsuffixlist for a name; and the gravest kind over every
candidate names the text. Deleted under the ruling, each a hand rule that held rounds twenty-two
to twenty-five and lost a craft each round: the peel of a wrapper around a span; the cut of a
span's interior at a shell metacharacter, a Markdown delimiter, a character outside the URL
characters or an unpaired closer; the host-end rules, a host read by hand from after `//` to the
first character no label holds; the IDNA boundary, the idna library asked character by character
whether a host may go on; the special schemes' written slash run (`http:localhost`,
`https:///home/example/notes.txt`, the parser's own `localhost` and `home` now); the drive letter's
shell reading beside the browser's (`C://example.com/notes.txt` is the host `example.com` to the
browser and packs; `C://Users/example/notes.txt` is scheme c with the host `Users`, a private
host); and the empty-body rule (`file:` alone is the file root to the browser, `https:` alone
nothing it reads). Each read a URL some other way than the browser does, and a craft lived in the
difference.

THE HOUSE STEP, the hub's one amendment to the form. The browser's host parser, UTS46 with the
STD3 rules off, admits characters no registry admits, so `**http://localhost**example.org` is the
host `localhost**example.org` to ada-url, `localhost%2A%2Aexample.org` to Chromium 161, which
percent-encodes the asterisk, public under the suffix table either way, and the bold
`http://localhost` would be archived; and `see https://example.com` with an em dash and `here` is
the host `example.xn--comhere-416c` to both, which no registry holds, so the prose would be refused.
The house fails closed on leaks before it fails closed on prose, so one step runs on the PARSED
host, house_host: the host percent-decoded and mapped whole as the browser maps it (UTS46, the
STD3 rules off, in NFC, so a full-width or ideographic period is a period), split at its periods,
each A-label decoded from Punycode and each label read whole by the idna library's IDNA2008
tables, so a CONTEXT code point, the middle dot of `l`, U+00B7, `l`, is judged in its context and a
percent-encoded letter in its decoded label; the first code point IDNA2008 does not admit ends the
host there and the rest is prose. The mapping comes before the split: split first, round
twenty-six's read found, the opaque host `example.com`, an ideographic period and `local` read as
`example.com` and the local host packed. So `localhost**example.org` reads as
`localhost`, private, refused; `example.com)` and `example.xn--comhere-416c` read as
`example.com`, public, passing; `localhost__.example.org` reads as `localhost`, the underscore
disallowed, so the bold `__http://localhost__` is refused and `my_site.example.com` is refused as
`my`, fail closed. A host the step leaves empty, `)localhost`, `__service.local`, a lone snowman,
is one no registry admits any label of, and the suffix table reads an empty name as private. The
step's known miss: a registrable name glued to a private one by a disallowed code point,
`example.com__app.local`, reads as the registrable name. The step is one function behind the
parser, dropped in one amend if the hub rules otherwise.

THE PRICE, the hub's words: a false refusal costs a rewrite and a false pass leaks. What the form
refuses that the hand rules passed: a public URL glued to a word by a code point the browser keeps
in the host, a zero-width space (`example.comhere`); `file:` and the special schemes as bare words;
a bare public host closed by `>`, the Markdown autolink `<https://example.com>`, a forbidden host
code point to the browser; a URL run against a no-break space, which the browser maps to a space.
What the form passes that the hand rules refused: a path glued to a public URL by a shell
metacharacter or a Markdown delimiter with no whitespace between, `https://example.com/a>/home/x`
and `**https://example.com/a**/opt/x`, the URL's own path to the browser.

THE ORACLE: packages/bench/tests/test_pack_oracle.py's ORACLE table pins, per named case, what the render
worker's Chromium parses (`new URL(text)` through packages/bench/tests/helpers/url-oracle.mts), ada-url's reading
beside it, equal on every row percent-decoded, and the house's host beside both; the rows where
the house's host differs from the parser's are the disallowed-code-point rows, the step's own
work. Measured over every text of the leak tables, Chromium 161 and ada-url part in four places
and the oracle's rows hold the first alone: Chromium serializes an asterisk in a host as %2A, the
one host character it encodes; it reads a space in a special host, percent-encoded or a no-break
space mapped to one, as %20 where the standard and ada-url throw; it reads `http://[::1]` followed
by a zero-width space, a word joiner or a byte order mark where ada-url throws; and it serializes
`file:////b` as `file:///b`. A scheme token is each maximal RFC 3986 scheme from its first letter:
a token inside a scheme, `ttps:` in `https:` or `file:` in `prefix-file:`, is no scheme the browser
reads, and read as one it refused a public URL ending in a backslash, a Markdown hard break, where
the browser reads a path; a scheme after a list's hyphen, a plus, a period or a digit is one, since
a scheme starts with a letter.

The libraries, and what each does. ada-url, the standard's parser, parses every candidate whole:
its protocol, username, password, hostname, search and hash are the candidate's; a candidate it
will not parse is refused as a URL outside the URL form, fail closed, a kind and never the value;
it removes an ASCII tab or newline from its input itself, so the browser's reading below is its
own first step. The standard library's ipaddress classifies an address host: loopback, link-local,
unspecified or private by its predicates, an IPv4-mapped literal by its IPv4, the documentation
ranges excepted, since ipaddress printed is_private True for 203.0.113.10, 192.0.2.5, 198.51.100.7
and 2001:db8::1 and a reply's example address is no leak, and the RFC 6598 shared space added,
since ipaddress printed is_private False and is_global False for 100.64.0.1. publicsuffixlist, with
its bundled list and no network at runtime, classifies a name host: a name with no registrable
domain under the public suffix list, localhost, example.local, vault.corp.internal, a single label,
a reserved name under .example or .test, is a private host; no hand table of names. idna carries
the IDNA2008 tables and the UTS46 mapping the house step reads. The parser's search-params reading
decodes the search and the hash into pairs. detect-secrets 1.5.0's keyword detector was probed for
the credential shapes and found the quoted forms alone, none of `TOKEN=<value>`, `export
API_KEY=<value>` or `Authorization: Bearer <value>`, and reads its own keyword list, so the house's
one key table could not be the table every shape reads; the shapes stay. pathlib and os.path
accept every string as a path and detect nothing in prose; the path shapes stay.

The readings. The browser's reading: the text with every ASCII tab, line feed and carriage return
removed, as the standard's parser removes them. The shell's reading: the shell is the authority on
what a path or an assignment is, so the text is read as the shell reads it, every
backslash-newline pair, the shell's line continuation, removed, a path value a shell word, running
to the next IFS character or the end. The shell's reading percent-decoded, so a URL a URL carries
percent-encoded in its path, query or fragment is a candidate as written. The joined reading, the
shell's with the browser's removal after it, since a query token split by both a continuation and
a bare line feed is whole in neither alone.

Three passes. First the credential shapes of the shell's reading, over the text as written and
percent-decoded, continuations removed: a key-value pair, a key of the one table whole, an equals
sign or a colon with any quotes and spaces around it, and a token-shaped value, wherever it
stands, so a token-shaped word under such a key refuses, fail closed; a quoted key with a quoted
value of any length; a bearer token; an HTTP Basic header, in JSON too; a `Basic` payload of any
length whose base64 decoding, padding tolerated, holds a colon; the prefixed keys of the common
issuers; a private key block. Then the URL form over every reading: the file scheme is a file URL;
a username or a password is a credential; a private host by the tables over the house's host is a
private host; the search and the hash carry a credential when the credential shapes read one in
their text, as the parser gives it and percent-decoded, or when a decoded pair has a key of the
table and a token-shaped value; a candidate the parser reads with no host under a scheme other
than file, `Note:/etc/passwd`, `mailto:user@localhost`, `C:/Users/example/notes.txt`, is prose
and left in view. Last the path shapes of the shell's reading, as written and percent-decoded,
over the reading with every URL span blanked whole with a newline, so what follows a URL starts
at a boundary and a URL's own path names no machine; every run of two or more slashes collapsed
to one and of three or more backslashes to two, segments counted by a slash or a backslash: an
absolute path, a slash and two segments or more, where a single space or a shell's escaped space
between two piece runs continues the segment and a short option such as -I may precede the slash;
a UNC path, two backslashes, a host of two name characters or more or the `?` of the extended
form, a share and its segments; a dot-relative path, with slashes, or with backslashes when its
first segment opens with two name characters, so a regex escape after a period is none; a home
path, `~/` or `~name/`, its rest empty or not, a trailing tilde a backup file's suffix; a drive
letter with either separator, escaped or not; and a separator beside a tier's or the work
folder's name, the name ending where no name character follows. A path without a scheme is
outside the URL form and stays the shell's.

The house's own rules, each declared once: SECRET_KEYS, the one key table every credential shape
reads; TOKEN and TOKEN_VALUE, a token's characters and sixteen or more of them; the credential
shapes that stand in prose; SCHEME, a candidate's opening; SPAN_END, where a span ends; ADMITTED,
the IDNA2008 classes a code point may belong to; SHARED and DOCUMENTATION, the ipaddress
remainder; KIND_ORDER; and the path shapes of the shell's reading, over NAME, a letter, a mark or
a number of any script by Unicode general category, read off the database over all seventeen
planes once, the one boundary class, which no path opener and no credential key may follow;
JOINER, a period or a hyphen, which may not stand between a reserved folder's name and a name
character; IFS, the shell's word separators; PIECE, a path segment's characters, anything but IFS
and the two separators. The regex engine's word boundary and word class are not used, and no
ASCII class stands for a name character.

Recorded false refusals, fail closed and kept: `Use /help to see input/output options.`, a lone
`/word` followed by a relative pair; `~and/or~` and `~~and/or~~`, a word pair struck through,
snake-case or not, since the tilde before a name is a home opener wherever it stands; a
token-shaped word under a secret-naming key in prose; a regex literal with an escape and a flag or
a semicolon after it, since a value runs to whitespace and the literal then holds a second
segment; `search-token=` with a token, a key ending in a secret word after a hyphen; a URL and, at
the start of the next line, an address with an `@`, since the parser removes the line feed and
reads the address as the URL's user information; `file:line 10`, `see file:12`, `file:readme` in a
fragment and `the file:` before a word, a `file:` word, the file root or a file URL to the
browser; `xfile:///etc/hosts`, a path, the shell's reading of `/etc/hosts` after a scheme the
parser reads with no host; `|https://example.com|`, a table cell, whose host `example.com|` the
browser will not read, outside the URL form; a public host and a port before a sentence period,
`http://localhost:8000.`, no port to the browser, outside the URL form; a host
whose last label is no public suffix, sixty-four letters, `.example` or `s3://bucket/key`, a
private host; `https://example` and `app.local/` joined by a no-break space or a percent-encoded
space, a space in the host to the browser, outside the URL form. A record's strings are its values
and, below the top level, its mapping keys, a key's finding placed at the mapping. Out of scope,
since deliberate hiding is: a fullwidth solidus, a second percent-encoding, base64, an HTML entity.
"""

import base64
import binascii
import functools
import ipaddress
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from typing import Literal, NamedTuple
from urllib.parse import unquote

import ada_url
import idna
from idna.idnadata import codepoint_classes
from idna.intranges import intranges_contain
from publicsuffixlist import PublicSuffixList
from pydantic import BaseModel

from thirdviewbench.contracts.location import located
from thirdviewbench.contracts.root import TIER_NAMES

# The last code point of Unicode's seventeen planes, all scanned, since plane 14 holds marks beside its format characters.
LAST_POINT = 0x10FFFF

# CONTINUATION: the shell's line continuation, removed by the shell's reading; STRIP: the tab, line feed and carriage return, removed by the browser's reading.
CONTINUATION = "\\\n"
STRIP = str.maketrans("", "", "\t\n\r")

# JOINER: a period or a hyphen, which joins two name characters inside a segment or a key; it ends every class it is spliced into, so the hyphen stays literal there.
JOINER = r".-"

# IFS: the shell's word separators, an ASCII space, a tab and a newline; a path value runs to the next one.
IFS = r" \t\n"

# PIECE: a path segment's characters, anything but IFS and the two separators, so a format character or a Unicode space inside a segment stays inside it, as the shell keeps it.
PIECE = rf"[^{IFS}/\\]"

# TOKEN: a token's characters, base64url, standard base64's + and =, a JWT's dots and a leftover percent, never a slash, so a path value is no token; TOKEN_VALUE: sixteen or more of them.
TOKEN = r"A-Za-z0-9_\-%.=+"
TOKEN_VALUE = re.compile(rf"[{TOKEN}]{{16,}}")

# SCHEME: a run of scheme characters from its first letter, letters, digits, `+`, `-` and `.`, with the colon that makes it a scheme as RFC 3986 spells one; each maximal run is consumed once, so a
# long word with no colon, a hex or base64 token in a reply, costs one pass (a scan restarting at every letter took 730 ms over 32,768 letters), and a run no colon follows is no token. A candidate
# opens at every token, inside an earlier candidate too, and the parser decides what it is. A token inside a scheme, `ttps:` in `https:` or `file:` in `prefix-file:`, is no scheme the browser
# reads, and read as one it refused `http://example.com\\` on its backslash where the browser reads a path; a scheme after a hyphen, a plus, a period or a digit, `-http://localhost` or
# `1.http://localhost`, is one, since a scheme starts with a letter and none of those can open an enclosing scheme (round twenty-six's read: a lookbehind on every scheme character dropped them).
SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:?")

# SPAN_END: where a candidate ends, the hub's rule: the first whitespace, Unicode's, or an ASCII quote, double, single or back.
SPAN_END = re.compile(r"""[\s"'`]""")

# FILE: the file scheme as the parser spells a protocol, a file URL whatever follows its colon.
FILE = "file:"

# ADMITTED: the IDNA2008 classes of the idna library's tables a code point in a label may belong to, each with the rule its context must meet over the whole label, None where there is none;
# the first code point in none of them ends the house's host.
ADMITTED: dict[str, Callable[[str, int], bool] | None] = {
    "PVALID": None,
    "CONTEXTJ": idna.valid_contextj,
    "CONTEXTO": idna.valid_contexto,
}

# The character a blanked URL span becomes: a newline, outside every class, so what follows a span starts at a boundary.
BLANK = "\n"

# SHARED and DOCUMENTATION: the ipaddress remainder, the RFC 6598 shared space, which ipaddress calls neither private nor global and a host in it is private,
# and the documentation ranges, which ipaddress calls private though a reply's example address is no leak.
SHARED = ipaddress.ip_network("100.64.0.0/10")
DOCUMENTATION = tuple(
    ipaddress.ip_network(network)
    for network in (
        "192.0.2.0/24",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "2001:db8::/32",
    )
)

# SECRET_KEYS, the one key table: the secret-naming words a credential key is whole, lowercased, each read by every credential shape, so a key added here is read everywhere.
SECRET_KEYS = frozenset(
    (
        "token",
        "access_token",
        "access-token",
        "accesstoken",
        "id_token",
        "refresh_token",
        "private_token",
        "api_key",
        "api-key",
        "apikey",
        "key",
        "secret",
        "client_secret",
        "client-secret",
        "clientsecret",
        "private_key",
        "private-key",
        "privatekey",
        "password",
        "sig",
        "signature",
        "auth",
        "session",
        "credential",
        "x-amz-signature",
        "x-amz-credential",
        "x-amz-security-token",
    )
)

# Runs of separators, collapsed before the path shapes read a text: two or more slashes to one, three or more backslashes to two, so a doubled slash or an escaped backslash hides no path and a UNC path's own two backslashes stay.
SLASHES = re.compile(r"/{2,}")
BACKSLASHES = re.compile(r"\\{3,}")

# The kinds a line names a leak by, and KIND_ORDER, the same from the gravest: the kind a text is refused by when its readings refuse differently;
# a file URL stands before a private host, since `file://server` names a file whatever its host, and the shell's reading sees its `le://server` alone.
Kind = Literal[
    "a credential",
    "a private host",
    "a URL outside the URL form",
    "a file URL",
    "a path",
]
KIND_ORDER: tuple[Kind, ...] = (
    "a credential",
    "a file URL",
    "a private host",
    "a URL outside the URL form",
    "a path",
)

# The fifth kind, named once for the candidate the parser will not read.
OUTSIDE: Kind = "a URL outside the URL form"


class Shapes(NamedTuple):
    """The compiled shapes that need the Unicode class: the credential shapes, the key-value pair, the Basic payload and the path shapes."""

    secret: re.Pattern[str]
    pair: re.Pattern[str]
    basic: re.Pattern[str]
    path: re.Pattern[str]


class Span(NamedTuple):
    """A candidate URL the parser read or refused.

    Where its scheme starts and where the span ends in the reading; the kind it is refused by, None
    when it is public; the candidate, the text handed to the parser; the parser's hostname, None
    when the parser read none; and the house's host, the parser's as house_host reads it.
    """

    start: int
    stop: int
    kind: Kind | None
    candidate: str
    hostname: str | None
    host: str | None


def ranges_of(points: Iterable[int]) -> str:
    """A character class's text, as escapes, of the code points given in ascending order, consecutive ones as one range."""

    parts: list[str] = []
    start = last = -2
    for point in (*points, -1):
        if point == last + 1:
            last = point
            continue
        if start >= 0:
            parts.append(
                f"\\U{start:08X}" if last == start else f"\\U{start:08X}-\\U{last:08X}"
            )
        start = last = point

    return "".join(parts)


@functools.cache
def name_class() -> str:
    """NAME, read off the Unicode database in one pass over every plane, once: a letter, a mark or a number, as a character class's text."""

    return ranges_of(
        point
        for point in range(LAST_POINT + 1)
        if unicodedata.category(chr(point))[0] in "LMN"
    )


@functools.cache
def shapes() -> Shapes:
    """The shapes built on the class, once on first use, so importing the module costs nothing: each one regular expression over the whole text, its boundary a negative lookbehind on NAME and its value a run inside one class."""

    name = name_class()

    # The one boundary: no name character before a path opener or a credential key.
    start = rf"(?<![{name}])"

    # The credential shapes that stand in prose, one per line, each case-sensitive unless its group says otherwise, every key from the one table.
    keys = "|".join(sorted(SECRET_KEYS, key=len, reverse=True))
    secret = re.compile(
        rf"""
        (?i:{start}bearer\s+[A-Za-z0-9._~+/=-]{{16,}})                          # a bearer token
        | (?i:\\?["']?authorization\\?["']?\s*[:=]\s*\\?["']?\s*basic\s+[A-Za-z0-9+/=]{{8,}})  # an HTTP Basic authorization header, in JSON too
        | (?i:\\?["'](?:{keys})\\?["']\s*:\s*\\?["'][^"'\\]+)                  # a quoted key of the table with a quoted value of any length
        | {start}sk-[A-Za-z0-9_-]{{16,}}                                         # an sk- key
        | {start}gh[pousr]_[A-Za-z0-9]{{36,}}                                    # a GitHub token
        | {start}github_pat_[_A-Za-z0-9]{{22,}}                                  # a GitHub fine-grained token
        | {start}AKIA[0-9A-Z]{{16}}                                              # an AWS access key id
        | {start}xox[abprs]-[A-Za-z0-9-]{{10,}}                                  # a Slack token
        | {start}hf_[A-Za-z0-9]{{20,}}                                           # a Hugging Face token
        | {start}AIza[0-9A-Za-z_-]{{35}}                                         # a Google API key
        | -----BEGIN\ [A-Z\ ]*PRIVATE\ KEY-----                                 # a private key block
        """,
        re.VERBOSE,
    )

    # The key-value pair wherever it stands: a key of the table whole, no name character before it, an equals sign or a colon with any quotes and spaces around it, and a token-shaped value.
    pair = re.compile(rf"""{start}(?i:{keys})["']?\s*[=:]\s*["']?[{TOKEN}]{{16,}}""")

    # A Basic payload of any length, standalone or in a header, as written or percent-encoded: credential_in decodes it and reads the colon.
    basic = re.compile(rf"(?i:{start}basic(?:\s|%20)+([A-Za-z0-9+/=]+))")

    # The pieces of a path: a piece run, a single space or a shell's escaped space inside; a separator of either kind; a backslash separator, escaped or not; a first segment opening with two name characters.
    run = rf"{PIECE}+(?:(?:[ ]|\\[ ]){PIECE}+)*"
    sep = r"[/\\]"
    bsep = r"\\\\?"
    named = rf"[{name}]{{2}}{PIECE}*(?:(?:[ ]|\\[ ]){PIECE}+)*"
    slash_tail = rf"(?:{run}{sep})*{run}"
    back_tail = rf"(?:{run}{bsep})*{run}"

    # Where an absolute path may also begin: after a short option such as -I itself at a boundary; where a reserved folder's name ends: no name character, nor a joiner and one.
    option = rf"(?<=(?<![{name}])-[A-Za-z])"
    after = rf"(?![{name}])(?![{JOINER}][{name}])"

    # The data folder's tier names, the contract's, so a tier added there reaches the path shape with no change here.
    tier_names = "|".join(TIER_NAMES)

    # The path shapes, one per line, segments counted by either separator.
    paths = re.compile(
        rf"""
        (?:{start}|{option})/(?:{run}{sep})+{run}                              # an absolute path: a slash, then two segments or more
        | {start}\\\\(?:{named}|\?){bsep}{back_tail}                             # a UNC path: two backslashes, a host or the ? of the extended form, a share, any segments after it
        | {start}\.{{1,2}}(?:/{slash_tail}|{bsep}{named}(?:{bsep}{run})*)          # a dot-relative path, either separator
        | {start}~{PIECE}*(?:/(?:{slash_tail})?|{bsep}{named}(?:{bsep}{run})*)      # a home path, ~/ or ~name/, its rest empty or not
        | {start}[A-Za-z]:(?:/(?:{slash_tail})?|{bsep}(?:{back_tail})?)           # a drive-letter path, either separator, escaped or not
        | {start}(?:data|work)/(?:{tier_names}|runs|audit|survey|tiers){after}      # a separator beside a tier's or the work folder's name
        """,
        re.VERBOSE,
    )

    return Shapes(secret, pair, basic, paths)


@functools.cache
def suffixes() -> PublicSuffixList:
    """The public suffix list, the library's bundled copy, loaded once and never fetched."""

    return PublicSuffixList()


def private_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Whether an address is private by ipaddress: loopback, link-local, unspecified or private by its predicates, an IPv4-mapped address by its IPv4, SHARED added and DOCUMENTATION excepted."""

    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if any(address in network for network in DOCUMENTATION):
        return False

    return (
        address.is_loopback
        or address.is_link_local
        or address.is_unspecified
        or address.is_private
        or address in SHARED
    )


def private_host(host: str) -> bool:
    """Whether a host is private: an address, brackets off, by private_address; a name, trailing dots dropped, when the public suffix list gives it no registrable domain, an empty name among them."""

    name = host.strip("[]").rstrip(".")
    try:
        return private_address(ipaddress.ip_address(name))
    except ValueError:
        return suffixes().privatesuffix(name, accept_unknown=False) is None


def readings(text: str) -> tuple[str, ...]:
    """The readings a text's candidate URLs are found in, each distinct: the browser's, STRIP removed; the shell's, CONTINUATION removed; the shell's percent-decoded; and the shell's with STRIP removed after it, the joined reading."""

    shell = text.replace(CONTINUATION, "")
    return tuple(
        dict.fromkeys(
            (text.translate(STRIP), shell, unquote(shell), shell.translate(STRIP))
        )
    )


def shell_readings(text: str) -> tuple[str, ...]:
    """The readings the credential and the path shapes run over, each distinct: the shell's, CONTINUATION removed, and the shell's percent-decoded."""

    shell = text.replace(CONTINUATION, "")
    return tuple(dict.fromkeys((shell, unquote(shell))))


def parsed(text: str) -> ada_url.URL | None:
    """The URL the parser reads `text` as, None when it reads none."""

    try:
        return ada_url.URL(text)
    except ValueError:
        return None


def gravest(kinds: Iterable[Kind | None]) -> Kind | None:
    """The gravest kind among `kinds` by KIND_ORDER, None when there is none."""

    found = set(kinds)
    return next((kind for kind in KIND_ORDER if kind in found), None)


def parts_kind(search: str, hash: str) -> Kind | None:
    """The kind a URL's search or hash, as the parser gives them, is refused by, None when neither is.

    A part is a credential when the credential shapes read one in its text, as given and
    percent-decoded, so a pair after a `;` or a `,` counts, or when a pair of the parser's
    search-params reading has a key of the table and a token-shaped value. A `+` is the
    character, not a form's space, so it is encoded before the pairs are read.
    """

    for part in (search, hash):
        content = part[1:]
        if credential_in(content) or credential_in(unquote(content)):
            return "a credential"
        for key, value in ada_url.URLSearchParams(content.replace("+", "%2B")).items():
            if key.lower() in SECRET_KEYS and TOKEN_VALUE.match(value.lstrip("\"'")):
                return "a credential"

    return None


def admitted(label: str, index: int) -> bool:
    """Whether IDNA2008 admits the code point at `index` of `label`: in one of the ADMITTED classes by the idna library's tables, with the class's context rule met over the whole label."""

    point = ord(label[index])
    for name, rule in ADMITTED.items():
        if not intranges_contain(point, codepoint_classes[name]):
            continue
        try:
            return rule is None or rule(label, index)
        except ValueError, IndexError:
            return False

    return False


def mapped(host: str) -> str:
    """A host as the browser maps it before it judges it: UTS46 with the STD3 rules off, code point by code point, so case folds, an ignored code point goes and a full-width or ideographic period is a period, in NFC.

    A code point the mapping has no row for ends the host there; the host is mapped whole before it
    is split at its periods, since the mapping is what makes those periods.
    """

    pieces: list[str] = []
    for char in host:
        try:
            pieces.append(idna.uts46_remap(char, std3_rules=False))
        except idna.IDNAError:
            break

    return unicodedata.normalize("NFC", "".join(pieces))


def decoded(label: str) -> str:
    """A label in its Unicode form: an A-label decoded from Punycode, any other as it is."""

    if not label.startswith("xn--"):
        return label

    try:
        return label[4:].encode("ascii").decode("punycode")
    except UnicodeError:
        return label


def house_host(hostname: str) -> str:
    """The parser's host as the house reads it: an address in brackets as it is; else the host percent-decoded and mapped whole, split at its periods, each label decoded and read to the first code point IDNA2008 does not admit, where the host ends.

    The hub's one amendment to the URL form: the browser admits characters no registry admits, so
    `localhost**example.org` reads as `localhost` and `example.xn--comhere-416c` as `example.com`.
    """

    if hostname.startswith("["):
        return hostname

    kept: list[str] = []
    for label in mapped(unquote(hostname)).split("."):
        text = decoded(label)
        end = next(
            (index for index in range(len(text)) if not admitted(text, index)),
            len(text),
        )
        kept.append(text[:end])
        if end < len(text):
            break

    return ".".join(kept)


def url_kind(url: ada_url.URL, host: str) -> Kind | None:
    """The kind a URL the parser read is refused by, None for a plain public one: the gravest of a username or a password, the file scheme, a private house host, and what its search and hash carry."""

    if url.username or url.password:
        return "a credential"

    kinds: list[Kind | None] = [parts_kind(url.search, url.hash)]
    if url.protocol == FILE:
        kinds.append("a file URL")
    if url.hostname and private_host(host):
        kinds.append("a private host")

    return gravest(kinds)


def read(candidate: str) -> Span | None:
    """The candidate read whole by the parser: a Span placed at zero with its kind, the parser's hostname and the house's host, or None when it is prose.

    Prose is a URL the parser reads with no host under a scheme other than file,
    `Note:/etc/passwd`, `mailto:user@localhost`, `C:/Users/example/notes.txt`, left in view for the
    path shapes; a candidate the parser will not read is outside the URL form, fail closed; the
    file scheme parses whatever follows its colon, `file:`, `file:/` and `file:///` the file root.
    """

    url = parsed(candidate)
    if url is None:
        return Span(0, 0, OUTSIDE, candidate, None, None)

    if url.protocol != FILE and not url.hostname:
        return None

    host = house_host(url.hostname)
    return Span(0, 0, url_kind(url, host), candidate, url.hostname, host)


def spans_of(reading: str) -> Iterator[tuple[int, int]]:
    """Where each candidate of a reading starts and stops: one per scheme token SCHEME matches, running to the first SPAN_END character or the end, the span handed whole to the parser.

    A candidate opens inside an earlier candidate's span too, so a URL in another's path, query or
    fragment is a candidate of its own.
    """

    for opening in SCHEME.finditer(reading):
        if not opening.group().endswith(":"):
            continue

        start, after = opening.span()
        found = SPAN_END.search(reading, after)
        yield start, len(reading) if found is None else found.start()


def urls_in(reading: str) -> Iterator[Span]:
    """Every candidate URL of a reading the parser read or refused, as a Span in order of position, the prose candidates left out."""

    for start, stop in spans_of(reading):
        span = read(reading[start:stop])
        if span is not None:
            yield span._replace(start=start, stop=stop)


def without_urls(text: str, spans: Iterable[Span]) -> str:
    """The text with each span, given in order of its start, replaced by the blank character from its start to its stop.

    A span inside an earlier one is folded into it; a path beside a URL then starts at a boundary
    and a URL's own path names no machine.
    """

    parts: list[str] = []
    last = 0
    for span in spans:
        if span.start >= last:
            parts.append(text[last : span.start])
            parts.append(BLANK)
        last = max(last, span.stop)

    parts.append(text[last:])
    return "".join(parts)


def path_in(view: str) -> bool:
    """Whether the path shapes find a path in a view of the text with its URLs blanked: every run of two or more slashes collapsed to one and of three or more backslashes to two, the blank character put before it so that its start is a boundary."""

    plain = BACKSLASHES.sub(r"\\\\", SLASHES.sub("/", view))
    return shapes().path.search(BLANK + plain) is not None


def credential_in(view: str) -> bool:
    """Whether a view of the text carries a credential: one of the shapes that stand in prose, a key-value pair with a key of the table and a token-shaped value, or a Basic payload.

    A Basic payload of any length counts when its base64, padding tolerated, decodes with a colon
    in it.
    """

    if (
        shapes().secret.search(view) is not None
        or shapes().pair.search(view) is not None
    ):
        return True

    for found in shapes().basic.finditer(view):
        payload = found.group(1)
        try:
            decoded = base64.b64decode(
                payload + "=" * (-len(payload) % 4), validate=True
            )
        except binascii.Error, ValueError:
            continue
        if b":" in decoded:
            return True

    return False


def leak_kind(text: str) -> Kind | None:
    """The kind of the first leak a text carries, None when it carries none.

    In this order: a credential by the shell's credential shapes, over the shell's readings; then
    the candidate URLs of every reading, the gravest kind by KIND_ORDER over every candidate naming
    the text; then the path shapes over the shell's readings with every URL span blanked.
    """

    views = shell_readings(text)
    if any(credential_in(view) for view in views):
        return "a credential"

    found = {reading: tuple(urls_in(reading)) for reading in readings(text)}
    kind = gravest(span.kind for spans in found.values() for span in spans)
    if kind is not None:
        return kind

    if any(path_in(without_urls(view, found[view])) for view in views):
        return "a path"

    return None


def strings_in(
    node: object, loc: tuple[int | str, ...] = ()
) -> Iterator[tuple[tuple[int | str, ...], str]]:
    """Every string of a record's JSON form with where it sits, as pydantic locates one: a mapping's values under their keys, a list's items under their indices, and a mapping's own keys below the top level, placed at the mapping.

    A mapping field's keys are data; the top level's keys are the contract's field names.
    """

    if isinstance(node, str):
        yield loc, node
    elif isinstance(node, dict):
        for key, value in node.items():
            if loc and isinstance(key, str):
                yield loc, key
            yield from strings_in(value, (*loc, key))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from strings_in(item, (*loc, index))


def leak_in_document(
    document: object, model: type[BaseModel]
) -> tuple[str, Kind] | None:
    """The first string of a record's JSON form that carries a leak, by its place as the refusal renderer locates it under the contract, declared names and positions alone, with the kind's words; None when none does.

    The strings are the record's own leaves and its mapping keys, read before any serialization,
    so no JSON escape enters the scan; a key's finding names the mapping's place, never the key.
    """

    for loc, text in strings_in(document):
        kind = leak_kind(text)
        if kind is not None:
            return located(loc, document, model, None).line, kind

    return None

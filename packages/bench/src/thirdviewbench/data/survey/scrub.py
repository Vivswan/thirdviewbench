"""The scrub pass over one run's text: the private list first, then what could name a person or a host replaced by a placeholder of its class from a generator seeded by the run, and what the pass saw but could not place counted.

The placeholders read like the real thing and can belong to no one: a person's address is a name at
a fictional zone, the same person's login names the home folder and the login target, a host is a
role word and a number under the zone, a public address becomes a private one. The generator is
seeded by the run's pre-scrub session bytes, so a rerun is byte-identical and identical raw content
is one session. The detectors skip what the scrub writes under a zone and the run's own logins, so a
second pass under the same seed changes nothing for a run naming up to OWN_LOGINS persons, and what
stands under a zone survives any seed.

The scrub reads raw text alone. The adapters render a tool call's arguments decoded into the turn's
text, never as a JSON literal, so the scrub never meets an escape of the adapter's making: a backslash
is a path step or a boundary, and a literal backslash and n is two characters. What a user pasted as
JSON is raw text too, the one stated limit: an escape's letter leading an account or a host there is
read as the token's first letter and replaced with it.

Why this module is not a library call: three candidate detectors were run offline over the pinned
cases on 2026-12-29, and none reads a login target, a URL's user info, a home folder or a private
host name as a class of its own. A detector is adopted the day it covers the pinned classes with
nothing fetched and no model loaded at run time, at its latest version like every dependency here.

scrubadub 2.0.1 (2023-09-01) reads a systemd unit, a version pin and a URL password as addresses
and has no detector for an address by number, a home folder or a host name. presidio-analyzer
2.2.366 (2026-10-27) misses an address standing alone under .test, .invalid, .local, .corp or a
made-up top-level word, reads a URL's host and query into one ending in .test, marks 1.2.3.4 inside
a version string, misses an address after a pasted JSON escape, imports spacy, pins numpy below
2.5, and its address check attempts a fetch of the suffix list and writes a cache. ioc-finder 9.4.1
(2026-06-17) takes a host only under a top-level domain on its own list, so the same hosts are
missed, the pasted escape too, and it returns strings with no positions.
"""

import hashlib
import ipaddress
import random
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from mimesis import Locale, Person
from pydantic import JsonValue

from thirdviewbench.contracts.refusal import HouseRefusal
from thirdviewbench.contracts.survey.run import ToolCall

type Replacements = tuple[tuple[str, str], ...]

# Where a value sits in a run, the contract's field names and positions, as a refusal names it.
type Place = tuple[int | str, ...]

# The fictional zones a run's placeholders live under: coined compounds, no dictionary word, no organisation on a web search under curation, under .internal, reserved for private use, and .lan, reserved by convention. The seed picks the run's zone.
ZONES = (
    "kelpcombe.internal",
    "kelpmoor.internal",
    "marrowpine.internal",
    "ashfennel.internal",
    "coldquarry.internal",
    "slatecombe.internal",
    "peatlark.lan",
    "umberwisp.lan",
    "peatfennel.lan",
    "brackenvane.lan",
    "fenwisp.lan",
    "duskbarrow.lan",
)

# The role words a scrubbed host name is built from, with a number: db-02, build-01, dev-box-04. A hand-written list, since the generator's word list carries brand names.
ROLES = (
    "db",
    "web",
    "api",
    "build",
    "ci",
    "cache",
    "queue",
    "mail",
    "vpn",
    "proxy",
    "bastion",
    "worker",
    "node",
    "dev-box",
    "staging",
    "backup",
    "monitor",
    "gateway",
    "storage",
    "runner",
)

# The run's own logins made up front for the seed, skipped by the detectors with every login made after them. The limit: a real login equal to one of them passes the first pass unscrubbed, a small chance the two seeded digits keep small.
OWN_LOGINS = 1024

# The locale the names come from.
LOCALE = Locale.EN

# What the zones look like inside a pattern: any of them, whole.
ZONE_ALTERNATION = "|".join(re.escape(zone) for zone in ZONES)

# A host the scrub wrote: a zone, or name parts under one, the zone a whole name part and never the tail of a longer one, so ci-01.<zone> is the scrub's own and fake<zone> is not.
UNDER_ZONE = re.compile(rf"(?:^|\.)(?:{ZONE_ALTERNATION})$", re.IGNORECASE)

# The suffixes a host name never leaves a private network under, inside a pattern, and as a test of a domain.
PRIVATE_SUFFIXES = "local|internal|lan|corp|intranet|home|localdomain"
PRIVATE_SUFFIX_HOST = re.compile(rf"\.(?:{PRIVATE_SUFFIXES})$", re.IGNORECASE)

# Where an address may start: after no word character or dot, a slash or a backslash a boundary, or right after a backslash and n, r or t, which no address starts with, so a pasted JSON line break before one lends it no letter.
START = r"(?:(?<![\w.])|(?<=\\n)|(?<=\\r)|(?<=\\t))"

# Where a host name may start: after no word character, dot or hyphen, a slash or a backslash a boundary.
START_HOST = r"(?<![\w.-])"

# Where a value ends: before no word character, and before no dot that a word character follows, so a sentence's final period is not part of it.
END = r"(?!\w)(?!\.\w)"

# What a URL's user info is made of, RFC 3986 sections 2.2 and 3.2.1: unreserved characters, percent-encoded octets and the sub-delimiters, the apostrophe among them, and nothing else, the colon dividing the name from a password.
USERINFO_CHARACTER = r"(?:[A-Za-z0-9._~!$&'()*+,;=-]|%[0-9A-Fa-f]{2})"

# A URL's user info up to the @ before the host, user name and any password, scrubbed whole: the name may be empty, as RFC 3986 allows, but not the name and the password both, @ or :@ alone naming nobody, and the grammar names what either part may hold.
URL_USERINFO = re.compile(
    rf"(?<=://)(?!:?@)({USERINFO_CHARACTER}*)(?::((?:{USERINFO_CHARACTER}|:)*))?@"
)

# A local part's characters past its first, named once for the address pass and the lookahead that defers to it: letters, digits, dot, underscore, percent, plus and hyphen, the plus tag among them.
LOCAL_CHARACTER = r"[A-Za-z0-9._%+-]"

# A host as the address pass reads one, named once for every rule that reads a host: alphanumeric at both ends, periods and hyphens between. HOST allows one character, LONG_HOST is the shortest host the pass takes as a person's, two or more.
HOST_TAIL = r"(?:[A-Za-z0-9.-]*[A-Za-z0-9])"
HOST = rf"[A-Za-z0-9]{HOST_TAIL}?"
LONG_HOST = rf"[A-Za-z0-9]{HOST_TAIL}"

# The host right after a URL's user info, read to tell the scrub's own apart.
HOST_AFTER = re.compile(HOST)

# account@host wherever it stands: the account starts at a letter or underscore after no word character, dot, at sign or hyphen, a slash or a backslash a boundary, and runs over LOCAL_CHARACTER, a plus tag within, then the at sign and HOST, by name.
ACCOUNT_AT_HOST = re.compile(
    rf"(?<![\w.@-])(?P<account>[A-Za-z_]{LOCAL_CHARACTER}*)@(?P<host>{HOST})"
)

# Hosts that are a URL scheme when :// follows, fn@http://x, or git when a plus follows, pkg@git+https://x: code, where ember@git:org/repo.git is a person's target at a bare host.
SCHEMES = frozenset(
    {"http", "https", "ftp", "ftps", "file", "git", "ssh", "s3", "gs", "ws", "wss"}
)

# Hosts that are a digest's algorithm when a colon and hex follow, image@sha256:9f86d0...: code.
DIGESTS = frozenset({"sha256", "sha512", "sha384", "sha1", "md5"})

# What follows a digest's algorithm: a colon and seven hex digits or more.
DIGEST_TAIL = re.compile(r"^:[0-9A-Fa-f]{7}")

# Hosts that are a package alias when a colon follows, pkg@npm:other, pkg@workspace:*: code, since no host is named so.
ALIASES = frozenset({"npm", "workspace", "link", "catalog", "github", "portal", "jsr"})

# A host that is a systemd unit's instance suffix: unit@instance.service names a service, never a person.
SYSTEMD_HOST = re.compile(
    r"\.(?:service|socket|timer|target|mount|automount|path|slice|scope|swap|device)$",
    re.IGNORECASE,
)

# A prerelease suffix as a version pin writes it: a hyphen, a stage word, digits and dotted digits, 1.0.0-beta.1, 2.0-rc1, 1.2.3-SNAPSHOT.
PRERELEASE = (
    r"-(?:alpha|beta|rc|pre|dev|snapshot|next|canary|nightly|preview|ga|m)\d*(?:\.\d+)*"
)

# A host that is a version or a tag as a package pin names it, a version token alone: name@1.2.3, name@18, name@v2, name@2.0.0-beta.1, name@latest. A dotted host after a version-like part, v2.relay.test, and a dotted quad are hosts.
VERSION_HOST = re.compile(
    rf"^(?!\d+(?:\.\d+){{3}}$)(?:v?\d+(?:\.\d+)*(?:{PRERELEASE})?"
    r"|latest|next|stable|canary|beta|alpha|rc\d*|main|master|head)$",
    re.IGNORECASE,
)

# A package's name as a pin writes it: letters, digits, dots, hyphens and underscores, no plus tag.
PACKAGE_WORD = re.compile(r"^[A-Za-z_][\w.-]*$")

# An address as a host.
DOTTED_QUAD_HOST = re.compile(r"^\d+(?:\.\d+){3}$")

# A mail-shaped host: name parts and a top-level part of letters.
MAIL_HOST = re.compile(r"^(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}$")

# A host of hex alone, seven characters or more: an image digest, an object id, a Java toString.
HEX = re.compile(r"^[0-9a-f]{7,}$", re.IGNORECASE)

# Domains that name no person: example.com, .org and .net, .invalid and localhost, reserved by RFC 6761, left by every pass. A .test address is replaced like any other, so a test can hand the rule one.
PLACEHOLDER_DOMAIN = re.compile(
    r"(?:^|\.)example\.(?:com|org|net)$|\.(?:invalid|localhost)$", re.IGNORECASE
)

# An account's one word: letters, digits, hyphens and underscores, dots inside it, never a dot last, so a sentence's final period stays.
ACCOUNT_WORD = r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*"

# Where a complete address begins, as the address pass reads one: the rest of a local part, LOCAL_CHARACTER, the at sign and LONG_HOST, both by name, the shortest host the pass takes. Every detector that stops before an address uses this lookahead.
NO_ADDRESS_AHEAD = rf"(?!{LOCAL_CHARACTER}*@{LONG_HOST})"

# Where a one-word account ends: at a path boundary, before no dotted continuation and before no complete address, the address pass's whole, so an at sign with no host or a one-character one ends a home. The one rule for the POSIX and the Windows home.
ACCOUNT_END = rf"(?![\w-])(?!\.[\w-]){NO_ADDRESS_AHEAD}"

# A home folder on a POSIX system and its account: /home/<account>, /Users/<account>, the account ending by ACCOUNT_END, so /home/ember@relay.test is the token pass's whole. The Windows rule runs first and what it wrote is the scrub's own here.
POSIX_HOME = re.compile(rf"((?:/home/|/Users/))({ACCOUNT_WORD}){ACCOUNT_END}")

# The characters Windows forbids in an account name, from the SAM account name rules on learn.microsoft.com (USER_INFO_0 and the sAMAccountName schema): any of them after a name ends it.
ACCOUNT_FORBIDDEN = '"/\\[]:;|=,+*?<>'

# Where a line or a field ends, no part of any name: a carriage return, a line feed, a tab.
LINE_BOUNDARY = "\r\n\t"

# The closing delimiters a quoted or bracketed home can end in, enders too: the three ASCII closing brackets, the apostrophe, a code span's backtick and the typographic closing quotes U+2019, U+201D and U+00BB. The double quote is forbidden already.
ACCOUNT_CLOSERS = ")]}'`\u2019\u201d\u00bb"

# Sentence punctuation, one mark or a run of them, which ends a name before an ender, a space or the text's end.
SENTENCE_PUNCTUATION = ".!?"


def character_class(characters: str) -> str:
    """The characters as one regex class, each escaped."""

    return "[" + "".join(re.escape(character) for character in characters) + "]"


# What ends a name outright: the union of the three sets minus the colon, a drive's, so a drive letter after a one-word account is a new path.
ACCOUNT_ENDERS = ACCOUNT_FORBIDDEN.replace(":", "") + LINE_BOUNDARY + ACCOUNT_CLOSERS

# What ends the second word of a two-word Windows account: an ender, the text's end, or a run of sentence punctuation before an ender, a space or the end, composed from the names above and never retyped.
ACCOUNT_FOLLOW = (
    rf"(?={character_class(ACCOUNT_ENDERS)}|$"
    rf"|{character_class(SENTENCE_PUNCTUATION)}+(?:{character_class(ACCOUNT_ENDERS + ' ')}|$))"
)

# A Windows home: a drive letter and colon at a token start, never after an at sign, Users in any case, backslashes or slashes, two account words when ACCOUNT_FOLLOW ends the second, else one ending by ACCOUNT_END.
WINDOWS_HOME = re.compile(
    r"(?<![\w.@-])([A-Za-z]:(?:\\+|/)(?i:users)(?:\\+|/))"
    rf"({ACCOUNT_WORD} [A-Za-z0-9_-]+{ACCOUNT_FOLLOW}"
    rf"|{ACCOUNT_WORD}{ACCOUNT_END})"
)

# A dotted quad that is no version string's neighbour, a sentence's final period allowed.
DOTTED_QUAD = re.compile(
    rf"{START}(\d{{1,3}})\.(\d{{1,3}})\.(\d{{1,3}})\.(\d{{1,3}}){END}"
)

# A host name under a suffix that never leaves a private network, not followed by a file extension, never one the scrub wrote under a fictional zone.
PRIVATE_HOSTNAME = re.compile(
    rf"{START_HOST}(?!(?:[A-Za-z0-9-]+\.)*(?:{ZONE_ALTERNATION})(?![\w-]))"
    rf"((?:[A-Za-z0-9-]+\.)+(?:{PRIVATE_SUFFIXES}))(?![\w-])(?!\.[A-Za-z])",
    re.IGNORECASE,
)

# Accounts a scaffold, a CI or cloud image, a tutorial or a role mailbox names, no person's: an exact word, never a tail, so devuser is a person. A home folder, an address, a prompt or a target with one stays, and a plus tag makes it no generic account.
GENERIC_ACCOUNTS = frozenset(
    {
        "user",
        "username",
        "yourname",
        "youruser",
        "your_user",
        "your-user",
        "your_username",
        "your-username",
        "someone",
        "runner",
        "ubuntu",
        "root",
        "openhands",
        "vscode",
        "codespace",
        "gitpod",
        "coder",
        "node",
        "circleci",
        "travis",
        "jenkins",
        "admin",
        "administrator",
        "test",
        "example",
        "me",
        "git",
        "noreply",
        "no-reply",
        "info",
        "support",
        "hello",
        "contact",
        "sales",
        "team",
        "dev",
        "developer",
        "ec2-user",
        "azureuser",
        "guest",
        "nobody",
        "daemon",
        "www-data",
        "postgres",
        "mysql",
        "redis",
        "deploy",
        "ci",
        "bot",
        "service",
        "docker",
        "vagrant",
        "pi",
    }
)

# A line of the replacement list that is a remark.
COMMENT = "#"


def read_replacements(path: Path) -> Replacements:
    """The list's pairs: per line the text to replace, a tab, its replacement. A blank line or a # line is skipped.

    Raises:
        ValueError: a line has no tab.
    """

    pairs = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip() == "" or line.startswith(COMMENT):
            continue

        old, tab, new = line.partition("\t")
        if tab == "" or old == "":
            raise ValueError(
                f"{path}:{number}: expected the text, a tab, its replacement"
            )

        pairs.append((old, new))

    return tuple(pairs)


def is_global(text: str) -> bool:
    """Whether the dotted quad is an address at all and one the internet routes, as the ipaddress module reads it."""

    try:
        address = ipaddress.IPv4Address(text)
    except ValueError:
        return False

    return address.is_global


def seed_of(origin: str | bytes) -> int:
    """A seed from what a run is before the scrub, its session bytes, and never from the scrubbed bytes the seed feeds: identical raw content gets identical placeholders and one session id, and a rerun the same bytes."""

    data = origin.encode("utf-8") if isinstance(origin, str) else origin

    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


def letters(name: str) -> str:
    """The name's ASCII letters alone, lower case: an apostrophe, a hyphen or an accent would leave a login or a mail local part no detector or shell takes whole."""

    plain = (
        unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    )

    return "".join(character for character in plain if character.isalpha()).lower()


@dataclass(frozen=True)
class Identity:
    """One person the scrub invents: the login, first initial, surname and two digits, which names the home folder, the login target and the mail local part alike, so the login carries a first name's initial alone."""

    login: str


class Identities:
    """The run's persons in order, from the generator seeded by the run: a login of first initial, surname and two digits, each unique within the run."""

    def __init__(self, seed: int) -> None:
        self.person = Person(locale=LOCALE, seed=seed)
        self.random = random.Random(seed)
        self.taken: set[str] = set()

    def next(self) -> Identity:
        """The next person, taken until the login is new to the run."""

        while True:
            first = letters(self.person.first_name())
            last = letters(self.person.last_name())
            if not first or not last:
                continue

            login = f"{first[0]}{last}{self.random.randrange(100):02d}"
            if login in self.taken:
                continue

            self.taken.add(login)
            return Identity(login)


def is_reserved_domain(host: str) -> bool:
    """Whether the host is a domain reserved from resolution or the loopback, which names no one and which every pass leaves whole."""

    return host.lower() == "localhost" or PLACEHOLDER_DOMAIN.search(host) is not None


def is_code(account: str, host: str, after: str) -> bool:
    """Whether account@host is code by its own shape, nothing around it read but what follows the host.

    One character on either side, a@b, x@relay.test, a scheme before ://, git before a plus, a
    digest's algorithm before a colon and hex, a package alias before a colon, a hex host, a systemd
    instance, or a package pinned to a version or a tag.
    """

    lowered = host.lower()

    return (
        len(account) < 2
        or len(host) < 2
        or (lowered in SCHEMES and after.startswith("://"))
        or (lowered == "git" and after.startswith("+"))
        or (lowered in DIGESTS and DIGEST_TAIL.match(after) is not None)
        or (lowered in ALIASES and after.startswith(":"))
        or HEX.match(host) is not None
        or SYSTEMD_HOST.search(host) is not None
        or (
            VERSION_HOST.match(host) is not None
            and PACKAGE_WORD.match(account) is not None
        )
    )


def person_key(account: str) -> str:
    """The key one person is known by across every pass, from an account, a local part or a credential's user name: the plus tag off and the case folded, so ember, Ember and ember+tag are one person wherever each stands.

    An empty key is no person: when the tag strip leaves nothing, a user name that is a plus tag
    alone, the account keys whole, so +tag1 and +tag2 are two persons.
    """

    base = account.partition("+")[0]

    return (base or account).lower()


def replaced(text: str, pairs: Replacements) -> tuple[str, int]:
    """The text with every pair replaced in list order, and how many replacements were made."""

    made = 0
    for old, new in pairs:
        hits = text.count(old)
        if hits == 0:
            continue

        text = text.replace(old, new)
        made += hits

    return text, made


@dataclass
class Ledger:
    """One run's pass: the generator seeded by the run, the placeholder each value got, so a value reads the same in every message, and the counts.

    Attributes:
        seed: the run's seed, from seed_of.
    """

    seed: int = 0
    people: dict[str, Identity] = field(default_factory=dict)
    hosts: dict[str, str] = field(default_factory=dict)
    hostnames: dict[str, str] = field(default_factory=dict)
    listed_count: int = 0
    scaffold_count: int = 0
    credential_count: int = 0
    email_count: int = 0
    home_path_count: int = 0
    host_count: int = 0
    hostname_count: int = 0
    target_count: int = 0
    leftovers: int = 0

    def __post_init__(self) -> None:
        self.random = random.Random(self.seed)
        self.zone = ZONES[self.seed % len(ZONES)]
        identities = Identities(self.seed)
        # The run's first OWN_LOGINS persons, made up front, and every one made after them: their logins
        # are what the detectors skip, so nothing the scrub wrote is read as a person again.
        self.ahead = [identities.next() for _ in range(OWN_LOGINS)]
        self.identities = identities
        self.own_logins = {identity.login for identity in self.ahead}
        self.taken: set[str] = set()
        self.role_counts: dict[str, int] = {}

    def is_placeholder_account(self, account: str) -> bool:
        """Whether the account names no person: a generic word, exactly, or a login of the run's own."""

        return account.lower() in GENERIC_ACCOUNTS or account in self.own_logins

    def person(self, account: str) -> Identity:
        """The person an account stands for, by first appearance under person_key: one person for an address, its capitalised twin, its plus-tagged form, a credential's user name, a login target's account and a home folder's account alike."""

        return self.identity_for(person_key(account))

    def identity_for(self, key: str) -> Identity:
        """The identity a key stands for, by first appearance: the next of the run's own logins, made up front or after them."""

        if key not in self.people:
            identity = self.ahead.pop(0) if self.ahead else self.identities.next()
            self.own_logins.add(identity.login)
            self.people[key] = identity

        return self.people[key]

    def credential(self, found: re.Match[str]) -> str:
        """The URL's user info as the person's login and @, the password gone with the name.

        A user info that is a password alone is its own person, keyed by the whole password, case
        aside, since a plus is valid there and no tag. Without a password, a login of the
        run's own stays, and so does a name at a host the scrub wrote, the scrub's own under any seed.
        With a password, nothing stays, a collision with a login of the run's own included.
        """

        name, password = found.group(1), found.group(2)
        host = HOST_AFTER.match(found.string, found.end())
        if password is None and (
            name in self.own_logins or (host and UNDER_ZONE.search(host.group(0)))
        ):
            return found.group(0)

        self.credential_count += 1
        identity = (
            self.person(name) if name else self.identity_for(found.group(0).lower())
        )

        return f"{identity.login}@"

    def home_path(self, found: re.Match[str]) -> str:
        """The home folder with its account made the person's login. A generic account, or a login of the run's own, stays."""

        prefix, account = found.group(1), found.group(2)
        if self.is_placeholder_account(account):
            return found.group(0)

        self.home_path_count += 1
        return f"{prefix}{self.person(account).login}"

    def host(self, found: re.Match[str]) -> str:
        """The address's private address by first appearance, under 10/8 or 172.16/12, new to the run. An address the internet does not route, or no address, stays."""

        address = found.group(0)
        if not is_global(address):
            return address

        if address not in self.hosts:
            self.hosts[address] = self.private_address()

        self.host_count += 1
        return self.hosts[address]

    def private_address(self) -> str:
        """A private address new to the run."""

        while True:
            if self.random.randrange(2):
                made = f"10.{self.random.randrange(256)}.{self.random.randrange(256)}.{self.random.randrange(1, 255)}"
            else:
                made = f"172.{self.random.randrange(16, 32)}.{self.random.randrange(256)}.{self.random.randrange(1, 255)}"

            if made not in self.taken:
                self.taken.add(made)
                return made

    def hostname(self, found: re.Match[str]) -> str:
        """The host name's placeholder, the one target_host gives the same host, counted as a host name."""

        self.hostname_count += 1
        return self.target_host(found.group(1))

    def placed(self, found: re.Match[str]) -> str:
        """The account@host as the run writes it, read by the token's own shape and its host alone.

        Code, a reserved domain, a generic account and the scrub's own stay whole. Every other token is a person's, replaced
        whatever stands around it, its plus tag gone with the account: the login at the run's zone
        where the host is mail-shaped and public, the login at the address where the host is one,
        the login at a role host under the zone where the host is under a private suffix or a bare
        word.
        """

        account, host = found.group("account"), found.group("host")
        after = found.string[found.end() : found.end() + 8]
        if (
            UNDER_ZONE.search(host) is not None
            or is_reserved_domain(host)
            or self.is_placeholder_account(account)
            or is_code(account, host, after)
        ):
            return found.group(0)

        login = self.person(account).login
        if DOTTED_QUAD_HOST.match(host):
            self.target_count += 1
            return f"{login}@{host}"

        if PRIVATE_SUFFIX_HOST.search(host) is None and MAIL_HOST.match(host):
            self.email_count += 1
            return f"{login}@{self.zone}"

        self.target_count += 1
        return f"{login}@{self.target_host(host)}"

    def target_host(self, host: str) -> str:
        """The host of a login target as the run writes it: a role host under the run's zone by first appearance, the one the hostname pass gives the same host."""

        lowered = host.lower()
        if lowered not in self.hostnames:
            self.hostnames[lowered] = self.host_name()

        return self.hostnames[lowered]

    def host_name(self) -> str:
        """A host name new to the run: a role word chosen by the seed and that role's next number, unbounded."""

        role = self.random.choice(ROLES)
        self.role_counts[role] = self.role_counts.get(role, 0) + 1

        return f"{role}-{self.role_counts[role]:02d}.{self.zone}"


def scrubbed(
    text: str, ledger: Ledger, scaffold: Replacements, listed: Replacements
) -> str:
    """The text after the pass: the private list first, since a named replacement wins over a generic one, then the scaffold's strings, then each class to its placeholder.

    Every account@host goes through the token pass before the host names, so a target's host is
    placed through the target and the hostname pass gives the same host the same name.
    """

    text, made = replaced(text, listed)
    ledger.listed_count += made

    text, made = replaced(text, scaffold)
    ledger.scaffold_count += made

    text = URL_USERINFO.sub(ledger.credential, text)
    text = WINDOWS_HOME.sub(ledger.home_path, text)
    text = POSIX_HOME.sub(ledger.home_path, text)
    text = DOTTED_QUAD.sub(ledger.host, text)
    text = ACCOUNT_AT_HOST.sub(ledger.placed, text)

    return PRIVATE_HOSTNAME.sub(ledger.hostname, text)


class MergedKeysError(HouseRefusal, ValueError):
    """Two keys of a call's arguments scrubbed to one: a merge would drop the first value in silence and make two sessions hash alike, so the pass refuses the mapping by its place."""

    def __init__(self, place: Place) -> None:
        self.place = ".".join(str(part) for part in place)
        super().__init__(f"the scrub would merge two keys at {self.place}")


def scrubbed_value(
    value: JsonValue,
    ledger: Ledger,
    scaffold: Replacements,
    listed: Replacements,
    place: Place,
) -> JsonValue:
    """A call's arguments after the pass: every text in them, however nested, through scrubbed, a mapping's keys as its values; a number, a truth and a null as they are.

    A place names a mapping's child by its key's position among the keys, never the key's text,
    which is a stored value.

    Raises:
        MergedKeysError: two keys of one mapping scrubbed to the same key, said by the mapping's place.
    """

    if isinstance(value, str):
        return scrubbed(value, ledger, scaffold, listed)

    if isinstance(value, dict):
        mapping = {
            scrubbed(key, ledger, scaffold, listed): scrubbed_value(
                item, ledger, scaffold, listed, (*place, index)
            )
            for index, (key, item) in enumerate(value.items())
        }
        if len(mapping) != len(value):
            raise MergedKeysError(place)

        return mapping

    if isinstance(value, list):
        return [
            scrubbed_value(item, ledger, scaffold, listed, (*place, index))
            for index, item in enumerate(value)
        ]

    return value


def scrubbed_call(
    call: ToolCall,
    ledger: Ledger,
    scaffold: Replacements,
    listed: Replacements,
    place: Place,
) -> dict[str, object]:
    """The call after the pass, as a document for the run's contract to read back with the row: its name as a text, its arguments through scrubbed_value under their place, None staying none; an emptied name is then refused at its place.

    Raises:
        MergedKeysError: two keys of the arguments scrubbed to one.
    """

    arguments = call.arguments
    if arguments is not None:
        arguments = scrubbed_value(arguments, ledger, scaffold, listed, place)

    return {
        "name": scrubbed(call.name, ledger, scaffold, listed),
        "arguments": arguments,
    }

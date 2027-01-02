"""Every command's --help is held to the tree's rules, read from the live parsers alone, since no stored text says what a help should be.

The rules are the ones the tree's commands follow today, read off their texts. An argument's help,
the -h action's, a sub-command's listing line and a listing's own help included, is read as argparse
shows it, its %(default)s and %(prog)s filled and its ends trimmed: it opens with a lowercase letter
and ends without a period, a "(default: ...)" close included, and none is hidden by SUPPRESS. A
description, where a command has one, is whole sentences: it opens with a capital letter or a file
name (`run.yaml holds ...`, a stem, a period and a suffix) and ends with a period. An epilog ends on
its example command line, without a period, and is held to the width and the leak rule alone. Every
line of a command's help at 100 columns fits the width; a parent lists every sub-command with a help
line, since add_parser without one leaves a command parseable yet hidden; and every sub-parser
names itself, its usage opening with its parent's path and its command default itself, the
Subcommands rule main's error line relies on.

No help, description or epilog names a value the leak class forbids: a path under a home folder (a
tilde, a user's tilde, /home or /Users), a file URL, an email, or a URL whose host, by the browser's
parser the pack scanner wraps, is neither an RFC 2606 name nor a loopback or documentation address,
the stand-ins the examples use. The pack's own scanner is not the reader here: it reads a URL's
path, `/chat/completions`, as a path and `api.example` as a private host.

Every parser of the tree wraps through the tree's HelpFormatter, which breaks no word: textwrap, which
argparse wraps through, breaks a hyphenated word at its hyphen, and --api- alone at a line end reads as
another name to a line-based check over the texts. The pins hold at every width from 100 to 160 columns
over the tree's texts and over a hand-written command carrying what a command may carry tomorrow, and
the library's own formatter is seen breaking that command's text, so the pins are known to go red.

Each rule's finder is seen naming its fault on a planted command carrying that one fault, through
the same reading the tree's commands pass, so a check that cannot fail is caught beside the ones
that pass. A finding names a place, a flag or a sub-command of the tree, and a kind, never the text.
"""

import argparse
import ipaddress
import re
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager

import pytest

from thirdviewbench.arguments import HelpFormatter, Parser
from thirdviewbench.cli import build_parser
from thirdviewbench.pack.leaks import DOCUMENTATION, urls_in

# The terminal width every text is rendered at; argparse wraps two short of it.
COLUMNS = "100"

# The widths the wrap is checked at, COLUMNS first: the wrap points fall elsewhere at each, so a name whole at every one is whole by the formatter, not by the width.
WIDTHS = [str(width) for width in range(100, 161)]

# A literal no help line holds whole at COLUMNS, a URL with hyphenated segments: textwrap would break it at a hyphen first and mid-word after.
LITERAL = "https://api.example/v1/" + "/".join(["an-example-segment"] * 5)

# A path under a home folder, at a word's start: a tilde, a user's tilde, /home or /Users, then a segment.
HOME_PATH = re.compile(r"(?<![\w/.])(?:~[\w-]*|/home|/Users)/")

# A file URL: the file scheme, in any case, at a scheme's start and a slash after its colon, the file root `file:/` included; `file:` before a space is prose.
FILE_URL = re.compile(r"(?<![\w+.-])file:/", re.IGNORECASE)

# An email: a local part, an at sign and a dotted domain, none of them holding a space.
EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")

# A file name opening a description: a stem, a period and a suffix, a comma, colon or semicolon after it allowed; a bare period is none.
FILE_NAME = re.compile(r"[\w-]+\.\w+[,:;]?")

# The RFC 2606 names a help may carry: the reserved top-level labels, and the reserved second-level domains with their subdomains.
EXAMPLE_TOP = frozenset(("example", "test", "invalid", "localhost"))
EXAMPLE_SECOND = frozenset(("example.com", "example.net", "example.org"))

# The place of a subparsers action's own help, which argparse shows under the choices line.
LISTING = "the sub-command listing"


def commands(parser: argparse.ArgumentParser) -> Iterator[argparse.ArgumentParser]:
    """`parser` and every sub-parser under it, depth first in the order the tree declares them; an alias names the same parser, yielded once."""

    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in dict.fromkeys(action.choices.values()):
                yield from commands(sub)


def planted(**kwargs: object) -> Parser:
    """A hand-written command with what a command of the tree may carry tomorrow: a long hyphenated flag, a help of hyphenated names, and LITERAL in a help and in the epilog; `kwargs` reach Parser, so the control builds it on argparse's formatter."""

    parser = Parser(
        prog="example-command",
        description=(
            "A hand-written command whose help carries what a command of the tree may carry "
            "tomorrow: a long hyphenated flag, a help running through hyphenated names, and a "
            "literal no line holds whole."
        ),
        epilog=f"For example: %(prog)s --a-long-hyphenated-flag-name VALUE --base-url {LITERAL}",
        **kwargs,
    )
    parser.add_argument(
        "--a-long-hyphenated-flag-name",
        metavar="VALUE",
        help=(
            "the value, read as --api-key-env, --headers-env, --backoff-cap, --max-output-tokens, "
            "--parallel-cap and --relay-patterns read theirs; a hyphenated name wrapped at its "
            "hyphen would read as a flag the tree does not have"
        ),
    )
    parser.add_argument(
        "--base-url",
        metavar="URL",
        help=f"the base URL as given, for example {LITERAL}, kept whole on a line of its own",
    )

    return parser


def planted_help(**kwargs: object) -> Parser:
    """The planted command with one more flag, --example-flag, added with `kwargs` as add_argument takes them, so a control plants one help at a time."""

    parser = planted()
    parser.add_argument("--example-flag", **kwargs)

    return parser


def planted_branch(**kwargs: object) -> Parser:
    """The planted command with a sub-command `example` under add_subparsers(**kwargs), added by add_parser(name) alone, so the control plants a command the parent does not list, or a listing help of its own."""

    parser = planted()
    parser.add_subparsers(**kwargs).add_parser("example")

    return parser


def planted_outside_branch() -> Parser:
    """The planted command with a listed sub-command `example` under argparse's own subparsers action, so the control plants a command that does not name itself."""

    parser = planted()
    branch = parser.add_subparsers(action=argparse._SubParsersAction)
    branch.add_parser("example", help="the example sub-command")

    return parser


# The tree as the program builds it, walked once for the tests; below the walk since it needs it.
PARSERS = list(commands(build_parser()))

# What the wrap pins read: the tree's parsers and the planted command.
CHECKED = [*PARSERS, planted()]


@contextmanager
def plain_terminal(columns: str) -> Generator[None]:
    """The environment --help renders under on a plain terminal `columns` wide and uncolored, whatever the terminal at hand."""

    with pytest.MonkeyPatch.context() as patched:
        patched.setenv("COLUMNS", columns)
        # argparse colors the help on a color-capable tty unless PYTHON_COLORS says no, and a developer's run is on one.
        patched.setenv("PYTHON_COLORS", "0")

        yield


def rendered(parser: argparse.ArgumentParser, columns: str = COLUMNS) -> str:
    """The help text of `parser` as --help prints it on a plain terminal `columns` wide and uncolored, whatever the terminal at hand."""

    with plain_terminal(columns):
        return parser.format_help()


def shown(parser: argparse.ArgumentParser, action: argparse.Action) -> str | None:
    """`action`'s help as argparse shows it under `parser`: None and SUPPRESS as given, else the text with its %(default)s and the other %(...)s references filled by the parser's formatter, its ends trimmed as the wrap trims them."""

    if action.help is None or action.help is argparse.SUPPRESS:
        return action.help

    with plain_terminal(COLUMNS):
        return parser._get_formatter()._expand_help(action).strip()


def split_names(text: str) -> list[str]:
    """What the wrap split in the help text `text`, one line each: a line ending with a hyphen, half a hyphenated name, and a usage line whose brackets do not pair, half a [--flag VALUE] group."""

    lines = text.splitlines()
    usage = text.split("\n\n", 1)[0].splitlines()

    hyphenated = [
        f"line {number} ends with a hyphen"
        for number, line in enumerate(lines, 1)
        if line.endswith("-")
    ]
    unpaired = [
        f"usage line {number} splits a flag group"
        for number, line in enumerate(usage, 1)
        if line.count("[") != line.count("]")
    ]

    return hyphenated + unpaired


def help_strings(parser: argparse.ArgumentParser) -> list[tuple[str, str | None]]:
    """Every argument of `parser`, every sub-command it lists and the listing's own help where one is given, each as argparse shows it: the place is the flag names, a positional's name, `listing NAME` for a sub-command's line, or LISTING."""

    strings: list[tuple[str, str | None]] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            if action.help is not None:
                strings.append((LISTING, shown(parser, action)))
            strings.extend(
                (f"listing {choice.dest}", shown(parser, choice))
                for choice in action._choices_actions
            )
            continue

        strings.append(
            (" ".join(action.option_strings) or action.dest, shown(parser, action))
        )

    return strings


def prose(parser: argparse.ArgumentParser) -> list[tuple[str, str]]:
    """Every text of `parser`'s help a value could hide in, with its place: the description and the epilog where given, their %(prog)s filled as argparse fills it, and every help string shown."""

    texts = [
        (place, text % {"prog": parser.prog} if "%(prog)" in text else text)
        for place, text in (
            ("description", parser.description),
            ("epilog", parser.epilog),
        )
        if text
    ]
    texts.extend(
        (place, text)
        for place, text in help_strings(parser)
        if text and text is not argparse.SUPPRESS
    )

    return texts


def example_host(hostname: str) -> bool:
    """Whether a URL's host is a stand-in: an RFC 2606 name, or a loopback or documentation address, brackets off."""

    name = hostname.strip("[]").rstrip(".")
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        labels = name.split(".")
        return labels[-1] in EXAMPLE_TOP or ".".join(labels[-2:]) in EXAMPLE_SECOND

    return address.is_loopback or any(address in network for network in DOCUMENTATION)


def named_value(text: str) -> str | None:
    """The kind of value the leak class forbids that `text` names, None when it names none: a path under a home folder, a file URL, an email, or a URL with a host that is no stand-in."""

    if HOME_PATH.search(text):
        return "a path under a home folder"

    if FILE_URL.search(text):
        return "a file URL"

    if EMAIL.search(text):
        return "an email"

    if any(span.hostname and not example_host(span.hostname) for span in urls_in(text)):
        return "a host"

    return None


def help_faults(parser: argparse.ArgumentParser) -> list[str]:
    """What keeps `parser`'s help strings from the rule, one line each by place and kind: a help hidden by SUPPRESS, one missing or empty, one opening with no lowercase letter, one ending with a period, and a text naming a forbidden value."""

    faults = []
    for place, text in help_strings(parser):
        if text is argparse.SUPPRESS:
            faults.append(f"{place} is hidden")
            continue
        if not text:
            faults.append(f"{place} has no help")
            continue

        if not text[0].islower():
            faults.append(f"{place} opens with no lowercase letter")
        if text.endswith("."):
            faults.append(f"{place} ends with a period")

    faults.extend(
        f"{place} names {kind}"
        for place, text in prose(parser)
        if (kind := named_value(text)) is not None
    )

    return faults


def wide_lines(parser: argparse.ArgumentParser) -> list[str]:
    """The lines of `parser`'s help at COLUMNS longer than the width, one line each by number and length."""

    return [
        f"line {number} is {len(line)} characters"
        for number, line in enumerate(rendered(parser).splitlines(), 1)
        if len(line) > int(COLUMNS)
    ]


def listing_faults(parser: argparse.ArgumentParser) -> list[str]:
    """What keeps `parser` and its sub-commands from naming each other, one line each: a sub-command the parent does not list, one whose usage does not open with the parent's path and its name, and one whose command default is not itself."""

    faults = []
    for action in parser._actions:
        if not isinstance(action, argparse._SubParsersAction):
            continue

        listed = {choice.dest for choice in action._choices_actions}
        for name, sub in action.choices.items():
            if name not in listed:
                faults.append(f"{name} is not listed")
            if sub.prog != f"{parser.prog} {name}":
                faults.append(f"{name} does not open its usage with the parent's path")
            if sub.get_default("command") is not sub:
                faults.append(f"{name} does not name itself as the command")

    return faults


def description_faults(parser: argparse.ArgumentParser) -> list[str]:
    """What keeps `parser`'s description from reading as whole sentences, where it has one: an empty text, an opening that is neither a capital letter nor a file name, and a close without a period."""

    text = parser.description
    if text is None:
        return []
    if not text.strip():
        return ["the description is empty"]

    faults = []
    first = text.split()[0]
    if not (first[0].isupper() or FILE_NAME.fullmatch(first)):
        faults.append(
            "the description opens with neither a capital letter nor a file name"
        )
    if not text.rstrip().endswith("."):
        faults.append("the description ends without a period")

    return faults


# The negative controls, one planted fault each: the finder, the planted command and the faults it names there, and nothing else.
CONTROLS: list[
    tuple[str, Callable[[argparse.ArgumentParser], list[str]], Parser, list[str]]
] = [
    (
        "an argument without a help",
        help_faults,
        planted_help(),
        ["--example-flag has no help"],
    ),
    (
        "an empty help",
        help_faults,
        planted_help(help=""),
        ["--example-flag has no help"],
    ),
    (
        "a help opening as a sentence",
        help_faults,
        planted_help(help="Reads the example file"),
        ["--example-flag opens with no lowercase letter"],
    ),
    (
        "a help closing as a sentence",
        help_faults,
        planted_help(help="reads the example file."),
        ["--example-flag ends with a period"],
    ),
    (
        "a help written as a sentence, a space after its period",
        help_faults,
        planted_help(help="Reads the example file. "),
        [
            "--example-flag opens with no lowercase letter",
            "--example-flag ends with a period",
        ],
    ),
    (
        "a help hidden by SUPPRESS",
        help_faults,
        planted_help(help=argparse.SUPPRESS),
        ["--example-flag is hidden"],
    ),
    (
        "a help naming a home path",
        help_faults,
        planted_help(help="the folder, for example /home/example/notes"),
        ["--example-flag names a path under a home folder"],
    ),
    (
        "a help naming a home path through its default",
        help_faults,
        planted_help(
            help="the folder, read from %(default)s", default="~example/notes"
        ),
        ["--example-flag names a path under a home folder"],
    ),
    (
        "a help naming a file URL",
        help_faults,
        planted_help(help="the notes, for example FILE:///opt/example/notes"),
        ["--example-flag names a file URL"],
    ),
    (
        "a help naming the file root by one slash",
        help_faults,
        planted_help(help="the notes, under file:/ as the browser reads it"),
        ["--example-flag names a file URL"],
    ),
    (
        "a help saying file before a colon",
        help_faults,
        planted_help(help="the profile file: its stem names the set"),
        [],
    ),
    (
        "a help naming an email",
        help_faults,
        planted_help(help="the address, for example someone@example.com"),
        ["--example-flag names an email"],
    ),
    (
        "a help naming a host",
        help_faults,
        planted_help(help="the base URL, for example https://gateway.internal/v1"),
        ["--example-flag names a host"],
    ),
    (
        "a listing help written as a sentence over a home path",
        help_faults,
        planted_branch(help="The example sub-command, under /home/example/notes."),
        [
            f"{LISTING} opens with no lowercase letter",
            f"{LISTING} ends with a period",
            f"{LISTING} names a path under a home folder",
        ],
    ),
    (
        "a listing hidden by SUPPRESS",
        help_faults,
        planted_branch(help=argparse.SUPPRESS),
        [f"{LISTING} is hidden"],
    ),
    (
        "a literal longer than the width",
        wide_lines,
        planted(),
        ["line 14 is 142 characters", "line 18 is 117 characters"],
    ),
    (
        "a sub-command the parent does not list",
        listing_faults,
        planted_branch(),
        ["example is not listed"],
    ),
    (
        "a sub-command outside the tree's subparsers action",
        listing_faults,
        planted_outside_branch(),
        ["example does not name itself as the command"],
    ),
    (
        "an empty description",
        description_faults,
        Parser(prog="example-command", description=" "),
        ["the description is empty"],
    ),
    (
        "a description that is a fragment",
        description_faults,
        Parser(prog="example-command", description="a fragment of a sentence"),
        [
            "the description opens with neither a capital letter nor a file name",
            "the description ends without a period",
        ],
    ),
    (
        "a description of one lowercase word",
        description_faults,
        Parser(prog="example-command", description="reads."),
        ["the description opens with neither a capital letter nor a file name"],
    ),
    (
        "a description opening with a file name",
        description_faults,
        Parser(prog="example-command", description="run.yaml holds the record."),
        [],
    ),
]


@pytest.mark.parametrize("parser", PARSERS, ids=[parser.prog for parser in PARSERS])
def test_every_help_string_is_a_fragment_naming_no_forbidden_value(
    parser: argparse.ArgumentParser,
) -> None:
    """Every argument and listed sub-command of the command has a help opening with a lowercase letter and ending without a period, and no text of its help names a home path, an email or a host.

    So a flag added without a help, a help written as a sentence and an example taken from a real
    machine are each named by their command and flag.
    """

    faults = help_faults(parser)

    assert not faults, f"{len(faults)} help faults, {', '.join(faults)}"


@pytest.mark.parametrize("parser", PARSERS, ids=[parser.prog for parser in PARSERS])
def test_every_rendered_line_fits_the_width(parser: argparse.ArgumentParser) -> None:
    """No line of the command's help at COLUMNS is longer than the width, so a literal the formatter keeps whole past the margin, a long choices list or a long metavar is named by its command and line."""

    wide = wide_lines(parser)

    assert not wide, f"{len(wide)} lines over {COLUMNS} columns, {', '.join(wide)}"


@pytest.mark.parametrize("parser", PARSERS, ids=[parser.prog for parser in PARSERS])
def test_every_subcommand_is_listed_and_names_itself(
    parser: argparse.ArgumentParser,
) -> None:
    """Every sub-command of the command is listed in its help with a help line, opens its usage with the parent's path and its name, and names itself as the command.

    So a command added by add_parser(name) alone and a branch built on argparse's own subparsers
    action are both named by their parent.
    """

    faults = listing_faults(parser)

    assert not faults, f"{len(faults)} listing faults, {', '.join(faults)}"


@pytest.mark.parametrize("parser", PARSERS, ids=[parser.prog for parser in PARSERS])
def test_a_description_is_whole_sentences(parser: argparse.ArgumentParser) -> None:
    """The command's description, where it has one, opens with a capital letter or a file name and ends with a period, so a description written as a fragment, as the help strings are, is named by its command."""

    faults = description_faults(parser)

    assert not faults, f"{len(faults)} description faults, {', '.join(faults)}"


@pytest.mark.parametrize(
    ("finder", "parser", "faults"),
    [control[1:] for control in CONTROLS],
    ids=[control[0] for control in CONTROLS],
)
def test_a_planted_fault_is_named_by_its_finder(
    finder: Callable[[argparse.ArgumentParser], list[str]],
    parser: Parser,
    faults: list[str],
) -> None:
    """Each finder names the one fault planted in a command and nothing else, through the reading the tree's commands pass, so the four checks above are known to go red, and the planted command's own example URL and literal pass the leak rule."""

    assert finder(parser) == faults


@pytest.mark.parametrize("columns", WIDTHS)
def test_no_rendered_line_splits_a_hyphenated_name_or_a_flag_group(
    columns: str,
) -> None:
    """At every width from 100 to 160 no help line, the planted command's included, ends with a hyphen and no usage line splits a [--flag VALUE] group, so a command built outside Parser is named by its first wrapped name, a help edit by none."""

    split = [
        f"{parser.prog} {finding}"
        for parser in CHECKED
        for finding in split_names(rendered(parser, columns))
    ]

    assert not split, (
        f"{len(split)} lines split a name at {columns} columns, {', '.join(split)}"
    )


@pytest.mark.parametrize("columns", WIDTHS)
def test_a_literal_longer_than_a_line_stands_whole(columns: str) -> None:
    """LITERAL stands whole in one line of the planted command's help and one of its epilog at every width, on a line of its own where no line holds it beside a word, so both wrap paths of the formatter break no word where textwrap would."""

    lines = rendered(planted(), columns).splitlines()

    assert sum(LITERAL in line for line in lines) == 2


def test_the_library_formatter_breaks_what_the_tree_keeps_whole() -> None:
    """The library's own formatter at COLUMNS ends a line of the planted command's help with a hyphen and breaks LITERAL, so the two pins above are seen red through the same reading on the wrap they guard, and hold by the formatter, not by the texts."""

    lines = rendered(planted(formatter_class=argparse.HelpFormatter)).splitlines()

    assert any(line.endswith("-") for line in lines)
    assert not any(LITERAL in line for line in lines)


def test_every_command_renders_through_the_tree_formatter() -> None:
    """Every parser of the tree, a sub-parser added tomorrow included, has HelpFormatter as its formatter class, so a branch handing add_subparsers another parser class is named by its command before any text of its own wraps at a hyphen."""

    outside = [
        parser.prog for parser in PARSERS if parser.formatter_class is not HelpFormatter
    ]

    assert not outside, (
        f"{len(outside)} commands render through another formatter, {', '.join(outside)}"
    )

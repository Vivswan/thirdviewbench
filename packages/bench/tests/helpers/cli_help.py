"""What the help text's test modules share: every parser under a tree and every help string of a parser with its place.

Beside them the terminal width the texts render at, the listing's place, the plain terminal --help
renders under, and an action's help as argparse shows it.
"""

import argparse
from collections.abc import Generator, Iterator
from contextlib import contextmanager

import pytest

# The terminal width every text is rendered at; argparse wraps two short of it.
COLUMNS = "100"

# The place of a subparsers action's own help, which argparse shows under the choices line.
LISTING = "the sub-command listing"


def commands(parser: argparse.ArgumentParser) -> Iterator[argparse.ArgumentParser]:
    """`parser` and every sub-parser under it, depth first in the order the tree declares them; an alias names the same parser, yielded once."""

    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in dict.fromkeys(action.choices.values()):
                yield from commands(sub)


@contextmanager
def plain_terminal(columns: str) -> Generator[None]:
    """The environment --help renders under on a plain terminal `columns` wide and uncolored, whatever the terminal at hand."""

    with pytest.MonkeyPatch.context() as patched:
        patched.setenv("COLUMNS", columns)
        # argparse colors the help on a color-capable tty unless PYTHON_COLORS says no, and a developer's run is on one.
        patched.setenv("PYTHON_COLORS", "0")

        yield


def shown(parser: argparse.ArgumentParser, action: argparse.Action) -> str | None:
    """`action`'s help as argparse shows it under `parser`: None and SUPPRESS as given, else the text with its %(default)s and the other %(...)s references filled by the parser's formatter, its ends trimmed as the wrap trims them."""

    if action.help is None or action.help is argparse.SUPPRESS:
        return action.help

    with plain_terminal(COLUMNS):
        return parser._get_formatter()._expand_help(action).strip()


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

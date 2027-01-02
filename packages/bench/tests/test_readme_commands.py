"""The root README's command tree against the parser it mirrors: every command path `build_parser()` declares stands in the fence, under its parent and in the parser's order, and no node stands there that the parser lacks.

The page is pinned to its source, never to its prose: a clause may change freely, and a command
added to the parser with no node on the tree, or a node left behind by a command that went, is
red here. A node whose children are all leaves may name them on its own line after a colon,
comma-separated, as the parser's brace group does.
"""

import argparse
import re

import pytest

from thirdviewbench.cli import build_parser
from thirdviewbench.workers import ROOT

README = ROOT / "README.md"

# The tree's root line, the line before its first node.
TREE_ROOT = "uv run thirdviewbench"

# A node: one `|   ` or four spaces per level above it, its connector, its name (one word, or `contracts emit`), then its clause after two or more spaces.
NODE = re.compile(r"^((?:\|   |    )*)(?:\|-- |`-- )(\S+(?: \S+)*?)(?:\s{2,}(\S.*))?$")

# The leaves a clause lists after its last colon: two or more command names, comma-separated.
LEAVES = re.compile(r": ([a-z0-9]+(?:, [a-z0-9]+)+)$")

# One name cut from the page, and the path the tree then lacks: a drawn node, and a leaf a clause lists.
CUTS = [
    pytest.param(
        re.compile(r"^.*\|-- queues .*\n", re.MULTILINE), ("root", "queues"), id="drawn"
    ),
    pytest.param(
        re.compile(r", selftest\b"),
        ("audit", "tune", "prepare", "selftest"),
        id="listed",
    ),
]


def parser_paths(
    parser: argparse.ArgumentParser, above: tuple[str, ...] = ()
) -> list[tuple[str, ...]]:
    """Every command path under `parser`, depth first in the parser's listing order, each below `above`."""

    paths: list[tuple[str, ...]] = []
    for action in parser._actions:
        if not isinstance(action, argparse._SubParsersAction):
            continue

        for name, child in action.choices.items():
            path = (*above, name)
            paths.append(path)
            paths.extend(parser_paths(child, path))

    return paths


def tree_lines(page: str) -> list[str]:
    """The node lines of the README's command tree: the fence's lines after its root line, up to the closing fence."""

    lines = page.splitlines()
    start = lines.index(TREE_ROOT) + 1
    end = lines.index("```", start)

    return lines[start:end]


def tree_paths(lines: list[str]) -> list[tuple[str, ...]]:
    """Every command path the tree draws or names, in the order written: a drawn node's path by its depth, then the leaves its clause lists, each under it."""

    paths: list[tuple[str, ...]] = []
    path: list[str] = []
    for line in lines:
        node = NODE.match(line)
        assert node is not None, line
        prefix, name, clause = node.groups()

        del path[len(prefix) // 4 :]
        for word in name.split(" "):
            path.append(word)
            paths.append(tuple(path))

        listed = LEAVES.search(clause or "")
        if listed is not None:
            paths.extend((*path, leaf) for leaf in listed.group(1).split(", "))

    return paths


def test_the_readme_tree_is_the_parser_s_command_paths_in_its_order() -> None:
    """The README's tree and `build_parser()` name the same command paths under the same parents in the same order, so a command added or removed on one side alone is the difference printed here."""

    page = README.read_text(encoding="utf-8")

    assert tree_paths(tree_lines(page)) == parser_paths(build_parser())


@pytest.mark.parametrize(("cut", "missing"), CUTS)
def test_a_command_cut_from_the_tree_is_the_path_the_pin_names(
    cut: re.Pattern[str], missing: tuple[str, ...]
) -> None:
    """The pin's red, seen: the page with one name cut reads as every path but that one, whether the name was a drawn node or a leaf its clause listed, so the pin fails on the path by name."""

    page = README.read_text(encoding="utf-8")
    assert cut.search(page) is not None

    remaining = tree_paths(tree_lines(cut.sub("", page, count=1)))
    declared = parser_paths(build_parser())

    assert remaining != declared
    assert set(declared) - set(remaining) == {missing}

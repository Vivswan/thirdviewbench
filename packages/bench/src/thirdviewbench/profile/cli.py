"""The profile branch of the command tree: `thirdviewbench profile check <file>...` and `thirdviewbench profile derive <file>... --out DIR`, their runners, registered by the shared command module."""

import argparse
import sys

from thirdviewbench.arguments import (
    Commands,
    exit_on_problems,
    file,
    given_output_folder,
)
from thirdviewbench.profile.check import check_set, place_of
from thirdviewbench.profile.derive import Refused, derive_set
from thirdviewbench.readers.refused import os_words


def run_profile_check(args: argparse.Namespace) -> None:
    """Check the profile files at args.files: for one, one line per field on stdout with the resolved profile's sha256 last; for several, the set's name and the join's sha256; one line per problem on stderr with the count last, exit 1 on any.

    An OS error reading the one file is one line of its own, its kind alone and never the path the error names, exit 1.
    """

    try:
        checked = check_set(args.files)
    except OSError as error:
        print(f"profile check: {os_words(error)}", file=sys.stderr)
        raise SystemExit(1) from error

    for line in checked.lines:
        print(line)
    exit_on_problems(checked.problems, place_of(args.files))


def run_profile_derive(args: argparse.Namespace) -> None:
    """Derive the three forms of the profile files at args.files, one or several joined, under args.out: each file's path on stdout with the resolved profile's sha256 last.

    A refusal is one line per problem on stderr with the count last, nothing written, exit 1. An OS error while
    reading or writing is one line of its own, its kind alone and never the path the error names, exit 1, with
    whatever was written before it left in place.
    """

    try:
        derived = derive_set(args.files, args.out)
    except OSError as error:
        print(f"profile derive: {os_words(error)}", file=sys.stderr)
        raise SystemExit(1) from error

    if isinstance(derived, Refused):
        exit_on_problems(derived.problems, derived.where)
        return

    for written in derived.files:
        print(written)
    print(derived.hash)


def add_profile(commands: Commands) -> None:
    """The profile branch: `thirdviewbench profile check <file>...` and `thirdviewbench profile derive <file>... --out DIR`, several files one joined set."""

    parser = commands.add_parser(
        "profile",
        help="one reader profile file, or several joined into one set, inside a tier or not",
    )
    actions = parser.add_subparsers(title="actions", required=True)

    check_action = actions.add_parser(
        "check",
        help=(
            "the file against the profile shape, its fields laid over the base.yaml beside it when one is "
            "there, and last the sha256 of the resolved profile, which a run records; base.yaml itself "
            "is checked as the fragment it is, with no hash; several files are each checked so and joined "
            "into one set, in the order given, its name then its sha256 the lines"
        ),
    )
    check_action.description = (
        "Several files join into one set: the rule's line ones in the order given, the blocks under their stems, "
        "the reader lines joined, the conditions the union, every check line and source once. A pair the "
        "contradictions table names cannot both hold, so the set is refused by the two members' names and the "
        "table's reason; a base.yaml among several files refuses the set too."
    )
    check_action.add_argument(
        "files",
        nargs="+",
        type=file,
        metavar="file",
        help="a profile file: profiles/<tier>/<reader>/<file>.yaml in a profiles tier, or any YAML file of the shape; several, the members of one set",
    )
    check_action.set_defaults(run=run_profile_check)

    derive_action = actions.add_parser(
        "derive",
        help="the file's three forms under --out, short.txt, full.md and SKILL.md, and the resolved profile's sha256 last; several files, the joined set's",
    )
    derive_action.description = (
        "The file is resolved as check resolves it, over the base.yaml beside it when one is there, and several "
        "files are joined as check joins them. short.txt is line one of the rule with one newline; full.md the "
        "whole rule block as the profile holds it; SKILL.md the block under a frontmatter naming the skill, "
        "<reader>-<stem> or a standalone file's stem, a set's members' skill names joined by a hyphen (the set's "
        "own name keeps its plus), and its trigger line. The folder is made when missing, the three files are "
        "overwritten, a symlink or a directory at one of their names is refused, and nothing else is touched. "
        "base.yaml itself derives to nothing before any check runs; a file check refuses, a set the contradictions "
        "table refuses, or a skill name outside the Agent Skills name rule, at most 64 characters of lowercase "
        "letters, digits and single hyphens, one member or many, derives to nothing with the problem said; each "
        "exits 1. Every line naming a file under --out spells it as --out was typed."
    )
    derive_action.add_argument(
        "files",
        nargs="+",
        type=file,
        metavar="file",
        help="a profile file whose forms are written: a profiles tier's profiles/<tier>/<reader>/<file>.yaml, or a standalone file; several, the members of one set",
    )
    derive_action.add_argument(
        "--out",
        type=given_output_folder,
        metavar="DIR",
        required=True,
        help="the folder the three files go into, made when missing: outside the repository, or inside it where git ignores; named in every line as typed",
    )
    derive_action.set_defaults(run=run_profile_derive)

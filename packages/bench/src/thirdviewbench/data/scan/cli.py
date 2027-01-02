"""The scan leaf: `thirdviewbench audit scan --root LABEL=PATH ... --words DIR --log-format NAME [--relay-patterns FILE] [--labels FILE] --out DIR`, its argument types, its parser and its runner, registered by one line in the audit branch.

The words folder holds the reader's three lists by fixed names, each required: keywords.txt,
phrases.txt and next-turn.txt, the last the complete correction vocabulary, not an addition to
the phrases.
"""

import argparse
import re
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from thirdviewbench.arguments import Commands, add_log_format_flags, output_folder
from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.scan import LABEL, LabelRow
from thirdviewbench.data.scan.boundary import BoundaryError, guarded
from thirdviewbench.data.scan.hits import Root
from thirdviewbench.data.scan.logs import READERS
from thirdviewbench.data.scan.pairs import read_labels
from thirdviewbench.data.scan.run import HITS, PAIRS, REPORT, Options, scan
from thirdviewbench.data.scan.words import (
    KEYWORDS_FILE,
    NEXT_TURN_FILE,
    PHRASES_FILE,
    Words,
    read_words,
)
from thirdviewbench.readers.refused import FileRefusalError, why
from thirdviewbench.readers.unread import is_folder_at


def root_of(position: int, text: str) -> Root:
    """The --root at `position`, counted from one, as LABEL=PATH: the label a word of lowercase letters, digits, dashes and underscores, the path a folder that is there.

    Raises:
        argparse.ArgumentTypeError: the flag is refused by its position, or by its label once that is read, never by the path it carried.
        BoundaryError: the path cannot be read, by the label and the error's kind.
    """

    label, equals, path = text.partition("=")
    if equals == "":
        raise argparse.ArgumentTypeError(
            f"--root {position}: no = between the label and the path"
        )

    if re.fullmatch(LABEL, label) is None:
        raise argparse.ArgumentTypeError(
            f"--root {position}: the label is not a word of lowercase letters, digits, dashes and underscores"
        )

    if path == "":
        raise argparse.ArgumentTypeError(f"--root {label}: no path after the =")

    if not guarded(f"--root {label}", partial(is_folder_at, Path(path))):
        raise argparse.ArgumentTypeError(f"--root {label}: names no folder")

    return Root(label, Path(path))


def roots_of(texts: Sequence[str]) -> tuple[Root, ...]:
    """Every --root in flag order, each read by root_of.

    Raises:
        argparse.ArgumentTypeError: a flag root_of refuses, or a label given twice.
        BoundaryError: a path root_of cannot read.
    """

    roots = tuple(root_of(position, text) for position, text in enumerate(texts, 1))
    labels = [root.label for root in roots]
    twice = sorted({label for label in labels if labels.count(label) > 1})
    if twice:
        raise argparse.ArgumentTypeError(f"--root {', '.join(twice)}: given twice")

    return roots


def words_folder(text: str) -> Words:
    """The words folder at `text`, its three lists read here so a bad one is refused before any log is read: by the file's fixed name, the line and the kind, never the path."""

    try:
        return read_words(Path(text))
    except (FileRefusalError, BoundaryError) as error:
        refuse(argparse.ArgumentTypeError(f"{error}"))


def labels_file(text: str) -> tuple[LabelRow, ...]:
    """The labels file at `text`, read here so a bad row is refused before any log is read: by the line and the kind, never the path."""

    try:
        return read_labels(Path(text))
    except (FileRefusalError, BoundaryError) as error:
        refuse(argparse.ArgumentTypeError(f"{error}"))


def out_folder(text: str) -> Path:
    """The --out folder as output_folder takes one, its own refusals passed through, an OS error in its reading of the path refused by the kind alone."""

    try:
        return guarded(None, lambda: output_folder(text))
    except BoundaryError as error:
        refuse(argparse.ArgumentTypeError(f"{error}"))


def run_scan(args: argparse.Namespace) -> None:
    """Run the chain under args and say what it did on stderr: each refusal of the walk by its place and the kind, then one line of counts."""

    try:
        roots = roots_of(args.roots)
    except (argparse.ArgumentTypeError, BoundaryError) as error:
        args.command.error(f"{error}")

    patterns = ()
    if args.relay_patterns is not None:
        patterns = args.relay_patterns.entries
    options = Options(
        roots=roots,
        keywords=args.words.keywords,
        phrases=args.words.phrases,
        next_turn=args.words.next_turn,
        labels=args.labels,
        out=args.out,
        log_format=args.log_format,
        patterns=patterns,
    )

    try:
        scanned = scan(options)
    except ValueError as error:
        raise SystemExit(f"scan: {error}") from error
    except OSError as error:
        raise SystemExit(f"scan: {why(error)}") from error

    for refused in scanned.refused:
        print(f"refused: {refused}", file=sys.stderr)
    counts = scanned.report.counts
    print(
        f"scan: {counts.logs} logs, {counts.user_turns} reader turns, {counts.hits} hits, "
        f"{counts.phrase_rows} phrase rows, {counts.pairs} pairs, "
        f"{counts.logs_refused} logs refused, {counts.lines_refused} lines refused",
        file=sys.stderr,
    )


def add_scan(commands: Commands) -> None:
    """The scan leaf: `thirdviewbench audit scan --root LABEL=PATH ... --words DIR --log-format NAME [--relay-patterns FILE] [--labels FILE] --out DIR`."""

    parser = commands.add_parser(
        "scan",
        help=(
            "the keyword scan over a reader's session logs, the data pipeline's first stage: "
            f"{HITS}, {PAIRS} and {REPORT} under --out, a turn's text in the hit list alone"
        ),
    )
    parser.description = (
        "The stage's chain in order, run whole from the logs each time: the walk over every "
        f"session log under the roots to {HITS}, one row per reader turn holding a keyword, "
        "the roots by their labels; the rows whose prefix holds a selection phrase, each judged "
        "the reader's own turn or a relay and the resent utterances folded, to "
        f"{PAIRS}, the hand labels' columns filled under --labels and empty without it; and "
        f"{REPORT}, the shape and context figures over the pairs, numbers alone. Every log is "
        "read through the adapter --log-format names. A rerun with nothing changed rewrites the "
        "same bytes."
    )
    parser.add_argument(
        "--root",
        dest="roots",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help=(
            "a folder of session logs, <project>/<session>.jsonl under it, and the label its "
            "rows carry in place of the path; once per root, walked in this order"
        ),
    )
    parser.add_argument(
        "--words",
        required=True,
        type=words_folder,
        metavar="DIR",
        help=(
            "a folder holding the reader's three word lists by fixed names, each required, one "
            f"term per line: {KEYWORDS_FILE}, matched lowercase anywhere in a reader turn; "
            f"{PHRASES_FILE}, the selection, matched in a hit's marked prefix; {NEXT_TURN_FILE}, "
            "the complete correction vocabulary a pair counts as corrected again by when the "
            "reader's next own turn holds one of its terms, listing the phrases too when they "
            "should count and any extra phrase that counts as a correction; a folder taken by path"
        ),
    )
    add_log_format_flags(parser, "a hit's marked prefix", choices=tuple(READERS))
    parser.add_argument(
        "--labels",
        type=labels_file,
        metavar="FILE",
        help=(
            "the reader's hand labels over an earlier pairs table, tab-separated by position: "
            "set, n, root, session8, turn_uuid8, turn_idx, a column the scan skips, pushback, "
            "object, then the reader's own columns; every row as wide as the header row, nine "
            "columns without one; a # line skipped (default: none, the label columns empty)"
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        type=out_folder,
        metavar="DIR",
        help=(
            f"where {HITS}, {PAIRS} and {REPORT} go, each written whole: outside the "
            "repository, or inside it where git ignores"
        ),
    )
    parser.set_defaults(run=run_scan)

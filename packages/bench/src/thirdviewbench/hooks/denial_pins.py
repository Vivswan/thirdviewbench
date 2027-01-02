"""The denial pins a test module may not carry, read by Python's own parser: a chmod to a literal mode that takes the owner's read or write away, a skip on root, and a read of the effective uid.

A denial is pinned by the system's own refusal, which root never meets, so a test that takes a mode
away or steps aside as root passes under root and proves nothing there. The scope is a literal mode
in a chmod call's own arguments and a root word, in any case, in a skip call, by the parser: a mode
through a name, a call or another function is out of scope and left to review. The pre-commit hook
feeds the staged or tracked modules' texts as JSON Lines on stdin, the one argument form, so the hook
stays the one reader of files; a scan that fails for any reason says `scan: <kind>` and exits 2, so
the hook never reads a failure as no findings.
"""

import ast
import sys
import warnings
from collections.abc import Iterator, Sequence
from pathlib import PurePosixPath, PureWindowsPath

from thirdviewbench.readers.json_text import json_value

# The calls read: a chmod under any name the standard library gives it, the skips pytest spells, and the uid read.
CHMOD_CALLS = frozenset({"chmod", "fchmod", "lchmod"})
SKIP_CALLS = frozenset({"skipif", "skip"})
UID_READ = "geteuid"

# The owner's read and write bits: a mode without both takes a right away.
OWNER_READ_WRITE = 0o600

# The word a skip call must not carry anywhere in its text.
ROOT = "root"

# The kinds a finding names.
MODE_REMOVES_RIGHTS = "a chmod to a mode that removes rights"
SKIP_ON_ROOT = "a skip on root"
UID = "the effective uid read"
NOT_PYTHON = "not Python"

# The one argument form: JSON Lines records on stdin, each `{"path": ..., "text": ...}`; anything else is the usage.
STDIN = "-"
USAGE = "usage: python -m thirdviewbench.hooks.denial_pins -"

# The exit codes: no findings, findings on stdout, and a scan that did not run to its end.
CLEAN = 0
FOUND = 1
FAILED = 2

# The kind a record's path is refused by: the hook hands repository-relative text paths, so anything else, an absolute or anchored path in either flavour, one that climbs, or no text at all, never reaches stdout.
NOT_RELATIVE = "path not relative"


class ScanError(Exception):
    """A record the scan refuses, its message the kind the hook repeats."""


def name_of(node: ast.expr) -> str | None:
    """The name an expression goes by: a bare name's, or an attribute's last part; None for any other expression."""

    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr

    return None


def mode_of(call: ast.Call) -> ast.expr | None:
    """The call's mode argument: the mode= keyword's value, else the last positional argument; None for a bare call."""

    for keyword in call.keywords:
        if keyword.arg == "mode":
            return keyword.value

    return call.args[-1] if call.args else None


def literal_mode(node: ast.expr) -> int | None:
    """The mode's value when the node spells a number, parentheses and digit separators included; None for anything else, which is out of scope."""

    try:
        value = ast.literal_eval(node)
    except ValueError:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        return None

    return value


def removes_rights(mode: int) -> bool:
    """Whether a mode takes a right away from the owner: no mode at all, or read or write missing."""

    return mode == 0 or mode & OWNER_READ_WRITE != OWNER_READ_WRITE


def finding_of(node: ast.AST) -> tuple[int, str] | None:
    """What a node pins, if anything, as (line, kind): a read of the effective uid, a skip call with root in its text, a chmod to a literal mode that removes rights."""

    if isinstance(node, ast.Name | ast.Attribute) and name_of(node) == UID_READ:
        return node.lineno, UID
    if not isinstance(node, ast.Call):
        return None

    name = name_of(node.func)
    if name in SKIP_CALLS and ROOT in ast.unparse(node).lower():
        return node.lineno, SKIP_ON_ROOT
    if name not in CHMOD_CALLS:
        return None

    mode = mode_of(node)
    value = None if mode is None else literal_mode(mode)
    if value is not None and removes_rights(value):
        return node.lineno, MODE_REMOVES_RIGHTS

    return None


def findings(text: str) -> list[tuple[int, str]]:
    """Every denial pin in a module's text as (line, kind), each once in line order; a text that is no Python is one finding, NOT_PYTHON at its line, since the hook refuses by file and line and never by the text."""

    # A SyntaxWarning, an invalid escape in a string, is no denial, and its text is the source's own: nothing but a `scan:` line may reach stderr.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(text)
    except SyntaxError as error:
        return [(error.lineno or 1, NOT_PYTHON)]
    except ValueError:
        return [(1, NOT_PYTHON)]

    found = {
        finding for node in ast.walk(tree) if (finding := finding_of(node)) is not None
    }

    return sorted(found)


def relative(path: object) -> str:
    """The record's path when it is text, relative in both path flavours and climbing nowhere, as the hook hands them.

    Raises:
        ScanError: the path is no text, or a drive, a leading slash or backslash anchors it, or a `..` part climbs.
    """

    if not isinstance(path, str):
        raise ScanError(NOT_RELATIVE)
    for flavour in (PurePosixPath(path), PureWindowsPath(path)):
        if flavour.anchor or ".." in flavour.parts:
            raise ScanError(NOT_RELATIVE)

    return path


def records() -> Iterator[tuple[str, str]]:
    """Each file with its text, from the JSON Lines records on stdin, as the hook hands the index's copies, each path checked relative."""

    for line in sys.stdin:
        record = json_value(line)
        fields = record if isinstance(record, dict) else {}
        path = relative(fields.get("path"))
        yield path, str(fields["text"])


def main(argv: Sequence[str]) -> int:
    """Print `path:line<tab>kind` for every finding of every record on stdin: FOUND when any was, CLEAN when none, FAILED with the usage on stderr for any other argument form."""

    if list(argv) != [STDIN]:
        print(USAGE, file=sys.stderr)
        return FAILED

    found = False
    for path, text in records():
        for line, kind in findings(text):
            print(f"{path}:{line}\t{kind}")
            found = True

    return FOUND if found else CLEAN


def run(argv: Sequence[str] | None = None) -> int:
    """The main under the one handler: whatever ends it early is `scan: <kind>` on stderr and FAILED, never a traceback, since the hook repeats that one line and nothing else."""

    try:
        return main(sys.argv[1:] if argv is None else argv)
    except Exception as error:
        kind = str(error) if isinstance(error, ScanError) else type(error).__name__
        print(f"scan: {kind}", file=sys.stderr)
        return FAILED


if __name__ == "__main__":
    sys.exit(run())

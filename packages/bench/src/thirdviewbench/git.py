"""One git command for every check that asks git about a path: run under LC_ALL=C, its discovery failure told apart from any other failure, how a failed call ended in words free of its text, and the work tree a folder sits in."""

import os
import subprocess
from pathlib import Path
from typing import Literal, overload

from thirdviewbench.readers.refused import why

# git's discovery failure, the one answer that puts a folder outside every repository. An explicit GIT_DIR that
# names no repository fails with another wording, and any other failure is a problem, never a skip.
NOT_A_REPOSITORY = "fatal: not a git repository (or any"

# The exit stood in for a git that could not be launched at all, outside the range git itself exits with.
NOT_RUN = 127


class GitError(Exception):
    """git could not answer: its first stderr line, or the launch error, for a log, and the exit code, for a refusal, since the line names the path a refusal may not."""

    def __init__(self, line: str, returncode: int) -> None:
        super().__init__(line)
        self.returncode = returncode


@overload
def git(
    folder: Path, *args: str, stdin: str = "", raw: Literal[False] = False
) -> subprocess.CompletedProcess[str]: ...


@overload
def git(
    folder: Path, *args: str, stdin: str = "", raw: Literal[True]
) -> subprocess.CompletedProcess[bytes]: ...


def git(
    folder: Path, *args: str, stdin: str = "", raw: bool = False
) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
    """One git command inside the folder, under LC_ALL=C so its messages read as documented, its exit code the caller's to read.

    A path on stdin or in the output may hold any byte, so both cross as the listing read them off
    the file system, UTF-8 with surrogateescape, and git answers on the path's own bytes; the
    output is left as bytes under `raw` for a caller that counts lines and never decodes a path.
    A git that cannot be launched reads as exit NOT_RUN with the launch error on stderr.
    """

    try:
        ran = subprocess.run(
            ["git", "-C", str(folder), *args],
            input=stdin.encode("utf-8", "surrogateescape"),
            capture_output=True,
            check=False,
            env={**os.environ, "LC_ALL": "C"},
        )
    except OSError as error:
        ran = subprocess.CompletedProcess(
            ["git", *args], NOT_RUN, stdout=b"", stderr=why(error).encode("utf-8")
        )

    if raw:
        return ran

    return subprocess.CompletedProcess(
        ran.args,
        ran.returncode,
        stdout=ran.stdout.decode("utf-8", "surrogateescape"),
        stderr=ran.stderr.decode("utf-8", "surrogateescape"),
    )


def exit_kind(returncode: int) -> str:
    """How a failed git call ended, in words that name no path: not launched at all, or its exit code."""

    if returncode == NOT_RUN:
        return "git could not be launched"

    return f"git exited {returncode}"


def first_line(text: str) -> str:
    """The text's first line, stripped, or nothing."""

    lines = text.strip().splitlines()
    if not lines:
        return ""

    return lines[0]


def outside_any_repository(result: subprocess.CompletedProcess[str]) -> bool:
    """Whether git's answer is its discovery failure: no repository above the folder, and no GIT_DIR in the environment naming one."""

    if result.returncode == 0 or "GIT_DIR" in os.environ:
        return False

    return first_line(result.stderr).startswith(NOT_A_REPOSITORY)


def toplevel(folder: Path) -> Path | None:
    """The top of the work tree `folder` sits in, None outside any repository.

    Raises:
        GitError: git could not answer, with its first stderr line and its exit code.
    """

    asked = git(folder, "rev-parse", "--show-toplevel")
    if asked.returncode == 0:
        return Path(asked.stdout.strip())

    if outside_any_repository(asked):
        return None

    raise GitError(first_line(asked.stderr), asked.returncode)

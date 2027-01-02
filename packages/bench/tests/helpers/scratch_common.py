"""What the conftest and the reaper share, so the two cannot drift: how a run's root is named and told alive, and how one is removed.

The pid as the creator spells it, within the range a pid can have, a liveness probe that reads a
permission error alone as alive beside a delivered signal, and a removal that first gives a folder
back to its owner, since a test killed right after a chmod(0) leaves one no one may read.
"""

import os
import re
import shutil
import stat
from pathlib import Path

# The pid as the creator spells it, ASCII digits with no leading zero, so no other name under the prefix is taken for a root.
PID = re.compile(r"[1-9][0-9]*")

# The largest pid there can be, pid_t being a signed 32-bit number: a suffix beyond it names no process, and os.kill refuses it.
PID_MAX = 2**31 - 1


def pid_of(text: str) -> int | None:
    """The pid `text` spells, or None when it is no canonical pid within the range."""

    if PID.fullmatch(text) is None:
        return None
    pid = int(text)

    return pid if pid <= PID_MAX else None


def alive(pid: int) -> bool:
    """Whether a process with `pid` exists: signal 0 is delivered to none and tells. A permission error alone, another user's live process, counts as alive among the errors."""

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True

    return True


def opened(path: Path) -> None:
    """Give every folder under `path`, itself included, back to its owner to read, write and enter, as far as the owner may, so a removal reaches everything. A link is never followed, so nothing outside the tree is touched."""

    if path.is_symlink():
        return
    try:
        path.chmod(stat.S_IRWXU)
        with os.scandir(path) as entries:
            below = [
                Path(entry.path)
                for entry in entries
                if entry.is_dir(follow_symlinks=False)
            ]
    except OSError:
        return
    for folder in below:
        opened(folder)


def remove_tree(path: Path) -> None:
    """Remove `path` and everything under it, a folder no one may read included, and say nothing of what could not be removed. A link is left alone, its target untouched."""

    if path.is_symlink():
        return
    opened(path)
    shutil.rmtree(path, ignore_errors=True)

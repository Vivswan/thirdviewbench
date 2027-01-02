"""What a refusal says of a file the system will not read or stat, by the error's kind, the one stat every probe reads a path through, and the one read every library reader takes a regular file's bytes through.

The word table is the one the survey's readers share, so no line carries the system's own
message, which names the path. found_at() is the seam every probe of a path goes through: it
raises what pathlib's own predicates swallow, and words it by the errno's kind itself, so a
refused stat names no path wherever it ends, in a boundary's line or in a traceback.
"""

import errno
import os
from pathlib import Path
from stat import S_ISDIR, S_ISLNK, S_ISREG

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.readers.refused import (
    NotRegularFileError,
    StatRefusedError,
    errno_words,
    why,
)

# The kinds said by the error's class alone: nothing under the path, or a folder under it. Every other error is said by its errno.
UNREAD = {
    FileNotFoundError: "missing",
    NotADirectoryError: "missing",
    IsADirectoryError: "a folder",
}

# The errnos that say nothing is at a path, the entry or a folder on the way to it missing, a probe's absent set; every other OS error, a link loop among them, is raised for the boundary around the probe to word by its kind.
NOTHING_THERE = frozenset({errno.ENOENT, errno.ENOTDIR})


def unread_kind(error: OSError) -> str:
    """The words for a file the system will not read: missing, a folder, else the errno's kind as why() says it, so a denied read and a failing disk read apart."""

    for kind, word in UNREAD.items():
        if isinstance(error, kind):
            return word

    return why(error)


def found_at(path: Path, *, follow_symlinks: bool = True) -> os.stat_result | None:
    """The stat of `path`, or None when nothing is there, the entry or a folder on the way to it missing; the link itself under follow_symlinks=False.

    pathlib's exists(), is_dir(), is_file() and is_symlink() answer False to every OS error since
    CPython 3.14, where 3.13's raised the system's own error, with the path in it, for those
    outside its absent set.

    Raises:
        StatRefusedError: the system refused the stat, a stat denied, a name too long or a link loop among them, by the errno's words alone, the system's error dropped from the chain.
    """

    try:
        return path.stat(follow_symlinks=follow_symlinks)
    except OSError as error:
        if error.errno in NOTHING_THERE:
            return None
        refuse(StatRefusedError(error))


def regular_bytes(path: Path) -> bytes:
    """The bytes of the regular file at `path`, whole: the open is non-blocking and the descriptor is judged before it is read, so a FIFO with no writer, which a plain open waits on for ever, is refused at once.

    Raises:
        IsADirectoryError: a folder is at the path, worded by the errno.
        NotRegularFileError: what is at the path is no regular file, a FIFO or a device among them.
        OSError: the system refused the open or the read, by its errno.
    """

    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        mode = os.fstat(descriptor).st_mode
        if S_ISDIR(mode):
            raise IsADirectoryError(errno.EISDIR, errno_words(errno.EISDIR))
        if not S_ISREG(mode):
            raise NotRegularFileError()
        with os.fdopen(descriptor, "rb") as file:
            descriptor = -1
            return file.read()
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def is_there(path: Path, *, follow_symlinks: bool = True) -> bool:
    """Whether anything is at `path`, a link followed unless follow_symlinks is False, through found_at()."""

    return found_at(path, follow_symlinks=follow_symlinks) is not None


def is_folder_at(path: Path, *, follow_symlinks: bool = True) -> bool:
    """Whether a folder is at `path`, a link to one followed unless follow_symlinks is False, through found_at(): False for a file or nothing."""

    found = found_at(path, follow_symlinks=follow_symlinks)

    return found is not None and S_ISDIR(found.st_mode)


def is_file_at(path: Path) -> bool:
    """Whether a regular file is at `path`, a link to one followed, through found_at(): False for a folder or nothing."""

    found = found_at(path)

    return found is not None and S_ISREG(found.st_mode)


def is_link_at(path: Path) -> bool:
    """Whether a symlink is at `path`, the link itself read, through found_at(): False for anything else or nothing."""

    found = found_at(path, follow_symlinks=False)

    return found is not None and S_ISLNK(found.st_mode)


def stat_of(path: Path) -> os.stat_result | None:
    """The file's stat, None for nothing under the path or a path through a file, as found_at() answers, with every other failure of the stat a refusal: Path.exists would let the system's own message through, with the path in it.

    Raises:
        ValueError: the system will not answer the stat, named with the file's name and the kind.
    """

    try:
        return found_at(path)
    except OSError as error:
        refuse(ValueError(f"{path.name}: {unread_kind(error)}"))

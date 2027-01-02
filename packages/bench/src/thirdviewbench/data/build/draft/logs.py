"""The raw set: the session logs root draft walks under a worker format, named three ways on the line and discovered once, in order, before the first call.

The logs named outright are read as given, --log-list one path per line in the file's order, a
relative line resolved against the list file's own folder, so a list travels with its folder, and
--log-folder every *.jsonl under it sorted by path, the agent-*.jsonl subagent transcripts left
aside where the adapter says so. Every log is numbered once in that order, a log reached twice
read once by its first naming, and the one list serves the census and the writing pass alike, so
the count a run says before its estimate is the count it drafts from. Every entry named outright
or listed is one stat at discovery, refused by its place when no regular file is there, before
any call. The form is the flag's, never a path's shape: a folder named outright is refused by
its position, with the flag to use.
"""

import stat
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from thirdviewbench.arguments import GivenFile, GivenFolder, placed_at, why
from thirdviewbench.contracts.refusal import Given, log_place, refuse
from thirdviewbench.data.audit.walk.walk import Log, Reading, files_under
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.readers.unread import found_at

# The set's two flags, which a line names by their role, never by a path.
LOG_FOLDER = "--log-folder"
LOG_LIST = "--log-list"

# A list file's line that names no log: empty, or a comment.
COMMENT = "#"


@dataclass(frozen=True)
class LogSet:
    """The raw set as the command line gives it: the logs named outright, the folder of --log-folder and the list file of --log-list, at most one of the two.

    Attributes:
        paths: the logs named outright, in the line's order; under --log-format staging the tier roots instead.
        folder: --log-folder as given beside its path, None for none.
        listing: --log-list as given beside its resolved path, None for none.
    """

    paths: Sequence[Path]
    folder: GivenFolder | None = None
    listing: GivenFile | None = None

    @property
    def given(self) -> bool:
        """Whether the line names any log at all, by any of the three forms."""

        return bool(self.paths) or self.folder is not None or self.listing is not None


def mode_at(path: Path, place: str) -> int | None:
    """What is at `path` by its stat mode, one stat, a link followed; None for nothing there, or for a path no system call takes, a NUL byte in it, the interpreter's own refusal said as nothing by the caller's rule.

    Raises:
        PlacedError: a stat the system refused, placed at `place` with the errno's kind.
    """

    try:
        with placed_at(place):
            found = found_at(path)
    except ValueError:
        return None

    return None if found is None else found.st_mode


def listed_paths(listing: GivenFile) -> list[Path]:
    """The paths the list file names, one per line in the file's order, blank lines and lines opening with # passed over, a relative line under the list file's own folder, each a regular file.

    Raises:
        ValueError: the file is no UTF-8, by the flag.
        FileRefusalError: a line that names no regular file, a folder, nothing or a path the interpreter itself refuses among them, by the flag and the line's number, never the path.
        PlacedError: the file or a line's path the system will not read or stat, placed at the flag and the line.
    """

    with placed_at(LOG_LIST):
        data = listing.path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        refuse(ValueError(f"{LOG_LIST}: not UTF-8"))

    paths = []
    for number, line in enumerate(text.splitlines(), 1):
        entry = line.strip()
        if not entry or entry.startswith(COMMENT):
            continue

        # An absolute line stands as written; a relative one is under the list's folder, never the process's cwd.
        path = listing.path.parent / entry
        place = f"{LOG_LIST} line {number}"
        mode = mode_at(path, place)
        if mode is None or not stat.S_ISREG(mode):
            raise FileRefusalError(f"{place}: not a regular file")

        paths.append(path)

    return paths


def resolved_log(path: Path, under: int) -> tuple[int, Path, Given, Given]:
    """A log at its position among the paths given: resolved, with its name and its path as given.

    Raises:
        FileRefusalError: a path the system will not resolve, by its position and the errno's kind.
    """

    try:
        resolved = path.resolve()
    except OSError as error:
        refuse(FileRefusalError(f"path {under}: {why(error)}"))

    return under, resolved, Given(path.name), Given(str(path))


def named_logs(paths: Sequence[Path]) -> Iterator[tuple[int, Path, Given, Given]]:
    """Each log named outright, one stat each, with its 1-based position among the paths given, resolved, with its name and its path as given.

    Raises:
        FileRefusalError: a path that is a folder, by its position, since a folder of logs is --log-folder; one with no regular file at it, by its position, as a list line is refused: nothing there, or a path the interpreter itself refuses;
            a path the system will not resolve, by its position and the errno's kind.
        PlacedError: a path the system will not stat, placed at its position with the errno's kind.
    """

    for under, path in enumerate(paths, 1):
        place = f"path {under}"
        mode = mode_at(path, place)
        if mode is not None and stat.S_ISDIR(mode):
            raise FileRefusalError(
                f"{place}: a folder; a folder of logs is {LOG_FOLDER}"
            )

        if mode is None or not stat.S_ISREG(mode):
            raise FileRefusalError(f"{place}: not a regular file")

        yield resolved_log(path, under)


def folder_logs(
    folder: GivenFolder, under: int, reading: Reading
) -> Iterator[tuple[int, Path, Given, Given]]:
    """Each log under --log-folder, every *.jsonl sorted by path, the subagent transcripts aside where the adapter says so, at position `under` among the paths given.

    Raises:
        FileRefusalError: the folder the system will not walk, by the flag and the errno's kind.
    """

    try:
        found = list(files_under(folder.path, reading.subagents_apart))
    except OSError as error:
        refuse(FileRefusalError(f"{LOG_FOLDER}: {why(error)}"))

    for file, name, given in found:
        yield under, file, name, given


def set_logs(given: LogSet, reading: Reading) -> list[Log]:
    """Every log of the set once, numbered in walk order: the logs named outright, then the list's lines, then the folder's files, a log reached twice read once by its first naming.

    The position a line names a log under counts the paths named outright, the list's lines
    after them, and the folder as the one path after those. Every entry is stat'ed once, in
    that order, a log named outright at its turn and a listed line where the list is read, and
    refused by its place when no regular file is there: the first refusal is the first entry by
    position.

    Raises:
        FileRefusalError: a path named outright that is a folder, or one with no regular file at it, by its position; a list line the same way, by the flag and the line's number; the folder the system will not walk, by the flag.
        ValueError: the list file is no UTF-8, by the flag.
        PlacedError: the list file or an entry the system will not read or stat, placed at the flag and the line or at the position.
    """

    named = list(named_logs(given.paths))
    listed = [] if given.listing is None else listed_paths(given.listing)
    # A listed line was proven a regular file where it was read: its one stat is there, so it is resolved alone here.
    found = (
        *named,
        *(
            resolved_log(path, len(given.paths) + index)
            for index, path in enumerate(listed, 1)
        ),
    )
    if given.folder is not None:
        under = len(given.paths) + len(listed) + 1
        found = (*found, *folder_logs(given.folder, under, reading))

    seen: set[Path] = set()
    logs = []
    for under, file, name, as_given in found:
        if file in seen:
            continue

        seen.add(file)
        logs.append(
            Log(file, under, name, as_given, len(seen), log_place(len(seen), under))
        )

    return logs

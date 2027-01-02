"""The hit list: the session logs under each root walked in one order, each reader turn kept once by its uuid, and a row per turn whose text holds a keyword, with what the pairs stage needs of the turn beside the row."""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.scan import CELL, HitRow
from thirdviewbench.data.scan.logs import (
    Reader,
    ReaderTurn,
    ReadLog,
    marked_prefix,
    read_log,
    reader_turns,
)
from thirdviewbench.data.scan.words import KEYS_JOIN
from thirdviewbench.readers.generic_logs import KEY_AGAIN, Versions
from thirdviewbench.readers.refused import why

# The suffix of a session log.
LOG_SUFFIX = ".jsonl"

# A path under a root whose name could not be one cell of the tables, refused by its place and the kind: a tab or a line break in it, or a byte outside UTF-8, read off the listing as a lone surrogate.
UNCELLED = "a path under the root holds a tab or a line break"
UNDECODABLE = "a path under the root holds a byte outside UTF-8"


class RootError(ValueError):
    """A root or a folder under it that cannot be walked, by its place under the label and the error's kind, never its path."""


@dataclass(frozen=True)
class Root:
    """One --root: its label, the root column of both tables, and its path, which no output names."""

    label: str
    path: Path


@dataclass(frozen=True)
class Hit:
    """One hit as the walk found it: its row, and what the pairs stage needs that the row does not carry: the log by its path and by its place under the label, the turn, and whether it opened its log."""

    row: HitRow
    path: Path
    log: str
    turn: ReaderTurn
    first: bool


@dataclass
class Walked:
    """What the walk found: the hits in row order, the reader turns seen, the logs read, every refusal as one line with the two kinds counted apart, and the generic session keys met with each one's latest state, the prefix rule's ledger."""

    hits: list[Hit] = field(default_factory=list)
    user_turns: int = 0
    logs: int = 0
    logs_refused: int = 0
    lines_refused: int = 0
    refused: list[str] = field(default_factory=list)
    versions: Versions = field(default_factory=Versions)

    def key_again(self, read: ReadLog) -> int | None:
        """The ordinal of the earlier log the read log collides with under its session key, None when the key is new, the log a version of the held state, or the log of no record and no key: growth is a prefix by record bytes, the adapter's rule."""

        if read.key is None:
            return None

        return self.versions.met(read.key, read.records, self.logs)


def uncelled(name: str) -> str | None:
    """Why a listed name cannot be one cell of the tables, None when it can: a tab or a line break in it, or a byte outside UTF-8, read off the listing as a lone surrogate no cell takes."""

    if re.fullmatch(CELL, name) is None:
        return UNCELLED

    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return UNDECODABLE

    return None


def logs_under(root: Root) -> Iterator[tuple[Path, str]]:
    """Each session log under the root with its place, folders and names in sorted order, so a rerun reads them in one order and a place names one log.

    A place is the label, the folder's position in the walk and the log's among the folder's
    logs, `alpha: folder 2 file 1`, never a folder's or a file's name: the root is a harness's
    own folder, whose names carry machine paths and project names.

    Raises:
        RootError: the root or a folder under it cannot be listed, by the folder's position and the error's kind.
    """

    visited = 0

    def refused(error: OSError) -> None:
        nonlocal visited
        visited += 1
        refuse(RootError(f"{root.label}: folder {visited}: {why(error)}"))

    for folder, folders, names in root.path.walk(on_error=refused):
        visited += 1
        folders.sort()
        logs = [name for name in sorted(names) if name.endswith(LOG_SUFFIX)]
        for position, name in enumerate(logs, 1):
            yield folder / name, f"{root.label}: folder {visited} file {position}"


def hits_in(
    read: ReadLog,
    root: Root,
    path: Path,
    log: str,
    keywords: Sequence[str],
    seen: set[str],
    reader: Reader,
) -> tuple[list[Hit], int]:
    """The hits among the log's reader turns new to `seen`, and how many such turns there were; the log's first reader turn is marked whether new or not. A log of no key has no record, so no turn."""

    if read.key is None:
        return [], 0

    turns = reader_turns(read.lines, reader)
    hits = []
    new = 0
    for turn in turns:
        if turn.uuid in seen:
            continue

        seen.add(turn.uuid)
        new += 1
        low = turn.text.lower()
        keys = [keyword for keyword in keywords if keyword in low]
        if not keys:
            continue

        row = HitRow(
            timestamp=turn.timestamp,
            root=root.label,
            session=read.session,
            keys=KEYS_JOIN.join(keys),
            prefix=marked_prefix(turn.text),
        )
        hits.append(Hit(row, path, log, turn, turn is turns[0]))

    return hits, new


def walk_hits(roots: Sequence[Root], keywords: Sequence[str], reader: Reader) -> Walked:
    """Every root walked in flag order, every log read through `reader`: the hits over every log, sorted by their rows.

    A log that cannot be read, or whose path could not be one cell, is refused whole and named
    by its place and the kind; a line refused inside a log is named by its number, the log's
    other lines kept. A generic log whose session key an earlier log of the walk holds with
    other content is refused whole by that log's ordinal, never merged with it.

    Raises:
        RootError: a root or a folder under it cannot be listed.
    """

    walked = Walked()
    seen: set[str] = set()
    for root in roots:
        for path, log in logs_under(root):
            walked.logs += 1
            refused = uncelled(path.name)
            if refused is not None:
                walked.logs_refused += 1
                walked.refused.append(f"{log}: {refused}")
                continue

            try:
                read = read_log(path, reader)
            except OSError as error:
                walked.logs_refused += 1
                walked.refused.append(f"{log}: {why(error)}")
                continue

            ordinal = walked.key_again(read) if reader.keys_by_content else None
            if ordinal is not None:
                walked.logs_refused += 1
                walked.refused.append(f"{log}: {KEY_AGAIN.format(ordinal=ordinal)}")
                continue

            walked.lines_refused += len(read.refused)
            walked.refused.extend(f"{log}:{line}" for line in read.refused)
            hits, new = hits_in(read, root, path, log, keywords, seen, reader)
            walked.hits.extend(hits)
            walked.user_turns += new

    walked.hits.sort(key=lambda hit: tuple(hit.row.model_dump().values()))

    return walked

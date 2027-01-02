"""The candidates log beside --out: its name and destination held to the records file's folder, the three files told apart, and its sink, an append-only log written whole per session.

The candidates file beside the records file is an append-only log: every candidate the scorers
saw is appended as its session ends, before the session's records line, which reaches the
records file as the session ends. A run that ends between the two leaves its candidates in the
log and no line, so the rerun drafts that session again and appends its candidates again, each
run's lines under its own attempt token: a reader of the log takes a session's lines under the
last attempt in the file as its current ones. No records line stands whose candidates the log
lacks, by that order.
"""

import stat
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from thirdviewbench.arguments import GivenFile, Resolved, placed_at, would_track
from thirdviewbench.data.build.draft.options import (
    CANDIDATES_SUFFIX,
)
from thirdviewbench.data.build.draft.writer import (
    beside_words,
    report_path,
    written_whole,
)
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.readers.unread import found_at


def candidates_path(out: Path) -> Path:
    """Where the candidates file sits beside the records file: one line per candidate the scorers saw, appended as each session ends, which a rerun extends."""

    return out.with_suffix(CANDIDATES_SUFFIX)


def identity_of(destination: Path) -> tuple[int, int] | Path:
    """What tells one output file from another: the device and inode of a file that exists, so two names of one file, a hard link among them, read as one; the resolved path of a file not there yet."""

    found = found_at(destination)
    if found is None:
        return destination

    return (found.st_dev, found.st_ino)


def candidates_file(out: GivenFile) -> GivenFile:
    """The candidates file as given beside its resolved path, held to the records file's own folder.

    The records file's folder passed the output rule for --out, so the candidates file is held
    to it: its destination, a link at its name followed, is a file or nothing in that folder,
    never a folder, never a path out of it, and never one git would track there; a line names it
    as the operator's --out would spell it, with the house's words or the errno's, never the
    destination.

    The records file, its report and its candidates file are three files: a link at the
    candidates name to either of the others, a hard link among them, or a link at the report's
    name to the records file, is refused before anything is written, since the aliased file would
    be overwritten or corrupted; a file that exists is told by its device and inode, one not there
    yet by its resolved path.

    Raises:
        FileRefusalError: the candidates file, placed beside --out by the name the operator typed, is a folder, leads out of the records file's folder, sits where git would track it, or is one file with the records file or its report.
        OSError: the system refused to read a destination, a link loop or a name too long among them, placed as the file whose read it refused, the candidates file, the report or the records file, with the errno's words.
    """

    given = str(Path(out.given).with_suffix(CANDIDATES_SUFFIX))
    place = f"the candidates file beside {out.name}"
    with placed_at(place):
        path = candidates_path(out.path).resolve()
        found = found_at(path)
    if found is not None and stat.S_ISDIR(found.st_mode):
        raise FileRefusalError(f"{place}: a folder, not a file")

    if path.parent != out.path.parent:
        raise FileRefusalError(f"{place}: a link out of the records file's folder")

    # Git is asked last, about a file in the records file's own folder alone: a path out of the checkout would make it answer with an exit, not a kind.
    with placed_at(place):
        tracked = would_track(out.path.parent, str(path))
    if tracked:
        raise FileRefusalError(f"{place}: inside a checkout where git would track it")

    # Each file's read placed as its own line names it, so a link loop at the report's name is the report's refusal, not the records file's.
    with placed_at(out.name):
        records = identity_of(out.path.resolve())
    with placed_at(beside_words(out)):
        report = identity_of(report_path(out.path).resolve())
    with placed_at(place):
        candidates = identity_of(path)
    if len({records, report, candidates}) < 3:
        raise FileRefusalError(f"{place}: one file with the records file or its report")

    return GivenFile(given, Resolved(path))


def terminated(out: GivenFile) -> None:
    """End an unterminated last line of the candidates file with its newline before anything is appended, a run cut mid-write, so no two lines share one.

    A read or a write the system refuses is placed as the file by the name the operator gave it.
    """

    with placed_at(out.name):
        found = found_at(out.path)
        if found is None or found.st_size == 0:
            return

        with out.path.open("rb+") as file:
            file.seek(-1, 2)
            if file.read(1) != b"\n":
                file.write(b"\n")


@dataclass
class CandidatesWrite:
    """The candidates file's sink, the log appended as each session ends: a session's lines written whole or not at all, a write the system refuses placed as the file by the name the operator gave it.

    The candidates file is a log: every candidate the scorers saw is appended as its session
    ends and no line of it is ever rewritten, so it takes no part file; the records file's write
    path copies the file whole each run, which the log's vectors would make cost the log's size.
    The file is raw, every byte handed to the system as it is written, so a write cut short is
    cut back to the session's start and no torn line stays in the log.

    Attributes:
        out: the candidates file as a line names it, beside the records file as the operator gave it.
        file: the log open for appending, unbuffered.
    """

    out: GivenFile
    file: IO[bytes]

    def write(self, text: str) -> None:
        """One session's lines out, whole; nothing for a session that judged no candidate.

        A write the system refuses or cuts short is cut back to where the session's lines began,
        as far as the system lets it, before the refusal goes on.
        """

        if not text:
            return

        with placed_at(self.out.name):
            written_whole(self.file, text.encode("utf-8"))

    def close(self) -> None:
        """Close the log, a close the system refuses placed as the file."""

        with placed_at(self.out.name):
            self.file.close()


def appended(out: GivenFile) -> CandidatesWrite:
    """The candidates file opened for appending, raw, an open the system refuses placed as the file by the name the operator gave it.

    The log's two opens are terminated()'s, which ends a line a cut run left, and this one; the
    records file keeps its one writer, RecordsWrite.
    """

    with placed_at(out.name):
        return CandidatesWrite(out, out.path.open("ab", buffering=0))

"""The dropped-sessions sidecar beside a records file: its destination held as the candidates file's is, and its one sink.

The sidecar is the one record of every session that ended without a kept line, under every
door: one Dropped line per session with its identity, the source and the session id, the
source and source id as identity() writes them, and its reason, so a resume asks it no more
and the report carries counts alone: the writer's existing() reads it through dropped_before into Done,
whose holds() a rerun selects by, --limit counting after the skip. A session a call the route
never answered is failed, not dropped: no line here, and a rerun drafts it again. The sidecar is
opened with the candidates log before the first session ends, so a run that drops nothing leaves
it empty beside the records file, as the candidates log is left: an empty sidecar is no output,
and the report's settings check reads it as none.
"""

import stat
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from thirdviewbench.arguments import GivenFile, Resolved, placed_at, would_track
from thirdviewbench.data.build.draft.candidates import (
    candidates_path,
    identity_of,
)
from thirdviewbench.data.build.draft.options import DROPPED_SUFFIX
from thirdviewbench.data.build.draft.records import Dropped
from thirdviewbench.data.build.draft.writer import (
    dropped_path,
    drops_words,
    report_path,
    written_whole,
)
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.readers.unread import found_at


def sidecar_file(out: GivenFile) -> GivenFile:
    """The dropped-sessions sidecar as given beside its resolved path, held to the records file's own folder as the candidates file is, before anything is written.

    Its destination, a link at its name followed, is a file or nothing in the records file's
    folder, never a folder, never a path out of it, never one git would track there; and it is a
    fourth file beside the records file, its report and its candidates file: a link at the
    sidecar's name to any of the three, or a hard link among them, is refused, since the aliased
    file would be overwritten by the records' promotion or corrupted by the drops' lines.

    Raises:
        FileRefusalError: the sidecar, placed beside --out by the name the operator typed, is a folder, leads out of the records file's folder, sits where git would track it, or is one file with the records file, its report or its candidates file.
        OSError: the system refused to read the destination, placed the same way with the errno's words.
    """

    given = str(Path(out.given).with_suffix(DROPPED_SUFFIX))
    place = drops_words(out)
    with placed_at(place):
        path = dropped_path(out.path).resolve()
        found = found_at(path)
    if found is not None and stat.S_ISDIR(found.st_mode):
        raise FileRefusalError(f"{place}: a folder, not a file")

    if path.parent != out.path.parent:
        raise FileRefusalError(f"{place}: a link out of the records file's folder")

    with placed_at(place):
        tracked = would_track(out.path.parent, str(path))
    if tracked:
        raise FileRefusalError(f"{place}: inside a checkout where git would track it")

    with placed_at(out.name):
        destinations = {
            identity_of(destination)
            for destination in (
                out.path.resolve(),
                report_path(out.path).resolve(),
                candidates_path(out.path).resolve(),
                path,
            )
        }
    if len(destinations) < 4:
        raise FileRefusalError(
            f"{place}: one file with the records file, its report or its candidates file"
        )

    return GivenFile(given, Resolved(path))


def sidecar_terminated(path: Path, place: str) -> None:
    """End an unterminated last line of the file at `path`, the records file or its sidecar, with its newline before anything is appended, as the writer ends its index, so no two records share a line.

    A read or a write the system refuses is placed at `place`, the file by the name the operator
    gave it or the sidecar beside it.
    """

    with placed_at(place):
        found = found_at(path)
        if found is None or found.st_size == 0:
            return

        with path.open("rb+") as file:
            file.seek(-1, 2)
            if file.read(1) != b"\n":
                file.write(b"\n")


@dataclass
class SidecarWrite:
    """The sidecar's one sink, appended as each session ends without a kept line: a Dropped record per line, written whole or cut back, a write the system refuses placed as the sidecar beside the records file.

    The sink takes the record and nothing else, so no line reaches the sidecar but through it:
    every end without a kept line is one call here, from the one place that takes a session's
    end.

    Attributes:
        out: the records file as the operator gave it, beside which a line names the sidecar.
        file: the sidecar open for appending, unbuffered.
    """

    out: GivenFile
    file: IO[bytes]

    def dropped(self, record: Dropped) -> None:
        """One dropped session's line out, whole."""

        with placed_at(drops_words(self.out)):
            written_whole(self.file, (record.model_dump_json() + "\n").encode("utf-8"))

    def close(self) -> None:
        """Close the sidecar, a close the system refuses placed as the sidecar."""

        with placed_at(drops_words(self.out)):
            self.file.close()


def appended_sidecar(out: GivenFile, path: Path) -> SidecarWrite:
    """The sidecar at `path`, its destination as sidecar_file resolved it, opened for appending, raw, an open the system refuses placed as the sidecar beside the records file `out` as the operator gave it."""

    with placed_at(drops_words(out)):
        return SidecarWrite(out, path.open("ab", buffering=0))

"""A tree's hand-written survey data staged as the files a source ships, every byte fixed by the contents: rows as parquet, JSON Lines, CSV or one array, a tree of files with its archives, and the record of one tree's data the staging reads through."""

import csv
import gzip
import io
import shutil
import tarfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pyarrow as pa
import pyarrow.parquet as pq

from thirdviewbench.contracts.code import TreeCode
from thirdviewbench.contracts.survey.declared import (
    GLOB_CHARACTERS,
    FileEntry,
    FolderEntry,
    GlobEntry,
)
from thirdviewbench.data.survey.sources.formats import json_files
from thirdviewbench.data.survey.sources.records import Row, Source
from thirdviewbench.readers.json_text import dumps, json_value
from thirdviewbench.readers.unread import is_file_at, is_folder_at

# Two rows per group, so the six example issues make three groups and the three chats two.
ROW_GROUP_SIZE = 2

# A hand-written tree's file is named for what it becomes when staged: the last suffix comes off and the one before
# says the shape, a JSON array as JSON Lines (a JSON object as one document under that name) or as parquet, a JSON
# text gzipped. Any other file is copied as it is.
STAGED = {".jsonl": "lines", ".parquet": "parquet", ".gz": "gzip"}

# A hand-written folder whose name ends so is staged as the deflated zip archive its name says, every member dated alike.
ZIP_DIR = ".zip.dir"
ZIP_DATE = (1980, 1, 1, 0, 0, 0)

# A hand-written folder whose name ends in one of these is staged as the archive its name says.
ARCHIVE_DIRS = (".tar.gz.dir", ".tar.zst.dir", ZIP_DIR)


@dataclass(frozen=True)
class Pinned:
    """One tree's hand-written survey data and the sources it pins, what every staging and run helper reads through: the public tree's examples and registry, or a --sources-dir tree's registry under its clean clone."""

    # The hand-written rows and expected outputs, one folder per source.
    data: Path

    # The source by name: an example's, or a registry's.
    sources: Mapping[str, Source]

    # The planted tree code every run names, which no clone has.
    code: TreeCode

    # The source a boundary over bare locations is declared through, its entries replaced by the caller's.
    boundary_source: Source

    # The folder a source's rows sit in where it is not the source's own: the public JSON variants read the chats' rows.
    folders: Mapping[str, str] = field(default_factory=dict)

    # The --sources-dir trees a run loads; none by default.
    sources_dirs: tuple[Path, ...] = ()


def written_rows(pinned: Pinned, source: str) -> list[Row] | dict[str, list[Row]]:
    """The source's rows.json as written: the rows as one list, or by the file's path inside its repository.

    Raises:
        TypeError: the file holds neither.
    """

    folder = pinned.data / pinned.folders.get(source, source)
    written = json_value((folder / "rows.json").read_text(encoding="utf-8"))
    if not isinstance(written, list | dict):
        raise TypeError("rows.json: neither a list of rows nor a dict of them by file")

    return written


def files_of(pinned: Pinned, source: str) -> dict[str, list[Row]] | None:
    """The source's hand-written rows by the file's path inside its repository when rows.json is a dict keyed by that path, None for a one-file source whose rows.json is a list."""

    written = written_rows(pinned, source)
    if isinstance(written, list):
        return None

    return written


def rows_of(pinned: Pinned, source: str) -> list[Row]:
    """The source's hand-written rows, every file's in file order."""

    written = written_rows(pinned, source)
    if isinstance(written, list):
        return written

    return [row for rows in written.values() for row in rows]


def csv_rows(path: Path, rows: list[Row]) -> None:
    """The rows as one CSV file at the path, the first row's keys the header and every later row's keys among them, a missing one written empty.

    Raises:
        ValueError: a row holds a column outside the header, by the row's position; the writer's own refusal would print the key.
    """

    header = list(rows[0])
    for index, row in enumerate(rows):
        if not set(row) <= set(header):
            raise ValueError(f"row {index + 1}: a column outside the first row's")

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_rows(path: Path, rows: list[Row]) -> Path:
    """The rows as one file at the path, in the shape its suffix names: parquet with ROW_GROUP_SIZE rows per group, JSON Lines, CSV with the first row's keys as the header, or one JSON array.

    Raises:
        ValueError: as csv_rows raises.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=ROW_GROUP_SIZE)
    elif path.suffix == ".csv":
        csv_rows(path, rows)
    elif path.suffix == ".jsonl":
        path.write_text("".join(dumps(row) + "\n" for row in rows), encoding="utf-8")
    else:
        path.write_text(dumps(rows), encoding="utf-8")

    return path


def rows_file(
    pinned: Pinned, source: str, folder: Path, rows: list[Row] | None = None
) -> Path:
    """The source's rows, or the rows given, under the folder as its own files are shaped: one document per row behind a glob for a documents reader, else one file with the source's suffix."""

    if rows is None:
        rows = rows_of(pinned, source)

    shipped = pinned.sources[source]
    if shipped.reader is json_files.DOCUMENTS:
        for index, row in enumerate(rows):
            (folder / f"{source}-{index}.json").write_text(dumps(row), encoding="utf-8")

        return folder / f"{source}-*.json"

    suffix = Path(shipped.entries[0].path).suffix

    return write_rows(folder / f"{source}{suffix}", rows)


def entry_of(location: str) -> FileEntry | GlobEntry:
    """The staged location as the typed entry its spelling says: a glob when its name holds a pattern character, else a file."""

    if GLOB_CHARACTERS.isdisjoint(location):
        return FileEntry(path=location)

    return GlobEntry(path=location)


def rows_files(
    pinned: Pinned,
    source: str,
    folder: Path,
    files: dict[str, list[Row]] | None = None,
) -> tuple[FileEntry | FolderEntry | GlobEntry, ...]:
    """The source's rows, or the files given, under the folder as typed entries.

    A one-file source as rows_file shapes it, a several-file source one file per upstream path,
    so a reader keyed on a file's folder sees the upstream layout, a tree source as its staged
    tree, a folder entry.
    """

    if files is None and is_folder_at(pinned.data / source / "tree"):
        return (FolderEntry(path=str(tree_of(pinned, source, folder))),)

    if files is None:
        files = files_of(pinned, source)

    if files is None:
        return (entry_of(str(rows_file(pinned, source, folder))),)

    return tuple(
        FileEntry(path=str(write_rows(folder / tail, rows)))
        for tail, rows in files.items()
    )


def staged_name(path: Path) -> tuple[Path, str | None]:
    """The name a hand-written file is staged under and the shape it takes: a .json file whose stem ends in a shape suffix loses the .json, any other file keeps its name and is copied."""

    shape = STAGED.get(Path(path.stem).suffix)
    if path.suffix == ".json" and shape is not None:
        return path.with_suffix(""), shape

    return path, None


def gzipped(target: Path, data: bytes) -> None:
    """The bytes gzipped under the target with no time or file name of their own, so the staged size depends on the contents alone."""

    with (
        target.open("wb") as file,
        gzip.GzipFile(fileobj=file, mode="wb", mtime=0, filename="") as compressed,
    ):
        compressed.write(data)


def staged_file(source: Path, target: Path, shape: str | None) -> None:
    """One file of a hand-written tree written under its staged name, in the shape its name says.

    Raises:
        TypeError: a .jsonl.json file holding neither a list of rows nor one document, or a .parquet.json file holding no list of rows, by the shape alone.
    """

    if shape is None:
        shutil.copyfile(source, target)
        return

    if shape == "gzip":
        gzipped(target, source.read_bytes())
        return

    rows = json_value(source.read_text(encoding="utf-8"))
    if shape == "lines" and isinstance(rows, dict):
        # A log some agents write as one document under the .jsonl name.
        target.write_text(dumps(rows, indent=2) + "\n", encoding="utf-8")
        return

    if not isinstance(rows, list):
        raise TypeError("a staged JSON file is neither a list of rows nor one document")

    if shape == "lines":
        target.write_text("".join(dumps(row) + "\n" for row in rows), encoding="utf-8")
        return

    pq.write_table(pa.Table.from_pylist(rows), target)


def plain(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """A member with no owner, name or time of its own, so the archive's bytes depend on its contents alone."""

    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    info.mode = 0o755 if info.isdir() else 0o644

    return info


def stats_last(root: Path) -> Callable[[Path], tuple[str, bool, tuple[str, ...]]]:
    """The key that orders an archive's members: by run folder, each run's eval_stats.json after its task folders as the scaffold left them, the rest by path, so the bytes never depend on how the folder was walked."""

    def key(path: Path) -> tuple[str, bool, tuple[str, ...]]:
        relative = path.relative_to(root)
        return relative.parts[0], path.name == "eval_stats.json", relative.parts

    return key


def tarred(source: Path) -> bytes:
    """A hand-written folder as one tar, its files under their paths inside the folder with each run's evaluation after its logs, every byte fixed by the contents: no owner, name or time on a member."""

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path in sorted(source.rglob("*"), key=stats_last(source)):
            archive.add(
                path,
                arcname=str(path.relative_to(source)),
                recursive=False,
                filter=plain,
            )

    return buffer.getvalue()


def zipped(source: Path, target: Path) -> None:
    """A hand-written folder as the deflated zip archive the set ships, its files under their paths inside the folder in path order, one date and no attribute of their own, so the bytes depend on the contents alone."""

    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for path in sorted(source.rglob("*")):
            if is_file_at(path):
                info = ZipInfo(path.relative_to(source).as_posix(), date_time=ZIP_DATE)
                info.compress_type = ZIP_DEFLATED
                archive.writestr(info, path.read_bytes())


def archived(source: Path, target: Path) -> None:
    """A hand-written folder as the archive the set ships, by the target's suffix: .gz a tar with no time or name on the gzip, .zst a tar through pyarrow's codec, .zip deflated with one date on every member, so the bytes depend on the contents alone.

    Raises:
        ValueError: the target's suffix names no archive form the staging writes.
    """

    if target.suffix == ".zip":
        zipped(source, target)
        return

    if target.suffix == ".gz":
        gzipped(target, tarred(source))
        return

    if target.suffix == ".zst":
        sink = pa.BufferOutputStream()
        with pa.CompressedOutputStream(sink, "zstd") as compressed:
            compressed.write(tarred(source))
        target.write_bytes(sink.getvalue().to_pybytes())
        return

    raise ValueError("no archive form for the target's suffix")


def tree_of(
    pinned: Pinned, source: str, folder: Path, root: Path | None = None
) -> Path:
    """The source's hand-written tree, or the copy of it a case edited under `root`, staged under the folder in the shape the set ships: a folder named *.tar.gz.dir, *.tar.zst.dir or *.zip.dir as that archive, every other file by its name's rule."""

    if root is None:
        root = pinned.data / source / "tree"
    staged = folder / source
    for path in sorted(root.rglob("*")):
        if is_folder_at(path) and path.name.endswith(ARCHIVE_DIRS):
            target = staged / path.relative_to(root).with_name(
                path.name.removesuffix(".dir")
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            archived(path, target)
            continue

        if not is_file_at(path) or any(
            part.endswith(ARCHIVE_DIRS) for part in path.parts
        ):
            continue

        name, shape = staged_name(path.relative_to(root))
        target = staged / name
        target.parent.mkdir(parents=True, exist_ok=True)
        staged_file(path, target, shape)

    return staged


def location_of(pinned: Pinned, source: str, folder: Path) -> Path:
    """Where the source's hand-written data sits once staged under the folder: its tree, or its rows as one file."""

    if is_folder_at(pinned.data / source / "tree"):
        return tree_of(pinned, source, folder)

    return rows_file(pinned, source, folder)


def units_in(root: Path, pattern: str, needs: tuple[str, ...] = ()) -> int:
    """The hand-written units under the root: the paths the pattern matches, each holding every file it needs, read through the seam."""

    return sum(
        1
        for path in root.glob(pattern)
        if all(is_file_at(path / name) for name in needs)
    )

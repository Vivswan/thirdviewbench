"""Members of a zip archive, on the hub or on disk, read through the standard library's zipfile and said in the house's refusal form.

Every refusal names the location, or the caller's place and the member's position, and the kind,
never the library's words, which carry member names, bytes and offsets.

The archive opens through the declared boundary, so on the hub it reads by HTTP range, or from
its whole copy under the cache once filled, and on disk from the file, and zipfile reads it over
that open file: the directory from the end record, then one member through the library's member
stream, never the archive whole. The library's readings are the house's readings: a prefixed
self-extracting archive and concatenated archives read as zipfile reads them, from the end record
and the one directory it names, and the zip64 forms as zipfile reads them. A member is found by
the caller's text among the directory's names, in directory order, a name under two entries
refused by the later position repeating the earlier and a name the directory lacks a
MissingMemberError the caller may count; its declared size is held against the cap before any
read; the read asks one byte past the declared size, so the stream's end and the library's CRC
check are reached, and a member that yields fewer bytes than declared is refused; more cannot
arrive, since the library cuts the stream at the declared size and then checks the CRC. The two
boundaries translate the library's refusals alone, each class to one kind in the tables below,
a warning the library would print raised as an error inside them and translated the same way,
since its words carry the member's name; the file's or the hub's own failure, an OSError or an
HTTP failure, behind a library error at the open or on its own at the read, is itself, for the
boundary around the open to word by its kind, the one exception bzip2's own OSError with no errno
at the member read, which is its corrupt stream; any other exception propagates unchanged. A
class the library adds tomorrow is translated when it derives from a row's class, a warning or a
RuntimeError at the read among them, and escapes as itself otherwise; the corruption pin over
every method the library reads is the tripwire for the damaged inputs it exercises, no more. A caller that took the location from a listing catches
MalformedArchiveError and the OSError of the open and says the archive by its position instead.
"""

import lzma
import warnings
import zipfile
import zlib
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import IO

import httpx2

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.records import RowShapeError
from thirdviewbench.readers.refused import causes

# The kinds the open says: the library's malformed archive, a zip64 form it declines, a directory name outside the encoding its flag names, a zip form it does not read, and a warning it would print.
MALFORMED_ARCHIVE = "malformed zip"
ZIP64_OUTSIDE = "zip64 outside the reader"
NAME_ENCODING = "a member name outside its encoding"
UNREAD_FORM = "a form the library does not read"
LIBRARY_WARNING = "a warning from the library"

# The kinds a member read says, each after the member's position: the library's malformed member, a stream that does not inflate or ends early, an encrypted member, a declared size over the cap, and fewer bytes than declared.
MALFORMED_MEMBER = "malformed zip member"
CORRUPT_STREAM = "corrupt stream"
ENCRYPTED = "encrypted"
OVER_CAP = "larger than the cap"
SHORTER = "shorter than declared"

# The declared size a member may have and still be read, in bytes, unless the caller passes its own cap: above the source sheet's largest member, 159,192,700 bytes, with room.
MEMBER_CAP = 256 * 1024 * 1024

# The library's refusals at open, each class to its kind, walked in order: the version past the library's is its NotImplementedError, and a warning raised as an error is its own class.
ARCHIVE_KINDS: tuple[tuple[type[BaseException], str], ...] = (
    (zipfile.BadZipFile, MALFORMED_ARCHIVE),
    (zipfile.LargeZipFile, ZIP64_OUTSIDE),
    (UnicodeDecodeError, NAME_ENCODING),
    (NotImplementedError, UNREAD_FORM),
    (Warning, LIBRARY_WARNING),
)

# The library's refusals at a member read, walked in order: the unread form before the encryption it derives from; a plain OSError with no errno is bzip2's own corrupt stream, the file's and the hub's failures being their own classes.
MEMBER_KINDS: tuple[tuple[type[BaseException], str], ...] = (
    (zipfile.BadZipFile, MALFORMED_MEMBER),
    (zlib.error, CORRUPT_STREAM),
    (lzma.LZMAError, CORRUPT_STREAM),
    (EOFError, CORRUPT_STREAM),
    (UnicodeDecodeError, NAME_ENCODING),
    (NotImplementedError, UNREAD_FORM),
    (RuntimeError, ENCRYPTED),
    (Warning, LIBRARY_WARNING),
)

# Every class a boundary catches, the tables' and bzip2's OSError: anything else is never caught.
ARCHIVE_CLASSES = tuple(kind_class for kind_class, _ in ARCHIVE_KINDS)
MEMBER_CLASSES = (*(kind_class for kind_class, _ in MEMBER_KINDS), OSError)


class MalformedArchiveError(RowShapeError):
    """An archive the library refuses at open, in two parts: the location the caller gave and the kind, never the library's words; a worker pool carries it to the parent whole."""

    def __init__(self, location: str, kind: str) -> None:
        """The message as `location: kind`, the two parts kept for the crossing."""

        super().__init__(f"{location}: {kind}")
        self.location = location
        self.kind = kind

    def __reduce__(self) -> tuple[type[MalformedArchiveError], tuple[str, str]]:
        """How the error crosses from a worker to the parent: the class with its two parts, since the base's own form would hand the message to the first."""

        return MalformedArchiveError, (self.location, self.kind)


class MissingMemberError(RowShapeError):
    """A member the archive's directory does not hold, named with the place the caller gave and never the name asked for: a caller counts it and reads on, or refuses as it sees fit."""


@dataclass(frozen=True)
class Archive:
    """An archive open for member reads: the library's reader, and the file the boundary handed out under it."""

    reader: zipfile.ZipFile
    file: IO[bytes]


def own_failure(error: BaseException) -> BaseException | None:
    """The file's or the hub's own failure behind a library error, which keeps its kind for the boundary around the open: the first OSError or HTTP failure in the chain of causes, None when the chain holds none."""

    for cause in causes(error):
        if isinstance(cause, (OSError, httpx2.HTTPError)):
            return cause

    return None


def kind_of(
    error: BaseException, kinds: tuple[tuple[type[BaseException], str], ...]
) -> str | None:
    """The kind the table gives the error, by the first class it is an instance of; None when the table names none."""

    for kind_class, kind in kinds:
        if isinstance(error, kind_class):
            return kind

    return None


@contextmanager
def opened_archive(boundary: Boundary, location: str) -> Generator[Archive]:
    """The archive at the location, open for member reads, its directory read by the library once; the reader and the file under it close when the block ends.

    Args:
        boundary: the boundary the archive is opened through.
        location: the archive, an hf:// location or a path on disk.

    Yields:
        The open archive.

    Raises:
        OSError: the file is not there, the token is missing or refused, or the hub failed past the retries.
        MalformedArchiveError: the library refuses the archive, named with the location and the kind.
    """

    with boundary.opened(location) as file:
        # The library's refusals alone are translated, a warning raised as one of them, the chain ended here since the library's words carry names and offsets; the file's or the hub's own failure behind one is itself.
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                reader = zipfile.ZipFile(file)
        except ARCHIVE_CLASSES as error:
            failure = own_failure(error)
            if failure is not None:
                refuse(failure)
            refuse(
                MalformedArchiveError(
                    location, kind_of(error, ARCHIVE_KINDS) or MALFORMED_ARCHIVE
                )
            )

        with reader:
            yield Archive(reader, file)


def member_bytes(
    archive: Archive, name: str, where: str, source: str, cap: int = MEMBER_CAP
) -> bytes:
    """One member whole: its one entry found by the caller's text among the directory's names, its declared size held against the cap, then its bytes through the library's member stream.

    One byte past the declared size asked for, so a member yielding fewer is refused.

    Args:
        archive: the open archive.
        name: the member's name as the caller was given it, never printed.
        where: the place the caller names in a refusal, a row by its position.
        source: the source's name, for the refusal.
        cap: the declared size a member may have and still be read, in bytes.

    Returns:
        The member's bytes.

    Raises:
        MissingMemberError: the archive has no such member, named with the source and the place, so a caller can count the lacking member and read on.
        RowShapeError: a name under two entries, a declared size over the cap, fewer bytes than declared, or the library's own refusal of the member, by position and kind, never the name.
    """

    found = [
        (position, info)
        for position, info in enumerate(archive.reader.infolist(), 1)
        if info.filename == name
    ]
    if not found:
        raise MissingMemberError(f"{source}: {where} names a member the archive lacks")

    if len(found) > 1:
        raise RowShapeError(
            f"{source}: {where}: member {found[1][0]} repeats member {found[0][0]}"
        )

    position, info = found[0]
    place = f"{source}: {where}: member {position}"
    if info.file_size > cap:
        raise RowShapeError(f"{place}: {OVER_CAP}")

    # The library's member stream, opened by the library's own name over the archive already open; its refusals alone are translated, a warning raised as one of them, the chain ended here since its words carry the name; the file's or the
    # hub's failure is itself.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with zipfile.ZipFile.open(archive.reader, info) as stream:
                data = stream.read(info.file_size + 1)
    except MEMBER_CLASSES as error:
        kind = kind_of(error, MEMBER_KINDS)
        if kind is None and type(error) is OSError and error.errno is None:
            kind = CORRUPT_STREAM
        if kind is None:
            raise
        refuse(RowShapeError(f"{place}: {kind}"))

    if len(data) < info.file_size:
        raise RowShapeError(f"{place}: {SHORTER}")

    return data

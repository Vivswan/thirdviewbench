"""The zip member reader over archives the standard library writes and byte patches on them.

Each read as the library reads it, each refusal by the location or the caller's place and the
member's position with the kind, never the library's words, which carry names.
"""

import errno
import io
import json
import pickle
import re
import struct
import warnings
import zipfile
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import ClassVar, Self
from zipfile import ZIP_BZIP2, ZIP_DEFLATED, ZIP_LZMA, ZIP_STORED, ZipFile, ZipInfo

import httpx2
import pytest
from helpers.survey import PINNED

from thirdviewbench.data.audit.call.retry import Retry
from thirdviewbench.data.survey.sources.declared import Boundary, RefusedError
from thirdviewbench.data.survey.sources.formats import hub, zip_members
from thirdviewbench.data.survey.sources.records import RowShapeError
from thirdviewbench.testing import reading

# A path and a token planted as a member's name: no refusal below carries the folder, the token, the library's class names or its own words.
PLANTED = "home/example/secret-sk-example-A9bX7c0.json"
LEAKS = (
    "home/example",
    "sk-example-A9bX7c0",
    "ZipInfo",
    "Bad ",
    "zip file",
    "password",
    "0xff",
    "9.9",
)

# The two members of the hand-written archive: one small and deflated, one ten mebibytes stored as it is, so a bounded read is measurably short of the whole.
SMALL = b'{"run": 1, "words": "a small member"}\n'
BIG = bytes(range(256)) * 40_960
SMALL_NAME = "example/round1/small.json"
BIG_NAME = "example/round1/big.bin"
LONG = SMALL * 40

# A location in the hub's grammar, handed to the reader to see it reach the file opener unchanged; a date for every member, so the bytes depend on the contents alone.
HUB_LOCATION = "hf://datasets/example-org/example-set@0123456789abcdef0123456789abcdef01234567/v1/example.zip"
EPOCH = (1980, 1, 1, 0, 0, 0)

# A JSON text holding a line separator inside a string, written as its escape here so the file stays ASCII.
SEPARATED = '{"text": "a\u2028b"}'.encode()

# The place every member refusal below names, and the member line every refusal of member 1 at that place begins with.
WHERE = "row 3"
MEMBER = "example: row 3: member 1"

# The central entry's layout: its signature and the offsets of the fields the crafts patch.
CENTRAL_SIGNATURE = b"PK\x01\x02"
END_SIGNATURE = b"PK\x05\x06"
CENTRAL = {
    "version": 6,
    "flags": 8,
    "method": 10,
    "crc": 16,
    "size": 24,
    "offset": 42,
    "name": 46,
}
LOCAL_FLAGS = 6
LOCAL_NAME = 30

# The largest member the source sheet records for the dataset this reader serves, in bytes.
LARGEST_MEMBER = 159_192_700

# The general-purpose flag bits the crafts set, a method the library does not read, and the declared size cap the bounded-read pins use.
ENCRYPTED = 0x1
UTF8_NAMES = 0x800
UNKNOWN_METHOD = 99
ONE_MEBIBYTE = 1024 * 1024

# A retry policy for the stand-in hub: two retries, and a base and cap of zero, so every wait is zero.
NO_WAIT = Retry(retries=2, backoff=0.0, cap=0.0)

type Entry = tuple[str, bytes, int]


def archive_of(entries: list[Entry]) -> bytes:
    """An archive of the entries, each a name, its bytes and its compression method, in the order given; a name written twice is written twice."""

    buffer = io.BytesIO()
    with warnings.catch_warnings(), ZipFile(buffer, "w") as archive:
        warnings.simplefilter("ignore")
        for name, data, method in entries:
            info = ZipInfo(name, date_time=EPOCH)
            info.compress_type = method
            archive.writestr(info, data)

    return buffer.getvalue()


def two_members() -> bytes:
    """The hand-written archive: the big member stored first, the small one deflated after it."""

    return archive_of([(BIG_NAME, BIG, ZIP_STORED), (SMALL_NAME, SMALL, ZIP_DEFLATED)])


class Unseekable:
    """A write-only sink with no position, so zipfile writes each member's CRC and sizes in a data descriptor after its data."""

    def __init__(self) -> None:
        self.buffer = io.BytesIO()

    def write(self, data: bytes) -> int:
        """The bytes appended."""

        return self.buffer.write(data)

    def flush(self) -> None:
        """Nothing buffered beyond the sink."""

    def close(self) -> None:
        """Nothing to release: zipfile leaves a passed-in file to its owner, and the buffer is read after."""


def streamed_archive(name: str, data: bytes, method: int, zip64: bool = False) -> bytes:
    """A one-member archive written to a sink with no position: the member carries the descriptor flag and its fields follow its data, eight bytes wide under zip64."""

    sink = Unseekable()
    with ZipFile(sink, "w") as archive:
        info = ZipInfo(name, date_time=EPOCH)
        info.compress_type = method
        with archive.open(info, "w", force_zip64=zip64) as member:
            member.write(data)

    return sink.buffer.getvalue()


def commented_archive(name: str, data: bytes, entry_comment: bytes = b"") -> bytes:
    """A one-member archive whose end record carries a comment, and whose entry carries one where given."""

    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        info = ZipInfo(name, date_time=EPOCH)
        info.comment = entry_comment
        archive.writestr(info, data)
        archive.comment = b"an example comment"

    return buffer.getvalue()


def prefixed_archive(name: str, data: bytes) -> bytes:
    """An archive the library wrote onto a stream positioned after a two-byte mark and 128 zero bytes, every offset a file position."""

    buffer = io.BytesIO(b"MZ" + bytes(128))
    buffer.seek(0, io.SEEK_END)
    with ZipFile(buffer, "w") as archive:
        archive.writestr(ZipInfo(name, date_time=EPOCH), data)

    return buffer.getvalue()


class Counting(io.BytesIO):
    """A seekable file over the bytes that keeps each read as requested: its offset and the length asked for, the rest of the file for a read with no length."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.reads: list[tuple[int, int]] = []

    def read(self, size: int | None = -1) -> bytes:
        """The bytes, the request recorded first."""

        asked = len(self.getvalue()) - self.tell() if size is None or size < 0 else size
        self.reads.append((self.tell(), asked))

        return super().read(size)


class Breaking(io.BytesIO):
    """A seekable file over the bytes whose read at one offset raises the failure given, a hub transport's or the system's own."""

    def __init__(self, data: bytes, at: int, failure: Exception | None = None) -> None:
        super().__init__(data)
        self.at = at
        self.failure = failure or httpx2.ReadError("the connection broke")

    def read(self, size: int | None = -1) -> bytes:
        """The bytes, or the failure at the one offset."""

        if self.tell() == self.at:
            raise self.failure

        return super().read(size)


class Short(io.BytesIO):
    """A seekable file over the bytes that yields nothing for a read starting inside one span, as a member cut short does, the rest of the file whole."""

    def __init__(self, data: bytes, start: int, end: int) -> None:
        super().__init__(data)
        self.span = (start, end)

    def read(self, size: int | None = -1) -> bytes:
        """The bytes up to the span, none from inside it."""

        start, end = self.span
        if start <= self.tell() < end:
            return b""

        if self.tell() < start and (
            size is None or size < 0 or self.tell() + size > start
        ):
            size = start - self.tell()

        return super().read(size)


def status_error(status: int) -> httpx2.HTTPStatusError:
    """The client's error for a status on a range read, Retry-After zero."""

    request = httpx2.Request("GET", "https://hub.example/x")
    response = httpx2.Response(status, headers={"Retry-After": "0"}, request=request)

    return httpx2.HTTPStatusError(f"HTTP {status}", request=request, response=response)


class RangeAnswer:
    """What the scripted client's stream answers: the part asked for, with its Content-Range, or a body that breaks after its first piece."""

    def __init__(self, data: bytes, start: int, end: int, breaks: bool) -> None:
        self.status_code = 206
        self.headers = {"Content-Range": f"bytes {start}-{end}/{len(data)}"}
        self.body = data[start : end + 1]
        self.breaks = breaks

    def iter_bytes(self) -> Iterator[bytes]:
        """The body in two pieces, the second never sent when the connection breaks."""

        half = max(len(self.body) // 2, 1)
        yield self.body[:half]
        if self.breaks:
            raise httpx2.ReadError("the connection reset")
        yield self.body[half:]

    def raise_for_status(self) -> None:
        """A part of the file is never an error."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: object) -> None:
        return None


class ScriptedClient:
    """A stand-in for the process's hub client over one archive: the first range request answers 503, the rest serve the part asked for, and every read reaching the file's last byte, the end record's, resets mid-body."""

    data: ClassVar[bytes] = b""
    answered: ClassVar[int] = 0
    resets: ClassVar[int] = 0

    def stream(self, method: str, url: str, headers: dict[str, str]) -> RangeAnswer:
        """The scripted answer for the range asked."""

        del method, url
        kind = type(self)
        kind.answered += 1
        if kind.answered == 1:
            raise status_error(503)

        start, end = (
            int(part) for part in headers["Range"].removeprefix("bytes=").split("-")
        )
        breaks = end + 1 >= len(kind.data)
        kind.resets += int(breaks)

        return RangeAnswer(kind.data, start, end, breaks)


def info_of(data: bytes, name: str) -> ZipInfo:
    """The member's directory entry as the library reads it."""

    with ZipFile(io.BytesIO(data)) as archive:
        return archive.getinfo(name)


def central_offset(data: bytes, name: str) -> int:
    """Where the member's central directory entry starts: the entry whose name bytes are the name's."""

    encoded = name.encode()
    at = data.find(CENTRAL_SIGNATURE)
    while at >= 0:
        start = at + CENTRAL["name"]
        if data[start : start + len(encoded)] == encoded:
            return at

        at = data.find(CENTRAL_SIGNATURE, at + 1)

    raise AssertionError("no central entry under the name")


def data_start(data: bytes, name: str) -> int:
    """Where the member's compressed bytes start: its local header, its name and its extra field skipped."""

    offset = info_of(data, name).header_offset
    name_length = int.from_bytes(data[offset + 26 : offset + 28], "little")
    extra_length = int.from_bytes(data[offset + 28 : offset + 30], "little")

    return offset + LOCAL_NAME + name_length + extra_length


def patched(data: bytes, at: int, value: bytes) -> bytes:
    """The bytes with `value` written over them at `at`."""

    return data[:at] + value + data[at + len(value) :]


def flipped(data: bytes, at: int) -> bytes:
    """The bytes with the one at `at` inverted."""

    return patched(data, at, bytes([data[at] ^ 0xFF]))


def in_central_entry(data: bytes, name: str, field: str, value: bytes) -> bytes:
    """The bytes with the field written in the member's central entry."""

    return patched(data, central_offset(data, name) + CENTRAL[field], value)


def with_name_bytes(data: bytes, name: str, written: bytes, flags: int) -> bytes:
    """The bytes with the member's name replaced in both headers by `written`, of the same length, and the flag word written in both."""

    local = info_of(data, name).header_offset
    central = central_offset(data, name)
    data = patched(data, local + LOCAL_NAME, written)
    data = patched(data, local + 6, flags.to_bytes(2, "little"))
    data = patched(data, central + CENTRAL["name"], written)

    return patched(data, central + CENTRAL["flags"], flags.to_bytes(2, "little"))


def path_of(folder: Path, data: bytes) -> Path:
    """The archive bytes written under the folder."""

    path = folder / "example.zip"
    path.write_bytes(data)

    return path


def member_of(
    folder: Path, data: bytes, name: str, cap: int = zip_members.MEMBER_CAP
) -> bytes:
    """The member read from the archive bytes through the reader, as a caller at WHERE reads it."""

    with zip_members.opened_archive(
        reading(PINNED, str(path_of(folder, data))), str(path_of(folder, data))
    ) as archive:
        return zip_members.member_bytes(archive, name, WHERE, "example", cap)


def refused(
    folder: Path, data: bytes, name: str, line: str, cap: int = zip_members.MEMBER_CAP
) -> None:
    """The member's read is one RowShapeError whose whole text is `line`, carrying neither the planted name nor the library's words."""

    with pytest.raises(RowShapeError, match=f"^{re.escape(line)}$") as error:
        member_of(folder, data, name, cap)

    assert error.value.__cause__ is None
    for leak in LEAKS:
        assert leak not in str(error.value)


def refused_at_open(folder: Path, data: bytes, kind: str) -> None:
    """The archive's open is one MalformedArchiveError naming the location and the kind, which it carries as its own field, with no planted text, no library words and no cause chained."""

    path = path_of(folder, data)

    with (
        pytest.raises(
            zip_members.MalformedArchiveError,
            match=f"^{re.escape(str(path))}: {re.escape(kind)}$",
        ) as error,
        zip_members.opened_archive(reading(PINNED, str(path)), str(path)),
    ):
        raise AssertionError("the archive opened")

    assert isinstance(error.value, RowShapeError)
    assert error.value.kind == kind
    assert error.value.__cause__ is None
    for leak in LEAKS:
        assert leak not in str(error.value)


def test_a_member_is_read_through_the_library_never_the_archive_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The small member comes back whole from the file the location opens, through the library's end record, directory and member stream: every read together is far short of the big member, and the file closes with the block."""

    data = two_members()
    files: list[Counting] = []

    def counting(boundary: Boundary, location: str) -> Counting:
        del boundary
        assert location == HUB_LOCATION
        files.append(Counting(data))
        return files[-1]

    monkeypatch.setattr(Boundary, "opened", counting)

    with zip_members.opened_archive(
        reading(PINNED, HUB_LOCATION), HUB_LOCATION
    ) as archive:
        small = zip_members.member_bytes(archive, SMALL_NAME, "row 2", "example")

    [file] = files
    assert small == SMALL
    assert sum(length for _, length in file.reads) < len(BIG) // 2
    assert file.closed


def test_a_disk_archive_opens_by_its_path_and_closes_with_the_block(
    tmp_path: Path,
) -> None:
    """Both members of an archive on disk read whole and in any order through one open, and the file is closed when the block ends."""

    path = path_of(tmp_path, two_members())

    with zip_members.opened_archive(reading(PINNED, str(path)), str(path)) as archive:
        small = zip_members.member_bytes(archive, SMALL_NAME, "row 2", "example")
        big = zip_members.member_bytes(archive, BIG_NAME, "row 1", "example")

    assert (small, big) == (SMALL, BIG)
    assert archive.file.closed


def test_a_member_s_bytes_come_back_whole_with_a_line_separator_inside_a_string(
    tmp_path: Path,
) -> None:
    """A JSON member holding a literal line separator inside a string comes back byte for byte and parses to that string: the reader splits nothing and decodes nothing."""

    read = member_of(
        tmp_path, archive_of([("u.json", SEPARATED, ZIP_DEFLATED)]), "u.json"
    )

    assert read == SEPARATED
    assert json.loads(read) == {"text": "a\u2028b"}


@pytest.mark.parametrize(
    ("build", "name", "expected"),
    [
        (lambda: archive_of([("u", LONG, ZIP_STORED)]), "u", LONG),
        (lambda: archive_of([("u", LONG, ZIP_DEFLATED)]), "u", LONG),
        (lambda: archive_of([("u", LONG, ZIP_BZIP2)]), "u", LONG),
        (lambda: archive_of([("u", LONG, ZIP_LZMA)]), "u", LONG),
        (lambda: streamed_archive("u", LONG, ZIP_DEFLATED), "u", LONG),
        (lambda: streamed_archive("u", LONG, ZIP_STORED), "u", LONG),
        (lambda: streamed_archive("u", LONG, ZIP_DEFLATED, zip64=True), "u", LONG),
        (lambda: commented_archive("u", LONG), "u", LONG),
        (lambda: commented_archive("u", LONG, b"an example entry comment"), "u", LONG),
        (lambda: prefixed_archive("u", LONG), "u", LONG),
        (lambda: archive_of([("folder/", b"", ZIP_STORED)]), "folder/", b""),
        (
            lambda: archive_of([("na\u00efve.json", SMALL, ZIP_STORED)]),
            "na\u00efve.json",
            SMALL,
        ),
    ],
    ids=[
        "stored",
        "deflated",
        "bzip2",
        "lzma",
        "streamed deflated with a descriptor",
        "streamed stored with a descriptor",
        "streamed zip64 with an eight-byte descriptor",
        "an archive comment",
        "an entry comment",
        "a prefixed archive",
        "a folder entry, empty",
        "a UTF-8 name",
    ],
)
def test_an_archive_the_library_writes_reads_as_the_library_reads_it(
    build: Callable[[], bytes], name: str, expected: bytes, tmp_path: Path
) -> None:
    """Every form the standard library writes, the methods it reads natively, a streamed member with its descriptor at either width, comments, a prefixed archive, a folder entry and a name beyond ASCII, reads whole as the library reads it."""

    assert member_of(tmp_path, build(), name) == expected


def test_a_name_in_the_old_code_page_reads_as_the_library_decodes_it(
    tmp_path: Path,
) -> None:
    """A name holding a code-page byte in both headers with the UTF-8 bit clear decodes as the code page, in the library's reading, and the member reads whole under that text."""

    data = with_name_bytes(
        archive_of([("x.json", SMALL, ZIP_STORED)]), "x.json", b"\x82.json", 0
    )

    assert member_of(tmp_path, data, b"\x82.json".decode("cp437")) == SMALL


def test_a_zip64_archive_from_the_library_s_writer_reads_whole(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The standard library's writer with its zip64 limit lowered to fifty writes the zip64 end record and locator: the archive reads whole as the library reads it."""

    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 50)
    data = archive_of([("x", b"x" * 40, ZIP_STORED)])
    assert b"PK\x06\x07" in data

    assert member_of(tmp_path, data, "x") == b"x" * 40


def test_two_concatenated_archives_read_as_the_library_reads_them(
    tmp_path: Path,
) -> None:
    """Two archives one after the other: the library reads the directory the last end record names, so the second archive's member reads and the first's is a member the archive lacks."""

    data = archive_of([("first", b"A", ZIP_STORED)]) + archive_of(
        [("second", b"B", ZIP_STORED)]
    )

    assert member_of(tmp_path, data, "second") == b"B"
    with pytest.raises(zip_members.MissingMemberError):
        member_of(tmp_path, data, "first")


def test_a_member_the_archive_lacks_is_refused_by_the_caller_s_place_never_by_name(
    tmp_path: Path,
) -> None:
    """A missing name, a surrogate among them, is a MissingMemberError, a RowShapeError and no OSError: one line naming the source and the caller's place, never the name."""

    for name in (PLANTED, "\ud800"):
        with pytest.raises(
            zip_members.MissingMemberError,
            match=r"^example: row 3 names a member the archive lacks$",
        ) as error:
            member_of(tmp_path, two_members(), name)

        assert isinstance(error.value, RowShapeError)
        assert not isinstance(error.value, OSError)
        assert PLANTED not in str(error.value)


def test_two_entries_under_one_name_are_refused_by_the_later_position(
    tmp_path: Path,
) -> None:
    """A name written twice would read as the later entry's bytes with no word of the first: the read is refused by the later position repeating the earlier, never by the name."""

    data = archive_of([(PLANTED, SMALL, ZIP_STORED), (PLANTED, LONG, ZIP_DEFLATED)])

    refused(tmp_path, data, PLANTED, "example: row 3: member 2 repeats member 1")


@pytest.mark.parametrize(
    "data",
    [
        b"not a zip at all",
        two_members()[:-10],
        b"",
        flipped(two_members(), len(two_members()) - 22),
    ],
    ids=["another file", "cut before its directory", "empty", "no end record"],
)
def test_an_archive_the_library_cannot_read_is_refused_by_location_and_kind(
    data: bytes, tmp_path: Path
) -> None:
    """No archive, a cut directory, an empty file, or one with its end record's signature broken is the library's BadZipFile, said as one MalformedArchiveError naming the location and the kind, no cause chained."""

    refused_at_open(tmp_path, data, "malformed zip")


def test_a_member_name_outside_its_encoding_is_refused_at_open(tmp_path: Path) -> None:
    """A name that is no UTF-8 under the UTF-8 bit fails the library's directory read: the archive is refused by the location and the kind, never the bytes."""

    data = with_name_bytes(
        archive_of([("x.json", SMALL, ZIP_STORED)]), "x.json", b"\xff.json", UTF8_NAMES
    )

    refused_at_open(tmp_path, data, "a member name outside its encoding")


def test_the_library_s_own_words_carry_the_name_and_the_boundary_s_do_not(
    tmp_path: Path,
) -> None:
    """A flipped CRC byte in the directory: read straight through the library the refusal quotes the planted name, so the boundary is doing work when the same bytes are refused by position and kind alone."""

    data = archive_of([(PLANTED, SMALL, ZIP_DEFLATED)])
    data = flipped(data, central_offset(data, PLANTED) + CENTRAL["crc"])

    with (
        pytest.raises(zipfile.BadZipFile, match=re.escape(PLANTED)),
        ZipFile(io.BytesIO(data)) as archive,
    ):
        archive.read(PLANTED)

    refused(tmp_path, data, PLANTED, f"{MEMBER}: malformed zip member")


@pytest.mark.parametrize(
    ("method", "at", "line"),
    [
        (ZIP_STORED, 0, f"{MEMBER}: malformed zip member"),
        (ZIP_DEFLATED, 0, f"{MEMBER}: corrupt stream"),
        (ZIP_BZIP2, 0, f"{MEMBER}: corrupt stream"),
        (ZIP_LZMA, 4, f"{MEMBER}: corrupt stream"),
    ],
    ids=["stored", "deflated", "bzip2", "lzma"],
)
def test_a_corrupt_stream_of_any_method_the_library_reads_is_refused_by_position(
    method: int, at: int, line: str, tmp_path: Path
) -> None:
    """A damaged byte in a member of every method the library reads natively is the library's own error, the CRC's for a stored member, the inflater's, bzip2's or lzma's otherwise, said by position and kind with none of the library's words."""

    data = archive_of([(PLANTED, LONG, method)])
    start = data_start(data, PLANTED)
    damaged = (
        data[start + at] | 0x06 if method == ZIP_DEFLATED else data[start + at] ^ 0xFF
    )

    refused(tmp_path, patched(data, start + at, bytes([damaged])), PLANTED, line)


def test_two_entries_at_one_offset_are_refused_by_position_never_through_the_library_s_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two directory entries naming one local header are the library's overlap warning, which quotes the member's name on stderr while the read goes on: through the boundary the warning is a refusal by position and kind, and nothing reaches stderr."""

    data = archive_of([(PLANTED, SMALL, ZIP_STORED), ("second", LONG, ZIP_DEFLATED)])
    data = in_central_entry(data, "second", "offset", bytes(4))

    with (
        pytest.warns(UserWarning, match=re.escape(PLANTED)),
        ZipFile(io.BytesIO(data)) as archive,
    ):
        archive.read(PLANTED)

    refused(tmp_path, data, PLANTED, f"{MEMBER}: a warning from the library")
    assert capsys.readouterr().err == ""


def test_a_local_name_outside_its_encoding_is_refused_by_position(
    tmp_path: Path,
) -> None:
    """A local header name that is no UTF-8 under its UTF-8 bit, the directory's name sound, is the library's decoding error at the member read, whose words carry the byte: through the boundary it is the position and the kind."""

    data = archive_of([("x.json", SMALL, ZIP_STORED)])
    local = info_of(data, "x.json").header_offset
    data = patched(data, local + LOCAL_FLAGS, UTF8_NAMES.to_bytes(2, "little"))
    data = patched(data, local + LOCAL_NAME, b"\xff")

    with (
        pytest.raises(UnicodeDecodeError, match="0xff"),
        ZipFile(io.BytesIO(data)) as archive,
    ):
        archive.read("x.json")

    refused(tmp_path, data, "x.json", f"{MEMBER}: a member name outside its encoding")


def test_a_version_the_library_does_not_read_is_refused_at_open(tmp_path: Path) -> None:
    """A directory entry needing a zip version past the library's is its NotImplementedError at open, whose words carry the version: through the boundary it is the location and the kind."""

    data = archive_of([("x", b"A", ZIP_STORED)])
    data = in_central_entry(data, "x", "version", (99).to_bytes(2, "little"))

    with pytest.raises(NotImplementedError, match=r"9\.9"):
        ZipFile(io.BytesIO(data))

    refused_at_open(tmp_path, data, "a form the library does not read")


def test_an_archive_refusal_crosses_a_process_boundary_whole() -> None:
    """A MalformedArchiveError pickled and loaded back, as a worker pool carries it to the parent, keeps its line and its kind: the parent sees the archive's refusal, not a failed reconstruction."""

    error = zip_members.MalformedArchiveError("example.zip", "malformed zip")
    loaded = pickle.loads(pickle.dumps(error))

    assert (str(loaded), loaded.kind) == (str(error), error.kind)


def test_the_default_cap_admits_the_source_s_largest_member() -> None:
    """The source sheet records the dataset's largest member at 159,192,700 bytes: the default cap stands above it, so a real member is never refused by the default."""

    assert zip_members.MEMBER_CAP > LARGEST_MEMBER


def test_a_member_cut_short_by_the_file_is_refused_by_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file that yields nothing from inside the member's compressed bytes on is the library's EOFError, said by position and kind."""

    data = archive_of([(PLANTED, LONG, ZIP_DEFLATED)])
    start = data_start(data, PLANTED)
    end = start + info_of(data, PLANTED).compress_size
    monkeypatch.setattr(
        Boundary, "opened", lambda _boundary, _location: Short(data, start + 8, end)
    )

    with (
        zip_members.opened_archive(
            reading(PINNED, HUB_LOCATION), HUB_LOCATION
        ) as archive,
        pytest.raises(
            RowShapeError, match=f"^{re.escape(MEMBER)}: corrupt stream$"
        ) as error,
    ):
        zip_members.member_bytes(archive, PLANTED, WHERE, "example")

    assert PLANTED not in str(error.value)


@pytest.mark.parametrize(
    ("change", "line"),
    [(1, f"{MEMBER}: shorter than declared"), (-1, f"{MEMBER}: malformed zip member")],
    ids=["declared one more", "declared one less"],
)
def test_a_declared_size_other_than_the_bytes_is_refused_by_position(
    change: int, line: str, tmp_path: Path
) -> None:
    """A directory size one more than the bytes is a stream that ends short of its declaration; one less is a stream the library cuts at the declaration and then fails on its CRC: each by position and kind."""

    data = archive_of([(PLANTED, LONG, ZIP_DEFLATED)])
    size = (len(LONG) + change).to_bytes(4, "little")

    refused(tmp_path, in_central_entry(data, PLANTED, "size", size), PLANTED, line)


def test_an_encrypted_member_is_refused_by_position_never_by_the_library_s_words(
    tmp_path: Path,
) -> None:
    """The encryption bit set in the directory is the library's RuntimeError, whose words carry the name; through the boundary it is the position and the kind alone."""

    data = archive_of([(PLANTED, SMALL, ZIP_DEFLATED)])
    data = in_central_entry(data, PLANTED, "flags", ENCRYPTED.to_bytes(2, "little"))

    with (
        pytest.raises(RuntimeError, match=re.escape(PLANTED)),
        ZipFile(io.BytesIO(data)) as archive,
    ):
        archive.read(PLANTED)

    refused(tmp_path, data, PLANTED, f"{MEMBER}: encrypted")


def test_a_method_the_library_does_not_read_is_refused_by_position(
    tmp_path: Path,
) -> None:
    """A compression method the library declines is its NotImplementedError at the member read, said by position and kind."""

    data = archive_of([(PLANTED, SMALL, ZIP_STORED)])
    data = in_central_entry(
        data, PLANTED, "method", UNKNOWN_METHOD.to_bytes(2, "little")
    )

    refused(tmp_path, data, PLANTED, f"{MEMBER}: a form the library does not read")


def test_a_member_over_the_cap_is_refused_before_any_byte_of_it_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ten-mebibyte member under a one-mebibyte cap is refused by its declared size, by position and kind, and no read touches its bytes; under the default cap the same member reads whole."""

    data = two_members()
    start = data_start(data, BIG_NAME)
    files: list[Counting] = []

    def counting(boundary: Boundary, location: str) -> Counting:
        del boundary, location
        files.append(Counting(data))
        return files[-1]

    monkeypatch.setattr(Boundary, "opened", counting)

    with (
        zip_members.opened_archive(
            reading(PINNED, HUB_LOCATION), HUB_LOCATION
        ) as archive,
        pytest.raises(
            RowShapeError, match=r"^example: row 1: member 1: larger than the cap$"
        ),
    ):
        zip_members.member_bytes(archive, BIG_NAME, "row 1", "example", ONE_MEBIBYTE)

    [file] = files
    assert all(
        offset + length <= start or offset >= start + len(BIG)
        for offset, length in file.reads
    )

    with zip_members.opened_archive(
        reading(PINNED, HUB_LOCATION), HUB_LOCATION
    ) as archive:
        assert zip_members.member_bytes(archive, BIG_NAME, "row 1", "example") == BIG


@pytest.mark.parametrize(
    "where", ["the tail", "the member"], ids=["at open", "at the member read"]
)
def test_the_system_s_own_read_failure_keeps_its_errno_for_the_boundary(
    where: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OSError with an errno raised by the file itself, at the end record's read or inside the member's bytes, is the file's own failure and passes through as itself.

    Never a malformed archive and never a corrupt stream, so the boundary around the open words it
    by its errno.
    """

    data = archive_of([("u.json", LONG, ZIP_DEFLATED)])
    at = len(data) - 22 if where == "the tail" else data_start(data, "u.json")
    failure = OSError(errno.EIO, "example")
    monkeypatch.setattr(
        Boundary, "opened", lambda _boundary, _location: Breaking(data, at, failure)
    )

    with (
        pytest.raises(OSError, match="example") as error,
        zip_members.opened_archive(
            reading(PINNED, HUB_LOCATION), HUB_LOCATION
        ) as archive,
    ):
        zip_members.member_bytes(archive, "u.json", WHERE, "example")

    assert error.value is failure


def test_a_hub_failure_inside_the_read_keeps_its_own_kind_for_the_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transport failure of the hub while the member's bytes are read is not the member's: it passes through as itself, for the boundary around the open to say by its kind."""

    data = archive_of([("u.json", LONG, ZIP_DEFLATED)])
    monkeypatch.setattr(
        Boundary,
        "opened",
        lambda _boundary, _location: Breaking(data, data_start(data, "u.json")),
    )

    with (
        pytest.raises(httpx2.ReadError),
        zip_members.opened_archive(
            reading(PINNED, HUB_LOCATION), HUB_LOCATION
        ) as archive,
    ):
        zip_members.member_bytes(archive, "u.json", WHERE, "example")


def test_a_reset_at_the_tail_read_is_the_hub_s_refusal_never_the_reader_s_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over the scripted hub, 503, then the probe served, then a reset at every read of the archive's tail.

    The library's failure to read the end record carries the hub's own refusal behind it, which
    the reader re-raises for the boundary to word with the attempt count, never as no zip.
    """

    ScriptedClient.data = two_members()
    ScriptedClient.answered = 0
    ScriptedClient.resets = 0
    monkeypatch.setattr(hub, "hub_client", ScriptedClient)
    hub.configure_hub(NO_WAIT)
    try:
        with (
            pytest.raises(RefusedError) as error,
            zip_members.opened_archive(reading(PINNED, HUB_LOCATION), HUB_LOCATION),
        ):
            raise AssertionError("the archive opened")
    finally:
        hub.configure_hub(Retry())

    assert ScriptedClient.resets == NO_WAIT.retries + 1
    assert "attempt" in str(error.value)
    assert "zip" not in str(error.value)


def test_an_internal_error_propagates_through_both_boundaries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A KeyError raised inside the library's member stream or its directory read is no malformed member and no malformed archive: each boundary translates the library's named classes alone."""

    path = path_of(tmp_path, two_members())

    def failing(*arguments: object, **named: object) -> object:
        del arguments, named
        raise KeyError("example")

    with zip_members.opened_archive(reading(PINNED, str(path)), str(path)) as archive:
        monkeypatch.setattr(zipfile.ZipFile, "open", failing)
        with pytest.raises(KeyError):
            zip_members.member_bytes(archive, SMALL_NAME, WHERE, "example")

    monkeypatch.setattr(zipfile, "ZipFile", failing)
    with (
        pytest.raises(KeyError),
        zip_members.opened_archive(reading(PINNED, str(path)), str(path)),
    ):
        raise AssertionError("the archive opened")


def test_every_refusal_kind_is_a_fixed_line_free_of_the_name() -> None:
    """The kinds the reader can say are fixed words: none holds a format field, a path separator or a quote, so no stored value can enter a refusal through them."""

    kinds = [
        zip_members.MALFORMED_ARCHIVE,
        zip_members.ZIP64_OUTSIDE,
        zip_members.NAME_ENCODING,
        zip_members.MALFORMED_MEMBER,
        zip_members.CORRUPT_STREAM,
        zip_members.ENCRYPTED,
        zip_members.UNREAD_FORM,
        zip_members.LIBRARY_WARNING,
        zip_members.OVER_CAP,
        zip_members.SHORTER,
    ]

    assert all(re.fullmatch(r"[a-z0-9 ]+", kind) for kind in kinds)
    assert struct.calcsize("<I") == 4
    assert zlib.crc32(b"") == 0

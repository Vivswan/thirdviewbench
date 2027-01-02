"""The .tar.zst reader over archives tarfile itself wrote, each case a byte patch on one of them: the kept members in order with their bytes as the library reads them, and every refusal by the position the survey is at and the kind alone.

What would drift silently: a stream cut short once passed as a shorter archive with no error, a
header the library cannot read once reached the line with its text, which carries member names
and record values, and the library's silent streaming end once lost every member after a header
it could not read; the end check and the size record check are pinned on each shape they cover,
and the library's own readings are pinned as the readings they are, so a change in it shows.
"""

import io
import random
import re
import tarfile
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar, Self

import httpx2
import pyarrow as pa
import pytest
from helpers.survey import PINNED

from thirdviewbench.data.audit.call.retry import Retry
from thirdviewbench.data.survey.sources.formats import hub, tar_zstd
from thirdviewbench.data.survey.sources.records import RowShapeError
from thirdviewbench.testing import reading

# A sentence planted as an archive's bytes: no refusal below carries it.
PLANTED = b"a sentence the file planted"

# A value planted in a header's record where a number belongs, shaped as a stored path: the library's own message carries it, no refusal below does.
PLANTED_VALUE = "/opt/example/planted"

# tar's block, the two zero blocks that end an archive, and the size and checksum fields of a header.
BLOCK = 512
END = bytes(2 * BLOCK)
SIZE_FIELD = slice(124, 136)
CHECKSUM_FIELD = slice(148, 156)

# The members of the hand-written archive, in order: two kept under the .json rule, one not, and a folder entry of its own before the last.
MEMBERS = (
    ("r0/a.json", b'{"a": 1}'),
    ("r0/b.txt", b"b"),
    ("r1/c.json", b'{"c": 3}' * 50),
)

# Two plain members, each one header block and one data block, so a patch at a known offset lands in a known field.
TWO = (("r0/a.json", b"a" * 10), ("r1/c.json", b"c" * 20))

# The first plain member alone, header and data blocks, which another member is appended to.
FIRST = 1024

# A name past the hundred characters a plain header holds, so a PAX archive writes a path record and a GNU archive a long-name header.
LONG_NAME = "r2/" + "n" * 150 + ".json"

# The position a survey sets for the block a case runs in, as an adapter's plan or worker names one.
WHERE = "archive 2"

# The policy the hub cases run under: two retries, no wait.
NO_WAIT = Retry(retries=2, backoff=0.0, cap=0.0)

# A hub location of the archive, at a commit as every registry location is.
HUB_ARCHIVE = "hf://datasets/example-org/example-set@0123456789abcdef0123456789abcdef01234567/runs.tar.zst"

# The members of the hub case's archive: bytes no codec shrinks, so the archive is many answer pieces long.
NOISE = random.Random(7).randbytes
HUB_MEMBERS = (
    ("r0/a.json", NOISE(200_000)),
    ("r0/b.txt", b"b"),
    ("r1/c.json", NOISE(150_000)),
)

# The pieces a hub answer comes in, several per archive, so a failure after the first piece is partway through a body.
PIECE = 4096

# The PAX 1.0 sparse marker, under which the map sits in the member's data.
PAX_10 = {"GNU.sparse.major": "1", "GNU.sparse.minor": "0"}

# A GNU 0.0 sparse map with an offset the library cannot parse: a failure it meets after reading the member's own header.
SPARSE_OFFSET = {"GNU.sparse.size": "10", "GNU.sparse.offset": PLANTED_VALUE}

# The one shape the two checks leave to the library: a layered extended header replaces the record dict of a last member whose content is NUL alone.
RESIDUAL = (
    "a layered header over a last member of one NUL byte with a size the library zeroes"
)


def json_named(name: str) -> bool:
    """The rule the cases keep members by: a .json name."""

    return name.endswith(".json")


def tarred(members: tuple[tuple[str, bytes], ...] = MEMBERS) -> bytes:
    """The members as one tar, a folder entry for r1 before its file."""

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in members:
            if name.startswith("r1/"):
                folder = tarfile.TarInfo("r1")
                folder.type = tarfile.DIRTYPE
                archive.addfile(folder)

            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))

    return buffer.getvalue()


def stripped(tar: bytes) -> bytes:
    """A tar as tarfile wrote it with its end-of-archive blocks and padding cut, every trailing all-NUL block, so pieces lay end to end by hand; a piece whose data ends on a NUL-only block takes the sized helpers instead."""

    end = len(tar)
    while end >= BLOCK and tar[end - BLOCK : end].count(0) == BLOCK:
        end -= BLOCK

    return tar[:end]


def member(
    name: str,
    data: bytes,
    form: int = tarfile.USTAR_FORMAT,
    kind: bytes = tarfile.REGTYPE,
    records: dict[str, str] | None = None,
    linkname: str = "",
) -> bytes:
    """One member's blocks as tarfile writes them in the format: its records as a PAX header, a long name as a GNU header, a folder, link, FIFO or file by its kind, no end blocks."""

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=form) as archive:
        info = tarfile.TarInfo(name)
        info.type = kind
        info.size = len(data)
        info.linkname = linkname
        if records:
            info.pax_headers = dict(records)
        archive.addfile(info, io.BytesIO(data) if data else None)

    return stripped(buffer.getvalue())


def pax_member(name: str, data: bytes, records: dict[str, str]) -> bytes:
    """One member's blocks as a PAX tar writes them, its extended header and record block, its header and its data, no end blocks, sized rather than stripped so NUL data survives."""

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        info.pax_headers = dict(records)
        archive.addfile(info, io.BytesIO(data))

    return buffer.getvalue()[: 3 * BLOCK + -(-len(data) // BLOCK) * BLOCK]


def extended_header(records: dict[str, str]) -> bytes:
    """One extended header alone, its two blocks, as tarfile writes it for the member that follows: laid before another member's own extended header, it is a second header over the same member."""

    return pax_member("r1/b.json", b"", records)[: 2 * BLOCK]


def layered(headers: list[dict[str, str]], data: bytes) -> bytes:
    """Three members, the middle one under one extended header per dict in `headers`, the first dict outermost and the last the member's own, over `data`."""

    middle = pax_member("r1/b.json", data, headers[-1])
    outer = b"".join(extended_header(records) for records in headers[:-1])

    return (
        tarred((("r0/a.json", b"a"),))[:FIRST]
        + outer
        + middle
        + tarred((("r2/c.json", b"c"),))
    )


def global_tarred(records: dict[str, str]) -> bytes:
    """Three plain members under one global extended header carrying the records."""

    buffer = io.BytesIO()
    with tarfile.open(
        fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT, pax_headers=dict(records)
    ) as archive:
        for name, body in (
            ("r0/a.json", b"a"),
            ("r1/b.json", b"\x00"),
            ("r2/c.json", b"c"),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))

    return buffer.getvalue()


def header_alone(name: str, kind: bytes, size: int = 0) -> bytes:
    """One header block by itself, of the kind and size given, as tarfile's own field writer makes it."""

    info = tarfile.TarInfo(name)
    info.type = kind
    info.size = size

    return info.tobuf(tarfile.GNU_FORMAT, tarfile.ENCODING, "surrogateescape")


def with_checksum(header: bytes) -> bytes:
    """The header block with its checksum field made good for its bytes, as a writer leaves it."""

    patched = bytearray(header)
    patched[CHECKSUM_FIELD] = b"%06o\0 " % tarfile.calc_chksums(bytes(patched))[0]

    return bytes(patched)


def sized(tar: bytes, size: int, checksum_fixed: bool) -> bytes:
    """The tar with its first header's size field rewritten to `size`, the checksum made good or left as the writer left it, stale."""

    header = bytearray(tar[:BLOCK])
    header[SIZE_FIELD] = b"%011o\0" % size
    first = with_checksum(bytes(header)) if checksum_fixed else bytes(header)

    return first + tar[BLOCK:]


def checksum_broken(tar: bytes, at: int) -> bytes:
    """The tar with one byte of the checksum field of the header at offset `at` flipped."""

    patched = bytearray(tar)
    patched[at + CHECKSUM_FIELD.start] ^= 0x01

    return bytes(patched)


def gnu_incremental(name: str, data: bytes) -> bytes:
    """One member's blocks under a GNU header carrying the access and change times an incremental archive writes, octal digits where a USTAR header keeps its prefix, the checksum made good."""

    header = bytearray(header_alone(name, tarfile.REGTYPE, size=len(data)))
    header[345:357] = b"00000000001\0"
    header[357:369] = b"00000000001\0"

    return with_checksum(bytes(header)) + data + bytes(-len(data) % BLOCK)


def v7_long(name: str, data: bytes, form: int) -> bytes:
    """One member of the old regular type, the NUL typeflag, under a name past a hundred characters, in the GNU or the PAX form."""

    info = tarfile.TarInfo(name)
    info.type = tarfile.AREGTYPE
    info.size = len(data)

    return (
        info.tobuf(form, tarfile.ENCODING, "surrogateescape")
        + data
        + bytes(-len(data) % BLOCK)
    )


def long_name_headers(count: int) -> bytes:
    """`count` GNU long-name headers run together, each carrying the long name and no member after it, as no writer leaves them: the library reads each by recursing into the next."""

    name = LONG_NAME.encode("utf-8") + b"\0"
    one = (
        header_alone("././@LongLink", tarfile.GNUTYPE_LONGNAME, size=len(name))
        + name
        + bytes(-len(name) % BLOCK)
    )

    return one * count


def zstd(data: bytes) -> bytes:
    """The bytes as one zstd frame through pyarrow's codec, as the staging helper writes an archive."""

    sink = pa.BufferOutputStream()
    with pa.CompressedOutputStream(sink, "zstd") as compressed:
        compressed.write(data)

    return sink.getvalue().to_pybytes()


def cut_inside_last_member(tar: bytes) -> bytes:
    """The tar cut a hundred bytes into its last member's data, as a tar truncated before it was compressed."""

    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        last = archive.getmembers()[-1]

    return tar[: last.offset_data + 100]


def written(folder: Path, data: bytes) -> str:
    """The bytes as the archive under the folder, made as needed, by its location."""

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "runs.tar.zst"
    path.write_bytes(data)

    return str(path)


def agreeing(location: str) -> list[tuple[str, bytes]]:
    """The kept members as the reading walk hands them, the counting walk agreeing on their number: every archive a case reads goes through both walks."""

    members = list(tar_zstd.members_of(reading(PINNED, location), location, json_named))
    assert tar_zstd.member_count(
        reading(PINNED, location), location, json_named
    ) == len(members)

    return members


def names_in(location: str) -> list[str]:
    """The kept members' names in order, the count agreeing with them."""

    return [name for name, _ in agreeing(location)]


def refusing(location: str, kind: str, error: type[Exception] = RowShapeError) -> None:
    """Both walks refuse the archive with the one line `kind`: every archive a case refuses goes through both walks."""

    for read in (
        lambda: list(
            tar_zstd.members_of(reading(PINNED, location), location, json_named)
        ),
        lambda: tar_zstd.member_count(reading(PINNED, location), location, json_named),
    ):
        with pytest.raises(error, match=f"^{re.escape(kind)}$"):
            read()


def library_said(frame: bytes) -> str:
    """What tarfile itself says over the inflated frame in its streaming mode, the positive control for the leak class: the text the boundary never passes on."""

    stream = pa.CompressedInputStream(
        pa.PythonFile(io.BytesIO(frame), mode="r"), "zstd"
    )
    try:
        with tarfile.open(fileobj=stream, mode="r|", stream=True) as archive:
            for found in archive:
                if found.isfile():
                    file = archive.extractfile(found)
                    if file is not None:
                        file.read()
    except Exception as error:  # noqa: BLE001
        return str(error)

    return ""


class StandInResponse:
    """What the stand-in client answers a range request: part of the file with its Content-Range, the body in pieces, cut by a transport failure after the first piece while one is owed."""

    failures_left: ClassVar[int] = 0
    served: ClassVar[int] = 0

    def __init__(self, start: int, end: int, total: int, body: bytes) -> None:
        self.status_code = 206
        self.headers = {"Content-Range": f"bytes {start}-{end - 1}/{total}"}
        self.body = body

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: object) -> None:
        return None

    def raise_for_status(self) -> None:
        """Always a success."""

    def iter_bytes(self) -> Iterator[bytes]:
        """The body in pieces, a transport failure after the first while one is owed."""

        failing = type(self).failures_left > 0
        if failing:
            type(self).failures_left -= 1

        for start in range(0, len(self.body), PIECE):
            piece = self.body[start : start + PIECE]
            type(self).served += len(piece)
            yield piece
            if failing:
                raise httpx2.ReadError("cut")


class StandInClient:
    """A stand-in for the process's HTTP client: the archive served by range, each request's bounds kept."""

    data: ClassVar[bytes] = b""
    requests: ClassVar[list[tuple[int, int]]] = []

    def stream(self, method: str, url: str, headers: dict[str, str]) -> StandInResponse:
        """The part of the archive the Range header asks for."""

        del method, url
        first, last = headers["Range"].removeprefix("bytes=").split("-")
        start, end = int(first), min(int(last) + 1, len(type(self).data))
        type(self).requests.append((start, end))

        return StandInResponse(
            start, end, len(type(self).data), type(self).data[start:end]
        )


@pytest.fixture
def stand_in_hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[StandInClient]]:
    """The hub's client replaced by the stand-in over the hub case's archive, the no-wait policy set and unset again."""

    StandInClient.data = zstd(tarred(HUB_MEMBERS))
    StandInClient.requests = []
    StandInResponse.failures_left = 0
    StandInResponse.served = 0
    monkeypatch.setattr(hub, "hub_client", StandInClient)
    hub.configure_hub(NO_WAIT)
    yield StandInClient
    hub.configure_hub(Retry())


def test_the_kept_members_come_out_in_order_with_their_bytes_and_nothing_is_charged_on_disk(
    tmp_path: Path,
) -> None:
    """The .json members in archive order, each with its bytes, the .txt and the folder entry passed over; the count agrees, and a file on disk charges no hub byte."""

    location = written(tmp_path, zstd(tarred()))
    before = hub.hub_cost().fetched

    members = agreeing(location)

    assert members == [MEMBERS[0], MEMBERS[2]]
    assert hub.hub_cost().fetched == before


def test_a_regular_member_outside_the_kept_names_is_counted_into_the_listing_s_tally(
    tmp_path: Path,
) -> None:
    """The .txt member the rule leaves out is in no caller's count, so without this the funnel never saw it.

    The counting walk counts it under the reader's kind into the listing in progress, the folder
    entry never, and the reading walk counts nothing, so a listing that runs both counts the member
    once.
    """

    location = written(tmp_path, zstd(tarred()))

    boundary = reading(PINNED, location)
    count = tar_zstd.member_count(boundary, location, json_named)
    members = list(tar_zstd.members_of(boundary, location, json_named))

    assert (count, len(members), boundary.tally) == (2, 2, {tar_zstd.UNKEPT: 1})


def test_pax_and_gnu_names_sparse_and_global_headers_read_as_the_library_reads_them(
    tmp_path: Path,
) -> None:
    """A PAX path record and header, a GNU long name, a sparse member, a global header, a USTAR prefix, an old regular type under a long name, a member past a megabyte, every header kind at once, the end marker alone: each read as the library reads it."""

    split = "a" * 60 + "/" + "b" * 60 + ".json"
    big = NOISE(3 << 19)
    archives = {
        "pax_name": (
            member(LONG_NAME, b"p", tarfile.PAX_FORMAT) + END,
            [(LONG_NAME, b"p")],
        ),
        "pax_records": (
            member("r1/b.json", b"b", tarfile.PAX_FORMAT, records={"mtime": "1.5"})
            + END,
            [("r1/b.json", b"b")],
        ),
        "gnu_name": (
            member(LONG_NAME, b"g", tarfile.GNU_FORMAT) + END,
            [(LONG_NAME, b"g")],
        ),
        "sparse": (
            member(
                "r1/c.json",
                b"c" * 10,
                tarfile.PAX_FORMAT,
                records={"GNU.sparse.map": "0,10"},
            )
            + END,
            [("r1/c.json", b"c" * 10)],
        ),
        "global": (
            global_tarred({"comment": "example"}),
            [("r0/a.json", b"a"), ("r1/b.json", b"\x00"), ("r2/c.json", b"c")],
        ),
        "prefix": (member(split, b"s") + END, [(split, b"s")]),
        "v7_gnu": (
            v7_long("a" * 99 + "/bbb.json", b"x", tarfile.GNU_FORMAT) + END,
            [("a" * 99 + "/bbb.json", b"x")],
        ),
        "v7_pax": (
            v7_long("a" * 99 + "/bbb.json", b"x", tarfile.PAX_FORMAT) + END,
            [("a" * 99 + "/bbb.json", b"x")],
        ),
        "big": (
            member("r0/a.json", big) + member("r1/b.json", b"b") + END,
            [("r0/a.json", big), ("r1/b.json", b"b")],
        ),
        "marker_alone": (END, []),
    }

    for label, (tar, expected) in archives.items():
        assert agreeing(written(tmp_path / label, zstd(tar))) == expected, label

    sweep = written(
        tmp_path / "sweep",
        zstd(
            member("r0/a.json", b"a")
            + member("r1/b.json", b"b", tarfile.PAX_FORMAT, records={"mtime": "1.5"})
            + member("r1", b"", kind=tarfile.DIRTYPE)
            + member("r1/l", b"", kind=tarfile.SYMTYPE, linkname="r0/a.json")
            + member(LONG_NAME, b"c", tarfile.GNU_FORMAT)
            + member("r2/f", b"", kind=tarfile.FIFOTYPE)
            + member("r2/h", b"", kind=tarfile.LNKTYPE, linkname="r0/a.json")
            + member("r3/d.json", b"d")
            + END
        ),
    )
    assert names_in(sweep) == ["r0/a.json", "r1/b.json", LONG_NAME, "r3/d.json"]


def test_the_library_s_numbers_and_the_recorded_residual_are_its_own_readings(
    tmp_path: Path,
) -> None:
    """The library's readings pinned as readings: a size one more or less under a good checksum, an incremental header's time in the name, a folder's size ignored, PAX numbers and times it cannot parse, and the layered header over a last NUL member."""

    readings = {
        "folder_size": (
            tarred(TWO)[:FIRST]
            + header_alone("r1", tarfile.DIRTYPE, size=BLOCK)
            + member("r2/c.json", b"c")
            + END,
            [TWO[0], ("r2/c.json", b"c")],
        ),
        "numbers_and_times": (
            pax_member(
                "r0/a.json",
                b"a",
                dict.fromkeys(("uid", "gid", "mtime", "atime", "ctime"), PLANTED_VALUE),
            )
            + member("r1/b.json", b"b")
            + END,
            [("r0/a.json", b"a"), ("r1/b.json", b"b")],
        ),
        "one_more": (
            sized(tarred(TWO), 11, checksum_fixed=True),
            [("r0/a.json", b"a" * 10 + b"\0"), TWO[1]],
        ),
        "one_less": (
            sized(tarred(TWO), 9, checksum_fixed=True),
            [("r0/a.json", b"a" * 9), TWO[1]],
        ),
        "incremental": (
            gnu_incremental("a.json", b"a") + member("r2/c.json", b"c") + END,
            [("00000000001/a.json", b"a"), ("r2/c.json", b"c")],
        ),
        RESIDUAL: (
            tarred(TWO)[:FIRST]
            + extended_header({"linkpath": "r1/link"})
            + pax_member("r1/b.json", b"\x00", {"size": PLANTED_VALUE})
            + END,
            [TWO[0], ("r1/b.json", b"")],
        ),
    }

    for label, (tar, expected) in readings.items():
        assert (
            agreeing(written(tmp_path / label.replace(" ", "-"), zstd(tar))) == expected
        ), label


@pytest.mark.parametrize(
    ("data", "kind"),
    [
        (zstd(tarred())[: len(zstd(tarred())) // 2], tar_zstd.CUT_ZSTD),
        (zstd(tarred())[:-1], tar_zstd.CUT_ZSTD),
        (PLANTED, tar_zstd.CUT_ZSTD),
        (b"", tar_zstd.CUT_TAR),
        (zstd(cut_inside_last_member(tarred())), tar_zstd.CUT_TAR),
        (zstd(PLANTED), tar_zstd.CUT_TAR),
        (zstd(checksum_broken(tarred(TWO), 0)), tar_zstd.CUT_TAR),
        (zstd(sized(tarred(TWO), 11, checksum_fixed=False)), tar_zstd.CUT_TAR),
        (zstd(sized(tarred(TWO), 9, checksum_fixed=False)), tar_zstd.CUT_TAR),
        (
            zstd(tarred(TWO)[:FIRST] + extended_header({"linkpath": "r1/link"})),
            tar_zstd.CUT_TAR,
        ),
        (zstd(layered([{"size": "1"}, {"size": "1"}], b"\x00")), tar_zstd.CUT_TAR),
        (
            zstd(layered([{"size": "513"}, {"linkpath": "r1/link"}], b"\x00" * 513)),
            tar_zstd.CUT_TAR,
        ),
        (zstd(tarred(TWO)[:FIRST]), f"member 1: {tar_zstd.ENDS_INSIDE}"),
        (zstd(tarred(TWO)[:FIRST] + bytes(BLOCK)), f"member 1: {tar_zstd.ENDS_INSIDE}"),
        (zstd(tarred(TWO)[:FIRST] + bytes(513)), f"member 1: {tar_zstd.ENDS_INSIDE}"),
        (zstd(tarred(TWO)[:1150]), f"member 1: {tar_zstd.ENDS_INSIDE}"),
        (
            zstd(tarred(TWO)[:FIRST] + bytes(BLOCK) + tarred(TWO)[FIRST:]),
            f"member 1: {tar_zstd.ENDS_INSIDE}",
        ),
        (
            zstd(checksum_broken(tarred(TWO), FIRST)),
            f"member 1: {tar_zstd.ENDS_INSIDE}",
        ),
        (
            zstd(
                tarred(TWO)[:FIRST]
                + header_alone("r1/b.json", tarfile.REGTYPE, size=-512)
                + member("r2/c.json", b"c")
                + END
            ),
            f"member 1: {tar_zstd.ENDS_INSIDE}",
        ),
        (
            zstd(
                tarred(TWO)[:FIRST]
                + header_alone("r1", tarfile.DIRTYPE, size=BLOCK)
                + b"x" * BLOCK
                + member("r2/c.json", b"c")
                + END
            ),
            f"member 2: {tar_zstd.ENDS_INSIDE}",
        ),
        (
            zstd(layered([{"linkpath": "r1/link"}, {"size": PLANTED_VALUE}], b"\x00")),
            f"member 2: {tar_zstd.ENDS_INSIDE}",
        ),
        (
            zstd(
                pax_member("r0/a.json", b"a", {"size": PLANTED_VALUE})
                + member("r1/b.json", b"b")
                + END
            ),
            f"member 1: {tar_zstd.MALFORMED_HEADER}",
        ),
        (
            zstd(layered([{"size": PLANTED_VALUE}], b"\x00")),
            f"member 2: {tar_zstd.MALFORMED_HEADER}",
        ),
        (
            zstd(
                tarred(TWO)[:FIRST]
                + pax_member("r1/b.json", b"\x00", {"size": PLANTED_VALUE})
                + END
            ),
            f"member 2: {tar_zstd.MALFORMED_HEADER}",
        ),
        (
            zstd(global_tarred({"size": PLANTED_VALUE})),
            f"member 1: {tar_zstd.MALFORMED_HEADER}",
        ),
        (
            zstd(
                member(
                    "r1/c.json",
                    b"c" * 10,
                    tarfile.PAX_FORMAT,
                    records={"GNU.sparse.map": f"2,{PLANTED_VALUE}"},
                )
                + END
            ),
            f"member 1: {tar_zstd.MALFORMED_HEADER}",
        ),
        (
            zstd(
                tarred(TWO)[:FIRST]
                + member(
                    "r1/c.json",
                    b"c" * 10,
                    tarfile.PAX_FORMAT,
                    records={"GNU.sparse.size": PLANTED_VALUE},
                )
                + END
            ),
            f"member 2: {tar_zstd.MALFORMED_HEADER}",
        ),
        (
            zstd(
                tarred(TWO)[:FIRST]
                + member("r1/c.json", b"1\n5\n", tarfile.PAX_FORMAT, records=PAX_10)
                + END
            ),
            f"member 2: {tar_zstd.MALFORMED_HEADER}",
        ),
        (
            zstd(
                header_alone("r0/a.json", tarfile.REGTYPE, size=tar_zstd.MEMBER_CAP + 1)
                + END
            ),
            f"member 1: {tar_zstd.PAST_CAP}",
        ),
        (
            zstd(
                tarred(TWO)[:FIRST]
                + header_alone("r1/b.json", tarfile.REGTYPE, size=2**63)
                + NOISE(300_000)
            )[:-1],
            f"member 2: {tar_zstd.PAST_CAP}",
        ),
        (
            zstd(
                pax_member("r0/a.json", b"hello", {"size": "-5"})
                + member("r1/b.json", b"b")
                + END
            ),
            f"member 1: {tar_zstd.MALFORMED_HEADER}",
        ),
        (
            zstd(
                tarred(TWO)[:FIRST]
                + pax_member("r1/b.json", b"hello", {"size": "-5"})
                + member("r2/c.json", b"c")
                + END
            ),
            f"member 2: {tar_zstd.MALFORMED_HEADER}",
        ),
        (
            zstd(
                tarred(TWO)[:FIRST]
                + pax_member("r1/b.json", b"hello", {"size": "-5"})
                + END
            ),
            f"member 2: {tar_zstd.MALFORMED_HEADER}",
        ),
        (
            zstd(
                member(
                    "r0/a.json", b"a" * 10, tarfile.PAX_FORMAT, records=SPARSE_OFFSET
                )
                + member("r1/b.json", b"b")
                + END
            ),
            f"member 1: {tar_zstd.MALFORMED_HEADER}",
        ),
        (
            zstd(
                tarred(TWO)[:FIRST]
                + member(
                    "r1/c.json", b"c" * 10, tarfile.PAX_FORMAT, records=SPARSE_OFFSET
                )
                + END
            ),
            f"member 2: {tar_zstd.MALFORMED_HEADER}",
        ),
        (zstd(bytes(BLOCK)), tar_zstd.CUT_TAR),
        (zstd(long_name_headers(512) + tarred(TWO)), tar_zstd.CUT_TAR),
    ],
    ids=[
        "a frame cut in half",
        "a frame short of its last byte",
        "bytes that are no frame",
        "an empty file",
        "a whole frame of a tar cut inside a member",
        "a whole frame of no tar",
        "a bad checksum on the first header",
        "a size one more on the first header, the checksum stale",
        "a size one less on the first header, the checksum stale",
        "an extended header with no member after it",
        "a size record in each of two layered extended headers over one member",
        "a valid outer size over an inner extended header, which the library cannot read",
        "a tar with no end-of-archive blocks after a complete member",
        "one zero block alone at the end",
        "a zero block followed by a partial zero block",
        "a second header cut short",
        "a lone zero block before a second member",
        "a bad checksum on a later header",
        "a negative size on a regular member",
        "a folder header declaring a block of data, with the block",
        "a malformed PAX size under an outer linkpath header, a member after it",
        "a malformed PAX size on the first member",
        "a malformed PAX size on a middle member",
        "a malformed PAX size on a last member of one NUL byte",
        "a malformed PAX size in a global header",
        "a malformed GNU sparse map on the first member",
        "a malformed GNU sparse size on the second member",
        "a PAX 1.0 sparse member with a map the library cannot read",
        "a kept member declaring one byte past the cap, no byte of its data read",
        "a size of two to the sixty-third over a truncated frame, refused before the read",
        "a negative PAX size on the first member, a member after it",
        "a negative PAX size on a middle member",
        "a negative PAX size on the last member",
        "a GNU sparse offset record the library cannot parse on the first member",
        "a GNU sparse offset record the library cannot parse on the last member",
        "one zero block alone, no member before it",
        "512 long-name headers run together before a member",
    ],
)
def test_an_archive_outside_its_shape_is_refused_by_the_survey_s_position_with_the_kind_alone(
    data: bytes, kind: str, tmp_path: Path
) -> None:
    """Each is one RowShapeError line from both walks alike: the kind alone outside a survey, the position with the kind inside one, never the planted sentence or value, the library's message or the path.

    The codec's errors are the frame cut; the library's ReadError, StreamError and other TarErrors
    the tar cut; its header and record errors a malformed header at the member's position; a size
    record the library would zero a malformed header at its member, on a first, a middle, a last
    and a global header; an end the library reads silently, a missing or partial marker, a later
    header cut or garbage, a negative size, a folder with data, or the tail a zeroed size leaves,
    the archive ending inside its members at the last member read; and a kept member past the cap
    is refused before a byte of it is read.
    """

    location = written(tmp_path, data)

    refusing(location, kind)
    for read in (
        lambda: list(
            tar_zstd.members_of(reading(PINNED, location), location, json_named)
        ),
        lambda: tar_zstd.member_count(reading(PINNED, location), location, json_named),
    ):
        with pytest.raises(RowShapeError) as refused:
            read()

        said = str(refused.value)
        assert PLANTED.decode() not in said
        assert PLANTED_VALUE not in said
        assert location not in said
        assert "r0/a.json" not in said

    boundary = reading(PINNED, location)
    with (
        boundary.positioned(WHERE),
        pytest.raises(RowShapeError, match=f"^{re.escape(f'{WHERE}: {kind}')}$"),
    ):
        tar_zstd.member_count(boundary, location, json_named)


def test_an_extended_header_past_the_bound_is_refused_at_the_piece_past_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a cap of 64 KiB: a PAX header running past the cap, and a GNU long name declaring far more over a truncated frame, refuse at the piece past the bound; a header under the cap, an unkept member past it and a kept member of the cap read."""

    cap = 1 << 16
    monkeypatch.setattr(tar_zstd, "MEMBER_CAP", cap)
    comment = {"comment": "x" * (cap + 1)}

    refusing(
        written(
            tmp_path / "pax",
            zstd(member("r0/a.json", b"a", tarfile.PAX_FORMAT, records=comment) + END),
        ),
        f"member 1: {tar_zstd.PAST_CAP}",
    )
    refusing(
        written(
            tmp_path / "gnu",
            zstd(
                tarred(TWO)[:FIRST]
                + header_alone("././@LongLink", tarfile.GNUTYPE_LONGNAME, size=2**40)
                + NOISE(cap + 3 * tarfile.RECORDSIZE)
            )[:-1],
        ),
        f"member 2: {tar_zstd.PAST_CAP}",
    )

    under = {"comment": "x" * (cap // 2)}
    readings = {
        "under": (
            member("r0/a.json", b"a", tarfile.PAX_FORMAT, records=under)
            + member("r1/b.json", b"b")
            + END,
            [("r0/a.json", b"a"), ("r1/b.json", b"b")],
        ),
        "unkept_past": (
            member("r0/big.bin", b"b" * (cap + 4096)) + member("r1/c.json", b"c") + END,
            [("r1/c.json", b"c")],
        ),
        "kept_at": (member("r0/a.json", b"a" * cap) + END, [("r0/a.json", b"a" * cap)]),
    }
    for label, (tar, expected) in readings.items():
        assert agreeing(written(tmp_path / label, zstd(tar))) == expected, label


def test_the_library_s_own_message_carries_the_planted_value_and_the_boundary_s_line_does_not(
    tmp_path: Path,
) -> None:
    """The positive control for the leak class: over a GNU sparse record holding the planted value, tarfile's own ValueError quotes the value; the boundary says the member's position and the kind, and nothing of the value."""

    frame = zstd(
        member(
            "r1/c.json",
            b"c" * 10,
            tarfile.PAX_FORMAT,
            records={"GNU.sparse.map": f"2,{PLANTED_VALUE}"},
        )
        + END
    )
    location = written(tmp_path, frame)

    assert PLANTED_VALUE in library_said(frame)
    with pytest.raises(RowShapeError) as refused:
        list(tar_zstd.members_of(reading(PINNED, location), location, json_named))

    assert str(refused.value) == f"member 1: {tar_zstd.MALFORMED_HEADER}"


def test_a_file_the_disk_lacks_is_refused_by_the_boundary_with_the_kind_never_the_path(
    tmp_path: Path,
) -> None:
    """A missing archive is the boundary's refusal, a file-not-found error by the position the survey is at and the failure's kind, never the path."""

    location = str(tmp_path / "none.tar.zst")

    refusing(location, "missing", FileNotFoundError)
    with pytest.raises(FileNotFoundError) as refused:
        list(tar_zstd.members_of(reading(PINNED, location), location, json_named))

    assert location not in str(refused.value)


def test_a_hub_archive_is_read_in_read_ahead_ranges_with_every_byte_charged(
    stand_in_hub: type[StandInClient],
) -> None:
    """The members come out in order through the boundary's range file: one one-byte probe for the size, then one range per READ_AHEAD, so this archive is one request, and every byte the hub sent is charged."""

    before = hub.hub_cost()

    members = list(
        tar_zstd.members_of(reading(PINNED, HUB_ARCHIVE), HUB_ARCHIVE, json_named)
    )

    size = len(stand_in_hub.data)
    assert members == [HUB_MEMBERS[0], HUB_MEMBERS[2]]
    assert size < tar_zstd.READ_AHEAD
    assert stand_in_hub.requests == [(0, 1), (0, size)]
    assert (hub.hub_cost() - before).fetched == StandInResponse.served == size + 1
    assert tar_zstd.member_count(
        reading(PINNED, HUB_ARCHIVE), HUB_ARCHIVE, json_named
    ) == len(members)


def test_a_range_that_fails_mid_body_is_tried_again_behind_the_boundary(
    stand_in_hub: type[StandInClient],
) -> None:
    """A transport failure partway through a range answer is the boundary's to try again under the policy, under either walk: the members are right, one more request was made, the retry is counted, and the failed answer's bytes are charged too."""

    for walk in (
        lambda location, kept: tar_zstd.member_count(
            reading(PINNED, location), location, kept
        ),
        lambda location, kept: len(
            list(tar_zstd.members_of(reading(PINNED, location), location, kept))
        ),
    ):
        stand_in_hub.requests.clear()
        StandInResponse.failures_left = 1
        StandInResponse.served = 0
        before = hub.hub_cost()

        count = walk(HUB_ARCHIVE, json_named)

        cost = hub.hub_cost() - before
        assert count == 2
        assert len(stand_in_hub.requests) == 3
        assert (cost.retried, cost.fetched) == (1, StandInResponse.served)

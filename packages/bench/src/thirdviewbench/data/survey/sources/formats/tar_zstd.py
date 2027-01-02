"""A .tar.zst archive, on the hub or on disk, read once through the read boundary by the standard library's tarfile in its streaming mode: the members a caller keeps, by name, each with its bytes, in the order the stream yields them, never a seek back.

The archive opens through the boundary's opened, its seekable read of a file: a file on disk,
or on the hub a range-read file whose every request runs under the retry policy and which reads
from its copy under the cache when one is set, so the counting pass and the reading pass fetch it
once between them. The walk reads forward alone, in pieces of READ_AHEAD bytes, one range request
each; pyarrow's bundled zstd codec inflates them, since the standard library's own zstd module
arrives with Python 3.14 and the project runs on 3.13; tarfile walks the inflated bytes keeping no
member but the one in hand, so an archive of thousands of records is never held whole.

Every refusal is the house's RowShapeError, said by the position the survey is at and the kind,
never the library's text, which carries member names, offsets and record values. By class:
- the codec's own OSError: `malformed or cut zstd`;
- the ValueError tarfile raises from a PAX or GNU sparse record it cannot parse: `member N:
  malformed header`, N the header's member;
- its ReadError, the form its walk gives a first header it cannot read, a header it cannot follow
  after an extended one, and data cut short, its StreamError and every other TarError: `malformed
  or cut tar`; its other HeaderErrors never leave its walk, which converts or swallows them;
- anything else the walk raises: `malformed or cut tar`;
- a failure of the system or the hub: the boundary's to say, by that position and the failure's
  kind.

The cap, MEMBER_CAP, is held on a kept member's declared size before a byte of its data is read,
`member N: past the member cap`; an unkept member of any size is read past as the library reads
past it, and a regular one is counted by member_count into the listing in progress under UNKEPT.
The library holds a PAX or GNU long name header whole, to any declared size, and its walk reads
headers through private names, so no seam of its public surface holds that size; the stream
wrapper does: before each header the library reads, it may consume the previous member's declared
size in blocks plus MEMBER_CAP, and the piece past that bound is `member N: past the member cap`,
the rest unread.

Two checks stand beside the library, each with its case. The library's streaming end is silent: a
header it cannot read, a header cut short, or a lone zero block after the first member ends its
iteration without a word, and a PAX number it cannot parse reads as zero, so the members after such
a header would vanish with no problem on record, which the house never accepts. A header failure
it meets after reading the member's own header, a negative PAX size or a sparse record it cannot
parse, it swallows the same way with its offset moved past the member, which is then lost, the
first or the last one with no tail to show it: a None from its walk, or no first member from its
open, with the offset moved is `member N: malformed header`, N the member lost. At its end with
the offset still, the boundary reads the inflated stream on from where the library placed the next
header: the end-of-archive zero blocks, two at least, then zero padding to the stream's end, is a
whole archive; anything else is `member N: archive ends inside its members`, N the last member
read, or `malformed or cut tar` before any member. That catches a later header cut or garbage, a lone or partial zero block, a negative size,
and the misreads a PAX size read as zero leaves behind, since the misread member's bytes then read
as headers. One misread leaves no tail: a PAX size the library cannot parse on a last member whose
content is NUL alone reads as an empty member and its NUL block as the end marker; so every
member's PAX size record, as the library exposes the dict it applied, is held to a non-negative
integer the interpreter converts, `member N: malformed header` otherwise. Recorded, not guarded: a
layered extended header that replaces the member's record dict over such a last member, which no
fact of the source carries.

The rest is the library's reading, measured over the tests' hand-written archives and pinned there
as readings: a PAX path or long name applies as tarfile applies it; a PAX uid, gid or mtime it
cannot parse reads as zero and an atime or ctime is left unapplied, none of which moves a byte; a
folder header's size is ignored and the next header follows it; a sparse member comes out as
tarfile expands it; a size one more or one less under a checksum made good reads the member at
that size. Its limits, measured and recorded, none a fact of the source (members named
rN/run_<id>.json, short, under no layered or incremental header): a valid outer PAX size over an
inner extended header, a valid size header over a GNU long name and a global size over a zero-size
header end in its StreamError, the tar refused; a GNU incremental header's access time joins the
name as a USTAR prefix would. A frame written without a content checksum lets a flipped byte
through the codec, and tarfile, the end check or the member's parser catches it after, under the
kinds above.

Member names reach `kept` and the caller as the archive wrote them, `..` and absolute names
included and unvalidated: the caller never writes a member by its name, and no name reaches a line
of this module.
"""

import io
import tarfile
from collections.abc import Buffer, Callable, Generator, Iterator
from contextlib import ExitStack, contextmanager
from typing import IO

import pyarrow as pa

from thirdviewbench.contracts.refusal import CONVERSION_FAULTS, refuse
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats.hub import Opened
from thirdviewbench.data.survey.sources.records import RowShapeError

# The name pyarrow's codec table knows the format under: pyarrow's bundled codec, so no zstd package is added at Python 3.13.
CODEC = "zstd"

# The bytes one read of the opened file asks for: on the hub one range request each, so an archive of hundreds of megabytes is tens of requests, not thousands.
READ_AHEAD = 8 << 20

# The most a kept member may declare before a byte of its data is read: a run record is kilobytes, so a member past this is no record the reader holds whole.
MEMBER_CAP = 256 << 20

# tar's block, and the end-of-archive marker, two zero blocks at least.
BLOCK = tarfile.BLOCKSIZE
END_MARKER = 2 * BLOCK

# The most one read of the inflated stream asks for when the boundary reads a member's bytes to drop them or the tail after the members, so neither is held.
PIECE = 1 << 20

# How much of what the library read is kept behind it: the library buffers at most one of its own records past the header it stopped at, so the bytes from that header on are within this window.
TAIL_WINDOW = 4 * tarfile.RECORDSIZE

# The PAX record the library would read as zero and misplace the next header by.
SIZE_RECORD = "size"

# The reader's own kinds: the frame, the tar, a header the library cannot read, a member past the cap, or an archive that ends inside its members.
CUT_ZSTD = "malformed or cut zstd"
CUT_TAR = "malformed or cut tar"
MALFORMED_HEADER = "malformed header"
PAST_CAP = "past the member cap"
ENDS_INSIDE = "archive ends inside its members"

# The kind a regular member outside the kept names is excluded under, counted by the counting walk at listing.
UNKEPT = "a member outside the kept names, excluded"


class OverCapError(Exception):
    """The library consuming past the bound armed before a header: a PAX or GNU long name header it would hold whole past the cap."""


@contextmanager
def header_said(boundary: Boundary, position: int) -> Generator[None]:
    """The library's reading of the header after `position`, a failure said by its class as that member: the ValueError its PAX and GNU sparse record parsing raises, whose text carries the record's value, or the bound passed.

    Raises:
        RowShapeError: a record tarfile cannot parse, `member N: malformed header`; a header past the bound, `member N: past the member cap`.
    """

    try:
        yield
    except OverCapError:
        refuse(RowShapeError(boundary.worded(f"member {position + 1}: {PAST_CAP}")))
    except ValueError:
        refuse(
            RowShapeError(boundary.worded(f"member {position + 1}: {MALFORMED_HEADER}"))
        )


def blocks(size: int) -> int:
    """The bytes `size` takes in whole tar blocks."""

    return -(-size // BLOCK) * BLOCK


# One member: its name inside the archive and its bytes.
type Member = tuple[str, bytes]

# Whether a member is read, by its name inside the archive.
type Kept = Callable[[str], bool]

# What an entry point makes of a kept member: given its name and the archive standing at it, with the member's record in hand.
type Taken[T] = Callable[[str, tarfile.TarFile, tarfile.TarInfo], T]


class Flagged(io.RawIOBase):
    """A readable raw stream over the opened file that keeps the failure that file raised, so the codec's own errors, OSErrors too, can be told from the file's."""

    def __init__(self, file: Opened) -> None:
        """The stream over the opened file, no failure yet."""

        self.file = file
        self.failure: Exception | None = None

    def readable(self) -> bool:
        """Always: the stream is read only."""

        return True

    def readinto(self, buffer: Buffer) -> int:
        """Fill the buffer from the file, returning the bytes written, 0 at the end.

        Raises:
            Exception: whatever the file raised, kept under failure first.
        """

        view = memoryview(buffer)
        try:
            data = self.file.read(len(view))
        except Exception as error:
            self.failure = error
            raise

        view[: len(data)] = data

        return len(data)


class Recorded:
    """The inflated stream as the library reads it, with the count of bytes handed out and a window of the last ones kept, so the boundary can read on from where the library stopped."""

    def __init__(self, stream: IO[bytes]) -> None:
        """The stream with nothing handed out, no tail kept and no bound armed."""

        self.stream = stream
        self.handed = 0
        self.tail = b""
        self.limit: int | None = None

    @contextmanager
    def bounded(self, more: int) -> Generator[None]:
        """The most the library may consume from here, armed around one header read: the previous member's declared size in blocks plus the cap."""

        self.limit = self.handed + more
        try:
            yield
        finally:
            self.limit = None

    def read(self, size: int = -1) -> bytes:
        """The next bytes from the stream, counted and the window kept.

        Raises:
            OverCapError: the piece that takes the count past the bound armed.
        """

        data = self.stream.read(size)
        self.handed += len(data)
        self.tail = (self.tail + data)[-TAIL_WINDOW:]
        if self.limit is not None and self.handed > self.limit:
            raise OverCapError

        return data

    def since(self, offset: int) -> bytes:
        """The bytes handed out from `offset` on, out of the window.

        Raises:
            ValueError: the offset is before the window.
        """

        start = self.handed - len(self.tail)
        if offset < start:
            raise ValueError("before the window")

        return self.tail[offset - start :]


def whole_size_record(member: tarfile.TarInfo) -> bool:
    """Whether the member's PAX size record, if any, is a non-negative integer the interpreter converts: the library reads any other as zero, and on a last member of NUL-only content the misread leaves no tail for the end check."""

    value = member.pax_headers.get(SIZE_RECORD)
    if value is None:
        return True

    if not value.isdigit():
        return False

    try:
        int(value)
    except ValueError:
        return False

    return True


def silent_end(
    boundary: Boundary, archive: tarfile.TarFile, before: int, position: int
) -> None:
    """The library's None read: at the archive's end its offset stands at `before`; a header failure it swallowed after reading the member's own header has moved it, that member lost.

    Raises:
        RowShapeError: the offset moved under a None, `member N: malformed header`, N the member lost.
    """

    if archive.offset != before:
        raise RowShapeError(
            boundary.worded(f"member {position + 1}: {MALFORMED_HEADER}")
        )


def members_in[T](
    boundary: Boundary,
    archive: tarfile.TarFile,
    recorded: Recorded,
    kept: Kept,
    taken: Taken[T],
) -> Iterator[tuple[int, bool, T | None]]:
    """Each member as tarfile yields it: its position, whether it is a regular file, and what `taken` makes of it when kept and regular, None otherwise.

    Each header is read under the bound, the size record and the cap held before a byte of data is
    read, the library's None read.

    Raises:
        RowShapeError: a record tarfile cannot parse, a size record that is no non-negative integer, or a member it lost, `member N: malformed header`; a header past the bound or a kept member past the cap, `member N: past the member cap`.
    """

    position = 0
    size = 0
    while True:
        before = archive.offset
        with (
            header_said(boundary, position),
            recorded.bounded(blocks(size) + MEMBER_CAP),
        ):
            member = archive.next()

        if member is None:
            silent_end(boundary, archive, before, position)
            return

        position += 1
        size = member.size
        if not whole_size_record(member):
            raise RowShapeError(
                boundary.worded(f"member {position}: {MALFORMED_HEADER}")
            )

        regular = member.isfile()
        if regular and kept(member.name):
            if member.size > MEMBER_CAP:
                raise RowShapeError(boundary.worded(f"member {position}: {PAST_CAP}"))

            yield position, regular, taken(member.name, archive, member)
        else:
            yield position, regular, None


def ended_whole(
    boundary: Boundary, recorded: Recorded, archive: tarfile.TarFile, position: int
) -> None:
    """The archive's end read by the boundary from where the library placed the next header: the end-of-archive zero blocks, two at least, then zero padding to the stream's end.

    Raises:
        RowShapeError: bytes that are not zero, or fewer than the marker's two blocks before the stream ends, `member N: archive ends inside its members`, or `malformed or cut tar` before any member.
    """

    kind = CUT_TAR if position == 0 else f"member {position}: {ENDS_INSIDE}"
    try:
        rest = recorded.since(archive.offset)
    except ValueError:
        refuse(RowShapeError(boundary.worded(kind)))

    zeros = 0
    while rest:
        if rest.count(0) != len(rest):
            raise RowShapeError(boundary.worded(kind))

        zeros += len(rest)
        rest = recorded.read(PIECE)

    if zeros < END_MARKER:
        raise RowShapeError(boundary.worded(kind))


def walked[T](
    boundary: Boundary, location: str, kept: Kept, taken: Taken[T]
) -> Iterator[T | None]:
    """What `taken` makes of each kept regular member, in archive order, None for a regular member outside `kept`, the archive opened through the boundary, read once by tarfile's stream mode, its end read on by the boundary and its frame read to the end.

    Args:
        boundary: the boundary the archive is opened through.
        location: the archive, an hf:// location or a path on disk.
        kept: whether a member is read, by its name inside the archive.
        taken: what to make of a kept member, given its name, the archive and its record.

    Raises:
        RowShapeError: a cut or no frame, a cut tar, a record the library cannot parse or a member it lost, a header or a kept member past the cap, an archive ending inside its members, or anything else the walk raised, by position and kind.
        OSError: the boundary's refusal of a file that is not there, denied or failed, by that position and the failure's kind.
    """

    with ExitStack() as stack:
        raw = Flagged(stack.enter_context(boundary.opened(location)))
        stream = stack.enter_context(
            pa.CompressedInputStream(
                pa.PythonFile(io.BufferedReader(raw, READ_AHEAD), mode="r"), CODEC
            )
        )
        recorded = Recorded(stream)
        try:
            with header_said(boundary, 0), recorded.bounded(MEMBER_CAP):
                # No overload of typeshed's tarfile.open matches: its fileobj is an IO[bytes], which Recorded is not,
                # and it lacks CPython 3.14's stream parameter under every Python version; CPython 3.15.2 runs the call.
                archive = stack.enter_context(
                    tarfile.open(fileobj=recorded, mode="r|", stream=True)  # ty: ignore[no-matching-overload]
                )

            if archive.firstmember is None:
                silent_end(boundary, archive, 0, 0)

            position = 0
            for position, regular, made in members_in(
                boundary, archive, recorded, kept, taken
            ):
                if regular:
                    yield made

            ended_whole(boundary, recorded, archive, position)

            # The codec tells a frame cut short from one ended only once the stream is read to its end.
            while stream.read(io.DEFAULT_BUFFER_SIZE):
                pass
        except RowShapeError:
            raise
        except tarfile.TarError:
            refuse(RowShapeError(boundary.worded(CUT_TAR)))
        except OSError as error:
            # The codec's own failure is an OSError too; one the opened file raised is the boundary's to say.
            if raw.failure is error:
                raise

            refuse(RowShapeError(boundary.worded(CUT_ZSTD)))
        except (pa.ArrowException, *CONVERSION_FAULTS):
            # tarfile's header readers raise a conversion fault on a sparse map or a pax number outside its form, a recursion past the interpreter's limit on long-name headers run together, and the codec its own class for a frame outside the stream's.
            # Each, a stored value in its text or not, is the tar refused at this position.
            refuse(RowShapeError(boundary.worded(CUT_TAR)))


def read_member(name: str, archive: tarfile.TarFile, member: tarfile.TarInfo) -> Member:
    """The member's name and its bytes, read whole where the archive stands.

    Raises:
        tarfile.ReadError: the member's data ends short, for walked to say as the tar cut.
    """

    file = archive.extractfile(member)

    return name, b"" if file is None else file.read()


def counted(name: str, archive: tarfile.TarFile, member: tarfile.TarInfo) -> int:
    """One, for a member counted, its bytes read in pieces and dropped: the same path through the library as a read member's, so the two walks agree on every archive.

    Raises:
        tarfile.ReadError: the member's data ends short, for walked to say as the tar cut.
    """

    del name
    file = archive.extractfile(member)
    while file is not None and file.read(PIECE):
        pass

    return 1


def members_of(boundary: Boundary, location: str, kept: Kept) -> Iterator[Member]:
    """Each kept regular member with its name and its bytes, in archive order, by one pass through the boundary; walked says what is refused and how."""

    return (
        member
        for member in walked(boundary, location, kept, read_member)
        if member is not None
    )


def member_count(boundary: Boundary, location: str, kept: Kept) -> int:
    """The kept regular members of the archive, by one pass through the boundary that holds no member's bytes, the regular members outside `kept` counted into the boundary's tally under UNKEPT; walked says what is refused and how."""

    kept_count = 0
    unkept = 0
    for made in walked(boundary, location, kept, counted):
        if made is None:
            unkept += 1
        else:
            kept_count += made

    boundary.left_out(UNKEPT, unkept)

    return kept_count

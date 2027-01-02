"""The JSON records a line stream embeds, by position, for a reader that takes records: read_log over a gzip console log through the boundary, past the caller's marker, and read_stream over a stream held in memory; every other line counted, never raised.

A runner's console log is wrapper lines (shell traces, git's output, a traceback), then a start
marker line the runner prints, then an agent CLI's standard output verbatim: JSON records one per
line, interleaved with arbitrary console text (progress lines, a watcher's lines, a directory
listing, a git hint in the middle of the stream). The helper names no dataset and no runner. The
marker is the caller's own text, matched by exact equality against each line with its one line
end stripped, LF or CR LF and nothing more, never a pattern; the first line equal to it opens the
stream, and every later one is console text, whatever it would parse as.

Every line is read the same way, by the one rule the two readers share: one that is no UTF-8 is
counted under the readers' own word for it; one whose first non-blank character is a brace or a
bracket goes to the loader, the tree's one JSON seam, and is a record when it parses, counted under
FAILED_JSON when it does not, since console text is arbitrary; any other line is counted under
CONSOLE_TEXT. A line cut short at the stream's end, with no line end after it, is a line like any
other: counted as failing when it opened like JSON, by its position, with every line before it
kept. A record is the loader's value as the line holds it, nothing of it changed or minted, its
ids included; what a reader requires of a record is that reader's rule.

The lines before the marker are read the same way, provisionally: the marker makes them wrapper
lines, counted under BEFORE_MARKER by their number, what was read of them released there, and a
log with no marker keeps the provisional read as the stream's own, read from its first line with
MARKER_FOUND false, for the adapter to decide what the absence means. Nothing but the current line
is held beyond the records: the gzip is inflated as it is read, never whole and never into a file,
so a log of a hundred thousand progress lines costs the memory of its records. A gzip failure is
said by the position the survey is at and the readers' own category, as the folder reader says
one, never by gzip's words, which quote the file's first bytes.

A line stream an archive stores as numbered chunks, joined in number order by the adapter that
reads it, has no runner and no marker in front of it: read_stream reads it as given, each record
by the byte its line starts at, so the adapter turns a position back into a chunk and an offset,
and nothing is raised for a line, a cut last chunk included. The two readers agree over the same
bytes past the marker but for one line: read_log counts a line repeating its marker as console
text under its marker rule, and read_stream, with no marker, reads every line by the one rule, so
a repeated marker that opens like JSON is a failing line or a record there.
"""

import gzip
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import IO

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.records import category_of
from thirdviewbench.readers.json_text import json_value

# A record the stream embeds: its position and the loader's value. read_log's position is the 1-based line of the whole file, so a refusal names the real line; read_stream's is the byte its line starts at, so a caller names the chunk and the offset.
type Record = tuple[int, object]

# The kinds a console line is counted under: a line before the marker, read_log's alone, a line that is no JSON, and one that opens like JSON and fails to parse. A line that is no UTF-8 is counted under the readers' own word for it, through unicode_kind.
BEFORE_MARKER = "console line before the start marker"
CONSOLE_TEXT = "console line outside JSON"
FAILED_JSON = "console line opens like JSON and fails to parse"

# What a JSON object or array opens with: the one test a line gets before the loader sees it.
OPENERS = ("{", "[")

# A line's one line end, the longer first: CR LF, or LF. A bare CR is none, and the stream's last line may have none.
LINE_ENDS = (b"\r\n", b"\n")

# The readers' category for a gzip stream that ends early, gzip's own EOFError in words: a file of zero bytes ends before its header, which gzip reads as no header and no error where `gzip -t` refuses it.
CUT_GZIP = category_of(EOFError())


@dataclass(frozen=True)
class Stream:
    """One line stream read, read_stream's result: the records it embeds in position order, and the other lines counted by kind, a kind with no line absent.

    Read by attribute, .records and .facts, never unpacked; it carries no marker fact.
    """

    records: tuple[Record, ...]
    facts: dict[str, int]


@dataclass(frozen=True)
class ConsoleLog(Stream):
    """One console log read, read_log's result: the records after the marker in line order, the console lines counted by kind, those before the marker under BEFORE_MARKER, and whether the marker was found; the whole log's records when it was not.

    Read by attribute, .records, .facts and .marker_found, never unpacked.
    """

    marker_found: bool


def tally(facts: dict[str, int], kind: str, count: int = 1) -> None:
    """Counts lines under the kind; a zero enters no kind."""

    if count == 0:
        return

    facts[kind] = facts.get(kind, 0) + count


def unicode_kind(error: UnicodeDecodeError) -> str:
    """The kind a line that is no UTF-8 is counted under: the readers' own word for the failure, after the console line it is."""

    return f"console line of {category_of(error)}"


def unterminated(raw: bytes) -> bytes:
    """The line without its one line end, CR LF or LF, and nothing more; a line with neither, the stream's last, as it is."""

    for end in LINE_ENDS:
        if raw.endswith(end):
            return raw[: -len(end)]

    return raw


def inflated(boundary: Boundary, file: IO[bytes]) -> Iterator[tuple[int, bytes]]:
    """Each line of the gzip over the file with its 1-based number, the line end kept, one line in memory at a time; a failure said at the boundary's position.

    Yields:
        The number and the bytes of each line, the last one without a line end when the file has none.

    Raises:
        ValueError: the file is no gzip, or the stream is cut or corrupt, zero bytes included, said by the position the survey is at and the readers' own category.
    """

    with gzip.GzipFile(fileobj=file) as stream:
        try:
            yield from enumerate(stream, 1)
        except (gzip.BadGzipFile, EOFError, zlib.error) as error:
            refuse(ValueError(boundary.worded(category_of(error))))

        # mtime is None until a header is read, the one sign the stream ended before one.
        if stream.mtime is None:
            raise ValueError(boundary.worded(CUT_GZIP))


def at_offsets(stream: IO[bytes]) -> Iterator[tuple[int, bytes]]:
    """Each line of the stream with the byte it starts at, counted from 0 where the read begins, the line end kept, one line in memory at a time.

    Yields:
        The offset and the bytes of each line, the last one without a line end when the stream has none.
    """

    offset = 0
    for raw in stream:
        yield offset, raw
        offset += len(raw)


def read_line(
    position: int, raw: bytes, records: list[Record], facts: dict[str, int]
) -> None:
    """One line read by the one rule: appended to the records with its position when it opens like JSON and parses through the loader, else counted under its kind, nothing raised."""

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        tally(facts, unicode_kind(error))
        return

    if not text.lstrip().startswith(OPENERS):
        tally(facts, CONSOLE_TEXT)
        return

    try:
        records.append((position, json_value(text)))
    except ValueError:
        tally(facts, FAILED_JSON)


def after_the_marker(
    lines: Iterator[tuple[int, bytes]],
    opener: bytes,
    records: list[Record],
    facts: dict[str, int],
) -> None:
    """The lines left on the iterator read into the records and the facts: a line equal to the marker is console text, the stream being open already, and any other line is read by the one rule."""

    for number, raw in lines:
        if unterminated(raw) == opener:
            tally(facts, CONSOLE_TEXT)
            continue

        read_line(number, raw, records, facts)


def embedded(lines: Iterator[tuple[int, bytes]], marker: str) -> ConsoleLog:
    """The log on the numbered lines as the marker divides them: the lines up to the first one equal to the marker read provisionally, then the stream after it; without a marker, the provisional read stands."""

    opener = marker.encode("utf-8")
    records: list[Record] = []
    facts: dict[str, int] = {}
    for number, raw in lines:
        if unterminated(raw) != opener:
            read_line(number, raw, records, facts)
            continue

        # The lines before the marker were wrapper lines: what was read of them goes before the stream is read, and their number alone is kept.
        records.clear()
        facts.clear()
        tally(facts, BEFORE_MARKER, number - 1)
        after_the_marker(lines, opener, records, facts)

        return ConsoleLog(tuple(records), facts, True)

    return ConsoleLog(tuple(records), facts, False)


def read_log(boundary: Boundary, location: str, marker: str) -> ConsoleLog:
    """The console log at the location, read through the boundary.

    Args:
        boundary: the boundary the file is streamed through.
        location: the gzip file, a declared entry's location or one under it, on disk or on the hub.
        marker: the line the runner prints before the agent CLI's output, the caller's own text, matched by exact equality against each line with its one line end stripped.

    Returns:
        The records after the marker by their lines in the whole file, the console lines counted by kind, and whether the marker was found; the records of the whole log when it was not.

    Raises:
        OSError: the file is not there, the declaration leaves it out, the token is refused, or the hub failed past the retries, each said by the position the survey is at and the kind, never the path.
        ValueError: the file is no gzip, or the stream is cut or corrupt, said by the position the survey is at and the readers' own category.
    """

    return boundary.streamed(
        location, lambda file: embedded(inflated(boundary, file), marker)
    )


def read_stream(stream: IO[bytes]) -> Stream:
    """The line stream in memory, read as given with no gzip, no boundary and no marker.

    Args:
        stream: the lines as the caller holds them, an archive's chunks joined in order included, read line by line from where the caller left it.

    Returns:
        The records by the byte each one's line starts at, counted from 0 where the read begins, and the other lines counted by kind; a line equal to a runner's marker is read by the one rule like any other, and nothing is raised for a line.
    """

    records: list[Record] = []
    facts: dict[str, int] = {}
    for offset, raw in at_offsets(stream):
        read_line(offset, raw, records, facts)

    return Stream(tuple(records), facts)

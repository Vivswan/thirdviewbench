"""The console-log helper's two readers over logs and streams: a record at the wrong line or byte, a console line raised instead of counted, a line's words in a refusal, a whole read of the gzip, or the readers parting would drift silently without."""

import gzip
import io
import traceback
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.survey import DATA, PINNED

from thirdviewbench.data.survey.sources.formats.console_log import (
    BEFORE_MARKER,
    CONSOLE_TEXT,
    FAILED_JSON,
    ConsoleLog,
    Stream,
    read_log,
    read_stream,
)
from thirdviewbench.testing import gzipped, reading

# The hand-written logs, plain text in the tree, each gzipped under tmp_path when a test stages it; the one that is no gzip is read as it is.
LOGS = DATA / "formats" / "console-log"

# The interleaved log's one byte outside UTF-8, spelled in the hand-written file as its escape so every text gate reads the file, and written as the byte when the log is staged.
ESCAPED_BYTE = b"\\xff"
BAD_BYTE = b"\xff"

# The marker the hand-written runner prints before the agent CLI's output. Its shell trace echoes the same words quoted one line earlier, which exact equality tells apart; the long log writes it ending in CR LF, which the comparison strips.
MARKER = "=== agent start ==="

# The value planted in a progress line and in the failing JSON-looking line of the interleaved log, and first in the file that is no gzip.
PLANTED = "/example/planted-text"

# The kind a line that is no UTF-8 is counted under: the readers' own word after the console line it is.
NOT_UTF8 = "console line of invalid UTF-8"

# The position a refusal is said by in these tests.
WHERE = "location 2 of 5"

# The readers' category for a file that is no gzip or a cut one, as the folder reader says it.
BAD_GZIP = f"{WHERE}: malformed or cut gzip"

# The long log: the progress lines after the marker, with a record every so many of them.
PROGRESS_LINES = 100_000
RECORD_EVERY = 10_000

# The records on each side of the marker in the log that pins their release.
HELD_RECORDS = 5_000

# The interleaved log's records, each by its line in the whole file: the CLI's exported stream-json rows, which carry session_id and parent_tool_use_id, as the adapters that read such logs hand them on.
SESSION = "session-example-1"
INTERLEAVED_RECORDS = (
    (
        10,
        {
            "type": "system",
            "subtype": "init",
            "model": "example-model",
            "session_id": SESSION,
        },
    ),
    (
        12,
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "Looking."}],
            },
            "session_id": SESSION,
            "parent_tool_use_id": None,
        },
    ),
    (
        16,
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "content": "ok"}],
            },
            "session_id": SESSION,
            "parent_tool_use_id": None,
        },
    ),
    (
        21,
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "Done."}],
            },
            "session_id": SESSION,
            "parent_tool_use_id": None,
        },
    ),
    (
        23,
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "session_id": SESSION,
        },
    ),
)

# The joined chunks' records, each by the byte its line starts at in the stream as given: an archive's event stream with no runner and no marker in front of it.
CHUNKS_SESSION = "session-example-2"
CHUNKS_RECORDS = (
    (
        36,
        {
            "type": "system",
            "subtype": "init",
            "model": "example-model",
            "session_id": CHUNKS_SESSION,
        },
    ),
    (
        135,
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "Reading."}],
            },
            "session_id": CHUNKS_SESSION,
            "parent_tool_use_id": None,
        },
    ),
    (
        343,
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "content": "ok"}],
            },
            "session_id": CHUNKS_SESSION,
            "parent_tool_use_id": None,
        },
    ),
    (
        558,
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "session_id": CHUNKS_SESSION,
        },
    ),
)


def staged(tmp_path: Path, name: str) -> str:
    """The hand-written log gzipped under tmp_path, its escaped byte written as the byte, its location as the reader takes it."""

    target = tmp_path / f"{name}.gz"
    gzipped(target, (LOGS / name).read_bytes().replace(ESCAPED_BYTE, BAD_BYTE))

    return str(target)


def in_memory(name: str) -> io.BytesIO:
    """The hand-written log as a stream in memory, its escaped byte written as the byte, as the stream reader takes it."""

    return io.BytesIO((LOGS / name).read_bytes().replace(ESCAPED_BYTE, BAD_BYTE))


def traced[T](action: Callable[[], T]) -> tuple[T, int]:
    """The action's result and the peak of the memory Python allocated while it ran, tracemalloc stopped on every path."""

    tracemalloc.start()
    try:
        result = action()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return result, peak


def test_the_interleaved_log_yields_its_records_by_their_lines_in_the_whole_file_and_counts_every_other_line(
    tmp_path: Path,
) -> None:
    """A reader's refusal names the real line only if a record's line counts the wrapper lines and the marker before it.

    The shell trace that echoes the marker one line early does not open the stream, the marker line
    does, a later line equal to it is console text, the progress lines, the git hint
    and the listing are counted, the one line opening with a bracket that is no JSON is counted and
    never raised, the line that is no UTF-8 under the readers' own word, and every line of the file
    is a record, the marker or one count.
    """

    log = read_log(
        reading(PINNED, staged(tmp_path, "interleaved.txt")),
        staged(tmp_path, "interleaved.txt"),
        MARKER,
    )

    assert log == ConsoleLog(
        records=INTERLEAVED_RECORDS,
        facts={BEFORE_MARKER: 8, CONSOLE_TEXT: 7, FAILED_JSON: 1, NOT_UTF8: 1},
        marker_found=True,
    )
    lines = (LOGS / "interleaved.txt").read_bytes().split(b"\n")[:-1]
    assert len(lines) == len(log.records) + sum(log.facts.values()) + 1 == 23


def test_a_log_without_the_marker_reads_from_its_first_line_and_says_so(
    tmp_path: Path,
) -> None:
    """A log the runner never marked yields the records of the whole file, by their lines, with its other lines counted as console text and the marker reported absent, so the adapter decides what the absence means."""

    log = read_log(
        reading(PINNED, staged(tmp_path, "no-marker.txt")),
        staged(tmp_path, "no-marker.txt"),
        MARKER,
    )

    assert log == ConsoleLog(
        records=(
            (3, {"type": "system", "subtype": "init"}),
            (5, {"type": "result", "subtype": "success"}),
        ),
        facts={CONSOLE_TEXT: 3},
        marker_found=False,
    )


def test_a_gzip_of_nothing_reads_as_an_empty_log_where_a_zero_byte_file_is_refused_as_cut_gzip(
    tmp_path: Path,
) -> None:
    """The empty file gzipped is an empty read: no record, no kind entered, the marker absent; the same file as it is, zero bytes, ends before a gzip header and is refused by the position and the readers' category, in the words of the file that is no gzip.

    Python's gzip reads zero bytes as a stream with no header and no error, the control, where
    `gzip -t` refuses them, so the helper refuses them itself: a worker rebuilt a run's opener
    over such a file and reported no turns where a refusal was due.
    """

    assert list(gzip.GzipFile(fileobj=io.BytesIO(b""))) == []
    assert (LOGS / "empty.txt").stat().st_size == 0

    assert read_log(
        reading(PINNED, staged(tmp_path, "empty.txt")),
        staged(tmp_path, "empty.txt"),
        MARKER,
    ) == ConsoleLog((), {}, False)

    zero_bytes = reading(PINNED, str(LOGS / "empty.txt"))
    with zero_bytes.positioned(WHERE), pytest.raises(ValueError) as caught:
        read_log(zero_bytes, str(LOGS / "empty.txt"), MARKER)

    assert str(caught.value) == BAD_GZIP


def test_a_last_line_cut_mid_record_without_a_newline_is_counted_as_failing_json_and_loses_nothing_before_it(
    tmp_path: Path,
) -> None:
    """A CLI's event chunks concatenated in order can end mid-record with no line end, as a measured archive did: the cut line counts under FAILED_JSON at its position, nothing is raised and the records before it stand."""

    log = read_log(
        reading(PINNED, staged(tmp_path, "cut-last-line.txt")),
        staged(tmp_path, "cut-last-line.txt"),
        MARKER,
    )

    assert log == ConsoleLog(
        ((2, {"type": "system", "subtype": "init", "session_id": SESSION}),),
        {CONSOLE_TEXT: 1, FAILED_JSON: 1},
        True,
    )


def cut(tmp_path: Path) -> str:
    """The interleaved log's gzip cut in half, so the stream ends before its end marker."""

    whole = tmp_path / "whole.log.gz"
    gzipped(whole, (LOGS / "interleaved.txt").read_bytes())
    data = whole.read_bytes()
    target = tmp_path / "cut.log.gz"
    target.write_bytes(data[: len(data) // 2])

    return str(target)


@pytest.mark.parametrize(
    "location", [lambda _: str(LOGS / "not-a-gzip.log.gz"), cut], ids=["no-gzip", "cut"]
)
def test_a_file_that_is_no_gzip_or_a_cut_one_is_refused_by_the_position_and_the_readers_category(
    tmp_path: Path, location: Callable[[Path], str]
) -> None:
    """A file that is no gzip, or a gzip that ends early, is refused by the position the survey is at and the readers' own category, never by gzip's words.

    gzip's own message quotes the file's first two bytes, the control shows, and a cut stream's
    EOFError is no OSError, so without the helper's own except clause either would reach the caller
    as a traceback carrying them.
    """

    with pytest.raises(gzip.BadGzipFile) as raw:
        list(gzip.GzipFile(fileobj=io.BytesIO(PLANTED.encode("utf-8"))))
    assert "b'/e'" in str(raw.value)

    boundary = reading(PINNED, location(tmp_path))
    with (
        boundary.positioned(WHERE),
        pytest.raises(ValueError, match=r"^location") as caught,
    ):
        read_log(boundary, location(tmp_path), MARKER)

    printed = "".join(traceback.format_exception(caught.value))
    assert str(caught.value) == BAD_GZIP
    assert "Not a gzipped file" not in printed
    assert "Compressed file ended" not in printed
    assert "b'/e'" not in printed
    assert PLANTED not in printed


def test_a_planted_value_in_a_progress_line_or_a_failing_json_line_reaches_no_record_and_no_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A console line's words are nobody's to see: the value planted in a progress line and in the failing JSON-looking line is in the input twice, the control, and in no record, no count, no flag and nothing printed."""

    source = (LOGS / "interleaved.txt").read_bytes()
    assert source.count(PLANTED.encode("utf-8")) == 2

    log = read_log(
        reading(PINNED, staged(tmp_path, "interleaved.txt")),
        staged(tmp_path, "interleaved.txt"),
        MARKER,
    )

    assert PLANTED not in repr(log)
    assert capsys.readouterr() == ("", "")


def inflated_whole(path: Path) -> bytes:
    """The gzip inflated whole, the control's own read."""

    with gzip.open(path, "rb") as file:
        return file.read()


def test_the_helper_holds_one_line_so_a_long_log_s_peak_stays_flat_against_a_whole_read(
    tmp_path: Path,
) -> None:
    """A log of a hundred thousand progress lines around ten records costs the memory of its records, not of its text.

    The whole read of the same gzip, the control, peaks at the inflated text's size or above, so
    the instrument sees the text; the helper's read peaks under an eighth of it. The long log is
    generated here and removed on every path.
    """

    path = tmp_path / "long.log.gz"
    with gzip.open(path, "wb") as file:
        # A line equal to the marker but for a second CR is no marker, since one line end comes off; the marker line itself ends in CR LF.
        file.write(f"+ set -x\n{MARKER}\r\r\n{MARKER}\r\n".encode())
        for index in range(PROGRESS_LINES):
            if index % RECORD_EVERY == 0:
                file.write(f'{{"type": "progress", "step": {index}}}\n'.encode())
            file.write(
                f"progress: step {index} of {PROGRESS_LINES}, writing /example/out/part-{index}.txt while the watcher is idle\n".encode()
            )

    try:
        log, streaming_peak = traced(
            lambda: read_log(reading(PINNED, str(path)), str(path), MARKER)
        )
        whole, whole_peak = traced(lambda: inflated_whole(path))
    finally:
        path.unlink()

    # The first record follows the wrapper line, the near-marker line and the marker; each next one follows RECORD_EVERY progress lines and the record before them.
    assert [line for line, _ in log.records] == [
        4 + index * (RECORD_EVERY + 1)
        for index in range(PROGRESS_LINES // RECORD_EVERY)
    ]
    assert log.records[1][1] == {"type": "progress", "step": RECORD_EVERY}
    assert log.facts == {BEFORE_MARKER: 2, CONSOLE_TEXT: PROGRESS_LINES}
    assert log.marker_found
    assert whole_peak >= len(whole) > 5_000_000
    assert streaming_peak < len(whole) // 8


def staged_bytes(tmp_path: Path, name: str, content: bytes) -> str:
    """The bytes gzipped under tmp_path, the location as the reader takes it."""

    target = tmp_path / f"{name}.gz"
    gzipped(target, content)

    return str(target)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (b"M\n", ConsoleLog(((3, [2]),), {BEFORE_MARKER: 1}, True)),
        (b"M\r\n", ConsoleLog(((3, [2]),), {BEFORE_MARKER: 1}, True)),
        (b"M", ConsoleLog((), {BEFORE_MARKER: 1}, True)),
        (b"M\r\r\n", ConsoleLog(((1, [1]), (3, [2])), {CONSOLE_TEXT: 1}, False)),
        (b"M\r", ConsoleLog(((1, [1]),), {CONSOLE_TEXT: 1}, False)),
    ],
    ids=["lf", "crlf", "none-at-the-end", "cr-before-crlf", "bare-cr-at-the-end"],
)
def test_the_marker_line_s_one_line_end_comes_off_and_nothing_more(
    tmp_path: Path, line: bytes, expected: ConsoleLog
) -> None:
    """A marker line ends in LF or CR LF, or in nothing at the file's end; a CR before the CR LF or a bare CR at the end is the line's own and the line is no marker.

    A strip of every trailing CR and LF, the first version, matched both and dropped the record
    read before the false marker; the records are arrays, which open like JSON too.
    """

    content = b"[1]\n" + line + (b"[2]\n" if line.endswith(b"\n") else b"")

    assert (
        read_log(
            reading(PINNED, staged_bytes(tmp_path, "ends.log", content)),
            staged_bytes(tmp_path, "ends.log", content),
            "M",
        )
        == expected
    )


def test_a_later_line_equal_to_the_marker_is_console_text_even_when_it_parses_as_json(
    tmp_path: Path,
) -> None:
    """The first line equal to the marker opens the stream and every later one is console text, a marker that is itself JSON (`[]`) or opens like it (`[start]`) included.

    The first version read a later `[]` as a record and counted a later `[start]` as a failing line.
    """

    square = read_log(
        reading(PINNED, staged_bytes(tmp_path, "square.log", b"[]\n[1]\n[]\n")),
        staged_bytes(tmp_path, "square.log", b"[]\n[1]\n[]\n"),
        "[]",
    )
    bracketed = read_log(
        reading(
            PINNED, staged_bytes(tmp_path, "bracketed.log", b"[start]\n[1]\n[start]\n")
        ),
        staged_bytes(tmp_path, "bracketed.log", b"[start]\n[1]\n[start]\n"),
        "[start]",
    )

    assert square == ConsoleLog(((2, [1]),), {CONSOLE_TEXT: 1}, True)
    assert bracketed == ConsoleLog(((2, [1]),), {CONSOLE_TEXT: 1}, True)


def test_the_records_read_before_the_marker_are_released_when_it_is_met(
    tmp_path: Path,
) -> None:
    """A log with as many records before the marker as after it reads to the same result as one with console lines before it, and peaks like it, not twice as high: the provisional records go when the marker is met.

    The first version kept them live while the stream after the marker was read.
    """

    after = b"".join(
        f'{{"type": "progress", "step": {index}, "note": "{"x" * 40}"}}\n'.encode()
        for index in range(HELD_RECORDS)
    )
    console = b"".join(
        f"progress: step {index} {'x' * 40}\n".encode() for index in range(HELD_RECORDS)
    )
    marker = f"{MARKER}\n".encode()
    records_before = staged_bytes(
        tmp_path, "records-before.log", after + marker + after
    )
    console_before = staged_bytes(
        tmp_path, "console-before.log", console + marker + after
    )

    try:
        held, records_peak = traced(
            lambda: read_log(reading(PINNED, records_before), records_before, MARKER)
        )
        plain, console_peak = traced(
            lambda: read_log(reading(PINNED, console_before), console_before, MARKER)
        )
    finally:
        Path(records_before).unlink()
        Path(console_before).unlink()

    assert held == plain
    assert len(held.records) == HELD_RECORDS
    assert held.facts == {BEFORE_MARKER: HELD_RECORDS}
    assert records_peak < console_peak * 1.5


def test_the_joined_chunks_yield_their_records_by_the_byte_each_line_starts_at_and_count_every_other_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A caller that joined an archive's chunks turns a record's byte back into a chunk and an offset only if the byte is the line's start in the stream as given.

    The CLI's own line before the first record and the watcher's line between records are
    counted, the line opening with a bracket that is no JSON is counted and never raised, the line
    that is no UTF-8 under the readers' own word, every line of the stream is a record or one count,
    and the value planted in the failing line, in the input once, the control, is in no record, no
    count and nothing printed.
    """

    source = in_memory("joined-chunks.txt").getvalue()
    assert source.count(PLANTED.encode("utf-8")) == 1

    stream = read_stream(io.BytesIO(source))

    assert stream == Stream(
        records=CHUNKS_RECORDS,
        facts={CONSOLE_TEXT: 2, FAILED_JSON: 1, NOT_UTF8: 1},
    )
    assert [source[:offset].count(b"\n") + 1 for offset, _ in stream.records] == [
        2,
        3,
        5,
        8,
    ]
    assert (
        len(source.split(b"\n")[:-1])
        == len(stream.records) + sum(stream.facts.values())
        == 8
    )
    assert PLANTED not in repr(stream)
    assert capsys.readouterr() == ("", "")


def test_a_stream_cut_mid_record_without_a_newline_counts_the_cut_line_at_its_byte_and_keeps_every_record_before_it() -> (
    None
):
    """A measured archive's joined chunks ended mid-record with no line end, and the strict reader refused the whole run: here the cut line counts under FAILED_JSON, nothing is raised and the record before it stands.

    The same bytes with the record completed, the control, yield it at byte 112, the byte the cut
    line is counted at. The runner's marker on the first line is console text like any other: a
    stream read has no marker, so no BEFORE_MARKER count and no marker fact.
    """

    source = in_memory("cut-last-line.txt").getvalue()
    init = (20, {"type": "system", "subtype": "init", "session_id": SESSION})

    cut = read_stream(io.BytesIO(source))
    whole = read_stream(io.BytesIO(source + b"se}\n"))

    assert cut == Stream((init,), {CONSOLE_TEXT: 2, FAILED_JSON: 1})
    assert whole == Stream(
        (init, (112, {"type": "result", "subtype": "success", "is_error": False})),
        {CONSOLE_TEXT: 2},
    )


@pytest.mark.parametrize(
    ("content", "second"),
    [
        (b'{"a": 1}\n{"b": 2}\n', 9),
        (b'{"a": 1}\r\n{"b": 2}\r\n', 10),
        (b'{"a": 1}\n{"b": 2}', 9),
    ],
    ids=["lf", "crlf", "none-at-the-end"],
)
def test_a_clean_stream_s_records_stand_at_the_byte_each_line_starts_at_under_either_line_end(
    content: bytes, second: int
) -> None:
    """A record's byte counts the line end of the line before it, CR LF as two bytes, and the last line is a record with or without one; a clean stream enters no kind."""

    assert read_stream(io.BytesIO(content)) == Stream(
        ((0, {"a": 1}), (second, {"b": 2})), {}
    )


def test_an_empty_stream_yields_nothing_and_counts_nothing() -> None:
    """An empty stream is an empty read: no record and no kind entered."""

    assert read_stream(in_memory("empty.txt")) == Stream((), {})


def test_the_file_reader_and_the_stream_reader_agree_on_the_records_and_the_counts_once_the_marker_is_past(
    tmp_path: Path,
) -> None:
    """Over the same bytes past the marker the two readers yield the same values and counts by the one rule they share, and a stream record's byte names the file reader's line; the one line they part on, a repeated JSON-like marker, is the next pin's.

    The file reader alone counts the wrapper lines, the control: BEFORE_MARKER is in its counts and
    in no stream read. The later line equal to the text marker is console text to both.
    """

    source = in_memory("interleaved.txt").getvalue()
    opened = f"\n{MARKER}\n".encode()
    after = source.split(opened, 1)[1]
    # The lines before the marker are the line ends before its own, and the marker is the line after them.
    marker_line = source[: source.index(opened) + 1].count(b"\n") + 1

    log = read_log(
        reading(PINNED, staged(tmp_path, "interleaved.txt")),
        staged(tmp_path, "interleaved.txt"),
        MARKER,
    )
    stream = read_stream(io.BytesIO(after))

    assert [value for _, value in stream.records] == [value for _, value in log.records]
    assert [
        marker_line + after[:offset].count(b"\n") + 1 for offset, _ in stream.records
    ] == [line for line, _ in log.records]
    assert BEFORE_MARKER in log.facts
    assert stream.facts == {
        kind: count for kind, count in log.facts.items() if kind != BEFORE_MARKER
    }


@pytest.mark.parametrize(
    ("marker", "stream"),
    [
        ("[start]", Stream(((0, [1]),), {FAILED_JSON: 1})),
        ("[]", Stream(((0, [1]), (4, [])), {})),
    ],
    ids=["opens-like-json", "is-json"],
)
def test_a_repeated_marker_that_opens_like_json_is_console_text_to_the_file_reader_and_a_line_like_any_other_to_the_stream_reader(
    tmp_path: Path, marker: str, stream: Stream
) -> None:
    """The one divergence, declared: the file reader counts a repeated marker as console text under its marker rule; the stream reader, with no marker, reads it by the one rule: a failing line when it opens like JSON, a record when it is JSON.

    The first version claimed the two readers equal over any bytes past the marker; a reader showed
    the claim false over these.
    """

    after = f"[1]\n{marker}\n".encode()
    content = f"{marker}\n".encode() + after

    assert read_log(
        reading(PINNED, staged_bytes(tmp_path, "repeated.log", content)),
        staged_bytes(tmp_path, "repeated.log", content),
        marker,
    ) == ConsoleLog(((2, [1]),), {CONSOLE_TEXT: 1}, True)
    assert read_stream(io.BytesIO(after)) == stream

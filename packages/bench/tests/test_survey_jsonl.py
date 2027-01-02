"""The JSON Lines reader over small files cut into blocks of a few dozen bytes: what a lost boundary line, a miscounted limit, a mischarged block, a bare refusal or an unpicklable reader would drift silently without."""

import io
import json
import pickle
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.survey import PINNED

from thirdviewbench.data.survey.sources.formats import jsonl
from thirdviewbench.data.survey.sources.records import Row, RowGroup
from thirdviewbench.testing import reading

# Twelve rows of unequal length, so lines start on, end on and straddle the block boundaries below.
ROWS: list[Row] = [
    {"id": index, "even": index % 2 == 0, "text": "x" * (index % 5)}
    for index in range(12)
]

COLUMNS = ("id", "text")

# A block of forty bytes holds one or two lines, a chunk of seven bytes splits every line, a tail of five bytes
# finishes a straddling line in several reads.
BLOCK_BYTES = 40
CHUNK_BYTES = 7
TAIL_BYTES = 5


def keep_even(row: Row) -> bool:
    """The rows whose id is even."""

    return bool(row["even"])


def keep_every(row: Row) -> bool:
    """Every row, as a predicate, so the planning pass parses each line."""

    del row
    return True


def keep_first_two(row: Row) -> bool:
    """The rows with id 0 or 1, both in the first block."""

    identity = row["id"]
    assert isinstance(identity, int)

    return int(identity) < 2


def written(path: Path, lines: list[str], newline_last: bool = True) -> Path:
    """The lines as one file, each ended by a newline, the last one too unless said otherwise."""

    text = "\n".join(lines)
    if newline_last:
        text += "\n"
    path.write_bytes(text.encode("utf-8"))

    return path


def rows_file(path: Path, rows: list[Row], newline_last: bool = True) -> Path:
    """The rows as one JSON Lines file."""

    return written(path, [json.dumps(row) for row in rows], newline_last)


def blocks_by_hand(
    rows: list[Row], keep: Callable[[Row], bool] | None, newline_last: bool
) -> dict[int, tuple[int, int]]:
    """Per block holding a kept row, its kept rows and the bytes of every line starting in it, from the lines' byte lengths alone: the independent reading of the reader's rule."""

    kept: dict[int, int] = {}
    sizes: dict[int, int] = {}
    start = 0
    for position, row in enumerate(rows):
        line = json.dumps(row).encode("utf-8")
        length = len(line) + (1 if newline_last or position < len(rows) - 1 else 0)
        block = start // BLOCK_BYTES
        sizes[block] = sizes.get(block, 0) + length
        if keep is None or keep(row):
            kept[block] = kept.get(block, 0) + 1
        start += length

    return {block: (count, sizes[block]) for block, count in kept.items()}


def straddles(rows: list[Row]) -> bool:
    """Whether some line of the rows begins in one block and ends in the next, by the lines' byte lengths alone."""

    start = 0
    for row in rows:
        length = len(json.dumps(row).encode("utf-8")) + 1
        if start // BLOCK_BYTES != (start + length - 1) // BLOCK_BYTES:
            return True
        start += length

    return False


@pytest.fixture
def small_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reader's block, chunk and tail sizes brought down to a few bytes, so a twelve-row file spans many blocks."""

    monkeypatch.setattr(jsonl, "BLOCK_BYTES", BLOCK_BYTES)
    monkeypatch.setattr(jsonl, "CHUNK_BYTES", CHUNK_BYTES)
    monkeypatch.setattr(jsonl, "TAIL_BYTES", TAIL_BYTES)


@pytest.mark.usefixtures("small_blocks")
def test_lines_from_starts_at_the_line_on_the_position_and_ends_with_the_line_over_the_stop() -> (
    None
):
    """A worker begins one byte before its block and skips the tail of the line begun before it, and reads past its block's end only to finish the line that straddles it.

    From byte zero every line comes, from a later line's start that line on, and under a stop the
    straddling line and no more.
    """

    lines = [b"aaaa\n", b"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n", b"cc\n", b"dddd"]
    data = b"".join(lines)
    second = len(lines[0])
    assert second < BLOCK_BYTES < second + len(lines[1]), (
        "the second line must straddle the first boundary"
    )

    from_zero = list(jsonl.lines_from(io.BytesIO(data), 0))
    from_second = list(jsonl.lines_from(io.BytesIO(data), second))
    first_block = list(jsonl.lines_from(io.BytesIO(data), 0, BLOCK_BYTES))
    second_block = list(
        jsonl.lines_from(io.BytesIO(data), BLOCK_BYTES, 2 * BLOCK_BYTES)
    )

    assert from_zero == [
        (0, lines[0]),
        (second, lines[1]),
        (second + len(lines[1]), lines[2]),
        (len(data) - 4, lines[3]),
    ]
    assert from_second == from_zero[1:]
    assert first_block == from_zero[:2]
    assert second_block == from_zero[2:]


@pytest.mark.usefixtures("small_blocks")
@pytest.mark.parametrize(
    "newline_last", [True, False], ids=["newline-last", "no-newline-last"]
)
@pytest.mark.parametrize("keep", [None, keep_even], ids=["every-row", "even-rows"])
def test_the_blocks_read_every_kept_row_once_across_their_boundaries(
    tmp_path: Path, newline_last: bool, keep: Callable[[Row], bool] | None
) -> None:
    """A line belongs to the block its first byte falls in, whether it ends on the boundary, straddles it or closes the file without a newline.

    The blocks' rows concatenate to the file's kept rows in order, each once. Every block's count
    and bytes read as counted by hand from the lines' lengths, and a block with no kept row is not
    planned.
    """

    path = rows_file(tmp_path / "rows.jsonl", ROWS, newline_last)
    by_hand = blocks_by_hand(ROWS, keep, newline_last)
    assert len(by_hand) > 1 and straddles(ROWS), (
        "the file must span blocks with a straddling line"
    )

    groups = jsonl.line_blocks(reading(PINNED, str(path)), str(path), COLUMNS, keep)
    read = [
        row
        for group in groups
        for row in jsonl.block_rows(
            reading(PINNED, group.location), group, COLUMNS, None, keep
        )
    ]

    assert read == [
        {"id": row["id"], "text": row["text"]}
        for row in ROWS
        if keep is None or keep(row)
    ]
    assert {group.index: (group.rows, group.bytes) for group in groups} == by_hand


@pytest.mark.usefixtures("small_blocks")
@pytest.mark.parametrize(
    ("limit", "ids"),
    [(None, [0, 2, 4, 6, 8, 10]), (0, []), (1, [0]), (4, [0, 2, 4, 6])],
    ids=["no-limit", "zero", "one", "four"],
)
def test_a_limit_counts_kept_rows_only(
    tmp_path: Path, limit: int | None, ids: list[int]
) -> None:
    """A rejected row takes none of the limit: over the blocks in order, the first `limit` kept rows come back, so a survey of a file that mixes rows reads what its --limit says."""

    path = rows_file(tmp_path / "rows.jsonl", ROWS)
    groups = jsonl.line_blocks(
        reading(PINNED, str(path)), str(path), COLUMNS, keep_even
    )

    read = []
    left = limit
    for group in groups:
        rows = list(
            jsonl.block_rows(
                reading(PINNED, group.location), group, COLUMNS, left, keep_even
            )
        )
        read.extend(row["id"] for row in rows)
        if left is not None:
            left -= len(rows)

    assert read == ids


@pytest.mark.usefixtures("small_blocks")
def test_a_file_whose_later_blocks_hold_no_kept_row_plans_the_first_alone(
    tmp_path: Path,
) -> None:
    """A block every row of which the predicate rejects is never planned and never read: a worker would fetch it for nothing."""

    path = rows_file(tmp_path / "rows.jsonl", ROWS)

    groups = jsonl.line_blocks(
        reading(PINNED, str(path)), str(path), COLUMNS, keep_first_two
    )

    assert [(group.index, group.rows) for group in groups] == [(0, 2)]
    assert [
        row["id"]
        for row in jsonl.block_rows(
            reading(PINNED, groups[0].location),
            groups[0],
            COLUMNS,
            None,
            keep_first_two,
        )
    ] == [0, 1]


@pytest.mark.usefixtures("small_blocks")
@pytest.mark.parametrize(
    ("keep", "outside"),
    [(None, 0), (keep_even, 6), (keep_first_two, 10)],
    ids=["every-row", "even-rows", "first-two"],
)
def test_the_rows_outside_keep_are_counted_into_the_listing_s_tally(
    tmp_path: Path, keep: Callable[[Row], bool] | None, outside: int
) -> None:
    """A row the predicate rejects is in no block's count, so without this the funnel never saw it.

    The planning pass counts every such row under the reader's kind into the listing in progress,
    none under no predicate, and the blocks' rows with the count are the file's rows.
    """

    path = rows_file(tmp_path / "rows.jsonl", ROWS)

    boundary = reading(PINNED, str(path))
    groups = jsonl.line_blocks(boundary, str(path), COLUMNS, keep)

    assert boundary.tally == ({jsonl.OUTSIDE_KEEP: outside} if outside else {})
    assert sum(group.rows for group in groups) + outside == len(ROWS)


def test_an_empty_file_plans_no_block(tmp_path: Path) -> None:
    """A file with no bytes is a plan of nothing, not a refusal and not a block of zero rows."""

    path = tmp_path / "empty.jsonl"
    path.write_bytes(b"")

    assert jsonl.line_blocks(reading(PINNED, str(path)), str(path), COLUMNS, None) == []
    assert (
        list(
            jsonl.block_rows(
                reading(PINNED, RowGroup(str(path), 0, 0, 0).location),
                RowGroup(str(path), 0, 0, 0),
                COLUMNS,
                None,
                None,
            )
        )
        == []
    )


@pytest.mark.parametrize(
    ("lines", "match"),
    [
        (
            ['{"id": 0, "text": "a"}', "", '{"id": 2, "text": "c"}'],
            "the line at byte 23: malformed JSON",
        ),
        (['{"id": 0, "text": "a"}', "not json"], "the line at byte 23: malformed JSON"),
        (['{"id": 0, "text": "a"}', "[1, 2]"], "the line at byte 23 is no JSON object"),
    ],
    ids=["blank", "not-json", "not-an-object"],
)
def test_a_line_that_is_no_json_object_is_refused_by_byte_never_by_file(
    tmp_path: Path, lines: list[str], match: str
) -> None:
    """A blank line, a line that is no JSON and a JSON array are refused by the byte the line starts at and the kind, never the file, a stored value the survey's position stands for.

    In the planning pass under a predicate and in a worker without one alike.
    """

    path = written(tmp_path / "rows.jsonl", lines)
    group = RowGroup(str(path), 0, len(lines), path.stat().st_size)

    with pytest.raises(ValueError, match=f"^{match}$"):
        jsonl.line_blocks(reading(PINNED, str(path)), str(path), COLUMNS, keep_every)
    with pytest.raises(ValueError, match=f"^{match}$"):
        list(
            jsonl.block_rows(
                reading(PINNED, group.location), group, COLUMNS, None, None
            )
        )


def test_a_column_the_first_line_lacks_is_refused_by_kind_never_by_the_path(
    tmp_path: Path,
) -> None:
    """The column check reads the first line, with or without a predicate: a file whose rows lack an asked column is refused before any block is planned, by the column alone, since the path is a stored value and the position the survey adds."""

    path = rows_file(
        tmp_path / "rows.jsonl", [{"id": 0, "even": True}, {"id": 1, "even": False}]
    )

    for keep in (None, keep_even):
        with pytest.raises(ValueError) as refused:
            jsonl.line_blocks(reading(PINNED, str(path)), str(path), COLUMNS, keep)

        assert str(refused.value) == "no column text"


def test_a_reader_with_a_predicate_pickles_and_reads_the_same_rows(
    tmp_path: Path,
) -> None:
    """A spawned worker gets the reader by pickle: the pair with a module-level predicate round-trips and reads the kept rows the original reads."""

    path = rows_file(tmp_path / "rows.jsonl", ROWS)
    reader = jsonl.reader(keep_even)

    copy = pickle.loads(pickle.dumps(reader))
    boundary = reading(PINNED, str(path))

    groups = copy.groups(boundary, str(path), COLUMNS)
    assert groups == reader.groups(boundary, str(path), COLUMNS)
    assert [
        row["id"]
        for group in groups
        for row in copy.rows(boundary, group, COLUMNS, None)
    ] == [0, 2, 4, 6, 8, 10]

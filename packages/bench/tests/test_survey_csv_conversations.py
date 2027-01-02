"""The CSV conversation reader over hand-written bytes: the blocks one planning read cuts at conversation boundaries, a worker's read from a block's first byte, and every refusal by the byte, never the file.

What would drift silently: a record spans lines inside quotes, so a block found by a byte count
would start inside a record, and a conversation's rows read in two blocks would stand as two runs.
The planner's block starts and counts are pinned against the whole file's conversations, and each
malformed record is one line naming the byte, never the text and never the file's path.
"""

import re
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from helpers.survey import PINNED

from thirdviewbench.data.survey.sources.formats import (
    csv_conversations as conversations,
)
from thirdviewbench.data.survey.sources.records import Row, RowGroup, RowShapeError
from thirdviewbench.testing import reading

# The columns a conversation is keyed by, and the ones asked for: the file's last column is never asked.
KEY = ("group", "thread")
COLUMNS = (*KEY, "index", "text")

# A sentence a file plants where a value belongs: no refusal below carries it.
PLANTED = "a sentence the file planted"

# The lines of the hand-written file: a header and six records of three conversations, the second record quoted over two lines with a comma and a doubled quote in it.
HEADER = b"group,thread,index,text,note\n"
LINES = (
    HEADER,
    b"g1,t1,1,first line,n\n",
    b'g1,t1,2,"a reply, quoted ""so""\nacross two lines",n\n',
    b"g1,t2,1,one alone,n\n",
    b"g2,t1,1,another,n\n",
    b"g2,t1,2,more,n\n",
    b"g2,t1,3,last,n\n",
)

# A block size that cuts the file after its first conversation and holds the other two in a second block.
SMALL_BLOCK = 60

# A field longer than csv's own default limit of 128 KiB, which a long pasted message passes.
LONG_FIELD = 200_000


def at(line: int) -> int:
    """The byte the line starts at, the header line 0."""

    return sum(len(text) for text in LINES[:line])


def conversation(line: int, key: Sequence[str], records: list[dict[str, str]]) -> Row:
    """The row the reader yields for the conversation whose first record is the line."""

    return {
        conversations.KEY: dict(zip(KEY, key, strict=True)),
        conversations.RECORDS: records,
        conversations.OFFSET: at(line),
    }


# Every conversation of the hand-written file, in order, as the reader yields it.
WHOLE = [
    conversation(
        1,
        ("g1", "t1"),
        [
            {"index": "1", "text": "first line"},
            {"index": "2", "text": 'a reply, quoted "so"\nacross two lines'},
        ],
    ),
    conversation(3, ("g1", "t2"), [{"index": "1", "text": "one alone"}]),
    conversation(
        4,
        ("g2", "t1"),
        [
            {"index": "1", "text": "another"},
            {"index": "2", "text": "more"},
            {"index": "3", "text": "last"},
        ],
    ),
]


def written(folder: Path, data: bytes) -> str:
    """The bytes as a file under the folder, by its location."""

    path = folder / "rows.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

    return str(path)


def read_blocks(groups: list[RowGroup]) -> list[Row]:
    """Every block's rows in order, as the workers read them."""

    return [
        row
        for group in groups
        for row in conversations.block_rows(
            reading(PINNED, group.location), group, COLUMNS, None, KEY
        )
    ]


def test_one_planning_read_cuts_blocks_at_conversation_boundaries_and_a_worker_resumes_at_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a small block size the file is two blocks, each from a conversation's first byte, of whole conversations, charged the header with its records; their rows together are the whole file's conversations, the asked columns alone.

    Under the default size the file is one block of the three. A limit takes a block's first
    conversations and none under zero.
    """

    location = written(tmp_path, b"".join(LINES))
    monkeypatch.setattr(conversations, "BLOCK_BYTES", SMALL_BLOCK)

    small = conversations.blocks(reading(PINNED, location), location, COLUMNS, KEY)
    rows = read_blocks(small)
    monkeypatch.undo()
    whole = conversations.blocks(reading(PINNED, location), location, COLUMNS, KEY)

    assert small == [
        RowGroup(location, at(1), 1, len(HEADER) + at(3) - at(1)),
        RowGroup(location, at(3), 2, len(HEADER) + at(7) - at(3)),
    ]
    assert rows == WHOLE
    assert whole == [RowGroup(location, at(1), 3, at(7))]
    assert read_blocks(whole) == WHOLE
    assert (
        list(
            conversations.block_rows(
                reading(PINNED, small[1].location), small[1], COLUMNS, 1, KEY
            )
        )
        == WHOLE[1:2]
    )
    assert (
        list(
            conversations.block_rows(
                reading(PINNED, small[1].location), small[1], COLUMNS, 0, KEY
            )
        )
        == []
    )


def test_a_field_past_csv_s_own_limit_reads_whole(tmp_path: Path) -> None:
    """The csv module refuses a field over 128 KiB unless told otherwise, and a pasted document in one message is longer: the field comes back whole, and a header name past the limit reads too, the limit set at import before the header's read."""

    long = b"x" * LONG_FIELD
    location = written(tmp_path, HEADER + b"g1,t1,1," + long + b",n\n")
    named = written(
        tmp_path / "named", HEADER[:-1] + b"," + long + b"\n" + LINES[1][:-1] + b",m\n"
    )

    [group] = conversations.blocks(reading(PINNED, location), location, COLUMNS, KEY)
    [row] = conversations.block_rows(
        reading(PINNED, group.location), group, COLUMNS, None, KEY
    )
    [long_named] = conversations.blocks(reading(PINNED, named), named, COLUMNS, KEY)

    assert group.rows == 1
    records = row[conversations.RECORDS]
    assert isinstance(records, list)
    first = records[0]
    assert isinstance(first, dict)
    assert len(first["text"]) == LONG_FIELD
    assert long_named.rows == 1


def test_a_header_alone_lists_no_block_and_a_blank_line_is_no_record(
    tmp_path: Path,
) -> None:
    """A file of a header and nothing else holds no conversation, so it lists no block; a blank line between or after records is skipped, as the set's own reader skips it."""

    empty = written(tmp_path / "empty", HEADER)
    blank = written(tmp_path, HEADER + LINES[1] + b"\n" + LINES[2] + b"\n")

    assert conversations.blocks(reading(PINNED, empty), empty, COLUMNS, KEY) == []
    [group] = conversations.blocks(reading(PINNED, blank), blank, COLUMNS, KEY)
    assert group.rows == 1
    assert read_blocks([group]) == WHOLE[:1]


@pytest.mark.parametrize(
    ("data", "line"),
    [
        (
            HEADER + b"g1,t1,1,x\n",
            f"the record at byte {len(HEADER)} has 4 fields, not 5",
        ),
        (
            HEADER + b'g1,t1,1,"' + PLANTED.encode() + b"\n",
            f"the record at byte {len(HEADER)}: malformed CSV",
        ),
        (
            HEADER + b'g1,t1,1,x,"n\n' + LINES[3],
            f"the record at byte {len(HEADER)}: malformed CSV",
        ),
        (
            HEADER + b"g1,t1,1,a\rb,n\n",
            f"the record at byte {len(HEADER)}: malformed CSV",
        ),
        (
            HEADER + b"g1,t1,1,\xff,n\n",
            f"the line at byte {len(HEADER)}: invalid UTF-8",
        ),
        (
            HEADER + LINES[1] + LINES[3] + LINES[2],
            f"the record at byte {at(1) + len(LINES[1]) + len(LINES[3])} resumes a conversation that ended before it",
        ),
    ],
    ids=[
        "a short record",
        "an unclosed quote at the file's end",
        "an unclosed last field, which would swallow the next conversation",
        "a bare carriage return in an unquoted field",
        "a byte that is no UTF-8",
        "a key returning",
    ],
)
@pytest.mark.parametrize("by", ["blocks", "rows"])
def test_a_record_outside_the_shape_is_refused_by_the_byte_never_by_a_word_or_the_file(
    data: bytes, line: str, by: str, tmp_path: Path
) -> None:
    """The planning read and a worker's read refuse the same record with one line: the byte the record or line starts at and the kind, carrying neither the planted sentence nor the file's path, a stored value.

    The worker's block is given as three conversations, as a planner that had not refused would
    list it, so the worker reads on to the record that returns.
    """

    location = written(tmp_path, data)
    read: Callable[[], object] = lambda: conversations.blocks(
        reading(PINNED, location), location, COLUMNS, KEY
    )
    if by == "rows":
        group = RowGroup(location, len(HEADER), 3, 0)
        read = lambda: list(
            conversations.block_rows(
                reading(PINNED, group.location), group, COLUMNS, None, KEY
            )
        )

    with pytest.raises(RowShapeError, match=f"^{re.escape(line)}$") as refused:
        read()

    assert PLANTED not in str(refused.value)
    assert location not in str(refused.value)


def test_a_column_the_header_lacks_and_a_key_column_not_asked_are_refused_before_any_record(
    tmp_path: Path,
) -> None:
    """The header is checked before a record is read: a missing column names the column alone, an empty file every asked column, each a RowShapeError; a key column outside the asked ones is the adapter's own ValueError; no line carries the file's path."""

    short = written(tmp_path / "short", b"group,thread,index\n" + b"g1,t1,1\n")
    empty = written(tmp_path / "empty", b"")

    with pytest.raises(RowShapeError, match=r"^no column text$") as refused:
        conversations.blocks(reading(PINNED, short), short, COLUMNS, KEY)
    assert short not in str(refused.value)

    with pytest.raises(RowShapeError, match=r"^no column group, thread, index, text$"):
        conversations.blocks(reading(PINNED, empty), empty, COLUMNS, KEY)

    with pytest.raises(
        ValueError, match=r"^a key column is not among the columns asked: group$"
    ):
        conversations.blocks(reading(PINNED, short), short, ("thread", "index"), KEY)


# The fields of a record of the hand-written file, by the header's columns.
FIELDS = {
    "group": "g1",
    "thread": "t1",
    "index": "1",
    "text": "first line",
    "note": "n",
}


def record_of(fields: dict[str, str]) -> bytes:
    """The record line the fields make, plain cells in the header's order."""

    return ",".join(fields.values()).encode() + b"\n"


@pytest.mark.parametrize("column", COLUMNS)
def test_an_absent_payload_field_is_refused_and_an_empty_one_is_the_empty_string(
    column: str, tmp_path: Path
) -> None:
    """A field absent from a record, the record short of the header's width, is a refusal by the byte and never an empty cell; an empty cell is the empty string in the row, a key column's in its key and any other in its record, for the adapter to read."""

    absent = written(
        tmp_path / "absent",
        HEADER + record_of({k: v for k, v in FIELDS.items() if k != column}),
    )
    empty = written(tmp_path / "empty", HEADER + record_of({**FIELDS, column: ""}))

    with pytest.raises(
        RowShapeError, match=rf"^the record at byte {len(HEADER)} has 4 fields, not 5$"
    ):
        conversations.blocks(reading(PINNED, absent), absent, COLUMNS, KEY)

    [group] = conversations.blocks(reading(PINNED, empty), empty, COLUMNS, KEY)
    [row] = conversations.block_rows(
        reading(PINNED, group.location), group, COLUMNS, None, KEY
    )
    records = row[conversations.RECORDS]
    assert isinstance(records, list)
    held = row[conversations.KEY] if column in KEY else records[0]
    assert group.rows == 1
    assert isinstance(held, dict)
    assert held[column] == ""


def test_a_quoted_field_holding_a_literal_line_separator_parses_whole(
    tmp_path: Path,
) -> None:
    """Lines are split on the LF byte alone, so U+2028, U+2029 and U+0085 inside a quoted field, which str.splitlines would cut, stay in the field, and the csv module joins the field across the one physical LF it does hold."""

    text = b'"a\xe2\x80\xa8b\xe2\x80\xa9c\xc2\x85d\ne"'
    location = written(tmp_path, HEADER + b"g1,t1,1," + text + b",n\n")

    [group] = conversations.blocks(reading(PINNED, location), location, COLUMNS, KEY)
    [row] = conversations.block_rows(
        reading(PINNED, group.location), group, COLUMNS, None, KEY
    )

    assert group.rows == 1
    records = row[conversations.RECORDS]
    assert isinstance(records, list)
    first = records[0]
    assert isinstance(first, dict)
    assert first["text"] == "a\u2028b\u2029c\u0085d\ne"


@pytest.mark.parametrize(
    ("data", "line"),
    [
        (b"group,te\rxt,index,text,note\n" + LINES[1], "the header: malformed CSV"),
        (b"group,thread,index,text,note\rg1,t1,1,x,n\r", "the header: malformed CSV"),
        (b"group,thread,index,text,text\n" + LINES[1], "the header: column 5 repeats"),
    ],
    ids=[
        "a bare carriage return in a name",
        "a file of carriage returns alone",
        "a column named twice",
    ],
)
@pytest.mark.parametrize("by", ["blocks", "rows"])
def test_a_malformed_header_is_refused_as_the_header_never_as_the_parser_s_own_words(
    data: bytes, line: str, by: str, tmp_path: Path
) -> None:
    """A header the parser refuses, a bare carriage return in a name or a file of carriage returns alone, and a header naming a column twice are refused as the header by both reads, positioned, never with the parser's words or the file."""

    location = written(tmp_path, data)
    read: Callable[[], object] = lambda: conversations.blocks(
        reading(PINNED, location), location, COLUMNS, KEY
    )
    if by == "rows":
        group = RowGroup(location, 30, 1, 0)
        read = lambda: list(
            conversations.block_rows(
                reading(PINNED, group.location), group, COLUMNS, None, KEY
            )
        )

    with pytest.raises(RowShapeError, match=f"^{re.escape(line)}$") as refused:
        read()

    assert location not in str(refused.value)
    assert "new-line" not in str(refused.value)


def test_a_byte_order_mark_before_the_header_is_decoded_away_and_counted(
    tmp_path: Path,
) -> None:
    """A UTF-8 byte order mark opens the file as the set's own reader accepts it: the first name reads without it, and the first record's byte counts its three bytes."""

    bom = b"\xef\xbb\xbf"
    location = written(tmp_path, bom + HEADER + LINES[1])

    [group] = conversations.blocks(reading(PINNED, location), location, COLUMNS, KEY)
    [row] = conversations.block_rows(
        reading(PINNED, group.location), group, COLUMNS, None, KEY
    )

    assert (group.index, group.rows) == (len(bom) + len(HEADER), 1)
    assert row[conversations.KEY] == {"group": "g1", "thread": "t1"}


def test_a_record_ending_crlf_is_stripped_and_an_embedded_one_kept(
    tmp_path: Path,
) -> None:
    """A CRLF-terminated file reads as its fields without the terminator, and a CRLF inside a quoted field stays in the text, since the lines are split on the LF byte and the csv module reads the rest."""

    data = HEADER + b'g1,t1,1,"x\r\ny",n\r\ng1,t1,2,z,n\r\n'
    location = written(tmp_path, data)

    [group] = conversations.blocks(reading(PINNED, location), location, COLUMNS, KEY)
    [row] = conversations.block_rows(
        reading(PINNED, group.location), group, COLUMNS, None, KEY
    )

    assert (group.rows, group.bytes) == (1, len(data))
    assert row[conversations.RECORDS] == [
        {"index": "1", "text": "x\r\ny"},
        {"index": "2", "text": "z"},
    ]

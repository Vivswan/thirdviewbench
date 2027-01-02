"""The labels file read: a CSV one reader filled, one row per stored reply, refused by its line, column and kind, never by a cell's text."""

import csv
import hashlib
import io
import re
from pathlib import Path

from thirdviewbench.contracts.calibration_gate import (
    CELLS,
    CHECK_WORD,
    FACTS_COLUMN,
    OUTCOME_COLUMN,
    REPLY_COLUMN,
    SKIM_COLUMN,
    Cell,
    CheckKey,
    LabelsFile,
    LabelsRow,
)
from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.root import SOURCE_NAME
from thirdviewbench.readers.refused import FileRefusalError

# The header's fixed columns before the check columns; the outcome column closes it.
LEADING = (REPLY_COLUMN, SKIM_COLUMN, FACTS_COLUMN)

# The most digits a line's place takes in a check column's header: a check list is short, and a place of thousands of digits is no place.
PLACE_DIGITS = 4

# A check column's header: the word, the line's text hash, the resolved profile's hash and the line's place, colon-separated, the place with no leading zero and at most PLACE_DIGITS digits.
CHECK_HEADER = re.compile(
    rf"^{CHECK_WORD}:([0-9a-f]{{64}}):([0-9a-f]{{64}}):(0|[1-9][0-9]{{0,{PLACE_DIGITS - 1}}})$"
)

# A reply id as a cell may spell one: the contract's shape, so a cell outside it is refused by its column and never printed.
REPLY_ID = re.compile(rf"^{SOURCE_NAME}$")

# A cell's text to the Cell it is, for the type checker; a text outside the table is refused.
CELL_OF: dict[str, Cell] = {cell: cell for cell in CELLS}


class CalibrateError(FileRefusalError):
    """An input of the gate outside what it takes, said by the file or the flag, the place of the problem and the kind, never by a value from a file."""


def decoded(data: bytes) -> str:
    """The file's text.

    Raises:
        CalibrateError: the bytes are not UTF-8, said by the decoder's reason and the byte, never the bytes.
    """

    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        reason, start = error.reason, error.start
        refuse(CalibrateError(f"not UTF-8 text, {reason} at byte {start}"))


def csv_lines(text: str) -> list[list[str]]:
    """The file's lines as their cells, the header first.

    Raises:
        CalibrateError: a line the CSV reader refuses under the strict dialect, a quote inside a cell among them, by its number.
    """

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        return list(reader)
    except csv.Error:
        refuse(CalibrateError(f"line {reader.line_num}: no CSV"))


def check_key(column: int, header: str) -> CheckKey:
    """The key a check column's header carries, the column counted from one.

    Raises:
        CalibrateError: the header is no check column.
    """

    match = CHECK_HEADER.fullmatch(header)
    if match is None:
        raise CalibrateError(f"header: column {column} is no check column")

    return CheckKey(text_hash=match[1], profile_hash=match[2], place=int(match[3]))


def columns_of(header: list[str]) -> list[CheckKey]:
    """The check columns the header declares between the fixed ones, in order.

    Raises:
        CalibrateError: a fixed column missing or out of its place, a check column outside its shape, or a line keyed twice.
    """

    if len(header) <= len(LEADING):
        raise CalibrateError(
            f"header: fewer columns than {', '.join(LEADING)} and {OUTCOME_COLUMN}"
        )

    for column, name in enumerate(LEADING, 1):
        if header[column - 1] != name:
            raise CalibrateError(f"header: column {column} is not {name}")

    if header[-1] != OUTCOME_COLUMN:
        raise CalibrateError(f"header: the last column is not {OUTCOME_COLUMN}")

    first = len(LEADING) + 1
    keys = [check_key(column, text) for column, text in enumerate(header[3:-1], first)]
    seen: dict[str, int] = {}
    for column, key in enumerate(keys, first):
        if key.text_hash in seen:
            raise CalibrateError(
                f"header: column {column} keys the line column {seen[key.text_hash]} keys"
            )

        seen[key.text_hash] = column

    return keys


def cell_at(line: int, column: int, text: str) -> Cell:
    """The cell at the line and column, counted from one.

    Raises:
        CalibrateError: the text is outside yes, no and na.
    """

    cell = CELL_OF.get(text)
    if cell is None:
        raise CalibrateError(
            f"line {line}: column {column}: a cell outside {', '.join(CELLS[:-1])} and {CELLS[-1]}"
        )

    return cell


def row_of(line: int, cells: list[str], width: int) -> LabelsRow:
    """One line's row, the line counted from one.

    Raises:
        CalibrateError: another count of cells than the header's columns, a reply id outside its shape, or a cell outside yes, no and na.
    """

    if len(cells) != width:
        raise CalibrateError(f"line {line}: {len(cells)} cell(s), {width} wanted")

    if REPLY_ID.fullmatch(cells[0]) is None:
        raise CalibrateError(f"line {line}: column 1: no reply id")

    checks = [cell_at(line, column, text) for column, text in enumerate(cells[3:-1], 4)]

    return LabelsRow(
        reply=cells[0],
        skim=cell_at(line, 2, cells[1]),
        facts=cell_at(line, 3, cells[2]),
        checks=checks,
        outcome=cell_at(line, width, cells[-1]),
    )


def read_labels(path: Path) -> LabelsFile:
    """The labels file at `path`, read whole and held to its shape.

    Raises:
        OSError: the file cannot be read.
        CalibrateError: the file is not UTF-8 or CSV, its header is outside the shape, or a row is: another count of cells, no reply id, a cell outside yes, no and na, or a reply labeled twice; each by line, column and kind.
    """

    data = path.read_bytes()
    lines = csv_lines(decoded(data))
    if not lines:
        raise CalibrateError("header: missing")

    columns = columns_of(lines[0])
    rows: list[LabelsRow] = []
    seen: dict[str, int] = {}
    for line, cells in enumerate(lines[1:], 2):
        row = row_of(line, cells, len(lines[0]))
        if row.reply in seen:
            raise CalibrateError(
                f"line {line}: labels the reply line {seen[row.reply]} labels"
            )

        seen[row.reply] = line
        rows.append(row)

    return LabelsFile(
        columns=columns, rows=rows, sha256=hashlib.sha256(data).hexdigest()
    )

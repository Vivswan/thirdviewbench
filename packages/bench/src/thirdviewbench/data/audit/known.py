"""The known pairs of the keyword scan, read from a TSV, and the recall check: how many came back positive."""

import csv
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from thirdviewbench.contracts.audit import AuditRecord, Recall
from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.readers.refused import FileRefusalError, why

COLUMNS = ("session", "turn_idx", "turn_uuid8")


@dataclass(frozen=True)
class KnownPair:
    """One pair of the scan, by the session, the uuid prefix and the index its row carries. The row's other columns are never read."""

    session: str
    turn_idx: int | None
    turn_uuid8: str | None

    def matches(self, record: AuditRecord) -> bool:
        """Whether the record is this pair's turn: the session whole, then the uuid prefix when the row has one, else the turn index."""

        if record.session_id != self.session:
            return False

        if self.turn_uuid8 is not None:
            return record.uuid.startswith(self.turn_uuid8)

        return record.turn_index == self.turn_idx


def cell(row: Mapping[str, str | None], column: str) -> str:
    """The row's value under `column`, stripped. A row too short to reach the column reads as empty."""

    value = row.get(column)
    if value is None:
        return ""

    return value.strip()


def index_of(text: str, where: str) -> int | None:
    """The turn index a row carries, None for an empty cell. Anything but an integer is refused by its line."""

    if text == "":
        return None

    try:
        return int(text)
    except ValueError:
        refuse(FileRefusalError(f"{where}: turn_idx is not an integer"))


def pair_of(row: Mapping[str, str | None], where: str) -> KnownPair:
    """One row as a pair. A row with no session, or with neither turn field, is refused by its line."""

    session = cell(row, "session")
    turn_idx = cell(row, "turn_idx")
    turn_uuid8 = cell(row, "turn_uuid8")

    if session == "" or (turn_idx == "" and turn_uuid8 == ""):
        raise FileRefusalError(
            f"{where}: a known pair needs session and turn_idx or turn_uuid8"
        )

    return KnownPair(
        session=session,
        turn_idx=index_of(turn_idx, where),
        turn_uuid8=turn_uuid8 if turn_uuid8 != "" else None,
    )


def read_known(path: Path) -> list[KnownPair]:
    """The pairs of the TSV at `path`, in row order.

    Raises:
        FileRefusalError: the file cannot be read or is no UTF-8 text, the header lacks one of COLUMNS, or a row has no session, no turn field, or a turn_idx that is not an integer, each one line by the file's name, the line and the kind.
    """

    try:
        text = path.read_bytes().decode("utf-8")
    except OSError as error:
        refuse(FileRefusalError(f"{path.name}: {why(error)}"))
    except UnicodeDecodeError:
        refuse(FileRefusalError(f"{path.name}: not UTF-8 text"))

    rows = csv.DictReader(io.StringIO(text, newline=""), delimiter="\t")
    header = list(rows.fieldnames) if rows.fieldnames is not None else []
    missing = [column for column in COLUMNS if column not in header]
    if missing:
        raise FileRefusalError(
            f"{path.name}: the known pairs have no {', '.join(missing)} column"
        )

    return [pair_of(row, f"{path.name}:{rows.line_num}") for row in rows]


def recall_of(pairs: Sequence[KnownPair], records: Sequence[AuditRecord]) -> Recall:
    """The recall check over the records: the pairs some record matches, and of those the pairs a positive record matches."""

    seen = 0
    flagged = 0
    for pair in pairs:
        matched = [record for record in records if pair.matches(record)]
        if not matched:
            continue

        seen += 1
        if any(record.positive for record in matched):
            flagged += 1

    return Recall(known=len(pairs), seen=seen, positive=flagged)

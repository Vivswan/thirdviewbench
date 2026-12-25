"""The known pairs of the keyword scan, read from a TSV, and the recall check: how many came back positive."""

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from thirdviewbench.contracts.audit import AuditRecord, Recall

COLUMNS = ("session8", "turn_idx", "turn_uuid8")


@dataclass(frozen=True)
class KnownPair:
    """One pair of the scan, by the prefixes and the index its row carries. The row's other columns are never read."""

    session8: str
    turn_idx: int | None
    turn_uuid8: str | None

    def matches(self, record: AuditRecord) -> bool:
        """Whether the record is this pair's turn: the session prefix, then the uuid prefix when the row has one, else the turn index."""

        if not record.session_id.startswith(self.session8):
            return False

        if self.turn_uuid8 is not None:
            return record.uuid.startswith(self.turn_uuid8)

        return record.turn_index == self.turn_idx


def cell(row: dict[str, str | None], column: str) -> str:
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
        raise ValueError(f"{where}: turn_idx {text!r} is not an integer") from None


def pair_of(row: dict[str, str | None], where: str) -> KnownPair:
    """One row as a pair. A row with no session prefix, or with neither turn field, is refused by its line."""

    session8 = cell(row, "session8")
    turn_idx = cell(row, "turn_idx")
    turn_uuid8 = cell(row, "turn_uuid8")

    if session8 == "" or (turn_idx == "" and turn_uuid8 == ""):
        raise ValueError(
            f"{where}: a known pair needs session8 and turn_idx or turn_uuid8"
        )

    return KnownPair(
        session8=session8,
        turn_idx=index_of(turn_idx, where),
        turn_uuid8=turn_uuid8 if turn_uuid8 != "" else None,
    )


def read_known(path: Path) -> list[KnownPair]:
    """The pairs of the TSV at `path`, in row order.

    Raises:
        ValueError: the header lacks one of COLUMNS, or a row has no session prefix, no turn field, or a turn_idx that is not an integer.
    """

    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file, delimiter="\t")
        header = rows.fieldnames if rows.fieldnames is not None else []
        missing = [column for column in COLUMNS if column not in header]
        if missing:
            raise ValueError(
                f"{path}: the known pairs have no {', '.join(missing)} column"
            )

        return [pair_of(row, f"{path}:{rows.line_num}") for row in rows]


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

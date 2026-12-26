"""The units file: the turns under the reader's labels, read whole with the hash counts.json pins the file by."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from thirdviewbench.contracts.audit import ListedUnits
from thirdviewbench.contracts.calibration import Unit
from thirdviewbench.contracts.refusal import first_problem


@dataclass(frozen=True)
class UnitsFile:
    """The units file read whole: its units in file order, each listed once, and the file's sha256."""

    units: list[Unit]
    sha256: str

    def by_session(self) -> dict[str, set[str]]:
        """Per session id, the uuids listed."""

        by_session: dict[str, set[str]] = {}
        for unit in self.units:
            by_session.setdefault(unit.session, set()).add(unit.uuid)

        return by_session

    def listed(self) -> ListedUnits:
        """The file as counts.json records it."""

        return ListedUnits(sha256=self.sha256, count=len(self.units))


def read_units(path: Path) -> UnitsFile:
    """The units file at `path`, one unit per line, blank lines skipped.

    Raises:
        ValueError: the file is not UTF-8, named by its path, or a line is outside the contract or lists a unit a second time, named by its line.
    """

    content = path.read_bytes()
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: {error}") from error

    units: list[Unit] = []
    seen: set[tuple[str, str]] = set()
    # Split on newlines alone, as an editor counts lines: splitlines would break on a bare CR and shift the numbers.
    for number, line in enumerate(text.split("\n"), 1):
        if line.strip() == "":
            continue

        try:
            unit = Unit.model_validate_json(line)
        except ValidationError as error:
            raise ValueError(f"{path}:{number}: {first_problem(error)}") from error

        key = (unit.session, unit.uuid)
        if key in seen:
            raise ValueError(
                f"{path}:{number}: unit {unit.session} {unit.uuid} is listed twice"
            )

        seen.add(key)
        units.append(unit)

    return UnitsFile(units, hashlib.sha256(content).hexdigest())

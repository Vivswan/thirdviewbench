"""The relay patterns file --relay-patterns names, read whole before any log: its entries under the contract, the sha256 of its bytes, and the match each reader applies on the text it sees."""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.contracts.sessions import (
    FilePatterns,
    NoPatterns,
    RelayPattern,
    RelayPatternsFile,
)
from thirdviewbench.readers.json_line import JsonLineError, loaded_json
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.readers.strict_yaml import validated


class PatternsFile(NamedTuple):
    """The file as read: its path, which the worker is handed and no record carries, the sha256 of its bytes, which every record carries, and its entries."""

    path: Path
    sha256: str
    entries: tuple[RelayPattern, ...]

    @property
    def recorded(self) -> FilePatterns:
        """What a record says of the file: its sha256."""

        return FilePatterns(source="file", sha256=self.sha256)


def read_patterns(path: Path) -> PatternsFile:
    """The file at `path`, validated whole.

    Raises:
        OSError: the file cannot be read.
        FileRefusalError: the file is no JSON or is outside its contract, by the entry's position and the kind, never by an entry's text or the path.
    """

    data = path.read_bytes()
    try:
        entries = validated(loaded_json(data), RelayPatternsFile).root
    except (JsonLineError, RefusalError) as error:
        refuse(FileRefusalError(f"{error}"))

    return PatternsFile(path, hashlib.sha256(data).hexdigest(), tuple(entries))


def recorded_patterns(patterns: PatternsFile | None) -> FilePatterns | NoPatterns:
    """What a record says the relays were read under: the file by its sha256, or none when no file was given, the exact fact of such a run."""

    if patterns is None:
        return NoPatterns(source="none")

    return patterns.recorded


def matched(pattern: RelayPattern, low: str) -> bool:
    """Whether the pattern meets `low`, a text already lowercased: at its start, or anywhere in it."""

    text = pattern.text.lower()
    if pattern.match == "starts":
        return low.startswith(text)

    return text in low


def relayed(patterns: Sequence[RelayPattern], text: str) -> bool:
    """Whether any pattern meets the text, matched case-insensitively: the worker's trimmed whole text, or the scan's marked prefix."""

    low = text.lower()

    return any(matched(pattern, low) for pattern in patterns)

"""The generic adapter's identity over a walk's logs, the rule every reader of generic logs shares: growth is a prefix by record bytes in order, divergence under one session key a collision, named by positions and never by a file's name or hash."""

from collections.abc import Sequence

from thirdviewbench.readers.json_line import every_line_of

# How a collision is said, by the two logs' ordinals in the walk, the earlier one's filled in.
KEY_AGAIN = "the session key of log {ordinal} of the walk again, with other content"


def record_lines(data: bytes) -> list[bytes]:
    """A log's records as the prefix rule compares them: its lines in order, the empty line after a final line feed dropped, as every_line_of splits them."""

    return [line for _, line in every_line_of(data)]


def opens(shorter: Sequence[bytes], longer: Sequence[bytes]) -> bool:
    """Whether `shorter` opens `longer`: every record of the one is the other's at the same place, so the other is the same session grown, or the same."""

    return len(shorter) <= len(longer) and list(longer[: len(shorter)]) == list(shorter)


class Versions:
    """The generic session keys a walk met, each with the longest state's records and the ordinal of the log that first held it: decision 7's rule over a walk's logs.

    A log whose records open the held state's, or that the held state's open, is a version of
    one session, the longer the latest state, which the ledger keeps; a log under a held key of
    which neither opens the other is a collision, said by the two logs' ordinals.
    """

    def __init__(self) -> None:
        self.held: dict[str, tuple[int, list[bytes]]] = {}

    def met(self, key: str, lines: Sequence[bytes], ordinal: int) -> int | None:
        """The ordinal of the earlier log the log at `ordinal` collides with under `key`, None when the key is new or the log a version of the held state, which the longer of the two then is."""

        earlier = self.held.get(key)
        if earlier is None:
            self.held[key] = (ordinal, list(lines))
            return None

        held_ordinal, held_lines = earlier
        if not opens(held_lines, lines) and not opens(lines, held_lines):
            return held_ordinal

        if len(lines) > len(held_lines):
            self.held[key] = (held_ordinal, list(lines))

        return None


def collision(ordinal: int, earlier: int) -> str:
    """The refusal of the log at `ordinal` under the key of the log at `earlier`, by the two positions alone."""

    return f"log {ordinal} of the walk: {KEY_AGAIN.format(ordinal=earlier)}"

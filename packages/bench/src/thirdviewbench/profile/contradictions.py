"""The pairs of rule line ones that cannot both hold of one reader, a fixed table, and the refusal of a set whose members open with one: by the two members' names and the row's reason, never a line's text."""

from dataclasses import dataclass
from enum import Enum, auto

from thirdviewbench.contracts.root import Profile, short_form


class Reader(Enum):
    """A side of a row that reads the reader, not a line: one naming no condition, or one naming any."""

    GENERAL = auto()
    CONDITIONED = auto()


# A side of a row: the line one a member's rule opens with, or what its conditions say of the reader. A check line is a grading criterion, not a rule, so no row reads one.
type Side = str | Reader


def holds(side: Side, profile: Profile) -> bool:
    """Whether a profile holds a side: its rule opens with the line, or its conditions say what the side says of the reader."""

    if isinstance(side, Reader):
        return bool(profile.conditions) == (side is Reader.CONDITIONED)

    return short_form(profile.rule) == side


@dataclass(frozen=True)
class Contradiction:
    """Two sides that cannot both hold of one reader, and why, in the table's own words, which a refusal prints in place of the lines."""

    first: Side
    second: Side
    reason: str

    def between(self, one: Profile, other: Profile) -> bool:
        """Whether the two profiles hold the row's two sides, one each, either way round."""

        return (holds(self.first, one) and holds(self.second, other)) or (
            holds(self.second, one) and holds(self.first, other)
        )


# The sentence literals mirror the public profiles' opening sentences, which a test holds to the tier.
TABLE = (
    Contradiction(
        Reader.GENERAL,
        Reader.CONDITIONED,
        "a reader with no condition beside a reader with one",
    ),
    Contradiction(
        "Restate the question and give the background before the answer.",
        "Lead with the answer. Short sentences. Plain words. No filler.",
        "the background before the answer beside the answer first",
    ),
    Contradiction(
        "Restate the question and give the background before the answer.",
        "Put the most important information first, keep sentences and paragraphs short, use everyday words, and omit unneeded words.",
        "the background before the answer beside the most important information first",
    ),
)


class ContradictionError(Exception):
    """A set the join refuses: a member named again, by the name, or two members holding a row of the table, by the two names and the row's reason; one line each, never a line's text, the first line the message."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__(problems[0])
        self.problems = problems

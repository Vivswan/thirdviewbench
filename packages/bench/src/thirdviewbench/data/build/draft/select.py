"""The selection over a session's candidates: a candidate's score from one scorer's three probabilities and the mean over the scorers, the cosine similarity of two vectors, the walk from the best mean down, and the slots the kept queries fill."""

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from thirdviewbench.contracts.root import ModelRef, QueryKind

# What a candidate is for: a query of either kind, or a fact of a query.
Slot = QueryKind | Literal["fact"]


@dataclass(frozen=True)
class Candidate:
    """One text a drafter wrote: the text, who wrote it, and its slot."""

    text: str
    author: ModelRef
    slot: Slot


@dataclass(frozen=True)
class Scored:
    """A candidate with the scorers' verdicts and, once embedded, its vector.

    Attributes:
        candidate: the text and its author.
        score: the mean over the averaged scorers of each one's score, None where any of them declined the candidate.
        vector: the embedding, None until embedded, which a candidate under the floor never is.
        scores: every scorer's score by its id, the pilot scorers' beside the averaged ones', None where that scorer declined the candidate.
    """

    candidate: Candidate
    score: float | None
    vector: tuple[float, ...] | None = None
    scores: Mapping[str, float | None] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """The candidate's text."""

        return self.candidate.text


@dataclass
class Slots:
    """The kept queries and the runner-ups behind them, from one walk: the first `normal` candidates of the normal slot and the first `full` of the full-detail slot are kept, in walk order, and the rest of each slot waits its turn.

    Attributes:
        kept: the queries kept, in walk order.
        runners: per slot, the candidates behind the kept ones, in walk order.
    """

    kept: list[Scored] = field(default_factory=list)
    runners: dict[Slot, list[Scored]] = field(default_factory=dict)

    @classmethod
    def filled(cls, survivors: Sequence[Scored], normal: int, full: int) -> Slots:
        """The slots from the walk's survivors: `normal` of the normal slot and `full` of the full-detail slot kept."""

        room = {"normal": normal, "full_detail": full}
        slots = cls()
        for item in survivors:
            slot = item.candidate.slot
            if room.get(slot, 0) > 0:
                room[slot] -= 1
                slots.kept.append(item)
                continue

            slots.runners.setdefault(slot, []).append(item)

        return slots

    def replaced(self, dropped: Scored) -> Scored | None:
        """The next runner-up of the dropped query's slot, put in its place among the kept, or None when none is left, the dropped one gone either way."""

        place = next(index for index, item in enumerate(self.kept) if item is dropped)
        waiting = self.runners.get(dropped.candidate.slot, [])
        if not waiting:
            del self.kept[place]
            return None

        runner = waiting.pop(0)
        self.kept[place] = runner
        return runner


def score_of(entry: Mapping[str, float | None]) -> float | None:
    """One scorer's score of a candidate from its entry in the batch's reply: the least probability of yes over the questions, so a candidate fails on its weakest one.

    None where the scorer declined any question of it, null under that question in its reply.
    """

    scores = list(entry.values())
    if any(score is None for score in scores):
        return None

    return min(score for score in scores if score is not None)


def mean_of(scores: Sequence[float | None]) -> float | None:
    """The averaged scorers' mean, the score the walk reads, or None where any of them declined the candidate, which no mean stands for.

    The mean is exact, so three scores at the floor mean the floor: summed as floats, 0.7 three
    times over 3 comes out a hair under 0.7, and the candidate drops where two scorers keep it.
    """

    if not scores or any(score is None for score in scores):
        return None

    return statistics.mean(score for score in scores if score is not None)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """The cosine similarity of two vectors of one width, within -1 to 1, and 0 when either has no length."""

    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norms == 0:
        return 0.0

    # A unit vector's cosine with itself comes out a hair above one in floating point, which a threshold of one would read as a duplicate.
    return max(-1.0, min(1.0, dot / norms))


def at_or_above(item: Scored, floor: float) -> bool:
    """Whether the candidate's score is at or above the floor, the one reading of the floor, which the embedding and the walk share; one with no score, a scorer having declined it, is under it."""

    return item.score is not None and item.score >= floor


def above_floor(scored: Sequence[Scored], floor: float) -> list[Scored]:
    """The candidates at or above the floor, best score first, ties in input order."""

    passing = [item for item in scored if at_or_above(item, floor)]

    # sorted is stable, so equal scores keep the drafters' order.
    return sorted(passing, key=lambda item: -(item.score or 0))


def apart(item: Scored, kept: Sequence[Scored], similarity: float) -> bool:
    """Whether the candidate stands apart from every kept one: its similarity to each is at or under the threshold. One with no vector stands apart from nothing."""

    if item.vector is None:
        return False

    return all(
        other.vector is not None and cosine(item.vector, other.vector) <= similarity
        for other in kept
    )


def walked(scored: Sequence[Scored], floor: float, similarity: float) -> list[Scored]:
    """The walk from the best score down: a candidate at or above the floor is kept unless its similarity to one kept before it is above the threshold."""

    kept: list[Scored] = []
    for item in above_floor(scored, floor):
        if apart(item, kept, similarity):
            kept.append(item)

    return kept

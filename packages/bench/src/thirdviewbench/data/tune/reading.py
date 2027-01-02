"""A reading: the find call's probabilities on one split's labeled units.

One array per question, the overall and the loop's vocabulary's leaves, with the labels' truth
beside each; and what the scoring does to readings, the mean over runs, the inversion and the
lift of the gate's self-test.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from thirdviewbench.data.tune.constants import OVERALL, View


@dataclass(frozen=True)
class Reading:
    """The find call on one split: per unit, in the units file's order, the session, the truth per question and the probability per question, a refused, never asked or unrecorded answer at 0.0.

    Attributes:
        view: the call read.
        sessions: the session id per unit.
        uuids: the turn's uuid per unit.
        truth: per question, True where the labels say yes; the overall under OVERALL.
        probability: per question, the probability read, over the same units.
        answered: per question, True where a probability was read rather than scored 0.0 for want of one.
        prompts_sha256: the prompts file the run was asked under, by sha256; readings combine into one result under one prompts file alone.
    """

    view: View
    sessions: tuple[str, ...]
    uuids: tuple[str, ...]
    truth: dict[str, np.ndarray]
    probability: dict[str, np.ndarray]
    answered: dict[str, np.ndarray]
    prompts_sha256: str

    @property
    def units(self) -> int:
        """How many units the reading covers."""

        return len(self.sessions)

    @property
    def questions(self) -> tuple[str, ...]:
        """The questions read, the overall first."""

        return tuple(self.probability)

    def positives(self, question: str) -> int:
        """The units the labels say yes to on the question."""

        return int(self.truth[question].sum())

    def negatives(self) -> np.ndarray:
        """True per unit where the labels say the turn is no pushback."""

        return ~self.truth[OVERALL]


def same_units(readings: Sequence[Reading], what: str) -> None:
    """Refuse readings over different units, which no mean, pairing or bootstrap compares.

    Raises:
        ValueError: two readings differ in their sessions, uuids or truth.
    """

    first = readings[0]
    for other in readings[1:]:
        if other.view != first.view:
            raise ValueError(f"{what}: readings of {first.view} and {other.view}")

        if other.sessions != first.sessions or other.uuids != first.uuids:
            raise ValueError(f"{what}: readings of {first.view} over different units")

        for number, (question, truth) in enumerate(first.truth.items(), 1):
            if question not in other.truth or not np.array_equal(
                truth, other.truth[question]
            ):
                raise ValueError(
                    f"{what}: readings of {first.view} disagree on the truth of question "
                    f"{number}"
                )


def same_prompts(readings: Sequence[Reading], what: str) -> None:
    """Refuse readings asked under different prompts files, which no mean, pairing, KL or bootstrap combines into one result.

    Raises:
        ValueError: two readings name different prompts files, by the call and the view, never a hash.
    """

    first = readings[0]
    for other in readings[1:]:
        if other.prompts_sha256 != first.prompts_sha256:
            raise ValueError(
                f"{what}: readings of {first.view} asked under different prompts files"
            )


def comparable(readings: Sequence[Reading], what: str) -> None:
    """Refuse readings no combiner compares, at the combiner's entry: over different units, or asked under different prompts files; one reading or none compares trivially.

    Raises:
        ValueError: two readings differ in their view, sessions, uuids or truth, or name different prompts files, each by the call and the view, never a hash.
    """

    if len(readings) < 2:
        return

    same_units(readings, what)
    same_prompts(readings, what)


def with_probability(reading: Reading, probability: dict[str, np.ndarray]) -> Reading:
    """The reading with its probabilities replaced, units, truth, answered and prompts file as they were."""

    return Reading(
        view=reading.view,
        sessions=reading.sessions,
        uuids=reading.uuids,
        truth=reading.truth,
        probability=probability,
        answered=reading.answered,
        prompts_sha256=reading.prompts_sha256,
    )


def mean_of(readings: Sequence[Reading]) -> Reading:
    """The per-unit mean of the readings' probabilities, question by question, over the same units: the 2-run reading of a call whose runs differ.

    Raises:
        ValueError: no reading, readings over different units, or readings asked under different prompts files.
    """

    if not readings:
        raise ValueError("a mean reading needs a reading")

    comparable(readings, "mean")
    first = readings[0]
    probability = {
        question: np.mean(
            [reading.probability[question] for reading in readings], axis=0
        )
        for question in first.questions
    }
    answered = {
        question: np.all([reading.answered[question] for reading in readings], axis=0)
        for question in first.questions
    }

    return Reading(
        view=first.view,
        sessions=first.sessions,
        uuids=first.uuids,
        truth=first.truth,
        probability=probability,
        answered=answered,
        prompts_sha256=first.prompts_sha256,
    )


def inverted(reading: Reading) -> Reading:
    """The reading with every probability at one minus itself: the self-test's control that must be rejected."""

    return with_probability(
        reading, {question: 1.0 - p for question, p in reading.probability.items()}
    )


def lifted(reading: Reading, amount: float) -> Reading:
    """The reading with every positive's overall set `amount` above the highest negative's, capped at 1, and never lowered, the leaves as they were.

    The self-test's known-better candidate, which ranks every positive over every negative unless
    a negative already sits at 1.
    """

    overall = reading.probability[OVERALL].copy()
    positive = reading.truth[OVERALL]
    highest_negative = float(overall[~positive].max()) if (~positive).any() else 0.0
    floor = min(1.0, highest_negative + amount)
    overall[positive] = np.maximum(overall[positive], floor)

    return with_probability(reading, {**reading.probability, OVERALL: overall})

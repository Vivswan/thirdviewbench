"""The figures over one question's ranked probabilities, in NumPy alone.

The non-interpolated step-wise average precision, the precision and recall at a threshold, and
the Brier score, each over units that may carry an integer weight, as a cluster bootstrap's
resample does.
"""

import numpy as np


def weights_of(size: int, weight: np.ndarray | None) -> np.ndarray:
    """The unit weights as floats: ones where none were given."""

    if weight is None:
        return np.ones(size)

    return np.asarray(weight, dtype=float)


def average_precision(
    truth: np.ndarray, probability: np.ndarray, weight: np.ndarray | None = None
) -> float | None:
    """The average precision of the units ranked by probability, highest first, each distinct probability one step.

    The sum, over the steps holding a positive, of the step's positives over all positives times
    the precision after the step, clamped to [0, 1] so a sum of many perfect steps never reads
    over 1 by floating-point error. None when no unit is a positive.

    Args:
        truth: True per unit where the labels say yes.
        probability: the probability per unit, a refusal or a missing answer at 0.0 among them.
        weight: how many times each unit counts, None for once each; a unit at weight 0 is out of the ranking.

    Returns:
        The average precision, or None with no positive.
    """

    weight = weights_of(len(truth), weight)
    kept = weight > 0
    truth = np.asarray(truth, dtype=bool)[kept]
    probability = np.asarray(probability, dtype=float)[kept]
    weight = weight[kept]
    positives = float((weight * truth).sum())
    if positives == 0:
        return None

    order = np.argsort(-probability, kind="stable")
    ranked = probability[order]
    seen = np.cumsum(weight[order])
    found = np.cumsum((weight * truth)[order])

    ends = np.flatnonzero(np.append(ranked[1:] != ranked[:-1], True))
    found_at_end = found[ends]
    in_step = np.diff(np.concatenate(([0.0], found_at_end)))
    precision = found_at_end / seen[ends]

    return float(np.clip(np.sum(in_step / positives * precision), 0.0, 1.0))


def precision_recall_at(
    truth: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    weight: np.ndarray | None = None,
) -> tuple[float | None, float | None]:
    """The precision and the recall with every unit at or above the threshold read as yes.

    Returns:
        The precision, None when nothing reaches the threshold, and the recall, None when no unit is a positive.
    """

    truth = np.asarray(truth, dtype=bool)
    reached = np.asarray(probability, dtype=float) >= threshold
    weight = weights_of(truth.size, weight)
    hits = float((weight * (truth & reached)).sum())
    predicted = float((weight * reached).sum())
    positives = float((weight * truth).sum())

    precision = None if predicted == 0 else hits / predicted
    recall = None if positives == 0 else hits / positives

    return precision, recall


def brier(truth: np.ndarray, probability: np.ndarray) -> float | None:
    """The mean squared gap between each probability and its truth, None over no unit."""

    truth = np.asarray(truth, dtype=float)
    probability = np.asarray(probability, dtype=float)
    if truth.size == 0:
        return None

    return float(np.mean((probability - truth) ** 2))


def bernoulli_kl(
    new: np.ndarray, old: np.ndarray, low: float, high: float
) -> np.ndarray:
    """Per unit, the Bernoulli KL of the new probability from the old, both clipped to [low, high] first."""

    p = np.clip(np.asarray(new, dtype=float), low, high)
    q = np.clip(np.asarray(old, dtype=float), low, high)

    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

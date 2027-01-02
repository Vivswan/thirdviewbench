"""The paired session-cluster bootstrap.

Whole sessions of a split taken with replacement under a fixed seed, a resample with no positive
discarded and taken again, and inside each replicate one delta between two readings of the same
units, read as unit weights.
"""

from collections.abc import Callable, Sequence

import numpy as np

from thirdviewbench.contracts.tune.gate import Bootstrap
from thirdviewbench.data.tune.constants import RETAKE_FACTOR
from thirdviewbench.data.tune.util import TOLERANCE

# The central share of the deltas the record reports the edges of.
LOW_QUANTILE = 0.025
HIGH_QUANTILE = 0.975


def session_index(sessions: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """The distinct sessions in order of first appearance, and each unit's index among them."""

    distinct: dict[str, int] = {}
    index = np.array(
        [distinct.setdefault(session, len(distinct)) for session in sessions]
    )

    return list(distinct), index


def paired_bootstrap(
    sessions: Sequence[str],
    truth_overall: np.ndarray,
    delta_of: Callable[[np.ndarray], float | None],
    resamples: int,
    seed: int,
) -> Bootstrap:
    """The bootstrap of a delta over the split's sessions.

    Args:
        sessions: the session id per unit.
        truth_overall: True per unit where the labels say pushback.
        delta_of: the delta under a weight vector, each unit's count in the resample.
        resamples: how many resamples are kept, one at least.
        seed: the generator's seed.

    Returns:
        The share of deltas above zero beyond the tolerance, a delta within it a tie and never a win, their mean and central 95 percent, and how many resamples with no positive were taken again.

    Raises:
        ValueError: no unit, no positive, fewer than one resample, more retakes than the bound allows, or a replicate's delta undefined, which a resample with a positive never gives.
    """

    if len(sessions) == 0:
        raise ValueError("a bootstrap needs a unit")

    if resamples < 1:
        raise ValueError(f"a bootstrap keeps one resample at least, not {resamples}")

    truth = np.asarray(truth_overall, dtype=bool)
    if not truth.any():
        raise ValueError("a bootstrap needs a positive, and the split has none")

    distinct, index = session_index(sessions)
    generator = np.random.default_rng(seed)
    deltas = np.empty(resamples)
    retaken = 0
    kept = 0
    while kept < resamples:
        picked = generator.integers(0, len(distinct), size=len(distinct))
        weight = np.bincount(picked, minlength=len(distinct))[index]
        if (weight * truth).sum() == 0:
            retaken += 1
            if retaken > RETAKE_FACTOR * resamples:
                raise ValueError(
                    f"{retaken} resamples held no positive against {resamples} kept: the "
                    "split's positives sit in too few sessions to bootstrap"
                )

            continue

        delta = delta_of(weight)
        if delta is None:
            raise ValueError("a replicate with a positive has no delta")

        deltas[kept] = delta
        kept += 1

    return Bootstrap(
        resamples=resamples,
        seed=seed,
        sessions=len(distinct),
        retaken=retaken,
        probability_positive=float(np.mean(deltas > TOLERANCE)),
        mean_delta=float(deltas.mean()),
        low=float(np.quantile(deltas, LOW_QUANTILE)),
        high=float(np.quantile(deltas, HIGH_QUANTILE)),
    )

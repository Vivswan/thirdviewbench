"""The pair check's arithmetic over a store's embedding vectors: the rows' unit vectors, and the near-duplicate pairs among them or against another store's, one block at a time.

The rows themselves are read and written through data/store.py, the one reader of every table.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# The rows of one block the pair check holds against every vector at once: 256 rows by n vectors of float64 is 256 * n * 8 bytes, two megabytes per thousand sessions, never the n-by-n whole.
BLOCK_ROWS = 256


@dataclass(frozen=True)
class Pair:
    """Two vectors whose cosine passed the threshold, by their places in the arrays compared."""

    first: int
    second: int
    cosine: float


def unit_vectors(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    """The vectors as one float64 array, each scaled to unit norm, so a dot product is a cosine whatever the route sent.

    The file holds float32 coordinates; the arithmetic is float64, so a cosine that is exactly the
    threshold reads as not above it, and two equal vectors as one.
    """

    stacked = np.array([list(vector) for vector in vectors], dtype=np.float64)
    if len(vectors) == 0:
        return stacked.reshape(0, 0)

    norms = np.linalg.norm(stacked, axis=1, keepdims=True)
    return stacked / np.where(norms == 0, 1, norms)


def near_pairs(
    vectors: np.ndarray, others: np.ndarray | None, threshold: float
) -> list[Pair]:
    """Every pair whose cosine passes `threshold`: among `vectors` themselves, each pair once with the lower place first, or between `vectors` and `others` when given, one block of BLOCK_ROWS rows at a time."""

    against = vectors if others is None else others
    if len(vectors) == 0 or len(against) == 0:
        return []

    pairs = []
    for start in range(0, len(vectors), BLOCK_ROWS):
        block = vectors[start : start + BLOCK_ROWS]
        # Two unit vectors can multiply to a hair past one, so the cosine is held to [-1, 1] before any threshold reads it.
        cosines = np.clip(block @ against.T, -1.0, 1.0)
        for row, column in zip(*np.nonzero(cosines > threshold), strict=True):
            first = start + int(row)
            second = int(column)
            if others is None and second <= first:
                continue

            pairs.append(Pair(first, second, float(cosines[row, column])))

    return pairs

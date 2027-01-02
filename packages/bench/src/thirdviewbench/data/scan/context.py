"""The context figures: the context size of each failing reply, the sizes of every reply in the logs holding a kept pair, and each population's share past the scripts' line, strict for the failing replies and inclusive for the base rate."""

import statistics
from collections.abc import Sequence

from thirdviewbench.contracts.scan import Buckets, ContextReport, Distribution

# The bucket edges in tokens: under the first, from each to the next, from the last up.
EDGES = (100_000, 300_000, 600_000)

# The line a context size is read against: ctx.py counted a failing reply past it when above, baserate.py a reply when at or above.
LINE = 300_000


def buckets_of(sizes: Sequence[int]) -> Buckets:
    """The sizes counted into the four ranges."""

    under, middle, upper = EDGES

    return Buckets(
        under_100k=sum(1 for size in sizes if size < under),
        from_100k=sum(1 for size in sizes if under <= size < middle),
        from_300k=sum(1 for size in sizes if middle <= size < upper),
        from_600k=sum(1 for size in sizes if size >= upper),
    )


def distribution_of(sizes: Sequence[int]) -> Distribution:
    """The sizes as a distribution: their count, median and range, and the buckets; the figures over none are None."""

    if not sizes:
        return Distribution(
            replies=0, median=None, least=None, most=None, buckets=buckets_of(sizes)
        )

    return Distribution(
        replies=len(sizes),
        median=statistics.median(sizes),
        least=min(sizes),
        most=max(sizes),
        buckets=buckets_of(sizes),
    )


def share_over(sizes: Sequence[int]) -> float | None:
    """The share of the sizes above the line, the line itself below it, None over none."""

    if not sizes:
        return None

    return sum(1 for size in sizes if size > LINE) / len(sizes)


def share_from(sizes: Sequence[int]) -> float | None:
    """The share of the sizes at the line or above it, None over none."""

    if not sizes:
        return None

    return sum(1 for size in sizes if size >= LINE) / len(sizes)


def context_report(
    failing: Sequence[int], all_replies: Sequence[int], sessions: int
) -> ContextReport:
    """The context figures: the failing replies' sizes against every reply's in the logs that hold a kept pair."""

    return ContextReport(
        failing=distribution_of(failing),
        failing_over_300k=share_over(failing),
        sessions=sessions,
        all_replies=distribution_of(all_replies),
        all_replies_from_300k=share_from(all_replies),
    )

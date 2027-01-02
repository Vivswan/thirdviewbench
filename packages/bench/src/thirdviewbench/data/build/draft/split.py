"""The split of one pillar's target over its sources by relative weight with water-filling.

Each source's share of the target is in proportion to its weight, rounded by largest remainder to
the exact target; a source whose pool is short of its share gives all it has and the rest
water-fills the others by weight, under a cap of half the target on one source while another can
still take.

The weights are the registry's, one per entry, read here as data and never held as a constant.
The research pillar splits in two levels through the same function: the five domains by their
weights first, a domain's pool what its sources hold in it, then each domain's count over its
sources by weight, so a domain short of its share hands the rest to the others and a source
short of its share within a domain hands the rest to its neighbours there. The public dev
split's fixed counts never pass through here.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from pydantic import TypeAdapter, ValidationError

from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.contracts.root import (
    DOMAINS,
    Count,
    Domain,
    PillarShares,
    ResearchShares,
    Weight,
)
from thirdviewbench.readers.strict_yaml import validated

# The most of a split's target one set takes while another set is under its limit: half, the owner's cap on a single dataset.
CAP = Fraction(1, 2)

# A pool's two fields under the contracts' own forms: a weight positive and finite, a size a count; a boolean is neither.
# Every refusal below drops the contract's own exception from its chain, whose text carries the value refused.
WEIGHT = TypeAdapter(Weight)
SIZE = TypeAdapter(Count)


@dataclass(frozen=True)
class Pool:
    """What one set offers a split: its relative weight and the trajectories it can give."""

    weight: float
    size: int

    def __post_init__(self) -> None:
        """A weight is one under the contract's Weight, positive and finite, and a size a Count.

        Raises:
            ValueError: a weight at or under zero, infinite, not a number or a boolean, or a size under zero or a boolean.
        """

        try:
            WEIGHT.validate_python(self.weight)
        except ValidationError:
            refuse(ValueError("a weight is a positive number"))

        try:
            SIZE.validate_python(self.size)
        except ValidationError:
            refuse(ValueError("a size is a count"))


def apportioned(amount: int, weights: Mapping[str, Fraction]) -> dict[str, int]:
    """The amount over the sets in proportion to their weights, by largest remainder: each set the floor of its exact share, then one more each for the largest remainders until the amount is met, a tie going to the earlier set."""

    if not weights:
        return {}

    total = sum(weights.values())
    exact = {name: amount * weight / total for name, weight in weights.items()}
    counts = {name: int(share) for name, share in exact.items()}
    remainders = sorted(
        weights, key=lambda name: exact[name] - counts[name], reverse=True
    )
    for name in remainders[: amount - sum(counts.values())]:
        counts[name] += 1

    return counts


def filled(
    amount: int, pools: Mapping[str, Pool], limits: Mapping[str, int]
) -> dict[str, int]:
    """The water-filling of the amount over the sets under their limits.

    Every set under its limit takes its apportioned share of what the sets at their limits leave,
    and a set whose share passes its limit takes the limit and leaves the apportionment, until
    every share fits. The counts sum to the amount, or to the limits' sum when that is less.
    """

    counts = dict.fromkeys(pools, 0)
    fixed: set[str] = set()
    # The sets still taking, in the pools' order, so a tie in the rounding goes to the earlier set whatever the hash order.
    while taking := [name for name in pools if name not in fixed]:
        left = amount - sum(counts[name] for name in fixed)
        shares = apportioned(
            left, {name: Fraction(pools[name].weight) for name in taking}
        )
        over = [name for name in taking if shares[name] > limits[name]]
        if not over:
            for name in taking:
                counts[name] = shares[name]
            break

        for name in over:
            counts[name] = limits[name]
        fixed.update(over)

    return counts


def split(target: int, pools: Mapping[str, Pool]) -> dict[str, int]:
    """The counts chosen from each pool for the target, in the pools' order: by weight with water-filling, under the cap while a set under its limit remains, the cap yielding once every set is at its pool or the cap and the target is still short.

    The counts sum to the target, or to the pools' sizes together when they hold less.

    Raises:
        ValueError: a target under zero or a boolean.
    """

    try:
        SIZE.validate_python(target)
    except ValidationError:
        refuse(ValueError("a target is a count"))

    most = int(CAP * target)
    capped = {name: min(pool.size, most) for name, pool in pools.items()}
    first = filled(target, pools, capped)

    short = target - sum(first.values())
    if short == 0:
        return first

    room = {name: pool.size - first[name] for name, pool in pools.items()}
    more = filled(short, pools, room)

    return {name: first[name] + more[name] for name in pools}


def pillar_shares(pillar: str, target: int, pools: Mapping[str, Pool]) -> PillarShares:
    """A one-level pillar's split as tier.yaml records it: the counts chosen from the pools beside the weights used, under the record's contract.

    Raises:
        ValueError: a target under zero or a boolean, or a record the contract refuses, by the refusal's place and kind, never a name.
    """

    counts = split(target, pools)
    document = {
        "pillar": pillar,
        "target": target,
        "sources": {
            name: {"weight": pool.weight, "chosen": counts[name]}
            for name, pool in pools.items()
        },
    }

    return recorded(document, PillarShares)


def research_shares(
    target: int,
    domain_weights: Mapping[Domain, float],
    weights: Mapping[str, float],
    pools: Mapping[Domain, Mapping[str, int]],
) -> ResearchShares:
    """The research pillar's split as tier.yaml records it, the domains first, under the record's contract.

    The target goes over the five domains by their weights, each domain's pool what its sources
    hold in it; then each domain's count goes over its sources by their weights; the counts per
    source are summed over the domains beside the weights used.

    Raises:
        ValueError: a target under zero or a boolean, a source with a pool in a domain and no weight, by the domain and the pool's position, or a record the contract refuses, by the refusal's place and kind, never a name.
    """

    for domain in DOMAINS:
        for position, name in enumerate(pools[domain], 1):
            if name not in weights:
                raise ValueError(f"{domain}: pool {position}: a source with no weight")

    by_domain = split(
        target,
        {
            domain: Pool(domain_weights[domain], sum(pools[domain].values()))
            for domain in DOMAINS
        },
    )
    within = {
        domain: split(
            by_domain[domain],
            {name: Pool(weights[name], size) for name, size in pools[domain].items()},
        )
        for domain in DOMAINS
    }
    document = {
        "pillar": "research",
        "target": target,
        "sources": {
            name: {
                "weight": weight,
                "chosen": sum(within[domain].get(name, 0) for domain in DOMAINS),
            }
            for name, weight in weights.items()
        },
        "domains": {
            domain: {"weight": domain_weights[domain], "chosen": within[domain]}
            for domain in DOMAINS
        },
    }

    return recorded(document, ResearchShares)


def recorded[Record: PillarShares | ResearchShares](
    document: dict[str, object], record: type[Record]
) -> Record:
    """The split's document under its record's contract through the refusal renderer, so a key outside the contract is refused by its place and the contract's words and never by its text.

    Raises:
        ValueError: the record refused, by place and kind.
    """

    try:
        return validated(document, record)
    except RefusalError as error:
        refuse(ValueError(f"a split outside its record: {error}"))

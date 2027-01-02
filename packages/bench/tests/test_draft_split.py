"""The split of a pillar's target by relative weight with water-filling, pinned by property over generated targets, weights and pools, and by hand under the owner's weights with example names in place of the datasets.

The properties: the counts sum to the target, or to the pools together when they hold less, and
no count passes its pool; no set passes the cap of half the target while the capped pools can
fill it, and once they cannot, every set is at its capped limit before any takes more; a set
under its limit is as full per weight as any other, to one unit each, so no set is left under
its share while another gives less; the largest-remainder rounding meets the amount exactly with
every count within one of its exact share; the split is a function of its inputs, in the pools'
order. The research split goes through the same function twice. The worked examples are the
owner's weights at the private target, each count checked by hand in its comment.
"""

import math
import traceback
from collections.abc import Callable
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from thirdviewbench.contracts.root import ResearchShares
from thirdviewbench.data.build.draft.split import (
    CAP,
    Pool,
    apportioned,
    pillar_shares,
    research_shares,
    split,
)

# The sets a generated split names, by example name in a fixed order.
NAMES = tuple(f"example-{letter}" for letter in "abcdefgh")

# The owner's three tiers, and any positive weight beside them, so the arithmetic is pinned past the table.
TIERS = st.sampled_from([0.5, 1.0, 2.0])
ANY_WEIGHT = st.one_of(TIERS, st.floats(min_value=0.1, max_value=16.0))

# Up to eight pools, each a weight and a size, under a target up to 500.
POOLS = st.lists(st.tuples(ANY_WEIGHT, st.integers(0, 400)), max_size=8).map(
    lambda items: {NAMES[i]: Pool(w, s) for i, (w, s) in enumerate(items)}
)
TARGETS = st.integers(0, 500)

# The research pillar's five domains at equal weight, the owner's first level.
EQUAL_DOMAINS = dict.fromkeys(("ml", "cs", "physics", "chemistry", "biology"), 1.0)

# A pool no split exhausts at the private target.
DEEP = 10_000

# The five domains with no pool in any, the research split's input with nothing to share.
NO_POOLS = {domain: {} for domain in EQUAL_DOMAINS}

# A path-shaped key no record admits and no line may carry.
PLANTED_KEY = "/example-marker/file"

# The coding pillar at the owner's weights, 2, 2, 1, 1 and 0.5 by example name, every pool deep.
CODING = {
    "deepswe-leaderboard": Pool(2.0, DEEP),
    "example-swe-b": Pool(2.0, DEEP),
    "example-swe-c": Pool(1.0, DEEP),
    "example-swe-d": Pool(1.0, DEEP),
    "example-cli": Pool(0.5, DEEP),
}


def fill(count: int, weight: float) -> Fraction:
    """A set's fill per unit of weight, exact."""

    return Fraction(count) / Fraction(weight)


def slack(a: float, b: float) -> Fraction:
    """The rounding slack two sets' fills may differ by: one count each."""

    return 1 / Fraction(a) + 1 / Fraction(b)


def levelled(
    counts: dict[str, int], pools: dict[str, Pool], limits: dict[str, int]
) -> None:
    """Assert the water-fill invariant: a set under its limit is as full per weight as any other set, to the rounding slack, so no set is left under its share while another gives less than its share."""

    for name, pool in pools.items():
        if counts[name] >= limits[name]:
            continue

        for other, theirs in pools.items():
            assert fill(counts[other], theirs.weight) <= fill(
                counts[name], pool.weight
            ) + slack(pool.weight, theirs.weight), (name, other)


@given(TARGETS, POOLS)
def test_the_counts_sum_to_the_target_or_to_the_pools_and_none_passes_its_pool(
    target: int, pools: dict[str, Pool]
) -> None:
    """The sum identity: what is chosen is the target, or everything when the pools hold less, and no pool gives more than it has."""

    counts = split(target, pools)

    assert sum(counts.values()) == min(target, sum(p.size for p in pools.values()))
    assert all(0 <= counts[name] <= pool.size for name, pool in pools.items())
    assert list(counts) == list(pools)


@given(TARGETS, POOLS)
def test_no_set_passes_the_cap_while_the_capped_pools_fill_the_target(
    target: int, pools: dict[str, Pool]
) -> None:
    """The cap: at most half the target to one set while the sets under their pools and the cap together can still fill the target; once they cannot, every set stands at its capped limit before any takes more."""

    most = int(CAP * target)
    capped = {name: min(pool.size, most) for name, pool in pools.items()}

    counts = split(target, pools)

    if sum(capped.values()) >= target:
        assert all(count <= most for count in counts.values())
    else:
        assert all(counts[name] >= capped[name] for name in pools)


@given(TARGETS, POOLS)
def test_a_set_under_its_limit_is_as_full_per_weight_as_any_other(
    target: int, pools: dict[str, Pool]
) -> None:
    """The water-fill invariant: no set under its pool and the cap is left under its share while another gives less than its share, in each of the two regimes, the cap holding and the cap yielded."""

    most = int(CAP * target)
    capped = {name: min(pool.size, most) for name, pool in pools.items()}

    counts = split(target, pools)

    if sum(capped.values()) >= target:
        levelled(counts, pools, capped)
        return

    more = {name: counts[name] - capped[name] for name in pools}
    room = {name: pool.size - capped[name] for name, pool in pools.items()}
    levelled(more, pools, room)


@given(
    st.integers(0, 1000),
    st.lists(ANY_WEIGHT, min_size=1, max_size=8).map(
        lambda ws: {NAMES[i]: Fraction(w) for i, w in enumerate(ws)}
    ),
)
def test_largest_remainder_meets_the_amount_with_every_count_within_one_of_its_share(
    amount: int, weights: dict[str, Fraction]
) -> None:
    """The rounding: the counts sum to the amount exactly, each is the floor or the ceiling of its exact share, and a tie in the remainders goes to the earlier set, so two sets of one weight never round up in the later set's favour."""

    counts = apportioned(amount, weights)

    total = sum(weights.values())
    assert sum(counts.values()) == amount
    for name, weight in weights.items():
        exact = amount * weight / total
        assert int(exact) <= counts[name] <= int(exact) + 1

    alike = [name for name, weight in weights.items() if weight == weights[NAMES[0]]]
    rounded_up = [counts[name] - int(amount * weights[name] / total) for name in alike]
    assert rounded_up == sorted(rounded_up, reverse=True)


@given(TARGETS, POOLS)
def test_the_split_is_a_function_of_its_inputs(
    target: int, pools: dict[str, Pool]
) -> None:
    """Two splits of one input are one split, so a second split over the same inputs reproduces the first."""

    assert split(target, pools) == split(target, pools)


def test_the_coding_pillar_at_the_private_target_under_the_locked_weights() -> None:
    """Hand count: the weights sum to 6.5, so the exact shares of 300 are 92.31, 92.31, 46.15, 46.15 and 23.08; the floors sum to 299 and the one unit left goes to the first of the two largest remainders."""

    assert split(300, CODING) == {
        "deepswe-leaderboard": 93,
        "example-swe-b": 92,
        "example-swe-c": 46,
        "example-swe-d": 46,
        "example-cli": 23,
    }


def test_the_chat_pillar_with_one_pool_short_fills_the_others_under_the_cap() -> None:
    """Hand count: thoughttrace holds 20 of its 109.09 share.

    So 280 water-fills example-chat-a, example-chat-c and example-chat-d at 2, 1 and 0.5, which gives example-chat-a 160, over the cap of 150; at 150 the 130 left split 86.67 and 43.33 between the two.
    """

    chat = {
        "example-chat-a": Pool(2.0, DEEP),
        "thoughttrace": Pool(2.0, 20),
        "example-chat-c": Pool(1.0, DEEP),
        "example-chat-d": Pool(0.5, DEEP),
    }

    assert split(300, chat) == {
        "example-chat-a": 150,
        "thoughttrace": 20,
        "example-chat-c": 87,
        "example-chat-d": 43,
    }


def test_the_data_pillar_with_one_pool_short_gives_the_rest_by_weight() -> None:
    """Hand count: the shares of 300 at 2, 2 and 1 are 120, 120 and 60; example-data-a holds 100, and the 200 left split 133.33 and 66.67 between example-data-b and wmo-dabstep."""

    data = {
        "example-data-a": Pool(2.0, 100),
        "example-data-b": Pool(2.0, DEEP),
        "wmo-dabstep": Pool(1.0, DEEP),
    }

    assert split(300, data) == {
        "example-data-a": 100,
        "example-data-b": 133,
        "wmo-dabstep": 67,
    }


def test_the_cap_yields_once_no_other_set_can_take() -> None:
    """Hand count at a domain's 60: example-physics-a at 2.0 and example-physics-b at 0.5 share 48 and 12; the second holds 10, the first is capped at 30, and with no set left under its limit the 20 short go to example-physics-a, which alone has room."""

    physics = {"example-physics-a": Pool(2.0, DEEP), "example-physics-b": Pool(0.5, 10)}

    assert split(60, physics) == {"example-physics-a": 50, "example-physics-b": 10}


def test_two_deep_sets_meet_at_the_cap_whatever_their_weights() -> None:
    """Hand count at a domain's 60: example-cs-a at 2.0 and example-cs-b at 0.5 share 48 and 12; the first is capped at 30, and the 30 left are within example-cs-b's pool and the cap."""

    cs = {"example-cs-a": Pool(2.0, DEEP), "example-cs-b": Pool(0.5, DEEP)}

    assert split(60, cs) == {"example-cs-a": 30, "example-cs-b": 30}


def test_the_research_pillar_splits_the_domains_first_then_each_domain_by_weight() -> (
    None
):
    """Hand count at 300: chemistry holds 25 in all, so the 275 left go to the other four domains at 68.75 each, the first three rounding up to 69.

    In ml at 69 the weights 2, 2, 1 and 0.5 share 25.09, 25.09, 12.55 and 6.27, the floors sum to
    68 and the largest remainder, example-ml-c's, rounds up; biology's two at 2.0 meet
    at 34 each, half of 68. The record sums each source over the domains, leaves a source out of
    a domain it has no run in, and validates under the contract.
    """

    weights = {
        "example-ml-a": 2.0,
        "posttrainbench": 2.0,
        "example-ml-c": 1.0,
        "example-ml-d": 0.5,
        "example-nature": 2.0,
        "example-bio": 2.0,
        "example-physics-a": 2.0,
        "example-cs-a": 2.0,
    }
    pools = {
        "ml": {
            "example-ml-a": DEEP,
            "posttrainbench": DEEP,
            "example-ml-c": DEEP,
            "example-ml-d": DEEP,
        },
        "cs": {"example-cs-a": DEEP},
        "physics": {"example-physics-a": DEEP},
        "chemistry": {"example-nature": 25},
        "biology": {"example-bio": DEEP, "example-nature": DEEP},
    }

    shares = research_shares(300, EQUAL_DOMAINS, weights, pools)

    assert {d: sum(s.chosen.values()) for d, s in shares.domains.items()} == {
        "ml": 69,
        "cs": 69,
        "physics": 69,
        "chemistry": 25,
        "biology": 68,
    }
    assert shares.domains["ml"].chosen == {
        "example-ml-a": 25,
        "posttrainbench": 25,
        "example-ml-c": 13,
        "example-ml-d": 6,
    }
    assert shares.domains["biology"].chosen == {"example-bio": 34, "example-nature": 34}
    assert shares.sources["example-nature"].chosen == 25 + 34
    assert shares.sources["example-nature"].weight == 2.0
    assert "example-nature" not in shares.domains["ml"].chosen
    assert sum(s.chosen for s in shares.sources.values()) == 300
    assert ResearchShares.model_validate(shares.model_dump()) == shares


def test_a_shortfall_in_one_domain_is_shared_by_the_others_through_the_same_function() -> (
    None
):
    """The research split is the one function twice: the domains' counts are split(target, each domain's pool and weight), and each domain's counts are split(its count, its sources)."""

    weights = {"example-a": 2.0, "example-b": 0.5}
    pools = {
        "ml": {"example-a": 7, "example-b": 3},
        "cs": {"example-a": 50},
        "physics": {},
        "chemistry": {"example-b": 50},
        "biology": {"example-a": 50, "example-b": 50},
    }

    shares = research_shares(100, EQUAL_DOMAINS, weights, pools)

    by_domain = split(
        100, {d: Pool(1.0, sum(pools[d].values())) for d in EQUAL_DOMAINS}
    )
    assert {d: sum(s.chosen.values()) for d, s in shares.domains.items()} == by_domain
    for domain, share in shares.domains.items():
        assert share.chosen == split(
            by_domain[domain],
            {n: Pool(weights[n], s) for n, s in pools[domain].items()},
        )


def test_a_one_level_pillars_record_carries_the_weights_used_beside_the_counts() -> (
    None
):
    """The record tier.yaml carries is the split's own counts with each source's weight as the pools gave it, and it validates under the contract."""

    shares = pillar_shares("coding", 300, CODING)

    assert shares.pillar == "coding"
    assert {n: s.chosen for n, s in shares.sources.items()} == split(300, CODING)
    assert {n: s.weight for n, s in shares.sources.items()} == {
        n: p.weight for n, p in CODING.items()
    }


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Pool(0, 3), "a weight is a positive number"),
        (lambda: Pool(-1.0, 3), "a weight is a positive number"),
        (lambda: Pool(math.inf, 3), "a weight is a positive number"),
        (lambda: Pool(math.nan, 3), "a weight is a positive number"),
        (lambda: Pool(True, 3), "a weight is a positive number"),
        (lambda: Pool(1.0, -1), "a size is a count"),
        (lambda: Pool(1.0, True), "a size is a count"),
        (lambda: split(-1, {}), "a target is a count"),
        (lambda: split(True, {}), "a target is a count"),
        (
            lambda: research_shares(
                10,
                EQUAL_DOMAINS,
                {"example-a": 1.0},
                {**NO_POOLS, "cs": {"example-b": 4}},
            ),
            "cs: pool 1: a source with no weight",
        ),
        (
            lambda: pillar_shares("coding", 1, {PLANTED_KEY: Pool(1.0, 1)}),
            r"a split outside its record: sources key 1 of 1, \[key\]: .*",
        ),
        (
            lambda: research_shares(
                1,
                EQUAL_DOMAINS,
                {PLANTED_KEY: 1.0},
                {**NO_POOLS, "ml": {PLANTED_KEY: 1}},
            ),
            r"a split outside its record: sources key 1 of 1, \[key\]: .*",
        ),
        (lambda: split(PLANTED_KEY, {}), "a target is a count"),
        (lambda: Pool(PLANTED_KEY, 1), "a weight is a positive number"),
        (lambda: Pool(1.0, PLANTED_KEY), "a size is a count"),
    ],
    ids=[
        "a weight of zero",
        "a negative weight",
        "an infinite weight",
        "a weight that is not a number",
        "a boolean weight",
        "a negative size",
        "a boolean size",
        "a negative target",
        "a boolean target",
        "a pooled source with no weight",
        "a path-shaped key in a one-level record",
        "a path-shaped key in a research record",
        "a path-shaped target",
        "a path-shaped weight",
        "a path-shaped size",
    ],
)
def test_a_pool_or_a_target_outside_its_form_is_refused_at_the_door(
    make: Callable[[], object], message: str
) -> None:
    """A weight outside the contract's form, a size or a target under zero, a pooled source with no weight, a key outside the record's contract: refused by fixed words and positions, never a value or a name in the line.

    An infinite weight once reached the Fraction arithmetic and died there with an OverflowError,
    a path-shaped key once reached a raw pydantic error carrying the key's text, and a chained
    cause once printed the refused value in the traceback.
    """

    with pytest.raises(ValueError, match=f"^{message}$") as refused:
        make()

    # The whole chain as an uncaught traceback would print it: the contract's own exception, whose text carries the value, is dropped from it.
    printed = "".join(traceback.format_exception(refused.value))
    assert PLANTED_KEY not in printed
    assert "input_value" not in printed

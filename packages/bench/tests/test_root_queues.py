"""The queue builder over hand-built candidates and a hand-written staging.

The order is a function of the inputs alone, whatever order they arrive in; the check report's
dropped sessions are in no queue, read with their tier in both directions of a cross-tier pair,
and the public member stays; the traversal starts at the top rank and goes farthest-first with
the rank as the tie-break; each source's share of the quota fills the head; the artifact the
command writes validates under its contract, whose rules refuse by place and kind; and the
report, the staging and the shortlist are refused by position and kind, never a value.
"""

import errno
import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import get_args

import pytest
from helpers.root import message as lean_message
from helpers.root import session_row
from helpers.sources_dir import written_dir
from helpers.survey import CHATS, ISSUES, SCORED
from hypothesis import given
from hypothesis import strategies as st

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.build import CheckReport, LeftOut, Queue, Queues
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import Pillar
from thirdviewbench.contracts.store import (
    EMBEDDINGS_FILE,
    SESSIONS_FILE,
    EmbeddingRow,
    SessionRow,
)
from thirdviewbench.contracts.survey.run import PER_RUN
from thirdviewbench.data.build.hashes import session_id_of
from thirdviewbench.data.build.queues import (
    QUOTAS,
    Candidate,
    Dropped,
    Options,
    QueuesError,
    queues_of,
    read_report,
    traversal,
    written,
)
from thirdviewbench.data.store import (
    EMBEDDINGS_TABLE,
    SESSIONS_TABLE,
    read_rows,
    write_rows,
)
from thirdviewbench.data.survey.sources.records import Origin, agentic_source
from thirdviewbench.data.survey.sources.registry import DOMAIN_WEIGHTS, SOURCES
from thirdviewbench.readers.strict_yaml import refusal, validated

DATA = Path(__file__).resolve().parent / "data" / "survey"

# The embedding model every hand-written vector is filed under.
MODEL = "fast:example-embedding"

# The five public dev sources, whose pinned survey folders the end-to-end staging reads.
PUBLIC = (
    "deepswe-leaderboard",
    "posttrainbench",
    "wmo-dabstep",
    "dr-tulu",
    "thoughttrace",
)

# The example sources as private-tier sources: the helpers' hand-made adapters under another registry's origin.
PRIVATE_DIR = Origin("example-dir", None)
EXAMPLES = {
    source.name: replace(source, origin=PRIVATE_DIR)
    for source in (ISSUES, SCORED, CHATS)
}

# A hand-written check report over the private staging dropping nothing, its cosine check run.
EMPTY_REPORT = {
    "root": "/example/staging/private",
    "tier": "private",
    "phase": "sessions",
    "near_duplicate": 0.9,
    "pairs_checked": True,
    "dropped": [],
}

# The quotas the library tests run under: a public coding bucket of 2, a private coding bucket of 4, a private research pillar of 10.
QUOTAS_SMALL = {
    ("public", "coding"): 2,
    ("private", "coding"): 4,
    ("private", "research"): 10,
}

# A session no queue may hold, by reference, in the check report's two forms.
NOBODY = Dropped(frozenset(), {})


def candidate(
    source: str,
    order: int,
    rank: int,
    vector: tuple[float, ...],
    tier: str = "private",
    pillar: str = "coding",
    domain: str | None = None,
) -> Candidate:
    """One hand-built candidate whose session id is the hash of its source and rank, so two differ exactly when their source or rank does."""

    return Candidate(
        source,
        order,
        session_id_of(f"{source}:{rank}".encode()),
        rank,
        tier,
        pillar,
        domain,
        vector,
    )


# A private coding bucket of two sources at the owner's weights 2.0 and 1.0: four of one, three of the other, in a plane, and a public source of two.
CODING = {"example-swe": 2.0, "example-cli": 1.0}
CANDIDATES = [
    candidate("example-swe", 0, 1, (1.0, 0.0, 0.0)),
    candidate("example-swe", 0, 2, (0.9, 0.1, 0.0)),
    candidate("example-swe", 0, 3, (0.0, 1.0, 0.0)),
    candidate("example-swe", 0, 4, (0.0, 0.0, 1.0)),
    candidate("example-cli", 1, 1, (0.0, -1.0, 0.0)),
    candidate("example-cli", 1, 2, (1.0, 0.0, 0.0)),
    candidate("example-cli", 1, 3, (-1.0, 0.0, 0.0)),
    candidate("example-public", 2, 1, (0.5, 0.5, 0.0), tier="public"),
    candidate("example-public", 2, 2, (0.0, 0.5, 0.5), tier="public"),
]


def one(source: str, rank: int) -> Candidate:
    """The hand-built candidate of the source at the rank."""

    return next(c for c in CANDIDATES if c.source == source and c.rank == rank)


def sources_of(weights: dict[str, float]) -> dict[str, object]:
    """Private-tier sources of the coding pillar under the weights, and the public example beside them."""

    sources = {
        name: replace(ISSUES, name=name, origin=PRIVATE_DIR, weight=weight)
        for name, weight in weights.items()
    }
    sources["example-public"] = replace(ISSUES, name="example-public", weight=2.0)

    return sources


def dropped_of(*candidates: Candidate) -> Dropped:
    """What a check report drops, in memory: the candidates by reference."""

    return Dropped(frozenset(c.reference for c in candidates), {"private": "1" * 64})


def report_of(root: str, *dropped: tuple[str, str]) -> dict[str, object]:
    """A check report over the root dropping each (session reference, kept reference) pair, as JSON."""

    return CheckReport.model_validate(
        {
            **EMPTY_REPORT,
            "root": root,
            "tier": root.rsplit("/", 1)[-1],
            "dropped": [
                {
                    "session": session,
                    "kept": kept,
                    "model": MODEL,
                    "cosine": 0.95,
                }
                for session, kept in dropped
            ],
        }
    ).model_dump()


def items_of(queues: list[Queue], bucket: str) -> list[tuple[str, int]]:
    """The queue of the bucket as (source, rank) pairs in order."""

    (queue,) = [queue for queue in queues if queue.id == bucket]

    return [(item.source, item.rank) for item in queue.items]


def test_the_traversal_starts_at_the_top_rank_and_goes_farthest_first_with_the_rank_as_tie_break() -> (
    None
):
    """Hand trace over the coding candidates with every share open: swe rank 1 first, then the farthest from it, cli rank 3 at cosine -1.

    Then the farthest from both, where cli 1, swe 3 and swe 4 stand at 0 and the tie goes to cli
    1, first by place; then swe 3 over swe 4 by place; then swe 4; and last the two near swe 1,
    swe 2 at 0.994 before cli 2, the equal vector, at 1.
    """

    survivors = sorted(
        (c for c in CANDIDATES if c.tier == "private"), key=lambda c: c.place
    )
    shares = {"example-swe": 4, "example-cli": 3}

    order = traversal(survivors, shares)

    assert [(survivors[i].source, survivors[i].rank) for i in order] == [
        ("example-swe", 1),
        ("example-cli", 3),
        ("example-cli", 1),
        ("example-swe", 3),
        ("example-swe", 4),
        ("example-swe", 2),
        ("example-cli", 2),
    ]


def test_each_source_is_eligible_while_under_its_share_and_the_rest_follow() -> None:
    """With a quota of 4 over pools of 4 and 3 at weights 2 and 1, the cap of half the quota holds each source to 2, so the head holds two swe and two cli in traversal order, cli 1 taken while swe 3 waits at the same distance, and the tail the rest."""

    queues, _ = queues_of(
        CANDIDATES, NOBODY, sources_of(CODING), QUOTAS_SMALL, DOMAIN_WEIGHTS
    )

    (coding,) = [q for q in queues if q.id == "private/coding"]
    assert {n: s.chosen for n, s in coding.shares.items()} == {
        "example-swe": 2,
        "example-cli": 2,
    }
    head = [(item.source, item.rank) for item in coding.items[:4]]
    assert head == [
        ("example-swe", 1),
        ("example-cli", 3),
        ("example-cli", 1),
        ("example-swe", 3),
    ]
    assert [(item.source, item.rank) for item in coding.items[4:]] == [
        ("example-swe", 4),
        ("example-swe", 2),
        ("example-cli", 2),
    ]
    assert coding.dropped == 0


@given(st.permutations(CANDIDATES))
def test_the_queues_are_a_function_of_the_inputs_whatever_order_they_arrive_in(
    permuted: list[Candidate],
) -> None:
    """Determinism: the same candidates in any order give the same queues byte for byte, and every queue is a permutation of its bucket's survivors."""

    sources = sources_of(CODING)
    first, _ = queues_of(CANDIDATES, NOBODY, sources, QUOTAS_SMALL, DOMAIN_WEIGHTS)

    again, _ = queues_of(permuted, NOBODY, sources, QUOTAS_SMALL, DOMAIN_WEIGHTS)

    assert [q.model_dump_json() for q in again] == [q.model_dump_json() for q in first]
    for queue in again:
        survivors = sorted(
            (c.source, c.session_sha256)
            for c in CANDIDATES
            if c.bucket == (queue.tier, queue.pillar, queue.domain)
        )
        assert sorted((i.source, i.session_sha256) for i in queue.items) == survivors


def test_the_dropped_sessions_are_in_no_queue_and_the_public_member_of_a_cross_tier_pair_stays() -> (
    None
):
    """Dropping swe rank 2 within the tier and cli rank 2 against the public tier's rank 1 leaves both out of the private queue, counted, with the public item still queued, and the shares split over the five left under the cap."""

    dropped = dropped_of(one("example-swe", 2), one("example-cli", 2))

    queues, _ = queues_of(
        CANDIDATES, dropped, sources_of(CODING), QUOTAS_SMALL, DOMAIN_WEIGHTS
    )

    coding = items_of(queues, "private/coding")
    assert ("example-swe", 2) not in coding
    assert ("example-cli", 2) not in coding
    assert len(coding) == 5
    (private,) = [q for q in queues if q.id == "private/coding"]
    assert private.dropped == 2
    assert {n: s.chosen for n, s in private.shares.items()} == {
        "example-swe": 2,
        "example-cli": 2,
    }
    assert items_of(queues, "public/coding") == [
        ("example-public", 1),
        ("example-public", 2),
    ]


def test_a_report_names_a_dropped_session_with_its_tier_in_both_directions(
    tmp_path: Path,
) -> None:
    """A public-root report drops the private member of a cross-tier pair as private:<source>/<id> and a private-root report drops its own bare reference.

    Either way the private session is the one excluded and the public one stays, and a bare
    reference belongs to the report's root tier.
    """

    cli_two = one("example-cli", 2)
    public_one = one("example-public", 1)
    from_public = tmp_path / "public.json"
    from_public.write_text(
        json.dumps(
            report_of(
                "/example/staging/public",
                (
                    f"private:{cli_two.source}/{cli_two.session_sha256}",
                    f"{public_one.source}/{public_one.session_sha256}",
                ),
            )
        )
    )
    from_private = tmp_path / "private.json"
    from_private.write_text(
        json.dumps(
            report_of(
                "/example/staging/private",
                (
                    f"{cli_two.source}/{cli_two.session_sha256}",
                    f"public:{public_one.source}/{public_one.session_sha256}",
                ),
            )
        )
    )

    for report in (from_public, from_private):
        dropped = read_report(report)

        assert dropped.references == {cli_two.reference}
        queues, _ = queues_of(
            CANDIDATES, dropped, sources_of(CODING), QUOTAS_SMALL, DOMAIN_WEIGHTS
        )
        assert ("example-cli", 2) not in items_of(queues, "private/coding")
        assert items_of(queues, "public/coding")[0] == ("example-public", 1)
        (private,) = [q for q in queues if q.id == "private/coding"]
        assert private.dropped == 1

    bare_public = tmp_path / "bare.json"
    bare_public.write_text(
        json.dumps(
            report_of(
                "/example/staging/public",
                (
                    f"{public_one.source}/{public_one.session_sha256}",
                    "example-x/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                ),
            )
        )
    )
    assert read_report(bare_public).references == {public_one.reference}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"phase": "trajectories"}, "check report 1: the phase is not sessions"),
        ({"pairs_checked": False}, "check report 1: the pair check did not run"),
        (
            {"near_duplicate": None},
            "check report 1: near_duplicate: is missing while the pairs were checked",
        ),
        (
            {
                "pairs_checked": False,
                "dropped": [
                    {
                        "session": "example-x/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                        "kept": "example-x/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                        "model": MODEL,
                        "cosine": 0.95,
                    }
                ],
            },
            "check report 1: dropped: names drops while the pairs went unchecked",
        ),
        (
            {"tier": "other"},
            "check report 1: tier: Input should be 'public', 'private' or 'personal'",
        ),
        (
            {
                "dropped": [
                    {
                        "session": "elsewhere:example-x/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                        "kept": "example-y/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                        "model": MODEL,
                        "cosine": 0.95,
                    }
                ]
            },
            "check report 1: a dropped session outside the reference form",
        ),
        (
            {
                "dropped": [
                    {
                        "session": "example-x",
                        "kept": "example-y/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                        "model": MODEL,
                        "cosine": 0.95,
                    }
                ]
            },
            "check report 1: a dropped session outside the reference form",
        ),
        (
            {
                "dropped": [
                    {
                        "session": "example-x/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/more",
                        "kept": "example-y/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                        "model": MODEL,
                        "cosine": 0.95,
                    }
                ]
            },
            "check report 1: a dropped session outside the reference form",
        ),
        (
            {
                "dropped": [
                    {
                        "session": ":example-x/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                        "kept": "example-y/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                        "model": MODEL,
                        "cosine": 0.95,
                    }
                ]
            },
            "check report 1: a dropped session outside the reference form",
        ),
        (
            {
                "dropped": [
                    {
                        "session": "example-x/aaaaaaaaaaa",
                        "kept": "example-y/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                        "model": MODEL,
                        "cosine": 0.95,
                    }
                ]
            },
            "check report 1: a dropped session outside the reference form",
        ),
    ],
    ids=[
        "the trajectories phase",
        "the pair check did not run",
        "a cosine missing while the pairs were checked",
        "drops while the pairs went unchecked",
        "a tier outside the three",
        "a tier no folder is named for",
        "a reference without its id",
        "a segment beyond the id",
        "an empty tier prefix",
        "an id outside its grammar",
    ],
)
def test_a_report_of_another_phase_or_form_is_refused_by_kind(
    change: dict[str, object], message: str, tmp_path: Path
) -> None:
    """Only a sessions-phase report whose cosine check ran, over a root named for a tier, with every dropped session in the reference form, feeds the queues; anything else ends the build by kind, never a value.

    A reference with a segment beyond the id once passed and left its session queued; the whole
    text is held to the reference grammar now, the tier, the source and the id each in its own.
    """

    report = tmp_path / "check.json"
    report.write_text(json.dumps({**EMPTY_REPORT, **change}))

    with pytest.raises(QueuesError, match=f"^{message}$"):
        read_report(report)


def test_the_private_research_pillar_queues_one_bucket_per_domain_under_its_share() -> (
    None
):
    """Three domains with survivors share the pillar's quota of 10 by equal weight, 4, 3 and 3, and a research survivor without a domain is in no queue and listed with its reason, never dropped in silence."""

    research = [
        candidate("example-lab", 0, 1, (1.0, 0.0, 0.0), pillar="research", domain="ml"),
        candidate("example-lab", 0, 2, (0.0, 1.0, 0.0), pillar="research", domain="ml"),
        candidate("example-lab", 0, 3, (0.0, 0.0, 1.0), pillar="research", domain="ml"),
        candidate("example-lab", 0, 4, (1.0, 1.0, 0.0), pillar="research", domain="ml"),
        candidate("example-lab", 0, 5, (1.0, 0.0, 1.0), pillar="research", domain="ml"),
        candidate("example-lab", 0, 6, (0.0, 1.0, 1.0), pillar="research", domain="cs"),
        candidate("example-lab", 0, 7, (1.0, 1.0, 1.0), pillar="research", domain="cs"),
        candidate("example-lab", 0, 8, (2.0, 1.0, 0.0), pillar="research", domain="cs"),
        candidate(
            "example-lab", 0, 9, (0.0, 2.0, 1.0), pillar="research", domain="physics"
        ),
        candidate(
            "example-lab", 0, 10, (1.0, 0.0, 2.0), pillar="research", domain="physics"
        ),
        candidate(
            "example-lab", 0, 11, (1.0, 2.0, 0.0), pillar="research", domain="physics"
        ),
        candidate(
            "example-lab", 0, 12, (3.0, 0.0, 0.0), pillar="research", domain=None
        ),
    ]
    lab = replace(
        ISSUES,
        name="example-lab",
        origin=PRIVATE_DIR,
        weight=2.0,
        record=agentic_source(
            "research", "research", "https://example.com/lab", "CC-BY-4.0", "public"
        ),
        domain=PER_RUN,
    )

    queues, left_out = queues_of(
        research, NOBODY, {"example-lab": lab}, QUOTAS_SMALL, DOMAIN_WEIGHTS
    )

    by_domain = {
        q.domain: (q.quota, len(q.items)) for q in queues if q.pillar == "research"
    }
    assert by_domain == {
        "ml": (4, 5),
        "cs": (3, 3),
        "physics": (3, 3),
        "chemistry": (0, 0),
        "biology": (0, 0),
    }
    assert all(
        ("example-lab", 12) not in [(i.source, i.rank) for i in q.items] for q in queues
    )

    assert left_out == [
        LeftOut(
            source="example-lab",
            session_sha256=research[11].session_sha256,
            reason="no domain",
        )
    ]


# One queue as the artifact holds it, hand-written: a private coding bucket of two sources, the head the first three items.
QUEUE = {
    "tier": "private",
    "pillar": "coding",
    "quota": 3,
    "dropped": 0,
    "shares": {
        "example-swe": {"weight": 2.0, "chosen": 2},
        "example-cli": {"weight": 1.0, "chosen": 1},
    },
    "items": [
        {"source": "example-swe", "session_sha256": "a" * 64, "rank": 1},
        {"source": "example-cli", "session_sha256": "b" * 64, "rank": 1},
        {"source": "example-swe", "session_sha256": "c" * 64, "rank": 2},
        {"source": "example-cli", "session_sha256": "d" * 64, "rank": 2},
    ],
}


@pytest.mark.parametrize(
    ("change", "rendered"),
    [
        (
            {"domain": "ml"},
            "domain: is given on a bucket of another tier or pillar than private research",
        ),
        ({"pillar": "research"}, "domain: is missing on a private research bucket"),
        ({"quota": 2}, "shares: sum past the quota"),
        (
            {
                "items": [
                    *QUEUE["items"],
                    {"source": "example-other", "session_sha256": "e" * 64, "rank": 1},
                ]
            },
            "items.4.source: names a source without a share",
        ),
        (
            {
                "items": [
                    *QUEUE["items"],
                    {"source": "example-swe", "session_sha256": "a" * 64, "rank": 3},
                ]
            },
            "items.4: queues a session again",
        ),
        (
            {
                "items": [
                    QUEUE["items"][1],
                    QUEUE["items"][3],
                    QUEUE["items"][0],
                    QUEUE["items"][2],
                ]
            },
            "items: holds other counts per source in its head than the shares",
        ),
        (
            {
                "shares": {
                    "example-swe": {"weight": 2.0, "chosen": 0},
                    "example-cli": {"weight": 1.0, "chosen": 0},
                }
            },
            "items: holds other counts per source in its head than the shares",
        ),
        (
            {
                "shares": {
                    "example-swe": {"weight": 2.0, "chosen": 1},
                    "example-cli": {"weight": 1.0, "chosen": 1},
                }
            },
            "items: holds other counts per source in its head than the shares",
        ),
    ],
    ids=[
        "a domain on a coding bucket",
        "no domain on a research bucket",
        "shares past the quota",
        "an item without a share",
        "a session twice",
        "a head unlike the shares",
        "zero shares over a full bucket",
        "shares short of the head",
    ],
)
def test_the_queue_contract_refuses_by_place_and_kind_never_by_a_session_or_source(
    change: dict[str, object], rendered: str
) -> None:
    """Through validated(), every rule of the queue renders its place by index and its reason by fixed words: no session id and no source name in the line."""

    with pytest.raises(RefusalError) as refused:
        validated({**QUEUE, **change}, Queue)

    assert refusal(refused.value) == rendered
    assert "example-" not in refusal(refused.value)
    assert "aaaa" not in refusal(refused.value)


def test_a_queue_exposes_its_head_as_the_one_cut_the_validator_and_the_consumers_share() -> (
    None
):
    """A consumer slicing queue.items by the shares instead of the quota once read another head than the validator checked; the queue exposes the cut once, by the quota and the items, and the validator reads the same property."""

    full = validated(QUEUE, Queue)
    short = validated(
        {
            **QUEUE,
            "shares": {
                "example-swe": {"weight": 2.0, "chosen": 1},
                "example-cli": {"weight": 1.0, "chosen": 1},
            },
            "items": QUEUE["items"][:2],
        },
        Queue,
    )

    assert full.head == full.items[:3]
    assert short.head == short.items
    assert [item.source for item in full.head].count("example-swe") == 2
    assert len(full.items) - len(full.head) == 1


def test_the_artifact_refuses_a_bucket_queued_twice_by_index() -> None:
    """The queues artifact holds each bucket once; a second queue of one bucket is refused by its index."""

    queue = validated(QUEUE, Queue).model_dump()
    document = {
        "version": 1,
        "algorithm": "farthest_first",
        "cap": 0.5,
        "embedder": MODEL,
        "shortlist": "2" * 64,
        "check_reports": {"private": "3" * 64},
        "left_out": [],
        "queues": [queue, queue],
    }

    with pytest.raises(RefusalError) as refused:
        validated(document, Queues)

    assert refusal(refused.value) == "queues.1: queues a bucket again"


def test_the_artifact_refuses_a_session_a_second_queue_holds_by_both_indexes() -> None:
    """The queues artifact holds each staged session in one queue: the same session under a second bucket is refused by the queue's and the item's index with no session id in the line, and a second bucket of other sessions passes."""

    first = validated(QUEUE, Queue).model_dump()
    second = validated({**QUEUE, "pillar": "data"}, Queue).model_dump()
    document = {
        "version": 1,
        "algorithm": "farthest_first",
        "cap": 0.5,
        "embedder": MODEL,
        "shortlist": "2" * 64,
        "check_reports": {"private": "3" * 64},
        "left_out": [],
        "queues": [first, second],
    }

    with pytest.raises(RefusalError) as refused:
        validated(document, Queues)

    assert refusal(refused.value) == (
        "queues.1.items.0: queues a session another queue holds"
    )
    assert "aaaa" not in refusal(refused.value)

    others = [
        {**item, "session_sha256": letter * 64}
        for item, letter in zip(second["items"], "5678", strict=True)
    ]
    passing = validated(
        {**document, "queues": [first, {**second, "items": others}]}, Queues
    )

    assert [queue.id for queue in passing.queues] == ["private/coding", "private/data"]


def test_a_survivor_no_queue_holds_is_listed_with_its_source_session_and_reason() -> (
    None
):
    """One private research candidate with no domain under the research quota alone gives the five domain queues empty, nothing excluded, and one listed survivor with the reason no domain.

    One private data candidate under a quota table without its tier and pillar gives the one
    queue of the table empty and the candidate listed with the reason no quota; nothing is
    dropped in silence, and nothing is refused for it.
    """

    lab = replace(
        ISSUES,
        name="example-lab",
        origin=PRIVATE_DIR,
        weight=2.0,
        record=agentic_source(
            "research", "research", "https://example.com/lab", "CC-BY-4.0", "public"
        ),
        domain=PER_RUN,
    )
    orphan = candidate(
        "example-lab", 0, 1, (1.0, 0.0, 0.0), pillar="research", domain=None
    )

    queues, left_out = queues_of(
        [orphan],
        NOBODY,
        {"example-lab": lab},
        {("private", "research"): 10},
        DOMAIN_WEIGHTS,
    )

    assert [(q.id, len(q.items), q.dropped) for q in queues] == [
        (f"private/research/{domain}", 0, 0)
        for domain in ("ml", "cs", "physics", "chemistry", "biology")
    ]
    assert left_out == [
        LeftOut(
            source="example-lab",
            session_sha256=orphan.session_sha256,
            reason="no domain",
        )
    ]

    data = candidate("example-data", 0, 1, (1.0, 0.0, 0.0), pillar="data")
    queues, left_out = queues_of(
        [data], NOBODY, sources_of({}), {("public", "coding"): 6}, DOMAIN_WEIGHTS
    )

    assert [(q.id, len(q.items)) for q in queues] == [("public/coding", 0)]
    assert left_out == [
        LeftOut(
            source="example-data", session_sha256=data.session_sha256, reason="no quota"
        )
    ]


def test_the_quotas_name_every_tier_and_pillar_the_registries_can_declare() -> None:
    """A new pillar, or a tier the shortlist reaches, drifts silently past the quotas without this pin.

    The table names every (tier, pillar) over the two tiers the staging builds and Pillar's
    members, so every candidate finds its bucket's quota; a candidate of a pair the table
    lacked would be listed under left_out as no quota, never refused.
    """

    assert set(QUOTAS) == {
        (tier, pillar) for tier in ("public", "private") for pillar in get_args(Pillar)
    }


def staged_row(
    source: str,
    upstream: str,
    raw_session_sha256: str | None,
    domain: str | None,
    text: str,
) -> SessionRow:
    """One hand-written session row for a staged session, over one user turn of `text` and one reply, its id the content hash of those, picked as `raw_session_sha256` when given."""

    return session_row(
        source,
        [lean_message("user", text), lean_message("assistant", "Done.")],
        upstream,
        "example/model-a",
        120,
        raw_session_sha256=raw_session_sha256,
        domain=domain,
        task_kind="example",
        language="python",
    )


def staged_vector(
    source: str, session: str, text: str, vector: list[float]
) -> EmbeddingRow:
    """One embedding row for a staged session under the tests' model, the vector as given and the text's digest as the row's."""

    return EmbeddingRow(
        source=source,
        session_sha256=session,
        input_sha256=hashlib.sha256(text.encode()).hexdigest(),
        embed_model=MODEL,
        input="human_and_assistant_turns",
        cut=False,
        tokens=10,
        vector=vector,
    )


def staged(
    root: Path, tier: str, survey: Path, names: list[str], width: int = 3
) -> dict[str, list[str]]:
    """A staged tier under root/tier from the pinned survey folders of the sources named: one session row and one unit vector per shortlisted run, the row's text its source id, so its id is a function of it; the sessions per source, in pick order."""

    sessions: dict[str, list[str]] = {}
    for position, name in enumerate(names):
        folder = root / tier / "sources" / name
        folder.mkdir(parents=True)
        picks = json.loads((survey / name / "shortlist.json").read_text())[
            "trajectory_candidates"
        ]["picks"]
        rows = {
            row["raw_session_sha256"]: row
            for row in map(
                json.loads, (survey / name / "summaries.jsonl").read_text().splitlines()
            )
        }
        staged_rows = []
        stored = []
        for offset, pick in enumerate(picks):
            row = rows[pick["raw_session_sha256"]]
            text = f"Task {row['source_id']}."
            staged_rows.append(
                staged_row(
                    name,
                    row["source_id"],
                    pick["raw_session_sha256"],
                    row.get("domain"),
                    text,
                )
            )
            session = staged_rows[-1].session_sha256
            angle = (position * 7 + offset * 3) % 11
            vector = [1.0, angle / 10, (10 - angle) / 10][:width] + [0.0] * max(
                0, width - 3
            )
            stored.append(staged_vector(name, session, text, vector))
            sessions.setdefault(name, []).append(session)
        write_rows(folder / SESSIONS_FILE, SESSIONS_TABLE, staged_rows)
        write_rows(folder / EMBEDDINGS_FILE, EMBEDDINGS_TABLE, stored)

    return sessions


def survey_folder(tmp_path: Path, names: list[str]) -> Path:
    """A survey folder holding the pinned outputs of the sources named, copied."""

    folder = tmp_path / "survey"
    for name in names:
        (folder / name).mkdir(parents=True)
        for file in ("shortlist.json", "summaries.jsonl"):
            (folder / name / file).write_bytes((DATA / name / file).read_bytes())

    return folder


def options_of(
    tmp_path: Path,
    tiers: list[Path],
    survey: Path,
    report: Path | list[Path],
    sources: Mapping[str, object],
) -> Options:
    """One build's options over the staging, the artifact under tmp_path."""

    return Options(
        tiers=tiers,
        survey=survey,
        reports=tuple(report) if isinstance(report, list) else (report,),
        sources=sources,
        quotas=QUOTAS,
        domain_weights=DOMAIN_WEIGHTS,
        out=tmp_path / "queues.json",
    )


def test_a_tier_is_known_by_its_resolved_folder_never_by_a_link_or_the_typed_root(
    tmp_path: Path,
) -> None:
    """A link named private over the public staging, with the report's drops read under the typed name, once returned a dropped public session to the queue.

    The staged tier and the report carry the resolved folder's identity, so the drop applies
    under public and the typed root is display alone.
    """

    names = list(PUBLIC)
    survey = survey_folder(tmp_path, names)
    public = staged(tmp_path / "staging", "public", survey, names)
    link = tmp_path / "staging" / "private"
    link.symlink_to(tmp_path / "staging" / "public", target_is_directory=True)
    dropped_session = public["deepswe-leaderboard"][0]
    kept_session = public["posttrainbench"][0]
    report = tmp_path / "check.json"
    report.write_text(
        json.dumps(
            report_of(
                "/example/a-link/private",
                (
                    f"deepswe-leaderboard/{dropped_session}",
                    f"posttrainbench/{kept_session}",
                ),
            )
            | {"tier": "public"}
        )
    )
    sources = {name: SOURCES[name] for name in names}

    queues = written(options_of(tmp_path, [link], survey, report, sources))

    queued = {item.session_sha256 for queue in queues.queues for item in queue.items}
    assert {queue.tier for queue in queues.queues if queue.items} == {"public"}
    assert dropped_session not in queued
    assert kept_session in queued


def test_a_pick_joins_the_line_picked_as_its_run_never_the_one_sharing_its_upstream(
    tmp_path: Path,
) -> None:
    """Two distinct runs under one source id, the staging holding the other, once gave this pick's rank to the other's session.

    The session row carries the run it was picked as, and the pick joins that row alone: with
    the other run staged, the pick finds no row and is refused by position; with the other run
    staged under its own id beside the picks', each pick joins its own.
    """

    survey = survey_folder(tmp_path, ["example-issues"])
    sessions = staged(tmp_path / "staging", "private", survey, ["example-issues"])
    table = (
        tmp_path / "staging" / "private" / "sources" / "example-issues" / SESSIONS_FILE
    )
    rows = read_rows(table, SESSIONS_TABLE)
    first = next(
        row for row in rows if row.session_sha256 == sessions["example-issues"][0]
    )
    other = staged_row(
        "example-issues", first.source_id, "f" * 64, first.domain, "The other run."
    )
    report = tmp_path / "check.json"
    report.write_text(json.dumps(EMPTY_REPORT))
    tiers = [tmp_path / "staging" / "private"]

    write_rows(table, SESSIONS_TABLE, [other if row is first else row for row in rows])
    (tmp_path / "other-only").mkdir()

    with pytest.raises(QueuesError) as refused:
        written(options_of(tmp_path / "other-only", tiers, survey, report, EXAMPLES))

    assert (
        str(refused.value)
        == "survey folder 1, pick 1: no session row in the staged tier"
    )

    # A source's table holds one row per source id, so the other run's row stands under its own.
    beside = staged_row(
        "example-issues",
        f"{first.source_id}-other",
        "f" * 64,
        first.domain,
        "The other run, staged beside.",
    )
    write_rows(table, SESSIONS_TABLE, [*rows, beside])
    (tmp_path / "both").mkdir()

    queues = written(options_of(tmp_path / "both", tiers, survey, report, EXAMPLES))

    queued = sorted(
        item.session_sha256 for queue in queues.queues for item in queue.items
    )
    assert queued == sorted(sessions["example-issues"])


def test_a_picked_run_two_rows_name_is_refused_by_both_positions_across_the_roots(
    tmp_path: Path,
) -> None:
    """Two rows picked as one run under distinct sessions once selected the last by file order, within a file and across two roots of one tier name; the repeat is refused at insertion naming the first's tier, source and row, never an id."""

    survey = survey_folder(tmp_path, ["example-issues"])
    sessions = staged(tmp_path / "staging", "private", survey, ["example-issues"])
    table = (
        tmp_path / "staging" / "private" / "sources" / "example-issues" / SESSIONS_FILE
    )
    rows = read_rows(table, SESSIONS_TABLE)
    first = rows[0]
    twin = staged_row(
        "example-issues",
        f"{first.source_id}-twin",
        first.raw_session_sha256,
        first.domain,
        "A twin picked as the same run.",
    )
    report = tmp_path / "check.json"
    report.write_text(json.dumps(EMPTY_REPORT))
    tiers = [tmp_path / "staging" / "private"]

    for name, order, places in (
        ("last", [*rows, twin], (len(rows) + 1, 1)),
        ("first", [twin, *rows], (2, 1)),
    ):
        write_rows(table, SESSIONS_TABLE, order)
        (tmp_path / name).mkdir()

        with pytest.raises(QueuesError) as refused:
            written(options_of(tmp_path / name, tiers, survey, report, EXAMPLES))

        assert str(refused.value) == (
            f"tier 1, source 1, {SESSIONS_FILE}, row {places[0]}: "
            f"names the raw session hash of tier 1, source 1, row {places[1]}"
        )

    write_rows(table, SESSIONS_TABLE, rows)
    twin_root = tmp_path / "twin" / "private"
    shutil.copytree(tmp_path / "staging" / "private", twin_root)
    # The other root's one row is picked as the first's run under its own id and session, so the run is the repeat.
    across_row = staged_row(
        "example-issues",
        f"{first.source_id}-across",
        first.raw_session_sha256,
        first.domain,
        "Across the roots.",
    )
    write_rows(
        twin_root / "sources" / "example-issues" / SESSIONS_FILE,
        SESSIONS_TABLE,
        [across_row],
    )
    (tmp_path / "across").mkdir()

    with pytest.raises(QueuesError) as across:
        written(
            options_of(
                tmp_path / "across", [tiers[0], twin_root], survey, report, EXAMPLES
            )
        )

    assert str(across.value).startswith(f"tier 2, source 1, {SESSIONS_FILE}, row 1: ")
    assert ": names the raw session hash of tier 1, source 1, row " in str(across.value)
    assert first.raw_session_sha256 is not None
    assert first.raw_session_sha256 not in str(across.value)
    assert sessions["example-issues"][0] not in str(across.value)


def test_a_vector_for_one_session_again_is_refused_by_row_positions_across_the_roots(
    tmp_path: Path,
) -> None:
    """A second vector row for one session under one model once overwrote the first silently, within a store and across two roots of one tier name; the repeat is refused by row positions, naming the first's tier, source and row, never a session id."""

    survey = survey_folder(tmp_path, ["example-issues"])
    sessions = staged(tmp_path / "staging", "private", survey, ["example-issues"])
    source = tmp_path / "staging" / "private" / "sources" / "example-issues"
    store = source / EMBEDDINGS_FILE
    rows = read_rows(store, EMBEDDINGS_TABLE)
    write_rows(store, EMBEDDINGS_TABLE, [*rows, rows[0]])
    report = tmp_path / "check.json"
    report.write_text(json.dumps(EMPTY_REPORT))
    tiers = [tmp_path / "staging" / "private"]

    with pytest.raises(QueuesError) as within:
        written(options_of(tmp_path, tiers, survey, report, EXAMPLES))

    write_rows(store, EMBEDDINGS_TABLE, rows)
    twin_root = tmp_path / "twin" / "private"
    shutil.copytree(tmp_path / "staging" / "private", twin_root)
    # The other root holds a session of its own, so the vectors copied with the first root's are the repeat.
    twin_table = twin_root / "sources" / "example-issues" / SESSIONS_FILE
    first = read_rows(twin_table, SESSIONS_TABLE)[0]
    write_rows(
        twin_table,
        SESSIONS_TABLE,
        [
            staged_row(
                "example-issues",
                f"{first.source_id}-across",
                None,
                first.domain,
                "Across the roots.",
            )
        ],
    )
    (tmp_path / "across").mkdir()

    with pytest.raises(QueuesError) as across:
        written(
            options_of(
                tmp_path / "across", [tiers[0], twin_root], survey, report, EXAMPLES
            )
        )

    # The repeat is the appended row, against the first's position.
    found = re.fullmatch(
        r"tier 1, source 1, embeddings\.parquet, row (\d+): "
        r"a vector for the session of tier 1, source 1, row (\d+)",
        str(within.value),
    )
    assert found is not None and found.group(1) != found.group(2)
    assert str(across.value) == (
        f"tier 2, source 1, {EMBEDDINGS_FILE}, row 1: "
        "a vector for the session of tier 1, source 1, row 1"
    )
    assert sessions["example-issues"][0] not in str(within.value) + str(across.value)


def test_every_staged_tier_needs_the_report_that_covers_it_and_each_report_drops_its_own(
    tmp_path: Path,
) -> None:
    """One root check covers its own tier's pairs and the cross-tier pairs, never a sibling's own, so one report accepted for two tiers once kept the sibling's duplicates.

    Every staged tier needs its report: a tier without one, a report covering no staged tier
    and two reports for one tier are refused by position; with one report per tier each
    tier's own drop applies and the artifact carries both digests.
    """

    names = list(PUBLIC)
    survey = survey_folder(tmp_path, [*names, "example-issues"])
    public = staged(tmp_path / "staging", "public", survey, names)
    private = staged(tmp_path / "staging", "private", survey, ["example-issues"])
    tiers = [tmp_path / "staging" / "public", tmp_path / "staging" / "private"]
    sources = {**{name: SOURCES[name] for name in names}, **EXAMPLES}
    public_report = tmp_path / "public.json"
    private_report = tmp_path / "private.json"
    public_report.write_text(
        json.dumps(
            report_of(
                "/example/staging/public",
                (
                    f"deepswe-leaderboard/{public['deepswe-leaderboard'][0]}",
                    f"posttrainbench/{public['posttrainbench'][0]}",
                ),
            )
            | {"tier": "public"}
        )
    )
    private_report.write_text(
        json.dumps(
            report_of(
                "/example/staging/private",
                (
                    f"example-issues/{private['example-issues'][0]}",
                    f"example-issues/{private['example-issues'][1]}",
                ),
            )
        )
    )
    cases = [
        ("one", [private_report], "tier 1: no check report covers it"),
        ("foreign", [private_report], "check report 1: covers no staged tier"),
        (
            "twice",
            [public_report, private_report, public_report],
            "check report 3: covers the tier of check report 1",
        ),
    ]

    for name, reports, message in cases:
        (tmp_path / name).mkdir()
        staged_tiers = [tiers[0]] if name == "foreign" else tiers

        with pytest.raises(QueuesError) as refused:
            written(options_of(tmp_path / name, staged_tiers, survey, reports, sources))

        assert str(refused.value) == message, name

    (tmp_path / "both").mkdir()

    queues = written(
        options_of(
            tmp_path / "both", tiers, survey, [public_report, private_report], sources
        )
    )

    queued = {item.session_sha256 for queue in queues.queues for item in queue.items}
    assert public["deepswe-leaderboard"][0] not in queued
    assert private["example-issues"][0] not in queued
    assert public["posttrainbench"][0] in queued
    assert private["example-issues"][1] in queued
    assert set(queues.check_reports) == {"public", "private"}
    assert queues.check_reports["public"] != queues.check_reports["private"]


def test_the_artifact_is_built_from_the_staging_and_validates_under_its_contract(
    tmp_path: Path,
) -> None:
    """End to end over the pinned public survey folders and the example sources as a private tier: every shortlisted run is queued in its bucket, the hashes name the inputs, the dropped one is absent, and the file reads back as the contract."""

    names = [*PUBLIC, *EXAMPLES]
    survey = survey_folder(tmp_path, names)
    public = staged(tmp_path / "staging", "public", survey, list(PUBLIC))
    private = staged(tmp_path / "staging", "private", survey, list(EXAMPLES))
    dropped_session = private["example-scored"][0]
    report = tmp_path / "check.json"
    report.write_text(
        json.dumps(
            report_of(
                "/example/staging/private",
                (
                    f"example-scored/{dropped_session}",
                    "public:deepswe-leaderboard/" + public["deepswe-leaderboard"][0],
                ),
            )
        )
    )
    public_report = tmp_path / "check-public.json"
    public_report.write_text(
        json.dumps(
            {**EMPTY_REPORT, "root": "/example/staging/public", "tier": "public"}
        )
    )
    options = options_of(
        tmp_path,
        [tmp_path / "staging" / "public", tmp_path / "staging" / "private"],
        survey,
        [public_report, report],
        {**{name: SOURCES[name] for name in PUBLIC}, **EXAMPLES},
    )

    queues = written(options)

    read_back = Queues.model_validate_json(options.out.read_bytes())
    assert read_back == queues
    assert queues.embedder == MODEL
    assert queues.algorithm == "farthest_first"
    assert queues.cap == 0.5
    assert len(queues.queues) == 14
    assert queues.left_out == []
    by_id = {queue.id: queue for queue in queues.queues}
    assert [i.session_sha256 for i in by_id["public/coding"].items] == public[
        "deepswe-leaderboard"
    ][:2]
    assert len(by_id["public/research"].items) == 4
    assert {i.session_sha256 for i in by_id["private/coding"].items} == set(
        private["example-issues"]
    ) | set(private["example-scored"]) - {dropped_session}
    assert by_id["private/coding"].dropped == 1
    assert len(by_id["private/chat"].items) == 3
    assert by_id["private/research/ml"].items == []
    assert dropped_session not in {
        i.session_sha256 for q in queues.queues for i in q.items
    }


def test_an_out_that_resolves_onto_an_input_is_refused_before_any_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An --out that named the check report through a link once overwrote it and the command exited 0.

    An --out resolving onto the report, under a staged tier or under the survey folder is
    refused by kind and position before any build or write, the inputs untouched.
    """

    survey = survey_folder(tmp_path, list(PUBLIC))
    staged(tmp_path / "staging", "public", survey, list(PUBLIC))
    report = tmp_path / "check.json"
    report.write_text(
        json.dumps(
            {**EMPTY_REPORT, "root": "/example/staging/public", "tier": "public"}
        )
    )
    before = report.read_bytes()
    link = tmp_path / "out-link.json"
    link.symlink_to(report)
    sources = {name: SOURCES[name] for name in PUBLIC}
    tiers = [tmp_path / "staging" / "public"]
    cases = [
        (link, "--out: names check report 1"),
        (tiers[0] / "sources" / "queues.json", "--out: sits under tier 1"),
        (survey / "queues.json", "--out: sits under the survey folder"),
    ]

    for out, message in cases:
        options = replace(options_of(tmp_path, tiers, survey, report, sources), out=out)

        with pytest.raises(QueuesError) as refused:
            written(options)

        assert str(refused.value) == message
        assert str(tmp_path) not in str(refused.value)

    args = build_parser().parse_args(
        [
            "root",
            "queues",
            str(tiers[0]),
            "--survey",
            str(survey),
            "--report",
            str(report),
            "--out",
            str(link),
        ]
    )

    with pytest.raises(SystemExit) as exited:
        args.run(args)

    assert exited.value.code == 1
    assert (
        capsys.readouterr().err.rstrip() == "root queues: --out: names check report 1"
    )
    assert report.read_bytes() == before
    assert not (survey / "queues.json").exists()


def test_an_out_naming_an_input_by_identity_is_refused_whatever_the_path_says(
    tmp_path: Path,
) -> None:
    """A hard link to the check report, a survey source folder linked from outside with --out at the outside shortlist, and a staged sessions table linked from outside each passed a resolved-path comparison and were overwritten.

    An --out naming an input by identity is refused, by kind and position, the inputs
    untouched; an --out beside them builds.
    """

    survey = survey_folder(tmp_path, ["example-issues"])
    staged(tmp_path / "staging", "private", survey, ["example-issues"])
    report = tmp_path / "check.json"
    report.write_text(json.dumps(EMPTY_REPORT))
    tiers = [tmp_path / "staging" / "private"]
    hard = tmp_path / "other.json"
    os.link(report, hard)
    outside = tmp_path / "outside"
    outside.mkdir()
    linked_source = outside / "example-issues"
    (survey / "example-issues").rename(linked_source)
    (survey / "example-issues").symlink_to(linked_source, target_is_directory=True)
    table = tiers[0] / "sources" / "example-issues" / SESSIONS_FILE
    moved_table = outside / SESSIONS_FILE
    table.rename(moved_table)
    table.symlink_to(moved_table)
    before = {
        path: path.read_bytes()
        for path in (report, linked_source / "shortlist.json", moved_table)
    }
    cases = [
        (hard, "--out: names check report 1"),
        (linked_source / "shortlist.json", "--out: names a shortlist file"),
        (moved_table, "--out: names a sessions file of tier 1"),
    ]

    for position, (out, message) in enumerate(cases, 1):
        options = replace(
            options_of(tmp_path, tiers, survey, report, EXAMPLES), out=out
        )

        with pytest.raises(QueuesError) as refused:
            written(options)

        assert str(refused.value) == message, position
        assert str(tmp_path) not in str(refused.value)

    assert {path: path.read_bytes() for path in before} == before
    (tmp_path / "fine").mkdir()

    assert written(
        options_of(tmp_path / "fine", tiers, survey, report, EXAMPLES)
    ).queues


def test_a_stat_the_system_refuses_during_the_out_guard_stops_the_build_unwritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stat failure other than absence once read as "not the same file", so one transient refusal let the report be overwritten through its hard link.

    The guard reads identity through the house's stat: absence alone is a difference, and
    every other refusal stops the build by its errno's kind, nothing written; the failure is
    injected after the parser's own --out guard has read the path.
    """

    survey = survey_folder(tmp_path, ["example-issues"])
    staged(tmp_path / "staging", "private", survey, ["example-issues"])
    report = tmp_path / "check.json"
    report.write_text(json.dumps(EMPTY_REPORT))
    before = report.read_bytes()
    hard = tmp_path / "other.json"
    os.link(report, hard)
    tiers = [tmp_path / "staging" / "private"]
    real_stat = Path.stat

    def failing_stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self == hard:
            raise OSError(errno.EIO, "injected")
        return real_stat(self, follow_symlinks=follow_symlinks)

    args = build_parser().parse_args(
        [
            "root",
            "queues",
            str(tiers[0]),
            "--survey",
            str(survey),
            "--report",
            str(report),
            "--out",
            str(hard),
        ]
    )

    monkeypatch.setattr(Path, "stat", failing_stat)

    with pytest.raises(OSError) as failed:
        written(
            replace(options_of(tmp_path, tiers, survey, report, EXAMPLES), out=hard)
        )

    assert failed.value.errno == errno.EIO
    assert "injected" not in str(failed.value)
    assert report.read_bytes() == before

    with pytest.raises(SystemExit) as exited:
        args.run(args)

    err = capsys.readouterr().err.rstrip()
    assert exited.value.code == 1
    assert err.startswith("root queues: ")
    assert "injected" not in err and str(tmp_path) not in err
    assert report.read_bytes() == before


def test_the_out_guard_lists_no_folder_before_the_report_and_the_tier_names_are_judged(
    tmp_path: Path,
) -> None:
    """Listing a tier's sources and the survey folder for the guard once ran before the report check and before the tier names were judged, so a folder not named for a tier died on a missing sources/ with the raw path in the traceback.

    The report is judged first; a tier whose resolved name is no tier, or without a sources
    folder, is left to read_staged's own refusal; a survey path that is no folder to the
    shortlist read's.
    """

    survey = survey_folder(tmp_path, ["example-issues"])
    report = tmp_path / "check.json"
    report.write_text(json.dumps(EMPTY_REPORT))
    hard = tmp_path / "other.json"
    os.link(report, hard)
    nameless = tmp_path / "staging" / "elsewhere"
    nameless.mkdir(parents=True)
    bare = tmp_path / "staging" / "private"
    bare.mkdir()

    with pytest.raises(QueuesError) as not_a_tier:
        written(options_of(tmp_path, [nameless], survey, report, EXAMPLES))

    with pytest.raises(QueuesError) as linked:
        written(
            replace(options_of(tmp_path, [bare], survey, report, EXAMPLES), out=hard)
        )

    assert str(not_a_tier.value) == "tier 1: the folder is not named for a tier"
    assert str(linked.value) == "--out: names check report 1"
    assert str(tmp_path) not in str(not_a_tier.value) + str(linked.value)


def test_the_command_writes_the_artifact_and_says_each_buckets_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The root queues leaf over the public staging alone: one line per bucket on stdout, the artifact at --out, exit 0."""

    survey = survey_folder(tmp_path, list(PUBLIC))
    staged(tmp_path / "staging", "public", survey, list(PUBLIC))
    report = tmp_path / "check.json"
    report.write_text(
        json.dumps(
            {**EMPTY_REPORT, "root": "/example/staging/public", "tier": "public"}
        )
    )
    out = tmp_path / "out" / "queues.json"
    out.parent.mkdir()
    args = build_parser().parse_args(
        [
            "root",
            "queues",
            str(tmp_path / "staging" / "public"),
            "--survey",
            str(survey),
            "--report",
            str(report),
            "--out",
            str(out),
        ]
    )

    args.run(args)

    captured = capsys.readouterr()
    assert captured.out.splitlines()[0] == "public/coding: 2 queued, quota 6, 0 dropped"
    assert len(captured.out.splitlines()) == 15
    assert (
        captured.out.splitlines()[-1]
        == "left out: 0, 0 without a domain, 0 without a quota"
    )
    assert Queues.model_validate_json(out.read_bytes()).queues[1].pillar == "research"


def test_a_sources_dir_declaring_a_name_outside_the_contract_is_refused_at_the_flag_never_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A hand-written registry declaring "ExampleLab" once loaded, and the name reached LeftOut outside every validated() boundary, so the command died with pydantic's traceback printing it.

    The entry refuses the name at its construction, so the command refuses at --sources-dir by
    the directory's position and the error's kind, exit 2, no name and no path in stderr,
    nothing written. The same registry declaring "example-lab" loads, and its staged sessions
    are queued in the private coding bucket with nothing left out.
    """

    survey = survey_folder(tmp_path, ["example-issues"])
    (survey / "example-issues").rename(survey / "example-lab")
    sessions = staged(tmp_path / "staging", "private", survey, ["example-lab"])
    report = tmp_path / "check.json"
    report.write_text(json.dumps(EMPTY_REPORT))
    out = tmp_path / "out" / "queues.json"
    out.parent.mkdir()
    upper = written_dir(tmp_path / "upper", source_name="ExampleLab", module="lab")
    lower = written_dir(tmp_path / "lower", source_name="example-lab", module="lab")

    def run(folder: Path) -> None:
        args = build_parser().parse_args(
            [
                "root",
                "queues",
                str(tmp_path / "staging" / "private"),
                "--survey",
                str(survey),
                "--report",
                str(report),
                "--sources-dir",
                str(folder),
                "--out",
                str(out),
            ]
        )
        args.run(args)

    with pytest.raises(SystemExit) as exited:
        run(upper)
    err = capsys.readouterr().err

    assert exited.value.code == 2
    assert err.rstrip().endswith(
        "--sources-dir: sources dir 1: registry.py does not import: ValueError"
    )
    assert "ExampleLab" not in err
    assert str(tmp_path) not in err
    assert not out.exists()

    run(lower)

    queued = Queues.model_validate_json(out.read_bytes())
    assert [(q.id, len(q.items)) for q in queued.queues if q.items] == [
        ("private/coding", len(sessions["example-lab"]))
    ]
    assert queued.left_out == []


def test_a_staging_short_of_a_pick_a_repeated_pick_or_an_unregistered_source_is_refused_by_position(
    tmp_path: Path,
) -> None:
    """A survey folder for a source outside the registries, a pick whose session the staging lacks, and a pick naming a session a pick before it named, each end the build by position and kind, never a name."""

    survey = survey_folder(tmp_path, ["deepswe-leaderboard", "example-chats"])
    staged(tmp_path / "staging", "public", survey, ["deepswe-leaderboard"])
    report = tmp_path / "check.json"
    report.write_text(
        json.dumps(
            {**EMPTY_REPORT, "root": "/example/staging/public", "tier": "public"}
        )
    )
    options = options_of(
        tmp_path,
        [tmp_path / "staging" / "public"],
        survey,
        report,
        {"deepswe-leaderboard": SOURCES["deepswe-leaderboard"]},
    )

    with pytest.raises(
        QueuesError, match=r"^survey folder 2: a source no registry names$"
    ):
        written(options)

    with pytest.raises(
        QueuesError,
        match=r"^survey folder 2, pick 1: no session row in the staged tier$",
    ):
        written(
            replace(
                options,
                sources={**options.sources, "example-chats": EXAMPLES["example-chats"]},
            )
        )

    shortlist = survey / "deepswe-leaderboard" / "shortlist.json"
    document = json.loads(shortlist.read_text())
    picks = document["trajectory_candidates"]["picks"]
    document["trajectory_candidates"]["picks"] = [picks[0], picks[0]]
    shortlist.write_text(json.dumps(document))
    (survey / "example-chats" / "shortlist.json").unlink()
    (survey / "example-chats" / "summaries.jsonl").unlink()
    (survey / "example-chats").rmdir()

    with pytest.raises(
        QueuesError, match=r"^survey folder 1, pick 2: a session picked already$"
    ):
        written(options)


def test_stores_of_two_widths_are_refused_by_kind(tmp_path: Path) -> None:
    """Two staged sources whose vectors have different widths cannot be compared; the build ends by kind before any traversal."""

    survey = survey_folder(tmp_path, ["deepswe-leaderboard", "thoughttrace"])
    staged(tmp_path / "staging", "public", survey, ["deepswe-leaderboard"], width=3)
    staged(tmp_path / "staging", "public", survey, ["thoughttrace"], width=4)
    report = tmp_path / "check.json"
    report.write_text(
        json.dumps(
            {**EMPTY_REPORT, "root": "/example/staging/public", "tier": "public"}
        )
    )
    options = options_of(
        tmp_path,
        [tmp_path / "staging" / "public"],
        survey,
        report,
        {name: SOURCES[name] for name in ("deepswe-leaderboard", "thoughttrace")},
    )

    with pytest.raises(
        QueuesError, match=r"^the stores hold vectors of 2 widths, one is wanted$"
    ):
        written(options)

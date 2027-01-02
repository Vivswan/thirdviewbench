"""The shortlist, the survey's sixth output: the trajectory candidates a build drafts from and the haystack candidates it stacks around them, from the final summaries, the tier table that ran and the caps.

A build downloads the best and most diverse runs instead of every survivor. The trajectory
candidates are the pool's runs with no problem, filled tier by tier through the tier table's
tier_of, each tier in trajectory_rank order and spread over the diversity buckets by the round-robin,
the family bucket the table's family_of, the untagged runs first and the tagged ones only to fill
the remainder. A research source's pool is balanced by domain first: each domain's sessions are
filled by that same rule, and the domains are then taken round by round in the contract's order,
one pick each while it has one, so the cap splits evenly over the domains with sessions to give and
a domain that runs dry leaves its share to the rest; the sessions carrying no domain by
declaration, a source without the field or a table row declaring the task outside the five, the
fact counted on each, are counted under one key and never a pick of the balanced fill, which fills
no domain's slot with a task outside the five. The survey's deduplication slot is a research task's
per domain bin, so a task's runs of two domains keep one slot each and a run outside the five never
displaces a word's; a task of another pillar has one slot.
The haystack candidates are the whole runs with no problem that no trajectory took, the longest
conversation of each session model first: a whole run the pool refused, an unresolved one among them,
is eligible, since a haystack needs whole sessions and not solved ones. A stored session is listed
once by raw_session_sha256, in one list at most. Every length a pick reads is the summary's conversation tokens,
the tool outputs left out, so a raw stdout dump sways no selection; the run's whole token count
rides on the pick as a recorded figure alone.
"""

from collections import deque
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby

from thirdviewbench.contracts.root import DOMAINS, Domain, Family, Pillar
from thirdviewbench.contracts.survey.run import domain_order
from thirdviewbench.contracts.survey.shortlist import (
    DomainCounts,
    HaystackCandidates,
    Pick,
    PickCounts,
    Shortlist,
    ShortlistCaps,
    TrajectoryCandidates,
)
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.contracts.survey.tiers import Tier, TiersRan
from thirdviewbench.data.survey.rules.tiers import TierTable

# The most trajectory candidates the shortlist lists without --shortlist-trajectories.
DEFAULT_TRAJECTORIES = 500

# The most haystack candidates the shortlist lists without --shortlist-haystack.
DEFAULT_HAYSTACK = 200

# The conversation-token buckets the round-robin spreads the trajectory picks over, each named with the bound it closes under, so short sessions never crowd out the long ones a long-context build needs.
LENGTH_BUCKETS = (
    ("under 4k", 4_000),
    ("4k to 16k", 16_000),
    ("16k to 64k", 64_000),
    ("64k to 256k", 256_000),
)

# The open bucket past the last bound.
LONGEST_BUCKET = "256k and up"

type TrajectoryRank = tuple[bool, Tier, bool, bool, int, int, bool, str]

type HaystackRank = tuple[int, str]

type SessionRank = tuple[bool, TrajectoryRank, str, str, str, str, str, int, int, str]

# One admission of the trajectory fill: the contender, the diversity bucket it came from and the round within its tier that admitted it.
type Admitted = tuple[Contender, Bucket, int]

# The research fill's bins: per domain, the five in the contract's order, the pool sessions carrying it, in stream order.
type Bins = Mapping[Domain, Sequence[Contender]]


@dataclass(frozen=True)
class Contender:
    """One whole run with no problem in the running for the shortlist: its keys and the signals the rankings read, never its text."""

    raw_session_sha256: str
    source_id: str
    task_sha256: str
    session_model: str | None
    repo_sha256: str | None
    task_kind: str
    language: str
    tokens: int
    conversation_tokens: int
    tier: Tier
    model_family: str | None
    pillar: Pillar
    family: Family
    domain: Domain | None
    in_pool: bool
    tagged: tuple[str, ...]
    verifiable: bool
    final_report: bool
    final_stretch_tokens: int
    human_turns: int
    same_repo_sessions: int


@dataclass(frozen=True)
class Bucket:
    """The diversity bucket of a trajectory candidate: one per distinct session model family, repository, task kind, language and token-length bucket, so the round-robin spreads the picks over all five at once."""

    family: str | None
    repo_sha256: str | None
    task_kind: str
    language: str
    length: str


def contender_of(summary: RunSummary, in_pool: bool, tiers: TierTable) -> Contender:
    """The summary's projection for the shortlist: its keys, its tier and its model's family through the table, and the signals the rankings read."""

    tagged = tuple(name for name, marked in summary.tags.model_dump().items() if marked)

    return Contender(
        raw_session_sha256=summary.raw_session_sha256,
        source_id=summary.source_id,
        task_sha256=summary.task_sha256,
        session_model=summary.session_model,
        repo_sha256=summary.repo_sha256,
        task_kind=summary.task_kind,
        language=summary.language,
        tokens=summary.tokens,
        conversation_tokens=summary.rank.conversation_tokens,
        tier=tiers.tier_of(summary.session_model),
        model_family=tiers.family_of(summary.session_model),
        pillar=summary.pillar,
        family=summary.family,
        domain=summary.domain,
        in_pool=in_pool,
        tagged=tagged,
        verifiable=summary.verifiable,
        final_report=summary.rank.final_report,
        final_stretch_tokens=summary.rank.final_stretch_tokens,
        human_turns=summary.human_turns,
        same_repo_sessions=summary.same_repo_sessions,
    )


def trajectory_rank(contender: Contender) -> TrajectoryRank:
    """The rank among the trajectory candidates, the smallest first: untagged before tagged, the tier, verifiable, the explicit final report, the longer final stretch, the more human turns, a same-repo session for an agentic run, then the raw session hash.

    The tags and the tier lead so the fill goes tier by tier through the untagged runs before any
    tagged one. The rest are the quality signals the summary carries, the raw_session_sha256 the tie-break, so a
    fresh run and --refilter rank alike.
    """

    return (
        bool(contender.tagged),
        contender.tier,
        not contender.verifiable,
        not contender.final_report,
        -contender.final_stretch_tokens,
        -contender.human_turns,
        contender.same_repo_sessions == 0,
        contender.raw_session_sha256,
    )


def haystack_rank(contender: Contender) -> HaystackRank:
    """The contender's rank for the haystack candidates, the smallest first: the longer conversation, the tool outputs left out, then the raw_session_sha256."""

    return -contender.conversation_tokens, contender.raw_session_sha256


def session_rank(contender: Contender) -> SessionRank:
    """The order among the runs of one session, total: the pool run first, then trajectory_rank, then the task key, the session model, the repository key, the task kind, the language, the same-repo count, the domain and the source id.

    Two rows of one session share the raw_session_sha256 trajectory_rank ends on, so the keys after it decide
    the row kept, never the stream's order, and the session's bucket, its domain (in the
    contract's order) and the capped picks hold under any order; two rows alike in every key but
    their ids are told apart by the smaller id, so the pick's source id holds under any order too.
    """

    return (
        not contender.in_pool,
        trajectory_rank(contender),
        contender.task_sha256,
        contender.session_model or "",
        contender.repo_sha256 or "",
        contender.task_kind,
        contender.language,
        contender.same_repo_sessions,
        domain_order(contender.pillar, contender.domain),
        contender.source_id,
    )


def sessions_of(contenders: Iterable[Contender]) -> list[Contender]:
    """Each stored session once: of the contenders sharing a raw_session_sha256, two runs of one session, the one session_rank puts first."""

    best: dict[str, Contender] = {}
    for contender in contenders:
        held = best.get(contender.raw_session_sha256)
        if held is None or session_rank(contender) < session_rank(held):
            best[contender.raw_session_sha256] = contender

    return list(best.values())


def length_bucket(tokens: int) -> str:
    """The name of the first bucket of LENGTH_BUCKETS the count falls under, LONGEST_BUCKET past the last bound; the count given is the conversation tokens."""

    for name, bound in LENGTH_BUCKETS:
        if tokens < bound:
            return name

    return LONGEST_BUCKET


def named(value: str | None) -> str:
    """The value as a bucket label reads it, none for None."""

    if value is None:
        return "none"

    return value


def bucket_of(contender: Contender) -> Bucket:
    """The contender's diversity bucket: its model's family as the table named it, its repository and task keys, its language and the length bucket of its conversation tokens."""

    return Bucket(
        family=contender.model_family,
        repo_sha256=contender.repo_sha256,
        task_kind=contender.task_kind,
        language=contender.language,
        length=length_bucket(contender.conversation_tokens),
    )


def bucket_label(bucket: Bucket) -> str:
    """The bucket as a pick's reason names it."""

    return (
        f"bucket: family={named(bucket.family)}, repository={named(bucket.repo_sha256)}, "
        f"kind={bucket.task_kind}, language={bucket.language}, length={bucket.length}"
    )


def haystack_bucket(contender: Contender) -> str:
    """The bucket a haystack session stacks within, as a pick's reason names it: an agentic run's session model, a chat run's family, since a chat records no model."""

    if contender.pillar == "chat":
        return f"bucket: family={contender.family}"

    return f"bucket: model={contender.session_model}"


def round_robin[Item, Key: Hashable](
    ordered: Sequence[Item], bucket: Callable[[Item], Key], count: int
) -> list[tuple[Item, Key, int]]:
    """Up to `count` of the ordered items, round by round over their buckets.

    Each round takes the best item left in every bucket, the buckets in the order their best items
    stand, so a bucket with many items waits on the ones with few until those run out.

    Returns:
        Each admitted item with its bucket and the round that admitted it, from 1, in pick order.
    """

    queues: dict[Key, deque[Item]] = {}
    for item in ordered:
        queues.setdefault(bucket(item), deque()).append(item)

    admitted: list[tuple[Item, Key, int]] = []
    round_number = 0
    while queues and len(admitted) < count:
        round_number += 1
        for key in list(queues):
            if len(admitted) == count:
                break

            admitted.append((queues[key].popleft(), key, round_number))
            if not queues[key]:
                del queues[key]

    return admitted


def pick_of(contender: Contender, reasons: list[str]) -> Pick:
    """The contender as the shortlist file lists it, with the reasons given."""

    return Pick(
        raw_session_sha256=contender.raw_session_sha256,
        source_id=contender.source_id,
        task_sha256=contender.task_sha256,
        session_model=contender.session_model,
        repo_sha256=contender.repo_sha256,
        task_kind=contender.task_kind,
        language=contender.language,
        tokens=contender.tokens,
        tier=contender.tier,
        reasons=reasons,
    )


def trajectory_reasons(
    contender: Contender, bucket: Bucket, round_number: int
) -> list[str]:
    """Why the contender stands where it does: the quality signals it carries, the conversation tokens its bucket's length reads, its bucket and round, and the tagged fallback when it carries a format tag."""

    reasons = []
    if contender.verifiable:
        reasons.append("verifiable")
    if contender.final_report:
        reasons.append("final report")
    reasons.append(f"final stretch {contender.final_stretch_tokens} tokens")
    reasons.append(f"human turns {contender.human_turns}")
    if contender.same_repo_sessions > 0:
        reasons.append(f"same-repo sessions {contender.same_repo_sessions}")
    reasons.append(f"conversation tokens {contender.conversation_tokens}")
    reasons.append(bucket_label(bucket))
    reasons.append(f"round {round_number}")
    if contender.tagged:
        reasons.append("tagged fallback: " + ", ".join(contender.tagged))

    return reasons


def trajectory_fill(pool: Sequence[Contender], cap: int) -> list[Admitted]:
    """The trajectory fill, at most `cap` admissions: the pool's sessions in trajectory_rank order, the untagged ones tier by tier and then the tagged ones, each tier through the round-robin over the diversity buckets until the cap is reached."""

    ordered = sorted(pool, key=trajectory_rank)
    admitted: list[Admitted] = []
    for _, group in groupby(
        ordered, key=lambda contender: trajectory_rank(contender)[:2]
    ):
        if len(admitted) == cap:
            break

        admitted.extend(round_robin(list(group), bucket_of, cap - len(admitted)))

    return admitted


def trajectory_picks(pool: Sequence[Contender], cap: int) -> list[Pick]:
    """The trajectory candidates of a pool filled as one, at most `cap`, each with the reasons of its admission."""

    return [
        pick_of(contender, trajectory_reasons(contender, bucket, round_number))
        for contender, bucket, round_number in trajectory_fill(pool, cap)
    ]


def balanced_picks(bins: Bins, cap: int) -> list[Pick]:
    """The trajectory candidates of a research pool, at most `cap`, balanced by domain.

    Each domain's sessions are filled by trajectory_fill on their own, then the domains are taken
    round by round in the contract's order, one pick each while it has one, so the cap splits
    evenly over the domains with sessions to give and a domain that runs dry leaves its share to
    the rest. A pick's reasons end on its domain and the round that admitted it.
    """

    ordered = [
        (domain, admitted)
        for domain, sessions in bins.items()
        for admitted in trajectory_fill(sessions, cap)
    ]

    picks = []
    for (domain, admitted), _, domain_round in round_robin(
        ordered, lambda item: item[0], cap
    ):
        contender, bucket, round_number = admitted
        reasons = trajectory_reasons(contender, bucket, round_number)
        reasons.append(f"domain: {domain}, round {domain_round}")
        picks.append(pick_of(contender, reasons))

    return picks


def haystack_picks(left: Sequence[Contender], cap: int) -> list[Pick]:
    """The haystack candidates, at most `cap`: the sessions no trajectory candidate took, in haystack_rank order through the round-robin over haystack_bucket, so every model's longest conversations come first.

    A pick's reasons name the conversation tokens that ranked it, its bucket and its round.
    """

    ordered = sorted(left, key=haystack_rank)

    return [
        pick_of(
            contender,
            [
                f"conversation tokens {contender.conversation_tokens}",
                bucket,
                f"round {round_number}",
            ],
        )
        for contender, bucket, round_number in round_robin(
            ordered, haystack_bucket, cap
        )
    ]


def counts_of(eligible: Sequence[Contender], taken: set[str]) -> PickCounts:
    """The eligible sessions, how many of them are among the taken run_ids, and the rest."""

    picked = sum(1 for contender in eligible if contender.raw_session_sha256 in taken)

    return PickCounts(
        eligible=len(eligible), picked=picked, left_over=len(eligible) - picked
    )


def tag_counts(
    eligible: Sequence[Contender], taken: set[str]
) -> tuple[PickCounts, PickCounts]:
    """The counts of the eligible sessions carrying neither format tag and of those carrying one, against the taken run_ids."""

    untagged = [contender for contender in eligible if not contender.tagged]
    tagged = [contender for contender in eligible if contender.tagged]

    return counts_of(untagged, taken), counts_of(tagged, taken)


def pooled_candidates(pool: Sequence[Contender], cap: int) -> TrajectoryCandidates:
    """The trajectory candidates of a pool filled as one, with the counts over every pool session."""

    picks = trajectory_picks(pool, cap)
    untagged, tagged = tag_counts(pool, {pick.raw_session_sha256 for pick in picks})

    return TrajectoryCandidates(untagged=untagged, tagged=tagged, picks=picks)


def research_candidates(pool: Sequence[Contender], cap: int) -> TrajectoryCandidates:
    """The trajectory candidates of a research pool, balanced by domain, with the counts over the sessions carrying a word, per domain and whole.

    The sessions carrying no domain by declaration, a source without the field or a table row
    declaring the task outside the five, are counted under one key and never picked here: a pool
    session without a word carries one of the two facts, by the row's contract.
    """

    bins: dict[Domain, list[Contender]] = {domain: [] for domain in DOMAINS}
    no_field: list[Contender] = []
    for contender in pool:
        if contender.domain is None:
            no_field.append(contender)
        else:
            bins[contender.domain].append(contender)

    picks = balanced_picks(bins, cap)
    taken = {pick.raw_session_sha256 for pick in picks}
    eligible = [contender for sessions in bins.values() for contender in sessions]
    untagged, tagged = tag_counts(eligible, taken)
    by_domain = DomainCounts(
        domains={domain: counts_of(bins[domain], taken) for domain in DOMAINS},
        no_domain_field=counts_of(no_field, taken),
    )

    return TrajectoryCandidates(
        untagged=untagged, tagged=tagged, by_domain=by_domain, picks=picks
    )


def shortlist_of(
    source: str,
    registry: str,
    pillar: Pillar,
    caps: ShortlistCaps,
    tiers: TiersRan,
    contenders: Iterable[Contender],
) -> Shortlist:
    """The shortlist file's record over the source's contenders: the trajectory candidates, balanced by domain for a research source, then the haystack candidates from the sessions left.

    Each list carries its counts under the caps, the table the tiers came from and the registry the
    source came from.
    """

    sessions = sessions_of(contenders)
    pool = [contender for contender in sessions if contender.in_pool]
    candidates = pooled_candidates
    if pillar == "research":
        candidates = research_candidates
    trajectories = candidates(pool, caps.trajectories)
    taken = {pick.raw_session_sha256 for pick in trajectories.picks}

    left = [
        contender for contender in sessions if contender.raw_session_sha256 not in taken
    ]
    haystack = haystack_picks(left, caps.haystack)
    stacked = {pick.raw_session_sha256 for pick in haystack}

    return Shortlist(
        version=1,
        source=source,
        registry=registry,
        caps=caps,
        tiers=tiers,
        trajectory_candidates=trajectories,
        haystack_candidates=HaystackCandidates(
            counts=counts_of(left, stacked), picks=haystack
        ),
    )

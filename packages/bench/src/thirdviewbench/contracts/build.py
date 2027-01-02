"""The records of root build and root check: the session record a build's input is one line of, the report a build returns, and the report a check writes for the selection, the sessions its near-duplicate gate drops."""

import hashlib
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import (
    ConfigDict,
    Field,
    Strict,
    model_validator,
)

from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    Reason,
    RuleError,
    Text,
    listed,
)
from thirdviewbench.contracts.root import (
    SOURCE_NAME,
    AgenticSource,
    ChatSource,
    Cosine,
    Count,
    Domain,
    Drafting,
    GroupedId,
    Hash,
    NonEmpty,
    Ordering,
    Pillar,
    Query,
    Score,
    Selection,
    SessionId,
    SourceId,
    SourceName,
    SourceShare,
    Split,
    TierName,
    TierReason,
    Truncation,
)
from thirdviewbench.contracts.survey.hub import Revision
from thirdviewbench.contracts.survey.run import Message
from thirdviewbench.contracts.survey.shortlist import PickKind
from thirdviewbench.data.audit.call.tokens import TokenizerName
from thirdviewbench.readers.json_text import dumps

# A source's folder name: SOURCE_NAME, as root check holds it.
Name = Annotated[str, Strict(), Field(pattern=rf"^{SOURCE_NAME}$"), TEXT_RULE]

# A record's line in the input, as an editor counts them, from 1.
Line = Annotated[int, Field(strict=True, ge=1)]

# The fewest tokens a session's row may count, under the tier's tokenizer and after the truncation, to enter a tier: the
# owner's floor of 2027-01-01, since a session of a line or two embeds as a near duplicate of every other short one, so the
# build refuses it by line and kind before any tier holds it.
MIN_SESSION_TOKENS = 100

# Why a record was refused, one name per kind, so the pipeline counts them as it counts the adapters' problems.
ProblemName = Literal[
    "not_a_record",
    "session_short",
    "key_repeated",
    "key_taken",
    "source_disagrees",
    "source_missing",
    "tier_disagrees",
    "tokenizer_disagrees",
    "truncation_disagrees",
    "index_disagrees",
    "yaml_unwritable",
    "session_elsewhere",
    "trajectory_refused",
]


class NamedChatSource(ChatSource):
    """A chat source as a record names it: source.yaml's fields with the folder's name and LICENSE.md's text."""

    name: Name = Field(description="The source's folder name under sources/.")
    license_text: NonEmpty = Field(description="LICENSE.md's text, whole.")


class NamedAgenticSource(AgenticSource):
    """An agentic source as a record names it: source.yaml's fields with the folder's name and LICENSE.md's text."""

    name: Name = Field(description="The source's folder name under sources/.")
    license_text: NonEmpty = Field(description="LICENSE.md's text, whole.")


# The record's source, told apart by pillar as the tier's Source is.
NamedSource = Annotated[
    NamedChatSource | NamedAgenticSource, Field(discriminator="pillar")
]


class KeyedTrajectory(Contract):
    """A trajectory as the pipeline knows it: the queries asked on the record's own session, which keys the row the writer makes of them."""

    model_config = ConfigDict(extra="forbid")

    queries: Annotated[list[Query], Strict(), Field(min_length=1)] = Field(
        description="The queries asked, in order, each with its facts."
    )


class Hold(StrEnum):
    """How the writer holds one of a record's tier facts to the tier's tier.yaml, the marker every field of TierFacts carries.

    ALWAYS: equal on every build. ONCE_SAID: kept or repeated, never contradicted, since the
    file takes the fact with the first input that says it. BY_TIER: declared once per tier and
    held to the build's own flag and to the tier.yaml there, each by a check of its own in the
    writer's folder_problems.
    """

    ALWAYS = "always"
    ONCE_SAID = "once said"
    BY_TIER = "by the tier"


class TierFacts(Contract):
    """What tier.yaml says of the input's making, repeated on every record of one input, which the writer holds to one answer, each fact by the Hold its field carries."""

    model_config = ConfigDict(extra="forbid")

    seed: Annotated[int, Hold.ALWAYS] = Field(
        strict=True,
        description="The seed the run slices and stacks the sessions under.",
    )
    tokenizer: Annotated[TokenizerName, Hold.ALWAYS] = Field(
        description=(
            "The tokenizer the writer counts every record's tokens under, one of the counters it has, a closed "
            "set: words, or a tiktoken encoding's bare name, o200k_base. One per tier, the one its tier.yaml "
            "declares, since every run reads the one store's counts."
        )
    )
    tool_output_truncation: Annotated[Truncation, Hold.BY_TIER] = Field(
        description=(
            "The tool-output truncation the tier's sessions are written under, its threshold, head and tail in the "
            "tokenizer's tokens: one per tier, as the tokenizer is, held equal to the build's flags and to what "
            "the tier's tier.yaml declares, since the one store holds sessions cut one way. The "
            "stored cut, which the record's messages are already under, so the build's own cut moves nothing."
        )
    )
    drafted_truncation: Annotated[Truncation, Hold.ALWAYS] = Field(
        description=(
            "The tool-output truncation the drafters read the tier's sessions under: root draft's three "
            "--tool-output flags filled from the reference cut, within the stored cut on every side. The view a "
            "run recuts the stored form to, so a tested model sees what the drafter saw: one per tier, every "
            "input's equal to the file's, since a run recuts to one cut."
        )
    )

    @model_validator(mode="after")
    def drafted_within_stored(self) -> Self:
        """The drafted cut lies within the stored cut on every side, as tier.yaml holds it.

        Raises:
            RuleError: the drafted cut keeps more than the stored cut on a side.
        """

        if not self.drafted_truncation.within(self.tool_output_truncation):
            raise RuleError(("drafted_truncation",), TierReason.DRAFTED_ROOMIER)

        return self

    drafting: Annotated[Drafting | None, Hold.ONCE_SAID] = Field(
        default=None,
        exclude_if=lambda drafting: drafting is None,
        description=(
            "The drafting settings this input supplies, which tier.yaml takes from the first input that says "
            "them and holds every later one to; None, and left out of a written record, when the input "
            "supplies none."
        ),
    )
    queues_sha256: Annotated[Hash | None, Hold.ONCE_SAID] = Field(
        default=None,
        exclude_if=lambda queues: queues is None,
        description=(
            "The sha256 of the queues artifact the draft run consumed, lowercase hex, held as first said as the "
            "drafting record is, since tier.yaml takes it from the first input that says it; None, and left out "
            "of a written record, on an input drafted from no artifact."
        ),
    )
    splits: Annotated[
        dict[Split, Annotated[list[SessionId], Strict(), Field(min_length=1)]],
        Hold.ONCE_SAID,
    ] = Field(
        default_factory=dict,
        exclude_if=lambda splits: not splits,
        description=(
            "Per split name, dev or test, the trajectories the tier lists under it, each by its own session's "
            "id, one at least, which the writer puts in tier.yaml once; none, and left out of a written "
            "record, when the tier defines no split."
        ),
    )
    selection: Annotated[Selection | None, Hold.ONCE_SAID] = Field(
        default=None,
        exclude_if=lambda selection: selection is None,
        description="How the trajectories were chosen from the shortlist, the split's weights and counts among it, which the writer puts in tier.yaml; None, and left out of a written record, when no queue chose them.",
    )


def held_facts(facts: type[Contract]) -> dict[str, Hold]:
    """Every field of the facts with the one Hold its marker gives it, in field order: the list the writer compares and copies the facts through.

    Raises:
        TypeError: a field with no hold or two, which the writer could hold by nothing.
    """

    held = {}
    for name, spec in facts.model_fields.items():
        holds = [mark for mark in spec.metadata if isinstance(mark, Hold)]
        if len(holds) != 1:
            raise TypeError(
                f"{facts.__name__}.{name}: {len(holds)} holds, one is the rule"
            )

        held[name] = holds[0]

    return held


# Read at import, so a fact added without its hold stops every reader of the contract before any build.
HELD_FACTS = held_facts(TierFacts)


def facts_held(hold: Hold) -> tuple[str, ...]:
    """The tier facts the writer holds the given way, by field name in the contract's order."""

    return tuple(name for name, held in HELD_FACTS.items() if held == hold)


# folder_problems' two checks and tier_file_of's copy name the one fact held by the tier by hand, so a second is refused here until it has its own.
if facts_held(Hold.BY_TIER) != ("tool_output_truncation",):
    raise TypeError("TierFacts: a second fact held by the tier needs its own check")


class Picked(Contract):
    """Where a public source's session was picked from, and the whole identity of the pick.

    The fields: the survey's source, the run by its hash, the task by its hash, the repository
    by its hash, the session model, the run's id in the source, the list the pick stood in, and the
    upstream the funnel records.

    Every field is a registry name, a figure, a closed word or an id the source publishes, never
    a text of the run. A resume holds a written line to this record whole: its canonical hash is
    the pick's identity, so a pick that differs in any field is another pick, and a field added
    here joins the identity by construction.
    """

    model_config = ConfigDict(extra="forbid")

    source: Name = Field(
        description="The source's name in the survey's registry, the record's source.name too."
    )
    raw_session_sha256: SessionId = Field(
        description="The run's id as the summaries hold it, the SHA-256 of the scrubbed session's bytes before the build's cut: the raw session hash its row carries in the tier."
    )
    task_sha256: Hash = Field(
        description="The task's hash as the summaries hold it, never the task's text."
    )
    repo_sha256: Hash | None = Field(
        description="The repository's hash as the summaries hold it, None for a run with no repository: never the repository's name."
    )
    session_model: NonEmpty | None = Field(
        description="The model that produced the run as the summaries hold it, the record's own session model, None where the source records none."
    )
    source_id: SourceId = Field(
        description="The run's id in the source as the summaries hold it, the record's own source id."
    )
    kind: PickKind = Field(
        description="The shortlist's list the pick stood in: trajectory, drafted, or haystack, stacked with no call."
    )
    revision: Revision = Field(
        description="The upstream the survey read, as funnel.json records it: the hub commit the run was re-read at, or files on disk."
    )

    @property
    def identity(self) -> str:
        """The pick's identity, which a resume holds a written line to: the sha256 of this record's canonical JSON, keys sorted, every field in it by construction."""

        canonical = dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )

        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RecordReason(Reason):
    """Every reason an input record is refused for by a rule of its contract, each one fixed sentence."""

    SESSION_MODEL_MISSING = "is missing, the source is agentic"
    SESSION_MODEL_UNWANTED = "is given, the source is chat"
    DOMAIN_UNWANTED = "is given, the source is not research"


listed(RecordReason)


class BuildRecord(Contract):
    """One line of root build's input: a session with its source, its facts for its row, the survey's three among them, its messages, the trajectory it carries when it is one's own session, and the tier facts it goes in under."""

    model_config = ConfigDict(extra="forbid")

    source: NamedSource = Field(description="The source the session is under.")
    source_id: SourceId = Field(
        description="The session's id where the source publishes it: the key the report names it by."
    )
    session_model: NonEmpty | None = Field(
        default=None,
        description="The session model that ran the session, present under an agentic source; absent or null under a chat one, whose row holds None.",
    )
    domain: Domain | None = Field(
        default=None,
        description="The field of a research session's question, the survey run's domain; absent or null on a session of another pillar, whose row holds None.",
    )
    task_kind: NonEmpty = Field(
        description="What kind of task the session attempted, the survey run's task_kind."
    )
    language: NonEmpty = Field(
        description="The programming language of the repository, or the natural language of a chat, the survey run's language."
    )
    messages: Annotated[list[Message], Strict(), Field(min_length=1)] = Field(
        description=(
            "The session's messages after the scrub, in order, each with its kind and its provenance; the row "
            "stores them in the lean form, and its id is the hash over the id bytes, the role, the text and the "
            "calls with the kind and the provenance left out; its token count is the writer's own, under the "
            "tier's tokenizer."
        )
    )
    trajectory: KeyedTrajectory | None = Field(
        default=None,
        description="The trajectory this session is the own session of, None for a session brought with no trajectory, as an input of sessions alone or a haystack pick's line brings it.",
    )
    tier: TierFacts = Field(description="The tier facts the input builds under.")
    boilerplate_lines: Count = Field(
        description=(
            "How many lines of harness and evaluation boilerplate the read-time strip took from the session "
            "before the drafters read it: the one figure of the strip a record carries, while the messages keep "
            "every line and a replay strips them again at read."
        )
    )
    picked: Picked | None = Field(
        default=None,
        exclude_if=lambda picked: picked is None,
        description="Where the session was picked from, under a survey source's picks; None, and left out of a written line, for a reader's own session.",
    )

    @model_validator(mode="after")
    def picked_names_the_record(self) -> Self:
        """Refuse a provenance that names another run than the record's own: its source id and session model are the record's, so the identity cannot drift from the line."""

        picked = self.picked
        if picked is not None and (picked.source_id, picked.session_model) != (
            self.source_id,
            self.session_model,
        ):
            raise ValueError(
                "the provenance names the record's own source id and session model"
            )

        return self

    @model_validator(mode="after")
    def session_model_fits_setting(self) -> Self:
        """An agentic source's session names its session model and a chat source's names none, as root check holds a line against its source.

        Raises:
            RuleError: an agentic session without a session model, or a chat session with one.
        """

        if self.source.setting == "agentic" and self.session_model is None:
            raise RuleError(("session_model",), RecordReason.SESSION_MODEL_MISSING)

        if self.source.setting == "chat" and self.session_model is not None:
            raise RuleError(("session_model",), RecordReason.SESSION_MODEL_UNWANTED)

        return self

    @model_validator(mode="after")
    def domain_fits_pillar(self) -> Self:
        """A research source's session alone carries a domain, as the survey's run holds it and root check holds a line against its source's pillar.

        Raises:
            RuleError: a domain on a session of another pillar.
        """

        if self.source.pillar != "research" and self.domain is not None:
            raise RuleError(("domain",), RecordReason.DOMAIN_UNWANTED)

        return self


class SourceCounts(Contract):
    """What the run did under one source."""

    model_config = ConfigDict(extra="forbid")

    sessions_written: Count = Field(
        description="Session rows added to the source's sessions table."
    )
    sessions_present: Count = Field(
        description="Sessions whose row was there with the same content, left as they were."
    )
    sessions_refused: Count = Field(
        description="Records of the source with a problem, when the run was refused."
    )
    trajectories_written: Count = Field(
        description="Trajectory rows added to the source's tasks table."
    )
    trajectories_rewritten: Count = Field(
        description="Trajectory rows rewritten in place in the source's tasks table, the input bringing their session with other queries."
    )
    bytes_written: Count = Field(
        description="Bytes of the files moved into place under the source's folder: a rewritten table whole, source.yaml and LICENSE.md."
    )


class Problem(Contract):
    """One record the run refused, by its line, with the key it named when the line said, which the data thread finds the record by in the report it asked for: never a byte of session text, and the key never on stderr."""

    model_config = ConfigDict(extra="forbid")

    line: Line = Field(description="The record's line in the input, from 1.")
    source: Name | None = Field(
        description="The source the line named, under the folder-name pattern, None when it named none or named it otherwise: a stored value, kept for the report alone and never on stderr."
    )
    source_id: SourceId | None = Field(
        description="The source id the line named, under the contract's whole rule, the pattern and the relative-id rule, None when it named none or named it otherwise: the upstream row's text, kept for the report alone and never on stderr."
    )
    name: ProblemName = Field(description="The kind of problem.")
    detail: Text = Field(
        description="The problem in one sentence: the field refused and the contract's words, a position, a count, or a name the contracts hold to a pattern or a closed set, never a value's text."
    )


class BuildReport(Contract):
    """What one run of root build did: per source its counts, the tier's id for every session key, the problems that refused the run, and the tier file."""

    model_config = ConfigDict(extra="forbid")

    out_dir: Text = Field(description="The tier written under, as given.")
    sources: dict[Text, SourceCounts] = Field(
        description="Per source name, in order of first appearance, what the run did there."
    )
    hashes: dict[Text, dict[SourceId, SessionId]] = Field(
        description="Per source, per source id under the id's one rule, the session's id under the tier after the run, written or already present. Empty when the run was refused."
    )
    problems: list[Problem] = Field(
        description="Why the run was refused, one per problem, in line order. Empty when it wrote."
    )
    tier_file: Text | None = Field(
        description="tier.yaml's path, None when the input held no record or the run was refused."
    )
    wall_seconds: float = Field(description="The run's wall time.")


# The phase a root is in, a fact of its files and never a flag: sessions alone until a source holds a tasks.parquet, trajectories once one does.
Phase = Literal["sessions", "trajectories"]


class DroppedSession(Contract):
    """One session the near-duplicate gate drops, with the pair that dropped it.

    Within a tier the later of the pair by row order is dropped and the earlier kept; across tiers
    the public tier's session is kept and the other dropped, whichever root the check ran over.
    """

    model_config = ConfigDict(extra="forbid")

    session: NonEmpty = Field(
        description="The dropped session, as <source>/<id> in the checked root or <tier>:<source>/<id> in the tier beside it."
    )
    kept: NonEmpty = Field(
        description="The session kept, as <source>/<id> in the checked root or <tier>:<source>/<id> in the tier beside it."
    )
    model: NonEmpty = Field(
        description="The embedding model the pair was found under, as the rows carry it, NAME:model."
    )
    cosine: Cosine = Field(
        description="The pair's cosine, above the near-duplicate threshold."
    )


class CheckReason(Reason):
    """Every reason a check report is refused for by a rule of its contract, each one fixed sentence."""

    COSINE_MISSING = "is missing while the pairs were checked"
    DROPPED_UNCHECKED = "names drops while the pairs went unchecked"


listed(CheckReason)


class CheckReport(Contract):
    """What one run of root check found for the selection to act on: the root's phase, the cosine the pair check ran above, and the sessions the near-duplicate gate drops, one entry per session by the first pair that dropped it, sorted by session."""

    model_config = ConfigDict(extra="forbid")

    root: Text = Field(
        description="The tier checked, as given: the display, never the identity."
    )
    tier: TierName = Field(
        description="The tier checked, by its resolved folder's name: the identity the queues read, whatever the typed path or a link's name says."
    )
    phase: Phase = Field(
        description="The phase the root is in: sessions, with no pointer yet, or trajectories."
    )
    near_duplicate: Cosine | None = Field(
        description="The cosine the pair check ran above, --near-duplicate's or tier.yaml's; None when neither gave one and no pair was checked."
    )
    pairs_checked: bool = Field(
        description="Whether the near-duplicate pair check ran over the stores' rows above the cosine: False when it was skipped, with no embeddings file, no cosine or no row under a complete model, or unsayable; a report with False proves no pair."
    )
    dropped: list[DroppedSession] = Field(
        description="The sessions to drop, sorted by session, each with the pair that dropped it; empty when no pair passed the threshold."
    )

    @model_validator(mode="after")
    def a_checked_pair_has_its_cosine(self) -> Self:
        """Two pairings root check never writes are unrepresentable: pairs checked above no cosine, and drops named while the pairs went unchecked.

        Raises:
            RuleError: the cosine missing while the pairs were checked, or drops while they went unchecked, at the field.
        """

        if self.pairs_checked and self.near_duplicate is None:
            raise RuleError(("near_duplicate",), CheckReason.COSINE_MISSING)

        if not self.pairs_checked and self.dropped:
            raise RuleError(("dropped",), CheckReason.DROPPED_UNCHECKED)

        return self


# A session's place in its source's shortlist, from 1: the survey's quality rank, the queues' tie-break.
Rank = Annotated[int, Field(strict=True, ge=1)]


class QueueReason(Reason):
    """Every reason a queue or the queues artifact is refused for by a rule of its contract, each one fixed sentence."""

    DOMAIN_MISSING = "is missing on a private research bucket"
    DOMAIN_UNWANTED = (
        "is given on a bucket of another tier or pillar than private research"
    )
    SHARES_OVER_QUOTA = "sum past the quota"
    SOURCE_WITHOUT_SHARE = "names a source without a share"
    SESSION_AGAIN = "queues a session again"
    HEAD_DISAGREES = "holds other counts per source in its head than the shares"
    BUCKET_AGAIN = "queues a bucket again"
    TIER_UNCHECKED = "is a tier no check report covers"
    SESSION_IN_ANOTHER_QUEUE = "queues a session another queue holds"


listed(QueueReason)


class Queued(Contract):
    """One survivor in a queue: its source, its session in the staged tier, and its shortlist rank."""

    model_config = ConfigDict(extra="forbid")

    source: SourceName = Field(description="The source the session is under.")
    session_sha256: SessionId = Field(
        description="The session's id in the staged tier, the stem of its log."
    )
    rank: Rank = Field(description="The session's place in its source's shortlist.")


class Queue(Contract):
    """One bucket's queue: the bucket by tier, pillar and, for the private research pillar, domain; its quota; each source's weight and water-filled share of the quota; and every surviving candidate in traversal order.

    The first `quota` items are the head the draft keeps, the rest what it pulls on a drop; a bucket
    short of its quota has every item in the head.
    """

    model_config = ConfigDict(extra="forbid")

    tier: TierName = Field(description="The tier the bucket builds.")
    pillar: Pillar = Field(description="The bucket's pillar.")
    domain: Domain | None = Field(
        default=None,
        exclude_if=lambda domain: domain is None,
        description="The bucket's domain, on the private research pillar alone, whose buckets are one per domain; None, and left out, on every other bucket.",
    )
    quota: Count = Field(description="The trajectories the bucket is to hold.")
    dropped: Count = Field(
        description="The bucket's candidates the check report dropped, absent from the items."
    )
    shares: dict[SourceName, SourceShare] = Field(
        description="Per source with a survivor in the bucket, its weight and its share of the quota by the split with water-filling under the cap; the head of the items, the first quota of them or all when fewer, holds each source's share exactly."
    )
    items: list[Queued] = Field(
        description="Every surviving candidate of the bucket in traversal order, each source eligible while under its share and the rest following."
    )

    @property
    def id(self) -> str:
        """The bucket's id: <tier>/<pillar>, the domain after a slash on a domain bucket."""

        if self.domain is None:
            return f"{self.tier}/{self.pillar}"

        return f"{self.tier}/{self.pillar}/{self.domain}"

    @property
    def head(self) -> list[Queued]:
        """The head the draft keeps: the first `quota` items, or all of them when the bucket is short; the one cut, the validator's and every consumer's."""

        return self.items[: min(self.quota, len(self.items))]

    @model_validator(mode="after")
    def domain_on_a_private_research_bucket_alone(self) -> Self:
        """A private research bucket carries its domain and no other bucket carries one.

        Raises:
            RuleError: a private research bucket without a domain, or another bucket with one.
        """

        research = self.tier == "private" and self.pillar == "research"
        if research and self.domain is None:
            raise RuleError(("domain",), QueueReason.DOMAIN_MISSING)

        if not research and self.domain is not None:
            raise RuleError(("domain",), QueueReason.DOMAIN_UNWANTED)

        return self

    @model_validator(mode="after")
    def shares_within_the_quota(self) -> Self:
        """The shares sum to the quota at most.

        Raises:
            RuleError: the shares past the quota.
        """

        if sum(share.chosen for share in self.shares.values()) > self.quota:
            raise RuleError(("shares",), QueueReason.SHARES_OVER_QUOTA)

        return self

    @model_validator(mode="after")
    def items_under_the_shares(self) -> Self:
        """Every item's source has a share, no session is queued twice, and the head, the first `quota` items or all of them when fewer, holds each source's share exactly.

        The head is the `head` property, cut by the quota and the items, never by the shares, so
        shares short of it (zero shares over a full bucket among them) are refused; the slicer and
        the draft read the same property.

        Raises:
            RuleError: an item of a source without a share or a session queued again, by index; a head whose counts per source are not the shares.
        """

        seen: set[tuple[str, str]] = set()
        for index, item in enumerate(self.items):
            if item.source not in self.shares:
                raise RuleError(
                    ("items", index, "source"), QueueReason.SOURCE_WITHOUT_SHARE
                )

            if (item.source, item.session_sha256) in seen:
                raise RuleError(("items", index), QueueReason.SESSION_AGAIN)

            seen.add((item.source, item.session_sha256))

        counts = dict.fromkeys(self.shares, 0)
        for item in self.head:
            counts[item.source] += 1

        if any(counts[name] != share.chosen for name, share in self.shares.items()):
            raise RuleError(("items",), QueueReason.HEAD_DISAGREES)

        return self


# Why a shortlisted survivor sits in no queue: a private research candidate whose row carries no domain, or a candidate whose tier and pillar the quotas do not name.
LeftOutReason = Literal["no domain", "no quota"]


class LeftOut(Contract):
    """One shortlisted survivor no queue holds, by its source, its staged session and the reason: counted and listed, never dropped in silence."""

    model_config = ConfigDict(extra="forbid")

    source: SourceName = Field(description="The source the session is under.")
    session_sha256: SessionId = Field(
        description="The session's id in the staged tier."
    )
    reason: LeftOutReason = Field(description="Why no queue holds it.")


class Queues(Contract):
    """The queues artifact root queues writes beside the staging root: the ordering and the cap as data, the embedder the vectors came from, the shortlist and the check reports it was built from by hash, and one queue per bucket."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = Field(description="The file's shape version.")
    algorithm: Ordering = Field(description="The ordering inside every queue.")
    cap: Score = Field(
        description="The most of a bucket's quota one source takes while another source can still take, as a fraction of the quota."
    )
    embedder: GroupedId = Field(
        description="The embedding model every vector came from, as NAME:model, the one model the staged stores hold."
    )
    shortlist: Hash = Field(
        description="sha256 over the shortlist files read, their bytes in source order, lowercase hex."
    )
    check_reports: dict[TierName, Hash] = Field(
        description="sha256 over each check report's bytes by the tier it covers, lowercase hex: one report per staged tier, since a root check covers its own tier's pairs and the cross-tier pairs, never a sibling's own."
    )
    left_out: list[LeftOut] = Field(
        description="Every shortlisted survivor no queue holds, in the shortlists' order, each with its source, its staged session and the reason; empty when every survivor is queued."
    )
    queues: list[Queue] = Field(
        description="One queue per bucket, in the buckets' declared order; a bucket once, a staged session in one queue."
    )

    @model_validator(mode="after")
    def one_queue_per_bucket(self) -> Self:
        """Every bucket is queued once, and every queue holding items has its tier's check report in the artifact; an empty bucket of an unstaged tier needs none.

        Raises:
            RuleError: a bucket queued again, or a queue with items of a tier no check report covers, by index.
        """

        seen: set[str] = set()
        for index, queue in enumerate(self.queues):
            if queue.id in seen:
                raise RuleError(("queues", index), QueueReason.BUCKET_AGAIN)

            if queue.items and queue.tier not in self.check_reports:
                raise RuleError(("queues", index, "tier"), QueueReason.TIER_UNCHECKED)

            seen.add(queue.id)

        return self

    @model_validator(mode="after")
    def a_session_in_one_queue(self) -> Self:
        """Every staged session is queued once across the queues.

        Raises:
            RuleError: a session another queue holds, by the queue's and the item's index.
        """

        held: set[tuple[str, str, str]] = set()
        for index, queue in enumerate(self.queues):
            for place, item in enumerate(queue.items):
                key = (queue.tier, item.source, item.session_sha256)
                if key in held:
                    raise RuleError(
                        ("queues", index, "items", place),
                        QueueReason.SESSION_IN_ANOTHER_QUEUE,
                    )

                held.add(key)

        return self

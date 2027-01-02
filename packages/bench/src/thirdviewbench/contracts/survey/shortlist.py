"""The shortlist file: the source's best runs for a build, the trajectory candidates and the haystack candidates by their keys and counts, under the caps the two flags set."""

from typing import Literal

from pydantic import (
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from thirdviewbench.contracts.refusal import (
    Contract,
    Text,
)
from thirdviewbench.contracts.root import (
    DOMAINS,
    Count,
    Domain,
    Hash,
    NonEmpty,
    SessionId,
    SourceId,
    absent_when_none,
)
from thirdviewbench.contracts.survey.declared import RegistryName
from thirdviewbench.contracts.survey.tiers import Tier, TiersRan

# The shortlist's two lists, which a pick stands in: the trajectory candidates a build drafts from, and the haystack candidates it stacks around them.
PickKind = Literal["trajectory", "haystack"]


class Pick(Contract):
    """One shortlisted run: its keys, its counts, its tier and why it was picked, never a text field of the run."""

    model_config = ConfigDict(extra="forbid")

    raw_session_sha256: SessionId = Field(
        description="The session's raw hash, as the summary has it."
    )
    source_id: SourceId = Field(
        description="The session's id in its source, as the summary has it."
    )
    task_sha256: Hash = Field(
        description="The task's hash, as the summary has it, never the task's text."
    )
    session_model: NonEmpty | None = Field(
        description="The model that produced the run, None where the set records none."
    )
    repo_sha256: Hash | None = Field(
        description="The repository's hash, None without a repository, never its name."
    )
    task_kind: NonEmpty = Field(description="What kind of task the run attempted.")
    language: NonEmpty = Field(
        description="The programming language of the repository, or the natural language of a chat."
    )
    tokens: Count = Field(
        description="The run's length, in the survey's tokenizer, recorded: the reasons name the conversation tokens the lists rank by."
    )
    tier: Tier = Field(description="The session model's tier.")
    reasons: list[Text] = Field(
        description=(
            "Why this run and not another: the signals that placed it, its conversation tokens, the round-robin "
            "bucket and round that admitted it, and the tagged fallback when a run carrying a format tag filled "
            "the remainder."
        )
    )


class PickCounts(Contract):
    """How many sessions a list could take, took, and left."""

    model_config = ConfigDict(extra="forbid")

    eligible: int = Field(
        description="The stored sessions eligible for the list, each raw_session_sha256 once."
    )
    picked: int = Field(description="Of them, the sessions listed.")
    left_over: int = Field(
        description="Of them, the sessions not listed: eligible less picked."
    )


class DomainCounts(Contract):
    """The research pick's pool by domain, which its fill balances over.

    Per domain, every one of the five, the sessions eligible, picked and left; beside them the
    pool sessions carrying no domain by declaration, a source without the field or a table row
    declaring the task outside the five, counted and never a pick of the balanced fill.
    """

    model_config = ConfigDict(extra="forbid")

    domains: dict[Domain, PickCounts] = Field(
        description="Per domain, the five in the contract's order, the pool sessions eligible for the trajectory pick, picked and left over; a domain with no session reads zero throughout."
    )
    no_domain_field: PickCounts = Field(
        description="The pool sessions carrying no domain by declaration, the fact `no domain field` or `domain outside the five` on each: one counted bin, never a pick of the balanced fill, which fills no domain's slot with a task outside the five."
    )

    @model_validator(mode="after")
    def every_domain_counted(self) -> DomainCounts:
        """Every one of the five has its counts, so a hand-built record is never partial.

        Raises:
            ValueError: some of the five have no counts, said by how many.
        """

        missing = sum(1 for domain in DOMAINS if domain not in self.domains)
        if missing:
            raise ValueError(f"{missing} of the five domains have no counts")

        return self


class TrajectoryCandidates(Contract):
    """The runs a build drafts trajectories from: the pool's runs with no problem, tier by tier, spread by the diversity round-robin, the untagged runs first and the tagged ones only to fill the remainder.

    A research source's pool is balanced by domain before that, each domain filled by the same
    rule, and its counts per domain ride beside the two tag counts.
    """

    model_config = ConfigDict(extra="forbid")

    untagged: PickCounts = Field(
        description="The eligible sessions carrying neither format tag."
    )
    tagged: PickCounts = Field(
        description="The eligible sessions carrying a format tag, the fallback once the untagged ones run out."
    )
    by_domain: DomainCounts | None = Field(
        default=None,
        description="The research pick's balance by domain, on every research row, an empty pool's at zero; None, and absent when written, on a row of another pillar, whose pick has no domains to balance.",
    )
    picks: list[Pick] = Field(
        description="The candidates in pick order, at most the trajectories cap."
    )

    @model_serializer(mode="wrap")
    def written(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """The record as written, the by_domain key left out on a row of another pillar, where there is none."""

        return absent_when_none(handler(self), "by_domain")


class HaystackCandidates(Contract):
    """The whole sessions with no problem that a build stacks around a trajectory to its target length, the longest of each session model, or of a chat source's family, first, none of them a trajectory candidate."""

    model_config = ConfigDict(extra="forbid")

    counts: PickCounts = Field(
        description="The whole sessions with no problem that are no trajectory candidate."
    )
    picks: list[Pick] = Field(
        description="The candidates in pick order, at most the haystack cap."
    )


class ShortlistCaps(Contract):
    """The two flags' counts."""

    model_config = ConfigDict(extra="forbid")

    trajectories: int = Field(
        description="--shortlist-trajectories: the most trajectory candidates listed."
    )
    haystack: int = Field(
        description="--shortlist-haystack: the most haystack candidates listed."
    )


class Shortlist(Contract):
    """The shortlist file: the source's best runs for a build, computed from the final summaries, the tier table that ran and the caps, by the runs' keys and counts and never a text field of one."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = Field(description="The file's shape version.")
    source: Text = Field(description="The source's name in the registry.")
    registry: RegistryName = Field(
        description="The registry the source came from, its role: public for the package's own, else the --sources-dir registry's name."
    )
    caps: ShortlistCaps = Field(description="The two flags' counts.")
    tiers: TiersRan = Field(
        description="The tier table the picks' tiers and family buckets come from, as funnel.json records it."
    )
    trajectory_candidates: TrajectoryCandidates = Field(
        description="The runs to draft trajectories from."
    )
    haystack_candidates: HaystackCandidates = Field(
        description="The sessions to stack as haystack."
    )

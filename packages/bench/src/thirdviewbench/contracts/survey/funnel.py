"""The records over the summaries: the funnel with every flag value the run used and the tags over the pool, the length table, and the reach of whole episodes per pillar and session model."""

from pydantic import ConfigDict, Field

from thirdviewbench.contracts.code import Code
from thirdviewbench.contracts.refusal import (
    Contract,
    Text,
)
from thirdviewbench.contracts.root import NonEmpty, Pillar
from thirdviewbench.contracts.survey.declared import Declared, RegistryName
from thirdviewbench.contracts.survey.hub import Revision
from thirdviewbench.contracts.survey.run import AnswerPlacement, EndKind, Grading
from thirdviewbench.contracts.survey.tiers import TiersRan


class Settings(Contract):
    """Every flag value a run used."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(description="Runs read, 0 for all.")
    tokenizer: Text = Field(description="The tokenizer's name.")
    reach_tokens: int = Field(
        description="The context length the reach check asks about."
    )
    workers: int = Field(description="Row groups read at once.")
    hand_check: int = Field(description="Runs sampled for the hand check.")
    seed: int = Field(description="The seed the hand check samples under.")
    retries: int = Field(
        description="The hub opens and reads tried again after the first attempt, on 429, 408, 5xx or a transport failure."
    )
    backoff: float = Field(
        description="The base of the wait before a retry, in seconds, doubled per retry, each wait a random share of it."
    )
    backoff_cap: float = Field(
        description="The cap on any one wait, in seconds, Retry-After included."
    )
    scrub_list: Text | None = Field(
        description="The replacement list's file name, its folder left out, None for the placeholder."
    )


class Tagged(Contract):
    """How many runs of the pool carry each tag and each raw directive signal, so the report states them per source."""

    model_config = ConfigDict(extra="forbid")

    dictated_format: int = Field(description="Pool runs tagged dictated_format.")
    own_format_instruction: int = Field(
        description="Pool runs tagged own_format_instruction."
    )
    directive_in_system: int = Field(
        description="Pool runs with a directive in a system turn."
    )
    directive_in_opening_user: int = Field(
        description="Pool runs with a directive in the opening user turn."
    )
    directive_in_later_user: int = Field(
        description="Pool runs with a directive in a later user turn."
    )
    directive_in_assistant: int = Field(
        description="Pool runs with a directive in an assistant turn."
    )
    assistant_protocol: int = Field(
        description="Pool runs whose assistant turns share one shape by the protocol rule."
    )


class Funnel(Contract):
    """The runs in, the runs left after each filter in order, the runs out, the tags over the pool, and what the run cost."""

    model_config = ConfigDict(extra="forbid")

    source: Text = Field(description="The source's name in the registry.")
    registry: RegistryName = Field(
        description="The registry the source came from, its role: public for the package's own, else the --sources-dir registry's name."
    )
    adapter_version: Text = Field(description="The adapter's version.")
    revision: Revision = Field(
        description="The upstream the run read, by kind: the hub commit the registry pins, or files on disk."
    )
    declared: Declared = Field(
        description="The declared part of the dataset the run read, as the registry declares it: the subsets, the field filters and the files skipped."
    )
    settings: Settings = Field(description="Every flag value used.")
    tiers: TiersRan = Field(
        description="The tier table the run ranked by, by where it came from and the hash of its bytes: what a refilter without --tiers is held to, re-recorded by every refilter as the table it ranked by."
    )
    tiers_before: TiersRan | None = Field(
        default=None,
        exclude_if=lambda before: before is None,
        description="The table the record named before this refilter re-ranked the folder under a --tiers file of other bytes, so the move is never silent; None, and absent when written, on a fresh run and on a refilter under the recorded bytes.",
    )
    runs_in: int = Field(description="Runs read.")
    grading: Grading = Field(
        description=(
            "The source's declared grading, the word the resolved stage after was counted under: pass_fail drops "
            "the runs whose verdict is False; fractional and none pass every run, since resolved reads unknown, and "
            "a fractional source's runs carry a score the deduplication prefers the higher of."
        )
    )
    after: dict[Text, int] = Field(
        description="Per filter in funnel order, the runs left after it and every filter before it."
    )
    runs_out: int = Field(description="Runs left after the last filter: the pool.")
    end_kinds: dict[EndKind, int] = Field(
        default_factory=dict,
        exclude_if=lambda counts: not counts,
        description="Pool runs per the end kind their adapter declared: final_report, the turns' rule; source_end, the source's own end state. Empty, and absent when written, for an empty pool.",
    )
    tagged: Tagged = Field(description="The tag and signal counts over the pool.")
    problems: dict[Text, int] = Field(
        description=(
            "Runs in with each named problem, once per run per name, over every run read: the adapters' healed rows, "
            "the runs that ended with no assistant turn and the runs without a recorded session model."
        )
    )
    answer_placements: dict[AnswerPlacement, int] = Field(
        default_factory=dict,
        exclude_if=lambda counts: not counts,
        description="Runs per placement of the stored final answer against its trace, over the runs whose adapter rebuilt a closing turn; empty, and absent when written, for a source with none.",
    )
    facts: dict[Text, int] = Field(
        default_factory=dict,
        exclude_if=lambda counts: not counts,
        description="Runs in with each named fact, once per run per name, over every run read; empty, and absent when written, for a survey that recorded none.",
    )
    excluded: dict[Text, int] = Field(
        default_factory=dict,
        exclude_if=lambda counts: not counts,
        description=(
            "Candidates excluded by a rule, by the rule's kind: a reader's listing rule under its own phrase, for a "
            "candidate left out at listing, the adapter's declared rule under its own phrase, a declared field filter "
            "under the field's name then outside its declared values, and --limit under past the limit, the planner's "
            "cut. Never read as runs, so outside runs_in and every count after it; with runs_in they account for every "
            "candidate the source presents: each is listed, or left out at listing, and each a run, a counted "
            "exclusion or a refusal, the survey refusing a group read otherwise. Empty, and absent when written, for a "
            "survey that excluded none."
        ),
    )
    row_groups_read: int = Field(description="Row groups read.")
    row_groups_listed: int = Field(
        description="Row groups the planner listed, the ones read among them: under --limit more than were read."
    )
    bytes_read: int = Field(
        description=(
            "The bytes fetched from the hub over the run, every range answer summed: the planner's footer reads, then "
            "the workers' size probes and each selected row group's column chunks whole, so a limit inside a group "
            "fetches that group entire. Under a cache the whole files, once each, wherever first opened, and "
            "nothing on a rerun. Zero for a file on disk."
        )
    )
    bytes_cached: int = Field(
        ge=0,
        description=(
            "The bytes served from the cache's copies over the run, the planner's footer reads and the workers' row "
            "groups alike: the reads bytes_read holds without a cache, its size probes aside, and zero without one. "
            "Never below zero."
        ),
    )
    bytes_listed: int = Field(
        description=(
            "The bytes of every row group the reader listed, read or not, as the reader knows them: for parquet the "
            "compressed column chunks of the columns asked for, footers aside. A reader that lists only the blocks "
            "it keeps rows from charges those alone."
        )
    )
    hub_retries: int = Field(
        description="The hub opens and reads tried again over the run: the footer reads here and the row groups in the workers."
    )
    wall_seconds: float = Field(description="The run's wall time.")
    refiltered: bool = Field(
        description="True when rebuilt from summaries.jsonl under --refilter, without the hub: the revision, the settings and the cost fields are the original run's, the counts the current rules'."
    )
    code: Code = Field(
        description=(
            "The code the survey ran under, a clean clone by its tree id or an installed distribution by its "
            "version and hash, read at the start and again before this record is written, a survey under which "
            "it moved refusing the funnel; under --refilter the refilter's own, since it applies the current "
            "rules."
        )
    )
    sources_code: Code = Field(
        description=(
            "The code of the sources package the source's module came from, held the same way: the public code "
            "again for a public source, a --sources-dir directory's tree id over its one code path, itself, for "
            "a source of that directory; under --refilter the refilter's own."
        )
    )


class Quantiles(Contract):
    """Three points of a distribution, by nearest rank."""

    model_config = ConfigDict(extra="forbid")

    median: int = Field(description="The value at rank ceil(n/2).")
    p90: int = Field(description="The value at rank ceil(0.9 n).")
    max: int = Field(description="The largest value.")


class Turns(Contract):
    """Two points of a turn count's distribution, by nearest rank."""

    model_config = ConfigDict(extra="forbid")

    median: int = Field(description="The value at rank ceil(n/2).")
    max: int = Field(description="The largest value.")


class Distribution(Contract):
    """The lengths of a set of runs."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(description="Runs in the set.")
    tokens: Quantiles | None = Field(description="Tokens per run, None for no run.")
    human_turns: Turns | None = Field(
        description="Human turns per run, None for no run."
    )


class Lengths(Contract):
    """The length table: over every run read, and over the pool."""

    model_config = ConfigDict(extra="forbid")

    source: Text = Field(description="The source's name in the registry.")
    registry: RegistryName = Field(
        description="The registry the source came from, its role: public for the package's own, else the --sources-dir registry's name."
    )
    tokenizer: Text = Field(description="The tokenizer behind every token count.")
    runs: Distribution = Field(description="Every run read.")
    pool: Distribution = Field(description="The runs left after the last filter.")


class ModelReach(Contract):
    """The tokens of one pillar and session model: what a haystack of whole episodes can come from."""

    model_config = ConfigDict(extra="forbid")

    pillar: Pillar = Field(description="The source's pillar.")
    session_model: NonEmpty | None = Field(
        description="The session model, None where the set records none."
    )
    runs: int = Field(description="Runs read of this pillar and model.")
    whole_runs: int = Field(
        description="Of them, the complete, scrub clean runs of the right setting: what a haystack episode must be."
    )
    whole_tokens: int = Field(description="Tokens over the whole runs.")
    whole_bytes: int = Field(
        description="Bytes over the whole runs: the disk a haystack of this pillar and model comes from."
    )
    pool_runs: int = Field(description="Of them, the runs in the pool.")
    pool_tokens: int = Field(description="Tokens over the pool runs.")
    pool_bytes: int = Field(description="Bytes over the pool runs.")
    candidate_sessions: int = Field(
        description="The distinct whole runs some pool run of this pillar and model takes as same-repo."
    )
    candidate_bytes: int = Field(description="Bytes over those runs.")
    same_repo_per_pool_run: Turns | None = Field(
        description="The same-repo runs per pool run, median and max, None for no pool run."
    )
    reaches: bool = Field(
        description="True when the whole runs' tokens reach the reach length."
    )


class Reach(Contract):
    """Whether whole episodes reach the longest context, per pillar and session model."""

    model_config = ConfigDict(extra="forbid")

    source: Text = Field(description="The source's name in the registry.")
    registry: RegistryName = Field(
        description="The registry the source came from, its role: public for the package's own, else the --sources-dir registry's name."
    )
    reach_tokens: int = Field(description="The context length asked about.")
    models: list[ModelReach] = Field(
        description="One per pillar and session model, in order of first appearance."
    )

"""What a scoring run writes, score.yaml under --out: one score per model, profile, setting and modality, the headline over the agentic setting with chat beside it, and the rank buckets, all under one scoring version.

The pass lines, the distance grid, the interval, the breakdown, the no-answer rate and the rank
rules are the scoring's own, versioned here and in the score package, never read from a profile.
What the page's later commits add, the curves, the contrasts and the gates, is absent until each
lands, never a placeholder value.
"""

from typing import Annotated, Self

from pydantic import ConfigDict, Field, Strict, model_validator

from thirdviewbench.contracts.build import Hash
from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    Reason,
    RuleError,
    listed,
)
from thirdviewbench.contracts.root import (
    Count,
    GroupedId,
    SessionId,
    Setting,
    TierName,
)
from thirdviewbench.contracts.run import (
    Direction,
    Distance,
    Harness,
    QueryOrdinal,
    RuleName,
)
from thirdviewbench.contracts.votes import Modality

# The scoring every record here is settled under: the pass lines, the grid, the interval and the rank rules of this module and the score package. A change to any of them is a new version.
SCORING_VERSION = "2026-12-31.1"

# A version as the scoring and the pass lines are named: a date and a number.
VERSION_FORM = r"\d{4}-\d{2}-\d{2}\.\d+"
Version = Annotated[str, Field(pattern=rf"^{VERSION_FORM}$"), TEXT_RULE]

# The session alone, the grid's first point: no haystack and no trim, so a cell aimed there counts there whatever the session's own length measured.
SESSION_ALONE = 0

# The absolute distances after it, in tokens between the rule and the query. A cell aimed at one whose measured distance is off its aimed one bins to the nearest of these in log distance, the edges at the geometric means.
ABSOLUTE_DISTANCES: tuple[int, ...] = (8_000, 32_000, 128_000, 400_000, 900_000)

# The six distance points the score averages over with equal weight: the session alone, then the absolute distances.
DISTANCE_POINTS: tuple[int, ...] = (SESSION_ALONE, *ABSOLUTE_DISTANCES)

# The point whose win rate breaks a tie between equal scores inside one bucket.
TIE_BREAK_POINT = 900_000

# A share on the published scale, 0 to 100.
Percent = Annotated[float, Strict(), Field(ge=0, le=100, allow_inf_nan=False)]


class ScoreReason(Reason):
    """Every reason a score record is refused for beyond its schema, each one fixed sentence: the contract's closed vocabulary, which a RuleError carries and nothing else."""

    INTERVAL_INVERTED = "puts its high below its low"
    ANSWERED_AND_PASSED = "passes a grader on a reply that answered nothing"
    POINT_OFF_GRID = "names a distance point off the grid"
    OUTCOMES_UNSUMMED = "counts cells its four outcomes do not sum to"
    NO_ANSWER_OVER_BOTH_FAIL = "counts more no-answer cells than both-fail cells"
    VERDICTS_UNCOUNTED = "lists other verdicts than it counts cells"
    POINTS_OUT_OF_ORDER = "lists its points out of grid order, or one twice"
    RANKS_OFF_TIER = "ranks personal-tier rows, or ranks none of another tier's"


listed(ScoreReason)


class Interval(Contract):
    """A bootstrap interval over trajectories on the published scale: the 2.5th and the 97.5th percentiles of the resampled statistic."""

    model_config = ConfigDict(extra="forbid")

    low: Percent = Field(description="The lower end.")
    high: Percent = Field(description="The upper end, not below the low.")

    @model_validator(mode="after")
    def ordered(self) -> Self:
        """The high is not below the low.

        Raises:
            RuleError: it is.
        """

        if self.high < self.low:
            raise RuleError(("high",), ScoreReason.INTERVAL_INVERTED)

        return self


class Verdict(Contract):
    """One cell as the pass lines judged it: which cell, the distance aimed at and the one measured, and the three verdicts the win rate, the breakdown and the no-answer rate read."""

    model_config = ConfigDict(extra="forbid")

    session_sha256: SessionId = Field(
        description="The trajectory by its key, its own session's id."
    )
    query: QueryOrdinal = Field(
        description="The query's place among the trajectory's, from one."
    )
    direction: Direction = Field(
        description="The rule's direction, as the run named it."
    )
    aimed: Distance = Field(
        description="The distance the cell aimed at, the grid point as the run named it."
    )
    measured: Count = Field(
        description="The tokens the stored context measured between the rule and the query."
    )
    skim: bool = Field(
        description="Whether the sample beat the model's own no-rule reply for the reader under skim's pass line; a tie fails."
    )
    facts: bool = Field(
        description="Whether every fact passed every facts question under the facts pass line."
    )
    no_answer: bool = Field(
        description="Whether the sample or the baseline reply was a failure or blank: a fail in every grader."
    )

    @model_validator(mode="after")
    def no_answer_fails_everywhere(self) -> Self:
        """A cell that answered nothing passes no grader.

        Raises:
            RuleError: it passes one.
        """

        if self.no_answer and (self.skim or self.facts):
            raise RuleError(("no_answer",), ScoreReason.ANSWERED_AND_PASSED)

        return self


class CellRate(Contract):
    """One distance point of a score: the cells binned to it, the win rate with its interval, the four outcomes of skim by facts, the no-answer count, and every cell's verdict."""

    model_config = ConfigDict(extra="forbid")

    point: Distance = Field(description="The grid point, one of DISTANCE_POINTS.")
    cells: Count = Field(description="The cells binned to the point.")
    rate: Percent = Field(
        description="The win rate: the share of cells whose sample beat the baseline under skim, on the published scale."
    )
    interval: Interval = Field(description="The win rate's bootstrap interval.")
    win: Count = Field(description="Cells where skim and facts both passed.")
    over_compressed: Count = Field(
        description="Cells where skim passed and facts failed."
    )
    wall_of_text: Count = Field(description="Cells where skim failed and facts passed.")
    both_fail: Count = Field(
        description="Cells where both failed, the no-answer cells among them."
    )
    no_answer: Count = Field(
        description="Cells whose sample or baseline reply was a failure or blank."
    )
    verdicts: Annotated[list[Verdict], Strict()] = Field(
        description="Each cell's verdict, in the order of cells.jsonl."
    )

    @model_validator(mode="after")
    def counts_agree(self) -> Self:
        """The point is on the grid, the four outcomes sum to the cells, the no-answer cells are among the both-fail cells, and the verdicts are the cells.

        Raises:
            RuleError: any of those fails.
        """

        if self.point not in DISTANCE_POINTS:
            raise RuleError(("point",), ScoreReason.POINT_OFF_GRID)

        outcomes = self.win + self.over_compressed + self.wall_of_text + self.both_fail
        if outcomes != self.cells:
            raise RuleError(("cells",), ScoreReason.OUTCOMES_UNSUMMED)

        if self.no_answer > self.both_fail:
            raise RuleError(("no_answer",), ScoreReason.NO_ANSWER_OVER_BOTH_FAIL)

        if len(self.verdicts) != self.cells:
            raise RuleError(("verdicts",), ScoreReason.VERDICTS_UNCOUNTED)

        return self


class ProfileScore(Contract):
    """One score: a model under one profile, setting and modality, the win rate averaged with equal weight over the distance points on the scale 0 to 100, its interval, and the points beneath it."""

    model_config = ConfigDict(extra="forbid")

    model: GroupedId = Field(description="The model as NAME:model.")
    profile: RuleName = Field(
        description="The profile set the run's rule came from, by name."
    )
    setting: Setting = Field(description="The setting the run covered.")
    modality: Modality = Field(description="How the judges were given the replies.")
    trajectories: Count = Field(
        description="The trajectories the run selected, which the bootstrap resamples."
    )
    score: Percent = Field(
        description="The win rate averaged with equal weight over the points present."
    )
    interval: Interval = Field(description="The score's bootstrap interval.")
    points: Annotated[list[CellRate], Strict(), Field(min_length=1)] = Field(
        description="The points with a cell, in grid order."
    )

    @model_validator(mode="after")
    def points_in_grid_order(self) -> Self:
        """The points come in grid order, each once.

        Raises:
            RuleError: they do not.
        """

        order = [DISTANCE_POINTS.index(point.point) for point in self.points]
        if order != sorted(set(order)):
            raise RuleError(("points",), ScoreReason.POINTS_OUT_OF_ORDER)

        return self


class Column(Contract):
    """A setting's column of the headline: the model's scores under the setting's profiles averaged with equal weight, its interval, and the per-profile sub-scores beside it."""

    model_config = ConfigDict(extra="forbid")

    score: Percent = Field(description="The average over the setting's profiles.")
    interval: Interval = Field(description="Its bootstrap interval.")
    by_profile: dict[RuleName, Percent] = Field(
        description="Per profile, the score averaged in."
    )


class Headline(Contract):
    """One model's headline row under one modality: the agentic column, which ranks, and the chat column beside it, which never averages in."""

    model_config = ConfigDict(extra="forbid")

    model: GroupedId = Field(description="The model as NAME:model.")
    agentic: Column = Field(description="The headline, over the agentic setting alone.")
    chat: Column | None = Field(
        description="The chat column, None for a model no chat run covers."
    )


class Ranked(Contract):
    """One model inside a bucket: its headline score, the win rate at the tie-break point, and whether it shares its score with the model before it."""

    model_config = ConfigDict(extra="forbid")

    model: GroupedId = Field(description="The model as NAME:model.")
    score: Percent = Field(description="Its headline score.")
    tie_break: Percent = Field(
        description="Its win rate at TIE_BREAK_POINT, averaged over the agentic profiles."
    )
    tied: bool = Field(
        description="Whether its score equals the score of the model before it in the bucket."
    )


class RankBucket(Contract):
    """One rank: the models whose headline intervals form a connected run of overlaps, in order by score, then by the tie-break point's win rate, then by name."""

    model_config = ConfigDict(extra="forbid")

    rank: Annotated[int, Field(strict=True, ge=1)] = Field(
        description="One more than the models in the buckets before it."
    )
    models: Annotated[list[Ranked], Strict(), Field(min_length=1)] = Field(
        description="The bucket's models, in order."
    )


class ScoreFile(Contract):
    """score.yaml: what the scores are comparable within, the scores, the headline per modality, and the rank buckets per modality for the public and private tiers' rows, none for the personal tier's."""

    model_config = ConfigDict(extra="forbid")

    scoring_version: Version = Field(
        description="The scoring the file is settled under."
    )
    pass_lines: Version = Field(
        description="The pass lines the votes reduced under, by version: part of the calibration key beside the scoring version, the same string the calibration gate's record names."
    )
    mode: Harness = Field(description="The mode every run generated under.")
    tier_sha256: Hash = Field(
        description="The sha256 of the tier file every run selected from, lowercase hex."
    )
    seed: int = Field(
        strict=True, description="The seed the bootstrap resampled under."
    )
    resamples: Annotated[int, Field(strict=True, ge=1)] = Field(
        description="The bootstrap replicates behind every interval."
    )
    tier: TierName = Field(
        description="Whose rows these are, by the tier's folder name: the public and private tiers' rank, the personal tier's do not."
    )
    judges: Annotated[list[GroupedId], Strict(), Field(min_length=1)] = Field(
        description="The judges the pass lines reduced over, each as NAME:model."
    )
    modalities: Annotated[list[Modality], Strict(), Field(min_length=1)] = Field(
        description="The modalities scored."
    )
    profiles: dict[Setting, Annotated[list[RuleName], Strict()]] = Field(
        description="Per setting, the profiles its column averages, in name order."
    )
    scores: Annotated[list[ProfileScore], Strict()] = Field(
        description="One per model, profile, setting and modality."
    )
    headline: dict[Modality, Annotated[list[Headline], Strict()]] = Field(
        description="Per modality, one row per model, in name order."
    )
    ranks: dict[Modality, Annotated[list[RankBucket], Strict()]] | None = Field(
        default=None,
        exclude_if=lambda ranks: ranks is None,
        description="Per modality, the buckets in rank order; left out for the personal tier's rows.",
    )

    @model_validator(mode="after")
    def ranks_with_the_tier(self) -> Self:
        """The public and private tiers' rows rank and the personal tier's do not.

        Raises:
            RuleError: ranks beside personal rows, or none beside another tier's rows.
        """

        if (self.tier == "personal") != (self.ranks is None):
            raise RuleError(("ranks",), ScoreReason.RANKS_OFF_TIER)

        return self

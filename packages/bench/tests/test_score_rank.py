"""The rank over the scores: the agentic column averaged over the profiles with chat beside it, the buckets of overlapping intervals with the order inside one, the comparability every run is held to, and the file's shape."""

from fractions import Fraction
from pathlib import Path

import pytest
from helpers.endpoint import grouped
from helpers.score import JUDGES, MODEL_A, TIER_SHA256

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.run import RunPlan
from thirdviewbench.contracts.score import SCORING_VERSION, Interval, RankBucket
from thirdviewbench.score.pass_lines import PASS_LINES
from thirdviewbench.score.rank import (
    DEFAULT_SEED,
    Row,
    Settled,
    buckets_of,
    comparable,
    score_file,
)
from thirdviewbench.score.read import Panel, RunFolder, read_run
from thirdviewbench.score.util import ScoreError

PANEL = Panel(JUDGES, ("image",))
SETTLED = Settled(PANEL, DEFAULT_SEED, "public")


def given(root: Path, folder: str) -> GivenFolder:
    """A composed run as --runs would give it."""

    return GivenFolder(Given(f"runs/{folder}"), root / folder)


def runs(root: Path, *folders: str) -> list[RunFolder]:
    """The composed runs read, in the order given."""

    return [read_run(given(root, folder), PANEL) for folder in folders]


def row(
    name: str, score: float, low: float, high: float, tie_break: float = 0.0
) -> Row:
    """One model's headline as the buckets read it."""

    return Row(name, score, Interval(low=low, high=high), tie_break)


def shape(
    buckets: list[RankBucket],
) -> list[tuple[int, list[tuple[str, float, float, bool]]]]:
    """The buckets as rank, then each model's name, score, tie-break and tie flag."""

    return [
        (
            bucket.rank,
            [
                (ranked.model, ranked.score, ranked.tie_break, ranked.tied)
                for ranked in bucket.models
            ],
        )
        for bucket in buckets
    ]


def test_models_whose_intervals_overlap_share_one_bucket_in_score_order() -> None:
    """Two intervals that overlap are one rank, the higher score first and the tie flag off; a third apart from both is the next rank, numbered past the two."""

    buckets = buckets_of(
        [
            row("x:low", 40.0, 30.0, 50.0),
            row("x:top", 70.0, 60.0, 80.0),
            row("x:mid", 66.0, 58.0, 72.0),
        ]
    )

    assert shape(buckets) == [
        (1, [("x:top", 70.0, 0.0, False), ("x:mid", 66.0, 0.0, False)]),
        (3, [("x:low", 40.0, 0.0, False)]),
    ]


def test_a_bucket_is_a_connected_run_of_overlaps_not_a_pairwise_one() -> None:
    """The top and the bottom intervals never meet, and the middle one overlaps both: the three share one rank, since the overlap graph is connected."""

    buckets = buckets_of(
        [
            row("x:top", 80.0, 75.0, 85.0),
            row("x:mid", 70.0, 60.0, 80.0),
            row("x:low", 60.0, 55.0, 65.0),
        ]
    )

    assert [bucket.rank for bucket in buckets] == [1]
    assert [ranked.model for ranked in buckets[0].models] == ["x:top", "x:mid", "x:low"]


def test_touching_ends_overlap_and_a_gap_of_a_hundredth_does_not() -> None:
    """The intervals are closed on the published scale: a high equal to the next low is one bucket, one hundredth apart is two."""

    touching = buckets_of([row("x:a", 60.0, 50.0, 70.0), row("x:b", 75.0, 70.0, 80.0)])
    apart = buckets_of([row("x:a", 60.0, 50.0, 70.0), row("x:b", 75.0, 70.01, 80.0)])

    assert [bucket.rank for bucket in touching] == [1]
    assert [bucket.rank for bucket in apart] == [1, 2]


def test_equal_scores_in_a_bucket_are_broken_by_the_tie_break_then_by_name_with_the_tie_shown() -> (
    None
):
    """Three models at one score: the highest win rate at the tie-break point goes first, two equal tie-breaks fall to name order, and every model after the first carries the tie flag."""

    buckets = buckets_of(
        [
            row("x:b", 75.0, 60.0, 90.0, 0.0),
            row("x:a", 75.0, 60.0, 90.0, 0.0),
            row("x:c", 75.0, 60.0, 90.0, 33.33),
        ]
    )

    assert shape(buckets) == [
        (
            1,
            [
                ("x:c", 75.0, 33.33, False),
                ("x:a", 75.0, 0.0, True),
                ("x:b", 75.0, 0.0, True),
            ],
        )
    ]


def test_the_file_names_what_its_scores_are_comparable_within(score_runs: Path) -> None:
    """The scoring version, the mode, the tier file by its hash, the seed, the resamples, the tier, the judges, the modalities and the profiles per setting, so two files compare only when every one agrees."""

    file = score_file(
        runs(score_runs, "agentic-named", "agentic-rules", "chat-named"), SETTLED
    )

    assert (file.scoring_version, file.pass_lines, file.mode, file.tier_sha256) == (
        SCORING_VERSION,
        PASS_LINES,
        "replay",
        TIER_SHA256,
    )
    assert (file.seed, file.resamples, file.tier) == (DEFAULT_SEED, 1000, "public")
    assert file.judges == ["example:judge-1", "example:judge-2", "example:judge-3"]
    assert file.modalities == ["image"]
    assert file.profiles == {
        "agentic": ["example/named", "example/rules"],
        "chat": ["example/named"],
    }
    assert [
        (score.modality, score.setting, score.profile, score.model)
        for score in file.scores
    ] == [
        ("image", "agentic", "example/named", "example:model-a"),
        ("image", "agentic", "example/named", "example:model-b"),
        ("image", "agentic", "example/rules", "example:model-a"),
        ("image", "agentic", "example/rules", "example:model-b"),
        ("image", "chat", "example/named", "example:model-a"),
    ]


def test_the_headline_averages_the_agentic_profiles_and_keeps_chat_as_its_own_column(
    score_runs: Path,
) -> None:
    """Model A scores 66.67 and 83.33 under the two agentic profiles, 75.0 as the headline; its chat run's 50.0 stands beside it and never enters the average; model B has no chat run and no chat column."""

    file = score_file(
        runs(score_runs, "agentic-named", "agentic-rules", "chat-named"), SETTLED
    )
    a, b = file.headline["image"]

    assert (a.model, a.agentic.score, a.agentic.by_profile) == (
        "example:model-a",
        75.0,
        {"example/named": 66.67, "example/rules": 83.33},
    )
    assert a.chat is not None
    assert (a.chat.score, a.chat.by_profile) == (50.0, {"example/named": 50.0})
    assert (b.model, b.agentic.score, b.chat) == ("example:model-b", 75.0, None)
    assert a.agentic.interval.low <= 75.0 <= a.agentic.interval.high


def test_the_two_models_tie_at_the_headline_and_the_900k_point_breaks_it(
    score_runs: Path,
) -> None:
    """Both headline at 75.0 with overlapping intervals, one bucket; model A won two of three at 900k under the named profile and none under rules, 33.33 averaged, model B none anywhere, so A goes first and B carries the tie."""

    file = score_file(
        runs(score_runs, "agentic-named", "agentic-rules", "chat-named"), SETTLED
    )

    assert file.ranks is not None
    assert shape(file.ranks["image"]) == [
        (
            1,
            [
                ("example:model-a", 75.0, 33.33, False),
                ("example:model-b", 75.0, 0.0, True),
            ],
        )
    ]


def test_personal_tier_rows_are_named_as_such_and_never_ranked(
    score_runs: Path,
) -> None:
    """Under the personal tier the file says so and holds no ranks at all, so no personal row can stand beside a public one."""

    file = score_file(
        runs(score_runs, "agentic-named", "agentic-rules"),
        Settled(PANEL, DEFAULT_SEED, "personal"),
    )

    assert (file.tier, file.ranks) == ("personal", None)
    assert "ranks" not in file.model_dump(mode="json")
    assert [headline.model for headline in file.headline["image"]] == [
        "example:model-a",
        "example:model-b",
    ]


def test_the_seed_changes_the_intervals_and_nothing_else(score_runs: Path) -> None:
    """Another seed resamples otherwise: every score, verdict and rank stays, the intervals may move."""

    first = score_file(runs(score_runs, "agentic-named", "agentic-rules"), SETTLED)
    other = score_file(
        runs(score_runs, "agentic-named", "agentic-rules"), Settled(PANEL, 7, "public")
    )

    assert [score.score for score in first.scores] == [
        score.score for score in other.scores
    ]
    assert [
        score.model_dump(exclude={"interval", "points"}) for score in first.scores
    ] == [score.model_dump(exclude={"interval", "points"}) for score in other.scores]
    assert first.seed != other.seed


def replan(run: RunFolder, **changes: object) -> RunFolder:
    """The run with its plan's fields changed."""

    plan = RunPlan.model_validate({**run.plan.model_dump(), **changes})

    return RunFolder(run.given, plan, run.models, run.judged)


def test_runs_that_do_not_compare_are_refused_by_their_place_among_runs(
    score_runs: Path,
) -> None:
    """Another tier file, a setting and profile covered twice, agentic runs over other models, a chat run over a model no agentic run names, and no agentic run at all: each said by the runs' positions, never by a file's hash or a model's name."""

    named, rules, chat = runs(
        score_runs, "agentic-named", "agentic-rules", "chat-named"
    )

    with pytest.raises(
        ScoreError, match=r"^--runs: run 2 of 2: another tier file than run 1$"
    ):
        comparable([named, replan(rules, tier_sha256="4" * 64)])
    with pytest.raises(
        ScoreError,
        match=r"^--runs: run 2 covers the setting and profile of run 1 again$",
    ):
        comparable([named, named])
    with pytest.raises(
        ScoreError, match=r"^--runs: run 2 names other models than run 1$"
    ):
        comparable(
            [named, RunFolder(rules.given, rules.plan, (MODEL_A,), rules.judged)]
        )
    with pytest.raises(
        ScoreError, match=r"^--runs: run 1 names a model no agentic run names$"
    ):
        comparable(
            [
                RunFolder(chat.given, chat.plan, (grouped("model-c"),), chat.judged),
                named,
            ]
        )
    with pytest.raises(
        ScoreError,
        match=r"^--runs: no run covers the agentic setting, which the headline is over$",
    ):
        comparable([chat])
    assert comparable([chat, rules, named]) is None


def test_the_headline_interval_pairs_the_runs_resamples_replicate_by_replicate(
    score_runs: Path,
) -> None:
    """The headline's interval is over the per-profile replicates averaged at the same index, so it is an interval of the headline itself and sits around 75.0 within the two profiles' own."""

    file = score_file(runs(score_runs, "agentic-named", "agentic-rules"), SETTLED)
    a = file.headline["image"][0]
    named, rules = (score for score in file.scores if score.model == "example:model-a")

    assert a.agentic.interval.low >= min(named.interval.low, rules.interval.low)
    assert a.agentic.interval.high <= max(named.interval.high, rules.interval.high)
    assert Fraction(2, 3) < Fraction(3, 4) < Fraction(5, 6)

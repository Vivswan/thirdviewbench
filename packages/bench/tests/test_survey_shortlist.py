"""The shortlist over hand-written rows: the fill tier by tier, the round-robin, the tagged fallback, the haystack apart from the trajectory picks, the refilter's byte-identical file, the caps, no text of a run in it, the research balance by domain.

The fill is the same in every order of the contenders.
"""

import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from itertools import permutations
from pathlib import Path

import pytest
from helpers.survey import PINNED, issue_row, with_tool_output

from thirdviewbench.contracts.root import DOMAINS
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import DOMAIN_OUTSIDE_FIVE, NO_DOMAIN_FIELD
from thirdviewbench.contracts.survey.shortlist import (
    DomainCounts,
    Pick,
    PickCounts,
    Shortlist,
    ShortlistCaps,
    TrajectoryCandidates,
)
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.data.survey.outputs.outputs import write_json
from thirdviewbench.data.survey.passes.settle import contenders_of
from thirdviewbench.data.survey.passes.shortlist import (
    Contender,
    sessions_of,
    shortlist_of,
)
from thirdviewbench.data.survey.refilter import refilter
from thirdviewbench.data.survey.rules.rules import key_of
from thirdviewbench.data.survey.run import Options, survey
from thirdviewbench.data.survey.sources.records import Row
from thirdviewbench.testing import options_of, rows_file, rows_of, summaries_in

# The leaderboard rows carry a model, a repository and a language per row, so every bucket axis but the task kind varies.
SOURCE = "example-issues"

# Five runs in stream order, each on a task of its own, one per tier and quality, the longer final message the
# better: the fill order is tier 1, then tier 2 by the final stretch, then tier 3 by it, never the stream order. No
# two final messages are alike, since two runs with one text are one stored session.
TIER_ROWS = [
    {"canonical_model": "example-model-a", "words": 9},
    {"canonical_model": "Qwen3-Coder", "words": 5},
    {"canonical_model": "example-model-b", "words": 4},
    {"canonical_model": "claude-opus-5", "words": 3},
    {"canonical_model": "deepseek-v4", "words": 7},
]

# The models of TIER_ROWS in fill order, each with its tier.
TIER_ORDER = [
    ("claude-opus-5", 1),
    ("deepseek-v4", 2),
    ("Qwen3-Coder", 2),
    ("example-model-a", 3),
    ("example-model-b", 3),
]

# Three whole, unresolved runs no trajectory takes, the longest first within each model: with TIER_ROWS they make
# one source of five pool runs and three haystack sessions.
HAYSTACK_ROWS = [
    {"canonical_model": "example-model-a", "words": 40, "resolved": 0},
    {"canonical_model": "example-model-b", "words": 35, "resolved": 0},
    {"canonical_model": "example-model-a", "words": 30, "resolved": 0},
]

# Per bucket axis, the four runs of one bucket and the two of another, how a pick shows the axis, and the pick order:
# the four and the two alternate until the two run out, the better-ranked bucket first. The four outrank the two by
# their longer final messages, except on the length axis, where the long runs are the two. One family in two
# spellings is one bucket, so its runs come by rank alone.
AXIS_CASES = [
    pytest.param(
        [{"repo": "example-org/alpha", "words": words} for words in (9, 10, 11, 12)],
        [{"repo": "example-org/beta", "words": words} for words in (5, 6)],
        lambda pick: pick.repo_sha256,
        [key_of(repo) for repo in ("example-org/alpha", "example-org/beta")] * 2
        + [key_of("example-org/alpha")] * 2,
        id="repository",
    ),
    pytest.param(
        [{"canonical_model": "example-model-a", "words": w} for w in (9, 10, 11, 12)],
        [{"canonical_model": "example-model-b", "words": w} for w in (5, 6)],
        lambda pick: pick.session_model,
        ["example-model-a", "example-model-b"] * 2 + ["example-model-a"] * 2,
        id="model family",
    ),
    pytest.param(
        [{"programming_language": "python", "words": w} for w in (9, 10, 11, 12)],
        [{"programming_language": "go", "words": w} for w in (5, 6)],
        lambda pick: pick.language,
        ["python", "go"] * 2 + ["python"] * 2,
        id="language",
    ),
    pytest.param(
        [{"words": words} for words in (5, 6, 7, 8)],
        [{"words": words} for words in (5000, 5001)],
        lambda pick: pick.tokens >= 4000,
        [True, False] * 2 + [False] * 2,
        id="length bucket",
    ),
    pytest.param(
        [{"canonical_model": "claude-opus-4-5", "words": w} for w in (9, 10, 11, 12)],
        [{"canonical_model": "claude-opus-5", "words": w} for w in (5, 6)],
        lambda pick: pick.session_model,
        ["claude-opus-4-5"] * 4 + ["claude-opus-5"] * 2,
        id="one family in two spellings",
    ),
]


# Four clean pool runs, each on a task of its own, the first two one stored session under two repositories and one
# rank, the other two apart in length: under caps 2/1 the row kept for the shared session decides the second
# trajectory pick and the haystack pick, so the keeper must come from the rows' keys and never from their order.
SHARED_SESSION_CASES = [
    {"repo": "example-org/alpha", "words": 12},
    {"repo": "example-org/beta", "words": 12},
    {"repo": "example-org/alpha", "words": 10},
    {"repo": "example-org/beta", "words": 6},
]


def leaderboard_rows(cases: Sequence[Mapping[str, object]]) -> list[Row]:
    """One leaderboard run per case over the second hand-written row, run-0001 on, each on a task of its own so each takes its slot, with the case's words and columns."""

    base = rows_of(PINNED, SOURCE)[1]

    return [
        issue_row(
            base,
            trajectory_id=f"run-{index:04d}",
            instance_id=f"example-org__alpha-{index}",
            **case,
        )
        for index, case in enumerate(cases, 1)
    ]


def shortlisted(
    source: str, folder: Path, rows: list[Row] | None = None, **caps: int
) -> tuple[Shortlist, dict[str, str]]:
    """The shortlist file of a survey over the rows, or the source's own, under the folder and the caps given, with each run's raw_session_sha256 by its source id."""

    options = options_of(PINNED, source, folder)
    if rows is not None:
        entries = (FileEntry(path=str(rows_file(PINNED, source, folder, rows))),)
        options = replace(options, source=replace(options.source, entries=entries))
    if caps:
        options = replace(options, shortlist=ShortlistCaps(**caps))

    survey(options)

    shortlist = Shortlist.model_validate_json(
        (options.out / "shortlist.json").read_text(encoding="utf-8")
    )
    by_source_id = {
        summary.source_id: summary.raw_session_sha256
        for summary in summaries_in(options.out / "summaries.jsonl")
    }

    return shortlist, by_source_id


@pytest.mark.parametrize("cap", [2, 3, 5])
def test_trajectory_candidates_fill_tier_by_tier_then_by_the_quality_signals(
    cap: int, tmp_path: Path
) -> None:
    """With one tier-1 run among five, a cap of two takes it and the better tier-2 run, three adds the other tier-2 run, five reaches tier 3, the longer final stretch first within a tier, whatever the stream order.

    A fill by stream order or by length alone would differ at every cap.
    """

    shortlist, _ = shortlisted(
        SOURCE, tmp_path, leaderboard_rows(TIER_ROWS), trajectories=cap, haystack=0
    )

    picks = shortlist.trajectory_candidates.picks
    assert [(pick.session_model, pick.tier) for pick in picks] == TIER_ORDER[:cap]
    assert shortlist.trajectory_candidates.untagged == PickCounts(
        eligible=5, picked=cap, left_over=5 - cap
    )


@pytest.mark.parametrize(("many", "few", "shown", "expected"), AXIS_CASES)
def test_the_round_robin_alternates_two_buckets_on_each_axis_and_one_family_spelled_twice_is_one(
    many: list[dict[str, object]],
    few: list[dict[str, object]],
    shown: Callable[[Pick], object],
    expected: list[object],
    tmp_path: Path,
) -> None:
    """Four pool runs in one bucket and two in another alternate in the picks until the two run out, on each axis of the bucket in turn, while two spellings of one model family share a bucket and come by rank.

    By rank alone the four, all better, would come first on every axis.
    """

    rows = leaderboard_rows([*many, *few])

    shortlist, _ = shortlisted(SOURCE, tmp_path, rows, trajectories=6, haystack=0)

    assert [shown(pick) for pick in shortlist.trajectory_candidates.picks] == expected


@pytest.mark.parametrize("cap", [2, 3])
def test_tagged_runs_fill_only_the_remainder_after_the_untagged_and_say_so(
    cap: int, tmp_path: Path
) -> None:
    """Two untagged pool runs and one whose opening turn dictates a format: a cap of two lists the untagged alone, three admits the tagged run last with the tag named in its reasons, and the counts say which supply each pick came from."""

    rows = leaderboard_rows([{"words": 5}, {"words": 6}])
    tagged = issue_row(
        rows_of(PINNED, SOURCE)[3],
        5,
        trajectory_id="run-tagged",
        instance_id="example-org__alpha-3",
    )

    shortlist, by_source_id = shortlisted(
        SOURCE, tmp_path, [tagged, *rows], trajectories=cap, haystack=0
    )

    picks = shortlist.trajectory_candidates.picks
    tagged_picks = [
        pick for pick in picks if pick.raw_session_sha256 == by_source_id["run-tagged"]
    ]
    assert len(picks) == cap
    assert shortlist.trajectory_candidates.untagged == PickCounts(
        eligible=2, picked=2, left_over=0
    )
    assert shortlist.trajectory_candidates.tagged == PickCounts(
        eligible=1, picked=cap - 2, left_over=3 - cap
    )
    assert all(
        "tagged fallback" not in reason for pick in picks[:2] for reason in pick.reasons
    )
    if cap == 2:
        assert tagged_picks == []
        return

    assert picks[-1] is tagged_picks[0]
    assert picks[-1].reasons[-1] == "tagged fallback: dictated_format"


def test_haystack_candidates_are_the_longest_clean_whole_sessions_per_model_and_none_a_trajectory_pick(
    tmp_path: Path,
) -> None:
    """Whole unresolved runs of two models, a resolved run longer than all of them, and a run with no tool call: the haystack takes the unresolved runs longest first per model, round by round over the models.

    Never the resolved run, which is a trajectory pick, and never the run that is not whole.
    """

    rows = leaderboard_rows(
        [
            *HAYSTACK_ROWS,
            {"canonical_model": "example-model-b", "words": 10, "resolved": 0},
            {"canonical_model": "example-model-a", "words": 20, "resolved": 0},
            {"canonical_model": "example-model-a", "words": 50},
            {"canonical_model": "example-model-a", "words": 45, "tools": False},
        ]
    )

    shortlist, by_source_id = shortlisted(SOURCE, tmp_path, rows)

    trajectory_ids = [
        pick.raw_session_sha256 for pick in shortlist.trajectory_candidates.picks
    ]
    haystack = shortlist.haystack_candidates
    assert trajectory_ids == [by_source_id["run-0006"]]
    assert [pick.raw_session_sha256 for pick in haystack.picks] == [
        by_source_id[f"run-{index:04d}"] for index in (1, 2, 3, 4, 5)
    ]
    assert [pick.session_model for pick in haystack.picks] == [
        "example-model-a",
        "example-model-b",
        "example-model-a",
        "example-model-b",
        "example-model-a",
    ]
    assert haystack.counts == PickCounts(eligible=5, picked=5, left_over=0)
    assert set(trajectory_ids).isdisjoint(
        pick.raw_session_sha256 for pick in haystack.picks
    )
    assert [pick.reasons for pick in haystack.picks[:3]] == [
        ["conversation tokens 77", "bucket: model=example-model-a", "round 1"],
        ["conversation tokens 72", "bucket: model=example-model-b", "round 1"],
        ["conversation tokens 67", "bucket: model=example-model-a", "round 2"],
    ]


def test_a_planted_tool_output_moves_no_bucket_and_no_haystack_rank(
    tmp_path: Path,
) -> None:
    """A trajectory pick carrying a five-thousand-word tool output stays in the under-4k bucket, and of two whole unresolved runs of one model the longer reply stacks first though the other's output makes it the longer whole.

    The reasons name each pick's conversation tokens. Under the raw total the pick sat in the 4k
    to 16k bucket and the run with the output stacked first.
    """

    rows = leaderboard_rows(
        [{"words": 9}, {"words": 35, "resolved": 0}, {"words": 30, "resolved": 0}]
    )
    rows[0] = with_tool_output(rows[0], 5000)
    rows[2] = with_tool_output(rows[2], 5000)

    shortlist, by_source_id = shortlisted(SOURCE, tmp_path, rows)

    counts = {
        summary.raw_session_sha256: summary.rank.conversation_tokens
        for summary in summaries_in(tmp_path / "out" / "summaries.jsonl")
    }
    (pick,) = shortlist.trajectory_candidates.picks
    assert pick.tokens > 5000
    assert counts[pick.raw_session_sha256] < 4000
    assert pick.reasons[-3:-1] == [
        f"conversation tokens {counts[pick.raw_session_sha256]}",
        "bucket: family=example-model-b, repository=c18f332e204503d8b24d313f64448e652e9e5985b6671f5d3da3a4964e2c757b, kind=issue, language=python, length=under 4k",
    ]
    haystack = shortlist.haystack_candidates.picks
    assert [pick.raw_session_sha256 for pick in haystack] == [
        by_source_id["run-0002"],
        by_source_id["run-0003"],
    ]
    assert haystack[1].tokens > haystack[0].tokens
    assert [pick.reasons[0] for pick in haystack] == [
        f"conversation tokens {counts[pick.raw_session_sha256]}" for pick in haystack
    ]
    assert (
        counts[haystack[0].raw_session_sha256] > counts[haystack[1].raw_session_sha256]
    )


def test_refilter_writes_the_shortlist_the_fresh_run_wrote_byte_for_byte(
    tmp_path: Path,
) -> None:
    """A refilter over the saved summaries, its files pointed at nothing readable, must write the shortlist the fresh run wrote, under the command's own caps: the shortlist is a function of the final summaries and the caps alone."""

    options = replace(
        options_of(PINNED, "example-issues", tmp_path),
        shortlist=ShortlistCaps(trajectories=2, haystack=1),
    )
    survey(options)
    fresh = (options.out / "shortlist.json").read_bytes()
    later = replace(
        options,
        source=replace(
            options.source, entries=(FileEntry(path=str(tmp_path / "gone.parquet")),)
        ),
    )

    refilter(later)

    assert (options.out / "shortlist.json").read_bytes() == fresh
    assert len(json.loads(fresh)["trajectory_candidates"]["picks"]) == 2


def test_the_caps_change_the_counts_and_the_lists_lengths_and_nothing_else(
    tmp_path: Path,
) -> None:
    """Under --shortlist-trajectories 2 --shortlist-haystack 1 the file holds the first two trajectory picks and the first haystack pick of the default run, the caps and the counts moved with them, and every other byte the same.

    The pool runs the smaller cap leaves out join the haystack's supply, all shorter than its first
    pick here.
    """

    rows = leaderboard_rows([*TIER_ROWS, *HAYSTACK_ROWS])
    (tmp_path / "default").mkdir()
    (tmp_path / "capped").mkdir()

    default, _ = shortlisted(SOURCE, tmp_path / "default", rows)
    capped, _ = shortlisted(
        SOURCE, tmp_path / "capped", rows, trajectories=2, haystack=1
    )

    trajectories = default.trajectory_candidates
    haystack = default.haystack_candidates
    assert (len(trajectories.picks), len(haystack.picks)) == (5, 3)
    assert capped == default.model_copy(
        update={
            "caps": ShortlistCaps(trajectories=2, haystack=1),
            "trajectory_candidates": trajectories.model_copy(
                update={
                    "untagged": PickCounts(eligible=5, picked=2, left_over=3),
                    "picks": trajectories.picks[:2],
                }
            ),
            "haystack_candidates": haystack.model_copy(
                update={
                    "counts": PickCounts(eligible=6, picked=1, left_over=5),
                    "picks": haystack.picks[:1],
                }
            ),
        }
    )


def test_no_text_field_of_a_run_reaches_the_shortlist_file(tmp_path: Path) -> None:
    """A sentence planted in a run's final message, its task's name and its repository's name stand in the summaries and nowhere in shortlist.json, while the run itself is a pick: the file carries keys and counts alone."""

    marker = "the heron waits by the tide pool until the ferry horn sounds"
    base = rows_of(PINNED, SOURCE)[1]
    trajectory = json.loads(str(base["trajectory"]))
    for event in trajectory["events"]:
        if event["type"] == "final_message":
            event["content"] = marker
    planted = {
        **base,
        "instance_id": "example-org__heron-ferry-1",
        "repo": "example-org/heron-ferry",
        "trajectory": json.dumps(trajectory),
    }

    shortlist, by_source_id = shortlisted(SOURCE, tmp_path, [planted])

    summaries = (tmp_path / "out" / "summaries.jsonl").read_text(encoding="utf-8")
    written = (tmp_path / "out" / "shortlist.json").read_text(encoding="utf-8")
    assert [
        pick.raw_session_sha256 for pick in shortlist.trajectory_candidates.picks
    ] == [by_source_id["run-0002"]]
    assert "heron" in summaries
    assert "heron" not in written
    assert "tide" not in written


def test_a_session_under_two_rows_is_kept_by_its_keys_in_the_forward_and_the_reversed_stream(
    tmp_path: Path,
) -> None:
    """Two rows of one stored session, alike in rank, were once resolved by arrival, so the diversity bucket and the capped picks changed with the stream's order.

    Through the whole survey forward and reversed: the row with the smaller task key is the
    session's in both, the first pick carries that key, the second comes from the other
    repository, the haystack pick from the kept one's, and the two files are one byte for byte.
    """

    rows = leaderboard_rows(SHARED_SESSION_CASES)
    shortlists = {}
    written = {}
    for name, ordered in (("forward", rows), ("reversed", rows[::-1])):
        (tmp_path / name).mkdir()
        shortlists[name], _ = shortlisted(
            SOURCE, tmp_path / name, ordered, trajectories=2, haystack=1
        )
        written[name] = (tmp_path / name / "out" / "shortlist.json").read_bytes()

    kept_key = min(key_of("example-org__alpha-1"), key_of("example-org__alpha-2"))
    picks = shortlists["forward"].trajectory_candidates.picks
    haystack = shortlists["forward"].haystack_candidates.picks
    assert written["forward"] == written["reversed"]
    assert picks[0].task_sha256 == kept_key
    assert picks[1].repo_sha256 != picks[0].repo_sha256
    assert [pick.repo_sha256 for pick in haystack] == [picks[0].repo_sha256]


def test_a_pick_carries_the_source_id_of_the_summary_row_it_stands_for(
    tmp_path: Path,
) -> None:
    """Each pick's source_id is its summary row's: over the shared-session stream, the kept row's and never its twin's under the same raw_session_sha256, so a reader of shortlist.json names the session in its source without the summaries beside it.

    A source id copied from the other row of a stored session would pass every other field.
    """

    rows = leaderboard_rows(SHARED_SESSION_CASES)
    shortlist, _ = shortlisted(SOURCE, tmp_path, rows, trajectories=2, haystack=1)
    rows_by_source_id = {
        summary.source_id: summary
        for summary in summaries_in(tmp_path / "out" / "summaries.jsonl")
    }
    picks = [
        *shortlist.trajectory_candidates.picks,
        *shortlist.haystack_candidates.picks,
    ]

    assert len(picks) == 3
    assert len(rows_by_source_id) == 4
    assert [
        (
            rows_by_source_id[pick.source_id].raw_session_sha256,
            rows_by_source_id[pick.source_id].task_sha256,
        )
        for pick in picks
    ] == [(pick.raw_session_sha256, pick.task_sha256) for pick in picks]


@pytest.mark.parametrize(
    "resolved", [1, 0], ids=["resolved, the pool's slot", "unresolved, the haystack"]
)
def test_two_rows_alike_but_for_their_source_id_give_one_shortlist_in_either_order(
    resolved: int, tmp_path: Path
) -> None:
    """Two rows of one stored session, alike in every key and every text but their ids, once took the deduplication slot or the session by arrival, so the pick's source id and the file's bytes changed with the stream's order.

    The source id is the last tie-break of the slot rank and the session rank, so the smaller id
    wins in both orders, in the pool and among the whole runs alike.
    """

    base = rows_of(PINNED, SOURCE)[1]
    ids = [f"run-{number:04d}" for number in (1, 2)]
    rows = [
        issue_row(
            base,
            words=9,
            trajectory_id=source_id,
            instance_id="example-org__alpha-1",
            resolved=resolved,
        )
        for source_id in ids
    ]
    written = {}
    picks = {}
    for name, ordered in (("forward", rows), ("reversed", rows[::-1])):
        (tmp_path / name).mkdir()
        shortlist, _ = shortlisted(
            SOURCE, tmp_path / name, ordered, trajectories=1, haystack=1
        )
        written[name] = (tmp_path / name / "out" / "shortlist.json").read_bytes()
        picks[name] = [
            *shortlist.trajectory_candidates.picks,
            *shortlist.haystack_candidates.picks,
        ]

    assert written["forward"] == written["reversed"]
    # The rule under test: the smaller of the two planted ids keeps the slot, whichever came first.
    keeper = min(ids)
    assert {
        name: [pick.source_id for pick in named] for name, named in picks.items()
    } == {
        "forward": [keeper],
        "reversed": [keeper],
    }


def shortlist_bytes(
    written: Shortlist, options: Options, summaries: Sequence[RunSummary], path: Path
) -> bytes:
    """The shortlist file the fill writes over the summaries in the order given, through the run's own projection and writer, under everything else the written shortlist records: its source, registry, caps and tiers."""

    write_json(
        path,
        shortlist_of(
            written.source,
            written.registry,
            options.source.pillar,
            written.caps,
            written.tiers,
            contenders_of(summaries, options.tiers),
        ),
    )

    return path.read_bytes()


def test_the_shortlist_is_the_same_in_every_order_of_the_contenders(
    tmp_path: Path,
) -> None:
    """The shortlist is a function of the set of summaries: the shared-session stream's final summaries in every order of the four, projected and filled as the run does it, write the file the run wrote byte for byte.

    Nothing from the projection on reads the stream's order, and an order that differs is named
    by its source ids. The two rows of one stored session reach the fill as two contenders
    under one raw_session_sha256, which the session rank settles by the keys.
    """

    rows = leaderboard_rows(SHARED_SESSION_CASES)
    shortlisted(SOURCE, tmp_path, rows, trajectories=2, haystack=1)
    options = options_of(PINNED, SOURCE, tmp_path)
    written = (tmp_path / "out" / "shortlist.json").read_bytes()
    shortlist = Shortlist.model_validate_json(written)
    summaries = summaries_in(tmp_path / "out" / "summaries.jsonl")
    names = [summary.source_id for summary in summaries]
    scratch = tmp_path / "shortlist.json"

    forward = shortlist_bytes(shortlist, options, summaries, scratch)
    differing = [
        [names[at] for at in order]
        for order in permutations(range(len(summaries)))
        if shortlist_bytes(shortlist, options, [summaries[at] for at in order], scratch)
        != written
    ]

    assert len(names) == 4
    assert len({summary.raw_session_sha256 for summary in summaries}) == 3
    assert forward == written
    assert differing == [], (
        f"the shortlist differs from the run's under the stream orders {differing}"
    )


@pytest.fixture(scope="module")
def research_out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The posttrainbench survey's published --out folder, run once over the source's own rows: a case that edits the saved summaries and refilters works on a copy of it."""

    folder = tmp_path_factory.mktemp("posttrainbench")
    survey(options_of(PINNED, "posttrainbench", folder))

    return folder / "out"


def research_options(research_out: Path, folder: Path) -> Options:
    """The posttrainbench run's options under `folder`, its --out the module's one run copied there, as a fresh survey leaves it."""

    options = options_of(PINNED, "posttrainbench", folder)
    shutil.copytree(research_out, options.out)

    return options


def test_a_research_pool_is_balanced_by_domain_and_a_session_without_one_is_counted_never_binned(
    research_out: Path, tmp_path: Path
) -> None:
    """The research pick takes the domains round by round, so a domain's second-best session waits on every other domain's best, and the per-domain counts ride on the file.

    A pool session with no domain by declaration is counted under its own key, never a trajectory
    pick, and left to the haystack. The whole-source pin gives every posttrainbench run ml; the
    saved summaries are edited so the four pool sessions read ml, ml, physics and a declared
    absence, in the fill's own order, and the refilter picks under a cap of two. By rank alone the
    two ml sessions would fill the cap; balanced, the physics session takes the second slot, and
    the session declared without a domain is a haystack pick.
    """

    options = research_options(research_out, tmp_path)
    before = Shortlist.model_validate_json(
        (options.out / "shortlist.json").read_text(encoding="utf-8")
    )
    ranked = [pick.raw_session_sha256 for pick in before.trajectory_candidates.picks]
    edited = dict(zip(ranked, ("ml", "ml", "physics", NO_DOMAIN_FIELD), strict=True))
    summaries = options.out / "summaries.jsonl"
    lines = []
    for line in summaries.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["raw_session_sha256"] in edited:
            record = formed(record, edited[record["raw_session_sha256"]])
        lines.append(json.dumps(record, separators=(",", ":")) + "\n")
    summaries.write_text("".join(lines), encoding="utf-8")

    refilter(replace(options, shortlist=ShortlistCaps(trajectories=2, haystack=200)))

    after = Shortlist.model_validate_json(
        (options.out / "shortlist.json").read_text(encoding="utf-8")
    )
    picks = after.trajectory_candidates.picks
    assert [pick.raw_session_sha256 for pick in picks] == [ranked[0], ranked[2]]
    assert [pick.reasons[-1] for pick in picks] == [
        "domain: ml, round 1",
        "domain: physics, round 1",
    ]
    assert after.trajectory_candidates.by_domain == DomainCounts(
        domains={
            "ml": PickCounts(eligible=2, picked=1, left_over=1),
            "cs": PickCounts(eligible=0, picked=0, left_over=0),
            "physics": PickCounts(eligible=1, picked=1, left_over=0),
            "chemistry": PickCounts(eligible=0, picked=0, left_over=0),
            "biology": PickCounts(eligible=0, picked=0, left_over=0),
        },
        no_domain_field=PickCounts(eligible=1, picked=0, left_over=1),
    )
    assert after.trajectory_candidates.untagged == PickCounts(
        eligible=3, picked=2, left_over=1
    )
    assert ranked[3] in {
        pick.raw_session_sha256 for pick in after.haystack_candidates.picks
    }
    assert ranked[3] not in {pick.raw_session_sha256 for pick in picks}


def lengthened(record: dict[str, object], more: int) -> dict[str, object]:
    """The summary line as a copy under a raw_session_sha256 of its own, longer by `more` conversation tokens: the tokens, the rank's count and the figures' copy moved together, as the sum rule holds them."""

    rank = dict(record["rank"])
    figures = dict(record["figures"])
    rank["conversation_tokens"] += more
    figures["conversation_tokens"] += more

    return {
        **record,
        "raw_session_sha256": ("0123456789ab" * 6)[:64],
        "tokens": record["tokens"] + more,
        "rank": rank,
        "figures": figures,
    }


def formed(record: dict[str, object], form: str | None) -> dict[str, object]:
    """The summary line under a domain form: a word of the five, a declared-absence fact, or None for neither, a row of another pillar's form, the other two cleared."""

    facts = {
        name: count
        for name, count in dict(record.get("facts", {})).items()
        if name not in (NO_DOMAIN_FIELD, DOMAIN_OUTSIDE_FIVE)
    }
    shaped = {key: value for key, value in record.items() if key != "domain"}
    if form in (NO_DOMAIN_FIELD, DOMAIN_OUTSIDE_FIVE):
        facts[form] = 1
    elif form is not None:
        shaped["domain"] = form
    shaped["facts"] = facts

    return shaped


def reformed(
    folder: Path,
    raw_session_sha256: str,
    form: str | None,
    first: bool,
    *duplicates: str | None,
) -> None:
    """The saved summaries with the session's line under `form` and, per form in `duplicates`, a second row of the same session and task under it, before or after the first, written back in that order."""

    summaries = folder / "out" / "summaries.jsonl"
    lines = summaries.read_text(encoding="utf-8").splitlines()
    at = next(
        index
        for index, line in enumerate(lines)
        if json.loads(line)["raw_session_sha256"] == raw_session_sha256
    )
    record = json.loads(lines[at])
    lines[at] = json.dumps(formed(record, form), separators=(",", ":"))
    for duplicate in duplicates:
        second = json.dumps(formed(record, duplicate), separators=(",", ":"))
        lines = [second, *lines] if first else [*lines, second]
    summaries.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


@pytest.mark.parametrize(
    "duplicate",
    ["physics", NO_DOMAIN_FIELD, DOMAIN_OUTSIDE_FIVE],
    ids=[
        "a word against another",
        "a word against a source's declared absence",
        "a word against a table row's declared absence",
    ],
)
def test_two_rows_of_one_session_keep_the_first_rank_of_the_contract_s_order_in_any_stream_order(
    duplicate: str, research_out: Path, tmp_path: Path
) -> None:
    """Two rows of one task and one stored session alike in every key but the domain take the slot by the contract's order, a word before a declared absence, so the shortlist is one whichever row the stream brings first.

    Without the domain in the ranks the first row encountered kept the slot: reversing the two
    moved the balanced pick to the cs session under a cap of one, or the ml session into the
    no_domain_field count and the haystack.
    """

    shortlists = {}
    for name, first in (("after", False), ("before", True)):
        folder = tmp_path / name
        folder.mkdir()
        options = research_options(research_out, folder)
        before = Shortlist.model_validate_json(
            (options.out / "shortlist.json").read_text(encoding="utf-8")
        )
        ranked = [
            pick.raw_session_sha256 for pick in before.trajectory_candidates.picks
        ]
        reformed(folder, ranked[1], "cs", first)
        reformed(folder, ranked[0], "ml", first, duplicate)

        refilter(
            replace(options, shortlist=ShortlistCaps(trajectories=1, haystack=200))
        )

        shortlists[name] = (options.out / "shortlist.json").read_bytes()
        after = Shortlist.model_validate_json(shortlists[name]).trajectory_candidates
        assert [pick.raw_session_sha256 for pick in after.picks] == [ranked[0]]
        assert after.by_domain is not None
        assert after.by_domain.no_domain_field.eligible == 0

    assert shortlists["after"] == shortlists["before"]


@pytest.mark.parametrize(
    ("other", "physics_eligible", "no_field"),
    [("physics", 1, 0), (DOMAIN_OUTSIDE_FIVE, 0, 1)],
    ids=["another domain", "a task declared outside the five"],
)
def test_the_deduplication_slot_is_a_task_s_per_domain_bin_so_no_run_displaces_another_bin_s(
    other: str, physics_eligible: int, no_field: int, research_out: Path, tmp_path: Path
) -> None:
    """A longer run of the same task under another domain, or declared outside the five, keeps a slot of its own instead of taking the ml session's, so the ml session stays a trajectory pick and the other is counted in its bin.

    Longer in conversation tokens, which the slot reads, the figure moved with the count. With the
    slot keyed by the task alone the longer run won it, the ml session fell out of the pool, and a
    source of one task published no ml pick.
    """

    options = research_options(research_out, tmp_path)
    before = Shortlist.model_validate_json(
        (options.out / "shortlist.json").read_text(encoding="utf-8")
    )
    ranked = [pick.raw_session_sha256 for pick in before.trajectory_candidates.picks]
    summaries = options.out / "summaries.jsonl"
    lines = summaries.read_text(encoding="utf-8").splitlines()
    original = next(
        line for line in lines if json.loads(line)["raw_session_sha256"] == ranked[0]
    )
    record = json.loads(original)
    longer = formed(lengthened(record, 1000), other)
    lines.append(json.dumps(longer, separators=(",", ":")))
    summaries.write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    refilter(replace(options, shortlist=ShortlistCaps(trajectories=2, haystack=200)))

    after = Shortlist.model_validate_json(
        (options.out / "shortlist.json").read_text(encoding="utf-8")
    )
    slots = {
        summary.raw_session_sha256: summary.filters.deduplicated
        for summary in summaries_in(options.out / "summaries.jsonl")
    }
    assert (slots[ranked[0]], slots[("0123456789ab" * 6)[:64]]) == (True, True)
    assert ranked[0] in {
        pick.raw_session_sha256 for pick in after.trajectory_candidates.picks
    }
    assert after.trajectory_candidates.by_domain is not None
    assert after.trajectory_candidates.by_domain.domains["physics"].eligible == (
        physics_eligible
    )
    assert after.trajectory_candidates.by_domain.no_domain_field.eligible == no_field


def test_a_research_source_with_no_session_in_the_running_publishes_its_counts_at_zero(
    research_out: Path, tmp_path: Path
) -> None:
    """A research source whose every run carries a problem has no contender, and its shortlist still carries by_domain, every count zero: the selection follows the source's pillar, never the pool's contents."""

    options = research_options(research_out, tmp_path)
    summaries = options.out / "summaries.jsonl"
    lines = [
        json.dumps(
            {**json.loads(line), "problems": ["example problem"]}, separators=(",", ":")
        )
        for line in summaries.read_text(encoding="utf-8").splitlines()
    ]
    summaries.write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    refilter(options)

    after = Shortlist.model_validate_json(
        (options.out / "shortlist.json").read_text(encoding="utf-8")
    )
    zero = PickCounts(eligible=0, picked=0, left_over=0)
    assert after.trajectory_candidates.picks == []
    assert after.trajectory_candidates.by_domain == DomainCounts(
        domains=dict.fromkeys(DOMAINS, zero),
        no_domain_field=zero,
    )


def test_a_source_declaring_no_domain_field_has_its_sessions_counted_and_never_picked_by_the_balanced_fill(
    research_out: Path, tmp_path: Path
) -> None:
    """The sessions carrying no domain by declaration, a source without the field or a table row declaring the task outside the five, are counted under one key and never fill a domain's slot.

    A whole no-field pool publishes no pick and a mixed pool, both facts among its sessions, fills
    from its word bins alone. Both kinds are left to the haystack as any session no trajectory
    took.
    """

    (tmp_path / "whole").mkdir()
    (tmp_path / "mixed").mkdir()
    candidates: dict[str, TrajectoryCandidates] = {}
    ranked_of: dict[str, list[str]] = {}
    for name, forms in (
        ("whole", (NO_DOMAIN_FIELD,) * 4),
        ("mixed", ("ml", DOMAIN_OUTSIDE_FIVE, "ml", NO_DOMAIN_FIELD)),
    ):
        folder = tmp_path / name
        options = research_options(research_out, folder)
        before = Shortlist.model_validate_json(
            (options.out / "shortlist.json").read_text(encoding="utf-8")
        )
        ranked = [
            pick.raw_session_sha256 for pick in before.trajectory_candidates.picks
        ]
        forms_of = dict(zip(ranked, forms, strict=True))
        summaries = options.out / "summaries.jsonl"
        lines = []
        for line in summaries.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["raw_session_sha256"] in forms_of:
                record = formed(record, forms_of[record["raw_session_sha256"]])
            lines.append(json.dumps(record, separators=(",", ":")) + "\n")
        summaries.write_text("".join(lines), encoding="utf-8")

        refilter(
            replace(options, shortlist=ShortlistCaps(trajectories=3, haystack=200))
        )

        after = Shortlist.model_validate_json(
            (options.out / "shortlist.json").read_text(encoding="utf-8")
        )
        candidates[name] = after.trajectory_candidates
        ranked_of[name] = ranked
        haystack = {pick.raw_session_sha256 for pick in after.haystack_candidates.picks}
        assert all(
            raw_session_sha256 in haystack
            for raw_session_sha256, form in forms_of.items()
            if form in (NO_DOMAIN_FIELD, DOMAIN_OUTSIDE_FIVE)
        )

    whole = candidates["whole"]
    assert whole.picks == []
    assert whole.by_domain is not None
    assert whole.by_domain.no_domain_field == PickCounts(
        eligible=4, picked=0, left_over=4
    )

    mixed = candidates["mixed"]
    ranked = ranked_of["mixed"]
    assert [pick.raw_session_sha256 for pick in mixed.picks] == [ranked[0], ranked[2]]
    assert [pick.reasons[-1] for pick in mixed.picks] == [
        "domain: ml, round 1",
        "domain: ml, round 2",
    ]
    assert mixed.by_domain is not None
    assert mixed.by_domain.no_domain_field == PickCounts(
        eligible=2, picked=0, left_over=2
    )
    assert mixed.untagged == PickCounts(eligible=2, picked=2, left_over=0)


@pytest.mark.parametrize(
    "fact",
    [NO_DOMAIN_FIELD, DOMAIN_OUTSIDE_FIVE],
    ids=["no domain field", "domain outside the five"],
)
def test_a_run_of_another_pillar_keeps_its_task_s_one_slot_whatever_facts_it_carries(
    fact: str, tmp_path: Path
) -> None:
    """The slot's domain partition is the research pillar's alone: on a coding source a longer run of the same task carrying a declared-absence fact takes the task's one slot as it does without the fact.

    Longer in conversation tokens, which the slot reads. The shortlist is byte for byte the one
    the fact-free run writes, and the row carries no by_domain. With the bin read on every pillar
    the fact opened a second slot of the task, both runs kept one and the trajectory picks grew by
    a run.
    """

    shortlists = {}
    for name, form in (("carrying", fact), ("control", None)):
        folder = tmp_path / name
        folder.mkdir()
        options = options_of(PINNED, SOURCE, folder)
        survey(options)
        before = Shortlist.model_validate_json(
            (options.out / "shortlist.json").read_text(encoding="utf-8")
        )
        ranked = [
            pick.raw_session_sha256 for pick in before.trajectory_candidates.picks
        ]
        summaries = options.out / "summaries.jsonl"
        lines = summaries.read_text(encoding="utf-8").splitlines()
        record = json.loads(
            next(
                line
                for line in lines
                if json.loads(line)["raw_session_sha256"] == ranked[0]
            )
        )
        longer = formed(lengthened(record, 1000), form)
        lines.append(json.dumps(longer, separators=(",", ":")))
        summaries.write_text("".join(line + "\n" for line in lines), encoding="utf-8")

        refilter(options)

        shortlists[name] = (options.out / "shortlist.json").read_bytes()
        after = Shortlist.model_validate_json(shortlists[name]).trajectory_candidates
        slots = {
            summary.raw_session_sha256: summary.filters.deduplicated
            for summary in summaries_in(summaries)
        }
        assert (slots[ranked[0]], slots[("0123456789ab" * 6)[:64]]) == (False, True)
        assert ("0123456789ab" * 6)[:64] in {
            pick.raw_session_sha256 for pick in after.picks
        }
        assert ranked[0] not in {pick.raw_session_sha256 for pick in after.picks}
        assert len(after.picks) == len(ranked)
        assert after.by_domain is None

    assert shortlists["carrying"] == shortlists["control"]


def test_two_rows_of_one_session_alike_in_every_key_are_kept_by_the_contract_s_order_of_domains() -> (
    None
):
    """The session tie-break on its own: two rows of one stored session alike in every key but the domain keep the first word of the contract's order in either arrival order, so the row that stands for the session never depends on the stream.

    The refilter pins reach this key only through the slot; this pins it where it decides alone.
    """

    ml = Contender(
        raw_session_sha256=("20fdc5af2c60" * 6)[:64],
        source_id="run-0001",
        task_sha256="153b471b1051298a" * 4,
        session_model="example/model-a",
        repo_sha256=None,
        task_kind="post-training",
        language="unknown",
        tokens=48,
        conversation_tokens=40,
        tier=3,
        model_family="example/model-a",
        pillar="research",
        family="research",
        domain="ml",
        in_pool=False,
        tagged=(),
        verifiable=True,
        final_report=True,
        final_stretch_tokens=19,
        human_turns=1,
        same_repo_sessions=0,
    )
    physics = replace(ml, domain="physics")

    assert sessions_of([physics, ml]) == [ml]
    assert sessions_of([ml, physics]) == [ml]
    assert sessions_of([replace(ml, domain=None), ml]) == [ml]

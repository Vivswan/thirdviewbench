"""Root continue's own telemetry: every compaction post's two counts in the run's report under the work folder, on no checkpoint, and the closing lines holding the cap table's figure to the largest ratio at or above a row's floor.

The two counts are the request's tokens as posted and the provider's reported prompt count.

What drifts without these pins: a count landing on a checkpoint of the published table, a
posted count that is not the figure the route cut the pass by, a provider count guessed where
the reply carried no usage block, the reviewer's count kept in the compactor's place, a closing
line with no measured ratio to hold the cap table's figure against, a sub-floor post compared
with the table, a post the current window admits counted over the limit without a problem line,
or a help that says another rule than the table reads.
"""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from helpers.chat_route import Route, StillClock
from helpers.cli_help import commands, help_strings
from helpers.continuation import (
    CLAUDE,
    GPT,
    GPT_WINDOW,
    REPORTED_TOKENS,
    SOURCE,
    StandIn,
    answered,
    apart_from_counts,
    held_at,
    options_of,
    prompts_at,
    routed_asker,
    rows_at,
    run,
    session,
    tier_at,
    words_posted,
)
from helpers.continue_prompts import prompt_of
from helpers.contracts import place_among
from helpers.endpoint import ENDPOINT_ARGV, OTHER_ARGV

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.continuations import (
    NONE_REPORTED,
    OUTSIDE_COUNT,
    ContinueReport,
    CountAbsence,
    MeasuredPost,
)
from thirdviewbench.contracts.root import (
    SAFE_COUNT,
    WINDOW_CAPS,
    Cap,
    CountRatio,
    cap_key,
    window_cap,
)
from thirdviewbench.contracts.store import Checkpoint
from thirdviewbench.data.audit.call.chat import NO_CHOICES, NO_TEXT
from thirdviewbench.data.build.continuations.continuations import (
    REPORT_STAMP,
    ContinueCalls,
    ContinueOptions,
    TierFill,
    continue_tier,
)
from thirdviewbench.data.build.continuations.count_ratios import (
    OUTSIDE,
    RATIO_LINE,
    count_lines,
)

# Ten words, one turn of the rolling session.
TEN = "one two three four five six seven eight nine ten"

# The text both stages answer through the real route under the codex style, which lists no heading.
SUMMARY = "Summary: the pager reads its width from the terminal.\n"

# The reviewer's reply's usage through the real route: a count the report must never carry, since the column is the compaction post's.
REVIEWER_USAGE = {"prompt_tokens": 5, "completion_tokens": 2}

# The gemini and gpt rows before 2027-01-02's floor, under which the measured pairs of that day read over the table: the control that the lines go red where the old table under-stated.
BEFORE_THE_FLOOR = {
    "gemini-4-neon": Cap(
        limit=983_040,
        ratio=CountRatio(
            figure=1_014_124 / 798_165, source="the row before 2027-01-02's floor"
        ),
    ),
    "gpt-6.3-astra": Cap(
        limit=922_000,
        ratio=CountRatio(figure=1.0, source="the row before 2027-01-02's floor"),
    ),
}


def report_of(work: Path, tier_root: Path, filled: TierFill) -> ContinueReport:
    """The run's report as written under the tier's work folder, by the name the fill returned."""

    path = work / tier_root.name / filled.report

    return ContinueReport.model_validate_json(path.read_bytes())


def table_of(row: Cap) -> str:
    """The row's figure as the line prints it."""

    assert row.ratio is not None

    return f"{row.ratio.figure:.4f}"


def reply_body(content: str, usage: object) -> bytes:
    """A chat completion's body answering `content`, with `usage` as its usage block, whatever its shape or its counts', or none when None."""

    document: dict[str, object] = {
        "id": "x",
        "object": "chat.completion",
        "model": "stand-in-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
    if usage is not None:
        document["usage"] = usage

    return json.dumps(document).encode("utf-8")


def post(
    compactor: str, checkpoint: int, posted: int, provider: int | CountAbsence
) -> MeasuredPost:
    """One post of the report, of the public source's task session, with its two counts as given."""

    return MeasuredPost(
        compactor=compactor,
        source=SOURCE,
        session_sha256="a" * 64,
        checkpoint=checkpoint,
        posted=posted,
        provider=provider,
    )


def placed(posts: list[MeasuredPost]) -> list[tuple[str, MeasuredPost]]:
    """The planted posts each with the place its problem line is said at in these pins: its checkpoint alone."""

    return [(f"checkpoint {one.checkpoint}", one) for one in posts]


def test_the_report_keeps_each_posts_two_counts_and_no_checkpoint_carries_them(
    tmp_path: Path,
) -> None:
    """Under the gpt compactor's window, the report keeps one post per compaction request with the request's word count, within the window, and the stage-1 reply's figure, never the reviewer's.

    A session held after one post keeps that post's counts in the report too.

    A checkpoint of the table carries the four fields the benchmark reads and nothing of the
    post, and the report's file is named by its own start stamp.
    """

    rolling = session([("user", TEN), ("assistant", TEN)] * 3, "gpt-5")
    thirty = " ".join(["word"] * 30)
    gapped = session(
        [("user", TEN), ("assistant", thirty)], "gpt-5", upstream="session-0003"
    )
    tier = tier_at(tmp_path / "public", [rolling, gapped])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)
    work = tmp_path / "work"

    filled = continue_tier(options_of(tier, path, stand_in, work))

    rows = rows_at(tier)
    stage_one = [
        asked.messages
        for asked in stand_in.asked_of(GPT)
        if asked.messages[-1]["content"] == prompt_of("codex")
    ]
    report = report_of(work, tier.path, filled)
    held = held_at(work, tier, gapped)
    assert held is not None and len(held.checkpoints) == 1
    # The rolling session's three posts under the gpt window and the gapped session's one post before it was held.
    assert len(stage_one) == len(report.posts) == 4
    assert [one.posted for one in report.posts] == [
        words_posted(messages) for messages in stage_one
    ]
    assert all(one.posted <= GPT_WINDOW for one in report.posts)
    assert [one.provider for one in report.posts] == [REPORTED_TOKENS] * 4
    assert {one.compactor for one in report.posts} == {GPT.id}
    assert [(one.session_sha256, one.checkpoint) for one in report.posts] == [
        (rolling.session_sha256, 1),
        (rolling.session_sha256, 2),
        (rolling.session_sha256, 3),
        (gapped.session_sha256, 1),
    ]
    assert set(Checkpoint.model_fields) == {
        "up_to_turn",
        "up_to_tokens",
        "text",
        "tokens",
    }
    assert len(rows[rolling.session_sha256].checkpoints) == 3
    stamp = datetime.fromisoformat(report.started).strftime(REPORT_STAMP)
    assert filled.report == f"continue-{stamp}.json"


def test_every_compaction_reply_is_a_post_of_the_report_a_retried_one_and_a_failed_reviews_among_them(
    tmp_path: Path,
) -> None:
    """The report counts compaction replies, not landed checkpoints: a reply the heading check sent back and its retry are two posts of one checkpoint, and a compaction whose review then failed is a post of a held session.

    What would drift silently: a post counted only once both stages passed, so a reviewer
    failure or a heading retry would drop a provider count from the report and a planted
    overrun would vanish from the closing lines.
    """

    retried = session(
        [("user", "Fix the pager. [no heading once]"), ("assistant", "Fixed.")],
        "claude-opus-4-5",
    )
    unreviewed = session(
        [("user", "Fix the reader. [review fail]"), ("assistant", "Fixed.")],
        "claude-opus-4-5",
        upstream="session-0002",
    )
    tier = tier_at(tmp_path / "public", [retried, unreviewed])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)
    work = tmp_path / "work"

    filled = continue_tier(options_of(tier, path, stand_in, work))

    report = report_of(work, tier.path, filled)
    stage_one = [
        asked
        for asked in stand_in.asked_of(CLAUDE)
        if asked.messages[-1]["content"] == prompt_of("claude-code")
    ]
    held = held_at(work, tier, unreviewed)
    assert held is not None and held.reason.startswith("stage 2, checkpoint 1")
    # Three compaction replies: the retried session's two for its one checkpoint, the held session's one.
    assert len(stage_one) == len(report.posts) == 3
    assert [(one.session_sha256, one.checkpoint) for one in report.posts] == [
        (retried.session_sha256, 1),
        (retried.session_sha256, 1),
        (unreviewed.session_sha256, 1),
    ]
    assert [one.provider for one in report.posts] == [REPORTED_TOKENS] * 3
    assert len(rows_at(tier)[retried.session_sha256].checkpoints) == 1
    assert "over 3 post(s)" in filled.ratios[0]


def test_two_reports_opened_within_one_second_take_two_names(tmp_path: Path) -> None:
    """The report's name carries the run's start to the microsecond, so two runs opened within one second write two files under the work folder and neither overwrites the other.

    What would drift silently: a name to the second, under which the later run's report replaced
    the earlier run's.
    """

    from thirdviewbench.contracts.refusal import Given
    from thirdviewbench.data.build.continuations.continuations import report_written

    first = datetime(2027, 1, 2, 11, 0, 0, 100, tzinfo=UTC)
    second = first + timedelta(microseconds=1)
    names = [
        report_written(
            tmp_path / "work",
            ContinueReport(started=moment.isoformat(), posts=[]),
            started=moment,
            needles=None,
            credentials=frozenset(),
            given=Given("work"),
        )
        for moment in (first, second)
    ]

    assert names == [
        "continue-20270102T110000.000100Z.json",
        "continue-20270102T110000.000101Z.json",
    ]
    assert sorted(p.name for p in (tmp_path / "work").glob("*.json")) == names


def test_a_stage_one_reply_without_a_usage_block_reports_no_provider_count(
    tmp_path: Path,
) -> None:
    """Through the stand-in, a session marked [no usage] lands its checkpoint and the report keeps its post with no provider count, the posted count still the request's."""

    marked = session([("user", f"{TEN} [no usage]"), ("assistant", TEN)], "gpt-5")
    tier = tier_at(tmp_path / "public", [marked])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)
    work = tmp_path / "work"

    filled = continue_tier(options_of(tier, path, stand_in, work))

    (one,) = report_of(work, tier.path, filled).posts
    (asked,) = [
        asked
        for asked in stand_in.asked_of(GPT)
        if asked.messages[-1]["content"] == prompt_of("codex")
    ]
    assert (one.posted, one.provider) == (words_posted(asked.messages), NONE_REPORTED)
    assert len(rows_at(tier)[marked.session_sha256].checkpoints) == 1


@pytest.mark.parametrize(
    ("usage", "expected", "sent"),
    [
        ({"prompt_tokens": 77, "completion_tokens": 9}, 77, 2),
        (None, NONE_REPORTED, 2),
        ({"prompt_tokens": 0, "completion_tokens": 9}, 0, 2),
        ({"prompt_tokens": -1, "completion_tokens": 9}, OUTSIDE_COUNT, 2),
        ({"prompt_tokens": SAFE_COUNT, "completion_tokens": 9}, SAFE_COUNT, 2),
        ({"prompt_tokens": SAFE_COUNT + 1, "completion_tokens": 9}, OUTSIDE_COUNT, 2),
        ({"prompt_tokens": "121", "completion_tokens": 9}, OUTSIDE_COUNT, 1),
        ({"prompt_tokens": 1.5, "completion_tokens": 9}, OUTSIDE_COUNT, 1),
        ("tokens", OUTSIDE_COUNT, 2),
    ],
    ids=[
        "usage",
        "no-usage",
        "zero",
        "negative",
        "the upper bound",
        "past the upper bound",
        "a string",
        "a fraction",
        "a usage block that is no object",
    ],
)
def test_through_the_real_route_the_provider_count_is_the_reply_s_prompt_tokens_under_the_contract_or_absent_by_kind(
    tmp_path: Path, usage: object, expected: int | str, sent: int
) -> None:
    """Through the SDK client over canned answers, the report's provider count is the stage-1 reply's prompt_tokens under the report's Count contract, read off the loaded body before any judgment of the shape: zero or more as reported, else absent by kind.

    The count is held to the Count contract itself at the boundary, both bounds included: a
    negative or a count past SAFE_COUNT passes the reader, so its session lands with its post
    unreported; a string or a fraction fails the answers' schema, so the reply is unusable and
    its session held, its post reported all the same; a usage block that is no object is
    outside the schema and the reader passes it; the reviewer's reply never carries its count
    into the post.

    What would drift silently: a count outside the contract refused at the report, aborting the
    whole fill and losing the landed sessions before it and their measurements.
    """

    short = session([("user", "Fix the pager."), ("assistant", "Done.")], "gpt-5")
    tier = tier_at(tmp_path / "public", [short])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    route = Route(
        [
            answered(200, reply_body(SUMMARY, usage)),
            answered(200, reply_body(SUMMARY, REVIEWER_USAGE)),
        ],
        tmp_path,
    )
    work = tmp_path / "work"
    options = replace(
        options_of(tier, path, StandIn(prompts), work),
        calls=ContinueCalls(asker=routed_asker(route)),
        clock=StillClock().clock(),
    )

    filled = continue_tier(options)

    (one,) = report_of(work, tier.path, filled).posts
    # The route's canned answers: the compaction post's and, for a usable reply, the reviewer's.
    assert len(route.sent) == sent
    assert (one.posted, one.provider) == (
        len(prompt_of("codex").split()) + short.tokens,
        expected,
    )
    assert (len(rows_at(tier)), filled.problems) == (1 if sent == 2 else 0, [])


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (
            reply_body("", {"prompt_tokens": 121, "completion_tokens": 0}),
            f"{NO_TEXT} (stop stop; blocks: none)",
        ),
        (
            json.dumps(
                {
                    "id": "x",
                    "object": "chat.completion",
                    "model": "stand-in-model",
                    "choices": [],
                    "usage": {"prompt_tokens": 121, "completion_tokens": 0},
                }
            ).encode("utf-8"),
            NO_CHOICES,
        ),
    ],
    ids=["an empty text", "no choices"],
)
def test_a_reply_the_route_returned_and_counted_is_a_post_of_the_report_whatever_its_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: bytes, reason: str
) -> None:
    """Every reply the route returned with a provider count is a post of the report, whatever its shape, the count read once before any judgment of it: a 200 with no text or no choices and 121 prompt tokens reads over a planted row of limit 100.

    What would drift silently: a count read after the reading's judgment, so a provider's count
    on a reply of some shape the reading refuses, the very overrun a cap row is set from, would
    vanish from the report and the closing lines, one shape at a time.
    """

    monkeypatch.setitem(
        WINDOW_CAPS,
        GPT.id,
        Cap(limit=100, ratio=CountRatio(figure=1.0, source="a planted row")),
    )
    row = WINDOW_CAPS[GPT.id]
    short = session([("user", "Fix the pager."), ("assistant", "Done.")], "gpt-5")
    tier = tier_at(tmp_path / "public", [short])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    route = Route([answered(200, body)], tmp_path)
    work = tmp_path / "work"
    options = replace(
        options_of(tier, path, StandIn(prompts), work),
        calls=ContinueCalls(asker=routed_asker(route)),
        clock=StillClock().clock(),
    )

    filled = continue_tier(options)

    (one,) = report_of(work, tier.path, filled).posts
    held = held_at(work, tier, short)
    assert len(route.sent) == 1 and held is not None
    assert held.reason == f"stage 1, checkpoint 1: {reason}"
    assert (one.checkpoint, one.provider) == (1, 121)
    assert row.floor <= one.posted <= row.window
    place = f"{SOURCE}/sessions.parquet row 1: checkpoint 1: {GPT.id}'s provider count"
    assert filled.problems == [
        (
            f"{place} 121 over {one.posted} tier tokens is {121 / one.posted:.4f}, over the "
            "table's 1.0000"
        ),
        f"{place} 121 over the limit 100 at {one.posted} tier tokens, within the window 100",
    ]
    assert rows_at(tier) == {}


def test_the_command_closes_with_one_ratio_line_per_compactor_and_the_reports_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Through the parser, after the source lines and before tier.yaml's: one line per compactor, then the report's name under the work folder as given.

    A compactor the table lacks is named by its position among those sorted by id, never by
    its id, with the largest ratio over its posts.

    Both compactors sit outside the cap table, so each line carries the largest ratio over its
    posts alone, the provider's count over the posted, and the report's file is the one the
    fill wrote.
    """

    claude = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    gpt = session(
        [("user", "Fix the reader."), ("assistant", "Fixed.")],
        "gpt-5",
        upstream="session-0002",
    )
    tier = tier_at(tmp_path / "public", [claude, gpt])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)
    work = tmp_path / "work"
    filled: list[TierFill] = []

    def with_stand_in(options: ContinueOptions) -> TierFill:
        filled.append(
            continue_tier(replace(options, calls=ContinueCalls(asker=stand_in.asker)))
        )
        return filled[-1]

    monkeypatch.setattr("thirdviewbench.data.build.cli.continue_tier", with_stand_in)
    line = [
        str(tier.path),
        "--compactors",
        f"{CLAUDE.endpoint}:{CLAUDE.id}",
        f"{GPT.endpoint}:{GPT.id}:{GPT_WINDOW}",
        "--prompts",
        str(path),
        "--work",
        str(work),
        *ENDPOINT_ARGV,
        *OTHER_ARGV,
    ]

    code, out, err = run(line, capsys)

    assert (code, err) == (0, [])
    report = report_of(work, tier.path, filled[0])
    by_compactor = {one.compactor: one for one in report.posts}
    assert set(by_compactor) == {CLAUDE.id, GPT.id} and len(report.posts) == 2
    ratio = {
        name: f"{REPORTED_TOKENS / one.posted:.4f}"
        for name, one in by_compactor.items()
    }
    # One line per compactor in id order, each outside the table by its place among the ids.
    ordered = sorted(by_compactor)
    assert out == [
        *apart_from_counts(out)[:1],
        *(
            f"{RATIO_LINE}: {place_among(ordered, model_id, 'model')} {OUTSIDE} "
            f"{ratio[model_id]} over 1 post(s)"
            for model_id in ordered
        ),
        f"report: {filled[0].report} under {work}",
        "tier.yaml: continuations pinned",
    ]
    assert filled[0].ratios == out[1:3] and filled[0].problems == []


@pytest.mark.parametrize(
    ("limit", "figure", "red"),
    [(400, 1.0, True), (1_200, 1.0, False)],
    ids=["over-the-table-and-the-limit", "below-the-floor-and-at-the-limit"],
)
def test_a_compactor_the_table_holds_is_named_by_its_key_and_goes_red_over_the_table_or_the_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    limit: int,
    figure: float,
    red: bool,
) -> None:
    """Under a planted cap row for the gpt compactor, the closing line names the row's key with the three figures, and a ratio over the table's or a count over the limit within the window is a problem line at the session's row and checkpoint, exit 1.

    The three figures: the largest ratio at or above the floor beside the table's, the
    largest overall at its tier count and the largest provider count against the limit.

    Under the small row the one post sits at or above the floor, a tenth of the limit, and
    within the window, so it is compared and reads over both; under the row whose limit is the
    post's provider count the same post sits below the floor, counted and never compared, and
    the run is green.
    """

    monkeypatch.setitem(
        WINDOW_CAPS,
        GPT.id,
        Cap(limit=limit, ratio=CountRatio(figure=figure, source="a planted row")),
    )
    row = WINDOW_CAPS[GPT.id]
    forty = " ".join(["word"] * 40)
    long = session([("user", forty), ("assistant", "Done.")], "gpt-5")
    tier = tier_at(tmp_path / "public", [long])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)
    work = tmp_path / "work"
    filled: list[TierFill] = []

    def with_stand_in(options: ContinueOptions) -> TierFill:
        filled.append(
            continue_tier(replace(options, calls=ContinueCalls(asker=stand_in.asker)))
        )
        return filled[-1]

    monkeypatch.setattr("thirdviewbench.data.build.cli.continue_tier", with_stand_in)
    line = [
        str(tier.path),
        "--compactors",
        f"{GPT.endpoint}:{GPT.id}",
        "--prompts",
        str(path),
        "--work",
        str(work),
        *OTHER_ARGV,
    ]

    code, out, err = run(line, capsys)

    (one,) = report_of(work, tier.path, filled[0]).posts
    assert one.posted <= row.window and (row.floor <= one.posted) == red
    ratio = f"{REPORTED_TOKENS / one.posted:.4f}"
    floored = f"no post at or above the floor {row.floor}"
    provider = f"largest provider count {REPORTED_TOKENS} of the limit {limit}"
    if red:
        floored = f"{ratio} over 1 post(s) at or above the floor {row.floor}"
        provider = (
            f"largest provider count {REPORTED_TOKENS} over the limit {limit} at "
            f"{one.posted} tier tokens"
        )
    assert out[1] == (
        f"{RATIO_LINE}: {GPT.id} {floored}, table {table_of(row)}, largest overall "
        f"{ratio} at {one.posted} tier tokens, {provider}"
    )
    if not red:
        assert (code, err) == (0, [])
        return

    place = f"{SOURCE}/sessions.parquet row 1: checkpoint 1: {GPT.id}'s provider count"
    assert (code, err) == (
        1,
        [
            (
                f"{place} {REPORTED_TOKENS} over {one.posted} tier tokens is {ratio}, "
                f"over the table's {table_of(row)}"
            ),
            (
                f"{place} {REPORTED_TOKENS} over the limit {limit} at {one.posted} tier "
                f"tokens, within the window {row.window}"
            ),
            f"2 problem(s) under {tier.path}",
        ],
    )
    assert filled[0].problems == err[:2]
    assert len(rows_at(tier)[long.session_sha256].checkpoints) == 1


def test_the_lines_compare_the_posts_at_or_above_the_floor_and_count_the_rest() -> None:
    """Under gemini's row, a 1,000-token post counted twelve times over sits below the floor, counted and never compared: the line shows it as the largest overall, and no problem line follows.

    The largest at or above the floor, over the post at the floor itself and the row's own pair
    above it, equals the table's figure; a compactor the table lacks is named by its position
    with the largest ratio over its posts, the unreported posts counted apart, and a gateway-prefixed
    id reads under its plain id's key.
    """

    gemini = WINDOW_CAPS["gemini-4-neon"]
    assert gemini.ratio is not None and 212_624 / 119_599 == gemini.ratio.figure

    lines, problems = count_lines(
        placed(
            [
                post("gemini-4-neon", 1, 1_000, 12_000),
                post("gateway/gemini-4-neon", 2, gemini.floor, gemini.floor),
                post("gemini-4-neon", 3, 119_599, 212_624),
                post("other-compactor", 1, 30, NONE_REPORTED),
                post("other-compactor", 2, 20, 21),
            ]
        )
    )

    assert (lines, problems) == (
        [
            (
                f"{RATIO_LINE}: gemini-4-neon {212_624 / 119_599:.4f} over 2 post(s) at or "
                f"above the floor {gemini.floor}, table {table_of(gemini)}, largest overall "
                f"{12_000 / 1_000:.4f} at 1000 tier tokens, largest provider count 212624 of "
                f"the limit {gemini.limit}"
            ),
            f"{RATIO_LINE}: model 1 of 1 {OUTSIDE} {21 / 20:.4f} over 1 post(s), 1 unreported",
        ],
        [],
    )
    assert "other-compactor" not in "\n".join(lines)


def test_a_count_over_the_limit_beyond_the_current_window_prints_and_earns_no_problem_line() -> (
    None
):
    """Under gemini's row, a post beyond the current window with a provider count over the limit, made under a previous window, prints with those words and is no problem line; the same count on a post the window admits is one."""

    gemini = WINDOW_CAPS["gemini-4-neon"]
    assert 50_000 <= gemini.window < 773_664

    beyond, no_problem = count_lines(
        placed([post("gemini-4-neon", 1, 773_664, 992_495)])
    )
    within, problem = count_lines(placed([post("gemini-4-neon", 1, 50_000, 983_041)]))

    assert beyond[0].endswith(
        f"largest provider count 992495 over the limit {gemini.limit} at 773664 tier "
        "tokens, under a previous window"
    )
    assert no_problem == []
    assert problem == [
        (
            f"checkpoint 1: gemini-4-neon's provider count 983041 over the limit {gemini.limit} "
            f"at 50000 tier tokens, within the window {gemini.window}"
        )
    ]
    assert "no post at or above the floor" in within[0]


def test_the_measured_lines_of_2027_01_02_are_green_under_the_table_and_red_under_the_rows_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pass of 2027-01-02 as planted posts, per model the largest ratio at or above the floor, the largest overall below it and the largest provider count: green under the table, red under the rows before the floor.

    The table's gemini and gpt rows are those pairs. Under the old rows, 1.2706 and 1.0, gemini's
    1.7778 and gpt's 1.0798 read over the table's as two problem lines; claude's 2.1049 under its
    2.1354 stays green either way.
    """

    claude, gemini, gpt = (
        WINDOW_CAPS[key]
        for key in ("claude-opus-5.5", "gemini-4-neon", "gpt-6.3-astra")
    )
    posts = [
        post("claude-opus-5.5", 1, 6_090, 68_574),
        post("claude-opus-5.5", 2, 424_551, 893_655),
        post("claude-opus-5.5", 3, 465_832, 965_506),
        post("gemini-4-neon", 1, 36_680, 66_563),
        post("gemini-4-neon", 2, 119_599, 212_624),
        post("gpt-6.3-astra", 1, 83_453, 93_058),
        post("gpt-6.3-astra", 2, 134_521, 145_261),
        post("gpt-6.3-astra", 3, 799_994, 814_864),
    ]

    lines, problems = count_lines(placed(posts))

    assert problems == []
    assert lines == [
        (
            f"{RATIO_LINE}: claude-opus-5.5 {893_655 / 424_551:.4f} over 2 post(s) at or "
            f"above the floor {claude.floor}, table {table_of(claude)}, largest overall "
            f"{68_574 / 6_090:.4f} at 6090 tier tokens, largest provider count 965506 of "
            f"the limit {claude.limit}"
        ),
        (
            f"{RATIO_LINE}: gemini-4-neon {212_624 / 119_599:.4f} over 1 post(s) at or "
            f"above the floor {gemini.floor}, table {table_of(gemini)}, largest overall "
            f"{66_563 / 36_680:.4f} at 36680 tier tokens, largest provider count 212624 of "
            f"the limit {gemini.limit}"
        ),
        (
            f"{RATIO_LINE}: gpt-6.3-astra {145_261 / 134_521:.4f} over 2 post(s) at or "
            f"above the floor {gpt.floor}, table {table_of(gpt)}, largest overall "
            f"{93_058 / 83_453:.4f} at 83453 tier tokens, largest provider count 814864 of "
            f"the limit {gpt.limit}"
        ),
    ]

    for key, row in BEFORE_THE_FLOOR.items():
        monkeypatch.setitem(WINDOW_CAPS, key, row)
    lines, problems = count_lines(placed(posts))

    assert "table 1.2706" in lines[1] and "table 1.0000" in lines[2]
    assert problems == [
        (
            f"checkpoint 2: gemini-4-neon's provider count 212624 over 119599 tier tokens "
            f"is {212_624 / 119_599:.4f}, over the table's "
            f"{table_of(BEFORE_THE_FLOOR['gemini-4-neon'])}"
        ),
        (
            f"checkpoint 2: gpt-6.3-astra's provider count 145261 over 134521 tier tokens "
            f"is {145_261 / 134_521:.4f}, over the table's "
            f"{table_of(BEFORE_THE_FLOOR['gpt-6.3-astra'])}"
        ),
    ]


def test_the_help_and_the_rows_say_the_floored_rule_in_one_phrase_and_every_row_names_its_pair() -> (
    None
):
    """--compactors' help and the docstrings of CountRatio, Cap, Cap.floor and window_cap say the rule in one phrase, at or above a tenth of the limit, so the help cannot say another rule than the table reads.

    Every measured row's source names the tier count its figure was read over, so no row claims
    a figure without a measurement.
    """

    phrase = "at or above a tenth of"
    texts = {
        parser.prog: dict(help_strings(parser)) for parser in commands(build_parser())
    }

    assert phrase in (texts["thirdviewbench root continue"]["--compactors"] or "")
    assert phrase in (CountRatio.__doc__ or "")
    assert phrase in " ".join((Cap.__doc__ or "").split())
    assert phrase in " ".join((Cap.floor.__doc__ or "").split())
    assert phrase in (window_cap.__doc__ or "")
    assert all(
        "tier tokens" in row.ratio.source
        for row in WINDOW_CAPS.values()
        if row.ratio is not None
    )


def test_the_cap_table_key_is_the_id_or_its_last_slash_segment_and_the_window_reads_through_it() -> (
    None
):
    """cap_key names the row an id matches as window_cap looks it up: the id as the endpoint knows it, else its last slash segment, and None for a model the table lacks, so the closing line and the window read one rule.

    The slash segment is a gateway's provider prefix inside the route's own id; a stored id
    carries no group, so no colon is read here.
    """

    assert [
        cap_key("gemini-4-neon"),
        cap_key("gateway/gemini-4-neon"),
        cap_key("other-compactor"),
        cap_key("example:gemini-4-neon"),
    ] == ["gemini-4-neon", "gemini-4-neon", None, None]
    assert window_cap("gateway/gemini-4-neon") == WINDOW_CAPS["gemini-4-neon"].window
    assert CLAUDE.window is None

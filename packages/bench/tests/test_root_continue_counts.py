"""The measurement column of a continuation row: each checkpoint's two counts, the request's tokens as posted and the provider's reported prompt count, and the check line holding the cap table's figure to the largest ratio at or above the row's floor.

What drifts without these pins: a posted count that is not the figure the route cut the pass
by, a provider count guessed where the reply carried no usage block, the reviewer's count
stored in the compactor's place, a check line with no measured ratio to hold the cap table's
figure against, a sub-floor post compared with the table, a post the current window admits
counted over the limit without a problem line, or a help that says another rule than the
table reads.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.chat_route import Route, StillClock
from helpers.cli_help import commands, help_strings
from helpers.continuation import (
    CLAUDE,
    GPT,
    GPT_WINDOW,
    REPORTED_TOKENS,
    StandIn,
    answered,
    held_at,
    options_of,
    prompts_at,
    routed_asker,
    rows_at,
    session,
    tier_at,
    words_posted,
)
from helpers.continue_prompts import prompt_of
from helpers.root import (
    CONTINUATION,
    CONTINUATIONS,
    SIMILAR,
    SPEC,
    SUBAGENT,
    TASK,
    run,
    scratch_tiers,
    with_continuations,
)

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.root import (
    WINDOW_CAPS,
    Cap,
    CountRatio,
    cap_key,
    style_of,
    window_cap,
)
from thirdviewbench.contracts.store import Checkpoint, ContinuationRow, SessionRow
from thirdviewbench.data.build.check.continuations import RATIOS
from thirdviewbench.data.build.continuations.continuations import (
    ContinueCalls,
    continue_tier,
)

# Ten words, one turn of the rolling session.
TEN = "one two three four five six seven eight nine ten"

# The text both stages answer through the real route under the codex style, which lists no heading.
SUMMARY = "Summary: the pager reads its width from the terminal.\n"

# The reviewer's reply's usage through the real route: a count the row must never carry, since the column is the compaction post's.
REVIEWER_USAGE = {"prompt_tokens": 5, "completion_tokens": 2}

# The gemini row the planted posts are read under: its floor, window and limit are read off the row, never retyped.
GEMINI = WINDOW_CAPS["gemini-4-neon"]

# The gemini and gpt rows before 2027-01-02's floor, under which the measured pairs of that day read over the table: the control that the check goes red where the old table under-stated.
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


def ratios_after(out: list[str], rows: int) -> str:
    """What the continuations line, the fifth of the check's lines as CLEAN in helpers.root orders them, says after its fixed head over `rows` rows of one file."""

    head = (
        f"continuations: {rows} continuation(s) under 1 source(s) in 1 file(s), "
        f"against the tier file's spec; {RATIOS}: "
    )
    assert out[4].startswith(head), out[4]

    return out[4][len(head) :]


def table_of(row: Cap) -> str:
    """The row's figure as the line prints it."""

    assert row.ratio is not None

    return f"{row.ratio.figure:.4f}"


def reply_body(content: str, usage: dict[str, int] | None) -> bytes:
    """A chat completion's body answering `content`, with `usage` as its usage block, or none when None."""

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


def point(turn: int, tokens: int, posted: int, provider: int | None) -> Checkpoint:
    """A checkpoint at the marks given, its text one short sentence and its tokens that sentence's words, the same figure under the tier's encoding, its post's two counts as given."""

    text = "The turn ended here"

    return Checkpoint(
        up_to_turn=turn,
        up_to_tokens=tokens,
        text=text,
        tokens=len(text.split()),
        posted_tokens=posted,
        provider_tokens=provider,
    )


def row_for(
    held: SessionRow, compactor: str, checkpoints: list[Checkpoint]
) -> ContinuationRow:
    """The public tier's session continued under `compactor` with the checkpoints given, current by the fill's reading: the task keeps its facts hash, a session with no trajectory names none."""

    style = style_of(held.session_model)
    assert SPEC is not None

    return CONTINUATION.model_copy(
        update={
            "session_sha256": held.session_sha256,
            "style": style,
            "prompt_sha256": SPEC.prompts[style].sha256,
            "compactor_model": compactor,
            "facts_sha256": CONTINUATION.facts_sha256 if held is TASK else None,
            "checkpoints": checkpoints,
        }
    )


def test_each_checkpoint_carries_the_posted_count_of_its_request_and_the_compactors_reported_count(
    tmp_path: Path,
) -> None:
    """Under the gpt compactor's window, each checkpoint's posted count is the word count of the stage-1 request the stand-in saw, within the window, and its provider count is the stage-1 reply's figure, never the reviewer's.

    A session held after one post keeps both counts on the checkpoint that rides with the reason.
    """

    rolling = session([("user", TEN), ("assistant", TEN)] * 3, "gpt-5")
    thirty = " ".join(["word"] * 30)
    gapped = session(
        [("user", TEN), ("assistant", thirty)], "gpt-5", upstream="session-0003"
    )
    tier = tier_at(tmp_path / "public", [rolling, gapped])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    continue_tier(options_of(tier, path, stand_in, tmp_path / "work"))

    rows = rows_at(tier)
    stage_one = [
        asked.messages
        for asked in stand_in.asked_of(GPT)
        if asked.messages[-1]["content"] == prompt_of("codex")
    ]
    rolled = rows[rolling.session_sha256].checkpoints
    held = held_at(tmp_path / "work", tier, gapped)
    assert held is not None
    (first,) = held.checkpoints
    posts = [*rolled, first]
    # The rolling session's three posts under the gpt window and the gapped session's one post before it was held.
    assert len(stage_one) == len(posts) == 4
    assert [point.posted_tokens for point in posts] == [
        words_posted(messages) for messages in stage_one
    ]
    assert all(point.posted_tokens <= GPT_WINDOW for point in posts)
    assert [point.provider_tokens for point in posts] == [REPORTED_TOKENS] * 4


def test_a_stage_one_reply_without_a_usage_block_records_no_provider_count(
    tmp_path: Path,
) -> None:
    """Through the stand-in, a session marked [no usage] lands every checkpoint with no provider count, the posted count still the request's."""

    marked = session([("user", f"{TEN} [no usage]"), ("assistant", TEN)], "gpt-5")
    tier = tier_at(tmp_path / "public", [marked])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    continue_tier(options_of(tier, path, stand_in, tmp_path / "work"))

    (one,) = rows_at(tier)[marked.session_sha256].checkpoints
    (asked,) = [
        asked
        for asked in stand_in.asked_of(GPT)
        if asked.messages[-1]["content"] == prompt_of("codex")
    ]
    assert (one.posted_tokens, one.provider_tokens) == (
        words_posted(asked.messages),
        None,
    )


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ({"prompt_tokens": 77, "completion_tokens": 9}, 77),
        (None, None),
    ],
    ids=["usage", "no-usage"],
)
def test_through_the_real_route_the_provider_count_is_the_stage_one_reply_s_prompt_tokens_or_none(
    tmp_path: Path, usage: dict[str, int] | None, expected: int | None
) -> None:
    """Posted through the SDK client over canned answers, the row's provider count is the stage-1 reply's prompt_tokens as the one reader of the usage block reads it, None when that reply carries no usage block, whatever the reviewer's reply reported."""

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
    options = replace(
        options_of(tier, path, StandIn(prompts), tmp_path / "work"),
        calls=ContinueCalls(asker=routed_asker(route)),
        clock=StillClock().clock(),
    )

    continue_tier(options)

    (one,) = rows_at(tier)[short.session_sha256].checkpoints
    # The route's two canned answers: the compaction post's and the reviewer's.
    assert len(route.sent) == 2
    assert (one.posted_tokens, one.provider_tokens) == (
        len(prompt_of("codex").split()) + short.tokens,
        expected,
    )


def test_root_check_names_the_largest_ratio_per_compactor_beside_the_tables_figure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Over three rows, the line names a compactor the table holds by its key, a gateway-prefixed id under the same key: no post at or above the floor among these small posts, the table's figure, the largest overall and the largest provider count.

    The posts that reported no count are counted apart, and a compactor the table lacks is named
    by its position among those, never by its id, with the largest ratio over its posts alone.
    """

    root = scratch_tiers(tmp_path) / "public"
    with_continuations(
        [
            row_for(
                TASK,
                "example:gemini-4-neon",
                [point(2, 30, 40, 44), point(4, 48, 50, 65)],
            ),
            row_for(
                SUBAGENT, "example:gateway/gemini-4-neon", [point(2, 20, 100, 140)]
            ),
            row_for(
                SIMILAR,
                "example:other-compactor",
                [point(1, 6, 30, None), point(2, 12, 20, 21)],
            ),
        ]
    )(root)

    code, out, err = run([str(root)], capsys)

    assert (code, err) == (0, [])
    assert ratios_after(out, 3) == (
        f"gemini-4-neon no post at or above the floor {GEMINI.floor}, table "
        f"{table_of(GEMINI)}, largest overall {140 / 100:.4f} at 100 tier tokens, largest "
        f"provider count 140 of the limit {GEMINI.limit}; "
        f"model 1 of 1 outside the cap table {21 / 20:.4f} over 1 post(s), 1 unreported"
    )
    assert "other-compactor" not in "\n".join(out)


def test_root_check_compares_the_posts_at_or_above_the_floor_and_counts_the_rest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under gemini's row, a 1,000-token post counted twelve times over sits below the floor, counted and never compared: the line shows it as the largest overall, and the check is green.

    The largest at or above the floor, over the post at the floor itself and the row's own pair
    above it, equals the table's figure.
    """

    assert GEMINI.ratio is not None
    root = scratch_tiers(tmp_path) / "public"
    with_continuations(
        [
            row_for(
                TASK,
                "example:gemini-4-neon",
                [
                    point(1, 10, 1_000, 12_000),
                    point(2, 20, GEMINI.floor, GEMINI.floor),
                    point(3, 30, 119_599, 212_624),
                ],
            )
        ]
    )(root)

    code, out, err = run([str(root)], capsys)

    assert (code, err) == (0, [])
    assert 212_624 / 119_599 == GEMINI.ratio.figure
    assert ratios_after(out, 1) == (
        f"gemini-4-neon {212_624 / 119_599:.4f} over 2 post(s) at or above the floor "
        f"{GEMINI.floor}, table {table_of(GEMINI)}, largest overall {12_000 / 1_000:.4f} "
        f"at 1000 tier tokens, largest provider count 212624 of the limit {GEMINI.limit}"
    )


@pytest.mark.parametrize(
    ("posted", "provider", "tail", "problem"),
    [
        (
            119_599,
            215_000,
            (
                "{ratio} over 1 post(s) at or above the floor {floor}, table {table}, largest "
                "overall {ratio} at 119599 tier tokens, largest provider count 215000 of the "
                "limit {limit}"
            ),
            "provider count 215000 over 119599 tier tokens is {ratio}, over the table's {table}",
        ),
        (
            50_000,
            983_041,
            (
                "no post at or above the floor {floor}, table {table}, largest overall {ratio} "
                "at 50000 tier tokens, largest provider count 983041 over the limit {limit} at "
                "50000 tier tokens"
            ),
            (
                "provider count 983041 over the limit {limit} at 50000 tier tokens, within the "
                "window {window}"
            ),
        ),
        (
            773_664,
            992_495,
            (
                "{ratio} over 1 post(s) at or above the floor {floor}, table {table}, largest "
                "overall {ratio} at 773664 tier tokens, largest provider count 992495 over the "
                "limit {limit} at 773664 tier tokens, under a previous window"
            ),
            None,
        ),
    ],
    ids=[
        "a-ratio-at-the-floor-over-the-table",
        "a-count-over-the-limit-within-the-window",
        "a-count-over-the-limit-beyond-the-window",
    ],
)
def test_root_check_goes_red_on_a_floored_ratio_over_the_table_or_a_count_over_the_limit_within_the_window(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    posted: int,
    provider: int,
    tail: str,
    problem: str | None,
) -> None:
    """Under gemini's row, a post at or above the floor with a ratio over the table's is a problem line at its row and checkpoint, with the pair and both figures; so is a post the window admits with a provider count over the limit, whatever its ratio.

    The second case's ratio, 19.66 on a sub-floor post, is never compared. A post beyond the
    current window over the limit, made under a previous window, prints in the line with those
    words and is no problem line.
    """

    assert 50_000 <= GEMINI.window < 773_664
    root = scratch_tiers(tmp_path) / "public"
    with_continuations(
        [row_for(TASK, "example:gemini-4-neon", [point(1, 10, posted, provider)])]
    )(root)
    figures = {
        "ratio": f"{provider / posted:.4f}",
        "floor": GEMINI.floor,
        "table": table_of(GEMINI),
        "limit": GEMINI.limit,
        "window": GEMINI.window,
    }

    code, out, err = run([str(root)], capsys)

    assert ratios_after(out, 1) == "gemini-4-neon " + tail.format(**figures)
    if problem is None:
        assert (code, err) == (0, [])
        return

    assert (code, err) == (
        1,
        [
            (
                f"continuations: {CONTINUATIONS}: row 1: checkpoint 1: gemini-4-neon's "
                + problem.format(**figures)
            ),
            f"1 problem(s) under {root}",
        ],
    )


def test_the_measured_lines_of_2027_01_02_are_green_under_the_table_and_red_under_the_rows_before_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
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
    root = scratch_tiers(tmp_path) / "public"
    with_continuations(
        [
            row_for(
                TASK,
                "example:claude-opus-5.5",
                [
                    point(1, 10, 6_090, 68_574),
                    point(2, 20, 424_551, 893_655),
                    point(3, 30, 465_832, 965_506),
                ],
            ),
            row_for(
                SUBAGENT,
                "example:gemini-4-neon",
                [point(1, 10, 36_680, 66_563), point(2, 20, 119_599, 212_624)],
            ),
            row_for(
                SIMILAR,
                "example:gpt-6.3-astra",
                [
                    point(1, 10, 83_453, 93_058),
                    point(2, 20, 134_521, 145_261),
                    point(3, 30, 799_994, 814_864),
                ],
            ),
        ]
    )(root)

    code, out, err = run([str(root)], capsys)

    assert (code, err) == (0, [])
    assert ratios_after(out, 3) == (
        f"claude-opus-5.5 {893_655 / 424_551:.4f} over 2 post(s) at or above the floor "
        f"{claude.floor}, table {table_of(claude)}, largest overall {68_574 / 6_090:.4f} at "
        f"6090 tier tokens, largest provider count 965506 of the limit {claude.limit}; "
        f"gemini-4-neon {212_624 / 119_599:.4f} over 1 post(s) at or above the floor "
        f"{gemini.floor}, table {table_of(gemini)}, largest overall {66_563 / 36_680:.4f} at "
        f"36680 tier tokens, largest provider count 212624 of the limit {gemini.limit}; "
        f"gpt-6.3-astra {145_261 / 134_521:.4f} over 2 post(s) at or above the floor "
        f"{gpt.floor}, table {table_of(gpt)}, largest overall {93_058 / 83_453:.4f} at "
        f"83453 tier tokens, largest provider count 814864 of the limit {gpt.limit}"
    )

    for key, row in BEFORE_THE_FLOOR.items():
        monkeypatch.setitem(WINDOW_CAPS, key, row)
    code, out, err = run([str(root)], capsys)

    assert code == 1
    assert "table 1.2706" in out[4] and "table 1.0000" in out[4]
    assert err == [
        (
            f"continuations: {CONTINUATIONS}: row 2: checkpoint 2: gemini-4-neon's provider "
            f"count 212624 over 119599 tier tokens is {212_624 / 119_599:.4f}, over the "
            f"table's {table_of(BEFORE_THE_FLOOR['gemini-4-neon'])}"
        ),
        (
            f"continuations: {CONTINUATIONS}: row 3: checkpoint 2: gpt-6.3-astra's provider "
            f"count 145261 over 134521 tier tokens is {145_261 / 134_521:.4f}, over the "
            f"table's {table_of(BEFORE_THE_FLOOR['gpt-6.3-astra'])}"
        ),
        f"2 problem(s) under {root}",
    ]


def test_the_help_and_the_rows_say_the_floored_rule_in_one_phrase_and_every_row_names_its_pair() -> (
    None
):
    """--compactors' help, root check's listing line and the docstrings of CountRatio, Cap, Cap.floor and window_cap say the rule in one phrase, at or above a tenth of the limit, so the help cannot say another rule than the table reads.

    Every measured row's source names the tier count its figure was read over, so no row claims
    a figure without a measurement.
    """

    phrase = "at or above a tenth of"
    texts = {
        parser.prog: dict(help_strings(parser)) for parser in commands(build_parser())
    }

    assert phrase in (texts["thirdviewbench root continue"]["--compactors"] or "")
    assert phrase in (texts["thirdviewbench root"]["listing check"] or "")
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
    """cap_key names the row an id matches as window_cap looks it up, the id as the endpoint knows it else its last slash segment, and None for a model the table lacks, so the check's line and the window read one rule."""

    assert [
        cap_key("gemini-4-neon"),
        cap_key("gateway/gemini-4-neon"),
        cap_key("other-compactor"),
    ] == ["gemini-4-neon", "gemini-4-neon", None]
    assert window_cap("gateway/gemini-4-neon") == WINDOW_CAPS["gemini-4-neon"].window
    assert CLAUDE.window is None

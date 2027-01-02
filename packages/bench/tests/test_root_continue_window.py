"""thirdviewbench root continue's window: the pass cut by the wire count, the hold of a turn that cannot fit beside the prompt and the checkpoint before it, the model's cap through Compactor, and the request bound through the stand-in asker.

The cap is the table's row read as the model's input limit over its count ratio, the largest
measured among posts at or above a tenth of the limit. The scratch tiers, the prompts file and
the stand-in are helpers/continuation.py's.
"""

from collections.abc import Sequence
from pathlib import Path

import pytest
from helpers.continuation import (
    CLAUDE,
    GEMINI,
    GPT,
    TIER_OF_TIER,
    StandIn,
    content_of,
    held_at,
    options_of,
    prompts_at,
    rows_at,
    session,
    tier_at,
    words_posted,
)
from helpers.continue_prompts import prompt_of
from helpers.contracts import refusals
from helpers.endpoint import OTHER
from openai.types.chat import ChatCompletionMessageParam

from thirdviewbench.arguments import MODEL_ID
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import (
    WINDOW_CAPS,
    Cap,
    CountRatio,
    Style,
    style_of,
    window_cap,
)
from thirdviewbench.contracts.store import SessionRow, ToolCall
from thirdviewbench.data.audit.call.chat import Request
from thirdviewbench.data.audit.call.tokens import counter_of
from thirdviewbench.data.build.continuations.compaction import (
    Compactor,
    WireTurn,
    first_over,
    over_window,
    window_end,
)
from thirdviewbench.data.build.continuations.continuations import continue_tier
from thirdviewbench.workers import GroupedModel


def passes(
    turns: Sequence[WireTurn], window: int, fixed: int
) -> tuple[list[list[int]], int | None]:
    """The turns' wire tokens cut into passes by window_end under one fixed count, and the index of the first turn that cannot fit, None when every turn went into a pass."""

    cut: list[list[int]] = []
    start = 0
    while start < len(turns):
        end = window_end(turns, start=start, window=window, fixed=fixed)
        if end == start:
            return cut, start

        cut.append([turn.wire_tokens for turn in turns[start:end]])
        start = end

    return cut, None


def wire_turns(counts: Sequence[int]) -> list[WireTurn]:
    """User turns of the counts given, each count both the stored and the wire figure."""

    return [
        WireTurn(role="user", text=f"t{n}", tokens=count, wire_tokens=count)
        for n, count in enumerate(counts)
    ]


def test_a_pass_ends_where_the_request_would_exceed_the_window_and_a_turn_that_cannot_fit_stops_the_cut() -> (
    None
):
    """Turns of 10, 10, 30, 5 and 5 wire tokens under a window of 25 cut into [10, 10] and stop at the 30, which cannot fit; 10 fixed tokens leave room for 15, so [10], [10] come before the stop; no room stops at the first turn.

    A turn of no wire tokens stays with the turns before it; an empty session has no pass; the
    first turn over the window beside the prompt is found before any post, and the hold's reason
    names its position, the window and the overrun.
    """

    turns = wire_turns((10, 10, 30, 5, 5))

    assert passes(turns, 25, 0) == ([[10, 10]], 2)
    assert passes(turns, 25, 10) == ([[10], [10]], 2)
    assert passes(turns, 25, 25) == ([], 0)
    assert passes(wire_turns((10, 10, 5, 5)), 25, 0) == ([[10, 10, 5], [5]], None)
    assert passes(wire_turns((0, 10, 0, 5, 5)), 25, 0) == ([[0, 10, 0, 5, 5]], None)
    assert passes(wire_turns((10, 0, 10, 0, 5)), 20, 0) == ([[10, 0, 10, 0], [5]], None)
    assert window_end([], start=0, window=25, fixed=0) == 0
    assert first_over(turns, window=25, fixed=0) == 2
    assert first_over(turns, window=40, fixed=14) == 2
    assert first_over(turns, window=45, fixed=14) is None
    assert over_window(turns, 2, 25, 0) == (
        "turn 3 alone exceeds the window 25 by 5 tokens with the fixed part"
    )


def stage_one_requests(
    stand_in: StandIn, model: GroupedModel, style: Style
) -> list[Sequence[ChatCompletionMessageParam]]:
    """The stage-1 requests the stand-in saw for the model, those ending with the style's prompt, in order."""

    return [
        asked.messages
        for asked in stand_in.asked_of(model)
        if asked.messages[-1]["content"] == prompt_of(style)
    ]


def long_session(
    texts: Sequence[str], upstream: str = "session-0001", *, model: str = "grok-4.7"
) -> SessionRow:
    """A session of the model given, grok by default, of each assistant text given followed by a short user turn, so every pass ends on a user turn and the stand-in summarises that turn, never the checkpoint before it."""

    return session(
        [
            turn
            for number, text in enumerate(texts, 1)
            for turn in (("assistant", text), ("user", f"Go on {number}."))
        ],
        model,
        upstream=upstream,
    )


def test_the_gemini_cap_is_the_input_limit_its_route_enforced_live_over_the_ratio_it_measured(
    tmp_path: Path,
) -> None:
    """Under gemini-4-neon at four times its cap, a session in the live reading's shape of twice the pairs one request fits posts two stage-1 requests, each within the cap, under the 836,178 tier tokens the route refused live.

    The session is assistant turns of 76,000 words, a short user turn after each. The limit is the
    provider's own line of 2027-01-02, `prompt token count of 1026985 exceeds the limit of 983040`,
    the context window 1,048,576 less the max output 65,536; the same day the 21-turn post of
    798,165 tier tokens returned 200 with prompt_tokens 1,014,124 in the usage field, and the
    22-turn post of 836,178 tier tokens, under the limit, was refused. The first request takes as
    many pairs as fit beside the prompt under the cap, one more pair would exceed it, and the
    second takes the rest.
    """

    limit = 983_040
    refused_live = 836_178
    row = WINDOW_CAPS["gemini-4-neon"]
    cap = window_cap("gemini-4-neon")
    assert cap is not None
    assert row.ratio is not None
    big = " ".join(["w"] * 76_000)
    prompt_words = len(prompt_of("antigravity").split())
    pair_words = len(big.split()) + len(["Go", "on", "1."])
    pairs_fit = (cap - prompt_words) // pair_words
    long = long_session([big] * (2 * pairs_fit), model="gemini-4-neon")
    over = Compactor("example", "gemini-4-neon", cap * 4)
    tier = tier_at(tmp_path / "public", [long])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    continue_tier(
        options_of(
            tier,
            path,
            stand_in,
            tmp_path / "work",
            [over],
            [GroupedModel(over.endpoint, over.id)],
        )
    )
    rows = rows_at(tier)

    posted = [
        words_posted(m) for m in stage_one_requests(stand_in, over, "antigravity")
    ]
    assert row.limit == limit
    assert cap * row.ratio.figure <= limit < (cap + 1) * row.ratio.figure
    assert cap < refused_live
    assert over.window == cap
    assert len(posted) == 2
    assert all(words <= cap for words in posted)
    assert posted[0] > cap - pair_words
    assert [p.up_to_turn for p in rows[long.session_sha256].checkpoints] == [
        2 * pairs_fit,
        len(long.messages),
    ]


@pytest.mark.parametrize(
    ("model_id", "given", "binding"),
    [
        ("gemini-4-neon", 800_000, "the ratio"),
        ("gemini-4-neon", 500_000, "the operator"),
        ("claude-opus-5.5", 800_000, "the ratio"),
        ("gpt-6.3-astra", 900_000, "the ratio"),
        ("gpt-6.3-astra", 800_000, "the operator"),
        ("grok-4.7", 400_000, "the operator"),
    ],
)
def test_the_effective_window_is_the_operators_or_the_limit_over_the_ratio_whichever_is_smaller(
    tmp_path: Path, model_id: str, given: int, binding: str
) -> None:
    """At the operator's window given, a twelve-pair session of a tenth of the effective window per assistant turn posts two stage-1 requests within that window, the first filled to within one pair, whichever of the operator's window and the cap binds.

    Gemini and claude at 800,000 and gpt at 900,000 are bound by the limit over the ratio, which
    each exceeds; gemini at 500,000, gpt at 800,000 and grok at 400,000 without a ratio keep the
    operator's window. Before the ratio, gemini and claude at 800,000 posted up to 800,000 tier
    tokens, which the provider counted over its limit and refused.
    """

    cap = window_cap(model_id)
    assert cap is not None
    if binding == "the ratio":
        assert cap < given
    else:
        assert given < cap
    expected = min(given, cap)
    style = style_of(model_id)
    big = " ".join(["w"] * (expected // 10))
    long = long_session([big] * 12, model=model_id)
    compactor = Compactor("example", model_id, given)
    tier = tier_at(tmp_path / "public", [long])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    continue_tier(
        options_of(
            tier,
            path,
            stand_in,
            tmp_path / "work",
            [compactor],
            [GroupedModel(compactor.endpoint, compactor.id)],
        )
    )
    rows = rows_at(tier)

    posted = [words_posted(m) for m in stage_one_requests(stand_in, compactor, style)]
    prompt_words = len(prompt_of(style).split())
    pair_words = len(big.split()) + len(["Go", "on", "1."])
    pairs_fit = (expected - prompt_words) // pair_words
    assert compactor.window == expected
    assert len(posted) == 2
    assert all(words <= expected for words in posted)
    assert posted[0] > expected - pair_words
    assert [p.up_to_turn for p in rows[long.session_sha256].checkpoints] == [
        2 * pairs_fit,
        len(long.messages),
    ]


def test_a_turn_that_cannot_fit_beside_the_prompt_holds_the_session_before_any_post(
    tmp_path: Path,
) -> None:
    """A first turn over a window of the codex prompt's own words, and a 40-word second turn over the 45-word window: each session is held before any post, zero requests, no row, no checkpoint, the reason naming the turn, the window and the overrun.

    The second session's first turn would fit a pass of its own; the hold comes before it is
    posted, so no call is paid for a session that cannot be continued whole.
    """

    prompt_words = len(prompt_of("codex").split())
    ask = "Fix the reader."
    forty = " ".join(["word"] * 40)
    exhausted = Compactor(OTHER, "gpt-compactor", prompt_words)
    short = session([("user", ask), ("assistant", "Done.")], "gpt-5")
    wide = session(
        [("user", ask), ("assistant", forty)], "gpt-5", upstream="session-0002"
    )
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    runs = (("exhausted", exhausted, short, 1, ask), ("wide", GPT, wide, 2, forty))
    for name, compactor, row, position, text in runs:
        tier = tier_at(tmp_path / name / "public", [row])
        stand_in = StandIn(prompts)

        continue_tier(
            options_of(
                tier,
                path,
                stand_in,
                tmp_path / name / "work",
                [compactor],
                [GroupedModel(compactor.endpoint, compactor.id)],
            )
        )

        assert stand_in.asked_of(compactor) == []
        assert rows_at(tier) == {}
        held = held_at(tmp_path / name / "work", tier, row)
        assert held is not None
        assert held.checkpoints == []
        window = compactor.window
        assert window is not None
        assert held.reason == (
            f"turn {position} alone exceeds the window {window} by "
            f"{prompt_words + len(text.split()) - window} tokens with the fixed part"
        )


def test_the_window_is_cut_by_the_wire_text_and_the_marks_by_the_stored_count(
    tmp_path: Path,
) -> None:
    """A stripped tail form and a tool call fit one request under the prompt's words plus their wire words, though the stored count would not: one post of the window's words, no hold, and the stored count as the checkpoint's mark."""

    tail_form = "If you want to end the task, please issue the following command: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`"
    ask_text = "Fix the pager."
    done = "Done."
    call = ToolCall(name="edit", arguments_json=None)
    row = session(
        [("user", f"{ask_text}\n\n{tail_form}"), ("assistant", done)],
        "claude-opus-4-5",
        calls={1: [call]},
    )
    prompt_words = len(prompt_of("claude-code").split())
    wire_words = sum(len(text.split()) for text in (ask_text, done, call.name))
    window = prompt_words + wire_words
    claude = Compactor("example", "claude-compactor", window)
    tier = tier_at(tmp_path / "public", [row])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    continue_tier(
        options_of(
            tier,
            path,
            stand_in,
            tmp_path / "work",
            [claude],
            [GroupedModel(claude.endpoint, claude.id)],
        )
    )
    rows = rows_at(tier)

    requests = stage_one_requests(stand_in, claude, "claude-code")
    assert [words_posted(m) for m in requests] == [window]
    assert held_at(tmp_path / "work", tier, row) is None
    (point,) = rows[row.session_sha256].checkpoints
    assert (point.up_to_turn, point.up_to_tokens) == (2, row.tokens)
    assert row.tokens > window - prompt_words
    sent = "\n".join(content_of(message) for message in requests[0])
    assert call.name in sent and tail_form not in sent


def test_a_message_the_route_drops_costs_the_window_nothing_and_the_mark_counts_it(
    tmp_path: Path,
) -> None:
    """Under o200k_base, a whitespace-only tool result the route drops and a tool call joined to its text by a newline post as one request under a window of exactly the carried request's tokens: one pass, no hold, the mark the stored count.

    Request keeps the carried messages alone, so the dropped message costs the window nothing;
    charging it would hold the session under the same window. The stored mark counts the newline
    and the call apart, as the session's own count does.
    """

    counter = counter_of("o200k_base", 1)
    call = ToolCall(name="edit", arguments_json=None)
    row = session(
        [("user", "hello"), ("user", "\n"), ("assistant", "world")],
        "gpt-5",
        tool_results={1},
        calls={2: [call]},
        counter=counter,
    )
    prompt = prompt_of("codex")
    carried = ["hello", f"world\n{call.name}", prompt]
    window = sum(counter(carried))
    gpt = Compactor(OTHER, "gpt-compactor", window)
    tier = tier_at(
        tmp_path / "public", [row], declared={**TIER_OF_TIER, "tokenizer": "o200k_base"}
    )
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    continue_tier(
        options_of(
            tier,
            path,
            stand_in,
            tmp_path / "work",
            [gpt],
            [GroupedModel(gpt.endpoint, gpt.id)],
        )
    )
    rows = rows_at(tier)

    requests = stage_one_requests(stand_in, gpt, "codex")
    assert len(requests) == 1
    posted = Request(gpt.id, requests[0]).messages
    assert [content_of(message) for message in posted] == carried
    assert sum(counter([content_of(message) for message in posted])) == window
    assert held_at(tmp_path / "work", tier, row) is None
    (point,) = rows[row.session_sha256].checkpoints
    assert (point.up_to_turn, point.up_to_tokens) == (3, row.tokens)
    assert row.tokens == sum(counter(["hello", "\n", "world", call.name]))
    charged = sum(counter(["hello", "\n", f"world\n{call.name}"]))
    assert charged > window - counter([prompt])[0]


def test_a_window_over_the_models_cap_posts_requests_within_the_cap(
    tmp_path: Path,
) -> None:
    """Under an operator's window of four times grok-4.7's cap, three assistant turns of two fifths of the cap roll into two stage-1 requests within the cap, the first over two of the turns.

    Before the cap, the whole session went as one request over the cap and the provider's line
    held the session; the table's figure and its source are window_cap's.
    """

    cap = window_cap("grok-4.7")
    assert cap is not None
    big = " ".join(["w"] * (cap * 2 // 5))
    over = Compactor("example", "grok-4.7", cap * 4)
    long = long_session([big, big, big])
    tier = tier_at(tmp_path / "public", [long])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    continue_tier(
        options_of(
            tier,
            path,
            stand_in,
            tmp_path / "work",
            [over],
            [GroupedModel(over.endpoint, over.id)],
        )
    )
    rows = rows_at(tier)

    assert over.window == cap
    posted = [words_posted(m) for m in stage_one_requests(stand_in, over, "opencode")]
    assert len(posted) == 2
    assert all(words <= cap for words in posted)
    assert sum(len(text.split()) for text in (big, big, big)) > cap
    assert [p.up_to_turn for p in rows[long.session_sha256].checkpoints] == [4, 6]


def test_under_the_cap_the_operators_window_bounds_the_request_with_its_fixed_part(
    tmp_path: Path,
) -> None:
    """Under a window one word over the session's turns and under grok-4.7's cap, two assistant turns of two fifths of the cap roll into two stage-1 requests within the window: the prompt's words count, so the turns alone no longer fit one request.

    Before the request bound, the turns alone were measured and the one request went over the
    window by the prompt's words.
    """

    cap = window_cap("grok-4.7")
    assert cap is not None
    big = " ".join(["w"] * (cap * 2 // 5))
    long = long_session([big, big])
    turn_words = sum(len(message.text.split()) for message in long.messages)
    window = turn_words + 1
    under = Compactor("example", "grok-4.7", window)
    tier = tier_at(tmp_path / "public", [long])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    continue_tier(
        options_of(
            tier,
            path,
            stand_in,
            tmp_path / "work",
            [under],
            [GroupedModel(under.endpoint, under.id)],
        )
    )
    rows = rows_at(tier)

    assert under.window == window < cap
    posted = [words_posted(m) for m in stage_one_requests(stand_in, under, "opencode")]
    assert len(posted) == 2
    assert all(words <= window for words in posted)
    assert [p.up_to_turn for p in rows[long.session_sha256].checkpoints] == [2, 4]


def test_a_model_the_table_lacks_posts_the_operators_window_unchanged(
    tmp_path: Path,
) -> None:
    """A compactor whose id the table lacks keeps the operator's window: four times grok-4.7's cap takes a session over that cap in one stage-1 request, the provider's own refusal the only bound, as before the table."""

    cap = window_cap("grok-4.7")
    assert cap is not None
    assert window_cap("claude-x") is None
    big = " ".join(["w"] * (cap * 2 // 5))
    absent = Compactor("example", "claude-x", cap * 4)
    long = long_session([big, big, big])
    tier = tier_at(tmp_path / "public", [long])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    continue_tier(
        options_of(
            tier,
            path,
            stand_in,
            tmp_path / "work",
            [absent],
            [GroupedModel(absent.endpoint, absent.id)],
        )
    )
    rows = rows_at(tier)

    assert absent.window == cap * 4
    posted = [words_posted(m) for m in stage_one_requests(stand_in, absent, "opencode")]
    assert len(posted) == 1
    assert cap < posted[0] <= cap * 4
    assert [p.up_to_turn for p in rows[long.session_sha256].checkpoints] == [6]


@pytest.mark.parametrize(
    ("model_id", "window", "floor"),
    [
        ("claude-opus-5.5", 468_300, 100_000),
        ("gemini-4-neon", 552_950, 98_304),
        ("gpt-6.3-astra", 853_831, 92_200),
        ("grok-4.7", 500_000, 50_000),
        ("text-embedding-3-small", 8_192, 819),
    ],
)
def test_each_row_reads_the_window_its_measured_pair_gives_and_the_floor_a_tenth_of_its_limit(
    model_id: str, window: int, floor: int
) -> None:
    """The rows of 2027-01-02, claude's 1,126,350 over 527,470, gemini's 212,624 over 119,599 and gpt's 145,261 over 134,521, give the windows 468,300, 552,950 and 853,831; grok and the embedder read their limits.

    Claude's pair is its refusal line's, gemini's and gpt's the largest at or above the floor.
    Every floor is the limit's tenth, under the window, so a post at the floor is one the window
    admits. What drifts without this pin: a pair retyped as its four-decimal ratio, which moves
    a window by a few tokens, or a floor read from a second constant instead of the row.
    """

    row = WINDOW_CAPS[model_id]

    assert window_cap(model_id) == row.window == window
    assert row.floor == floor
    assert row.floor < row.window


@pytest.mark.parametrize(("model_id", "row"), sorted(WINDOW_CAPS.items()))
def test_every_compactor_carries_the_effective_window_under_its_models_cap(
    model_id: str, row: Cap
) -> None:
    """For every table model: the cap is the limit over the ratio's figure, floored, or the limit itself without a measurement; a window over the cap lowers to it, one at or under it stands, none reads as the cap, and a gateway-prefixed id reads the same.

    The key has a model id's shape, the limit is positive, a ratio is 1.0 or more with a source
    that says something, and str() stays NAME:model.
    """

    cap = window_cap(model_id)
    assert cap is not None
    assert MODEL_ID.fullmatch(model_id) is not None
    assert row.limit > 0
    if row.ratio is None:
        assert cap == row.limit
    else:
        assert row.ratio.figure >= 1.0
        assert row.ratio.source.strip()
        assert cap * row.ratio.figure <= row.limit < (cap + 1) * row.ratio.figure
    assert Compactor("example", model_id, cap + 1).window == cap
    assert Compactor("example", model_id, cap).window == cap
    assert Compactor("example", model_id, cap - 1).window == cap - 1
    assert Compactor("example", model_id).window == cap
    assert Compactor("example", f"gateway/{model_id}", cap + 1).window == cap
    assert str(Compactor("example", model_id, cap + 1)) == f"example:{model_id}"


def test_a_ratio_under_one_a_blank_source_and_a_limit_of_nothing_are_refused_as_the_row_is_made() -> (
    None
):
    """The rows' rules have teeth: a figure under 1.0, which would raise the window above the limit, a blank source, a figure without its measurement, and a limit of zero are each refused by field and kind as the row is made, so the table cannot carry one.

    The floor reads 3 over 1.5 as 2, 4 over 1.5 as 2, and a row without a ratio as its limit.
    """

    with pytest.raises(RefusalError) as under:
        CountRatio(figure=0.99, source="a reading of 2027-01-02")
    with pytest.raises(RefusalError) as blank:
        CountRatio(figure=1.5, source=" ")
    with pytest.raises(RefusalError) as nothing:
        Cap(limit=0)

    assert refusals(under.value) == [(("figure",), "greater_than_equal")]
    assert refusals(blank.value) == [(("source",), "string_pattern_mismatch")]
    assert refusals(nothing.value) == [(("limit",), "greater_than")]
    measured = CountRatio(figure=1.5, source="a reading of 2027-01-02")
    assert Cap(limit=3, ratio=measured).window == 2
    assert Cap(limit=4, ratio=measured).window == 2
    assert Cap(limit=4).window == 4


def test_a_model_the_table_lacks_has_no_cap_and_the_placeholders_are_such_models() -> (
    None
):
    """The test compactors' placeholder ids and a claude-x are absent from the table: their windows stand as given, None included, and a slash segment the table lacks reads as absent too."""

    for model in (CLAUDE, GPT, GEMINI):
        assert window_cap(model.id) is None
    assert Compactor("example", "claude-x", 200000).window == 200000
    assert Compactor("example", "claude-x").window is None
    assert window_cap("gateway/claude-x") is None

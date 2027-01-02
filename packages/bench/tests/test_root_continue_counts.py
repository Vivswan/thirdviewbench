"""The measurement column of a continuation row: each checkpoint's two counts, the request's tokens as posted and the prompt count the provider's reply reported, and the check line naming the largest ratio per compactor beside the cap table's figure.

What drifts without these pins: a posted count that is not the figure the route cut the pass
by, a provider count guessed where the reply carried no usage block, the reviewer's count
stored in the compactor's place, or a check line with no measured ratio to hold the cap
table's figure against.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.chat_route import Route, StillClock
from helpers.continuation import REPORTED_TOKENS, StandIn
from helpers.root import (
    CONTINUATION,
    SIMILAR,
    SPEC,
    SUBAGENT,
    TASK,
    run,
    scratch_tiers,
    with_continuations,
)
from test_root_continue import (
    CLAUDE,
    GPT,
    GPT_WINDOW,
    answered,
    held_at,
    options_of,
    prompt_of,
    prompts_at,
    routed_asker,
    rows_at,
    session,
    tier_at,
    words_posted,
)

from thirdviewbench.contracts.root import WINDOW_CAPS, cap_key, style_of, window_cap
from thirdviewbench.contracts.store import Checkpoint, ContinuationRow, SessionRow
from thirdviewbench.data.build.continuations import ContinueCalls, continue_tier

# Ten words, one turn of the rolling session.
TEN = "one two three four five six seven eight nine ten"

# The text both stages answer through the real route under the codex style, which lists no heading.
SUMMARY = "Summary: the pager reads its width from the terminal.\n"

# The reviewer's reply's usage through the real route: a count the row must never carry, since the column is the compaction post's.
REVIEWER_USAGE = {"prompt_tokens": 5, "completion_tokens": 2}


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
    """Over three rows, the continuations line names a compactor the cap table holds by the table's own key, a gateway-prefixed id under the same key, with the largest ratio over the posts that reported a count and the table's figure beside it.

    The posts that reported no count are counted apart, and a compactor the table lacks is named
    by its position among those, never by its id.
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
    table = WINDOW_CAPS["gemini-4-neon"].ratio
    assert table is not None

    code, out, err = run([str(root)], capsys)

    assert (code, err) == (0, [])
    # The continuations line, the fifth of the check's lines as CLEAN in helpers.root orders them.
    assert out[4] == (
        "continuations: 3 continuation(s) under 1 source(s) in 1 file(s), against the "
        "tier file's spec; largest count ratio, the provider's over the tier's: "
        f"gemini-4-neon {140 / 100:.4f} over 3 post(s), table {table.figure:.4f}; "
        f"model 1 of 1 outside the cap table {21 / 20:.4f} over 1 post(s), 1 unreported"
    )
    assert "other-compactor" not in "\n".join(out)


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

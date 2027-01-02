"""thirdviewbench root continue over scratch tiers under tmp_path with a stand-in asker: the plan per session, the rolling windows, the two checks with their reruns, the rows and the held sessions, the skip, tier.yaml's pin and the command's lines.

What would drift silently: tier.yaml's pinned spec is what the fill holds a style's rows current
by, so the bytes stage 1 sends must be the file's prompt and the pin that prompt's hash; a reviewer
of the compactor's own family would let a family's leak habits through; a checkpoint out of
order, a leaked fact or a lost heading would reach the replay's first user turn unseen.
"""

import ast
import asyncio
import inspect
import json
import threading
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import httpx2
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from helpers.chat_route import (
    RETRY,
    TOP,
    Route,
    StillClock,
    body_of,
    responses_document,
)
from helpers.continuation import (
    CLAUDE,
    COMPACTORS,
    FACT,
    FAILED,
    FAILED_AFTER_ONE,
    GPT,
    GPT_WINDOW,
    OTHER_SOURCE,
    OUTCOME,
    PLANTED_EMAIL,
    PLANTED_NAME,
    SOURCE,
    StandIn,
    answered,
    apart_from_counts,
    asked_over,
    by_source,
    chat_answer,
    content_of,
    declined,
    held_at,
    in_listing_order,
    options_of,
    prompts_at,
    routed_asker,
    rows_at,
    run,
    session,
    table_row,
    tier_at,
    words_posted,
)
from helpers.continue_prompts import (
    ASKS,
    HEADINGS,
    prompt_of,
    prompts_text,
    reviewer_prompt,
)
from helpers.contracts import place_among
from helpers.endpoint import (
    BASE_URL,
    ENDPOINT,
    ENDPOINT_ARGV,
    ENDPOINTS,
    KEY_VARIABLE,
    OTHER,
    OTHER_ARGV,
    TOKEN,
)
from helpers.pack_store import needle_file
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.client import client_of
from thirdviewbench.contracts import continuations
from thirdviewbench.contracts.continuations import (
    ContinuePrompts,
    heading_key,
    heading_keys,
    spec_of,
)
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.root import STYLES, ContinuationSpec, window_cap
from thirdviewbench.contracts.store import (
    CONTINUATIONS_FILE,
    SESSIONS_FILE,
    TIER_FILE,
    Author,
    Fact,
    Query,
    SessionRow,
    TaskRow,
    TierFile,
)
from thirdviewbench.data.audit.call import chat
from thirdviewbench.data.audit.call.chat import NO_TEXT, Posting
from thirdviewbench.data.build.continuations import compaction
from thirdviewbench.data.build.continuations import continuations as fill
from thirdviewbench.data.build.continuations.compaction import (
    Compactor,
    dropped_heading,
    dropping,
    lacking,
    leaked_fact,
    missing_heading,
)
from thirdviewbench.data.build.continuations.continuations import (
    ContinueCalls,
    ContinueOptions,
    asked,
    continue_tier,
    plans_of,
)
from thirdviewbench.data.store import (
    CONTINUATIONS_TABLE,
    SESSIONS_TABLE,
    read_rows,
    write_rows,
)
from thirdviewbench.readers.needles import STORE_KINDS, needle_id, read_needles
from thirdviewbench.readers.question_sets import read_set
from thirdviewbench.retry import Retry
from thirdviewbench.workers import Endpoint, GroupedModel

# How a line carrying the planted name or the planted email is said.


NEEDLE_SAID = f"a line carrying the needle name {needle_id('name', PLANTED_NAME)}"


EMAIL_SAID = f"a line carrying the needle email {needle_id('email', PLANTED_EMAIL)}"


# The group answering on the Responses API, at the same base URL.
RESPONSES_ENDPOINT = Endpoint(
    base_url=BASE_URL, api_key_env=KEY_VARIABLE, api="responses"
)


def trajectory(row: SessionRow, facts: Sequence[str]) -> TaskRow:
    """A trajectory whose own session is the row's, one query over the facts given."""

    return TaskRow(
        source=row.source,
        session_sha256=row.session_sha256,
        queries=[
            Query(
                prompt="What did the session find?",
                kind="normal",
                author=Author(kind="human", model=None),
                facts=[
                    Fact(text=text, author=Author(kind="human", model=None))
                    for text in facts
                ],
            )
        ],
    )


def last_content(stand_in: StandIn, model: GroupedModel, position: int = -1) -> str:
    """The last message's content of the model's request at `position`."""

    messages = stand_in.asked_of(model)[position].messages
    content = messages[-1].get("content")

    return content if isinstance(content, str) else ""


def chat_body(content: str | None) -> bytes:
    """A chat completion's body with `content` as its one choice's words, as a route answers one."""

    return json.dumps(
        {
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
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }
    ).encode("utf-8")


# How a route refuses a request once, by the kind the line counts the retried call under, each made fresh per call since a response is read once.
REFUSALS: dict[str, Callable[[], httpx2.Response | Exception]] = {
    "429": lambda: answered(429),
    "5xx": lambda: answered(503),
    "connection": lambda: httpx2.ConnectError("planted connection words"),
}


def routed_run(
    tier: GivenFolder,
    prompts: Path,
    work: Path,
    route: Route,
    retries: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int | str | None, list[str], list[str], fill.TierFill]:
    """The command through the parser over the tier, the fill posting through `route` under a clock that waits for nothing: the exit code, the stdout and stderr lines, and the fill's outcome.

    One compactor reviewing itself, one session at a time, `retries` per call.
    """

    filled: list[fill.TierFill] = []

    def through_route(options: ContinueOptions) -> fill.TierFill:
        filled.append(
            continue_tier(
                replace(
                    options,
                    calls=ContinueCalls(asker=routed_asker(route)),
                    clock=StillClock().clock(),
                )
            )
        )

        return filled[-1]

    monkeypatch.setattr("thirdviewbench.data.build.cli.continue_tier", through_route)
    code, out, err = run(
        [
            str(tier.path),
            "--compactors",
            "example:claude-compactor",
            "--prompts",
            str(prompts),
            "--work",
            str(work),
            "--parallel",
            "1",
            "--retries",
            str(retries),
            *ENDPOINT_ARGV,
        ],
        capsys,
    )

    return code, out, err, filled[0]


def test_each_session_takes_the_compactor_of_its_family_and_a_reviewer_of_another(
    tmp_path: Path,
) -> None:
    """Under two compactors of two families, a Claude session goes to the claude compactor and a GPT one to the gpt compactor, each reviewed by the other.

    A Gemini session and a chat one with no session model, whose families have no compactor, are
    dealt among both and reviewed by the one of the other family. Stage 1's last message is the
    style's prompt byte for byte and tier.yaml's pin is that prompt's hash; stage 2's last
    message is the reviewer's prompt and the pin names its hash; a one-compactor run reviews with
    the compactor itself.
    """

    sessions = [
        session(
            [("user", "Fix the pager. [outcome]"), ("assistant", "Done.")],
            "claude-opus-4-5",
        ),
        session(
            [("user", "Fix the reader."), ("assistant", "Done.")],
            "gpt-5-codex",
            upstream="session-0002",
        ),
        session(
            [("user", "Fix the cache."), ("assistant", "Done.")],
            "gemini-2.5-pro",
            upstream="session-0003",
        ),
        session(
            [("user", "Why does it hang?"), ("assistant", "A lock.")],
            None,
            upstream="session-0004",
        ),
    ]
    tier = tier_at(tmp_path / "public", sessions)
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    filled = continue_tier(options_of(tier, path, stand_in, tmp_path / "work"))
    rows = rows_at(tier)

    claude, gpt, gemini, chat = sessions
    styles = {row.session_sha256: row.style for row in rows.values()}
    assert styles == {
        claude.session_sha256: "claude-code",
        gpt.session_sha256: "codex",
        gemini.session_sha256: "antigravity",
        chat.session_sha256: "opencode",
    }
    assert (
        rows[claude.session_sha256].compactor_model,
        rows[claude.session_sha256].reviewer_model,
    ) == ("claude-compactor", "gpt-compactor")
    assert (
        rows[gpt.session_sha256].compactor_model,
        rows[gpt.session_sha256].reviewer_model,
    ) == ("gpt-compactor", "claude-compactor")
    for row in (rows[gemini.session_sha256], rows[chat.session_sha256]):
        assert {row.compactor_model, row.reviewer_model} == {
            "claude-compactor",
            "gpt-compactor",
        }
    # The ids alone, whatever group served them: the flag's group name reaches no row.
    assert all(
        ":" not in row.compactor_model + row.reviewer_model for row in rows.values()
    )
    prompts_sent = [asked.messages[-1]["content"] for asked in stand_in.requests]
    assert sorted(prompts_sent) == sorted(
        [prompt_of(style) for style in styles.values()] + [reviewer_prompt()] * 4
    )
    assert [outcome.source for outcome in filled.outcomes] == [SOURCE]
    assert (
        filled.outcomes[0].landed,
        filled.outcomes[0].held,
        filled.outcomes[0].calls,
    ) == (4, 0, 8)

    alone = StandIn(prompts)
    continue_tier(
        options_of(
            tier_at(tmp_path / "alone", sessions[:1]),
            path,
            alone,
            tmp_path / "work",
            [CLAUDE],
            [],
        )
    )
    row = next(iter(rows_at(GivenFolder(Given("alone"), tmp_path / "alone")).values()))
    assert (row.compactor_model, row.reviewer_model) == (
        "claude-compactor",
        "claude-compactor",
    )


def test_a_prefixed_or_display_formed_id_reads_as_its_family_at_every_site(
    tmp_path: Path,
) -> None:
    """A session's model, a --compactors id and a --reviewers id each carry a provider prefix or a display form and still read as their family.

    The Bedrock-formed Claude session takes the Vertex-formed claude compactor under the
    claude-code style, reviewed by the slash-formed gpt reviewer; the middle-dot Gemini session
    takes the antigravity style; a second run keeps both rows as current. The gpt compactor is
    listed first, so a Claude session whose family match failed would be dealt that one, and the
    case proves the match. Once, the id's opening alone was read, so every such id fell to
    opencode and a Claude session under a prefixed compactor id was dealt among every compactor.
    """

    prefixed_claude = Compactor("example", "vertex_ai/claude-opus-4-8")
    prefixed_gpt = Compactor(OTHER, "openai/gpt-5.2", GPT_WINDOW)
    sessions = [
        session(
            [("user", "Fix the pager."), ("assistant", "Done.")],
            "aws_anthropic_bedrock-claude-opus-4-8",
        ),
        session(
            [("user", "Fix the reader."), ("assistant", "Done.")],
            "Antigravity \u00b7 Gemini 4 Neon",
            upstream="session-0002",
        ),
    ]
    tier = tier_at(tmp_path / "public", sessions)
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)
    options = options_of(
        tier,
        path,
        stand_in,
        tmp_path / "work",
        [prefixed_gpt, prefixed_claude],
        [GroupedModel(c.endpoint, c.id) for c in (prefixed_claude, prefixed_gpt)],
    )

    first = continue_tier(options)
    second = continue_tier(options)
    rows = rows_at(tier)

    claude, gemini = sessions
    assert (rows[claude.session_sha256].style, rows[gemini.session_sha256].style) == (
        "claude-code",
        "antigravity",
    )
    assert (
        rows[claude.session_sha256].compactor_model,
        rows[claude.session_sha256].reviewer_model,
    ) == ("vertex_ai/claude-opus-4-8", "openai/gpt-5.2")
    assert {
        rows[gemini.session_sha256].compactor_model,
        rows[gemini.session_sha256].reviewer_model,
    } == {"vertex_ai/claude-opus-4-8", "openai/gpt-5.2"}
    assert (first.outcomes[0].landed, second.outcomes[0].kept) == (2, 2)


def test_the_deal_splits_the_unmatched_sessions_evenly_and_follows_the_seed(
    tmp_path: Path,
) -> None:
    """A hundred opencode sessions and a hundred Gemini ones under two compactors of other families are dealt fifty and fifty within each style.

    The deal is the same under the same seed and session ids and another under another seed;
    every session's reviewer is of the other family than its compactor.
    """

    sessions = [
        session(
            [
                ("user", f"Question {number} about the build."),
                ("assistant", "An answer."),
            ],
            "qwen3-coder" if number < 100 else "gemini-2.5-pro",
            upstream=f"session-{number:04d}",
        )
        for number in range(200)
    ]
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    options = options_of(
        GivenFolder(Given("x"), tmp_path / "x"),
        path,
        StandIn(prompts),
        tmp_path / "work",
    )

    first = plans_of(sessions, options, prompts, 7)
    again = plans_of(sessions, options, prompts, 7)
    other = plans_of(sessions, options, prompts, 8)

    for style in ("opencode", "antigravity"):
        counts = {
            compactor: sum(
                plan.compactor == compactor and plan.style == style
                for plan in first.values()
            )
            for compactor in COMPACTORS
        }
        assert counts == {CLAUDE: 50, GPT: 50}, style
    assert {s: p.compactor for s, p in first.items()} == {
        s: p.compactor for s, p in again.items()
    }
    assert {s: p.compactor for s, p in first.items()} != {
        s: p.compactor for s, p in other.items()
    }
    assert all(
        {plan.compactor.id, plan.reviewer.id} == {"claude-compactor", "gpt-compactor"}
        for plan in first.values()
    )


def test_a_retry_after_a_partial_fill_deals_as_the_first_run_did(
    tmp_path: Path,
) -> None:
    """The deal runs over every session of the source, so the sessions a first run held get, on the retry, the compactor a fresh fill would give them; the rows of both runs together match one deal over the four."""

    sessions = [
        session(
            [
                ("user", f"Question {number}. {'[fail once]' if number % 2 else ''}"),
                ("assistant", "An answer."),
            ],
            "qwen3-coder",
            upstream=f"session-{number:04d}",
        )
        for number in range(4)
    ]
    tier = tier_at(tmp_path / "public", sessions)
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)
    options = options_of(tier, path, stand_in, tmp_path / "work")

    first = continue_tier(options)
    second = continue_tier(options)
    rows = rows_at(tier)

    assert (first.outcomes[0].landed, first.outcomes[0].held) == (2, 2)
    assert (second.outcomes[0].kept, second.outcomes[0].landed) == (2, 2)
    dealt = plans_of(sessions, options, prompts, 7)
    assert {s: row.compactor_model for s, row in rows.items()} == {
        s: plan.compactor.id for s, plan in dealt.items()
    }


def test_the_boilerplate_strip_runs_before_the_model_reads_a_turn(
    tmp_path: Path,
) -> None:
    """A human tail form and an assistant submission marker, ordinary whole lines of the stored session, reach neither stage's request nor the written row, while the ordinary text around them does.

    The checkpoint's marks stay positions in the stored session: the one checkpoint ends at the
    last stored turn with the stored token count, the stripped lines counted in.
    """

    tail_form = "If you want to end the task, please issue the following command: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`"
    marker_line = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
    row = session(
        [
            (
                "user",
                f"Fix the pager.\n\n{tail_form}\nAnd then some more harness words.",
            ),
            ("assistant", f"I fixed the pager.\n{marker_line}"),
        ],
        "claude-opus-4-5",
    )
    tier = tier_at(tmp_path / "public", [row])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    continue_tier(options_of(tier, path, stand_in, tmp_path / "work"))
    rows = rows_at(tier)

    sent = "\n".join(
        content_of(message) for asked in stand_in.requests for message in asked.messages
    )
    assert tail_form not in sent and marker_line not in sent
    assert "Fix the pager." in sent and "I fixed the pager." in sent
    assert "And then some more harness words." not in sent
    (point,) = rows[row.session_sha256].checkpoints
    assert tail_form not in point.text and marker_line not in point.text
    assert (point.up_to_turn, point.up_to_tokens) == (2, row.tokens)


def test_a_turn_with_no_words_keeps_its_place_in_the_marks_and_leaves_the_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tool result stored with no words and an assistant turn the strip empties reach neither stage's body, while the turns around them go in their order and both count in the checkpoint's marks.

    The stored one is a command's empty output as the sessions worker writes it. A provider
    refuses a message whose content is the empty string (gemini's 400, invalid request body, on
    every posttrainbench session of the field tier), so the body carries none.
    """

    marker_line = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
    row = session(
        [
            ("user", "Fix the pager."),
            ("assistant", "Running make."),
            ("user", ""),
            ("assistant", marker_line),
            ("user", "Thanks."),
        ],
        tool_results={2},
    )
    reply = chat_body("\n".join([*HEADINGS["claude-code"], "Summary: fine"]) + "\n")
    route = Route([answered(200, reply), answered(200, reply)], tmp_path)
    tier = tier_at(tmp_path / "public", [row])
    _, prompts = prompts_at(tmp_path / "prompts.yaml")

    code, _, err, filled = routed_run(
        tier, prompts, tmp_path / "work", route, 0, monkeypatch, capsys
    )

    assert (code, err, filled.outcomes[0].landed) == (0, [], 1)
    assert body_of(route.sent[0])["messages"] == [
        {"role": "user", "content": "Fix the pager."},
        {"role": "assistant", "content": "Running make."},
        {"role": "user", "content": "Thanks."},
        {"role": "user", "content": prompt_of("claude-code")},
    ]
    (point,) = rows_at(tier)[row.session_sha256].checkpoints
    assert (point.up_to_turn, point.up_to_tokens) == (5, row.tokens)


def test_a_session_over_the_window_rolls_into_rising_checkpoints_and_one_within_takes_one(
    tmp_path: Path,
) -> None:
    """Under the gpt compactor's window of 45 words, a GPT session of six ten-word turns rolls into passes of three, two and one turns, checkpoints at turns 3, 5 and 6 with rising marks, every stage-1 request within the window.

    The codex prompt is 14 words and a checkpoint 11, so the first pass has room for 30 turn words
    and the next ones for 20: the bound is the posted request's, not the turns' alone. The second
    and third stage-1 requests open with the checkpoint before them; a session within the window
    makes one checkpoint ending at its last turn with the session's own token count; a session
    whose 30-word second turn fits beside the prompt but not beside the prompt and the first
    checkpoint is held after one post, that checkpoint riding with the reason.
    """

    ten = "one two three four five six seven eight nine ten"
    long = session(
        [
            ("user", ten),
            ("assistant", ten),
            ("user", ten),
            ("assistant", ten),
            ("user", ten),
            ("assistant", ten),
        ],
        "gpt-5",
    )
    short = session(
        [
            ("user", "Fix the reader."),
            ("assistant", "Done, the reader takes a trailing comma."),
        ],
        "gpt-5",
        upstream="session-0002",
    )
    thirty = " ".join(["word"] * 30)
    gapped = session(
        [
            ("user", "alpha beta gamma delta epsilon zeta eta theta iota kappa"),
            ("assistant", thirty),
            ("assistant", ""),
            ("user", "one two three four five"),
        ],
        "gpt-5",
        upstream="session-0003",
    )
    tier = tier_at(tmp_path / "public", [long, short, gapped])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    continue_tier(options_of(tier, path, stand_in, tmp_path / "work"))
    rows = rows_at(tier)

    rolled = rows[long.session_sha256].checkpoints
    assert [(point.up_to_turn, point.up_to_tokens) for point in rolled] == [
        (3, 30),
        (5, 50),
        (6, 60),
    ]
    assert all(point.tokens == len(point.text.split()) for point in rolled)
    stage_one = [
        asked
        for asked in stand_in.asked_of(GPT)
        if asked.messages[-1]["content"] == prompt_of("codex")
        and any(message.get("content") == ten for message in asked.messages)
    ]
    assert [len(asked.messages) for asked in stage_one] == [4, 4, 3]
    assert all(words_posted(asked.messages) <= GPT_WINDOW for asked in stage_one)
    assert stage_one[0].messages[:-1] == [
        {"role": "user", "content": ten},
        {"role": "assistant", "content": ten},
        {"role": "user", "content": ten},
    ]
    assert [asked.messages[0]["content"] for asked in stage_one[1:]] == [
        rolled[0].text,
        rolled[1].text,
    ]
    (one,) = rows[short.session_sha256].checkpoints
    assert (one.up_to_turn, one.up_to_tokens) == (2, short.tokens)
    assert gapped.session_sha256 not in rows
    held = held_at(tmp_path / "work", tier, gapped)
    assert held is not None
    (first,) = held.checkpoints
    over = (
        len(prompt_of("codex").split())
        + first.tokens
        + len(thirty.split())
        - GPT_WINDOW
    )
    assert held.reason == (
        f"turn 2 alone exceeds the window {GPT_WINDOW} by {over} tokens with the fixed part"
    )
    assert (first.up_to_turn, first.up_to_tokens) == (1, 10)


def test_the_heading_checks_read_listed_headings_in_order_and_kept_heading_lines() -> (
    None
):
    """Part one finds the first listed heading that opens no heading line in order; part two finds the first heading line of the compaction that the review's heading lines drop.

    Both read the one heading map, heading_keys: a line opening with a listed heading, by key,
    so a heading inside a longer word opens no line and one behind a bold mark does, or a content
    line of a heading CommonMark reads, every line of a two-line Setext heading among them, and a
    hash line inside a fenced block is none; the lines are the parser's, so a line separator or a
    form feed inside a line shifts no heading, and each is carried as its key. A Markdown heading
    the review returns as plain words outside a fence is kept, the carried key matched the way a
    listed heading is; a fenced line is a heading of no kind, listed or not.
    """

    headings = HEADINGS["claude-code"]
    both = f"{headings[0]}\nsome text\n{headings[1]}\nmore\n"

    def missing(text: str, listed: list[str]) -> int | None:
        wanted = [heading_key(heading) for heading in listed]

        return missing_heading(heading_keys(text, wanted), wanted)

    def dropped(before: str, after: str, listed: list[str]) -> int | None:
        had = heading_keys(before, [heading_key(heading) for heading in listed])

        return dropped_heading(had, heading_keys(after, had))

    assert missing(both, headings) is None
    assert missing(f"{headings[1]}\n{headings[0]}\n", headings) == 1
    assert missing("no headings here\n", headings) == 0
    assert missing(f"{headings[0]}: what was asked\n{headings[1]}\n", headings) is None
    assert missing(f"{headings[0]}s\n{headings[1]}\n", headings) == 0
    assert missing(f"**{headings[0]}**\n{headings[1]}\n", headings) is None
    assert missing("## Aiming\n", ["## Aim"]) == 0
    assert missing("anything\n", []) is None
    assert heading_keys(
        f"{both}# Notes\n  ## Deep\nplain # not\n\nDetails\n=======\n```\n# fenced\n```\n",
        headings,
    ) == [headings[0], headings[1], "Notes", "Deep", "Details"]
    assert dropped(both, both, headings) is None
    assert dropped(both, f"{headings[0]}\nedited\n", headings) == 1
    assert dropped(both, f"{headings[1]}\n{headings[0]}\n", headings) == 1
    assert dropped("# Notes\nfine\n", "fine\n", []) == 0
    assert dropped("Details\n=======\nfine\n", "fine\n", []) == 0
    two_lines = "Cache\ninvalidation\n============\nfine\n"
    assert heading_keys(two_lines, []) == ["Cache", "invalidation"]
    assert dropped(two_lines, "Cache\nfine\n", []) == 1
    assert dropped(two_lines, "Cache\ninvalidation\nedited\n", []) is None
    assert dropped(two_lines, "```\nCache\ninvalidation\n```\n", []) == 0
    assert heading_keys(f"```\n{headings[0]}\n```\n{headings[0]}\n", headings) == [
        headings[0]
    ]
    for inside in ("\u2028", "\f"):
        shifted = f"Intro\n\nLog{inside}output\n\nCache\ninvalidation\n============\n"
        assert heading_keys(shifted, []) == ["Cache", "invalidation"]
        assert dropped(shifted, "Cache\nfine\n", []) == 1
    assert heading_keys("Cache\r\ninvalidation\r\n============\r\n", []) == [
        "Cache",
        "invalidation",
    ]


def test_every_heading_check_reads_a_text_through_the_one_heading_map() -> None:
    """The compactor names neither lines_of nor the parser: each stage check reads a text through heading_keys alone, so none takes a fenced or plain line for a heading; heading_key reads a line inside heading_keys and a listed heading elsewhere.

    What would drift silently: a stage check with its own reading of the text, the class behind
    three holds of one change (a repeat count over every raw line, then over a prefix match, then
    a retention check keeping a heading by a fenced comment).
    """

    def callers_of_heading_key(module: ModuleType) -> set[str]:
        return {
            function.name
            for function in ast.walk(ast.parse(inspect.getsource(module)))
            if isinstance(function, ast.FunctionDef)
            and any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "heading_key"
                for node in ast.walk(function)
            )
        }

    named = {
        node.id
        for node in ast.walk(ast.parse(inspect.getsource(compaction)))
        if isinstance(node, ast.Name)
    }

    assert "heading_keys" in named
    assert named.isdisjoint({"lines_of", "COMMONMARK"})
    assert callers_of_heading_key(compaction) == {"lacking", "dropping"}
    assert callers_of_heading_key(continuations) == {
        "heading_keys",
        "headings_once_and_opening_the_prompt",
    }


def test_both_stages_read_a_heading_by_its_words_under_any_markdown_decoration() -> (
    None
):
    """Stage 1 accepts decorated listed headings in order and once each, and names the first whose words differ or that two heading lines carry; stage 2 accepts a redecorated edit and names the first heading line it drops or repeats.

    What would drift silently: a compactor's `## 1. Heading` or `1. **Heading**` against a list
    of plain `1. Heading`, and a reviewer's redecoration of a kept heading, held real sessions
    by the decoration alone; a heading carried twice under two decorations passed both stages
    once the decoration came off; a heading with escaped marks was held under bold, a scan of
    the marks by hand reading its escapes as a run; a repeat count over every raw line held a
    heading that opens another listed heading's words, and a fenced comment under its heading; a
    retention check over every raw line let a fenced comment stand in for its removed heading.
    """

    headings = HEADINGS["claude-code"]
    compacted = (
        f"## {headings[0]}\n"
        "The user asked for the pager to stop at the last page.\n"
        "\n"
        f"{headings[1][:3]}**{headings[1][3:]}**:\n"
        "- the pager's page size\n"
        "# Notes\n"
        "none\n"
    )
    words_changed = compacted.replace("Concepts**:", "Concept**:")
    second_twice = compacted.replace("# Notes\n", f"### {headings[1]}\n# Notes\n")
    redecorated = (
        f"**{headings[0]}**\n"
        "The user asked for the pager to stop at the last page.\n"
        "\n"
        f"### {headings[1]}\n"
        "- the pager's page size\n"
        "## Notes\n"
        "none\n"
    )
    second_dropped = redecorated.replace(f"### {headings[1]}\n", "")
    third_dropped = redecorated.replace("## Notes\n", "")
    third_plain = redecorated.replace("## Notes\n", "Notes:\n")
    second_repeated = redecorated.replace("## Notes\n", f"{headings[1]}:\n## Notes\n")

    assert lacking(headings)(compacted) is None
    assert (
        lacking(headings)(words_changed) == "the output lacks heading 2 of 2 in order"
    )
    assert (
        lacking(headings)(second_twice)
        == "the output repeats heading 2 of 2 on 2 lines"
    )
    assert dropping(compacted, headings)(redecorated) is None
    assert (
        dropping(compacted, headings)(second_dropped)
        == "the edit drops heading line 2 of 3"
    )
    assert (
        dropping(compacted, headings)(third_dropped)
        == "the edit drops heading line 3 of 3"
    )
    assert dropping(compacted, headings)(third_plain) is None
    assert (
        dropping(compacted, headings)(second_repeated)
        == "the edit repeats heading line 2 of 3 on 2 lines"
    )
    escaped = [r"Handle \*args and \*\*kwargs"]
    assert lacking(escaped)(f"**{escaped[0]}**\nbody\n") is None
    assert (
        dropping(f"{escaped[0]}\nbody\n", escaped)(f"## {escaped[0]}\nbody\n") is None
    )
    assert (
        lacking(["Plan", "Plan details"])("Plan\nfirst\nPlan details\nmore\n") is None
    )
    assert (
        lacking(["Plan", "Plan details"])("**Plan details**: edited\n")
        == "the output lacks heading 1 of 2 in order"
    )
    assert (
        dropping("Plan\nfirst\nPlan details\nmore\n", ["Plan", "Plan details"])(
            "**Plan details**: edited\n"
        )
        == "the edit drops heading line 1 of 2"
    )
    built = "# Build\nrun make\n```sh\nmake\n```\n"
    commented = built.replace("```sh\n", "```sh\n# Build\n")
    assert dropping(built, [])(commented) is None
    assert (
        dropping(commented, [])(built.replace("run make\n", "run make\n# Build\n"))
        == "the edit repeats heading line 1 of 1 on 2 lines"
    )
    assert (
        dropping(commented, [])(commented.replace("# Build\nrun make\n", "run make\n"))
        == "the edit drops heading line 1 of 1"
    )
    steps = "## Compile\nfirst\n## Verify\nsecond\n```sh\n# Verify\n```\n"
    swapped = "## Verify\nsecond\n## Compile\nfirst\n```sh\n# Verify\n```\n"
    assert dropping(steps, [])(swapped) == "the edit drops heading line 2 of 2"


# Nine listed headings in a hand-written style's order, so a position reads as the fill's N of 9.
NINE = [
    f"{number}. {words}"
    for number, words in enumerate(
        (
            "Request",
            "Concepts",
            "Files and Code Sections",
            "Errors and Fixes",
            "Problem Solving",
            "User Messages",
            "Pending Work",
            "Current Work",
            "Next Step",
        ),
        1,
    )
]


@pytest.mark.parametrize(
    ("line", "key"),
    [
        ("7. Pending Work: none left after the pager fix.", NINE[6]),
        ("5. Problem Solving / checks run:", NINE[4]),
        ("3. Files and Code Sections (two files edited):", NINE[2]),
        ("## 7. Pending Work: none left after the pager fix.", NINE[6]),
        ("**7. Pending Work**: resolved.", NINE[6]),
    ],
    ids=[
        "a colon and the section's words",
        "a slash, more words and a colon",
        "a parenthesis and a colon",
        "a Markdown heading carrying its content",
        "a bold heading carrying its content",
    ],
)
def test_a_heading_line_carrying_its_content_is_keyed_by_the_heading_alone(
    line: str, key: str
) -> None:
    """A line whose key opens with a listed heading's key is carried as that key, the rest of the line being the section's content, so the heading map reads the heading and the reviewer may edit the content.

    What would drift silently: the compactor writes a listed heading and its section on one
    line, and a key over the whole line held every session whose reviewer touched the content.
    """

    assert heading_keys(f"{line}\n", NINE) == [key]
    assert heading_keys("# Notes on caching\n", NINE) == ["Notes on caching"]


def test_an_edit_of_the_content_on_a_heading_line_keeps_the_heading() -> None:
    """Stage 2 keeps a heading line whose content the reviewer edited, names the position of one whose heading words changed, and counts two lines opening with one heading as a repeat; stage 1 reads the same lines once each.

    What would drift silently: a reviewer removing the outcome from a heading's own line, the
    edit the second stage exists for, held the session as a dropped heading.
    """

    compacted = "".join(f"{heading}: the section's words.\n" for heading in NINE)
    edited = compacted.replace(
        "7. Pending Work: the section's words.\n", "7. Pending Work: resolved.\n"
    )
    words_changed = compacted.replace(
        "7. Pending Work: the section's words.\n", "7. Pending Items: resolved.\n"
    )
    twice = compacted.replace(
        "7. Pending Work: the section's words.\n",
        "7. Pending Work: the first words.\n7. Pending Work: the second words.\n",
    )

    assert lacking(NINE)(compacted) is None
    assert lacking(NINE)(twice) == "the output repeats heading 7 of 9 on 2 lines"
    assert dropping(compacted, NINE)(edited) is None
    assert (
        dropping(compacted, NINE)(words_changed) == "the edit drops heading line 7 of 9"
    )
    assert (
        dropping(compacted, NINE)(twice)
        == "the edit repeats heading line 7 of 9 on 2 lines"
    )


def test_a_leaked_fact_is_one_the_text_states_and_its_input_does_not() -> None:
    """A fact in the text and not in the input, whitespace and case folded, is the leak by its position; a fact the input carries too is none, and an empty fact never matches."""

    facts = ["The cache grew", "the EVICTION hook  never ran", ""]

    assert leaked_fact("Finding: the cache   grew fast.", "we saw nothing", facts) == 0
    assert leaked_fact("The Eviction hook never ran.", "the cache grew", facts) == 1
    assert leaked_fact("the cache grew", "The cache grew, said the log.", facts) is None
    assert leaked_fact("a summary", "input", facts) is None


def test_a_leaked_fact_holds_the_session_under_work_and_a_reviewed_outcome_lands(
    tmp_path: Path,
) -> None:
    """A session whose summary states its trajectory's fact, absent from its turns, lands no row; one whose turns carry the fact lands; a planted outcome line the reviewer takes out leaves the checkpoint landed with the edit.

    The table holds the other rows, the work record carries the reason by positions, the refused
    text and the plan's models by id, and the command's problem line names the session by its
    row; no row names the facts it was held against, which root check reads from tasks.parquet.
    """

    leaking = session(
        [("user", "Look at the cache. [leak]"), ("assistant", "I looked.")],
        "claude-opus-4-5",
    )
    quoting = session(
        [("user", f"The log says: {FACT}"), ("assistant", "Noted.")],
        "claude-opus-4-5",
        upstream="session-0002",
    )
    outcome = session(
        [("user", "Fix the pager. [outcome]"), ("assistant", "Fixed.")],
        "gpt-5",
        upstream="session-0003",
    )
    sessions = [leaking, quoting, outcome]
    tier = tier_at(
        tmp_path / "public",
        sessions,
        [
            trajectory(leaking, [FACT]),
            trajectory(quoting, [FACT]),
        ],
    )
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)
    work = tmp_path / "work"

    filled = continue_tier(options_of(tier, path, stand_in, work))
    rows = rows_at(tier)

    assert set(rows) == {quoting.session_sha256, outcome.session_sha256}
    (point,) = rows[outcome.session_sha256].checkpoints
    assert OUTCOME not in point.text
    assert point.text.startswith("Summary: Fix the pager. [outcome]")
    held = held_at(work, tier, leaking)
    assert held is not None
    assert (held.reason, held.checkpoints, held.style, held.compactor_model) == (
        "checkpoint 1 states fact 1 of 1, absent from its input",
        [],
        "claude-code",
        "claude-compactor",
    )
    assert held.rejected is not None
    assert FACT in held.rejected
    assert held_at(work, tier, quoting) is None
    assert filled.outcomes[0].problems == [
        f"{SOURCE}/{table_row(sessions, leaking)}: checkpoint 1 states fact 1 of 1, absent from its input"
    ]
    assert (filled.outcomes[0].landed, filled.outcomes[0].held) == (2, 1)


@pytest.mark.parametrize(
    ("marker", "model", "reason", "calls"),
    [
        ("[no heading once]", "claude-opus-4-5", None, 3),
        (
            "[no heading]",
            "claude-opus-4-5",
            "stage 1, checkpoint 1: the output lacks heading 1 of 2 in order, twice",
            2,
        ),
        ("[edit drops once]", "claude-opus-4-5", None, 3),
        (
            "[edit drops]",
            "claude-opus-4-5",
            "stage 2, checkpoint 1: the edit drops heading line 1 of 2, twice",
            3,
        ),
        ("[no heading]", "gpt-5", None, 2),
        (
            "[markdown] [edit drops]",
            "gpt-5",
            "stage 2, checkpoint 1: the edit drops heading line 1 of 1, twice",
            3,
        ),
        ("[fail]", "gpt-5", f"stage 1, checkpoint 1: {FAILED}", 1),
        ("[review fail]", "gpt-5", f"stage 2, checkpoint 1: {FAILED}", 2),
    ],
    ids=[
        "stage 1 lacks a heading once and the rerun passes",
        "stage 1 lacks a heading twice",
        "stage 2 drops a heading line once and the rerun passes",
        "stage 2 drops a heading line twice",
        "codex lists no heading, so stage 1's part never fires",
        "codex keeps a Markdown heading under stage 2's part",
        "stage 1 answers nothing",
        "stage 2 answers nothing",
    ],
)
def test_a_heading_fault_reruns_its_stage_once_and_a_second_holds_the_session(
    marker: str, model: str, reason: str | None, calls: int, tmp_path: Path
) -> None:
    """A stage whose output fails its part of the heading check runs once more, and a passing rerun lands the row.

    A second failure, or a request the route answered nothing to, holds the session with the
    stage, the checkpoint and the position in its reason, and the refused text in its record; a
    run that held its only session still pins tier.yaml, its source reconciled and no table
    written, since the pin follows every table saying the spec and an absent table says nothing
    against it.
    """

    row = session(
        [("user", f"Fix the pager. {marker}"), ("assistant", "Fixed.")], model
    )
    tier = tier_at(tmp_path / "public", [row])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)
    work = tmp_path / "work"

    filled = continue_tier(options_of(tier, path, stand_in, work))
    held = held_at(work, tier, row)

    assert len(stand_in.requests) == calls
    if reason is None:
        assert held is None
        assert set(rows_at(tier)) == {row.session_sha256}
        assert filled.outcomes[0].problems == []
        return

    assert rows_at(tier) == {}
    assert held is not None
    assert held.reason == reason
    declared = TierFile.model_validate(
        yaml.safe_load((tier.path / TIER_FILE).read_bytes())
    )
    assert (declared.continuations, filled.pinned) == (spec_of(prompts), True)
    assert (held.rejected is None) == ("fail" in marker)
    assert filled.outcomes[0].problems == [
        f"{SOURCE}/{table_row([row], row)}: {reason}"
    ]


def test_a_second_run_keeps_current_rows_and_a_changed_prompts_file_regenerates_its_style_alone(
    tmp_path: Path,
) -> None:
    """A rerun under the same file makes no call and keeps every row; an edited prompts file regenerates the rows of the style whose prompt changed and keeps the other style's, the rows standing under tier.yaml's spec and never under a hash of their own.

    A row whose session left the table is dropped, and tier.yaml's spec follows the file each
    time while its other fields stay as written.
    """

    first = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    second = session(
        [("user", "Fix the reader."), ("assistant", "Fixed.")],
        "gpt-5",
        upstream="session-0002",
    )
    tier = tier_at(tmp_path / "public", [first, second])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    declared = tier.path / TIER_FILE
    before = TierFile.model_validate(yaml.safe_load(declared.read_bytes()))

    stand_in = StandIn(prompts)
    filled = continue_tier(options_of(tier, path, stand_in, tmp_path / "work"))
    assert (filled.pinned, len(stand_in.requests)) == (True, 4)
    pinned = TierFile.model_validate(yaml.safe_load(declared.read_bytes()))
    assert pinned.continuations == spec_of(prompts)
    assert pinned.model_copy(update={"continuations": None}) == before

    again = StandIn(prompts)
    filled = continue_tier(options_of(tier, path, again, tmp_path / "work"))
    assert (
        filled.pinned,
        again.requests,
        filled.outcomes[0].kept,
        filled.outcomes[0].landed,
    ) == (False, [], 2, 0)

    edited = prompts_text().replace(ASKS["codex"], f"{ASKS['codex']} Keep it short.")
    changed, changed_path = prompts_at(tmp_path / "prompts-2.yaml", edited)
    kept_before = rows_at(tier)[first.session_sha256]
    third = StandIn(changed)
    filled = continue_tier(options_of(tier, changed_path, third, tmp_path / "work"))
    rows = rows_at(tier)

    # The codex style alone regenerates, two requests for the gpt session; the claude session's row stands as it was.
    assert (
        filled.pinned,
        len(third.requests),
        filled.outcomes[0].kept,
        filled.outcomes[0].landed,
    ) == (True, 2, 1, 1)
    assert set(rows) == {first.session_sha256, second.session_sha256}
    assert rows[first.session_sha256] == kept_before
    assert {asked.model.id for asked in third.requests} <= {GPT.id, CLAUDE.id}
    assert TierFile.model_validate(
        yaml.safe_load(declared.read_bytes())
    ).continuations == spec_of(changed)

    write_rows(tier.path / "sources" / SOURCE / SESSIONS_FILE, SESSIONS_TABLE, [second])
    fourth = StandIn(changed)
    filled = continue_tier(options_of(tier, changed_path, fourth, tmp_path / "work"))

    assert (fourth.requests, set(rows_at(tier))) == ([], {second.session_sha256})


def table_of(tier: GivenFolder, source: str) -> Path:
    """The source's continuations table under the tier."""

    return tier.path / "sources" / source / CONTINUATIONS_FILE


def restamped(table: Path, spec: ContinuationSpec) -> None:
    """The table rewritten with its rows as they are and `spec` in its metadata: the state an interrupted upgrade leaves a rewritten source in."""

    write_rows(
        table,
        CONTINUATIONS_TABLE,
        read_rows(table, CONTINUATIONS_TABLE),
        metadata=fill.spec_metadata(spec),
    )


def two_source_tier(root: Path) -> GivenFolder:
    """A scratch tier of one claude session per source, the public source's and the other's."""

    first = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    second = session(
        [("user", "Fix the reader."), ("assistant", "Fixed.")],
        "claude-opus-4-5",
        OTHER_SOURCE,
        "session-0002",
    )

    return tier_at(root, [first, second])


def changed_prompts(tmp_path: Path) -> tuple[ContinuePrompts, Path]:
    """The prompts file with the claude-code prompt edited, so that style's rows go stale alone."""

    edited = prompts_text().replace(
        ASKS["claude-code"], f"{ASKS['claude-code']} Keep it short."
    )

    return prompts_at(tmp_path / "prompts-2.yaml", edited)


def specs_of(tier: GivenFolder) -> dict[str, ContinuationSpec | None]:
    """What each source's continuations table says it stands under, by the source, since the listing's order is the names' POSIX sort and no pin fixes it."""

    return {
        name: fill.spec_under(table_of(tier, name)) for name in (SOURCE, OTHER_SOURCE)
    }


def records_outside_reports(folder: Path) -> list[Path]:
    """Every JSON file under the folder that is not a run's report: what a work folder holds beside the reports, nothing here."""

    return [
        path for path in folder.rglob("*.json") if not path.name.startswith("continue-")
    ]


@pytest.mark.parametrize(
    "broken",
    [b"not a parquet file", None],
    ids=[
        "a sessions table that is no Parquet file",
        "a sessions table of another shape",
    ],
)
def test_a_source_the_reader_refused_holds_the_pin_while_each_rewritten_table_says_its_own_spec(
    tmp_path: Path, broken: bytes | None
) -> None:
    """Under changed prompts, a run that skips a source whose sessions table the reader refused regenerates the others and pins no spec, so the skipped source's old rows never pass as current under prompts they were not written under.

    Each table says in its own metadata which spec its rows stand under, the rewritten one the
    new spec and the skipped source's the pinned one, until a run reads every source, pays for
    the skipped one alone and pins; no record outside the tables says anything about it.

    What would drift silently: a completed source advancing the tier-wide pin while another was
    skipped, the skipped source's rows then reading as current at the rerun with no call made.
    """

    tier = two_source_tier(tmp_path / "public")
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    assert continue_tier(options_of(tier, path, StandIn(prompts), work)).pinned
    declared = tier.path / TIER_FILE
    pinned_before = declared.read_bytes()
    changed, changed_path = changed_prompts(tmp_path)
    table = tier.path / "sources" / OTHER_SOURCE / SESSIONS_FILE
    sound = table.read_bytes()
    if broken is None:
        pq.write_table(pa.table({"other": [1]}), table)
    else:
        table.write_bytes(broken)

    skipping = StandIn(changed)
    filled = continue_tier(options_of(tier, changed_path, skipping, work))

    assert {o.source: (o.landed, o.records is None) for o in filled.outcomes} == {
        OTHER_SOURCE: (0, True),
        SOURCE: (1, False),
    }
    assert (filled.pinned, len(skipping.requests)) == (False, 2)
    assert declared.read_bytes() == pinned_before
    assert specs_of(tier) == {SOURCE: spec_of(changed), OTHER_SOURCE: spec_of(prompts)}
    assert records_outside_reports(work) == []

    table.write_bytes(sound)
    restored = StandIn(changed)
    filled = continue_tier(options_of(tier, changed_path, restored, work))

    assert by_source(filled.outcomes, "kept", "landed") == {
        OTHER_SOURCE: (0, 1),
        SOURCE: (1, 0),
    }
    assert (filled.pinned, len(restored.requests)) == (True, 2)
    assert TierFile.model_validate(
        yaml.safe_load(declared.read_bytes())
    ).continuations == spec_of(changed)
    assert specs_of(tier) == dict.fromkeys((SOURCE, OTHER_SOURCE), spec_of(changed))


def test_an_interrupted_upgrade_leaves_each_rewritten_table_saying_its_spec_and_a_rerun_reads_it_there(
    tmp_path: Path,
) -> None:
    """Each continuations table carries the spec its rows were written under in its own file metadata, so a rerun after an interrupted upgrade reads there which sources were rewritten, keeps them with no call, regenerates the rest and pins tier.yaml last.

    What would drift silently: a rerun after an interruption comparing every source with
    tier.yaml's old spec would regenerate, and pay for, the sources the interrupted run had
    already rewritten.
    """

    tier = two_source_tier(tmp_path / "public")
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    continue_tier(options_of(tier, path, StandIn(prompts), work))
    changed, changed_path = changed_prompts(tmp_path)
    declared = tier.path / TIER_FILE
    pinned_before = declared.read_bytes()
    # The interrupted upgrade: the other source's table rewritten under the new prompts, tier.yaml not yet pinned.
    restamped(table_of(tier, OTHER_SOURCE), spec_of(changed))
    assert specs_of(tier) == {SOURCE: spec_of(prompts), OTHER_SOURCE: spec_of(changed)}

    resumed = StandIn(changed)
    filled = continue_tier(options_of(tier, changed_path, resumed, work))

    # The public source regenerates under the new prompts; the other keeps its rows by its table's own word, no call made for it.
    assert by_source(filled.outcomes, "kept", "landed") == {
        OTHER_SOURCE: (1, 0),
        SOURCE: (0, 1),
    }
    assert len(resumed.requests) == 2
    assert filled.pinned and declared.read_bytes() != pinned_before
    assert TierFile.model_validate(
        yaml.safe_load(declared.read_bytes())
    ).continuations == spec_of(changed)
    assert specs_of(tier) == dict.fromkeys((SOURCE, OTHER_SOURCE), spec_of(changed))


@pytest.mark.parametrize(
    ("under_changed", "expected", "pins"),
    [
        (False, {OTHER_SOURCE: (0, 1), SOURCE: (1, 0)}, False),
        (True, {OTHER_SOURCE: (1, 0), SOURCE: (0, 1)}, True),
    ],
    ids=["under the old pin", "under the new prompts"],
)
def test_a_rerun_from_another_work_folder_reads_what_each_table_says_of_itself(
    tmp_path: Path,
    under_changed: bool,
    expected: dict[str, tuple[int, int]],
    pins: bool,
) -> None:
    """After an interrupted upgrade, a rerun given another --work reads each table's own spec: under the old pin the rewritten source regenerates, under the new prompts it is kept with no call, and no work folder holds anything of it.

    What would drift silently: a rewritten table passing as standing under the pin once a
    record outside it, keyed by the tier's name and the source, is out of reach.
    """

    tier = two_source_tier(tmp_path / "public")
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    continue_tier(options_of(tier, path, StandIn(prompts), tmp_path / "work"))
    changed, changed_path = changed_prompts(tmp_path)
    restamped(table_of(tier, OTHER_SOURCE), spec_of(changed))
    used, used_path = (changed, changed_path) if under_changed else (prompts, path)
    stand_in = StandIn(used)

    filled = continue_tier(options_of(tier, used_path, stand_in, tmp_path / "work-2"))

    assert by_source(filled.outcomes, "kept", "landed") == expected
    assert (len(stand_in.requests), filled.pinned) == (2, pins)
    assert specs_of(tier) == dict.fromkeys((SOURCE, OTHER_SOURCE), spec_of(used))
    assert records_outside_reports(tmp_path) == []


def test_two_tiers_of_one_name_over_one_work_folder_share_nothing_of_their_specs(
    tmp_path: Path,
) -> None:
    """Two scratch tiers both named public, the first mid-upgrade, filled over one work folder: the second pays for its own sessions and pins its own tier.yaml, the first's tables untouched, since each table alone says what it stands under.

    What would drift silently: a record under the work folder, keyed by the tier's name and the
    source, standing for another tier's table.
    """

    work = tmp_path / "work"
    first = two_source_tier(tmp_path / "a" / "public")
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    continue_tier(options_of(first, path, StandIn(prompts), work))
    changed, changed_path = changed_prompts(tmp_path)
    restamped(table_of(first, OTHER_SOURCE), spec_of(changed))
    before = [table_of(first, name).read_bytes() for name in (SOURCE, OTHER_SOURCE)]
    second = two_source_tier(tmp_path / "b" / "public")
    stand_in = StandIn(changed)

    filled = continue_tier(options_of(second, changed_path, stand_in, work))

    assert by_source(filled.outcomes, "kept", "landed") == {
        OTHER_SOURCE: (0, 1),
        SOURCE: (0, 1),
    }
    assert (len(stand_in.requests), filled.pinned) == (4, True)
    assert [
        table_of(first, name).read_bytes() for name in (SOURCE, OTHER_SOURCE)
    ] == before
    assert specs_of(first) == {SOURCE: spec_of(prompts), OTHER_SOURCE: spec_of(changed)}
    assert specs_of(second) == dict.fromkeys((SOURCE, OTHER_SOURCE), spec_of(changed))
    assert records_outside_reports(work) == []


def test_after_a_fill_every_table_that_exists_says_the_run_s_spec_an_emptied_source_s_included(
    tmp_path: Path,
) -> None:
    """After a fill under a spec every continuations table that exists says that spec, the rows it holds or none: a source emptied between two fills keeps an empty table under the spec, which an upgrade restamps with the new spec as it pins it.

    What would drift silently: an empty table left under the old spec while the other source
    advanced the pin, root check then naming it as standing under a spec tier.yaml does not pin.
    """

    tier = two_source_tier(tmp_path / "public")
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    assert continue_tier(options_of(tier, path, StandIn(prompts), work)).pinned
    write_rows(tier.path / "sources" / OTHER_SOURCE / SESSIONS_FILE, SESSIONS_TABLE, [])

    emptied = continue_tier(options_of(tier, path, StandIn(prompts), work))

    assert by_source(emptied.outcomes, "kept", "landed") == {
        OTHER_SOURCE: (0, 0),
        SOURCE: (1, 0),
    }
    assert (rows_at(tier, OTHER_SOURCE), specs_of(tier)) == (
        {},
        dict.fromkeys((SOURCE, OTHER_SOURCE), spec_of(prompts)),
    )

    changed, changed_path = changed_prompts(tmp_path)
    upgraded = continue_tier(options_of(tier, changed_path, StandIn(changed), work))
    again = continue_tier(options_of(tier, changed_path, StandIn(changed), work))

    assert by_source(upgraded.outcomes, "kept", "landed") == {
        OTHER_SOURCE: (0, 0),
        SOURCE: (0, 1),
    }
    assert (upgraded.pinned, again.pinned) == (True, False)
    assert (rows_at(tier, OTHER_SOURCE), specs_of(tier)) == (
        {},
        dict.fromkeys((SOURCE, OTHER_SOURCE), spec_of(changed)),
    )


def test_a_single_source_emptied_then_upgraded_pins_the_spec_its_empty_table_says(
    tmp_path: Path,
) -> None:
    """tier.yaml pins a spec exactly when every table says it, a table of no rows counting as saying it: a tier of one source, filled, emptied and filled again under A, then run under B, ends with an empty table and tier.yaml both saying B after one run.

    What would drift silently: the pin withheld for a run that landed no row while the empty
    table took the new spec, root check red after two successful runs with no source to advance
    the pin.
    """

    only = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    tier = tier_at(tmp_path / "public", [only])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    assert continue_tier(options_of(tier, path, StandIn(prompts), work)).pinned
    write_rows(tier.path / "sources" / SOURCE / SESSIONS_FILE, SESSIONS_TABLE, [])
    emptied = continue_tier(options_of(tier, path, StandIn(prompts), work))
    changed, changed_path = changed_prompts(tmp_path)
    declared = tier.path / TIER_FILE

    upgraded = continue_tier(options_of(tier, changed_path, StandIn(changed), work))
    again = continue_tier(options_of(tier, changed_path, StandIn(changed), work))

    assert (emptied.pinned, upgraded.pinned, again.pinned) == (False, True, False)
    assert rows_at(tier) == {}
    assert fill.spec_under(table_of(tier, SOURCE)) == spec_of(changed)
    assert TierFile.model_validate(
        yaml.safe_load(declared.read_bytes())
    ).continuations == spec_of(changed)


def test_a_source_whose_one_session_is_held_on_every_run_never_gets_a_table(
    tmp_path: Path,
) -> None:
    """An absent table stays absent: a source whose one session the stages hold on every run, under the first prompts and through an upgrade, has no continuations table written, empty or otherwise, while the other source's table says each run's spec."""

    first = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    failing = session(
        [("user", "Fix the reader. [fail]"), ("assistant", "Fixed.")],
        "claude-opus-4-5",
        OTHER_SOURCE,
        "session-0002",
    )
    tier = tier_at(tmp_path / "public", [first, failing])
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    changed, changed_path = changed_prompts(tmp_path)

    filled = continue_tier(options_of(tier, path, StandIn(prompts), work))
    upgraded = continue_tier(options_of(tier, changed_path, StandIn(changed), work))

    for each in (filled, upgraded):
        assert by_source(each.outcomes, "held", "landed") == {
            OTHER_SOURCE: (1, 0),
            SOURCE: (0, 1),
        }
        assert each.pinned
    assert not table_of(tier, OTHER_SOURCE).exists()
    assert fill.spec_under(table_of(tier, SOURCE)) == spec_of(changed)


def test_two_rows_of_one_hash_under_two_source_ids_are_held_by_their_own_rows(
    tmp_path: Path,
) -> None:
    """Two rows whose messages are the same, so their hashes are one, under two source ids, both held at stage 1: the held lines name rows 1 and 2 of the sessions table, each row's number carried from the read beside it, never looked up by the hash."""

    first = session(
        [("user", "Fix the pager. [fail]"), ("assistant", "Fixed.")], "gpt-5"
    )
    second = session(
        [("user", "Fix the pager. [fail]"), ("assistant", "Fixed.")],
        "gpt-5",
        upstream="session-0002",
    )
    sessions = [first, second]
    tier = tier_at(tmp_path / "public", sessions)
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    filled = continue_tier(options_of(tier, path, stand_in, tmp_path / "work"))

    assert first.session_sha256 == second.session_sha256
    assert filled.outcomes[0].problems == [
        f"{SOURCE}/{table_row(sessions, first)}: stage 1, checkpoint 1: {FAILED}",
        f"{SOURCE}/{table_row(sessions, second)}: stage 1, checkpoint 1: {FAILED}",
    ]
    assert table_row(sessions, second) == f"{SESSIONS_FILE} row 2"


def test_the_command_prints_one_line_per_source_then_the_tier_file_and_the_problems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Through the parser, with the stand-in in the fill's place: one stdout line per source with its counts, tier.yaml's line last, one stderr line per problem with the count last, exit 1 on any.

    A held session is one problem by its id and a source with no sessions file another; a rerun
    keeps the landed row and asks the held session again.
    """

    landing = session(
        [("user", "Fix the pager."), ("assistant", "Fixed.")], "claude-opus-4-5"
    )
    failing = session(
        [("user", "Fix the reader. [fail]"), ("assistant", "Fixed.")],
        "gpt-5",
        upstream="session-0002",
    )
    sessions = [landing, failing]
    tier = tier_at(tmp_path / "public", sessions)
    (tier.path / "sources" / OTHER_SOURCE).mkdir()
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    def with_stand_in(options: ContinueOptions) -> fill.TierFill:
        return continue_tier(
            replace(options, calls=ContinueCalls(asker=stand_in.asker))
        )

    monkeypatch.setattr("thirdviewbench.data.build.cli.continue_tier", with_stand_in)
    line = [
        str(tier.path),
        "--compactors",
        "example:claude-compactor",
        f"other:gpt-compactor:{GPT_WINDOW}",
        "--prompts",
        str(path),
        "--work",
        str(tmp_path / "work"),
        *ENDPOINT_ARGV,
        *OTHER_ARGV,
    ]

    code, out, err = run(line, capsys)

    assert code == 1
    # A source with no sessions file is a source the run did not read, so the pin waits like it does for a refused table.
    unread = f"{OTHER_SOURCE}: 0 session(s), 0 kept, 0 landed, 0 held, 0 call(s)"
    problems = in_listing_order(
        {
            OTHER_SOURCE: f"{OTHER_SOURCE}: no sessions file",
            SOURCE: f"{SOURCE}/{table_row(sessions, failing)}: stage 1, checkpoint 1: {FAILED}",
        }
    )
    assert apart_from_counts(out) == [
        *in_listing_order(
            {
                OTHER_SOURCE: unread,
                SOURCE: f"{SOURCE}: 2 session(s), 0 kept, 1 landed, 1 held, 3 call(s)",
            }
        ),
        "tier.yaml: continuations unchanged",
    ]
    assert err == [*problems, f"2 problem(s) under {tier.path}"]

    code, out, err = run(line, capsys)
    assert code == 1
    assert apart_from_counts(out) == [
        *in_listing_order(
            {
                OTHER_SOURCE: unread,
                SOURCE: f"{SOURCE}: 2 session(s), 1 kept, 0 landed, 1 held, 1 call(s)",
            }
        ),
        "tier.yaml: continuations unchanged",
    ]
    assert err == [*problems, f"2 problem(s) under {tier.path}"]


def test_the_line_ends_with_the_retried_calls_by_kind_in_the_flags_order_and_the_fill_carries_the_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The per-source line ends with the retried calls and their split by kind in the flags' order, 429 before 5xx before connection, and the fill's outcome carries the same mapping in that order.

    The route refuses one request twice by a 429, one by a failed connection and one by a 503
    then a 429, answering each after. The figures are the route's script's: every request's calls are its refusals and its reply,
    the retried ones its refusals; a session's two requests are its two stages, asked one
    session at a time so the script meets them in order. Read off the calls alone, the retried
    ones and their kinds are nowhere, which held the owner's parallelism under a 429 share no
    line showed.
    """

    sessions = [
        session(
            [("user", f"Fix the {thing}."), ("assistant", "Fixed.")],
            upstream=f"session-000{number}",
        )
        for number, thing in enumerate(("pager", "reader", "cache"), 1)
    ]
    # Per request in the route's order, stage 1 then stage 2 of each session: the refusals before its reply.
    scripts = [["429", "429"], [], ["connection"], [], ["5xx", "429"], []]
    reply = chat_body("\n".join([*HEADINGS["claude-code"], "Summary: fine"]) + "\n")
    route = Route(
        [
            made
            for kinds in scripts
            for made in [*(REFUSALS[kind]() for kind in kinds), answered(200, reply)]
        ],
        tmp_path,
    )
    refused = [kind for kinds in scripts for kind in kinds]
    tier = tier_at(tmp_path / "public", sessions)
    _, prompts = prompts_at(tmp_path / "prompts.yaml")

    code, out, err, filled = routed_run(
        tier, prompts, tmp_path / "work", route, 5, monkeypatch, capsys
    )

    calls = len(refused) + len(scripts)
    by_kind = {kind: refused.count(kind) for kind in ("429", "5xx", "connection")}
    assert (code, err) == (0, [])
    assert apart_from_counts(out) == [
        (
            f"{SOURCE}: {len(sessions)} session(s), 0 kept, {len(sessions)} landed, "
            f"0 held, {calls} call(s), {len(refused)} retried (429 {by_kind['429']}, "
            f"5xx {by_kind['5xx']}, connection {by_kind['connection']})"
        ),
        "tier.yaml: continuations pinned",
    ]
    assert (filled.outcomes[0].calls, filled.outcomes[0].retried_by_kind) == (
        calls,
        by_kind,
    )
    assert list(filled.outcomes[0].retried_by_kind) == list(by_kind)
    assert (len(route.sent), set(rows_at(tier))) == (
        calls,
        {row.session_sha256 for row in sessions},
    )


def test_a_held_sessions_spent_retries_count_in_the_mapping_and_the_call_that_failed_it_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under one retry, a route answering 503 twice spends the request: the session is held by its last failure, the line counts the one retried call under 5xx and the spent call among the calls, and the held reason names the failure after both calls.

    Counted at every failed call, the spent call would read as a retry and the retried count
    would no longer be the calls less the requests.
    """

    row = session([("user", "Fix the pager."), ("assistant", "Fixed.")])
    # The route's answers to the one request, none a reply: every one a call, all but the last a retried one.
    refusals = ["5xx", "5xx"]
    retried = refusals[:-1]
    route = Route([REFUSALS[kind]() for kind in refusals], tmp_path)
    tier = tier_at(tmp_path / "public", [row])
    _, prompts = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"

    code, out, err, filled = routed_run(
        tier, prompts, work, route, len(retried), monkeypatch, capsys
    )

    reason = (
        "stage 1, checkpoint 1: the route failed the request after "
        f"{len(refusals)} call(s): status 503"
    )
    assert apart_from_counts(out) == [
        (
            f"{SOURCE}: 1 session(s), 0 kept, 0 landed, 1 held, {len(refusals)} call(s), "
            f"{len(retried)} retried (5xx {retried.count('5xx')})"
        ),
        "tier.yaml: continuations pinned",
    ]
    assert (code, err) == (
        1,
        [
            f"{SOURCE}/{table_row([row], row)}: {reason}",
            f"1 problem(s) under {tier.path}",
        ],
    )
    held = held_at(work, tier, row)
    assert held is not None
    assert (held.reason, filled.outcomes[0].retried_by_kind) == (
        reason,
        {"5xx": retried.count("5xx")},
    )


@pytest.mark.parametrize(
    ("argv", "ending"),
    [
        (
            ["--compactors", "example:m:0"],
            "argument --compactors: a window is one token or more",
        ),
        (
            ["--compactors", "example:m", "--prompts", "{bad}"],
            f"argument --prompts: bad.yaml: styles {place_among(STYLES, 'codex')}, prompt: carries a field a format fill would take",
        ),
        (
            ["--compactors", "example:m", "--prompts", "{missing}"],
            "argument --prompts: missing.yaml: No such file or directory",
        ),
        (
            ["--compactors", "other:m"],
            "--compactors names the endpoint group other, which no --endpoint opened",
        ),
        (
            ["--compactors", "example::4"],
            "argument --compactors: has no model id after its group's name: no whitespace or control character",
        ),
        (
            [
                "--compactors",
                "example:m",
                "--reviewers",
                "example:r",
                "--reviewers",
                "example:s",
            ],
            "--reviewers is given twice: name every model once after one --reviewers",
        ),
    ],
    ids=[
        "a window under one",
        "a malformed prompts file",
        "a missing prompts file",
        "a compactor on no group",
        "an empty model id before the window",
        "reviewers twice",
    ],
)
def test_the_command_line_refuses_a_bad_compactor_or_prompts_file_by_the_flag_and_kind(
    argv: list[str], ending: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A window under one, a malformed or missing prompts file, a compactor on a group no --endpoint opened and a second --reviewers are each the flag's usage error, exit 2, with no text of the file on stderr."""

    tier = tier_at(
        tmp_path / "public", [session([("user", "Fix it."), ("assistant", "Fixed.")])]
    )
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        prompts_text().replace(ASKS["codex"], f"{ASKS['codex']} {{planted_name}}"),
        encoding="utf-8",
    )
    good = tmp_path / "good.yaml"
    good.write_text(prompts_text(), encoding="utf-8")
    filled = [
        str(bad)
        if word == "{bad}"
        else str(tmp_path / "missing.yaml")
        if word == "{missing}"
        else word
        for word in argv
    ]
    if "--prompts" not in filled:
        filled.extend(["--prompts", str(good)])

    code, out, err = run([str(tier.path), *filled, *ENDPOINT_ARGV], capsys)

    assert (code, out) == (2, [])
    assert err[-1].endswith(f"error: {ending}")
    assert "planted_name" not in "\n".join(err)


def test_the_default_work_folder_is_said_by_its_name_under_the_checkout() -> None:
    """A run that names no --work writes under work/continue of the main checkout, and a line says that name, never the machine's path."""

    from thirdviewbench.data.build.cli import WORK_UNDER_MAIN, default_work

    work = default_work()

    assert work.given == WORK_UNDER_MAIN == "work/continue"
    assert work.path.is_absolute()
    assert work.path.name == "continue" and work.path.parent.name == "work"


def test_a_compactor_is_read_as_name_model_and_an_optional_window() -> None:
    """NAME:model reads with no window, NAME:model:N with N as the window, and an id whose last colon segment is no run of ASCII digits, a digit of another script among them, keeps the segment as the id's own."""

    from thirdviewbench.data.build.cli import compactor

    assert compactor("example:claude-x") == Compactor("example", "claude-x", None)
    assert compactor("example:claude-x:200000") == Compactor(
        "example", "claude-x", 200000
    )
    cap = window_cap("grok-4.7")
    assert cap is not None
    assert compactor(f"example:grok-4.7:{cap * 4}") == Compactor(
        "example", "grok-4.7", cap
    )
    assert compactor("example:org/model:tag") == Compactor(
        "example", "org/model:tag", None
    )
    assert compactor("example:org/model:tag:5") == Compactor(
        "example", "org/model:tag", 5
    )
    assert compactor("example:model:\u0662") == Compactor(
        "example", "model:\u0662", None
    )


def test_the_tier_needs_tier_yaml(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without tier.yaml the command ends on its place and kind, exit 1, naming the tier as given and never its path."""

    tier = tier_at(
        tmp_path / "public", [session([("user", "Fix it."), ("assistant", "Fixed.")])]
    )
    good = tmp_path / "good.yaml"
    good.write_text(prompts_text(), encoding="utf-8")
    line = [
        str(tier.path),
        "--compactors",
        "example:claude-x",
        "--prompts",
        str(good),
        "--work",
        str(tmp_path / "work"),
        *ENDPOINT_ARGV,
    ]

    (tier.path / TIER_FILE).unlink()
    code, _, err = run(line, capsys)
    assert code == 1
    assert err[0].startswith("root continue: tier.yaml: ")
    assert str(tmp_path) not in err[0]


def test_the_real_ask_posts_the_messages_and_reads_the_reply_or_its_lack(
    tmp_path: Path,
) -> None:
    """Through the SDK client over a transport of canned answers: the body carries the messages as given, and each answer is read into the fill's own form.

    A 200 with a text is the answer after one call, a 503 under no retry is no answer by its
    status, and an empty content is no answer by the fixed words.
    """

    messages = [
        ChatCompletionUserMessageParam(role="user", content="Fix the pager."),
        ChatCompletionUserMessageParam(role="user", content=prompt_of("codex")),
    ]

    answers = [
        answered(200, chat_body("## Objective\nfine\n")),
        answered(503),
        answered(200, chat_body("")),
    ]
    route = Route(answers, tmp_path)
    client = client_of(ENDPOINT, {KEY_VARIABLE: TOKEN}, http_client=route.client())
    posting = Posting(
        "stand-in-model",
        ENDPOINT,
        RETRY.__class__(retries=0, uniform=RETRY.uniform),
        StillClock().clock(),
        threading.Event(),
    )

    async def three() -> list[object]:
        return [
            await asked(client, posting, messages, credentials=frozenset())
            for _ in range(3)
        ]

    first, second, third = asyncio.run(three())

    assert first == fill.Answer("## Objective\nfine\n", 1, {}, input_tokens=3)
    assert second == fill.NoAnswer(
        "the route failed the request after 1 call(s): status 503", 1, {}
    )
    # The empty reply is answered and counted: a post of the report, no checkpoint.
    assert third == fill.NoAnswer(
        f"{NO_TEXT} (stop stop; blocks: none)", 1, {}, input_tokens=3, answered=True
    )
    assert body_of(route.sent[0])["messages"] == [dict(m) for m in messages]
    assert body_of(route.sent[0])["model"] == "stand-in-model"


def test_a_request_carries_the_messages_with_words_or_a_tool_call_on_either_route(
    tmp_path: Path,
) -> None:
    """A message with no words that neither makes nor answers a tool call leaves neither route's body, and the rest go in their order.

    Left out: a system, user or assistant message whose content is the empty string, whitespace
    alone or absent. Kept whatever their content: an assistant message with tool calls and a
    tool message, which the Responses route translates as it did, the assistant's text an item of
    its own before its function_call and the tool message a function_call_output. The rule sits
    on Request, so the classify's, the draft's, the fill's and the replay's bodies are made
    alike; the empty string is the shape the field tier's provider refused.
    """

    call = ChatCompletionMessageFunctionToolCallParam(
        id="call_1", type="function", function={"name": "make", "arguments": "{}"}
    )
    wordless: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=""),
        ChatCompletionUserMessageParam(role="user", content=" \n\t"),
        ChatCompletionAssistantMessageParam(role="assistant", content=""),
        ChatCompletionAssistantMessageParam(role="assistant"),
    ]
    asked_for = ChatCompletionUserMessageParam(role="user", content="Fix the pager.")
    made = ChatCompletionAssistantMessageParam(
        role="assistant", content="", tool_calls=[call]
    )
    answered_call = ChatCompletionToolMessageParam(
        role="tool", content="", tool_call_id="call_1"
    )
    closing = ChatCompletionUserMessageParam(role="user", content="ok")
    on_chat: list[ChatCompletionMessageParam] = [
        *wordless[:2],
        asked_for,
        wordless[2],
        made,
        answered_call,
        wordless[3],
        closing,
    ]
    on_responses: list[ChatCompletionMessageParam] = [
        *wordless[:2],
        asked_for,
        wordless[2],
        made,
        answered_call,
        wordless[3],
        closing,
    ]
    chat_route = Route([answered(200, chat_body("fine"))], tmp_path)
    document = responses_document("fine", "stand-in-model", 3, 2)
    responses_route = Route(
        [answered(200, json.dumps(document).encode("utf-8"))], tmp_path
    )

    async def on_both() -> None:
        for endpoint, route, messages in (
            (ENDPOINT, chat_route, on_chat),
            (RESPONSES_ENDPOINT, responses_route, on_responses),
        ):
            client = client_of(
                endpoint, {KEY_VARIABLE: TOKEN}, http_client=route.client()
            )
            posting = Posting(
                "stand-in-model",
                endpoint,
                Retry(retries=0, uniform=TOP),
                StillClock().clock(),
                threading.Event(),
            )
            try:
                await chat.posted(
                    chat.Request("stand-in-model", messages),
                    client,
                    posting,
                    credentials=frozenset(),
                )
            finally:
                await client.close()

    asyncio.run(on_both())

    assert body_of(chat_route.sent[0])["messages"] == [
        dict(message) for message in (asked_for, made, answered_call, closing)
    ]
    assert body_of(responses_route.sent[0])["input"] == [
        {"role": "user", "content": "Fix the pager."},
        {"role": "assistant", "content": ""},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "make",
            "arguments": "{}",
        },
        {"type": "function_call_output", "call_id": "call_1", "output": ""},
        {"role": "user", "content": "ok"},
    ]


def test_a_status_the_retries_leave_alone_carries_the_routes_first_line_scrubbed_and_cut(
    tmp_path: Path,
) -> None:
    """A refused status's words end with the first line of the route's error message and never its second, and a first line carrying a needle of the file is said by the needle's kind and id, the same line without the file standing whole.

    A plain-text body's first line stands; no body leaves the words as they were; a control
    sequence, a colour code, a device control string or an OSC string under an 8-bit ST, becomes
    one space whole, so two words it stood between stay apart, and other control characters
    become spaces; a long line is cut at a word under the width, a token with no word break
    through the token, never to the cut mark alone, and a message that is the mark itself stands.

    What would drift silently: a held record naming the status alone cannot tell a size limit
    from a content rejection or a malformed part, which a data run met over 131 records.
    """

    needles = read_needles(needle_file(tmp_path), STORE_KINDS)
    sentence = "The prompt is too long for this route."
    named = f"{PLANTED_NAME} is no model of this route."
    long = "The request is larger than the route takes in one call. " * 6
    token = "0" * 300
    route = Route(
        [
            declined(400, f"{sentence}\n{PLANTED_NAME} wrote it."),
            declined(422, named),
            httpx2.Response(400, content=b""),
            httpx2.Response(
                400,
                content=b"Bad Request\nwith a second line",
                headers={"content-type": "text/plain"},
            ),
            declined(413, long),
            declined(400, "\x00The part\tis malformed\x1b[0m."),
            declined(413, token),
            declined(400, chat.CUT),
            declined(400, f"\x1bP1$q\x1b\\{sentence}"),
            declined(400, f"\x9d0;title\x9c{sentence}"),
            declined(400, "user\x1b[31mfound\x1b[0mhere"),
        ],
        tmp_path,
    )

    answers = asked_over(route, 11, needles=needles)
    scrubbed, needled, bare, plain, cut, controlled, headed, dots = answers[:8]
    device_control, eight_bit, apart = answers[8:]
    (unscrubbed,) = asked_over(Route([declined(422, named)], tmp_path))

    assert scrubbed == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 400: {sentence}", 1, {}
    )
    assert needled == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 422: {NEEDLE_SAID}", 1, {}
    )
    assert unscrubbed == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 422: {named}", 1, {}
    )
    assert bare == fill.NoAnswer(f"{FAILED_AFTER_ONE}: status 400", 1, {})
    assert plain == fill.NoAnswer(f"{FAILED_AFTER_ONE}: status 400: Bad Request", 1, {})
    assert controlled == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 400: The part is malformed .", 1, {}
    )
    assert dots == fill.NoAnswer(f"{FAILED_AFTER_ONE}: status 400: {chat.CUT}", 1, {})
    assert device_control == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 400: {sentence}", 1, {}
    )
    assert eight_bit == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 400: {sentence}", 1, {}
    )
    assert apart == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 400: user found here", 1, {}
    )
    assert isinstance(cut, fill.NoAnswer)
    opening = f"{FAILED_AFTER_ONE}: status 413: "
    assert cut.words.startswith(f"{opening}The request is larger than the route")
    assert cut.words.endswith("...")
    assert len(cut.words) - len(opening) <= chat.SAID_WIDTH < len(long)
    assert (
        headed.words == f"{opening}{token[: chat.SAID_WIDTH - len(chat.CUT)]}{chat.CUT}"
    )
    assert PLANTED_NAME not in scrubbed.words + needled.words
    assert "wrote it" not in scrubbed.words


def test_a_reply_with_no_text_says_its_stop_word_and_the_block_kinds_it_held(
    tmp_path: Path,
) -> None:
    """A reply without text is no answer, said with the route's stop word and what the reply held in the text's place: the tool calls counted, a refusal named and never quoted, or none; a Responses API reply the same through its status.

    What would drift silently: a no-text record could not tell tool use alone from a
    refusal or an empty text under the token cap, which a data run met over 148 records.
    """

    calls = [
        {
            "id": f"call_{number}",
            "type": "function",
            "function": {"name": "read_file", "arguments": "{}"},
        }
        for number in range(3)
    ]
    route = Route(
        [
            chat_answer({"content": None, "tool_calls": calls}, "tool_calls"),
            chat_answer({"content": ""}, "length"),
            chat_answer(
                {"content": None, "refusal": "I cannot help with that request."}
            ),
            chat_answer({"content": ""}, None),
        ],
        tmp_path,
    )
    document = responses_document("", "stand-in-model", 3, 2)
    call_item = {
        "type": "function_call",
        "id": "fc_example",
        "call_id": "call_0",
        "name": "read_file",
        "arguments": "{}",
        "status": "completed",
    }
    output = document["output"]
    assert isinstance(output, list)
    with_call = json.dumps({**document, "output": [*output, call_item]})
    responses = Route([answered(200, with_call.encode("utf-8"))], tmp_path)

    tools, capped, refused, unnamed = asked_over(route, 4)
    (function_call,) = asked_over(responses, endpoint=RESPONSES_ENDPOINT)

    # Each is a reply the provider returned and counted, so each is an answered post with its prompt count, the checkpoint alone withheld.
    assert tools == fill.NoAnswer(
        f"{NO_TEXT} (stop tool_calls; blocks: tool calls 3)",
        1,
        {},
        input_tokens=3,
        answered=True,
    )
    assert capped == fill.NoAnswer(
        f"{NO_TEXT} (stop length; blocks: none)", 1, {}, input_tokens=3, answered=True
    )
    assert refused == fill.NoAnswer(
        f"{NO_TEXT} (stop stop; blocks: refusal)", 1, {}, input_tokens=3, answered=True
    )
    assert unnamed == fill.NoAnswer(
        f"{NO_TEXT} (no stop word; blocks: none)", 1, {}, input_tokens=3, answered=True
    )
    assert function_call == fill.NoAnswer(
        f"{NO_TEXT} (stop completed; blocks: tool calls 1)",
        1,
        {},
        input_tokens=3,
        answered=True,
    )


def test_a_held_record_and_the_problem_line_carry_the_routes_first_line(
    tmp_path: Path,
) -> None:
    """Through an asker in the fill's own form over the SDK client, eleven sessions continued one at a time: each held record carries what the route said, and the problem lines the command prints are the records' words.

    The first's stage 1 is refused with a two-line message and its record carries the first
    line and never the second; the second's message carries the planted name and its record
    says the needle by kind and id. The third's carries the planted email inside a colour code,
    whose letters would stand before the address were the code's escape byte alone removed; the
    fourth's and the fifth's spell the planted name with two spaces and with a tab between its
    words, which a whitespace collapse after the check would make the name again; the sixth's
    and the seventh's combine the two, the irregularly spaced name inside a colour code; the
    eighth's to the tenth's put a word against the colour code on either side of the email or
    the name, which a code removed to nothing would glue onto the value's edge; the eleventh's
    is the two-spaced name between such words. Each is said by kind and id.

    What would drift silently: a reason the record writer or the problem line re-worded would
    leave the record and the terminal disagreeing about one session; a needle check on a
    rendering other than the one canonical text, or a canonical text that lost a boundary the
    raw line had, let the email and the name through, found at rounds 1 to 3.
    """

    first = session([("user", "Fix the pager."), ("assistant", "Fixed.")])
    second = session(
        [("user", "Fix the reader."), ("assistant", "Fixed.")], upstream="session-0002"
    )
    third = session(
        [("user", "Fix the cache."), ("assistant", "Fixed.")], upstream="session-0003"
    )
    fourth = session(
        [("user", "Fix the index."), ("assistant", "Fixed.")], upstream="session-0004"
    )
    fifth = session(
        [("user", "Fix the linter."), ("assistant", "Fixed.")], upstream="session-0005"
    )
    sixth = session(
        [("user", "Fix the build."), ("assistant", "Fixed.")], upstream="session-0006"
    )
    seventh = session(
        [("user", "Fix the docs."), ("assistant", "Fixed.")], upstream="session-0007"
    )
    eighth = session(
        [("user", "Fix the tests."), ("assistant", "Fixed.")], upstream="session-0008"
    )
    ninth = session(
        [("user", "Fix the types."), ("assistant", "Fixed.")], upstream="session-0009"
    )
    tenth = session(
        [("user", "Fix the parser."), ("assistant", "Fixed.")], upstream="session-0010"
    )
    eleventh = session(
        [("user", "Fix the writer."), ("assistant", "Fixed.")], upstream="session-0011"
    )
    sessions = [
        first,
        second,
        third,
        fourth,
        fifth,
        sixth,
        seventh,
        eighth,
        ninth,
        tenth,
        eleventh,
    ]
    tier = tier_at(tmp_path / "public", sessions)
    _, path = prompts_at(tmp_path / "prompts.yaml")
    sentence = "The prompt is too long for this route."
    spaced = PLANTED_NAME.replace(" ", "  ")
    tabbed = PLANTED_NAME.replace(" ", "\t")
    route = Route(
        [
            declined(400, f"{sentence}\n{PLANTED_NAME} wrote it."),
            declined(422, f"{PLANTED_NAME} is no model of this route."),
            declined(400, f"\x1b[31m{PLANTED_EMAIL}\x1b[0m may not post here."),
            declined(400, f"{spaced} is no model of this route."),
            declined(400, f"{tabbed} is no model of this route."),
            declined(400, f"Account \x1b[1m{spaced}\x1b[0m denied."),
            declined(400, f"Account \x1b[1m{tabbed}\x1b[0m denied."),
            declined(400, f"user\x1b[31m{PLANTED_EMAIL}\x1b[0m denied"),
            declined(400, f"\x1b[31m{PLANTED_EMAIL}\x1b[0mrejected"),
            declined(400, f"Account\x1b[1m{PLANTED_NAME}\x1b[0m denied"),
            declined(400, f"user\x1b[1m{spaced}\x1b[0m denied"),
        ],
        tmp_path,
    )
    work = tmp_path / "work"
    options = ContinueOptions(
        root=tier,
        compactors=[CLAUDE],
        reviewers=[GroupedModel(CLAUDE.endpoint, CLAUDE.id)],
        endpoints=ENDPOINTS,
        prompts=read_set(path, ContinuePrompts),
        work=GivenFolder(Given(str(work)), work),
        parallel=1,
        calls=ContinueCalls(asker=routed_asker(route)),
        needles=read_needles(needle_file(tmp_path), STORE_KINDS),
        credentials=frozenset(),
    )

    filled = continue_tier(options)

    held = [held_at(work, tier, row) for row in sessions]
    reasons = [record.reason for record in held if record is not None]
    opening = f"stage 1, checkpoint 1: {FAILED_AFTER_ONE}"
    assert reasons == [
        f"{opening}: status 400: {sentence}",
        f"{opening}: status 422: {NEEDLE_SAID}",
        f"{opening}: status 400: {EMAIL_SAID}",
        f"{opening}: status 400: {NEEDLE_SAID}",
        f"{opening}: status 400: {NEEDLE_SAID}",
        f"{opening}: status 400: {NEEDLE_SAID}",
        f"{opening}: status 400: {NEEDLE_SAID}",
        f"{opening}: status 400: {EMAIL_SAID}",
        f"{opening}: status 400: {EMAIL_SAID}",
        f"{opening}: status 400: {NEEDLE_SAID}",
        f"{opening}: status 400: {NEEDLE_SAID}",
    ]
    assert [(record.rejected, record.checkpoints) for record in held if record] == [
        (None, [])
    ] * 11
    assert filled.outcomes[0].problems == [
        f"{SOURCE}/{table_row(sessions, row)}: {reason}"
        for row, reason in zip(sessions, reasons, strict=True)
    ]
    records = "".join(
        record.read_text(encoding="utf-8")
        for record in sorted((work / tier.path.name).rglob("*.json"))
    )
    printed = "\n".join(filled.outcomes[0].problems)
    assert records.count("session_sha256") == 11
    for value in (PLANTED_NAME, PLANTED_EMAIL, spaced, tabbed, "wrote it"):
        assert value not in records
        assert value not in printed
    assert (filled.outcomes[0].held, filled.pinned) == (11, True)


def test_the_fills_stop_handler_sets_the_stop_before_the_conventions_raise() -> None:
    """The handler the fill puts on the stop signals sets the stop first, so a retry's wait slept on a thread wakes at once, then raises the convention's StoppedError with the signal's number, not drained."""

    import signal

    from thirdviewbench.stopping import StoppedError

    stop = threading.Event()

    with pytest.raises(StoppedError) as stopped:
        fill.stopping(stop)(signal.SIGINT, None)

    assert (stop.is_set(), stopped.value.signum, stopped.value.drained) == (
        True,
        signal.SIGINT,
        False,
    )


def test_a_table_the_reader_refuses_is_one_problem_and_the_source_is_left_alone(
    tmp_path: Path,
) -> None:
    """A continuations file that is no Parquet file is one problem naming the source and the file's role, no call is made, and the file stays as it was."""

    row = session([("user", "Fix it."), ("assistant", "Fixed.")])
    tier = tier_at(tmp_path / "public", [row])
    damaged = tier.path / "sources" / SOURCE / CONTINUATIONS_FILE
    damaged.write_bytes(b"not parquet")
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    stand_in = StandIn(prompts)

    filled = continue_tier(options_of(tier, path, stand_in, tmp_path / "work"))

    assert filled.outcomes[0].problems == [
        f"{SOURCE}/{CONTINUATIONS_FILE}: not a Parquet file the reader takes"
    ]
    assert (stand_in.requests, damaged.read_bytes()) == ([], b"not parquet")

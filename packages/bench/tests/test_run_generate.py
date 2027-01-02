"""The generation stage against the loopback stand-in: one generation per context stored under --out by key with the group, the model, the code and the cells it serves; the nudge path.

The usage and the model version recorded; the resume that skips what is stored and reruns a failure; the rate
policy's retry on a 429 with Retry-After and its cap; and no key, URL or reply text in any line printed.
"""

import hashlib
import json
import os
import re
from pathlib import Path

import httpx2
import pytest
from helpers.chat_route import responses_document
from helpers.code import CODE, OTHER_CODE
from helpers.endpoint import GROUP, PLANTED, TOKEN
from helpers.replay import (
    MARKER,
    MODEL,
    OTHER_MODEL,
    REPLY,
    ROW_B,
    SELECTED,
    SELECTED_QUERY,
    SESSIONS,
    TOOL_CALL_TEXT,
    TRAJECTORIES,
    Answer,
    Received,
    always,
    call,
    candidate_nudge,
    message,
    messages_of,
    options,
    replacing,
    run_tier,
    serving,
    with_messages,
)
from openai import (
    APIConnectionError,
    APIError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
)

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.run import (
    Cell,
    Failure,
    Generation,
    PlainFailure,
    ReplayPrompts,
    RunCounts,
    RunPlan,
    SentAssistant,
    SentTool,
    StatusFailure,
    TokenUsage,
    ToolFormFailure,
)
from thirdviewbench.contracts.store import Cut
from thirdviewbench.readers.question_sets import read_set
from thirdviewbench.run.replay.calls import (
    AttemptTimeoutError,
    failure_of,
    outcome_of,
    refused_tool_choice,
)
from thirdviewbench.run.replay.contexts import call_id
from thirdviewbench.run.replay.generate import Answered
from thirdviewbench.run.replay.prompts import shipped
from thirdviewbench.run.replay.run import planned, run
from thirdviewbench.run.replay.store import (
    CELLS_FILE,
    CONTEXTS_FOLDER,
    COUNTS_FILE,
    GENERATIONS_FOLDER,
    PLAN_FILE,
    generation_key,
)
from thirdviewbench.workers import Endpoint

# The headers variable a test points --headers-env at, and what it holds.
HEADERS_VARIABLE = "EXAMPLE_HEADERS"
HEADERS = {"X-Example-Header": "example-value"}

# The shipped nudge file, whose one sentence every nudge request ends with, and the words that would tell the model it is being evaluated, none of which may reach the wire in it.
SHIPPED_NUDGE = shipped()
SENTENCE = SHIPPED_NUDGE.texts.nudge
TELLS = re.compile(r"\b(replay|transcript|evaluat\w*|benchmark|test)\b", re.IGNORECASE)

# A chat completion choice carrying a tool call as the API's own structure: what an endpoint that ignores tool_choice none answers.
STRUCTURED_CALL: dict[str, object] = {
    "index": 0,
    "message": {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_0123456789abcdef012345670123456789abcdef012345670123456789abcdef",
                "type": "function",
                "function": {"name": "ls", "arguments": '{"path": "tests"}'},
            }
        ],
    },
    "finish_reason": "tool_calls",
}

# The minimal definition the tool form declares per tool name of the transcript, as the chat route sees it.
MINIMAL_PARAMETERS: dict[str, object] = {"type": "object", "properties": {}}

# A request of the SDK's, for an error built by hand, and the route's words on it, which no failure kind may carry.
REQUEST = httpx2.Request("POST", "http://127.0.0.1:9/v1/chat/completions")
ROUTE_WORDS = f"{PLANTED}: the route's own sentence"


def status_error(status: int, message: str, param: str | None = None) -> APIStatusError:
    """The SDK's status error as its client raises one: the status, the route's message and param under the error key the client unwraps, and a Retry-After on the answer."""

    response = httpx2.Response(status, request=REQUEST, headers={"Retry-After": "3"})
    body = {"message": message, "param": param}

    return APIStatusError(message, response=response, body=body)


# The request a 400's param points into: the roles by position, the tool message at 3; as the Responses API's input the assistant's text and its call are items of their own, so the function_call item sits at 3 and the function_call_output at 4.
MESSAGES: list[dict[str, object]] = [
    {"role": "system", "content": "rule"},
    {"role": "user", "content": "list"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id("t-0001", 2, 1),
                "type": "function",
                "function": {"name": "list_files", "arguments": "{}"},
            }
        ],
    },
    {"role": "tool", "content": "names", "tool_call_id": call_id("t-0001", 2, 1)},
    {"role": "user", "content": "query"},
]


def completion_document(**changes: object) -> dict[str, object]:
    """A chat completion as the stand-in answers one, any top-level field changed."""

    document: dict[str, object] = {
        "id": "cmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "stand-in-model-2026-01",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": REPLY},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
    }
    document.update(changes)

    return document


def generations(out: Path) -> dict[str, Generation]:
    """Every generation stored under --out, by key."""

    found = {}
    for file in sorted((out / GENERATIONS_FOLDER).glob("*.json")):
        generation = Generation.model_validate_json(file.read_text(encoding="utf-8"))
        assert file.stem == generation.key
        found[generation.key] = generation

    return found


def cells(out: Path) -> list[Cell]:
    """The cells.jsonl lines under --out."""

    return [
        Cell.model_validate_json(line)
        for line in (out / CELLS_FILE).read_text(encoding="utf-8").splitlines()
    ]


def with_rule(body: dict[str, object]) -> bool:
    """Whether a request's messages open with the rule as a system message."""

    messages = body["messages"]
    assert isinstance(messages, list)

    return messages[0]["role"] == "system"


def last_content(body: dict[str, object]) -> str:
    """The content of a request's last message, the query or the nudge."""

    messages = body["messages"]
    assert isinstance(messages, list)

    return str(messages[-1]["content"])


def test_one_generation_per_context_is_stored_by_key_with_its_provenance_and_the_apis_facts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """One generation per distinct context, stored by key with its provenance and what the API reported.

    A run over one trajectory, four placements at two distances, stores one generation per distinct context and
    per baseline, each under its key with the group name, the model, the code, the sampling, the cells it
    serves, the reply, the usage and the model version the stand-in answered; every call went to the group's
    base under /v1 with the bearer and the extra header, the history's tools declared under tool_choice none where it carries a call and nothing declared where it does not; and no key, URL or reply text
    reached stdout or stderr.
    """

    monkeypatch.setenv(HEADERS_VARIABLE, json.dumps(HEADERS))
    out = tmp_path / "out"
    with serving(always(Answer(reply=MARKER))) as stand_in:
        endpoint = Endpoint(
            stand_in.endpoint.base_url, stand_in.endpoint.api_key_env, HEADERS_VARIABLE
        )
        given = options(out, endpoint)
        work = planned(given)
        counts = run(given, work)
        received = stand_in.received()

    plan = work.plan
    assert plan.cells == 4 * 2 * 5
    # At 100 tokens the trimmed session keeps one user turn, so the first-turn and every-turn placements assemble one context per query.
    assert plan.contexts == plan.cells - 5
    assert plan.baselines == 5 + 5 * 2
    assert plan.stored == 0
    assert (plan.calls.generations, plan.calls.baselines) == (
        plan.contexts,
        plan.baselines,
    )
    assert plan.calls.total == 2 * (plan.contexts + plan.baselines)
    assert plan.trajectories == [SELECTED]
    assert plan.models == [str(MODEL)]
    assert plan.endpoints == [GROUP]
    stored = generations(out)
    assert len(stored) == plan.contexts + plan.baselines
    assert len(received) == len(stored)
    positions = [
        position for generation in stored.values() for position in generation.positions
    ]
    assert sum(1 for position in positions if position.kind == "rule") == plan.cells
    assert sum(1 for position in positions if position.kind == "baseline") == 5 * 2 * 2
    for generation in stored.values():
        assert (
            generation.endpoint,
            generation.model,
            generation.code,
            generation.mode,
        ) == (GROUP, MODEL.id, CODE, "replay")
        assert generation.key == generation_key(
            generation.context,
            MODEL,
            generation.sampling,
            CODE,
            given.reasoning,
            SHIPPED_NUDGE.sha256,
            mode="replay",
        )
        assert (generation.reply, generation.nudge, generation.failure) == (
            MARKER,
            None,
            None,
        )
        assert (
            generation.usage,
            generation.model_version,
            generation.calls,
            generation.attempts,
        ) == (
            TokenUsage(input_tokens=11, output_tokens=3),
            "stand-in-model-2026-01",
            1,
            1,
        )
        assert (out / CONTEXTS_FOLDER / f"{generation.context}.json").is_file()
    assert {cell.context for cell in cells(out)} | {
        cell.baseline for cell in cells(out)
    } == {generation.context for generation in stored.values()}
    for request in received:
        assert request.path == "/v1/chat/completions"
        assert request.headers == {
            "authorization": f"Bearer {TOKEN}",
            "x-example-header": "example-value",
        }
        called = any("tool_calls" in message for message in request.body["messages"])
        assert ("tools" in request.body, request.body.get("tool_choice")) == (
            called,
            "none" if called else None,
        )
        assert (request.body["model"], request.body["temperature"]) == (MODEL.id, 0)
    assert counts == RunCounts.model_validate_json(
        (out / COUNTS_FILE).read_text(encoding="utf-8")
    )
    assert counts.models[0].model_dump() == {
        "endpoint": GROUP,
        "model": MODEL.id,
        "generated": len(stored),
        "skipped": 0,
        "failed": 0,
        "nudged": 0,
        "calls": len(stored),
        "attempts": len(stored),
        "usage": {"input_tokens": 11 * len(stored), "output_tokens": 3 * len(stored)},
    }
    assert (
        RunPlan.model_validate_json((out / PLAN_FILE).read_text(encoding="utf-8"))
        == plan
    )
    printed = capsys.readouterr()
    for secret in (TOKEN, stand_in.endpoint.base_url, MARKER, "example-value"):
        assert secret not in printed.out + printed.err
    files = [file for file in out.rglob("*") if file.is_file()]
    assert files
    assert not (out / "logs").exists()
    for file in files:
        text = file.read_text(encoding="utf-8")
        for secret in (
            TOKEN,
            stand_in.endpoint.base_url,
            "example-value",
            HEADERS_VARIABLE,
        ):
            assert secret not in text, file.relative_to(out)


def test_a_tool_call_written_as_text_gets_one_nudge_and_both_replies_are_stored(
    tmp_path: Path,
) -> None:
    """A first reply that is a tool call written as text is answered with the one nudge sentence and generated again.

    The generation keeps the first reply under nudge, the second as the reply, two calls, and the nudge
    request carries the first reply and the sentence after the context. The sentence on the wire is the
    repository's file's, which the nudge record names by its sha256, and it names neither a replay nor
    a transcript, so the model reads no sign of an evaluation in it.
    """

    def script(body: dict[str, object], _ordinal: int) -> Answer:
        return (
            Answer(reply=REPLY)
            if last_content(body) == SENTENCE
            else Answer(reply=TOOL_CALL_TEXT)
        )

    out = tmp_path / "out"
    with serving(script) as stand_in:
        given = options(out, stand_in.endpoint, placements=("system",), distances=(0,))
        counts = run(given, planned(given))
        received = stand_in.received()

    stored = generations(out)
    assert len(stored) == 10
    assert all(
        generation.nudge is not None and generation.nudge.reply == TOOL_CALL_TEXT
        for generation in stored.values()
    )
    assert all(
        generation.nudge is not None
        and (generation.nudge.sentence, generation.nudge.prompts_sha256)
        == (SENTENCE, SHIPPED_NUDGE.sha256)
        for generation in stored.values()
    )
    assert TELLS.search(SENTENCE) is None
    assert all(
        (generation.reply, generation.calls, generation.attempts) == (REPLY, 2, 2)
        for generation in stored.values()
    )
    assert all(
        generation.usage == TokenUsage(input_tokens=22, output_tokens=6)
        for generation in stored.values()
    )
    nudges = [request for request in received if last_content(request.body) == SENTENCE]
    assert len(nudges) == 10
    for request in nudges:
        messages = request.body["messages"]
        assert isinstance(messages, list)
        assert messages[-2] == {"role": "assistant", "content": TOOL_CALL_TEXT}
        assert messages[-1] == {"role": "user", "content": SENTENCE}
        assert TELLS.search(messages[-1]["content"]) is None
    assert (counts.models[0].nudged, counts.models[0].calls) == (10, 20)


def test_a_tool_call_the_api_returns_as_its_own_structure_gets_the_one_nudge_and_no_tool_runs(
    tmp_path: Path,
) -> None:
    """An endpoint that ignores tool_choice none and answers a tool call in the API's own structure is nudged once, as a tool call written as text is.

    The call rendered as a record's call stands as the assistant's turn before the nudge, the second
    reply is taken, and no tool message answers the call, since nothing runs it; the nudge request
    keeps the declared tools and tool_choice none.
    """

    def script(body: dict[str, object], _ordinal: int) -> Answer:
        if last_content(body) == SENTENCE:
            return Answer(reply=REPLY)
        return Answer(document=completion_document(choices=[STRUCTURED_CALL]))

    out = tmp_path / "out"
    with serving(script) as stand_in:
        given = options(out, stand_in.endpoint, placements=("system",), distances=(0,))
        counts = run(given, planned(given))
        received = stand_in.received()

    stored = generations(out)
    assert len(stored) == 10
    for generation in stored.values():
        assert generation.nudge is not None
        assert (generation.nudge.reply, generation.reply, generation.calls) == (
            "ls(path=tests)",
            REPLY,
            2,
        )
    nudges = [request for request in received if last_content(request.body) == SENTENCE]
    assert len(nudges) == 10
    for request in nudges:
        messages = request.body["messages"]
        assert isinstance(messages, list)
        assert messages[-2] == {"role": "assistant", "content": "ls(path=tests)"}
        assert messages[-1] == {"role": "user", "content": SENTENCE}
        assert (request.body["tool_choice"], bool(request.body["tools"])) == (
            "none",
            True,
        )
    assert not any(
        message.get("tool_call_id")
        == "call_0123456789abcdef012345670123456789abcdef012345670123456789abcdef"
        for request in received
        for message in request.body["messages"]
    )
    assert (counts.models[0].nudged, counts.models[0].calls) == (10, 20)


def test_an_endpoint_refusing_tool_choice_none_is_asked_once_and_a_tool_call_then_is_nudged(
    tmp_path: Path,
) -> None:
    """A 400 naming tool_choice is answered by the same request without it, the tools still declared, and the run remembers the refusal, so every later request leaves tool_choice out; a tool call the endpoint then returns gets the one nudge as any other.

    The refused attempts count among the units' attempts: at most the calls in flight at the start
    here, where every context carries a call; a tool-free context could grow the ramp before the
    refusal is learned, so the general bound is the requests admitted before it.
    """

    def script(body: dict[str, object], _ordinal: int) -> Answer:
        if "tool_choice" in body:
            return Answer(
                status=400, error="tool_choice: 'none' is not a supported value"
            )
        if last_content(body) == SENTENCE:
            return Answer(reply=REPLY)
        return Answer(document=completion_document(choices=[STRUCTURED_CALL]))

    out = tmp_path / "out"
    with serving(script) as stand_in:
        given = options(out, stand_in.endpoint, placements=("system",), distances=(0,))
        counts = run(given, planned(given))
        received = stand_in.received()

    stored = generations(out)
    assert len(stored) == 10
    for generation in stored.values():
        assert generation.nudge is not None
        assert (generation.nudge.reply, generation.reply, generation.calls) == (
            "ls(path=tests)",
            REPLY,
            2,
        )
    refused = [request for request in received if "tool_choice" in request.body]
    assert 1 <= len(refused) <= given.rate.parallel
    assert all(request.body["tools"] for request in received)
    assert sum(generation.attempts for generation in stored.values()) == 20 + len(
        refused
    )
    assert (
        counts.models[0].failed,
        counts.models[0].nudged,
        counts.models[0].calls,
    ) == (
        0,
        10,
        20,
    )


@pytest.mark.parametrize(
    ("status", "message", "param", "expected"),
    [
        (400, f"{ROUTE_WORDS}: tool_choice 'none' is not supported", None, True),
        (400, f"{ROUTE_WORDS}: Unsupported value for TOOL_CHOICE", None, True),
        (400, f"{ROUTE_WORDS}: Invalid value", "tool_choice", True),
        (400, f"{ROUTE_WORDS}: the tool messages are not supported", None, False),
        (400, f"{ROUTE_WORDS}: tool_choices are not supported", None, False),
        (422, f"{ROUTE_WORDS}: tool_choice 'none' is not supported", None, False),
    ],
    ids=[
        "the word",
        "the word in capitals",
        "the param",
        "tool alone",
        "the word inside another",
        "another status",
    ],
)
def test_a_400_refuses_tool_choice_by_its_param_or_the_word_whole_in_any_case(
    status: int, message: str, param: str | None, expected: bool
) -> None:
    """A 400 names tool_choice by the SDK's param or by the word whole in its message, in any case, as the tool words are read; tool alone, the word inside another, or another status does not."""

    assert refused_tool_choice(status_error(status, message, param)) is expected


def function_call_document(arguments: object) -> dict[str, object]:
    """A Responses API reply whose output carries a function_call item with `arguments` as given, after an empty message."""

    document = responses_document("", "stand-in-model-2026-01", 11, 3)
    output = document["output"]
    assert isinstance(output, list)
    output.append(
        {
            "type": "function_call",
            "id": "fc_example",
            "call_id": "call_0123456789abcdef012345670123456789abcdef012345670123456789abcdef",
            "name": "ls",
            "arguments": arguments,
            "status": "completed",
        }
    )

    return document


def tool_calls_document(tool_calls: object) -> dict[str, object]:
    """A chat completion whose message carries `tool_calls` as given and no content."""

    choice = {**STRUCTURED_CALL, "message": {"role": "assistant", "content": None}}
    message = choice["message"]
    assert isinstance(message, dict)
    message["tool_calls"] = tool_calls

    return completion_document(choices=[choice])


RENDERED_CALL = Answered(
    "ls(path=tests)",
    TokenUsage(input_tokens=11, output_tokens=3),
    "stand-in-model-2026-01",
    True,
)


@pytest.mark.parametrize(
    ("document", "api", "expected"),
    [
        (
            tool_calls_document(STRUCTURED_CALL["message"]["tool_calls"]),
            "chat",
            RENDERED_CALL,
        ),
        (tool_calls_document(False), "chat", PlainFailure(kind="other")),
        (tool_calls_document({}), "chat", PlainFailure(kind="other")),
        (
            tool_calls_document([{"type": "function", "function": {"name": "ls"}}]),
            "chat",
            PlainFailure(kind="other"),
        ),
        (function_call_document('{"path": "tests"}'), "responses", RENDERED_CALL),
        (function_call_document(None), "responses", PlainFailure(kind="other")),
        (
            function_call_document({"path": "tests"}),
            "responses",
            PlainFailure(kind="other"),
        ),
    ],
    ids=[
        "chat call",
        "chat tool_calls false",
        "chat tool_calls an object",
        "chat call without arguments",
        "responses call",
        "responses arguments null",
        "responses arguments an object",
    ],
)
def test_a_tool_call_outside_its_apis_shape_is_the_other_kind_and_a_shaped_one_is_rendered(
    document: dict[str, object], api: str, expected: object
) -> None:
    """A reply's tool call is read as text name and text arguments on either API, and rendered as a record's call.

    A tool_calls that is no list, an entry with no arguments text, or a Responses function_call
    whose arguments are null or an object is the route answering outside its shape: the failure of
    the other kind, never an error past the reading.
    """

    response = httpx2.Response(200, request=REQUEST, json=document)

    assert outcome_of(response, api) == expected


def test_a_second_run_skips_every_stored_generation_and_another_model_or_code_reuses_none(
    tmp_path: Path,
) -> None:
    """A rerun over the same --out plans zero calls, makes none and says how many it skipped; the same contexts under another model or another code plan every call again, since their keys differ."""

    out = tmp_path / "out"
    with serving() as stand_in:
        given = options(out, stand_in.endpoint, placements=("system",), distances=(0,))
        first = run(given, planned(given))
        before = len(stand_in.received())

        again = planned(given)
        second = run(given, again)
        other_model = planned(
            options(
                out,
                stand_in.endpoint,
                placements=("system",),
                distances=(0,),
                models=(OTHER_MODEL,),
            )
        )
        other_code = planned(
            options(
                out,
                stand_in.endpoint,
                placements=("system",),
                distances=(0,),
                code=OTHER_CODE,
            )
        )
        after = len(stand_in.received())

    assert before == 10
    assert after == before
    assert (again.plan.stored, again.plan.calls.total) == (10, 0)
    assert (
        second.models[0].skipped,
        second.models[0].generated,
        second.models[0].calls,
    ) == (10, 0, 0)
    assert first.models[0].generated == 10
    assert (other_model.plan.stored, other_model.plan.calls.total) == (0, 20)
    assert (other_code.plan.stored, other_code.plan.calls.total) == (0, 20)
    assert generations(out).keys() == {
        generation_key(
            cell,
            MODEL,
            given.sampling,
            CODE,
            given.reasoning,
            SHIPPED_NUDGE.sha256,
            mode="replay",
        )
        for cell in {c.context for c in cells(out)} | {c.baseline for c in cells(out)}
    }


def test_a_429_with_retry_after_is_retried_after_the_wait_and_the_attempts_are_recorded(
    tmp_path: Path,
) -> None:
    """The stand-in answers the first request 429 with Retry-After 1, then 200: the call is retried no sooner than the second.

    The other calls go out meanwhile, since a call waiting between attempts holds no connection;
    the generation records two attempts and one call, and nothing is stored as failed.
    """

    def script(_body: dict[str, object], ordinal: int) -> Answer:
        return (
            Answer(status=429, headers={"Retry-After": "1"})
            if ordinal == 1
            else Answer()
        )

    out = tmp_path / "out"
    with serving(script) as stand_in:
        given = options(
            out,
            stand_in.endpoint,
            placements=("system",),
            distances=(0,),
            rate=options(out, stand_in.endpoint).rate.model_copy(
                update={"parallel": 1, "parallel_cap": 1}
            ),
        )
        counts = run(given, planned(given))
        received: list[Received] = stand_in.received()

    assert len(received) == 11
    again = [sent for sent in received[1:] if sent.body == received[0].body]
    assert len(again) == 1
    assert again[0].at - received[0].at >= 1
    stored = generations(out)
    assert sorted(generation.attempts for generation in stored.values()) == [1] * 9 + [
        2
    ]
    assert all(
        generation.failure is None and generation.calls == 1
        for generation in stored.values()
    )
    assert (
        counts.models[0].attempts,
        counts.models[0].calls,
        counts.models[0].failed,
    ) == (11, 10, 0)


def test_a_call_past_the_retry_cap_is_stored_as_failed_the_run_goes_on_and_a_resume_reruns_it(
    tmp_path: Path,
) -> None:
    """One context's calls answer 500 every time: past two retries its generation is stored as failed by status with its three attempts and no reply, the other nine are stored with replies.

    A resume with the route healed reruns that one alone and stores its reply.
    """

    def failing(body: dict[str, object], _ordinal: int) -> Answer:
        if with_rule(body) and last_content(body) == SELECTED_QUERY:
            return Answer(status=500)
        return Answer()

    out = tmp_path / "out"
    with serving(failing) as stand_in:
        given = options(out, stand_in.endpoint, placements=("system",), distances=(0,))
        counts = run(given, planned(given))
        calls_before = len(stand_in.received())
    failed = [
        generation
        for generation in generations(out).values()
        if generation.failure is not None
    ]
    assert len(failed) == 1
    assert (
        failed[0].failure,
        failed[0].attempts,
        failed[0].reply,
        failed[0].usage,
        failed[0].model_version,
    ) == (StatusFailure(kind="status", status=500), 3, None, None, None)
    assert (
        counts.models[0].failed,
        counts.models[0].generated,
        counts.models[0].attempts,
    ) == (1, 10, 9 + 3)
    assert calls_before == 12

    with serving() as stand_in:
        healed = options(out, stand_in.endpoint, placements=("system",), distances=(0,))
        resumed = planned(healed)
        counts = run(healed, resumed)
        received = stand_in.received()

    assert (
        resumed.plan.stored,
        resumed.plan.calls.generations,
        resumed.plan.calls.baselines,
    ) == (9, 1, 0)
    assert len(received) == 1
    assert (
        with_rule(received[0].body) and last_content(received[0].body) == SELECTED_QUERY
    )
    assert (
        counts.models[0].skipped,
        counts.models[0].generated,
        counts.models[0].failed,
    ) == (9, 1, 0)
    assert all(generation.failure is None for generation in generations(out).values())


def test_the_key_is_read_from_the_named_variable_at_the_run_and_never_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The bearer the stand-in receives is the value the named variable holds when the run starts, not a value of the parse or a file, and it reaches no line."""

    out = tmp_path / "out"
    with serving() as stand_in:
        given = options(out, stand_in.endpoint, placements=("system",), distances=(0,))
        monkeypatch.setenv(stand_in.endpoint.api_key_env, "rotated-token")
        run(given, planned(given))
        received = stand_in.received()

    assert {request.headers["authorization"] for request in received} == {
        "Bearer rotated-token"
    }
    printed = capsys.readouterr()
    assert "rotated-token" not in printed.out + printed.err
    assert os.environ[stand_in.endpoint.api_key_env] == "rotated-token"


# The one harness marker the strip's table names, planted in a copied tier below; the stand-in's reply MARKER is another thing.
HARNESS_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


# The head a planted stored cut keeps after its marker line, which a context must carry while the marker must not.
KEPT_HEAD = "the first lines the cut kept"


def tier_with_marker(tmp_path: Path) -> tuple[Path, str]:
    """The hand-written tier as a store whose selected session's first human turn ends on the harness marker line and whose first tool result is a stored cut opening on it, every other message as written, and that turn's own words."""

    own = next(
        row for row in TRAJECTORIES if row.session_sha256 == SELECTED
    ).session_sha256
    row = next(row for row in SESSIONS if row.session_sha256 == own)
    messages = list(row.messages)
    human = next(
        index for index, message in enumerate(messages) if message.kind == "human"
    )
    result = next(
        index for index, message in enumerate(messages) if message.kind == "tool_result"
    )
    words = messages[human].text
    messages[human] = messages[human].model_copy(
        update={"text": f"{words}\n\n{HARNESS_MARKER}"}
    )
    messages[result] = messages[result].model_copy(
        update={
            "text": f"{HARNESS_MARKER}\n{KEPT_HEAD}\n",
            "cut": Cut(tail="the last line the cut kept\n", dropped_tokens=5),
        }
    )

    return run_tier(tmp_path, *replacing(with_messages(row, messages))), words


def test_a_harness_marker_line_in_a_stored_session_reaches_no_replayed_message(
    tmp_path: Path,
) -> None:
    """The replay strips a stored session at read, through the strip the draft reads through.

    The marker line goes from the selected session's first human turn before any context is
    assembled, so no stored context and no request carries it, while the turn's own words go out.
    """

    out = tmp_path / "out"
    tier, words = tier_with_marker(tmp_path)
    with serving(always(Answer(reply=MARKER))) as stand_in:
        given = options(
            out, stand_in.endpoint, tier=GivenFolder(Given(str(tier)), tier)
        )
        work = planned(given)
        run(given, work)
        received = stand_in.received()

    contents = [
        str(message.content)
        for context in work.contexts.values()
        for message in messages_of(context)
    ]
    assert any(words in content for content in contents)
    assert any(KEPT_HEAD in content for content in contents)
    assert not any(HARNESS_MARKER in content for content in contents)
    bodies = [json.dumps(request.body) for request in received]
    assert any(words in body for body in bodies)
    assert not any(HARNESS_MARKER in body for body in bodies)


def test_tool_turns_go_out_as_tool_messages_with_ids_by_position_or_as_user_messages_on_request(
    tmp_path: Path,
) -> None:
    """By default a recorded tool turn goes out with role tool and an id derived from its position.

    The assistant turn before it carrying the matching call rebuilt from the record's text, and the context
    stores the ids; the request declares one minimal tool per tool name of the transcript, in order of first
    appearance, and tool_choice none, so the history's shape is a tool conversation's and no call runs;
    under --tool-turns user the output goes as a user message, the call stays in the assistant's text and
    no tool is declared; the choice is recorded on the plan, the context and the generation.
    """

    out = tmp_path / "out"
    with serving() as stand_in:
        given = options(out, stand_in.endpoint, placements=("system",), distances=(0,))
        work = planned(given)
        run(given, work)
        tool_requests = stand_in.received()
        as_tool = [
            r
            for r in stand_in.received()
            if with_rule(r.body) and last_content(r.body) == SELECTED_QUERY
        ]
    with serving() as stand_in:
        other = options(
            tmp_path / "other",
            stand_in.endpoint,
            placements=("system",),
            distances=(0,),
            tool_turns="user",
        )
        other_work = planned(other)
        run(other, other_work)
        as_user = [
            r
            for r in stand_in.received()
            if with_rule(r.body) and last_content(r.body) == SELECTED_QUERY
        ]

    assert len(as_tool) == 1 and len(as_user) == 1
    messages = as_tool[0].body["messages"]
    assert isinstance(messages, list)
    expected = call_id(SELECTED, 2, 1)
    assert messages[2]["role"] == "assistant"
    assert messages[2]["tool_calls"] == [
        {
            "id": expected,
            "type": "function",
            "function": {
                "name": "git_log",
                "arguments": json.dumps({"range": "v1.2.0..HEAD"}),
            },
        }
    ]
    assert (messages[3]["role"], messages[3]["tool_call_id"]) == ("tool", expected)
    assert messages[3]["content"].startswith(
        "a1b2c3 fix: the parser keeps a trailing comma"
    )
    assert [m["role"] for m in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert as_tool[0].body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "git_log",
                "description": "A tool this conversation used.",
                "parameters": MINIMAL_PARAMETERS,
            },
        }
    ]
    assert as_tool[0].body["tool_choice"] == "none"
    for request in tool_requests:
        sent_messages = request.body["messages"]
        assert isinstance(sent_messages, list)
        named = [
            call["function"]["name"]
            for message in sent_messages
            for call in message.get("tool_calls", [])
        ]
        declared = request.body.get("tools", [])
        assert isinstance(declared, list)
        assert [tool["function"]["name"] for tool in declared] == list(
            dict.fromkeys(named)
        )
        assert ("tool_choice" in request.body) == bool(declared)
        assert all(
            TELLS.search(tool["function"]["description"]) is None for tool in declared
        )
    assert "tools" not in as_user[0].body and "tool_choice" not in as_user[0].body
    user_messages = as_user[0].body["messages"]
    assert isinstance(user_messages, list)
    assert [m["role"] for m in user_messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert user_messages[2]["content"] == "git_log(range=v1.2.0..HEAD)"
    assert "tool_calls" not in user_messages[2]
    assert all("tool_call_id" not in m for m in user_messages)

    assert (work.plan.tool_turns, other_work.plan.tool_turns) == ("tool", "user")
    context = next(
        c
        for c in work.contexts.values()
        if c.rule_hash is not None and messages_of(c)[-1].content == SELECTED_QUERY
    )
    assert context.tool_turns == "tool"
    call_message, result_message = messages_of(context)[2:4]
    assert isinstance(call_message, SentAssistant)
    assert isinstance(result_message, SentTool)
    assert call_message.tool_calls[0].id == expected
    assert result_message.tool_call_id == expected
    assert {g.tool_turns for g in generations(out).values()} == {"tool"}
    assert {g.tool_turns for g in generations(tmp_path / "other").values()} == {"user"}
    assert set(generations(out)).isdisjoint(generations(tmp_path / "other"))


def test_a_stored_context_holds_the_messages_its_request_posts_under_either_tool_turn_form(
    tmp_path: Path,
) -> None:
    """The context stored by its hash carries the messages the request posts: an empty tool output goes out as a tool message under the tool form and as no message under the user form, where a user message with no words is none of the request's.

    Stored apart from posted, two contexts apart by an empty output alone would name one posted
    body by two hashes and two generation keys.
    """

    planted = with_messages(
        ROW_B,
        [
            ROW_B.messages[0],
            message("assistant", "", call("git_log", range="v1.2.0..HEAD")),
            message("tool", ""),
            *ROW_B.messages[3:],
        ],
    )
    sessions, trajectories = replacing(planted)
    contexts = {}
    for form in ("tool", "user"):
        tier = run_tier(tmp_path / form, sessions, trajectories)
        with serving() as stand_in:
            given = options(
                tmp_path / form / "out",
                stand_in.endpoint,
                tier=GivenFolder(Given(str(tier)), tier),
                placements=("system",),
                distances=(0,),
                tool_turns=form,
            )
            work = planned(given)
            run(given, work)
            (request,) = [
                r
                for r in stand_in.received()
                if with_rule(r.body) and last_content(r.body) == SELECTED_QUERY
            ]
        context = next(
            c
            for c in work.contexts.values()
            if c.rule_hash is not None and messages_of(c)[-1].content == SELECTED_QUERY
        )
        posted = request.body["messages"]
        assert isinstance(posted, list)
        assert [(m.role, m.content) for m in messages_of(context)] == [
            (m["role"], m["content"]) for m in posted
        ]
        contexts[form] = context

    assert [m.role for m in messages_of(contexts["tool"])] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert (
        messages_of(contexts["tool"])[3].role,
        messages_of(contexts["tool"])[3].content,
    ) == (
        "tool",
        "",
    )
    assert [m.role for m in messages_of(contexts["user"])] == [
        "system",
        "user",
        "assistant",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert all(m.content != "" for m in messages_of(contexts["user"]))


def test_an_endpoint_refusing_the_tool_form_is_a_recorded_failure_kind_never_a_silent_downgrade(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """A 400 whose error names the tool form, answered to every request carrying a tool message, is stored as the tool_form failure with its status on the contexts that carry one.

    The contexts without a tool turn succeed, and nothing is sent again as a user message.
    """

    def refusing(body: dict[str, object], _ordinal: int) -> Answer:
        messages = body["messages"]
        assert isinstance(messages, list)
        if any(m["role"] == "tool" for m in messages):
            return Answer(
                status=400,
                error="Invalid parameter: messages with role 'tool' must be a response to a preceding message with 'tool_calls'.",
            )
        return Answer()

    out = tmp_path / "out"
    with serving(refusing) as stand_in:
        given = options(out, stand_in.endpoint, placements=("system",), distances=(0,))
        counts = run(given, planned(given))
        received = stand_in.received()

    stored = generations(out)
    failed = [g for g in stored.values() if g.failure is not None]
    assert len(failed) == 10
    assert {(g.failure.kind, g.failure.status, g.attempts) for g in failed} == {
        ("tool_form", 400, 1)
    }
    assert all(isinstance(g.failure, ToolFormFailure) for g in failed)
    assert counts.models[0].failed == 10
    assert all(any(m["role"] == "tool" for m in r.body["messages"]) for r in received)
    printed = capfd.readouterr()
    assert SELECTED_QUERY not in printed.out + printed.err
    assert "Summarize what changed since the last tag" not in printed.out + printed.err
    assert "tool_calls" not in printed.out + printed.err


def test_a_call_past_the_timeout_is_stored_as_the_timeout_kind_after_its_retries(
    tmp_path: Path,
) -> None:
    """The stand-in holds one context's answer past the timeout.

    The client gives the call up at the timeout each attempt, the generation is stored as the timeout kind
    with its attempts, the others succeed, and the timeout keeps its fraction of a second.
    """

    def slow(body: dict[str, object], _ordinal: int) -> Answer:
        if with_rule(body) and last_content(body) == SELECTED_QUERY:
            return Answer(delay=3.0)
        return Answer()

    out = tmp_path / "out"
    with serving(slow) as stand_in:
        rate = options(out, stand_in.endpoint).rate.model_copy(
            update={"timeout_seconds": 0.5, "retries": 1}
        )
        given = options(
            out, stand_in.endpoint, placements=("system",), distances=(0,), rate=rate
        )
        counts = run(given, planned(given))

    failed = [g for g in generations(out).values() if g.failure is not None]
    assert len(failed) == 1
    assert (failed[0].failure, failed[0].attempts, failed[0].reply) == (
        PlainFailure(kind="timeout"),
        2,
        None,
    )
    assert (counts.models[0].failed, counts.models[0].generated) == (1, 10)


def test_a_nudge_that_fails_keeps_the_first_reply_and_a_resume_reruns_the_nudge_alone(
    tmp_path: Path,
) -> None:
    """When the nudge after a tool call written as text fails, the first reply and its usage stay in the generation beside the nudge's failure, nothing is paid for again.

    The resume sends the nudge alone, after the stored first reply, and stores the answer as the reply;
    the record then counts every request made over the two runs, the failed nudge among them: three calls,
    three attempts, and the usage of the two answers.
    """

    def refusing_the_nudge(body: dict[str, object], _ordinal: int) -> Answer:
        if last_content(body) == SENTENCE:
            return Answer(status=400, error="held")
        return Answer(reply=TOOL_CALL_TEXT)

    out = tmp_path / "out"
    with serving(refusing_the_nudge) as stand_in:
        given = options(out, stand_in.endpoint, placements=("system",), distances=(0,))
        counts = run(given, planned(given))
        first_calls = len(stand_in.received())

    stored = generations(out)
    assert len(stored) == 10
    for generation in stored.values():
        assert generation.reply is None
        assert generation.failure == StatusFailure(kind="status", status=400)
        assert generation.nudge is not None
        assert (
            generation.nudge.reply,
            generation.nudge.usage,
            generation.nudge.failure,
        ) == (
            TOOL_CALL_TEXT,
            TokenUsage(input_tokens=11, output_tokens=3),
            StatusFailure(kind="status", status=400),
        )
    assert (counts.models[0].failed, counts.models[0].nudged, first_calls) == (
        10,
        10,
        20,
    )

    with serving() as stand_in:
        healed = options(out, stand_in.endpoint, placements=("system",), distances=(0,))
        resumed = planned(healed)
        counts = run(healed, resumed)
        received = stand_in.received()

    assert (resumed.plan.stored, resumed.plan.calls.total) == (0, 20)
    assert len(received) == 10
    for request in received:
        messages = request.body["messages"]
        assert isinstance(messages, list)
        assert messages[-2] == {"role": "assistant", "content": TOOL_CALL_TEXT}
        assert messages[-1] == {"role": "user", "content": SENTENCE}
    resumed_generations = generations(out)
    for generation in resumed_generations.values():
        assert (
            generation.reply,
            generation.failure,
            generation.calls,
            generation.attempts,
        ) == (REPLY, None, 3, 3)
        assert generation.nudge is not None
        assert (generation.nudge.reply, generation.nudge.failure) == (
            TOOL_CALL_TEXT,
            None,
        )
        assert generation.usage == TokenUsage(input_tokens=22, output_tokens=6)
    assert (counts.models[0].generated, counts.models[0].calls) == (10, 10)


def test_another_plan_over_a_stored_out_is_refused_unless_it_is_the_same_or_a_subset(
    tmp_path: Path,
) -> None:
    """A rerun over --out with a direction added would reuse generations whose positions name the first direction alone: it is refused by place before any write or call; the same plan and a plan that is a subset of the stored positions go on."""

    out = tmp_path / "out"
    with serving() as stand_in:
        given = options(
            out,
            stand_in.endpoint,
            placements=("system", "first_user_turn"),
            distances=(0,),
        )
        run(given, planned(given))
        wider = options(
            out,
            stand_in.endpoint,
            placements=("system", "first_user_turn"),
            distances=(0,),
            directions=("against", "with"),
        )
        wider_work = planned(wider)
        with pytest.raises(ValueError, match=r"^--out: another plan is a new --out$"):
            run(wider, wider_work)
        calls_before = len(stand_in.received())
        narrower = options(
            out, stand_in.endpoint, placements=("system",), distances=(0,)
        )
        counts = run(narrower, planned(narrower))
        received = stand_in.received()

    assert len(received) == calls_before
    assert counts.models[0].skipped == 10


def test_a_nudge_file_with_another_sentence_is_named_by_the_record_keys_every_generation_anew_and_is_another_plan(
    tmp_path: Path,
) -> None:
    """The nudge file reaches the wire, the record, the key and the plan.

    A run under a --nudge file sends that file's sentence, its nudge records name the file by its
    sha256, none of its keys is a key of the same plan under the repository's file, and the other
    file's plan over the first run's --out is refused as another plan before any call. So a changed
    byte of the nudge never resumes a generation made under other words, and an --out holds one
    nudge file.
    """

    candidate = candidate_nudge(
        tmp_path / "candidate.yaml",
        "Stop calling tools now. Answer from the conversation above.",
    )
    source = read_set(candidate, ReplayPrompts)

    def script(body: dict[str, object], _ordinal: int) -> Answer:
        if last_content(body) in (SENTENCE, source.texts.nudge):
            return Answer(reply=REPLY)
        return Answer(reply=TOOL_CALL_TEXT)

    shipped_out, theirs_out = tmp_path / "shipped", tmp_path / "theirs"
    with serving(script) as stand_in:
        given = options(
            shipped_out, stand_in.endpoint, placements=("system",), distances=(0,)
        )
        run(given, planned(given))
        theirs = options(
            theirs_out,
            stand_in.endpoint,
            placements=("system",),
            distances=(0,),
            nudge=source,
        )
        work = planned(theirs)
        run(theirs, work)
        received = stand_in.received()
        over_shipped = options(
            shipped_out,
            stand_in.endpoint,
            placements=("system",),
            distances=(0,),
            nudge=source,
        )
        with pytest.raises(ValueError, match=r"^--out: another plan is a new --out$"):
            run(over_shipped, planned(over_shipped))
        calls_after = len(stand_in.received())

    named = hashlib.sha256(candidate.read_bytes()).hexdigest()
    ours, candidates = generations(shipped_out), generations(theirs_out)
    assert work.plan.nudge_sha256 == named
    assert named != SHIPPED_NUDGE.sha256
    assert len(ours) == len(candidates) == 10
    assert ours.keys().isdisjoint(candidates.keys())
    for generation in candidates.values():
        assert generation.nudge is not None
        assert (generation.nudge.sentence, generation.nudge.prompts_sha256) == (
            source.texts.nudge,
            named,
        )
        assert generation.key == generation_key(
            generation.context,
            MODEL,
            given.sampling,
            CODE,
            given.reasoning,
            named,
            mode="replay",
        )
    nudges = [
        request
        for request in received
        if last_content(request.body) == source.texts.nudge
    ]
    assert len(nudges) == 10
    assert all(TELLS.search(last_content(request.body)) is None for request in nudges)
    assert calls_after == len(received) == 40


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_the_reasoning_effort_reaches_the_request_the_records_and_the_key(
    tmp_path: Path, effort: str
) -> None:
    """Under --reasoning low, medium or high every request carries that reasoning_effort and every generation and the plan record the effort.

    The keys differ from the same plan's under none, which sends no reasoning_effort, so two efforts never
    share a stored generation.
    """

    plain, high = tmp_path / "plain", tmp_path / "high"
    with serving() as stand_in:
        given = options(
            plain, stand_in.endpoint, placements=("system",), distances=(0,)
        )
        run(given, planned(given))
        plain_requests = stand_in.received()
        asked = options(
            high,
            stand_in.endpoint,
            placements=("system",),
            distances=(0,),
            reasoning=effort,
        )
        work = planned(asked)
        run(asked, work)
        high_requests = stand_in.received()[len(plain_requests) :]

    assert len(plain_requests) == len(high_requests) == 10
    assert all("reasoning_effort" not in request.body for request in plain_requests)
    assert all(request.body["reasoning_effort"] == effort for request in high_requests)
    stored_plain, stored_high = generations(plain), generations(high)
    assert work.plan.reasoning == effort
    assert {generation.reasoning for generation in stored_plain.values()} == {"none"}
    assert {generation.reasoning for generation in stored_high.values()} == {effort}
    assert stored_plain.keys().isdisjoint(stored_high.keys())
    assert len(stored_high) == 10


@pytest.mark.parametrize(
    ("error", "tool_turns", "api", "kind"),
    [
        (APITimeoutError(REQUEST), "tool", "chat", PlainFailure(kind="timeout")),
        (AttemptTimeoutError(), "tool", "chat", PlainFailure(kind="timeout")),
        (
            APIConnectionError(request=REQUEST),
            "tool",
            "chat",
            PlainFailure(kind="connection"),
        ),
        (
            status_error(503, ROUTE_WORDS),
            "tool",
            "chat",
            StatusFailure(kind="status", status=503),
        ),
        (
            status_error(429, ROUTE_WORDS),
            "user",
            "chat",
            StatusFailure(kind="status", status=429),
        ),
        (
            status_error(400, f"{ROUTE_WORDS}: messages with role 'tool' need a call"),
            "tool",
            "chat",
            ToolFormFailure(kind="tool_form", status=400),
        ),
        (
            status_error(400, f"{ROUTE_WORDS}: Unsupported role: tool"),
            "tool",
            "chat",
            ToolFormFailure(kind="tool_form", status=400),
        ),
        (
            status_error(400, f"{ROUTE_WORDS}: Tool messages are not supported"),
            "tool",
            "chat",
            ToolFormFailure(kind="tool_form", status=400),
        ),
        (
            status_error(400, f"{ROUTE_WORDS}: tool messages are not supported"),
            "tool",
            "chat",
            ToolFormFailure(kind="tool_form", status=400),
        ),
        (
            status_error(400, f"{ROUTE_WORDS}: Invalid parameter", "messages.[3].role"),
            "tool",
            "chat",
            ToolFormFailure(kind="tool_form", status=400),
        ),
        (
            status_error(
                400, f"{ROUTE_WORDS}: Unsupported role: system", "messages[0].role"
            ),
            "tool",
            "chat",
            StatusFailure(kind="status", status=400),
        ),
        (
            status_error(
                400, f"{ROUTE_WORDS}: Unsupported role: tool", "messages[9].role"
            ),
            "tool",
            "chat",
            StatusFailure(kind="status", status=400),
        ),
        (
            status_error(400, f"{ROUTE_WORDS}: messages with role 'tool' need a call"),
            "user",
            "chat",
            StatusFailure(kind="status", status=400),
        ),
        (
            status_error(400, ROUTE_WORDS),
            "tool",
            "chat",
            StatusFailure(kind="status", status=400),
        ),
        (
            status_error(400, f"{ROUTE_WORDS}: Model toolbox-v2 is unavailable"),
            "tool",
            "chat",
            StatusFailure(kind="status", status=400),
        ),
        (
            status_error(400, f"{ROUTE_WORDS}: The prompt is too long"),
            "tool",
            "chat",
            StatusFailure(kind="status", status=400),
        ),
        (
            status_error(400, f"{ROUTE_WORDS}: function_call_output is not supported"),
            "tool",
            "chat",
            ToolFormFailure(kind="tool_form", status=400),
        ),
        (
            status_error(
                400,
                f"{ROUTE_WORDS}: Invalid value: function_call_output is not supported.",
                "input[4].type",
            ),
            "tool",
            "responses",
            ToolFormFailure(kind="tool_form", status=400),
        ),
        (
            status_error(
                400,
                f"{ROUTE_WORDS}: Invalid value: function_call is not supported.",
                "input[3].type",
            ),
            "tool",
            "responses",
            ToolFormFailure(kind="tool_form", status=400),
        ),
        (
            status_error(400, f"{ROUTE_WORDS}: Invalid value", "input.[4].type"),
            "tool",
            "responses",
            ToolFormFailure(kind="tool_form", status=400),
        ),
        (
            status_error(
                400,
                f"{ROUTE_WORDS}: Invalid value: function_call_output is not supported.",
                "input[2].type",
            ),
            "tool",
            "responses",
            StatusFailure(kind="status", status=400),
        ),
        (
            status_error(
                400,
                f"{ROUTE_WORDS}: Invalid value: function_call_output is not supported.",
                "input[9].type",
            ),
            "tool",
            "responses",
            StatusFailure(kind="status", status=400),
        ),
        (
            status_error(
                400,
                f"{ROUTE_WORDS}: Invalid value: function_call_output is not supported.",
            ),
            "tool",
            "responses",
            ToolFormFailure(kind="tool_form", status=400),
        ),
        (
            status_error(400, f"{ROUTE_WORDS}: Tool messages are not supported"),
            "tool",
            "responses",
            ToolFormFailure(kind="tool_form", status=400),
        ),
        (
            status_error(
                400, f"{ROUTE_WORDS}: Model function_caller-v2 is unavailable"
            ),
            "tool",
            "responses",
            StatusFailure(kind="status", status=400),
        ),
        (
            status_error(
                400,
                f"{ROUTE_WORDS}: Invalid value: function_call_output is not supported.",
                "input[4].type",
            ),
            "user",
            "responses",
            StatusFailure(kind="status", status=400),
        ),
        (
            APIResponseValidationError(
                httpx2.Response(200, request=REQUEST), {"planted": PLANTED}
            ),
            "tool",
            "chat",
            PlainFailure(kind="other"),
        ),
    ],
    ids=[
        "the SDK's timeout",
        "the attempt's deadline",
        "connection",
        "503",
        "429 under the user form",
        "400 naming the tool role under the tool form",
        "400 naming the tool role as unsupported",
        "400 naming tool messages, capitalized",
        "400 naming tool messages, lower case",
        "400 whose param points at the tool message's role",
        "400 whose param points at the system message's role",
        "400 whose param points past the request",
        "400 naming the tool role under the user form",
        "400 naming nothing",
        "400 naming a toolbox, the word inside another",
        "400 naming the prompt",
        "400 naming the function_call_output item on chat",
        "a responses 400 whose param points at the function_call_output item",
        "a responses 400 whose param points at the function_call item",
        "a responses 400 whose param spells the position with a dot",
        "a responses 400 whose param points at the assistant's text item",
        "a responses 400 whose param points past the input",
        "a responses 400 naming the function_call_output item, no param",
        "a responses 400 naming tool messages",
        "a responses 400 naming a function_caller, the word inside another",
        "a responses 400 under the user form",
        "an answer outside the SDK's shape",
    ],
)
def test_an_sdk_error_is_read_as_the_houses_failure_kind_and_the_routes_words_stay_out(
    error: APIError | AttemptTimeoutError, tool_turns: str, api: str, kind: Failure
) -> None:
    """Each class an attempt ends on is one failure kind of the record: a timeout, the deadline's or the SDK's, a connection error, the status answered, under the tool form a 400 that refused a tool message, or another kind.

    A 400 refused a tool message when the SDK's param points at an item's kind, a chat message's
    role or a Responses input item's type, and the request's item at that position is the tool
    message or one of its function_call and function_call_output items, the position an item's
    among the input and not a message's, or, with no such param, when a tool word stands whole in
    the message in any case on either route; a param pointing at another item or past the request,
    and a tool word inside another word, name nothing, and the kind carries no word of the route's.
    """

    failure = failure_of(error, tool_turns, MESSAGES, api)

    assert failure == kind
    assert PLANTED not in failure.model_dump_json()


@pytest.mark.parametrize(
    "answer",
    [
        Answer(
            document=completion_document(
                usage={
                    "prompt_tokens": PLANTED,
                    "completion_tokens": 3,
                    "total_tokens": 14,
                }
            )
        ),
        Answer(document=completion_document(model={"name": PLANTED})),
        Answer(document=completion_document(choices=[])),
        Answer(
            document=completion_document(
                choices=[{"index": 0, "message": {"content": [PLANTED]}}]
            )
        ),
        Answer(body=b"[]"),
        Answer(body=b"null"),
        Answer(body=json.dumps(PLANTED).encode()),
        Answer(body=f"oops {PLANTED}".encode()),
        Answer(body=f"oops {PLANTED}".encode(), content_type="text/plain"),
    ],
    ids=[
        "a count that is no number",
        "a model that is no text",
        "no choice",
        "a content that is no text",
        "a list",
        "null",
        "a string",
        "no JSON under the JSON content type",
        "plain text under its own content type",
    ],
)
def test_a_200_outside_the_answers_shape_is_the_other_kind_and_its_values_reach_no_line(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], answer: Answer
) -> None:
    """The SDK builds its response without validating it and hands a body that is no object back as it is, so every 200 is read from its raw body through one shape.

    The one context the malformed 200 answers is stored as the failure of the other kind after its
    attempt, the other nine are stored with their replies, the run completes, and the planted value
    reaches neither stdout, stderr nor any file under --out.
    """

    def malformed(body: dict[str, object], _ordinal: int) -> Answer:
        if with_rule(body) and last_content(body) == SELECTED_QUERY:
            return answer
        return Answer()

    out = tmp_path / "out"
    with serving(malformed) as stand_in:
        given = options(out, stand_in.endpoint, placements=("system",), distances=(0,))
        counts = run(given, planned(given))

    stored = generations(out)
    failed = [g for g in stored.values() if g.failure is not None]
    assert len(stored) == 10
    assert [(g.failure, g.attempts, g.reply) for g in failed] == [
        (PlainFailure(kind="other"), 1, None)
    ]
    assert sum(1 for g in stored.values() if g.reply == REPLY) == 9
    assert (counts.models[0].failed, counts.models[0].generated) == (1, 10)
    printed = capfd.readouterr()
    assert PLANTED not in printed.out + printed.err
    for file in out.rglob("*"):
        if file.is_file():
            assert PLANTED not in file.read_text(encoding="utf-8"), file.relative_to(
                out
            )


def test_a_responses_group_posts_every_context_as_the_apis_input_and_stores_the_output_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The replay's calls go through the seam too: a responses group posts every context as the API's input and stores the output_text.

    Every call posts to /responses with the messages as the API's input, a role and a content per
    message, the tool form's calls and results as function_call and function_call_output items,
    the rule contexts opening with the system rule as the chat body had it and no messages key.
    The reply stored is the text output_text joins over its parts, the usage the API's counts,
    the record names the group alone, and no URL reaches a line.
    """

    document = responses_document(MARKER, "stand-in-model-2026-01", 11, 3)
    out = tmp_path / "out"
    with serving(always(Answer(document=document))) as stand_in:
        endpoint = Endpoint(
            stand_in.endpoint.base_url, stand_in.endpoint.api_key_env, api="responses"
        )
        given = options(out, endpoint, placements=("system",), distances=(0,))
        counts = run(given, planned(given))
        received = stand_in.received()

    stored = generations(out)
    assert len(stored) == 10
    assert len(received) == 10
    assert {request.path for request in received} == {"/v1/responses"}
    assert all("messages" not in request.body for request in received)
    inputs = []
    for request in received:
        items = request.body["input"]
        assert isinstance(items, list) and items
        inputs.append(items)
    assert {frozenset(item) for items in inputs for item in items} == {
        frozenset({"role", "content"}),
        frozenset({"type", "call_id", "name", "arguments"}),
        frozenset({"type", "call_id", "output"}),
    }
    for request in received:
        items = request.body["input"]
        tools = request.body["tools"]
        assert isinstance(items, list) and isinstance(tools, list)
        named = [item["name"] for item in items if item.get("type") == "function_call"]
        assert [tool["name"] for tool in tools] == list(dict.fromkeys(named))
        assert all(
            (tool["type"], tool["parameters"]) == ("function", MINIMAL_PARAMETERS)
            for tool in tools
        )
        assert request.body["tool_choice"] == "none"
    with_the_rule = sum(1 for items in inputs if items[0].get("role") == "system")
    assert with_the_rule == sum(
        1
        for generation in stored.values()
        if any(position.kind == "rule" for position in generation.positions)
    )
    assert [generation.reply for generation in stored.values()] == [MARKER] * 10
    assert [generation.usage for generation in stored.values()] == [
        TokenUsage(input_tokens=11, output_tokens=3)
    ] * 10
    assert {generation.endpoint for generation in stored.values()} == {GROUP}
    assert (counts.models[0].failed, counts.models[0].generated) == (0, 10)
    printed = capsys.readouterr()
    assert stand_in.endpoint.base_url not in printed.out + printed.err

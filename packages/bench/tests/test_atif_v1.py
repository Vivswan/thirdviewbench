"""The upstream ATIF v1 reader under formats/, at deepswe-leaderboard's boundary: every v1 field's home by the spec's table, the refusals by place and kind, the one parse at the entry, and the worker's controls over the pilot's funnel keys.

The v2 store, the bench's writer and the v2 reader are tests/test_atif_store.py's.
"""

import ast
import asyncio
import json
import re
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest
from _pytest.mark.structures import ParameterSet
from helpers.contracts import place_among
from helpers.survey import DATA, PINNED
from pydantic import RootModel, TypeAdapter, parse_obj_as

from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.data.survey.rules.rules import UNREAD_KIND
from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources.coding import deepswe_leaderboard
from thirdviewbench.data.survey.sources.formats import atif, atif_v1
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.testing import options_of, summaries_in

# The source name the reader is handed outside a survey.
SOURCE = "example"

# A path-shaped value planted in a v1 document: content in the record, never a name or a line.
PLANTED = "/secret/user/path/traj-42"


def text(words: str) -> list[dict[str, object]]:
    """One text part."""

    return [{"type": "text", "text": words}]


# The header every forwarded document opens with.
HEADER = {
    "type": "meta",
    "meta": {
        "schema_version": atif_v1.SCHEMA_VERSION,
        "document_type": atif_v1.TRAJECTORIES,
    },
}


def forwarded(
    document: dict[str, object], what: str = "row 1"
) -> list[dict[str, object]]:
    """A v1 document through the one parse and the forward, as the pilot's boundary does it."""

    return atif_v1.forward(atif_v1.parsed(document, what), what)


def v1_trajectory(**changes: object) -> dict[str, object]:
    """A hand-written v1 trajectory with a row of the spec's migration table per field, the changes given replaced."""

    return {
        "schema_version": "ATIF-v1.8",
        "session_id": "example-session",
        "trajectory_id": "example-trajectory",
        "agent": {
            "name": "mini-swe-agent",
            "version": "2.0.0",
            "model_name": "example/model",
            "extra": {
                "instructions": "be brief",
                "cwd": "/example/workspace",
                "original_format": "mini",
            },
        },
        "notes": "hand-written",
        "final_metrics": {
            "total_prompt_tokens": 3,
            "total_completion_tokens": 2,
            "total_cached_tokens": 1,
            "total_cost_usd": 0.5,
            "total_steps": 3,
            "extra": {"total_reasoning_tokens": 1, "peak_context_tokens": 9},
        },
        "extra": {"run": "example"},
        "steps": [
            {
                "step_id": 1,
                "source": "system",
                "message": "be brief",
                "timestamp": "2026-01-01T00:00:00Z",
            },
            {
                "step_id": 2,
                "source": "user",
                "message": [{"type": "text", "text": "fix"}, {"text": "it"}],
                "timestamp": "2026-01-01 00:00:01",
            },
            {
                "step_id": 3,
                "source": "agent",
                "message": None,
                "model_name": "example/model-b",
                "reasoning_effort": "high",
                "reasoning_content": "think",
                "llm_call_count": 1,
                "tool_calls": [
                    {
                        "tool_call_id": "c1",
                        "function_name": "bash",
                        "arguments": {"cmd": "ls"},
                        "extra": {"timeout": 5},
                    }
                ],
                "observation": {
                    "results": [
                        {"source_call_id": "c1", "content": "a b"},
                        {"source_call_id": "c1", "content": "c", "extra": {"k": 1}},
                        {
                            "source_call_id": None,
                            "content": [{"type": "text", "text": "later"}],
                            "extra": {"from": "user"},
                        },
                    ],
                    "extra": {"note": "x"},
                },
                "metrics": {
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "cached_tokens": 1,
                    "cost_usd": 0.5,
                    "extra": {
                        "cache_creation_input_tokens": 4,
                        "thoughts_tokens": 1,
                        "other": 7,
                    },
                },
            },
        ],
        **changes,
    }


def test_the_v1_forward_gives_every_field_its_home_from_the_spec_table() -> None:
    """Each row of the migration table on one hand-written v1 trajectory.

    The ids, the agent's instructions and working directory, a step's stamp kept as spelled or
    under the round-trip namespace, a null message, a reasoning part first, the call with its two
    results and their boundaries, a result with no call, the observation's own extra, the metrics
    renamed with the promoted extras, the final metrics, the notes, and every unpromoted key under
    com.harborframework.v1. The reader then yields one tool turn per action: the call's results
    joined as one, the no-call result its own, where the retired v1 reader joined a step's results
    into one tool turn.
    """

    compat = atif_v1.COMPAT
    records = forwarded(v1_trajectory())

    assert records[0] == HEADER
    assert records[1] == {
        "type": "trajectory",
        "session_id": "example-session",
        "trajectory_id": "example-trajectory",
        "trajectory": {
            "ancestor_trajectory_ids": [],
            "trajectory_depth": 0,
            "agent": {
                "name": "mini-swe-agent",
                "version": "2.0.0",
                "model": {"name": "example/model"},
                "system_instructions": "be brief",
                "extensions": {compat: {"extra": {"original_format": "mini"}}},
            },
            "environments": [{"cwd": "/example/workspace"}],
            "step_count": 3,
            "first_step_id": 1,
            "final_metrics": {
                "total_input_tokens": 3,
                "total_output_tokens": 2,
                "total_cache_read_tokens": 1,
                "total_cost_usd": 0.5,
                "total_steps": 3,
                "total_reasoning_tokens": 1,
                "extensions": {compat: {"extra": {"peak_context_tokens": 9}}},
            },
            "notes": "hand-written",
            "extensions": {
                compat: {"schema_version": "ATIF-v1.8", "extra": {"run": "example"}}
            },
        },
    }
    assert [record["step"] for record in records[2:]] == [
        {
            "step_id": 1,
            "source": "system",
            "start_time": "2026-01-01T00:00:00Z",
            "end_time": "2026-01-01T00:00:00Z",
            "content": text("be brief"),
            "extensions": {compat: {"message_was_string": True}},
        },
        {
            "step_id": 2,
            "source": "user",
            "content": [*text("fix"), *text("it")],
            "extensions": {compat: {"timestamp": "2026-01-01 00:00:01"}},
        },
        {
            "step_id": 3,
            "source": "agent",
            "model": {"name": "example/model-b", "reasoning_effort": "high"},
            "content": [
                {"type": "reasoning", "reasoning": {"text": "think"}},
                {"type": "action", "action_id": "c1"},
                {"type": "action", "action_id": "3-obs-3"},
            ],
            "actions": [
                {
                    "action_id": "c1",
                    "name": "bash",
                    "arguments": {"cmd": "ls"},
                    "extensions": {
                        compat: {
                            "tool_call_extra": {"timeout": 5},
                            "results": [{"parts": 1}, {"parts": 1, "extra": {"k": 1}}],
                        }
                    },
                    "output": [*text("a b"), *text("c")],
                },
                {
                    "action_id": "3-obs-3",
                    "type": "internal",
                    "name": "observation",
                    "output": text("later"),
                    "extensions": {compat: {"observation_extra": {"from": "user"}}},
                },
            ],
            "metrics": {
                "input_tokens": 3,
                "output_tokens": 2,
                "cache_read_tokens": 1,
                "cost_usd": 0.5,
                "cache_write_tokens": 4,
                "reasoning_tokens": 1,
                "extensions": {compat: {"extra": {"other": 7}}},
            },
            "extensions": {
                compat: {
                    "message_was_null": True,
                    "observation_extra": {"note": "x"},
                    "llm_call_count": 1,
                }
            },
        },
    ]
    root = atif.root_of(atif.document_of(records, SOURCE, "row 1"), SOURCE, "row 1")
    assert list(atif.turns_of(root, SOURCE, "row 1")) == [
        ("system", "be brief", []),
        ("user", "fix\nit", []),
        ("assistant", "", [("bash", {"cmd": "ls"})]),
        ("tool", "a b\nc", []),
        ("tool", "later", []),
    ]
    assert atif.step_model(root) == "example/model-b"
    assert root.record.trajectory.extensions == {
        compat: {"schema_version": "ATIF-v1.8", "extra": {"run": "example"}}
    }

    only_session = forwarded(v1_trajectory(trajectory_id=None))[1]
    assert (only_session["session_id"], only_session["trajectory_id"]) == (
        "example-session",
        "example-session",
    )
    assert (
        only_session["trajectory"]["extensions"][compat]["omitted_trajectory_id"]
        is True
    )
    only_own = forwarded(v1_trajectory(session_id=None))[1]
    assert "session_id" not in only_own
    assert forwarded(v1_trajectory(steps=None))[1]["trajectory"]["step_count"] == 0


@pytest.mark.parametrize(
    ("changes", "refusal"),
    [
        (
            {"subagent_trajectories": [{}]},
            "row 1: subagent_trajectories is a v1 field this forward does not carry",
        ),
        (
            {"continued_trajectory_ref": PLANTED},
            "row 1: continued_trajectory_ref is a v1 field this forward does not carry",
        ),
        (
            {"agent": {"name": "a", "tool_definitions": [{}]}},
            "row 1 agent: tool_definitions is a v1 field this forward does not carry",
        ),
        (
            {
                "steps": [
                    {
                        "step_id": 1,
                        "source": "user",
                        "message": "x",
                        "is_copied_context": True,
                    }
                ]
            },
            "row 1 step 1: is_copied_context is a v1 field this forward does not carry",
        ),
        (
            {
                "steps": [
                    {
                        "step_id": 1,
                        "source": "system",
                        "message": "x",
                        "extra": {"context_management": {}},
                    }
                ]
            },
            "row 1 step 1: extra.context_management is a v1 field this forward does not carry",
        ),
        (
            {
                "steps": [
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "x",
                        "observation": {"results": [{"subagent_trajectory_ref": [{}]}]},
                    }
                ]
            },
            "row 1 step 1 observation result 1: subagent_trajectory_ref is a v1 field this forward does not carry",
        ),
        (
            {
                "steps": [
                    {
                        "step_id": 1,
                        "source": "user",
                        "message": [{"type": "image", "source": {"path": PLANTED}}],
                    }
                ]
            },
            "row 1 step 1 message part 1 is of a type outside text",
        ),
        (
            {PLANTED: 1},
            f"row 1: {place_among(v1_trajectory(), PLANTED)}: Extra inputs are not permitted",
        ),
        (
            {
                "steps": [
                    {"step_id": 1, "source": "user", "message": "x", "content": PLANTED}
                ]
            },
            "row 1: steps.0: key 4 of 4: Extra inputs are not permitted",
        ),
        (
            {
                "steps": [
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "x",
                        "tool_calls": [{"name": PLANTED, "parameters": {}}],
                    }
                ]
            },
            (
                "row 1: steps.0.tool_calls.0.tool_call_id: Field required; "
                "steps.0.tool_calls.0.function_name: Field required; "
                "steps.0.tool_calls.0.arguments: Field required; "
                "steps.0.tool_calls.0: key 1 of 2: Extra inputs are not permitted; "
                "steps.0.tool_calls.0: key 2 of 2: Extra inputs are not permitted"
            ),
        ),
        (
            {"session_id": None, "trajectory_id": None},
            "row 1 names neither session_id nor trajectory_id",
        ),
        (
            {"steps": [{"step_id": 2, "source": "user", "message": "x"}]},
            "row 1 step 1 step_id is not its position",
        ),
        (
            {"steps": [{"step_id": 1, "source": PLANTED, "message": "x"}]},
            "row 1: steps.0.source: Input should be 'system', 'user' or 'agent'",
        ),
        (
            {"steps": [{"step_id": 1, "source": "user"}]},
            "row 1: steps.0.message: Field required",
        ),
        (
            {
                "steps": [
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "x",
                        "observation": {
                            "results": [{"source_call_id": PLANTED, "content": "y"}]
                        },
                    }
                ]
            },
            "row 1 step 1 observation result 1 names a call the step has none of",
        ),
        (
            {
                "steps": [
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "x",
                        "tool_calls": [
                            {
                                "tool_call_id": "c",
                                "function_name": "f",
                                "arguments": PLANTED,
                            }
                        ],
                    }
                ]
            },
            "row 1: steps.0.tool_calls.0.arguments: Input should be a valid dictionary",
        ),
        ({"steps": "x"}, "row 1: steps: Input should be a valid list"),
        (
            {
                "steps": [
                    {
                        "step_id": 1,
                        "source": "user",
                        "message": [{"type": "text", "text": "x", PLANTED: 1}],
                    }
                ]
            },
            "row 1: steps.0.message.parts.0: key 3 of 3: Extra inputs are not permitted",
        ),
        (
            {
                "steps": [
                    {
                        "step_id": 1,
                        "source": "user",
                        "message": [
                            {"type": "text", "text": "x", "source": {"path": PLANTED}}
                        ],
                    }
                ]
            },
            "row 1 step 1 message part 1 carries a source on a text part",
        ),
        (
            {
                "steps": [
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "x",
                        "metrics": {
                            "extra": {
                                "cache_write_tokens": 1,
                                "cache_creation_input_tokens": 2,
                            }
                        },
                    }
                ]
            },
            "row 1 step 1 metrics extra names cache_write_tokens twice among its aliases",
        ),
        (
            {
                "agent": {
                    "name": "a",
                    "extra": {
                        "instructions": "be brief",
                        "system_instructions": "be long",
                    },
                }
            },
            "row 1 agent extra names system_instructions twice among its aliases",
        ),
        (
            {
                "agent": {
                    "name": "a",
                    "extra": {
                        "system_instructions": "be long",
                        "instructions": "be brief",
                    },
                }
            },
            "row 1 agent extra names system_instructions twice among its aliases",
        ),
    ],
    ids=[
        "subagent trajectories",
        "a continuation",
        "tool definitions",
        "a copied-context step",
        "a context-management extra",
        "a subagent reference",
        "a media part",
        "a key outside the trajectory schema",
        "a key outside the step schema",
        "a writer's own call keys",
        "neither id",
        "a step id against its position",
        "an author outside the three",
        "a step without a message",
        "a result naming no call",
        "arguments that are no object",
        "steps that are no list",
        "a part with a writer's own key",
        "a text part with a source",
        "two aliases of one promoted field",
        "both instruction aliases, instructions first",
        "both instruction aliases, system_instructions first",
    ],
)
def test_the_v1_forward_refuses_what_it_does_not_carry_by_name_and_the_rest_by_place(
    changes: dict[str, object], refusal: str
) -> None:
    """A v1 field whose rule is not built is refused by its spec name, a key outside v1's schema by the place alone, and a malformed part by its place and kind: nothing is dropped, and no planted value reaches the line."""

    with pytest.raises(atif_v1.ForwardError, match=f"^{re.escape(refusal)}$"):
        forwarded(v1_trajectory(**changes))


# An empty value of the wrong kind at each place the forward once defaulted: a truth test took it for absent, so each is held to its kind by the one parse.
EMPTY_WRONG = [([], "list"), (False, "bool"), (0, "int"), ("", "str")]

NO_DICT = "Input should be a valid dictionary"
NO_STR = "Input should be a valid string"


def v1_step(**fields: object) -> dict[str, object]:
    """A v1 trajectory of one agent step with the fields given on it."""

    return {"steps": [{"step_id": 1, "source": "agent", "message": "x", **fields}]}


def wrong_kinds(
    place: str,
    tail: str,
    changes: Callable[[object], dict[str, object]],
    wrong: list[tuple[object, str]] = EMPTY_WRONG,
) -> list[ParameterSet]:
    """One case per wrong value at the place: the forward's refusal is the place and the kind the parse wanted, the same line whatever the value, which never reaches it."""

    return [
        pytest.param(changes(value), f"row 1: {tail}", id=f"{place} is {kind}")
        for value, kind in wrong
    ]


@pytest.mark.parametrize(
    ("changes", "refusal"),
    [
        *wrong_kinds(
            "agent.extra",
            f"agent.extra: {NO_DICT} or instance of V1AgentExtra",
            lambda value: {"agent": {"name": "a", "extra": value}},
        ),
        *wrong_kinds("extra", f"extra: {NO_DICT}", lambda value: {"extra": value}),
        *wrong_kinds(
            "steps.0.extra",
            f"steps.0.extra: {NO_DICT} or instance of V1StepExtra",
            lambda value: v1_step(source="user", extra=value),
        ),
        *wrong_kinds(
            "steps.0.metrics.extra",
            f"steps.0.metrics.extra: {NO_DICT} or instance of V1MetricsExtra",
            lambda value: v1_step(metrics={"extra": value}),
        ),
        *wrong_kinds(
            "steps.0.observation.results.0.extra",
            f"steps.0.observation.results.0.extra: {NO_DICT}",
            lambda value: v1_step(
                observation={"results": [{"content": "y", "extra": value}]}
            ),
        ),
        *wrong_kinds(
            "steps.0.tool_calls",
            "steps.0.tool_calls: Input should be a valid list",
            lambda value: v1_step(tool_calls=value),
            [({}, "dict"), (False, "bool"), (0, "int"), ("", "str")],
        ),
        *wrong_kinds(
            "steps.0.is_copied_context",
            "steps.0.is_copied_context: Input should be a valid boolean",
            lambda value: v1_step(source="user", is_copied_context=value),
            [([], "list"), ({}, "dict"), (0, "int"), ("", "str")],
        ),
        *wrong_kinds(
            "steps.0.reasoning_effort",
            f"steps.0.reasoning_effort.str: {NO_STR}; "
            "steps.0.reasoning_effort.int: Input should be a valid integer; "
            "steps.0.reasoning_effort.float: Input should be a valid number",
            lambda value: v1_step(reasoning_effort=value),
            [([], "list"), (True, "bool")],
        ),
        *wrong_kinds(
            "steps.0.message",
            "steps.0.message: union_tag_not_found under a callable discriminator",
            lambda value: v1_step(message=value),
            [(5, "int"), ({}, "dict"), (False, "bool")],
        ),
        *wrong_kinds(
            "steps.0.observation.results.0.content",
            "steps.0.observation.results.0.content: "
            "union_tag_not_found under a callable discriminator",
            lambda value: v1_step(observation={"results": [{"content": value}]}),
            [(5, "int")],
        ),
        *wrong_kinds(
            "steps.0.llm_call_count",
            "steps.0.llm_call_count: Input should be a valid integer",
            lambda value: v1_step(llm_call_count=value),
            [("1", "str")],
        ),
        *wrong_kinds(
            "notes", f"notes: {NO_STR}", lambda value: {"notes": value}, [([], "list")]
        ),
        *wrong_kinds(
            "schema_version",
            f"schema_version: {NO_STR}",
            lambda value: {"schema_version": value},
            [(1, "int")],
        ),
        *wrong_kinds(
            "agent.name",
            f"agent.name: {NO_STR}",
            lambda value: {"agent": {"name": value}},
            [(1, "int")],
        ),
        *wrong_kinds(
            "agent.model_name",
            f"agent.model_name: {NO_STR}",
            lambda value: {"agent": {"name": "a", "model_name": value}},
            [([], "list")],
        ),
    ],
)
def test_the_forward_refuses_an_empty_value_of_the_wrong_kind_where_it_defaults(
    changes: dict[str, object], refusal: str
) -> None:
    """An absent or null value defaults or stays unread, and nothing else does: every v1 value is held to its kind by the one parse at the entry, before any read.

    An empty list, a false, a zero or an empty string in an extra's place, an empty mapping or a
    scalar in the calls' place, an empty value where the copied-context flag should be a boolean,
    and a message or a result content of neither shape, are refused by their place and kind, where a truth test once
    took them for absent; a reasoning effort, a call count, the notes, the version and the agent's
    names are held to their kinds too, and the line is the same whatever the value.
    """

    with pytest.raises(atif_v1.ForwardError, match=f"^{re.escape(refusal)}$"):
        forwarded(v1_trajectory(**changes))


# The guarantee the pins hold the module to, in one sentence, and nothing past it.
SCOPE = (
    "forward never sees the document: it takes the parsed V1Trajectory and `what` alone, "
    "and `parsed` is the module's one function that turns a document into the model, every "
    "v1 model refusing construction while no parse is open, whatever the entry; of the "
    "model's mapping-typed fields, an extra is carried whole into the round-trip namespace "
    "when it holds a key and omitted when empty, a call's arguments are carried whole, and a "
    "part's source is refused as a media part; none is read by key."
)

# The two entry points' complete parameter lists as ast.unparse writes them: positional, keyword-only, starred and defaults all land in the one string.
FORWARD_PARAMETERS = "read: V1Trajectory, what: str"
PARSED_PARAMETERS = "document: object, what: str"


# The agent key absent from a document: the shared table above replaces keys and never drops one.
NO_AGENT = object()


@pytest.mark.parametrize(
    ("agent", "refusal"),
    [
        (NO_AGENT, "row 1: agent: Field required"),
        (PLANTED, f"row 1: agent: {NO_DICT} or instance of V1Agent"),
    ],
    ids=["no agent", "an agent that is a sentence"],
)
def test_the_v1_forward_refuses_a_missing_or_non_mapping_agent_by_place_and_kind(
    agent: object, refusal: str
) -> None:
    """The agent, the one field the model name is read from, absent from the document is refused by its place and Field required, and a sentence in its place by the place and the kind the parse wanted.

    The planted id elsewhere in the document and the sentence reach no line. The pilot's boundary
    forwards these two lines under the trajectory file's place.
    """

    document = v1_trajectory(trajectory_id=PLANTED)
    if agent is NO_AGENT:
        del document["agent"]
    else:
        document["agent"] = agent

    with pytest.raises(
        atif_v1.ForwardError, match=f"^{re.escape(refusal)}$"
    ) as refused:
        forwarded(document)

    assert PLANTED not in str(refused.value)


def parameter_lists(module: ast.Module) -> dict[str, str]:
    """Each top-level function's complete parameter list, as ast.unparse writes it, by the function's name."""

    return {
        node.name: ast.unparse(node.args)
        for node in module.body
        if isinstance(node, ast.FunctionDef)
    }


async def built_by_an_async_caller(document: dict[str, object]) -> atif_v1.V1Trajectory:
    """A v1 model built in a coroutine, outside the parse."""

    return atif_v1.V1Trajectory.model_validate(document)


def built_by_a_local_alias(document: dict[str, object]) -> atif_v1.V1Trajectory:
    """A v1 model built through a local name bound to model_validate, outside the parse."""

    validate = atif_v1.V1Trajectory.model_validate

    return validate(document)


def built_by_the_deprecated_parse(document: dict[str, object]) -> atif_v1.V1Trajectory:
    """A v1 model built by pydantic's deprecated parse_obj_as, outside the parse, its deprecation warning kept out of the run."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return parse_obj_as(atif_v1.V1Trajectory, document)


# Every entry form the readers listed, each building a v1 model from a document outside `parsed`.
ENTRY_FORMS: dict[str, Callable[[dict[str, object]], object]] = {
    "model_validate": atif_v1.V1Trajectory.model_validate,
    "a direct call": lambda document: atif_v1.V1Trajectory(**document),
    "model_validate_json": lambda document: atif_v1.V1Trajectory.model_validate_json(
        json.dumps(document)
    ),
    "a type adapter": TypeAdapter(atif_v1.V1Trajectory).validate_python,
    "a root model subscript": lambda document: (
        RootModel[atif_v1.V1Trajectory](document).root
    ),
    "a local alias": built_by_a_local_alias,
    "the class's own validator": atif_v1.V1Trajectory.__pydantic_validator__.validate_python,
    "model_construct": lambda document: atif_v1.V1Trajectory.model_construct(
        **document
    ),
    "an async caller": lambda document: asyncio.run(built_by_an_async_caller(document)),
    "the deprecated parse_obj_as": built_by_the_deprecated_parse,
    "the house parse": lambda document: validated(document, atif_v1.V1Trajectory),
    "a nested model alone": lambda document: atif_v1.V1Agent.model_validate(
        document["agent"]
    ),
}


def test_the_v1_forward_never_sees_the_document_by_construction() -> None:
    """The scope, in one sentence: forward never sees the document, since it takes the parsed V1Trajectory and `what` alone and `parsed` is the one function that turns a document into the model, every v1 model refusing construction outside it.

    Of the model's mapping-typed fields, an extra is carried whole into the round-trip namespace
    when it holds a key and omitted when empty, a call's arguments are carried whole, and a part's
    source is refused as a media part; none is read by key. That is SCOPE's last clause, what the
    module does today, and nothing polices it tomorrow but the sentence.

    The class behind five review rounds, a read of the v1 document by key inside the forward,
    cannot recur because the document is not in the forward's scope: the two complete parameter
    lists pin that (a keyword-only, a starred or a defaulted parameter changes the string), and
    the construction guard pins the rest at run time, so no census of call sites is kept. The
    parse opens the context for its own validation alone, closes it after a parse that returns and
    after one that refuses, and a document handed to forward meets no parse: the first attribute
    read fails on the dict, which the last assertion records.
    """

    source = Path(atif_v1.__file__).read_text(encoding="utf-8")
    parameters = parameter_lists(ast.parse(source))

    assert parameters["forward"] == FORWARD_PARAMETERS
    assert parameters["parsed"] == PARSED_PARAMETERS
    assert SCOPE.startswith("forward never sees the document")
    assert atif_v1.PARSING.get() is False
    read = atif_v1.parsed(v1_trajectory(), "row 1")
    assert isinstance(read.agent, atif_v1.V1Agent)
    assert atif_v1.PARSING.get() is False
    with pytest.raises(atif_v1.ForwardError):
        atif_v1.parsed(v1_trajectory(steps="x"), "row 1")
    assert atif_v1.PARSING.get() is False
    with pytest.raises(AttributeError):
        atif_v1.forward(v1_trajectory(), "row 1")


@pytest.mark.parametrize("form", list(ENTRY_FORMS), ids=list(ENTRY_FORMS))
def test_every_entry_form_outside_the_parse_is_refused_at_construction(
    form: str,
) -> None:
    """The construction guard's controls, each form the readers listed called outside `parsed` on a document with a planted value: refused by the kind alone, raw, no value in the line and no pydantic wrapping; inside `parsed` the same document builds."""

    document = v1_trajectory(session_id=PLANTED)

    with pytest.raises(atif_v1.OutsideParseError) as raised:
        ENTRY_FORMS[form](document)
    assert str(raised.value) == atif_v1.OUTSIDE_PARSE
    assert PLANTED not in str(raised.value)
    assert atif_v1.parsed(document, "row 1").session_id == PLANTED


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (
            "def forward(read: V1Trajectory, what: str)",
            "def forward(read: dict[str, object], what: str)",
        ),
        (
            "def forward(read: V1Trajectory, what: str)",
            "def forward(read: V1Trajectory, what: str, *, document: object = None)",
        ),
        (
            "def forward(read: V1Trajectory, what: str)",
            "def forward(read: V1Trajectory, what: str, *rest: object)",
        ),
        (
            "def forward(read: V1Trajectory, what: str)",
            "def forward(read: V1Trajectory, what: str, **rest: object)",
        ),
        (
            "def forward(read: V1Trajectory, what: str)",
            "def forward(read: V1Trajectory | None = None, what: str = '')",
        ),
        (
            "def forward(read: V1Trajectory, what: str)",
            "def forward(read: V1Trajectory, /, what: str)",
        ),
        (
            "def parsed(document: object, what: str)",
            "def parsed(document: dict[str, object], what: str)",
        ),
        (
            "def parsed(document: object, what: str)",
            "def parsed(document: object, what: str, *, strict: bool = True)",
        ),
    ],
    ids=[
        "forward taking the document",
        "forward with a keyword-only document",
        "forward with varargs",
        "forward with kwargs",
        "forward with defaults",
        "forward with a positional-only marker",
        "parsed narrowed to a dict",
        "parsed with a keyword-only flag",
    ],
)
def test_the_parameter_pin_goes_red_on_any_change_to_an_entry_points_list(
    before: str, after: str
) -> None:
    """The parameter pin's negative controls on a scratch copy of the module: each change to an entry point's parameter list, positional, keyword-only, starred, defaulted or marked positional-only, found."""

    source = Path(atif_v1.__file__).read_text(encoding="utf-8")
    planted = source.replace(before, after)
    assert planted != source

    parameters = parameter_lists(ast.parse(planted))
    assert (parameters["forward"], parameters["parsed"]) != (
        FORWARD_PARAMETERS,
        PARSED_PARAMETERS,
    )


def test_a_result_names_one_of_the_steps_calls_or_none_never_an_observation() -> None:
    """A result's source_call_id answers one of the step's tool calls alone: an observation action's own id, which a result without a call makes, is refused like any id the step has no call for; a real call's id still joins it."""

    colliding = v1_step(
        observation={
            "results": [
                {"content": "one", "extra": {"first": 1}},
                {"source_call_id": "1-obs-1", "content": "two", "extra": {"second": 2}},
            ]
        }
    )
    with pytest.raises(
        atif_v1.ForwardError,
        match=r"^row 1 step 1 observation result 2 names a call the step has none of$",
    ):
        forwarded(v1_trajectory(**colliding))

    joined = v1_step(
        tool_calls=[{"tool_call_id": "c1", "function_name": "bash", "arguments": {}}],
        observation={"results": [{"source_call_id": "c1", "content": "ok"}]},
    )
    (step,) = [
        record
        for record in forwarded(v1_trajectory(**joined))
        if record["type"] == "step"
    ]
    (action,) = step["step"]["actions"]
    assert action["action_id"] == "c1"
    assert action["output"] == [{"type": "text", "text": "ok"}]


def test_deepswe_leaderboard_declares_v1_at_its_boundary_and_refuses_an_uncarried_field_by_name() -> (
    None
):
    """The one declaring source.

    A run folder's v1 trajectory goes through the forward and the v2 reader to the same turns as
    before; a trajectory carrying a field the forward does not carry is the row's refusal by that
    field's name, never silently dropped; an empty list where the agent's extra should be a mapping
    or where a step's copied-context flag should be a boolean is the row's refusal by its kind,
    never read as no extra or as not copied; a false flag forwards; and each of these, a blank
    model name included, is the row's refusal at this boundary, placed by the survey's own
    position when one is set and by the source alone outside a survey, so the funnel counts the
    kind, never a row's position and never the Run contract's refusal with pydantic's
    input_value in it.
    """

    folder = DATA / "deepswe-leaderboard" / "tree" / "example-job" / "example-task-1"
    row = {
        "position": 1,
        "lacks": None,
        "result": json.loads((folder / "result.json").read_text(encoding="utf-8")),
        "trajectory": json.loads(
            (folder / "agent" / "trajectory.json").read_text(encoding="utf-8")
        ),
        "reward": (folder / "verifier" / "reward.txt").read_text(encoding="utf-8"),
    }

    run = deepswe_leaderboard.run_of(row)

    assert [(m.role, m.kind, len(m.tool_calls)) for m in run.messages] == [
        ("system", "system", 0),
        ("user", "human", 0),
        ("assistant", "assistant", 1),
        ("tool", "tool_result", 0),
        ("assistant", "assistant", 0),
    ]
    assert run.session_model == "example/model-a"

    kept = dict(row["trajectory"])
    row["trajectory"] = {
        **kept,
        "subagent_trajectories": [{"trajectory_id": PLANTED}],
    }
    with pytest.raises(
        ValueError,
        match=(
            r"^deepswe-leaderboard: agent/trajectory\.json: "
            r"subagent_trajectories is a v1 field this forward does not carry$"
        ),
    ):
        deepswe_leaderboard.run_of(row)

    row["trajectory"] = {**kept, "agent": {**kept["agent"], "extra": []}}
    with pytest.raises(
        ValueError,
        match=(
            r"^deepswe-leaderboard: agent/trajectory\.json: agent\.extra: "
            r"Input should be a valid dictionary or instance of V1AgentExtra$"
        ),
    ):
        deepswe_leaderboard.run_of(row)

    first, *rest = kept["steps"]
    row["trajectory"] = {**kept, "steps": [{**first, "is_copied_context": []}, *rest]}
    with pytest.raises(
        ValueError,
        match=(
            r"^deepswe-leaderboard: agent/trajectory\.json: steps\.0\.is_copied_context: "
            r"Input should be a valid boolean$"
        ),
    ):
        deepswe_leaderboard.run_of(row)

    row["trajectory"] = {
        **kept,
        "steps": [{**first, "is_copied_context": False}, *rest],
    }
    assert deepswe_leaderboard.run_of(row).session_model == "example/model-a"

    for blank in ("", "  "):
        row["trajectory"] = {**kept, "agent": {**kept["agent"], "model_name": blank}}
        with pytest.raises(
            ValueError, match=r"^deepswe-leaderboard: has an empty model_name$"
        ) as raised:
            deepswe_leaderboard.run_of(row)
        assert "input_value" not in str(raised.value)


BLANK_MODEL = "has an empty model_name"

MALFORMED = (
    "agent/trajectory.json: agent.extra: "
    "Input should be a valid dictionary or instance of V1AgentExtra"
)

# The v2 reader's refusal of a forwarded trajectory whose actions share an id: the file, the trajectory's ordinal in its document and the kind, no row in it.
TWICE_CALLED_KIND = "agent/trajectory.json trajectory 1: an action id twice"


# A v1 step pair whose calls share one id: the forward carries both, the v2 reader refuses the second by position.
TWICE_CALLED = [
    {"step_id": 1, "source": "system", "message": "be brief"},
    {"step_id": 2, "source": "user", "message": "fix it"},
    {
        "step_id": 3,
        "source": "agent",
        "message": "x",
        "tool_calls": [
            {"tool_call_id": "call-1", "function_name": "bash", "arguments": {}}
        ],
    },
    {
        "step_id": 4,
        "source": "agent",
        "message": "y",
        "tool_calls": [
            {"tool_call_id": "call-1", "function_name": "bash", "arguments": {}}
        ],
    },
]


def pilot_surveyed_with(
    folder: Path, numbers: tuple[int, ...], fields: dict[str, object]
) -> tuple[dict[str, int], list[RunSummary]]:
    """The pilot's hand-written tree surveyed with the trajectory fields given written over the numbered run folders' trajectories, a mapping merged into the agent and a list put in the steps' place: the funnel's problems and the unread summaries."""

    options = options_of(PINNED, "deepswe-leaderboard", folder)
    (tree,) = [entry.path for entry in options.source.entries]
    for number in numbers:
        path = Path(tree, "example-job", f"example-task-{number}", "agent")
        trajectory = json.loads((path / "trajectory.json").read_text(encoding="utf-8"))
        for name, value in fields.items():
            if name == "agent":
                trajectory["agent"] = {**trajectory["agent"], **value}
            else:
                trajectory[name] = value
        (path / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")

    return funnel.problems, [s for s in summaries if s.task_kind == UNREAD_KIND]


@pytest.mark.parametrize(
    ("numbers", "fields", "kind"),
    [
        ((1, 3, 5), {"agent": {"model_name": "  "}}, BLANK_MODEL),
        ((1, 2, 4, 5), {"agent": {"extra": []}}, MALFORMED),
        ((1, 2, 3, 4, 5), {"steps": TWICE_CALLED}, TWICE_CALLED_KIND),
    ],
    ids=[
        "three blank model names",
        "four malformed trajectories",
        "five trajectories the v2 reader refuses",
    ],
)
def test_rows_refused_at_the_pilots_boundary_count_under_one_funnel_key_each(
    numbers: tuple[int, ...], fields: dict[str, object], kind: str, tmp_path: Path
) -> None:
    """The worker's control over the pilot's boundary refusals, the parse's, the forward's and the v2 reader's: run folders refused for one reason are that many unread runs under one funnel.json key with no row in it, each placed by its summary."""

    problems, unread = pilot_surveyed_with(tmp_path, numbers, fields)

    assert problems == {kind: len(numbers)}
    assert [s.problems for s in unread] == [(kind,)] * len(numbers)
    assert len({s.source_id for s in unread}) == len(numbers)
    assert all(kind not in s.source_id for s in unread)

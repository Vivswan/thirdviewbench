"""Every refusal reachable from the shared turn check, the run's contract, the scrub and the readers names a row by its position and a key by its position among the keys, never by the row's id or the key's text.

A path-shaped row id and a path-shaped key are planted in every slot a reader or an adapter
could hand on, and each refusal path reachable from turns_of, run_named, scrubbed_run and the
readers is driven once: the planted texts stand in no line, and a position passed as an id is
refused at the place helper itself.
"""

import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.survey import ISSUES, PINNED, chat_run

from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import Message, Run, ToolCall
from thirdviewbench.data.survey.rules.rules import UNREAD_KIND
from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources.formats import (
    atif,
    atif_v1,
    nebius_trajectory,
    openai_messages,
)
from thirdviewbench.data.survey.sources.records import (
    mapping_turns,
    message_turns,
    placed,
    required,
    required_text,
    run_named,
    turns_of,
)
from thirdviewbench.data.survey.worker.scrub import Ledger, scrubbed_call
from thirdviewbench.data.survey.worker.worker import scrubbed_run
from thirdviewbench.testing import OUTPUTS, options_of, rows_file, rows_of, summaries_in

SOURCE = "example-source"

# A path-shaped id a stored column may hold, and a path-shaped key a call's arguments may hold: neither may stand in a refusal.
PATH_ID = "/secret/user/path/traj-42"

# The id slot's canary: the same path relative, since the source id's rule admits no absolute path, so a probe reaches its own validator.
RELATIVE_ID = PATH_ID.removeprefix("/")
PATH_KEY = "/listed/user/key"

# A planted model name, a text the dataset could give, which no line may carry.
PLANTED_MODEL = "example-org/planted-model"

# A sentence a row plants in a turn's text, with a lone surrogate after it: refused at the contract, and in no output.
PLANTED_SENTENCE = "a sentence the row planted"
PLANTED_TEXT = PLANTED_SENTENCE + "\ud800"

# The place of the one call's arguments in a two-message run.
ARGUMENTS = ("messages", 1, "tool_calls", 0, "arguments")

# Two listed replacements that collide on a key.
COLLIDING = ((PATH_KEY + "/a", "file"), (PATH_KEY + "/b", "file"))


def forwarded_v1(document: dict[str, object], what: str) -> list[dict[str, object]]:
    """A v1 document through the one parse and the forward, as the pilot's boundary does it."""

    return atif_v1.forward(atif_v1.parsed(document, what), what)


def planted_run(messages: list[Message]) -> Run:
    """A run whose every identifying text is the path-shaped id, the source id its relative form, but the model's, a planted name of its own, so the model slot's leak is told from the id's."""

    return Run(
        source=SOURCE,
        source_id=RELATIVE_ID,
        pillar="data",
        session_model=PLANTED_MODEL,
        repository=PATH_ID,
        task=PATH_ID,
        task_kind=PATH_ID,
        language=PATH_ID,
        verifiable=True,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=messages,
    )


def issue_row(**changes: object) -> dict[str, object]:
    """The first hand-written issue row under the path-shaped id, with the columns given changed; `events` replaces the trajectory's events."""

    row = {**rows_of(PINNED, "example-issues")[0], "trajectory_id": RELATIVE_ID}
    events = changes.pop("events", None)
    if events is not None:
        row["trajectory"] = json.dumps({"events": events})

    return {**row, **changes}


def calling(arguments: object) -> Message:
    """An assistant message calling one tool with the arguments."""

    return Message(
        role="assistant",
        text="",
        tool_calls=[ToolCall(name="edit", arguments=arguments)],
        kind="assistant",
        provenance="recorded",
    )


# Every refusal path, each a callable that raises: the shared check over a turn's role, content, kind and arguments; the run's contract; the scrub's contract and its merged keys; the readers' own refusals; the shared column helpers.
REFUSALS: dict[str, Callable[[], object]] = {
    "turn-role-no-text": lambda: turns_of([(1, PATH_ID, [])], "data", SOURCE),
    "turn-role-outside": lambda: turns_of([(PATH_ID, PATH_ID, [])], "data", SOURCE),
    "turn-content-no-text": lambda: turns_of([("user", 1, [])], "data", SOURCE),
    "turn-kind-against-role": lambda: turns_of(
        [("tool", PATH_ID, [], "human")], "data", SOURCE
    ),
    "turn-arguments-no-shape": lambda: turns_of(
        [("assistant", PATH_ID, [(PATH_ID, [PATH_KEY])])], "data", SOURCE
    ),
    "turn-call-name-blank": lambda: turns_of(
        [("assistant", PATH_ID, [(" ", {PATH_KEY: PATH_ID})])], "data", SOURCE
    ),
    "run-contract": lambda: run_named(
        SOURCE,
        None,
        **{**planted_run([]).model_dump(), "session_model": " "},
    ),
    "scrub-contract": lambda: scrubbed_run(
        planted_run(
            [Message(role="user", text=PATH_ID, kind="human", provenance="recorded")]
        ),
        (),
        ((PATH_ID, ""),),
        "group 0 row 0",
    ),
    "scrub-merged-keys": lambda: scrubbed_run(
        planted_run(
            [
                Message(role="user", text="go", kind="human", provenance="recorded"),
                calling({PATH_KEY: {PATH_KEY + "/a": 1, PATH_KEY + "/b": 2}}),
            ]
        ),
        (),
        COLLIDING,
        "group 0 row 0",
    ),
    "scrub-call-merged-keys": lambda: scrubbed_call(
        ToolCall(name="edit", arguments={PATH_KEY + "/a": 1, PATH_KEY + "/b": 2}),
        Ledger(7),
        (),
        COLLIDING,
        ARGUMENTS,
    ),
    "openai-message-without-content": lambda: openai_messages.turns_in(
        json.dumps([{"role": "user", "name": PATH_ID}]), "messages", SOURCE
    ),
    "openai-arguments-no-object": lambda: openai_messages.turns_in(
        json.dumps(
            [
                {
                    "role": "assistant",
                    "content": PATH_ID,
                    "tool_calls": [{"function": {"name": PATH_ID, "arguments": "[1]"}}],
                }
            ]
        ),
        "messages",
        SOURCE,
    ),
    "nebius-prompt-role-outside": lambda: nebius_trajectory.trajectory_run(
        issue_row(
            events=[{"type": "prompt", "messages": [{"role": PATH_ID, "content": "x"}]}]
        ),
        ISSUES,
    ),
    "nebius-tool-blank": lambda: nebius_trajectory.trajectory_run(
        issue_row(events=[{"type": "tool_call", "tool": " "}]), ISSUES
    ),
    "nebius-model-missing": lambda: nebius_trajectory.trajectory_run(
        issue_row(canonical_model=None), ISSUES
    ),
    "atif-header-version-outside": lambda: atif.document_of(
        [{"schema_version": PATH_ID, "steps": [{"source": PATH_ID}]}], SOURCE, "row 1"
    ),
    "atif-step-source-outside": lambda: atif.document_of(
        [
            {
                "type": "meta",
                "meta": {
                    "schema_version": "ATIF-v2.0",
                    "document_type": "trajectories",
                },
            },
            {
                "type": "trajectory",
                "trajectory_id": PATH_ID,
                "trajectory": {"agent": {"name": PATH_ID}},
            },
            {
                "type": "step",
                "trajectory_id": PATH_ID,
                "step": {"step_id": 1, "source": PATH_ID},
            },
        ],
        SOURCE,
        "row 1",
    ),
    "atif-step-before-its-trajectory": lambda: atif.document_of(
        [
            {
                "type": "meta",
                "meta": {
                    "schema_version": "ATIF-v2.0",
                    "document_type": "trajectories",
                },
            },
            {
                "type": "step",
                "trajectory_id": PATH_ID,
                "step": {"step_id": 1, "source": "user"},
            },
        ],
        SOURCE,
        "row 1",
    ),
    "atif-trajectory-id-in-a-cross-record-refusal": lambda: atif.document_of(
        [
            {
                "type": "meta",
                "meta": {
                    "schema_version": "ATIF-v2.0",
                    "document_type": "trajectories",
                },
            },
            {
                "type": "trajectory",
                "trajectory_id": PATH_ID,
                "trajectory": {"agent": {"name": PATH_ID}, "step_count": 2},
            },
            {
                "type": "step",
                "trajectory_id": PATH_ID,
                "step": {"step_id": 1, "source": "user"},
            },
        ],
        SOURCE,
        "row 1",
    ),
    "atif-v1-call-id-twice-across-steps": lambda: atif.document_of(
        forwarded_v1(
            {
                "session_id": PATH_ID,
                "agent": {"name": PATH_ID},
                "steps": [
                    {
                        "step_id": n,
                        "source": "agent",
                        "message": PATH_ID,
                        "tool_calls": [
                            {
                                "tool_call_id": PATH_ID,
                                "function_name": PATH_ID,
                                "arguments": {},
                            }
                        ],
                    }
                    for n in (1, 2)
                ],
            },
            "row 1",
        ),
        SOURCE,
        "row 1",
    ),
    "atif-v1-uncarried-field": lambda: forwarded_v1(
        {
            "session_id": PATH_ID,
            "agent": {"name": PATH_ID},
            "steps": [],
            "subagent_trajectories": [PATH_ID],
        },
        "row 1",
    ),
    "atif-v1-key-outside-schema": lambda: forwarded_v1(
        {
            "session_id": PATH_ID,
            "agent": {"name": PATH_ID},
            "steps": [],
            PATH_KEY: PATH_ID,
        },
        "row 1",
    ),
    "atif-v1-result-names-no-call": lambda: forwarded_v1(
        {
            "session_id": PATH_ID,
            "agent": {"name": PATH_ID},
            "steps": [
                {
                    "step_id": 1,
                    "source": "agent",
                    "message": PATH_ID,
                    "observation": {
                        "results": [{"source_call_id": PATH_ID, "content": PATH_ID}]
                    },
                }
            ],
        },
        "row 1",
    ),
    "mapping-turn-no-mapping": lambda: mapping_turns([PATH_ID], "chat", SOURCE),
    "message-turns-no-list": lambda: message_turns(PATH_ID, "turns", SOURCE),
    "required-missing": lambda: required({"id": PATH_ID}, "task", SOURCE),
    "required-text-no-text": lambda: required_text(
        {"task": 1, "id": PATH_ID}, "task", SOURCE
    ),
    "required-missing-at-a-position": lambda: required(
        {"id": PATH_ID}, "task", SOURCE, 7
    ),
    "required-text-at-a-position": lambda: required_text(
        {"task": 1, "id": PATH_ID}, "task", SOURCE, 7
    ),
    "nebius-resolved-outside": lambda: nebius_trajectory.trajectory_run(
        issue_row(resolved=2), ISSUES
    ),
    "example-chats-turns-no-list": lambda: chat_run(
        {"id": PATH_ID, "task": PATH_ID, "topic": PATH_ID, "turns": 1}
    ),
    "example-chats-turn-no-mapping": lambda: chat_run(
        {"id": PATH_ID, "task": PATH_ID, "topic": PATH_ID, "turns": [PATH_ID]}
    ),
}


def test_the_planted_run_is_inside_the_contract_so_each_planted_case_refuses_on_its_own_path() -> (
    None
):
    """planted_run builds: a run outside the contract would refuse every case that plants it at construction, before the path under test.

    pydantic cuts input_value in the middle, so the planted id would not reach the check below
    and the wrong refusal would pass it.
    """

    assert planted_run([]).source_id == RELATIVE_ID


@pytest.mark.parametrize("refusal", sorted(REFUSALS), ids=sorted(REFUSALS))
def test_a_refusal_names_no_row_id_and_no_key_text(refusal: str) -> None:
    """Each path refuses, and its line carries neither the path-shaped id planted in every text slot, nor its relative form in the id slot, nor the path-shaped key planted in the arguments."""

    with pytest.raises(ValueError) as raised:
        REFUSALS[refusal]()

    line = str(raised.value)
    assert PATH_ID not in line
    assert RELATIVE_ID not in line
    assert PATH_KEY not in line
    assert PLANTED_MODEL not in line


def test_a_position_is_an_int_and_an_id_passed_as_one_is_refused_at_the_helper() -> (
    None
):
    """The place helper takes a row's position alone: an id handed in as the position is refused before it can reach a line, and a position names the row as `row N`."""

    assert placed(2, "turn 0") == "row 2: turn 0"
    assert placed(None, "turn 0") == "turn 0"

    with pytest.raises(TypeError, match="never its id"):
        placed(PATH_ID, "turn 0")


def test_a_row_whose_text_is_no_unicode_is_the_row_s_and_the_planted_sentence_reaches_no_output(
    tmp_path: Path,
) -> None:
    """A lone surrogate after a planted sentence in a row's turn is refused at the contract by place and kind, and the row stands as an unread run under that kind: the survey completes, and the sentence is in none of the six outputs.

    A house refusal once chained pydantic's report, so the sentence stood in a worker's traceback
    as input_value; every house refusal built from a report is raised from no cause now, and the
    worker says the row by its position and its problem by the kind alone.
    """

    rows = rows_of(PINNED, "example-issues")
    planted = issue_row(
        events=[
            {"type": "prompt", "messages": [{"role": "user", "content": PLANTED_TEXT}]}
        ]
    )
    # The options stage the hand-written rows under the folder first; the planted file then takes their place.
    options = options_of(PINNED, "example-issues", tmp_path)
    path = rows_file(PINNED, "example-issues", tmp_path, [planted, *rows[1:]])
    assert PLANTED_SENTENCE.encode() in path.read_bytes()
    options = replace(
        options, source=replace(options.source, entries=(FileEntry(path=str(path)),))
    )

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    (unread,) = [s for s in summaries if s.task_kind == UNREAD_KIND]
    assert re.fullmatch(r"group \d+ row \d+", unread.source_id)
    # The message's text is a union tagged by the value's kind since the cut tool output landed: a text is refused as a text, at the field.
    assert unread.problems == ("turn 0: text: is not valid Unicode",)
    assert funnel.problems == {"turn 0: text: is not valid Unicode": 1}
    for name in OUTPUTS:
        data = (options.out / name).read_bytes()
        assert PLANTED_SENTENCE.encode() not in data, name
        assert b"input_value" not in data, name

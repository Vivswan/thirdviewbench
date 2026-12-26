"""The contracts against their hand-written example records."""

import json
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from thirdviewbench.contracts.audit import AuditRecord
from thirdviewbench.contracts.classify import (
    Classification,
    ClassifyRequest,
    PredicateQuestion,
)
from thirdviewbench.contracts.render import Render
from thirdviewbench.contracts.root import Release, Source, Task
from thirdviewbench.contracts.sessions import SessionsRequest, Turn

DATA = Path(__file__).parent / "data"
TIER = DATA / "root" / "public"
CHOICES = [{"value": "a", "description": "A"}, {"value": "b", "description": "B"}]


def documents(path: Path) -> list[object]:
    """The example records of one file: one per line of a .jsonl, the whole of a .json or a .yaml."""

    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines()]

    if path.suffix == ".yaml":
        return [yaml.safe_load(text)]

    return [json.loads(text)]


@pytest.mark.parametrize(
    ("model", "examples"),
    [
        (SessionsRequest, DATA / "sessions" / "requests.jsonl"),
        (Turn, DATA / "sessions" / "turns.jsonl"),
        (ClassifyRequest, DATA / "classify" / "requests.jsonl"),
        (Classification, DATA / "classify" / "expected.jsonl"),
        (Render, DATA / "render" / "render.jsonl"),
        (AuditRecord, DATA / "audit" / "records.jsonl"),
        (Source, TIER / "sources" / "example-source" / "source.yaml"),
        (
            Task,
            TIER
            / "sources"
            / "example-source"
            / "trajectories"
            / "t-0001"
            / "task.json",
        ),
        (Release, TIER / "releases" / "dev-0001.yaml"),
    ],
    ids=[
        "sessions-requests",
        "turns",
        "classify-requests",
        "classifications",
        "render",
        "audit-records",
        "source",
        "task",
        "release",
    ],
)
def test_example_records_still_parse(model: type[BaseModel], examples: Path) -> None:
    """The test data and the model drift apart silently: every example record must still round-trip through its model."""

    records = documents(examples)

    assert [model.model_validate(record).model_dump() for record in records] == records


@pytest.mark.parametrize(
    "questions",
    [
        [
            {
                "type": "choice",
                "name": "q",
                "instructions": "which",
                "choices": CHOICES[:1],
            }
        ],
        [
            {
                "type": "choice",
                "name": "q",
                "instructions": "which",
                "choices": [*CHOICES, {"value": "a", "description": "again"}],
            }
        ],
        [
            {"type": "predicate", "name": "q", "instructions": "is it"},
            {"type": "predicate", "name": "q", "instructions": "is it again"},
        ],
        [],
        [{"type": "predicate", "name": "__proto__", "instructions": "is it"}],
        [
            {
                "type": "choice",
                "name": "q",
                "instructions": "which",
                "choices": [{"value": "__proto__", "description": "P"}, *CHOICES],
            }
        ],
    ],
    ids=[
        "one-class",
        "class-offered-twice",
        "questions-named-alike",
        "no-questions",
        "question-named-proto",
        "class-named-proto",
    ],
)
def test_request_refuses_what_no_route_can_answer(
    questions: list[dict[str, object]],
) -> None:
    """The contract owns these refusals; the schema carries the counts and the name pattern to the script, which repeats the two repetition checks itself."""

    with pytest.raises(ValidationError):
        ClassifyRequest.model_validate(
            {"state": {"text": "hi"}, "questions": questions}
        )


@pytest.mark.parametrize(
    ("base", "changes"),
    [
        (0, {"failure": {"kind": "status", "status": 503, "message": "503 down"}}),
        (0, {"model": None}),
        (0, {"attempts": 0}),
        (0, {"answers": {}}),
        (4, {"answers": {"kind": {"type": "refusal"}}}),
        (4, {"model": "gpt-6-luna"}),
        (4, {"input_tokens": 150}),
        (4, {"failure": {"kind": "status", "status": None, "message": "503 down"}}),
        (4, {"failure": {"kind": "connection", "status": 503, "message": "down"}}),
    ],
    ids=[
        "a failure beside the answers",
        "no model and no failure",
        "no call counted",
        "an answered request answering nothing",
        "a failed request answering a question and nothing else restored",
        "a failed request naming a model",
        "a failed request counting tokens",
        "a status failure without its status",
        "a connection failure with a status",
    ],
)
def test_a_record_between_answered_and_failed_is_refused(
    base: int, changes: dict[str, object]
) -> None:
    """The schema says each field's type and no more, so a record carrying both a failure and answers, a model or tokens beside a failure, or a status without its kind would pass the worker's Ajv check and confuse every reader."""

    records = (
        (DATA / "classify" / "expected.jsonl").read_text(encoding="utf-8").splitlines()
    )

    with pytest.raises(ValidationError):
        Classification.model_validate({**json.loads(records[base]), **changes})


def test_name_pattern_reads_the_same_in_python_as_in_ajv() -> None:
    """Two engines read one pattern: a name ending in a newline passes here as it does in Ajv, and __proto__ fails in both."""

    assert (
        PredicateQuestion(type="predicate", name="kind\n", instructions="is it").name
        == "kind\n"
    )

    with pytest.raises(ValidationError):
        PredicateQuestion(type="predicate", name="__proto__", instructions="is it")

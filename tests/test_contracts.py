"""The contracts against their hand-written example records."""

import json
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from thirdviewbench.contracts.audit import AuditRecord
from thirdviewbench.contracts.calibration import Report, Unit
from thirdviewbench.contracts.classify import (
    Classification,
    ClassifyRequest,
    PredicateQuestion,
)
from thirdviewbench.contracts.draft import Draft, DraftRequest
from thirdviewbench.contracts.embed import Embedding, EmbedRequest
from thirdviewbench.contracts.render import Render
from thirdviewbench.contracts.root import Release, SessionMeta, Source, Trajectory
from thirdviewbench.contracts.sessions import SessionsRequest, Turn

DATA = Path(__file__).parent / "data"
TIER = DATA / "root" / "public"
# A pointer the contract accepts, which each refusal case below changes in one place.
HUMAN_FACT = {"text": "f", "author": {"kind": "human"}}
MODEL = {"kind": "model", "id": "m", "reasoning": "low"}
DRAFTING = {
    "drafters": [{"id": "m", "reasoning": "low"}],
    "scorer": "s",
    "embedder": "e",
    "thresholds": {"score": 0.5, "similarity": 0.5},
}
POINTER = {
    "session": "a/aaaaaaaaaaaa",
    "queries": [
        {
            "prompt": "p",
            "author": {"kind": "dataset"},
            "rubric": {"facts": [HUMAN_FACT]},
        }
    ],
}
QUERY = POINTER["queries"][0]
MODEL_FACT = {"text": "f", "author": MODEL, "score": 0.5}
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
        (DraftRequest, DATA / "draft" / "requests.jsonl"),
        (Draft, DATA / "draft" / "expected.jsonl"),
        (EmbedRequest, DATA / "embed" / "requests.jsonl"),
        (Embedding, DATA / "embed" / "expected.jsonl"),
        (Render, DATA / "render" / "render.jsonl"),
        (AuditRecord, DATA / "audit" / "records.jsonl"),
        (Unit, DATA / "calibration" / "units.jsonl"),
        (Report, DATA / "calibration" / "report.json"),
        (Source, TIER / "sources" / "example-source" / "source.yaml"),
        (SessionMeta, TIER / "sources" / "example-source" / "sessions.jsonl"),
        (SessionMeta, TIER / "sources" / "chat-source" / "sessions.jsonl"),
        (
            Trajectory,
            TIER / "sources" / "example-source" / "trajectories" / "t-0001.yaml",
        ),
        (
            Trajectory,
            DATA
            / "root"
            / "personal"
            / "sources"
            / "example-source"
            / "trajectories"
            / "t-0002.yaml",
        ),
        (Release, TIER / "releases" / "dev-0001.yaml"),
    ],
    ids=[
        "sessions-requests",
        "turns",
        "classify-requests",
        "classifications",
        "draft-requests",
        "drafts",
        "embed-requests",
        "embeddings",
        "render",
        "audit-records",
        "units",
        "report",
        "source",
        "session-meta",
        "session-meta-chat",
        "trajectory",
        "trajectory-personal",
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
        (0, {"hold": {"reset_at": 2000, "budget": None}}),
        (5, {"failure": {"kind": "status", "status": 429, "message": "429 held"}}),
        (5, {"answers": {"kind": {"type": "refusal"}}}),
        (5, {"model": "gpt-6-luna"}),
        (5, {"input_tokens": 150}),
        (5, {"hold": {"reset_at": 0, "budget": None}}),
        (5, {"hold": {"reset_at": float("inf"), "budget": None}}),
        (5, {"hold": {"reset_at": "5", "budget": None}}),
        (5, {"hold": {"reset_at": True, "budget": None}}),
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
        "a hold beside the answers",
        "a held request failing too",
        "a held request answering a question",
        "a held request naming a model",
        "a held request counting tokens",
        "a hold resetting at no instant",
        "a hold resetting at an endless instant",
        "a hold resetting at a numeral written as text, which Ajv refuses too",
        "a hold resetting at a boolean, which Ajv refuses too",
    ],
)
def test_a_classification_between_the_three_shapes_is_refused(
    base: int, changes: dict[str, object]
) -> None:
    """The contract refuses a record between the three shapes as the schema's oneOf does under Ajv, and a failure's status apart from its kind, which the oneOf leaves to pydantic alone: each case here fails on the Python side whatever Ajv says."""

    records = (
        (DATA / "classify" / "expected.jsonl").read_text(encoding="utf-8").splitlines()
    )

    with pytest.raises(ValidationError):
        Classification.model_validate({**json.loads(records[base]), **changes})


def test_an_audit_record_refuses_a_third_view_without_the_second() -> None:
    """The views are a ladder, find, then text, then both, so no --views writes a third view without the second: the schema says each view's type alone and would take it."""

    line = (
        (DATA / "audit" / "records.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    record = json.loads(line.replace("<root>", "/example"))

    with pytest.raises(ValidationError):
        AuditRecord.model_validate({**record, "second_view": None})


def test_a_draft_builds_by_field_name_as_by_alias() -> None:
    """The wire keys schema and json shadow pydantic's own methods, so the fields are reply_schema and parsed; a Python caller builds by those names, the worker writes the aliases, and both must read as one record."""

    records = (
        (DATA / "draft" / "expected.jsonl").read_text(encoding="utf-8").splitlines()
    )
    request = json.loads(
        (DATA / "draft" / "requests.jsonl").read_text(encoding="utf-8").splitlines()[1]
    )
    by_alias = Draft.model_validate(json.loads(records[1]))

    by_name = Draft(
        id=by_alias.id,
        requested_model=by_alias.requested_model,
        reasoning=None,
        model=by_alias.model,
        text=by_alias.text,
        parsed=by_alias.parsed,
        input_tokens=by_alias.input_tokens,
        output_tokens=by_alias.output_tokens,
        attempts=1,
        failure=None,
        hold=None,
    )

    assert by_name == by_alias
    assert by_name.model_dump() == json.loads(records[1])
    assert (
        DraftRequest(
            id="c-1", messages=request["messages"], reply_schema=request["schema"]
        ).model_dump()
        == DraftRequest.model_validate(request).model_dump()
    )


@pytest.mark.parametrize(
    ("base", "changes"),
    [
        (0, {"model": None}),
        (0, {"text": ""}),
        (5, {"text": "kept"}),
        (5, {"json": {"facts": []}}),
        (5, {"input_tokens": 3}),
        (5, {"failure": {"kind": "shape", "status": 503, "message": "x"}}),
        (7, {"text": "kept"}),
        (7, {"failure": {"kind": "shape", "status": None, "message": "x"}}),
    ],
    ids=[
        "an answered draft without its model",
        "an answered draft without its text",
        "a failed draft keeping its text",
        "a failed draft keeping its JSON",
        "a failed draft counting tokens",
        "a shape failure with a status",
        "a held draft keeping its text",
        "a held draft failing too",
    ],
)
def test_a_draft_between_the_three_shapes_is_refused(
    base: int, changes: dict[str, object]
) -> None:
    """The contract refuses a draft between the three shapes as the emitted schema's oneOf does under Ajv, and a shape failure with a status, which the oneOf leaves to pydantic alone, so each case here fails on the Python side whatever Ajv says of it."""

    records = (
        (DATA / "draft" / "expected.jsonl").read_text(encoding="utf-8").splitlines()
    )

    with pytest.raises(ValidationError):
        Draft.model_validate({**json.loads(records[base]), **changes})


@pytest.mark.parametrize(
    ("base", "changes"),
    [
        (0, {"vector": []}),
        (0, {"input_tokens": None}),
        (2, {"vector": [0.6, 0.8]}),
        (2, {"input_tokens": 8}),
        (2, {"failure": {"kind": "connection", "status": 503, "message": "x"}}),
        (0, {"vector": [0.6, float("nan")]}),
        (0, {"vector": [float("inf"), 0.8]}),
        (0, {"input_tokens": -1}),
        (3, {"vector": [0.6, 0.8]}),
        (3, {"failure": {"kind": "status", "status": 429, "message": "x"}}),
    ],
    ids=[
        "an answered embedding with no vector",
        "an answered embedding with no token count",
        "a failed embedding keeping a vector",
        "a failed embedding counting tokens",
        "a connection failure with a status",
        "a vector carrying NaN",
        "a vector carrying infinity",
        "a negative token count",
        "a held embedding keeping a vector",
        "a held embedding failing too",
    ],
)
def test_an_embedding_between_the_three_shapes_is_refused(
    base: int, changes: dict[str, object]
) -> None:
    """The contract refuses an embedding between the three shapes as the schema's oneOf does under Ajv, and a connection failure with a status, which the oneOf leaves to pydantic alone: each case here fails on the Python side whatever Ajv says."""

    records = (
        (DATA / "embed" / "expected.jsonl").read_text(encoding="utf-8").splitlines()
    )

    with pytest.raises(ValidationError):
        Embedding.model_validate({**json.loads(records[base]), **changes})


def test_name_pattern_reads_the_same_in_python_as_in_ajv() -> None:
    """Two engines read one pattern: a name ending in a newline passes here as it does in Ajv, and __proto__ fails in both."""

    assert (
        PredicateQuestion(type="predicate", name="kind\n", instructions="is it").name
        == "kind\n"
    )

    with pytest.raises(ValidationError):
        PredicateQuestion(type="predicate", name="__proto__", instructions="is it")


@pytest.mark.parametrize(
    ("change", "where", "message"),
    [
        ({"tokens": -1}, ("tokens",), "Input should be greater than or equal to 0"),
        ({"user_turns": 3}, (), "Value error, user_turns 3 exceeds turns 2"),
    ],
    ids=["a negative count", "more user turns than turns"],
)
def test_the_session_line_contract_refuses_at_construction(
    change: dict[str, object], where: tuple[object, ...], message: str
) -> None:
    """A session line with a negative count, or more user turns than turns, cannot be built, so no later reader meets one."""

    line = {
        "session": "aaaaaaaaaaaa",
        "upstream_id": "s",
        "tokens": 1,
        "turns": 2,
        "user_turns": 1,
    }

    with pytest.raises(ValidationError) as refusal:
        SessionMeta.model_validate({**line, **change})

    first = refusal.value.errors()[0]
    assert (first["loc"], first["msg"]) == (where, message)


@pytest.mark.parametrize(
    ("change", "where", "message"),
    [
        (
            {"haystack": [{"ref": "a/aaaaaaaaaaaa", "kind": "similar"}]},
            (),
            "Value error, haystack a/aaaaaaaaaaaa is the trajectory's own session",
        ),
        (
            {
                "haystack": [
                    {"ref": "a/bbbbbbbbbbbb", "kind": "similar"},
                    {"ref": "a/bbbbbbbbbbbb", "kind": "subagent"},
                ]
            },
            (),
            "Value error, haystack a/bbbbbbbbbbbb is listed twice",
        ),
        (
            {"queries": [{**QUERY, "author": "dataset"}]},
            ("queries", 0, "author"),
            "Input should be a valid dictionary or object to extract fields from",
        ),
        (
            {"queries": [{**QUERY, "author": {"kind": "model", "id": "m"}}]},
            ("queries", 0, "author", "model", "reasoning"),
            "Field required",
        ),
        (
            {"queries": []},
            ("queries",),
            "List should have at least 1 item after validation, not 0",
        ),
        (
            {"queries": [{**QUERY, "score": 0.5}]},
            ("queries", 0),
            "Value error, a query from the dataset or a human has no score",
        ),
        (
            {"queries": [{**QUERY, "score": None}]},
            ("queries", 0),
            "Value error, a query from the dataset or a human has no score",
        ),
        (
            {"queries": [{**QUERY, "author": MODEL}], "drafting": DRAFTING},
            ("queries", 0),
            "Value error, a query a model drafted carries its score",
        ),
        (
            {
                "queries": [{**QUERY, "author": MODEL, "score": None}],
                "drafting": DRAFTING,
            },
            ("queries", 0),
            "Value error, a query a model drafted carries its score",
        ),
        (
            {
                "queries": [
                    {**QUERY, "rubric": {"facts": [{**HUMAN_FACT, "score": 0.5}]}}
                ]
            },
            ("queries", 0, "rubric", "facts", 0),
            "Value error, a fact from the dataset or a human has no score",
        ),
        (
            {
                "queries": [
                    {**QUERY, "rubric": {"facts": [{**HUMAN_FACT, "score": None}]}}
                ]
            },
            ("queries", 0, "rubric", "facts", 0),
            "Value error, a fact from the dataset or a human has no score",
        ),
        (
            {
                "queries": [
                    {**QUERY, "rubric": {"facts": [{"text": "f", "author": MODEL}]}}
                ],
                "drafting": DRAFTING,
            },
            ("queries", 0, "rubric", "facts", 0),
            "Value error, a fact a model drafted carries its score",
        ),
        (
            {
                "queries": [
                    {**QUERY, "rubric": {"facts": [{**MODEL_FACT, "score": None}]}}
                ],
                "drafting": DRAFTING,
            },
            ("queries", 0, "rubric", "facts", 0),
            "Value error, a fact a model drafted carries its score",
        ),
        (
            {"queries": [{**QUERY, "author": MODEL, "score": 0.5}]},
            (),
            "Value error, a trajectory with a model-drafted query or fact carries its drafting record",
        ),
        (
            {"queries": [{**QUERY, "author": MODEL, "score": 0.5}], "drafting": None},
            (),
            "Value error, a trajectory with a model-drafted query or fact carries its drafting record",
        ),
        (
            {"queries": [{**QUERY, "rubric": {"facts": [MODEL_FACT]}}]},
            (),
            "Value error, a trajectory with a model-drafted query or fact carries its drafting record",
        ),
        (
            {"drafting": DRAFTING},
            (),
            "Value error, a trajectory with no model-drafted text has no drafting record",
        ),
        (
            {"drafting": None},
            (),
            "Value error, a trajectory with no model-drafted text has no drafting record",
        ),
        (
            {
                "queries": [{**QUERY, "author": {**MODEL, "id": "x"}, "score": 0.5}],
                "drafting": DRAFTING,
            },
            (),
            "Value error, queries[0] names the drafter x, which the drafting record lacks",
        ),
        (
            {
                "queries": [
                    {**QUERY, "rubric": {"facts": [{**MODEL_FACT, "score": 0.2}]}}
                ],
                "drafting": DRAFTING,
            },
            (),
            "Value error, queries[0].rubric.facts[0] scores 0.2 under the drafting threshold 0.5",
        ),
        (
            {
                "queries": [{**QUERY, "author": MODEL, "score": 0.5}],
                "drafting": {**DRAFTING, "drafters": []},
            },
            ("drafting", "drafters"),
            "List should have at least 1 item after validation, not 0",
        ),
    ],
    ids=[
        "its own session in the haystack",
        "a session listed twice",
        "an author as a bare string",
        "a model author without a reasoning effort",
        "no query",
        "a dataset query with a score",
        "a dataset query with a null score",
        "a model query without a score key",
        "a model query with a null score",
        "a human fact with a score",
        "a human fact with a null score",
        "a model fact without a score key",
        "a model fact with a null score",
        "a drafted query without a drafting record",
        "a drafted query with a null drafting record",
        "a human query with a drafted fact and no record",
        "an undrafted pointer with a drafting record",
        "an undrafted pointer with a null drafting record",
        "a drafter the record lacks",
        "a fact scored under the threshold",
        "a drafting record with no drafter",
    ],
)
def test_the_pointer_contract_refuses_at_construction(
    change: dict[str, object], where: tuple[object, ...], message: str
) -> None:
    """A pointer outside the contract cannot be built at all, so no later reader meets one.

    Outside it: its own session or a repeat in the haystack, an author as a magic string, a score or a
    drafting key where none belongs or none where one is due, a drafter the record lacks, a score under the
    record's floor, or no query.
    """

    with pytest.raises(ValidationError) as refusal:
        Trajectory.model_validate({**POINTER, **change})

    first = refusal.value.errors()[0]
    assert (first["loc"], first["msg"]) == (where, message)


def test_a_pointer_written_back_omits_the_keys_it_never_had() -> None:
    """The score and drafting keys are present exactly where they apply, so a dump must leave them out where the file did, or a round trip would add null keys the contract refuses."""

    assert Trajectory.model_validate(POINTER).model_dump() == POINTER


def test_the_release_schema_closes_its_trajectory_map() -> None:
    """Ajv reads patternProperties as a shape for the keys that match and lets any other key through, so the emitted map says additionalProperties false beside the key pattern, as the contract refuses a key outside it here."""

    trajectories = Release.model_json_schema()["properties"]["trajectories"]

    assert trajectories["additionalProperties"] is False
    assert list(trajectories["patternProperties"]) == ["^[a-z0-9][a-z0-9._-]*$"]

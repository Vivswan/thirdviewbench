"""The contracts against their hand-written example records: every example parses, and each record shape refuses at construction what no route can answer.

Here: the three request shapes, the two patterns under pydantic and the emitted schema, the session line, the pointer, a
versioned model's closed keys, a failure's fixed words, the model id, the hand tier files, the stamps and
ids. The tier file's contracts are test_contracts_tier_file.py's and the survey's
test_contracts_survey.py's.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from helpers.contracts import DATA, DRAFTING, SURVEY
from helpers.root import TASK
from pydantic import BaseModel

from thirdviewbench.contracts.audit import AuditRecord, Counts, Voided
from thirdviewbench.contracts.calibration import Report, Unit
from thirdviewbench.contracts.classify import (
    Classification,
    ClassifyRequest,
    Failure,
    PredicateQuestion,
)
from thirdviewbench.contracts.claude_code import CLAUDE_CODE_MARKERS, ClaudeCodeMarkers
from thirdviewbench.contracts.draft import (
    Draft,
    DraftFailure,
    DraftRequest,
    opening_of,
)
from thirdviewbench.contracts.embed import Embedding, EmbedRequest
from thirdviewbench.contracts.emit import AJV_NON_BLANK, for_ajv
from thirdviewbench.contracts.harness import HarnessContext, HarnessRequest
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.render import Render
from thirdviewbench.contracts.root import (
    DATE_TIME_FORM,
    Embedder,
    FormReason,
    ModelRef,
    Profile,
    ReaderBase,
    Source,
    Trajectory,
)
from thirdviewbench.contracts.score import ScoreFile
from thirdviewbench.contracts.sessions import (
    READER_RULE,
    UUID_FORM,
    SessionsRequest,
    Tail,
    Turn,
    lowercase_uuid,
)
from thirdviewbench.contracts.store import SessionRow, TierFile
from thirdviewbench.contracts.survey.funnel import Funnel, Lengths, Reach
from thirdviewbench.contracts.survey.shortlist import Shortlist
from thirdviewbench.contracts.survey.summary import HandCheckRun, RunSummary
from thirdviewbench.contracts.survey.tiers import TiersFile
from thirdviewbench.contracts.tune.inputs import Vocabulary
from thirdviewbench.contracts.votes import StoreHeader, Vote
from thirdviewbench.data.build.draft.records import READ_BACK
from thirdviewbench.data.build.draft.records import Report as DraftReport
from thirdviewbench.readers.strict_yaml import parsed, refusal, validated
from thirdviewbench.workers import GATEWAY

# The worker records' examples, which the gateway's tests own and read from its member.
WORKER_DATA = GATEWAY / "tests" / "data"

TIER = DATA / "root" / "store" / "data" / "public"


PROFILES_TIER = DATA / "root" / "profiles" / "public"


# A pointer the contract accepts, which each refusal case below changes in one place.
HUMAN_FACT = {"text": "f", "author": {"kind": "human"}}


MODEL = {"kind": "model", "id": "m", "reasoning": "low", "scores": {"s": 0.5}}


POINTER = {
    "session": f"a/{'a' * 64}",
    "queries": [
        {
            "prompt": "p",
            "kind": "normal",
            "author": {"kind": "dataset"},
            "facts": [HUMAN_FACT],
        }
    ],
}


QUERY = POINTER["queries"][0]


MODEL_FACT = {"text": "f", "author": MODEL}


CHOICES = [{"value": "a", "description": "A"}, {"value": "b", "description": "B"}]


def documents(path: Path) -> list[object]:
    """The example records of one file: one per line of a .jsonl, the whole of a .json or a .yaml."""

    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines()]

    if path.suffix == ".yaml":
        return [yaml.safe_load(text)]

    return [json.loads(text)]


def refusals(refused: RefusalError) -> list[tuple[tuple[str | int, ...], str]]:
    """The places and kinds of the refusal's errors, in the validator's order."""

    assert refused.error is not None

    return [(error["loc"], error["type"]) for error in refused.error.errors()]


@pytest.mark.parametrize(
    ("questions", "refusal"),
    [
        (
            [
                {
                    "type": "choice",
                    "name": "q",
                    "instructions": "which",
                    "choices": CHOICES[:1],
                }
            ],
            [(("questions", 0, "choice", "choices"), "too_short")],
        ),
        (
            [
                {
                    "type": "choice",
                    "name": "q",
                    "instructions": "which",
                    "choices": [*CHOICES, {"value": "a", "description": "again"}],
                }
            ],
            [(("questions", 0, "choice", "choices"), "value_error")],
        ),
        (
            [
                {"type": "predicate", "name": "q", "instructions": "is it"},
                {"type": "predicate", "name": "q", "instructions": "is it again"},
            ],
            [(("questions",), "value_error")],
        ),
        ([], [(("questions",), "too_short")]),
        (
            [{"type": "predicate", "name": "__proto__", "instructions": "is it"}],
            [(("questions", 0, "predicate", "name"), "string_pattern_mismatch")],
        ),
        (
            [
                {
                    "type": "choice",
                    "name": "q",
                    "instructions": "which",
                    "choices": [{"value": "__proto__", "description": "P"}, *CHOICES],
                }
            ],
            [
                (
                    ("questions", 0, "choice", "choices", 0, "value"),
                    "string_pattern_mismatch",
                )
            ],
        ),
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
    refusal: list[tuple[tuple[str | int, ...], str]],
) -> None:
    """The contract owns these refusals; the schema carries the counts and the name pattern to the script, which repeats the two repetition checks itself.

    Each case names its refusal's places and kinds, so a field missing from a hand-typed dict
    never passes as the rule's refusal.
    """

    with pytest.raises(RefusalError) as refused:
        ClassifyRequest.model_validate(
            {"state": {"text": "hi"}, "questions": questions}
        )

    assert refusals(refused.value) == refusal


@pytest.mark.parametrize(
    ("base", "changes", "refusal"),
    [
        (
            0,
            {
                "failure": {
                    "kind": "status",
                    "status": 503,
                    "retry_after": None,
                    "message": "the route answered with an HTTP status",
                }
            },
            [((), "value_error")],
        ),
        (0, {"model": None}, [((), "value_error")]),
        (0, {"attempts": 0}, [(("attempts",), "greater_than_equal")]),
        (0, {"answers": {}}, [((), "value_error")]),
        (2, {"answers": {"kind": {"type": "refusal"}}}, [((), "value_error")]),
        (2, {"model": "example-model"}, [((), "value_error")]),
        (2, {"input_tokens": 150}, [((), "value_error")]),
        (
            2,
            {
                "failure": {
                    "kind": "status",
                    "status": None,
                    "retry_after": None,
                    "message": "the route answered with an HTTP status",
                }
            },
            [(("failure",), "value_error")],
        ),
        (
            2,
            {
                "failure": {
                    "kind": "connection",
                    "status": 503,
                    "retry_after": None,
                    "message": "the connection failed",
                }
            },
            [(("failure",), "value_error")],
        ),
        (
            2,
            {
                "failure": {
                    "kind": "not_json",
                    "status": 404,
                    "retry_after": None,
                    "message": "the reply is not JSON",
                }
            },
            [(("failure",), "value_error")],
        ),
        (0, {"hold": {"reset_at": 2000}}, [((), "value_error")]),
        (
            3,
            {
                "failure": {
                    "kind": "status",
                    "status": 429,
                    "retry_after": None,
                    "message": "the route answered with an HTTP status",
                }
            },
            [((), "value_error")],
        ),
        (3, {"answers": {"kind": {"type": "refusal"}}}, [((), "value_error")]),
        (3, {"model": "example-model"}, [((), "value_error")]),
        (3, {"input_tokens": 150}, [((), "value_error")]),
        (
            3,
            {"hold": {"reset_at": 0}},
            [
                (("hold", "reset_at", "constrained-int"), "greater_than"),
                (("hold", "reset_at", "constrained-float"), "greater_than"),
            ],
        ),
        (
            3,
            {"hold": {"reset_at": float("inf")}},
            [
                (("hold", "reset_at", "constrained-int"), "int_type"),
                (("hold", "reset_at", "constrained-float"), "finite_number"),
            ],
        ),
        (
            3,
            {"hold": {"reset_at": "5"}},
            [
                (("hold", "reset_at", "constrained-int"), "int_type"),
                (("hold", "reset_at", "constrained-float"), "float_type"),
            ],
        ),
        (
            3,
            {"hold": {"reset_at": True}},
            [
                (("hold", "reset_at", "constrained-int"), "int_type"),
                (("hold", "reset_at", "constrained-float"), "float_type"),
            ],
        ),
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
        "a reply the worker could not use with a status",
        "a hold beside the answers",
        "a held request failing too",
        "a held request answering a question",
        "a held request naming a model",
        "a held request counting tokens",
        "a hold resetting at no instant",
        "a hold resetting at an endless instant",
        "a hold resetting at a numeral written as text",
        "a hold resetting at a boolean",
    ],
)
def test_a_classification_between_the_three_shapes_is_refused(
    base: int,
    changes: dict[str, object],
    refusal: list[tuple[tuple[str | int, ...], str]],
) -> None:
    """The contract refuses a record between the three shapes and a failure's status apart from its kind, each at construction: one_shape and the failure's validators are the only guards of these invariants.

    Each case names its refusal's places and kinds, so a field a record gains tomorrow and a
    hand-typed dict lacks reads as missing in its place and never passes as the rule's refusal.
    """

    records = (
        (DATA / "classify" / "expected.jsonl").read_text(encoding="utf-8").splitlines()
    )

    with pytest.raises(RefusalError) as refused:
        Classification.model_validate({**json.loads(records[base]), **changes})

    assert refusals(refused.value) == refusal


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
    ("base", "changes", "refusal"),
    [
        (0, {"model": None}, [((), "value_error")]),
        (0, {"text": ""}, [((), "value_error")]),
        (5, {"text": "kept"}, [((), "value_error")]),
        (5, {"json": {"facts": []}}, [((), "value_error")]),
        (5, {"input_tokens": 3}, [((), "value_error")]),
        (
            5,
            {
                "failure": {
                    "kind": "shape",
                    "status": 503,
                    "retry_after": None,
                    "message": "the reply is not JSON",
                    "reply_bytes": 11,
                    "opening": "a letter",
                }
            },
            [(("failure",), "value_error")],
        ),
        (7, {"text": "kept"}, [((), "value_error")]),
        (
            7,
            {
                "failure": {
                    "kind": "shape",
                    "status": None,
                    "retry_after": None,
                    "message": "the reply is not JSON",
                    "reply_bytes": 11,
                    "opening": "a letter",
                }
            },
            [((), "value_error")],
        ),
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
    base: int,
    changes: dict[str, object],
    refusal: list[tuple[tuple[str | int, ...], str]],
) -> None:
    """The contract refuses a draft between the three shapes and a shape failure with a status, each at construction: one_shape and the failure's validators are the only guards of these invariants.

    Each case names its refusal's places and kinds, so a field a record gains tomorrow and a
    hand-typed dict lacks reads as missing in its place and never passes as the rule's refusal.
    """

    records = (
        (DATA / "draft" / "expected.jsonl").read_text(encoding="utf-8").splitlines()
    )

    with pytest.raises(RefusalError) as refused:
        Draft.model_validate({**json.loads(records[base]), **changes})

    assert refusals(refused.value) == refusal


@pytest.mark.parametrize(
    ("base", "changes", "refusal"),
    [
        (0, {"vectors": []}, [((), "value_error")]),
        (2, {"vectors": [[0.6, 0.8]]}, [((), "value_error")]),
        (2, {"input_tokens": 8}, [((), "value_error")]),
        (
            2,
            {
                "failure": {
                    "kind": "connection",
                    "status": 503,
                    "retry_after": None,
                    "message": "the connection failed",
                }
            },
            [(("failure",), "value_error")],
        ),
        (
            0,
            {"vectors": [[0.6, float("nan")]]},
            [
                (("vectors", 0, 1, "int"), "int_type"),
                (("vectors", 0, 1, "float"), "finite_number"),
            ],
        ),
        (
            0,
            {"vectors": [[float("inf"), 0.8]]},
            [
                (("vectors", 0, 0, "int"), "int_type"),
                (("vectors", 0, 0, "float"), "finite_number"),
            ],
        ),
        (0, {"input_tokens": -1}, [(("input_tokens",), "greater_than_equal")]),
        (0, {"vectors": [[]]}, [(("vectors", 0), "too_short")]),
        (3, {"vectors": [[0.6, 0.8]]}, [((), "value_error")]),
        (
            3,
            {
                "failure": {
                    "kind": "status",
                    "status": 429,
                    "retry_after": None,
                    "message": "the route answered with an HTTP status",
                }
            },
            [((), "value_error")],
        ),
    ],
    ids=[
        "an answered embedding with no vector",
        "a failed embedding keeping a vector",
        "a failed embedding counting tokens",
        "a connection failure with a status",
        "a vector carrying NaN",
        "a vector carrying infinity",
        "a negative token count",
        "an answered embedding with an empty vector",
        "a held embedding keeping a vector",
        "a held embedding failing too",
    ],
)
def test_an_embedding_between_the_three_shapes_is_refused(
    base: int,
    changes: dict[str, object],
    refusal: list[tuple[tuple[str | int, ...], str]],
) -> None:
    """The contract refuses an embedding between the three shapes and a connection failure with a status, each at construction: one_shape and the failure's validators are the only guards of these invariants.

    Each case names its refusal's places and kinds, so a field a record gains tomorrow and a
    hand-typed dict lacks reads as missing in its place and never passes as the rule's refusal.
    """

    records = (
        (DATA / "embed" / "expected.jsonl").read_text(encoding="utf-8").splitlines()
    )

    with pytest.raises(RefusalError) as refused:
        Embedding.model_validate({**json.loads(records[base]), **changes})

    assert refusals(refused.value) == refusal


def test_a_question_name_may_end_in_a_newline_and_is_never_proto() -> None:
    """The name is any non-empty text but __proto__ alone, the key a JSON Schema validator drops from declared keys: a name ending in a newline passes whole, and __proto__ fails on the name's pattern, by place and kind."""

    assert (
        PredicateQuestion(type="predicate", name="kind\n", instructions="is it").name
        == "kind\n"
    )

    with pytest.raises(RefusalError) as refused:
        PredicateQuestion(type="predicate", name="__proto__", instructions="is it")

    assert refusals(refused.value) == [(("name",), "string_pattern_mismatch")]


@pytest.mark.parametrize(
    ("text", "accepted"),
    [
        ("\ufeff", True),
        ("\u001c", True),
        ("\x85", False),
        ("\xa0", False),
        (" ", False),
    ],
    ids=["U+FEFF", "U+001C", "U+0085", "U+00A0", "a space"],
)
def test_the_non_blank_pattern_reads_the_same_under_pydantic_and_the_emitted_schema(
    text: str, accepted: bool
) -> None:
    """The emitted schema spells the non-blank pattern as the code points the contract's engine means, so Ajv's verdict on an emitted NonEmpty, the markers' continuation prefix here, is pydantic's over every NonEmpty.

    JavaScript's whitespace class holds U+FEFF and lacks U+0085 where pydantic's engine reads
    Unicode's White_Space, so under the contract's own spelling a text of U+FEFF alone passed the
    contract and a worker refused it before the route. The spelled pattern reads the same under
    Python's re, which this checks beside the contract; a refused text is refused on the
    prefix's pattern, by place and kind.
    """

    schema = for_ajv(ClaudeCodeMarkers.model_json_schema())
    pattern = schema["properties"]["continuation_prefix"]["pattern"]
    markers = {**CLAUDE_CODE_MARKERS.model_dump(), "continuation_prefix": text}

    assert pattern == AJV_NON_BLANK
    assert (re.search(pattern, text) is not None) == accepted
    if accepted:
        assert ClaudeCodeMarkers.model_validate(markers).continuation_prefix == text
        return

    with pytest.raises(RefusalError) as refused:
        ClaudeCodeMarkers.model_validate(markers)

    assert refusals(refused.value) == [
        (("continuation_prefix",), "string_pattern_mismatch")
    ]


@pytest.mark.parametrize(
    ("change", "where", "message"),
    [
        ({"tokens": -1}, ("tokens",), "Input should be greater than or equal to 0"),
        ({"human_turns": 5}, (), "Value error, exceeds turns"),
        (
            {"human_turns": 3},
            (),
            "Value error, is not the count of human turns among the messages",
        ),
        ({"task_kind": None}, ("task_kind",), "Input should be a valid string"),
        (
            {"domain": "history"},
            ("domain",),
            "Input should be 'ml', 'cs', 'physics', 'chemistry' or 'biology'",
        ),
        (
            {"repo_sha256": "example-repo"},
            ("repo_sha256",),
            "String should match pattern '^[0-9a-f]{64}$'",
        ),
        (
            {"session_sha256": TASK.session_sha256[:12]},
            ("session_sha256",),
            "String should match pattern '^[0-9a-f]{64}$'",
        ),
    ],
    ids=[
        "a negative count",
        "more human turns than turns",
        "human turns other than the human turns among the messages",
        "a null task kind",
        "a domain outside the five",
        "a repository hash outside the 64 hex digits",
        "a session hash cut to 12 hex digits",
    ],
)
def test_the_session_row_contract_refuses_at_construction(
    change: dict[str, object], where: tuple[object, ...], message: str
) -> None:
    """A session row outside its contract cannot be built at all, so no later reader meets one.

    Outside it: a negative count, more human turns than turns, human turns other than the
    messages' human turns, a null task kind, a domain outside the five, a repository hash outside
    its 64 hex digits, a session hash cut short.
    """

    with pytest.raises(RefusalError) as refusal:
        SessionRow.model_validate({**TASK.model_dump(), **change})

    first = refusal.value.error.errors()[0]
    assert (first["loc"], first["msg"]) == (where, message)


@pytest.mark.parametrize(
    ("change", "where", "message"),
    [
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
            {
                "queries": [
                    {**QUERY, "author": {"kind": "dataset", "scores": {"s": 0.5}}}
                ]
            },
            ("queries", 0, "author", "dataset", "scores"),
            "Extra inputs are not permitted",
        ),
        (
            {
                "queries": [
                    {
                        **QUERY,
                        "author": {"kind": "model", "id": "m", "reasoning": "low"},
                    }
                ]
            },
            ("queries", 0, "author", "model", "scores"),
            "Field required",
        ),
        (
            {"queries": [{**QUERY, "author": {**MODEL, "scores": {}}}]},
            ("queries", 0, "author", "model", "scores"),
            "Dictionary should have at least 1 item after validation, not 0",
        ),
        (
            {"queries": [{**QUERY, "author": {**MODEL, "scores": {"s": None}}}]},
            ("queries", 0, "author", "model", "scores", "s"),
            "Input should be a valid number",
        ),
        (
            {"queries": [{**QUERY, "author": {**MODEL, "scores": {"s": 1.5}}}]},
            ("queries", 0, "author", "model", "scores", "s"),
            "Input should be less than or equal to 1",
        ),
        (
            {
                "queries": [
                    {
                        **QUERY,
                        "facts": [
                            {
                                "text": "f",
                                "author": {"kind": "human", "scores": {"s": 0.5}},
                            }
                        ],
                    }
                ]
            },
            ("queries", 0, "facts", 0, "author", "human", "scores"),
            "Extra inputs are not permitted",
        ),
        (
            {
                "queries": [
                    {
                        **QUERY,
                        "facts": [
                            {
                                "text": "f",
                                "author": {
                                    "kind": "model",
                                    "id": "m",
                                    "reasoning": "low",
                                },
                            }
                        ],
                    }
                ]
            },
            ("queries", 0, "facts", 0, "author", "model", "scores"),
            "Field required",
        ),
        (
            {
                "queries": [
                    {
                        "prompt": "p",
                        "author": {"kind": "dataset"},
                        "facts": [HUMAN_FACT],
                    }
                ]
            },
            ("queries", 0, "kind"),
            "Field required",
        ),
        (
            {"queries": [{**QUERY, "kind": "fact"}]},
            ("queries", 0, "kind"),
            "Input should be 'normal' or 'full_detail'",
        ),
        (
            {"drafting": DRAFTING},
            ("drafting",),
            "Extra inputs are not permitted",
        ),
    ],
    ids=[
        "an author as a bare string",
        "a model author without a reasoning effort",
        "no query",
        "a dataset query with scores",
        "a model query without scores",
        "a model query with no score entry",
        "a model query with a null score",
        "a model query with a score above one",
        "a human fact with scores",
        "a model fact without scores",
        "a query without its kind",
        "a query of a fact's kind",
        "a pointer with a drafting record",
    ],
)
def test_the_pointer_contract_refuses_at_construction(
    change: dict[str, object], where: tuple[object, ...], message: str
) -> None:
    """A pointer outside the contract cannot be built at all, so no later reader meets one.

    Outside it: an author as a magic string, scores on the dataset's or a person's text, a model's text
    without its scores or with none, a query without its kind or of a fact's, a drafting record on the
    pointer, or no query. The dataset's and a person's text has no scores field at all, so each refusal is
    the contract's shape, never a rule's sentence.
    """

    with pytest.raises(RefusalError) as refusal:
        Trajectory.model_validate({**POINTER, **change})

    first = refusal.value.error.errors()[0]
    assert (first["loc"], first["msg"]) == (where, message)


def test_a_pointer_written_back_is_what_was_written() -> None:
    """A pointer dumps as the file had it, so a round trip reads back what was written."""

    assert Trajectory.model_validate(POINTER).model_dump() == POINTER


@pytest.mark.parametrize(
    ("model", "figures"),
    [(Failure, {}), (DraftFailure, {"reply_bytes": None, "opening": None})],
    ids=["classify", "draft"],
)
def test_a_retry_after_rides_on_a_status_failure_alone_under_both_shapes(
    model: type[BaseModel], figures: dict[str, None]
) -> None:
    """The one rule both failure shapes share: a Retry-After on a connection failure is refused by the classify shape and the draft shape alike, and a status failure carries it."""

    connection = {
        "kind": "connection",
        "status": None,
        "retry_after": 1.5,
        "message": "the connection failed",
        **figures,
    }
    status = {**connection, "kind": "status", "status": 429}
    status["message"] = "the route answered with an HTTP status"

    with pytest.raises(RefusalError) as refused:
        model.model_validate(connection)
    assert (
        "a Retry-After rides on a status failure alone"
        in (refused.value.error.errors()[0]["msg"])
    )
    assert model.model_validate(status).retry_after == 1.5


@pytest.mark.parametrize(
    ("model", "kind", "status", "message", "figures", "refusal"),
    [
        (Failure, "status", 503, "HTTP 503", {}, [(("message",), "literal_error")]),
        (
            Failure,
            "not_json",
            None,
            "the reply is a refusal",
            {},
            [((), "value_error")],
        ),
        (
            Failure,
            "empty_content",
            None,
            "the connection failed",
            {},
            [((), "value_error")],
        ),
        (
            DraftFailure,
            "shape",
            None,
            "the route answered outside its shape",
            {"reply_bytes": 0, "opening": "nothing"},
            [((), "value_error")],
        ),
        (
            DraftFailure,
            "timeout",
            None,
            "the call timed out: 30 s",
            {"reply_bytes": None, "opening": None},
            [(("message",), "literal_error")],
        ),
    ],
    ids=[
        "a status with the figure in its words",
        "the draft's refusal words under a classify kind",
        "another kind's words",
        "the classify route's words under the draft's shape kind",
        "words with a detail after them",
    ],
)
def test_a_failure_carries_its_kinds_fixed_words_alone(
    model: type[BaseModel],
    kind: str,
    status: int | None,
    message: str,
    figures: dict[str, object],
    refusal: list[tuple[tuple[str | int, ...], str]],
) -> None:
    """A failure's message is a member of the closed set and among its kind's: a figure, a detail or another kind's words is refused, so no record carries a reply's text under any kind.

    Each case names its refusal's places and kinds, so a field missing from a hand-typed dict
    never passes as the rule's refusal.
    """

    with pytest.raises(RefusalError) as refused:
        model.model_validate(
            {
                "kind": kind,
                "status": status,
                "retry_after": None,
                "message": message,
                **figures,
            }
        )

    assert refusals(refused.value) == refusal


@pytest.mark.parametrize(
    ("kind", "status", "message", "reply_bytes", "opening", "refusal"),
    [
        ("shape", None, "the reply is not JSON", None, None, [((), "value_error")]),
        ("shape", None, "the reply is not JSON", 11, None, [((), "value_error")]),
        (
            "shape",
            None,
            "the reply is not JSON",
            None,
            "a letter",
            [((), "value_error")],
        ),
        (
            "status",
            503,
            "the route answered with an HTTP status",
            11,
            "a letter",
            [((), "value_error")],
        ),
        ("timeout", None, "the call timed out", 0, None, [((), "value_error")]),
        (
            "shape",
            None,
            "the reply is not JSON",
            -1,
            "a letter",
            [(("reply_bytes",), "greater_than_equal")],
        ),
        (
            "shape",
            None,
            "the reply is not JSON",
            11,
            "a sentence",
            [(("opening",), "literal_error")],
        ),
    ],
    ids=[
        "a shape failure with no figures",
        "a shape failure with the bytes alone",
        "a shape failure with the opening alone",
        "a status failure with the figures",
        "a timeout with a byte count",
        "a negative byte count",
        "an opening outside the closed set",
    ],
)
def test_a_shape_failure_carries_the_replies_figures_and_a_transport_failure_none(
    kind: str,
    status: int | None,
    message: str,
    reply_bytes: object,
    opening: object,
    refusal: list[tuple[tuple[str | int, ...], str]],
) -> None:
    """The reply's byte count and opening ride on the shape kind together, and on no other kind: a reply that never came has no figures, and a reply that came is never without them, so a line can always say what came back.

    The opening is a member of the closed set, so no word of the reply reaches the record under
    that name.

    Each case names its refusal's places and kinds, so a field missing from a hand-typed dict
    never passes as the rule's refusal.
    """

    with pytest.raises(RefusalError) as refused:
        DraftFailure.model_validate(
            {
                "kind": kind,
                "status": status,
                "retry_after": None,
                "message": message,
                "reply_bytes": reply_bytes,
                "opening": opening,
            }
        )

    assert refusals(refused.value) == refusal


def test_a_shape_failures_words_say_the_byte_count_and_the_opening_and_a_status_failures_the_status_alone() -> (
    None
):
    """What a failure says of itself on a line: a shape failure's fixed words with the reply's bytes and what it opens with, a status failure's HTTP and the figure; neither a byte of a reply."""

    not_json = DraftFailure(
        kind="shape",
        status=None,
        retry_after=None,
        message="the reply is not JSON",
        reply_bytes=11,
        opening="a letter",
    )
    unavailable = DraftFailure(
        kind="status",
        status=503,
        retry_after=None,
        message="the route answered with an HTTP status",
        reply_bytes=None,
        opening=None,
    )

    assert (not_json.words, unavailable.words) == (
        "the reply is not JSON, 11 byte(s), opening with a letter",
        "HTTP 503",
    )


@pytest.mark.parametrize(
    ("text", "opening"),
    [
        ("", "nothing"),
        (" \n\t", "nothing"),
        ('\n{"1": {"grounded": 0.9}', "a brace"),
        ("[1, 2", "a bracket"),
        ('"quoted', "a quote"),
        ("'quoted", "a quote"),
        ("```json\n{}\n```", "a fence"),
        ("<html>", "an angle bracket"),
        ("42 answers", "a digit"),
        ("Sorry, I cannot score these.", "a letter"),
        ("\u00e9t\u00e9", "a letter"),
        ("\x00x", "a control character"),
        ("\ufeff{}", "a control character"),
        ("- item", "punctuation"),
        ("# heading", "punctuation"),
    ],
    ids=[
        "no text",
        "whitespace alone",
        "an object after a newline",
        "an array",
        "a double quote",
        "a single quote",
        "a fenced block",
        "markup",
        "a number",
        "a sentence",
        "a letter outside ASCII",
        "a NUL",
        "a byte order mark, a format character",
        "a list marker",
        "a heading marker",
    ],
)
def test_a_replies_opening_is_the_class_of_its_first_character_after_whitespace(
    text: str, opening: str
) -> None:
    """The opening tells truncated JSON (a brace), a fenced block the unwrap did not take, markup and a sentence apart by one character's class after the leading whitespace, and says nothing of the character itself."""

    assert opening_of(text) == opening


@pytest.mark.parametrize(
    ("record", "fields", "where"),
    [
        (ModelRef, {"id": "a model", "reasoning": "medium"}, ("id",)),
        (Embedder, {"endpoint": "example", "model": "tab\there"}, ("model",)),
        (Embedder, {"endpoint": "example", "model": ""}, ("model",)),
        (Embedder, {"endpoint": "not a group", "model": "m"}, ("endpoint",)),
        (
            EmbedRequest,
            {"id": "e", "texts": ["t"], "model": "Example Model (Max)"},
            ("model",),
        ),
        (
            Embedding,
            {
                "id": "e",
                "requested_model": "tab\there",
                "vectors": [[0.6, 0.8]],
                "input_tokens": 1,
                "attempts": 1,
                "failure": None,
                "hold": None,
            },
            ("requested_model",),
        ),
        (
            DraftRequest,
            {
                "id": "d",
                "model": "Example Model (Max)",
                "messages": [{"role": "user", "content": "hi"}],
            },
            ("model",),
        ),
        (
            Draft,
            {
                "id": "d",
                "requested_model": "a model",
                "reasoning": None,
                "model": "m",
                "text": "t",
                "json": None,
                "input_tokens": None,
                "output_tokens": None,
                "attempts": 1,
                "failure": None,
                "hold": None,
            },
            ("requested_model",),
        ),
    ],
    ids=[
        "a drafter id with a space",
        "an embedder id with a tab",
        "an empty embedder id",
        "an embedder group outside the name's shape",
        "an embed request's model with spaces",
        "an embedding's requested model with a tab",
        "a draft request's model with spaces",
        "a draft's requested model with a space",
    ],
)
def test_a_model_id_or_a_group_outside_its_shape_is_refused_by_place(
    record: type[BaseModel], fields: dict[str, object], where: tuple[str, ...]
) -> None:
    """A model id that reached a line carried whatever the record held: the contracts hold a drafter's, a scorer's and an embedder's id, and the model a request posts and its record echoes, to no whitespace or control character.

    A group is held to its name's shape, and each is refused by its place, the refused value
    out of the line.
    """

    with pytest.raises(RefusalError) as refusal:
        record.model_validate(fields)

    rendered = str(refusal.value)
    value = str(fields[where[0]])
    assert refusal.value.error.errors()[0]["loc"] == where
    assert rendered.startswith(f"{where[0]}: ")
    assert value == "" or value not in rendered


def test_a_model_id_of_any_length_is_held_to_its_characters_alone() -> None:
    """The contract once capped a model id at 128 characters and refused a long route spelling before any call; the route is the one to refuse an id it does not know, so a drafter's id of 129 characters passes the contract whole."""

    long_id = "m" * 129

    assert ModelRef.model_validate({"id": long_id, "reasoning": "medium"}).id == long_id


# Every hand-written tier under tests/data, wherever it sits, each file in sorted order, so a position names one file and a failure never quotes it.
TIER_SOURCE_FILES = sorted(DATA.glob("**/sources/*/source.yaml"))


def source_problems(position: int) -> list[str]:
    """What the source contract, as it stands and with no forward, says against the source.yaml at `position`: nothing, or the one refusal by its place."""

    try:
        parsed(TIER_SOURCE_FILES[position], Source)
    except (RefusalError, yaml.YAMLError) as error:
        return [refusal(error)]

    return []


@pytest.mark.parametrize(
    ("position", "problems_of"),
    [
        *((position, source_problems) for position in range(len(TIER_SOURCE_FILES))),
    ],
    ids=[
        *(f"source {position}" for position in range(len(TIER_SOURCE_FILES))),
    ],
)
def test_every_hand_tier_file_reads_under_the_contracts_as_they_stand(
    position: int, problems_of: Callable[[int], list[str]]
) -> None:
    """Every source.yaml of every hand-written tier under DATA validates under the contracts as they stand, with no forward.

    Three contract landings in a row, the pillar, the tool call with the kind, and the provenance, reached
    these tiers only through the modules that read them, which a narrow local run skips. The case is a
    position, the path resolved inside the helper, so a failure's printed arguments and locals hold no
    path: it names the file by its position in the sorted list and a line by its number, never the content.
    """

    problems = problems_of(position)

    assert problems == []


# One turn under the sessions contract, every field in the spelling the hand tiers carry, so one
# field at a time can be swapped for a spelling under test.
TURN_LINE: dict[str, object] = {
    "session_id": "00000000-0000-4000-8000-000000000001",
    "path": "example.jsonl",
    "log_sha256": "0" * 64,
    "turn_index": 0,
    "uuid": "00000000-0000-4000-8000-000000000002",
    "timestamp": "2026-01-01T00:00:00Z",
    "text": "hi",
    "kind": "human",
    "ai_before": [],
    "ai_after": [],
    "reader_rule": READER_RULE,
    "log_format": "claude-code",
    "relay_patterns": {"source": "none"},
}


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("timestamp", "2026-01-01T00:00:00Z", None),
        ("timestamp", "2026-01-01T00:00:00.123Z", None),
        ("timestamp", "2026-01-01T00:00:00+00:00", None),
        ("timestamp", "2026-01-01T00:00:00.123456-05:30", None),
        ("timestamp", "2026-01-01T00:00:00+0000", FormReason.NOT_RFC3339),
        ("timestamp", "2026-01-01 00:00:00Z", FormReason.NOT_RFC3339),
        ("timestamp", "20260101T000000Z", FormReason.NOT_RFC3339),
        ("timestamp", "2026-W01-4T00:00:00Z", FormReason.NOT_RFC3339),
        ("timestamp", "2026-01-01T00:00:00,123Z", FormReason.NOT_RFC3339),
        ("timestamp", "2026-01-01T00:00:00", FormReason.NAIVE),
        ("timestamp", "2026-02-30T00:00:00Z", FormReason.NOT_AN_INSTANT),
        # fromisoformat reads hour 24 since 3.14 (3.13 refused it); RFC 3339 forbids it, so the next step refuses.
        ("timestamp", "2026-01-01T24:00:00Z", FormReason.NOT_RFC3339),
        ("timestamp", "2026-01-01T23:59:60Z", FormReason.NOT_AN_INSTANT),
        ("timestamp", "0000-01-01T00:00:00Z", FormReason.NOT_AN_INSTANT),
        ("timestamp", "2026-01-01t00:00:00z", FormReason.NOT_AN_INSTANT),
        ("timestamp", "yesterday at noon", FormReason.NOT_AN_INSTANT),
        ("uuid", "00000000-0000-0000-0000-000000000001", None),
        ("uuid", "3b4d7f2e-9c1a-4e8b-8d6f-5a2c1e0b9f47", None),
        ("uuid", "3B4D7F2E-9C1A-4E8B-8D6F-5A2C1E0B9F47", FormReason.NOT_A_UUID),
        ("uuid", "{3b4d7f2e-9c1a-4e8b-8d6f-5a2c1e0b9f47}", FormReason.NOT_A_UUID),
        ("uuid", "3b4d7f2e9c1a4e8b8d6f5a2c1e0b9f47", FormReason.NOT_A_UUID),
        (
            "uuid",
            "urn:uuid:3b4d7f2e-9c1a-4e8b-8d6f-5a2c1e0b9f47",
            FormReason.NOT_A_UUID,
        ),
        ("uuid", "ses_example-opencode_abcdefghi", FormReason.NOT_A_UUID),
    ],
    ids=[
        "a stamp in Z",
        "a stamp with a millisecond fraction",
        "a stamp with a zero offset spelled out",
        "a stamp with a microsecond fraction and a negative offset",
        "an offset without its colon",
        "a space for the T",
        "a basic-format date",
        "a week date",
        "a comma fraction",
        "a naive stamp",
        "a stamp on no day of the calendar",
        "a stamp at the 24th hour",
        "a leap second",
        "the year 0000",
        "a lowercase t and z",
        "words in the stamp's place",
        "the nil uuid with a counter",
        "a version 4 uuid",
        "an upper-case uuid",
        "a uuid in braces",
        "a bare hex run",
        "a urn prefix",
        "an opencode session token",
    ],
)
def test_a_stamp_or_an_id_is_read_by_the_standard_library_and_refused_by_kind(
    field: str, value: str, reason: FormReason | None
) -> None:
    """A turn's stamp is RFC 3339's date-time that datetime.fromisoformat reads with a time zone, and its id what uuid.UUID reads and spells back unchanged, each refused by place and kind, never by its value.

    The regexes the two fields held before admitted the 30th of February and the 24th hour, and
    their refusal lines quoted the pattern. The grammar and the library's reading decide now: a
    spelling datetime reads outside RFC 3339, a basic-format date, a week date or a comma fraction,
    is refused as the worker refuses it, and a spelling uuid.UUID would normalize, upper case,
    braces, a bare run or a urn prefix, is refused rather than read as the same id, since the
    worker and the scan key a turn by its text.
    """

    line = {**TURN_LINE, field: value}
    if reason is None:
        assert getattr(Turn.model_validate(line), field) == value
        return

    with pytest.raises(RefusalError) as refused:
        validated(line, Turn)

    assert str(refused.value) == f"{field}: {reason}"


@pytest.mark.parametrize(
    "value",
    [
        "00000000-0000-0000-0000-000000000001",
        "3b4d7f2e-9c1a-4e8b-8d6f-5a2c1e0b9f47",
        "3B4D7F2E-9C1A-4E8B-8D6F-5A2C1E0B9F47",
        "{3b4d7f2e-9c1a-4e8b-8d6f-5a2c1e0b9f47}",
        "3b4d7f2e9c1a4e8b8d6f5a2c1e0b9f47",
        "urn:uuid:3b4d7f2e-9c1a-4e8b-8d6f-5a2c1e0b9f47",
        "3b4d7f2e-9c1a-4e8b-8d6f-5a2c1e0b9f4",
        "3b4d7f2e-9c1a-4e8b-8d6f-5a2c1e0b9f477",
        "3b4d7f2e-9c1a-4e8b-8d6f-5a2c1e0b9f4g",
        " 3b4d7f2e-9c1a-4e8b-8d6f-5a2c1e0b9f47",
        "3b4d7f2e-9c1a-4e8b-8d6f-5a2c1e0b9f47\n",
    ],
    ids=[
        "the nil uuid with a counter",
        "a version 4 uuid",
        "upper case",
        "braces",
        "a bare hex run",
        "a urn prefix",
        "a digit short",
        "a digit long",
        "a letter past f",
        "a leading space",
        "a trailing line feed",
    ],
)
def test_the_uuid_grammar_admits_exactly_what_the_library_spells_back_unchanged(
    value: str,
) -> None:
    """The grammar the schema carries to the worker, derived from uuid.UUID's own spelling, admits a text exactly when uuid.UUID reads it and spells it back as given: one decision on both sides."""

    try:
        lowercase_uuid(value)
        admitted = True
    except ValueError:
        admitted = False

    assert (re.fullmatch(UUID_FORM, value) is not None) is admitted


@pytest.mark.parametrize(
    "stamp",
    [
        "2026-01-01T00:00:00Z",
        "2026-01-01T00:00:00.123Z",
        "2026-01-01T00:00:00+00:00",
        "2026-01-01T00:00:00.1234567+02:00",
    ],
    ids=["Z", "a millisecond fraction", "a zero offset", "seven fraction digits"],
)
def test_a_turn_written_back_spells_its_stamp_as_the_log_did(stamp: str) -> None:
    """A record read and written back keeps its stamp's bytes: pydantic's AwareDatetime would re-spell .123Z as .123000Z and +00:00 as Z, the two spellings the hand tiers and the tune's own stamps carry, so the stamp stays a str."""

    line = json.dumps({**TURN_LINE, "timestamp": stamp})

    written = json.loads(Turn.model_validate_json(line).model_dump_json())

    assert written["timestamp"] == stamp


def test_the_generated_schema_declares_the_stamp_and_the_id_by_json_schema_format() -> (
    None
):
    """The worker holds a record to the two forms through the schema: each form's grammar as the field's pattern, which Ajv enforces as written, and JSON Schema's own date-time and uuid beside it, which ajv-formats checks the calendar by."""

    properties = Turn.model_json_schema()["properties"]

    assert properties["session_id"] == {
        "description": properties["session_id"]["description"],
        "format": "uuid",
        "pattern": UUID_FORM,
        "title": "Session Id",
        "type": "string",
    }
    assert (properties["uuid"]["format"], properties["uuid"]["pattern"]) == (
        "uuid",
        UUID_FORM,
    )
    assert {
        "format": "date-time",
        "pattern": DATE_TIME_FORM,
        "type": "string",
    } in properties["timestamp"]["anyOf"]


@pytest.mark.parametrize(
    ("model", "examples"),
    [
        (SessionsRequest, WORKER_DATA / "sessions" / "requests.jsonl"),
        (Turn, WORKER_DATA / "sessions" / "turns.jsonl"),
        (Tail, WORKER_DATA / "sessions" / "tails.jsonl"),
        (ClassifyRequest, DATA / "classify" / "requests.jsonl"),
        (Classification, DATA / "classify" / "expected.jsonl"),
        (DraftRequest, DATA / "draft" / "requests.jsonl"),
        (Draft, DATA / "draft" / "expected.jsonl"),
        (EmbedRequest, DATA / "embed" / "requests.jsonl"),
        (Embedding, DATA / "embed" / "expected.jsonl"),
        (Render, WORKER_DATA / "render" / "render.jsonl"),
        (HarnessRequest, WORKER_DATA / "harness" / "requests.jsonl"),
        (HarnessContext, WORKER_DATA / "harness" / "contexts.jsonl"),
        (Vote, DATA / "graders" / "votes.jsonl"),
        (AuditRecord, DATA / "audit" / "records.jsonl"),
        (
            AuditRecord,
            DATA / "calibration" / "records.jsonl",
        ),
        (Unit, DATA / "calibration" / "units.jsonl"),
        (Report, DATA / "calibration" / "report.json"),
        (Source, TIER / "sources" / "example-source" / "source.yaml"),
        (Trajectory, DATA / "root-draft" / "trajectories" / "t-0001.yaml"),
        (Trajectory, DATA / "root-draft" / "trajectories" / "t-0002.yaml"),
        (TierFile, TIER / "tier.yaml"),
        (ReaderBase, PROFILES_TIER / "example" / "base.yaml"),
        (Profile, PROFILES_TIER / "baselines" / "neutral.yaml"),
        (RunSummary, SURVEY / "summaries.jsonl"),
        (RunSummary, DATA / "survey" / "example-chats" / "summaries.jsonl"),
        (Funnel, SURVEY / "funnel.json"),
        (Lengths, SURVEY / "lengths.json"),
        (Reach, SURVEY / "reach.json"),
        (HandCheckRun, SURVEY / "hand-check.jsonl"),
        (Shortlist, SURVEY / "shortlist.json"),
        (TiersFile, DATA / "survey" / "example-tiers.yaml"),
        (Voided, DATA / "audit" / "voided.jsonl"),
        (Counts, DATA / "audit" / "counts.json"),
        (
            Counts,
            DATA / "calibration" / "counts.json",
        ),
        (DraftReport, DATA / "root-draft" / "report.json"),
        (StoreHeader, DATA / "graders" / "store-header.jsonl"),
        (ScoreFile, DATA / "score" / "score.yaml"),
        (Vocabulary, DATA / "tune" / "vocabulary.json"),
    ],
    ids=[
        "sessions-requests",
        "turns",
        "tails",
        "classify-requests",
        "classifications",
        "draft-requests",
        "drafts",
        "embed-requests",
        "embeddings",
        "render",
        "harness-requests",
        "harness-contexts",
        "votes",
        "audit-records",
        "calibration-records",
        "units",
        "report",
        "source",
        "trajectory",
        "trajectory-personal",
        "tier-file",
        "reader-base",
        "profile",
        "run-summaries-agentic",
        "run-summaries-chat",
        "funnel",
        "lengths",
        "reach",
        "hand-check",
        "shortlist",
        "tiers-file",
        "audit-voided",
        "audit-counts",
        "calibration-counts",
        "draft-report",
        "store-header",
        "score-file",
        "vocabulary",
    ],
)
def test_example_records_still_parse(model: type[BaseModel], examples: Path) -> None:
    """The test data and the model drift apart silently: every example record must still round-trip through its model, as JSON, the shape the records are kept in.

    The records are read back as the product reads its own files, under READ_BACK, where an
    identity field of the draft's records takes the line's text; a bare value given in Python
    mode outside a read-back is what the field refuses.
    """

    records = documents(examples)

    assert [
        model.model_validate(record, context=READ_BACK).model_dump(mode="json")
        for record in records
    ] == records

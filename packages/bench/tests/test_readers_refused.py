"""The one-line renderer of a pydantic report: a report's place is walked by the contract's shape and its words come from the error's type, so neither a key the input wrote nor the input a message echoes reaches the line.

What would drift silently: collapsed() once joined the location's parts as text and copied
pydantic's message, so a mapping's key, an integer key read as an index, and a union's input tag
printed where the code's own words belong; each is planted below and stands in no line, through
collapsed() on its own, through the contract models, and through one_line() over a refusal's
chain.
"""

import pickle
from functools import partial
from typing import Annotated, Literal

import pytest
from helpers.refusal import SENTINEL, Spoof
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from thirdviewbench.contracts.audit import Counts
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.scan import UserLine
from thirdviewbench.contracts.survey.funnel import Funnel
from thirdviewbench.data.survey.sources.records import message_named
from thirdviewbench.readers.refused import (
    by_contract,
    collapsed,
    contract_models,
    contract_modules,
    one_line,
    refused_detail,
)
from thirdviewbench.readers.strict_yaml import validated

# A key and a value a document plants in a mapping-typed field, and an integer key: no line below carries any.
PLANTED_KEY = "/sample/hidden-zq/sk-example-123456"
PLANTED_VALUE = "a value the document planted"
PLANTED_NUMBER = 731941

# A funnel record holding the planted pair under a mapping-typed field, and nothing else.
PLANTED_FUNNEL = {"problems": {PLANTED_KEY: PLANTED_VALUE}}

# An assistant message calling one tool with the arguments given.
ASSISTANT = {"role": "assistant", "text": "", "kind": "assistant"}


class Unlisted(BaseModel):
    """A model the contracts do not declare, with a mapping-typed field: its report has no shape the renderer knows."""

    counts: dict[str, int]


class Left(BaseModel):
    """One member of a tagged union."""

    kind: Literal["left"]


class Right(BaseModel):
    """The other member."""

    kind: Literal["right"]


# A tagged union of the two, whose report names the input's tag in pydantic's own message.
TAGGED = TypeAdapter(Annotated[Left | Right, Field(discriminator="kind")])


def report_of(read: object) -> ValidationError:
    """The report a validation raises: pydantic's own from a shape the contracts do not declare, or the one a contract's refusal keeps."""

    with pytest.raises((ValidationError, RefusalError)) as raised:
        read()

    error = raised.value

    return error.error if isinstance(error, RefusalError) else error


def test_a_key_of_a_contract_model_s_mapping_field_is_said_by_place_never_by_its_text() -> (
    None
):
    """A contract model's report, rendered with no document at hand, says the key as `a key`; with the document, as its position among the keys.

    The planted key and value stand in neither line.
    """

    report = report_of(lambda: Funnel.model_validate(PLANTED_FUNNEL))

    bare = collapsed(report)
    placed = collapsed(report, Funnel, PLANTED_FUNNEL)

    assert "problems a key: Input should be a valid integer" in bare
    assert "problems key 1 of 1: Input should be a valid integer" in placed
    for line in (bare, placed):
        assert PLANTED_KEY not in line
        assert PLANTED_VALUE not in line


@pytest.mark.parametrize(
    ("read", "expected"),
    [
        (
            lambda: TypeAdapter(dict[str, int]).validate_python(
                {PLANTED_KEY: PLANTED_VALUE}
            ),
            "dict[str,int]: a key: is no integer",
        ),
        (
            lambda: TypeAdapter(dict[str, int]).validate_python({PLANTED_NUMBER: "x"}),
            "dict[str,int]: a key.a key: is int, not str; a key: is no integer",
        ),
        (
            lambda: Unlisted.model_validate({"counts": {PLANTED_KEY: PLANTED_VALUE}}),
            "Unlisted: a key.a key: is no integer",
        ),
        (
            lambda: TAGGED.validate_python({"kind": PLANTED_KEY}),
            "tagged-union[Left,Right]: the tag is none of the union's",
        ),
        (
            lambda: Counts.model_validate({}),
            "Counts: a key: is missing; a key: is missing; a key: is missing",
        ),
    ],
    ids=[
        "a type adapter",
        "an integer key",
        "a model the contracts do not declare",
        "a tagged union's input tag",
        "a title two contract models share",
    ],
)
def test_a_report_of_a_shape_the_contracts_do_not_declare_fails_closed(
    read: object, expected: str
) -> None:
    """With no one shape to walk, every part is said as `a key`, an integer key and a declared field name among them, and the words come from the error's type alone: pydantic's message, which carries a union's input tag, never does."""

    line = collapsed(report_of(read))

    assert line.startswith(expected), line
    assert PLANTED_KEY not in line
    assert str(PLANTED_NUMBER) not in line


def test_an_undeclared_model_s_own_context_words_reach_no_line() -> None:
    """A validator of a model the contracts do not declare may put any text in its error's context, an expected value or a custom message among it.

    The closed renderer takes the type's words and the context's numbers alone, so the planted
    sentence stands in no line, through collapsed and through one_line, and with the model given
    the schema's own words print and the sentence still does not. The renderer once copied the
    context's expected values and tags into the line.
    """

    for document in ({"known": True}, {"custom": True}):
        planted = {**document, "text": SENTINEL}
        report = report_of(partial(Spoof.model_validate, planted))
        for line in (
            collapsed(report),
            one_line(report),
            collapsed(report, Spoof, planted),
        ):
            assert SENTINEL not in line, line

    assert collapsed(report_of(lambda: Spoof.model_validate({"known": True}))) == (
        "Spoof: is none of the literal's values"
    )


def test_the_discovery_reaches_a_model_under_a_contracts_package() -> None:
    """The renderer's discovery walks the packages under thirdviewbench.contracts, so a model moved into one, the survey's into contracts/survey/, is still titled and walked.

    A top-level walk once skipped every survey model, and the registry picked an unrelated model
    for a shared title.
    """

    modules = {module.__name__ for module in contract_modules()}

    assert "thirdviewbench.contracts.survey.run" in modules
    assert contract_models()["Funnel"] is Funnel


def test_a_title_two_contract_models_share_resolves_to_no_shape() -> None:
    """A name two contract modules or more declare each, the survey package's and the tier store's among them: a report titled by one cannot be walked by any, so the registry maps the name to None and the rendering fails closed.

    The shared names are pinned as names, never as a count, so a module that stops declaring one
    or a walk that skips a module shows here, which a re-computation of the registry's own walk
    would not.
    """

    doubled = sorted(name for name, model in contract_models().items() if model is None)

    assert tuple(doubled) == (
        "Column",
        "Counts",
        "Distribution",
        "Fact",
        "Message",
        "Problem",
        "Query",
        "Run",
        "RunFile",
        "Selection",
        "Tags",
        "ToolCall",
        "Trajectory",
    )


def test_an_integer_key_under_a_union_typed_field_is_said_by_place_never_as_an_index() -> (
    None
):
    """A call's arguments are a mapping or a string: an integer key under the mapping once printed as if it were a sequence index, the renderer having lost the mapping at the union.

    The union is tagged by the value's type, so the mapping member is the one read and the tag
    prints nowhere; the integer key is refused as the key, by its place and the marker, never
    by its number.
    """

    document = {
        **ASSISTANT,
        "tool_calls": [{"name": "edit", "arguments": {PLANTED_NUMBER: 1}}],
    }

    with pytest.raises(ValueError) as refused:
        message_named(document, "example", "turn 1")

    line = str(refused.value)
    assert line.startswith(
        "example: turn 1: tool_calls.0.arguments key 1 of 1, [key]: Input should be a valid string"
    )
    assert str(PLANTED_NUMBER) not in line


def test_one_line_over_a_refusal_s_chain_renders_the_report_by_the_contract() -> None:
    """A refusal raised through validated() carries its model and its document: one_line() over an error whose text holds the report renders it by the contract's shape, the key by its position, and the planted pair stands in no line.

    The refusal's own line is its first problem, which the renderer wrote already, and stands as
    it is.
    """

    with pytest.raises(RefusalError) as refused:
        validated(PLANTED_FUNNEL, Funnel)

    chained = ValueError(f"survey: funnel.json: {refused.value.error}")
    chained.__cause__ = refused.value

    assert one_line(refused.value) == "source: Field required"
    rendered = one_line(chained)
    assert rendered.startswith("survey: funnel.json: Funnel: ")
    assert "problems key 1 of 1: Input should be a valid integer" in rendered
    assert PLANTED_KEY not in rendered
    assert PLANTED_VALUE not in rendered

    composed = ValueError(f"survey: funnel.json: {refused.value}")
    composed.__cause__ = refused.value
    assert one_line(composed).startswith(
        "survey: funnel.json: Funnel: source: Field required; "
    )
    assert one_line(composed) == rendered

    # Restored past a worker boundary, the refusal has no report; its carried lines say the same.
    restored = pickle.loads(pickle.dumps(refused.value))
    composed = ValueError(f"survey: funnel.json: {restored}")
    composed.__cause__ = restored
    assert restored.error is None
    assert one_line(composed) == rendered
    assert one_line(restored) == "source: Field required"


def test_a_refusal_re_said_by_its_contract_keeps_the_naming_the_validation_took() -> (
    None
):
    """by_contract() says the model's name before the problems the refusal rendered under its own naming: a by-name call's field prints by its name, never by position or by an alias's text, and the same words come back past a worker boundary."""

    line = {
        "type": "user",
        "uuid": "00000000-0000-4000-8000-000000000000",
        "timestamp": "2026-01-01T00:00:00Z",
        "is_meta": "x",
    }
    with pytest.raises(RefusalError) as refused:
        UserLine.model_validate(line, by_name=True)

    said = by_contract(refused.value)
    restored = pickle.loads(pickle.dumps(refused.value))
    assert said.startswith("UserLine: is_meta: Input should be a valid boolean")
    assert said == f"UserLine: {'; '.join(refused.value.problems())}"
    assert by_contract(restored) == said
    assert "isMeta" not in said


def test_a_refusal_is_said_by_record_kind_place_and_kind_name_on_both_sides_of_a_worker_boundary() -> (
    None
):
    """refused_detail() says a refusal as a command's line: the record's kind, the first problem's place as located and the kind's name, the same before and past the pickle, where the report is gone and the lines the refusal carries are read instead."""

    with pytest.raises(RefusalError) as refused:
        validated(PLANTED_FUNNEL, Funnel)

    restored = pickle.loads(pickle.dumps(refused.value))
    assert restored.error is None
    assert refused_detail(refused.value) == "Funnel: source: missing"
    assert refused_detail(restored) == refused_detail(refused.value)
    assert PLANTED_KEY not in refused_detail(refused.value)

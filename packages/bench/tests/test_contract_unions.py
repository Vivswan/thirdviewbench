"""The union census and the session model's text form over every contract model.

Each union member is found under the label pydantic writes for it, a key spelled like a label or
a type prints by place, and every record's session_model keeps the dataset's text whole, the hub's
form holding only where a model is declared or dispatched; the models' discovery the other
censuses import lives here.
"""

from types import MappingProxyType, ModuleType

import pytest
from helpers.root import message, session_row
from pydantic import (
    BaseModel,
    ModelWrapValidatorHandler,
    RootModel,
    model_validator,
)

from thirdviewbench.contracts.build import Picked
from thirdviewbench.contracts.location import (
    Part,
    Shape,
    fields_of,
    labelled_step,
    member_name,
    shape_of,
)
from thirdviewbench.contracts.refusal import (
    Contract,
    ContractMeta,
    ContractRules,
    RefusalError,
)
from thirdviewbench.contracts.root import NON_BLANK
from thirdviewbench.contracts.scan import Block, GenericLine
from thirdviewbench.contracts.survey.hub import DiskFiles
from thirdviewbench.contracts.survey.run import (
    Message,
)
from thirdviewbench.testing import contracts_modules


def contract_models() -> list[tuple[ModuleType, type[BaseModel]]]:
    """Every model a module of thirdviewbench.contracts declares, with its module, through the renderer's own discovery, which walks the packages below it; a parametrized RootModel[...] pydantic makes on the way is none."""

    found = []
    for module in contracts_modules():
        found.extend(
            (module, value)
            for name, value in vars(module).items()
            if isinstance(value, type)
            and issubclass(value, BaseModel)
            and value.__module__ == module.__name__
            and "[" not in name
        )

    return found


def union_nodes(schema: object, out: list[dict[str, object]]) -> None:
    """Every union and tagged union node under the core schema, in order."""

    if isinstance(schema, dict):
        if schema.get("type") in ("union", "tagged-union"):
            out.append(schema)
        for value in schema.values():
            union_nodes(value, out)
    elif isinstance(schema, (list, tuple)):
        for value in schema:
            union_nodes(value, out)


class Wrapped(Contract):
    """A union member wrapped by an after and a wrap validator, whose label pydantic spells from the validators alone, no class name in it."""

    name: str

    @model_validator(mode="after")
    def after(self) -> Wrapped:
        """Pass."""

        return self

    @model_validator(mode="wrap")
    @classmethod
    def wrap(
        cls, value: object, handler: ModelWrapValidatorHandler[Wrapped]
    ) -> Wrapped:
        """Pass."""

        return handler(value)


class WrappedToo(Contract):
    """The other member of the pair, labelled the same way, told apart by its field alone."""

    other: int

    @model_validator(mode="after")
    def after(self) -> WrappedToo:
        """Pass."""

        return self

    @model_validator(mode="wrap")
    @classmethod
    def wrap(
        cls, value: object, handler: ModelWrapValidatorHandler[WrappedToo]
    ) -> WrappedToo:
        """Pass."""

        return handler(value)


class Numbers(ContractRules, RootModel[list[int]], metaclass=ContractMeta):
    """A root model member, whose label pydantic spells with the base's validator around its name."""


class Unions(Contract):
    """The two unions the choice census adds to the models': a pair of members whose labels are one, and a root model beside a text."""

    wrapped: Wrapped | WrappedToo
    rooted: str | Numbers


def labelled_choices(
    shape: Shape, node: dict[str, object]
) -> list[tuple[object, dict[str, object]]]:
    """Each choice of a union node with the part pydantic writes for it in a location: a tagged union's tag, another's label."""

    if node["type"] == "tagged-union":
        choices = node["choices"]
        assert isinstance(choices, dict)
        return [
            (tag, choice) for tag, choice in choices.items() if isinstance(choice, dict)
        ]

    return list(shape.choices(node))


def test_every_union_choice_is_found_under_the_part_pydantic_writes_for_it() -> None:
    """Pydantic labels a union member in a location by its validators' layers and a generic's arguments, which the walk reads back from the choice's own schema, never from the label's text.

    Every choice of every union among the contract models, and of the two unions added here, is
    the one the walk narrows to under its label or tag, printed by its own class name or type word;
    a pair whose labels are one is told apart by the field that follows.
    """

    checked = 0
    lost = []
    for model in [*(model for _, model in contract_models()), Unions]:
        shape = shape_of(model)
        nodes: list[dict[str, object]] = []
        union_nodes(model.__pydantic_core_schema__, nodes)
        for node in nodes:
            for part, choice in labelled_choices(shape, node):
                fields = fields_of(shape, shape.entered(choice) or {"type": "any"})
                following = next(iter(fields), None) if fields else None
                rest = () if following is None else (following,)
                assert isinstance(part, (int, str))
                step = labelled_step(shape, node, Part(part, rest), None, False)
                checked += 1
                if step.schema is not choice or step.stray:
                    lost.append((model.__name__, part))

    assert checked > 300
    assert lost == []


def spellings_of_the_models() -> set[str]:
    """Every part pydantic writes for a union member among the contract models and the two unions added here, every name the walk prints one by, and a type word or two beside them: what a key of a document may be spelled like."""

    spellings = {
        "str",
        "dict",
        "list",
        "Numbers",
    }
    for model in [*(model for _, model in contract_models()), Unions]:
        shape = shape_of(model)
        nodes: list[dict[str, object]] = []
        union_nodes(model.__pydantic_core_schema__, nodes)
        for node in nodes:
            for part, choice in labelled_choices(shape, node):
                spellings.add(str(part))
                if node["type"] == "union":
                    spellings.add(member_name(shape, choice))

    return spellings


class Keyed(Contract):
    """A mapping field whose values pydantic refuses, so a key of it is located on pydantic's own path."""

    field: dict[str, int]


def test_a_key_spelled_like_a_member_s_label_or_a_type_prints_by_place() -> None:
    """A key the file wrote is said by its place however it is spelled.

    Every label or tag pydantic writes for a union member among the models, and every name the
    renderer prints one by, used as a key under a mapping, renders as its position, under a JSON
    value and under a typed mapping alike, and never as itself.

    A key spelled `str` or `dict` under a call's arguments once printed as itself, read as the
    label of the union's member of that name.
    """

    spellings = sorted(spellings_of_the_models())
    assert len(spellings) > 20

    for spelling in spellings:
        with pytest.raises(RefusalError) as walked:
            Message(
                role="assistant",
                text="",
                kind="assistant",
                provenance="recorded",
                tool_calls=[{"name": "edit", "arguments": {spelling: "a\ud800"}}],
            )
        with pytest.raises(RefusalError) as shaped:
            Keyed(field={spelling: "x"})

        assert str(walked.value) == (
            "tool_calls.0.arguments key 1 of 1: is not valid Unicode"
        ), spelling
        assert str(shaped.value) == (
            "field key 1 of 1: Input should be a valid integer, unable to parse string as an integer"
        ), spelling


def test_a_member_labelled_by_its_validators_alone_prints_its_class_and_its_field() -> (
    None
):
    """Two members whose validators spell one label, and a root model beside a text, render by the member's own name and the part under it: the field of the one declaring it, the index under the root's list; the label's text reaches no line."""

    with pytest.raises(RefusalError) as wrapped:
        Unions(wrapped={"nope": 1}, rooted="x")
    with pytest.raises(RefusalError) as rooted:
        Unions(wrapped={"name": "x"}, rooted=[1, "x"])

    assert wrapped.value.problems() == [
        "wrapped.Wrapped.name: Field required",
        "wrapped.WrappedToo.other: Field required",
    ]
    assert rooted.value.problems() == [
        "rooted.str: Input should be a valid string",
        "rooted.Numbers.1: Input should be a valid integer, unable to parse string as an integer",
    ]


def test_the_extra_keys_a_model_keeps_are_read_as_json_values_and_a_proxy_s_keys_counted() -> (
    None
):
    """A model that allows extra keys keeps them beside its fields, typed as JSON values, so pydantic reads the texts under them.

    A text under an extra key of a block, or in a list under an extra key of a generic row, is
    refused by the key's place, the index under it printed as the shape says; a mapping given as
    a read-only proxy is counted like a dict.
    """

    with pytest.raises(RefusalError) as block:
        Block(type="text", key="a\ud800")
    with pytest.raises(RefusalError) as row:
        GenericLine.model_validate({"type": "other", "extra": ["a\ud800"]})
    with pytest.raises(RefusalError) as proxied:
        Keyed(field=MappingProxyType({"a": 1, "b": "x"}))

    assert str(block.value) == "key 2 of 2: is not valid Unicode"
    assert str(row.value) == "other: key 2 of 2, 0: is not valid Unicode"
    assert str(proxied.value) == (
        "field key 2 of 2: Input should be a valid integer, unable to parse string as an integer"
    )


def test_every_session_model_field_keeps_the_house_text_form_in_the_schema() -> None:
    """The bootstrap renders the contracts' JSON schemas for the TypeScript side: every record's session_model carries minLength 1 and the non-blank pattern there and no hub-form pattern, so a display name passes whole and a blank alone is refused."""

    found = 0
    for _, model in contract_models():
        schema = model.model_json_schema()
        for name, field in schema.get("properties", {}).items():
            if name != "session_model":
                continue

            variants = field.get("anyOf", [field])
            texts = [variant for variant in variants if variant.get("type") == "string"]
            assert texts, f"{model.__name__}.{name}"
            for variant in texts:
                assert variant.get("minLength") == 1, f"{model.__name__}.{name}"
                assert variant.get("pattern") == NON_BLANK, f"{model.__name__}.{name}"
            found += 1

    assert found >= 5


# A model's name as a dataset gives it: a leaderboard's display names with spaces, brackets, a middle dot or a proxy's slashes, and a path, each kept whole; a blank, which names nothing, refused with the words of its kind.
DISPLAY_NAMES: dict[str, tuple[str, str | None]] = {
    "a display name with spaces and brackets": ("Example Model (Max)", None),
    "a display name with a middle dot": ("Example \u00b7 Model Helium", None),
    "a name with a bracketed suffix": ("example-model-4[1m]", None),
    "a proxy route": ("example_proxy/provider/example-model-preview", None),
    "org/name": ("example-lab/Model-A", None),
    "a path": ("/opt/example/models/sample", None),
    "an empty name": ("", "String should have at least 1 character"),
    "a blank name": (" ", f"String should match pattern '{NON_BLANK}'"),
}

# A provenance record's fields beside the session model, as the picks door reads them.
PICKED_FIELDS = {
    "source": "example-source",
    "raw_session_sha256": "a" * 64,
    "task_sha256": "589e4f5c232442f1" * 4,
    "repo_sha256": "c18f332e204503d8" * 4,
    "source_id": "example-upstream",
    "kind": "trajectory",
    "revision": DiskFiles().model_dump(),
}


@pytest.mark.parametrize("case", sorted(DISPLAY_NAMES))
def test_a_records_session_model_is_the_datasets_text_kept_whole_and_a_blank_alone_refused(
    case: str,
) -> None:
    """A record's session model is the text the dataset gives, a leaderboard's display name among them: the run's contract, the stored row's and the picks door's keep it whole; a blank alone is refused by field and kind.

    The hub's form stays where a model is declared for a source or dispatched to a route.
    """

    from thirdviewbench.data.survey.sources.records import run_named

    text, words = DISPLAY_NAMES[case]
    fields = {
        "source": "example-source",
        "source_id": "example-1",
        "pillar": "data",
        "session_model": text,
        "repository": None,
        "task": "example-task-1",
        "task_kind": "data analysis",
        "language": "unknown",
        "verifiable": True,
        "resolved": None,
        "ended": True,
        "end_kind": "final_report",
        "messages": [],
    }

    if words is None:
        assert run_named("example-source", None, **fields).session_model == text
        row = session_row(
            "example-source",
            [message("user", "Rename the branch."), message("assistant", "done")],
            "upstream-example",
            text,
            1,
        )
        picked = Picked.model_validate({**PICKED_FIELDS, "session_model": text})
        assert (row.session_model, picked.session_model) == (text, text)
        return

    with pytest.raises(ValueError) as refused:
        run_named("example-source", None, **fields)

    assert str(refused.value) == f"example-source: session_model: {words}"

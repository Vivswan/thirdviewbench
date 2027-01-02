"""The contract base's text rule: every text a contract declares is Text, whose validator refuses a text no file carries at pydantic's own place, so no record holds one; the census holds every str to it, and the JSON writer's refusal stands behind it.

What would drift silently: the rule once walked pydantic's dump of the validated record and placed
each text itself, so a record nested 255 deep stopped the dump short, a frozenset of dataclasses
crashed it, an enum's tuple value and a string enum's key fell outside its cases, a model's extra
keys had no place, and a root model inside a union lost its member. Every text is now refused where
pydantic validates it, at the location pydantic writes, a value no JSON kind takes is refused as a
tag outside TextJson's union, and a JSON value is held to the depth the writer writes.
"""

import json
import pickle
import sys
import traceback
from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Annotated, Any, Literal

import pytest
from helpers.contracts import contract_models
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    RootModel,
    Tag,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError, PydanticSerializationError, to_json

from thirdviewbench.contracts import location as location_module
from thirdviewbench.contracts.draft import DraftRequest
from thirdviewbench.contracts.location import (
    encodable,
    fields_of,
    in_location,
    shape_of,
)
from thirdviewbench.contracts.refusal import (
    JSON_DEPTH,
    TEXT_RULE,
    UNLISTED,
    BoundedJson,
    Contract,
    ContractMeta,
    ContractRules,
    Given,
    HouseRefusal,
    JsonObject,
    JsonReason,
    RefusalError,
    RuleError,
    Text,
    TextJson,
    TextReason,
    stored_detail,
    valid_path,
    valid_text,
    within_depth,
)
from thirdviewbench.contracts.scan import Block, UserLine
from thirdviewbench.contracts.scan import Message as ScannedMessage
from thirdviewbench.contracts.survey.declared import EntryReason, FileEntry, SourceEntry
from thirdviewbench.contracts.tune.replay import SealedRuns
from thirdviewbench.data.survey.sources.formats.hub import FormError
from thirdviewbench.data.survey.sources.formats.zip_members import (
    MalformedArchiveError,
    MissingMemberError,
)
from thirdviewbench.data.survey.sources.records import RowShapeError
from thirdviewbench.data.survey.worker.scrub import MergedKeysError
from thirdviewbench.workers import ProtocolError

# A text no UTF-8 encoder takes: a lone surrogate, which a JSON escape spells and a name read with surrogateescape carries.
BAD = "a\ud800"

# A second lone surrogate whose bytes pydantic spells in a location as it spells BAD's: a twin key.
TWIN = "a\udc00"

# A sentence planted beside a surrogate, which no line, no pickle and no traceback may carry.
PLANTED = "the planted sentence no line may carry"

# A mapping key planted in a document, a stored value no line and no pickle may carry.
PLANTED_KEY = "the planted key no pickle may carry"

# The one kind the rule refuses by.
NOT_UNICODE = "is not valid Unicode"

# The validators whose subtree the census reads as under the rule.
GUARDS = (valid_text, valid_path)

# The node kinds that run a validator over what they wrap: a constraint pydantic placed after the rule shows as one of these around the rule's own node.
VALIDATORS = ("function-after", "function-wrap")

# The node kinds that wrap one schema without validating it, read through on the way down to the rule's node.
THROUGH = ("default", "nullable", "function-before")

# The keys of a core schema node that hold no schema under them: a class, a function, a default value, a literal's values, a
# serializer, and the metadata, which the census never reads into.
SKIPPED = frozenset(
    {
        "metadata",
        "serialization",
        "cls",
        "cls_repr",
        "ref",
        "schema_ref",
        "config",
        "function",
        "discriminator",
        "expected",
        "members",
        "custom_error_type",
        "custom_error_message",
        "default",
        "default_factory",
        "computed_fields",
        "validation_alias",
        "serialization_alias",
    }
)

# The keys that place a sub-schema under a marker rather than a name.
MARKERS = {"keys_schema": "[key]", "extras_schema": "[extra]"}

# How pydantic names TextJson's definition in a core schema: the alias's qualified name, then its id.
TEXT_JSON_REF = f"{TextJson.__module__}.{TextJson.__name__}:"

# The fields of the contracts that are bytes, a Parquet column never written as JSON: none since the sessions pack's retired with the blob archive.
BYTES_FIELDS: set[str] = set()


def test_every_contract_model_reads_its_document_under_the_contract_rules() -> None:
    """Every model a module of thirdviewbench.contracts declares, a root model included, derives from the base that renders its refusal closed and raises it from None.

    So the rule holds by construction, and a new model takes it with its base. A parametrized
    RootModel[...] pydantic makes on the way is no declared model.
    """

    outside = [
        f"{module.__name__.rpartition('.')[2]}.{model.__name__}"
        for module, model in contract_models()
        if not (issubclass(model, ContractRules) and isinstance(model, ContractMeta))
    ]

    assert outside == []


def flags_under(
    node: dict[str, object], guarded: bool, bounded: bool
) -> tuple[bool, bool]:
    """The flags in force under the node: guarded once a function-after runs the text rule's validator, bounded once a function-before runs the depth measure."""

    function = node.get("function")
    inner = function.get("function") if isinstance(function, dict) else None
    if node["type"] == "function-after" and inner in GUARDS:
        guarded = True
    if node["type"] == "function-before" and inner is within_depth:
        bounded = True

    return guarded, bounded


def pydantic_s_own(function: object) -> bool:
    """Whether a validator function is pydantic's own, a length or a numeric constraint it applies as a validator of its own when the schema it meets is not a plain str, read through the partial it wraps it in."""

    module = getattr(getattr(function, "func", function), "__module__", "")

    return isinstance(module, str) and module.startswith("pydantic")


def guards_below(node: dict[str, object]) -> bool:
    """Whether the rule's own validator sits right under the node, through the wrappers that validate nothing: what a constraint placed after the rule looks like in the schema."""

    below = node.get("schema")
    while isinstance(below, dict):
        function = below.get("function")
        inner = function.get("function") if isinstance(function, dict) else None
        if below.get("type") == "function-after":
            return inner in GUARDS
        if below.get("type") not in THROUGH:
            return False
        below = below.get("schema")

    return False


def outside_the_rules(
    where: str, node: dict[str, object], guarded: bool, bounded: bool
) -> list[str]:
    """What the node breaks, as findings: a str or an instance check outside the text rule, a constraint placed after the rule, a value typed as anything, a plain validator, a bytes, TextJson outside the depth measure, extras untyped, locations by name."""

    kind = node["type"]
    found = []
    function = node.get("function")
    inner = function.get("function") if isinstance(function, dict) else None
    if kind in VALIDATORS and pydantic_s_own(inner) and guards_below(node):
        found.append(f"{where} constraint after the rule")
    if kind in ("str", "is-instance") and not guarded:
        found.append(f"{where} {kind}")
    if kind in ("any", "function-plain", "bytes"):
        found.append(f"{where} {kind}")
    if str(node.get("ref", "")).startswith(TEXT_JSON_REF) and not bounded:
        found.append(f"{where} JSON unbounded")
    if kind == "model":
        config = node.get("config", {})
        inner = node["schema"]
        assert isinstance(config, dict) and isinstance(inner, dict)
        if config.get("extra_fields_behavior") == "allow" and not (
            inner.get("type") == "model-fields" and inner.get("extras_schema")
        ):
            found.append(f"{where} extras untyped")
        if config.get("loc_by_alias", True) is False:
            found.append(f"{where} locations by name")

    return found


def findings_of(name: str, schema: object) -> list[str]:
    """Every node of a contract's core schema outside the rules, each as the model, the path of field names and markers to it, and the node's kind, as outside_the_rules() lists them.

    The schema is read whole by a stack of its own: every wrapper, every union choice, a
    labelled one stored as a tuple included, both sides of a mapping, every chain step, and
    every definition through the references that reach it, once per combination of the flags
    in force.
    """

    found = []
    table: dict[str, dict[str, object]] = {}
    visited: set[tuple[int, bool, bool]] = set()
    pending: list[tuple[object, tuple[str, ...], bool, bool]] = [
        (schema, (), False, False)
    ]
    while pending:
        node, path, guarded, bounded = pending.pop()
        if isinstance(node, (list, tuple)):
            pending.extend((item, path, guarded, bounded) for item in node)
            continue

        if not isinstance(node, dict):
            continue

        kind = node.get("type")
        if not isinstance(kind, str):
            pending.extend(
                (item, (*path, str(key)), guarded, bounded)
                for key, item in node.items()
            )
            continue

        where = ".".join((name, *path))
        if kind == "definitions":
            table.update((item["ref"], item) for item in node["definitions"])
            pending.append((node["schema"], path, guarded, bounded))
            continue

        if kind == "definition-ref":
            target = table.get(str(node["schema_ref"]))
            if target is None:
                found.append(f"{where} reference unknown")
                continue

            node = target

        mark = (id(node), guarded, bounded)
        if mark in visited:
            continue

        visited.add(mark)
        guarded, bounded = flags_under(node, guarded, bounded)
        found.extend(outside_the_rules(where, node, guarded, bounded))
        for key, value in node.items():
            if key in SKIPPED:
                continue

            below = (*path, MARKERS[key]) if key in MARKERS else path
            pending.append((value, below, guarded, bounded))

    return found


class Bare(BaseModel):
    """A model outside the rules, the census's control.

    A bare text, a mapping keyed by bare texts, a pattern put after the rule, which pydantic
    chains onto a second str, a length put after the rule, which pydantic wraps around the rule's
    node, a labelled union choice, which pydantic stores as a tuple, a JSON value under no depth
    measure, extra keys kept untyped, and locations by name.
    """

    model_config = ConfigDict(extra="allow", loc_by_alias=False)

    note: str
    table: dict[str, int]
    late: Annotated[Text, Field(pattern="^a")]
    early: Annotated[Text, Field(min_length=1)]
    labelled: Annotated[str, Tag("name")] | int
    raw: TextJson


def test_every_text_a_contract_declares_is_under_the_rule_the_census() -> None:
    """Over every contract model's core schema, every str is under the rule's validator, a mapping's keys, a union's members and the extra keys a model keeps among them; no field is typed as anything; every JSON value is measured.

    The one bytes field, a Parquet column, is the census's own list. The control is a model
    built here that breaks each rule once, which the same walk reports, each at its path.
    """

    found = [
        finding
        for module, model in contract_models()
        for finding in findings_of(
            f"{module.__name__.rpartition('.')[2]}.{model.__name__}",
            model.__pydantic_core_schema__,
        )
    ]

    assert set(found) & BYTES_FIELDS == BYTES_FIELDS
    assert [finding for finding in found if finding not in BYTES_FIELDS] == []
    assert sorted(findings_of("Bare", Bare.__pydantic_core_schema__)) == [
        "Bare extras untyped",
        "Bare locations by name",
        "Bare.early constraint after the rule",
        "Bare.labelled str",
        "Bare.late str",
        "Bare.note str",
        "Bare.raw JSON unbounded",
        "Bare.table.[key] str",
    ]


def writes(text: str) -> bool:
    """Whether pydantic's JSON writer takes the text."""

    try:
        to_json(text)
    except PydanticSerializationError:
        return False

    return True


@pytest.mark.parametrize(
    "text",
    ["", "plain", "\u00e9t\u00e9", "\U0001f600", BAD, "\udfffb", "\ud83d\ude00"],
    ids=[
        "empty",
        "ascii",
        "accented letters",
        "an astral character",
        "a lone high surrogate",
        "a lone low surrogate",
        "a surrogate pair as two code points",
    ],
)
def test_the_rule_s_predicate_is_the_one_the_json_writer_refuses(text: str) -> None:
    """encodable, the one predicate behind the rule, says of a text exactly what pydantic's JSON writer says of it: the writer's refusal is the rule's, read at the door instead of at the exit."""

    assert encodable(text) == writes(text)


class Note(Contract):
    """A contract of one text."""

    text: Text


def test_a_record_built_past_validation_is_refused_by_the_writer_as_the_last_line() -> (
    None
):
    """A record that skips the contract, model_construct, can hold a text the rule refuses: the writer refuses it at the exit, the last line that stands whatever the door missed; the door refuses the same text at its place."""

    with pytest.raises(PydanticSerializationError):
        Note.model_construct(text=BAD).model_dump_json()
    with pytest.raises(RefusalError) as refused:
        Note(text=BAD)

    assert str(refused.value) == f"text: {NOT_UNICODE}"
    assert BAD not in str(refused.value)
    assert Note(text="x").model_dump_json() == '{"text":"x"}'


class Carrying(Contract):
    """A contract holding a JSON object, as a call holds its arguments."""

    arguments: JsonObject


class Json(ContractRules, RootModel[BoundedJson], metaclass=ContractMeta):
    """A root model over one JSON value."""


def nested(depth: int, leaf: object) -> object:
    """The leaf under `depth` single-item lists."""

    value = leaf
    for _ in range(depth):
        value = [value]

    return value


def test_a_json_value_is_held_to_the_depth_the_writer_writes() -> None:
    """A JSON value JSON_DEPTH deep is accepted and WRITES, as a root, under a call's key and under an extra key; one level deeper is refused at the door by the depth rule, at the value's own place, as is one 2,000 deep.

    The door once took one level more than the writer wrote, so a record accepted at the
    contract failed at both production writers; the dump the rule read before that stopped
    converting at that depth and let the record through.
    """

    assert sys.getrecursionlimit() < 2000
    assert Json.model_validate(nested(JSON_DEPTH, "x")).model_dump_json()
    assert Carrying(arguments={"a": nested(JSON_DEPTH, "x")}).model_dump_json()
    assert Block(type="text", key=nested(JSON_DEPTH, "x")).model_dump_json()

    with pytest.raises(RefusalError) as root:
        Json.model_validate(nested(JSON_DEPTH + 1, "x"))
    with pytest.raises(RefusalError) as keyed:
        Carrying(arguments={"a": nested(JSON_DEPTH + 1, BAD)})
    with pytest.raises(RefusalError) as extra:
        Block(type="text", key=nested(JSON_DEPTH + 1, "x"))
    with pytest.raises(RefusalError) as deep:
        Carrying(arguments={"a": nested(2000, BAD)})

    assert str(root.value) == JsonReason.TOO_DEEP
    assert str(keyed.value) == f"arguments key 1 of 1: {JsonReason.TOO_DEEP}"
    assert str(extra.value) == f"key 2 of 2: {JsonReason.TOO_DEEP}"
    assert str(deep.value) == f"arguments key 1 of 1: {JsonReason.TOO_DEEP}"
    for refused in (root, keyed, extra, deep):
        assert refused.value.kinds() == [("value_error", JsonReason.TOO_DEEP)]
        assert BAD not in str(refused.value)


@dataclass(frozen=True)
class Point:
    """A dataclass a document outside JSON may carry."""

    text: str


class Mood(Enum):
    """An enum whose value is a tuple."""

    MIXED = ("good", "bad")


@pytest.mark.parametrize(
    "value",
    [frozenset({Point("x")}), Mood.MIXED, b"x", {"x"}, Point(BAD)],
    ids=[
        "a frozenset of dataclasses",
        "a tuple-valued enum member",
        "bytes",
        "a set",
        "a dataclass holding the text",
    ],
)
def test_a_value_of_no_json_kind_is_refused_as_a_tag_outside_the_union(
    value: object,
) -> None:
    """Under a JSON object, a value whose type is no JSON kind is refused as a tag outside TextJson's union, at the key's place, with nothing of the value in the line.

    The dump the rule once read crashed on a frozenset of dataclasses and let an enum's tuple
    value through to the writer.
    """

    with pytest.raises(RefusalError) as refused:
        Carrying(arguments={"a": value})

    assert refused.value.kinds() == [("union_tag_invalid", None)]
    assert (
        str(refused.value)
        == "arguments key 1 of 1: union_tag_invalid under a callable discriminator"
    )
    assert BAD not in str(refused.value)


class Key(StrEnum):
    """A string enum a document may key a mapping by, one member over a text the rule refuses."""

    GOOD = "good"
    BAD = BAD


def test_a_text_under_a_json_object_is_refused_at_its_place_a_key_as_the_key() -> None:
    """A text anywhere under a JSON object is refused where pydantic finds it: a value by its key's place, a nested one through its indices and keys, a key itself by the key marker; the tags pydantic writes for the JSON kinds print nowhere.

    A plain key is refused by the rule's kind; a string enum key by pydantic's own, since
    pydantic copies a str subclass before any validator reads it. The dump the rule once read
    handed an enum key to the renderer as a part and failed with a TypeError.
    """

    with pytest.raises(RefusalError) as value:
        Carrying(arguments={"a": BAD})
    with pytest.raises(RefusalError) as nested_value:
        Carrying(arguments={"a": [{"b": BAD}]})
    with pytest.raises(RefusalError) as key:
        Carrying(arguments={"x": 1, BAD: 2})
    with pytest.raises(RefusalError) as enum_key:
        Carrying(arguments={Key.BAD: 1})

    assert str(value.value) == f"arguments key 1 of 1: {NOT_UNICODE}"
    assert (
        str(nested_value.value) == f"arguments key 1 of 1, 0 key 1 of 1: {NOT_UNICODE}"
    )
    assert str(key.value) == f"arguments key 2 of 2, [key]: {NOT_UNICODE}"
    assert enum_key.value.kinds() == [("string_unicode", None)]
    assert str(enum_key.value).startswith("arguments key 1 of 1, [key]: ")
    assert BAD not in str(enum_key.value)
    assert Carrying(arguments={Key.GOOD: [1, {"b": None}]}).model_dump_json()


def test_a_key_pydantic_spells_like_another_is_placed_by_the_refused_key_itself() -> (
    None
):
    """Pydantic writes a key that is no valid Unicode into its location with the surrogate's bytes replaced, so two keys can share one spelling: a valid key spelled like the replacement, or two surrogates alike.

    A refused key is placed by the key itself, the error's own input, so each twin prints its
    own position; a text under a twin key, whose key the input says nothing about, prints the
    key as `a key` whichever twin holds it, and its value is followed no further. The renderer
    once took the first key of the spelling, so the second twin printed as the first, then
    resolved an ancestor key by the leaf's input, so a list under one twin printed as the other's.
    """

    with pytest.raises(RefusalError) as valid_twin:
        Carrying(arguments={in_location(BAD): 1, BAD: 2})
    with pytest.raises(RefusalError) as twins:
        Carrying(arguments={BAD: 1, TWIN: 2})
    with pytest.raises(RefusalError) as under_first:
        Carrying(arguments={in_location(BAD): [BAD], BAD: 0})
    with pytest.raises(RefusalError) as under_second:
        Carrying(arguments={BAD: 0, in_location(BAD): [BAD]})

    assert in_location(BAD) == in_location(TWIN)
    assert str(valid_twin.value) == f"arguments key 2 of 2, [key]: {NOT_UNICODE}"
    assert twins.value.problems() == [
        f"arguments key 1 of 2, [key]: {NOT_UNICODE}",
        f"arguments key 2 of 2, [key]: {NOT_UNICODE}",
    ]
    assert under_first.value.problems() == [
        f"arguments a key, 0: {NOT_UNICODE}",
        f"arguments key 2 of 2, [key]: {NOT_UNICODE}",
    ]
    assert under_second.value.problems() == [
        f"arguments key 1 of 2, [key]: {NOT_UNICODE}",
        f"arguments a key, 0: {NOT_UNICODE}",
    ]


def test_an_extra_key_s_value_is_a_json_value_and_an_extra_key_itself_is_pydantic_s() -> (
    None
):
    """A model that keeps its extra keys types them as JSON values, so a text under one is refused at the key's place through the value's shape, and a value of no JSON kind as a tag outside the union; a key that is no valid Unicode pydantic refuses itself.

    The key's refusal is pydantic's own kind, before any place is known. The dump the rule once
    read refused such a key with a UnicodeEncodeError and placed an extra's text under no shape.
    """

    with pytest.raises(RefusalError) as value:
        Block(type="text", key=BAD)
    with pytest.raises(RefusalError) as nested_value:
        Block(type="text", key=["x", {"k": BAD}])
    with pytest.raises(RefusalError) as kind:
        Block(type="text", key=Point("x"))
    with pytest.raises(RefusalError) as key:
        Block(type="text", **{BAD: 1})

    assert str(value.value) == f"key 2 of 2: {NOT_UNICODE}"
    assert str(nested_value.value) == f"key 2 of 2, 1 key 1 of 1: {NOT_UNICODE}"
    assert str(kind.value) == (
        "key 2 of 2: union_tag_invalid under a callable discriminator"
    )
    assert key.value.kinds() == [("string_unicode", None)]
    assert BAD not in str(key.value)
    assert Block(type="text", key={"k": [1, "x"]}).model_extra == {
        "key": {"k": [1, "x"]}
    }


class Aliased(Contract):
    """A contract that keeps its extra keys, with a field read by its alias."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: JsonObject = Field(init=False)

    flag: bool = Field(alias="isFlag")


class ByName(Contract):
    """A contract that validates by name beside the alias, as the draft records do, with a JSON object under an alias."""

    model_config = ConfigDict(validate_by_name=True)

    flag: bool = Field(alias="isFlag")
    table: JsonObject = Field(alias="tableJson", default_factory=dict)


def test_a_model_that_validates_by_name_names_a_field_by_the_spelling_the_document_used() -> (
    None
):
    """Where a model takes a field by its name beside its alias, pydantic writes the spelling the document used in the location, and the renderer names the field by it, the JSON shape under it read on: the draft request's schema by name or alias.

    The renderer once named an aliased field by its alias alone, so a by-name key read as a
    stray key and a text under it printed as a chain of unknown keys.
    """

    with pytest.raises(RefusalError) as by_name:
        ByName(flag=True, table={"one": [BAD]})
    with pytest.raises(RefusalError) as by_alias:
        ByName(isFlag=True, tableJson={"one": [BAD]})
    with pytest.raises(RefusalError) as named_flag:
        ByName(flag="x")
    with pytest.raises(RefusalError) as drafted:
        DraftRequest(
            id="x",
            messages=[{"role": "user", "content": "hi"}],
            reply_schema={"one": [BAD]},
        )

    assert str(by_name.value) == f"table key 1 of 1, 0: {NOT_UNICODE}"
    assert str(by_alias.value) == f"tableJson key 1 of 1, 0: {NOT_UNICODE}"
    assert str(named_flag.value).startswith("flag: Input should be a valid boolean")
    assert str(drafted.value) == f"reply_schema key 1 of 1, 0: {NOT_UNICODE}"
    assert ByName(flag=True, table={"one": ["x"]}).model_dump_json()


def test_a_declared_field_is_named_by_its_alias_and_an_extra_spelled_like_its_name_is_an_extra() -> (
    None
):
    """A field with an alias is populated by the alias alone, so pydantic writes the alias in its location and a key spelled like the field's name is an extra the model keeps: the field prints by the alias, the extra by its position and its JSON shape.

    Every contract keeps pydantic's locations by alias, so the two spellings never meet. The
    renderer once matched a part against the name too, took the extra for the bool field and lost
    the place of the text under it.
    """

    by_name = [
        f"{module.__name__.rpartition('.')[2]}.{model.__name__}"
        for module, model in contract_models()
        if model.model_config.get("loc_by_alias", True) is False
    ]

    with pytest.raises(RefusalError) as twin:
        Aliased(isFlag=True, flag={"k": BAD})
    with pytest.raises(RefusalError) as field:
        Aliased(isFlag="x")

    assert by_name == []
    assert str(twin.value) == f"key 2 of 2, key 1 of 1: {NOT_UNICODE}"
    assert (
        str(field.value)
        == "isFlag: Input should be a valid boolean, unable to interpret input"
    )
    assert Aliased(isFlag=True, flag="x").model_extra == {"flag": "x"}


# A user line of a scan log, its one aliased field spelled by its Python name: an extra under the model's own naming, the field under a call that takes names.
NAMED_LINE = {
    "type": "user",
    "uuid": "00000000-0000-4000-8000-000000000000",
    "timestamp": "2026-01-01T00:00:00Z",
    "is_meta": "x",
}


def test_a_call_s_own_naming_reads_the_location_by_the_spellings_it_took() -> None:
    """Pydantic takes by_alias and by_name on each validation call: a call that takes names populates an aliased field from its Python name, and the renderer reads the location by that naming, with the document at hand.

    In JSON, with no document, the model's typed extras could hold the same key, so the reading
    that prints no key stands; under the model's own naming the same key is an extra.

    The renderer once read the model's static configuration alone, so the field refused under a
    by-name call printed as an extra by position.
    """

    with pytest.raises(RefusalError) as by_name:
        UserLine.model_validate(NAMED_LINE, by_name=True)
    with pytest.raises(RefusalError) as by_name_strings:
        UserLine.model_validate_strings(NAMED_LINE, by_name=True)
    with pytest.raises(RefusalError) as by_name_json:
        UserLine.model_validate_json(json.dumps(NAMED_LINE), by_name=True)
    with pytest.raises(RefusalError) as by_alias:
        UserLine.model_validate({**NAMED_LINE, "isMeta": "x"})

    for refused in (by_name, by_name_strings):
        assert str(refused.value).startswith("is_meta: Input should be a valid boolean")
    assert str(by_name_json.value) == "a key: Input should be a valid boolean"
    assert str(by_alias.value) == "isMeta: Input should be a valid boolean"
    own = UserLine.model_validate(NAMED_LINE)
    assert (own.is_meta, own.model_extra) == (False, {"is_meta": "x"})


class Shut(Contract):
    """A contract that forbids extra keys, with one aliased field."""

    model_config = ConfigDict(extra="forbid")

    flag: bool = Field(alias="isFlag")


def test_a_document_holding_both_spellings_of_a_field_keeps_the_later_one_as_a_key() -> (
    None
):
    """Pydantic reads a field's spellings in order, the alias before the name, and takes the first the document holds: under a by-name call a document holding both spellings populates the field from the alias and keeps the name-spelled key beside it.

    The renderer places that key as an extra, with the JSON shape under it where the model
    types its extras, and by position where the model forbids extras, through each method; with
    no document at hand, in JSON, the shape under the key decides, and a key with nothing under
    it reads as the field. The renderer once took every enabled spelling for the field.
    """

    named = {key: value for key, value in NAMED_LINE.items() if key != "is_meta"}
    both = {**named, "isMeta": True, "is_meta": {"k": [BAD]}}
    with pytest.raises(RefusalError) as kept:
        UserLine.model_validate(both, by_name=True)
    with pytest.raises(RefusalError) as shut:
        Shut.model_validate({"isFlag": True, "flag": 1}, by_name=True)
    with pytest.raises(RefusalError) as shut_strings:
        Shut.model_validate_strings({"isFlag": "true", "flag": "1"}, by_name=True)
    with pytest.raises(RefusalError) as shut_json:
        Shut.model_validate_json('{"isFlag": true, "flag": 1}', by_name=True)

    assert str(kept.value) == f"key 5 of 5, key 1 of 1, 0: {NOT_UNICODE}"
    assert str(shut.value) == "key 2 of 2: Extra inputs are not permitted"
    assert str(shut_strings.value) == "key 2 of 2: Extra inputs are not permitted"
    assert str(shut_json.value) == "a key: Extra inputs are not permitted"
    accepted = UserLine.model_validate_json(
        json.dumps({**named, "isMeta": True, "is_meta": {"k": 1}}), by_name=True
    )
    assert (accepted.is_meta, accepted.model_extra) == (True, {"is_meta": {"k": 1}})
    assert UserLine.model_validate_strings(
        {**NAMED_LINE, "isMeta": "true"}, by_name=True
    ).model_extra == {"is_meta": "x"}


def test_a_validation_call_takes_no_extra_option_on_a_contract() -> None:
    """Pydantic's per-call extra option would let a model that forbids extra keys keep them unread, texts no rule saw among them, reachable through model_extra and dict(model) and written by no dump.

    The three validation methods refuse the option on every contract, typed extras or none, and
    construct nothing.
    """

    document = {"path": "one", "k": BAD}
    calls = [
        lambda: FileEntry.model_validate(document, extra="allow"),
        lambda: FileEntry.model_validate_strings(document, extra="allow"),
        lambda: FileEntry.model_validate_json(json.dumps(document), extra="allow"),
        lambda: UserLine.model_validate(NAMED_LINE, extra="allow"),
        lambda: FileEntry.model_validate({"path": "one"}, extra="forbid"),
    ]

    for call in calls:
        with pytest.raises(TypeError, match="takes no extra on a validation call"):
            call()

    assert FileEntry.model_validate({"path": "one"}).path == "one"


class Box(Contract):
    """A contract holding an entry under an alias, the entry forbidding extra keys."""

    item: FileEntry = Field(alias="entry")


class Switch(Contract):
    """A contract holding a union of two plain kinds under an alias."""

    flag: bool | int = Field(alias="isFlag")


def test_a_by_name_key_without_its_alias_keeps_the_field_under_it_in_every_form() -> (
    None
):
    """A document naming an aliased field by its Python name alone, under a by-name call, populates the field, and what pydantic refuses under it, a nested model's extra key or a union choice, is placed under the field in every form, JSON included.

    The renderer once read a following part the field could not place as an extra's, and lost
    the field in JSON, where no document says which spelling was used.
    """

    nested = {"item": {"path": "one", "k": "x"}}
    with pytest.raises(RefusalError) as by_name_json:
        Box.model_validate_json(json.dumps(nested), by_name=True)
    with pytest.raises(RefusalError) as by_name:
        Box.model_validate(nested, by_name=True)
    with pytest.raises(RefusalError) as by_name_strings:
        Box.model_validate_strings(nested, by_name=True)
    with pytest.raises(RefusalError) as by_alias_json:
        Box.model_validate_json(json.dumps({"entry": nested["item"]}))
    with pytest.raises(RefusalError) as choice_json:
        Switch.model_validate_json('{"flag": "x"}', by_name=True)
    with pytest.raises(RefusalError) as choice:
        Switch.model_validate({"flag": "x"}, by_name=True)
    with pytest.raises(RefusalError) as choice_strings:
        Switch.model_validate_strings({"flag": "x"}, by_name=True)

    assert str(by_name_json.value) == "item: a key: Extra inputs are not permitted"
    assert str(by_name.value) == "item: key 2 of 2: Extra inputs are not permitted"
    assert (
        str(by_name_strings.value) == "item: key 2 of 2: Extra inputs are not permitted"
    )
    assert str(by_alias_json.value) == "entry: a key: Extra inputs are not permitted"
    for refused in (choice_json, choice, choice_strings):
        assert [line.split(":")[0] for line in refused.value.problems()] == [
            "flag.bool",
            "flag.int",
        ]
    assert (
        Box.model_validate({"item": {"path": "one"}}, by_name=True).item.path == "one"
    )


class Record(Contract):
    """A contract with typed extras and one aliased field per schema kind: a mapping of models, a model, a union of plain kinds, a tagged union, a list of models."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    __pydantic_extra__: JsonObject = Field(init=False)

    table: dict[Text, FileEntry] = Field(alias="data", default_factory=dict)
    item: FileEntry | None = Field(alias="entry", default=None)
    flag: bool | int = Field(alias="isFlag", default=False)
    which: SourceEntry | None = Field(alias="declared", default=None)
    items: list[FileEntry] = Field(alias="listed", default_factory=list)


def refusals_of(
    document: dict[str, object], text: str | None = None, strings: bool = True
) -> list[str]:
    """The first problem of the document under Record by name through model_validate, model_validate_json over `text` (the document's JSON where None) and, where the strings validator takes the shape, model_validate_strings.

    Python forms have the document to count in, JSON has not; the strings validator takes no
    list of records.
    """

    found = []
    with pytest.raises(RefusalError) as python:
        Record.model_validate(document, by_name=True)
    found.append(str(python.value))
    with pytest.raises(RefusalError) as in_json:
        Record.model_validate_json(
            json.dumps(document) if text is None else text, by_name=True
        )
    found.append(str(in_json.value))
    if strings:
        with pytest.raises(RefusalError) as as_strings:
            Record.model_validate_strings(document, by_name=True)
        found.append(str(as_strings.value))

    return found


def test_every_part_of_a_location_is_placed_by_the_schema_under_the_call_s_naming() -> (
    None
):
    """The renderer places each part of pydantic's location by the core schema at that level, under the call's naming: a field by its enabled spelling, a key under a mapping or the extras, a choice's label, a tagged union's tag, an index under a list.

    Where a key is spelled like a field's enabled name, the document says which spelling pydantic
    took; without one, the extras' reading stands wherever the schema under the extras places the
    rest of the location by structure, a union choice spelled like a JSON kind's tag included, since
    that reading prints no key. The renderer once read a key spelled like a JSON kind as evidence
    of an extra, and let a stored key spelled like a field's name reach the line under a field a
    key also matched.
    """

    forbidden = "Extra inputs are not permitted"
    finite = "Input should be a finite number"

    assert refusals_of(
        {"data": {}, "table": {"path": float("inf")}},
        '{"data":{},"table":{"path":1e400}}',
        strings=False,
    ) == [f"key 2 of 2, key 1 of 1: {finite}", f"a key, a key: {finite}"]
    with pytest.raises(RefusalError) as over_name:
        Record.model_validate_strings(
            {"data": {}, "table": {"path": BAD}}, by_name=True
        )
    assert str(over_name.value) == f"key 2 of 2, key 1 of 1: {NOT_UNICODE}"
    assert refusals_of({"item": {"path": "one", "list": "x"}}) == [
        f"item: key 2 of 2: {forbidden}",
        f"item: a key: {forbidden}",
        f"item: key 2 of 2: {forbidden}",
    ]
    assert refusals_of({"table": {"one": {"path": "a/b", "k": "x"}}}) == [
        f"table key 1 of 1: key 2 of 2: {forbidden}",
        f"table a key: a key: {forbidden}",
        f"table key 1 of 1: key 2 of 2: {forbidden}",
    ]
    assert [line.split(":")[0] for line in refusals_of({"flag": "x"})] == [
        "flag.bool",
        "a key",
        "flag.bool",
    ]
    assert (
        refusals_of({"which": {"kind": "glob", "path": "a/b.json"}})
        == [f"which.glob.path: {EntryReason.NO_PATTERN}"] * 3
    )
    assert refusals_of({"items": [{"path": "one", "k": "x"}]}, strings=False) == [
        f"items.0: key 2 of 2: {forbidden}",
        f"items.0: a key: {forbidden}",
    ]
    with pytest.raises(RefusalError) as by_alias:
        Record.model_validate_json('{"data":{"one":{"path":"a/b","k":"x"}}}')
    assert str(by_alias.value) == f"data a key: a key: {forbidden}"
    assert Record.model_validate({"table": {"one": {"path": "a/b"}}}, by_name=True)


class Nested(Contract):
    """A contract whose one mapping field takes a validation alias a document key may equal."""

    token: dict[Text, float] = Field(validation_alias="stored-key-marker")


class Envelope(Contract):
    """A contract with typed extras whose mapping of Nested records sits under an alias, so a by-name document can hold the field's name as an extra."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    __pydantic_extra__: JsonObject = Field(init=False)

    lookup: dict[Text, Nested] = Field(alias="wire", default_factory=dict)


class Entry(Contract):
    """A contract that forbids extra keys, a union member's field."""

    model_config = ConfigDict(extra="forbid")

    code: Text


class Left(Contract):
    """One member of a union pydantic labels by the validators wrapping it: its entry under part."""

    part: Entry

    @model_validator(mode="wrap")
    @classmethod
    def wrap(cls, value: object, handler: ModelWrapValidatorHandler[Left]) -> Left:
        """Pass; the wrap's name is the label pydantic writes for the member."""

        return handler(value)


class Right(Contract):
    """The other member under the same label: its entry under payload."""

    payload: Entry

    @model_validator(mode="wrap")
    @classmethod
    def wrap(cls, value: object, handler: ModelWrapValidatorHandler[Right]) -> Right:
        """Pass; the same name, so the two members share one label."""

        return handler(value)


class EitherSide(Contract):
    """A contract holding the two members, in both orders."""

    one: Left | Right = Field(default_factory=lambda: Left(part=Entry(code="0")))
    two: Right | Left = Field(default_factory=lambda: Left(part=Entry(code="0")))


def test_a_location_both_readings_place_is_read_as_the_extras_with_no_document() -> (
    None
):
    """Where a key is spelled like a field's name and the schemas under the field and under the typed extras both place the rest of the location and its ending, the document decides; with none the extras' reading stands, every part a key by place.

    A field's name is never a stored value and a key may be, so that reading fails closed.

    The field reading once won the tie, so a stored key equal to a nested field's alias reached
    the line from the JSON form.
    """

    with pytest.raises(RefusalError) as in_json:
        Envelope.model_validate_json(
            '{"wire":{},"lookup":{"stored-key-marker":1e400}}', by_name=True
        )
    with pytest.raises(RefusalError) as python:
        Envelope.model_validate(
            {"wire": {}, "lookup": {"stored-key-marker": float("inf")}}, by_name=True
        )
    with pytest.raises(RefusalError) as strings:
        Envelope.model_validate_strings(
            {"wire": {}, "lookup": {"stored-key-marker": BAD}}, by_name=True
        )

    assert str(in_json.value) == "a key, a key: Input should be a finite number"
    assert (
        str(python.value) == "key 2 of 2, key 1 of 1: Input should be a finite number"
    )
    assert str(strings.value) == f"key 2 of 2, key 1 of 1: {NOT_UNICODE}"
    for refused in (in_json, python, strings):
        assert "stored-key-marker" not in str(refused.value)
        assert "stored-key-marker" not in "".join(refused.value.problems())
    assert Envelope.model_validate_json(
        '{"lookup":{"a":{"stored-key-marker":{"x":1.5}}}}', by_name=True
    ).lookup["a"].token == {"x": 1.5}


class Number(Contract):
    """A contract of one count."""

    qty: int


class Counts(Contract):
    """A contract with typed extras whose mapping of mappings of mappings of counts sits under an alias."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    __pydantic_extra__: JsonObject = Field(init=False)

    table: dict[Text, dict[Text, dict[Text, Number]]] = Field(
        alias="data", default_factory=dict
    )


def test_a_key_spelled_like_the_marker_and_an_error_outside_the_field_s_kind_keep_the_extras() -> (
    None
):
    """A mapping key spelled like pydantic's key marker below the planted alias is followed as a key, and an error whose type the field's leaf would not raise, a count given infinity, does not reject the extras' reading.

    With no document every part prints as a key, with one by position.

    The walk once read a key marker's spelling before the end as a failed marker and a type's
    terminal as grounds to reject the extras, so the field reading printed the stored keys.
    """

    with pytest.raises(RefusalError) as marker_json:
        Envelope.model_validate_json(
            '{"wire":{},"lookup":{"stored-key-marker":{"[key]":1e400}}}', by_name=True
        )
    with pytest.raises(RefusalError) as marker_python:
        Envelope.model_validate(
            {"wire": {}, "lookup": {"stored-key-marker": {"[key]": float("inf")}}},
            by_name=True,
        )
    with pytest.raises(RefusalError) as count_json:
        Counts.model_validate_json(
            '{"data":{},"table":{"k1":{"k2":{"k3":{"qty":1e400}}}}}', by_name=True
        )
    with pytest.raises(RefusalError) as count_python:
        Counts.model_validate(
            {"data": {}, "table": {"k1": {"k2": {"k3": {"qty": float("inf")}}}}},
            by_name=True,
        )

    finite = "Input should be a finite number"
    assert str(marker_json.value) == f"a key, a key, a key: {finite}"
    assert str(marker_python.value) == f"key 2 of 2, key 1 of 1, key 1 of 1: {finite}"
    assert str(count_json.value) == f"a key, a key, a key, a key, a key: {finite}"
    assert (
        str(count_python.value)
        == f"key 2 of 2, key 1 of 1, key 1 of 1, key 1 of 1, key 1 of 1: {finite}"
    )
    for refused in (marker_json, marker_python, count_json, count_python):
        assert "stored-key-marker" not in str(refused.value)
        assert "k1" not in str(refused.value) and "qty" not in str(refused.value)
    fraction = Counts.model_validate_json(
        '{"data":{},"table":{"k1":{"k2":{"k3":{"qty":1.1}}}}}', by_name=True
    )
    assert fraction.model_extra == {"table": {"k1": {"k2": {"k3": {"qty": 1.1}}}}}


def test_a_forbidden_key_under_one_of_two_members_of_one_label_keeps_the_member() -> (
    None
):
    """Two union members pydantic labels alike are told apart by the rest of the location and the error's ending: a forbidden key under a member's nested record is a stray key under it, so the member prints by its class and field in every form and order.

    The disambiguation once rejected the member when its nested record refused a stray key.
    """

    shape = shape_of(EitherSide)
    root = shape.entered(shape.root)
    assert root is not None
    for field in ("one", "two"):
        union = shape.entered(fields_of(shape, root)[field]["schema"])
        assert union is not None and union["type"] == "union"
        assert len({label for label, _ in shape.choices(union)}) == 1

    document = {"part": {"code": "3", "bad": "x"}}
    forbidden = "Extra inputs are not permitted"
    expected = {
        "one": (
            [f"one.Left.part: a key: {forbidden}", "one.Right.payload: Field required"],
            [
                f"one.Left.part: key 2 of 2: {forbidden}",
                "one.Right.payload: Field required",
            ],
        ),
        "two": (
            ["two.Right.payload: Field required", f"two.Left.part: a key: {forbidden}"],
            [
                "two.Right.payload: Field required",
                f"two.Left.part: key 2 of 2: {forbidden}",
            ],
        ),
    }
    for field, (in_json, in_python) in expected.items():
        with pytest.raises(RefusalError) as json_form:
            EitherSide.model_validate_json(json.dumps({field: document}))
        with pytest.raises(RefusalError) as python_form:
            EitherSide.model_validate({field: document})
        with pytest.raises(RefusalError) as strings_form:
            EitherSide.model_validate_strings({field: document})

        assert json_form.value.problems() == in_json
        assert python_form.value.problems() == in_python
        assert strings_form.value.problems() == in_python
    assert EitherSide(one={"payload": {"code": "1"}}).one == Right(
        payload=Entry(code="1")
    )


# A text under a pattern, the keys of a mapping the test types its extras by.
Label = Annotated[str, Field(pattern=r"^[a-z]+$"), TEXT_RULE]


class Focus(Contract):
    """A contract whose one count takes an alias a document key may equal."""

    target: int = Field(0, alias="HiddenKey")


class Form(Contract):
    """A contract with extras typed as mappings of patterned keys, its Focus under an alias, so a by-name document can hold the field's name as an extra whose key fails."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[Text, dict[Label, int]] = Field(init=False)

    detail: Focus = Field(alias="canonical", default_factory=Focus)


class Row(Contract):
    """A contract of one text, a mapping's value."""

    code: Text


class Rows(Contract):
    """One member of a pair pydantic labels alike: a mapping of rows under patterned keys."""

    rows: dict[Label, Row]

    @model_validator(mode="wrap")
    @classmethod
    def wrap(cls, value: object, handler: ModelWrapValidatorHandler[Rows]) -> Rows:
        """Pass; the wrap's name is the label."""

        return handler(value)


class Ledger(Contract):
    """The other member under the same label: one row."""

    ledger: Row

    @model_validator(mode="wrap")
    @classmethod
    def wrap(cls, value: object, handler: ModelWrapValidatorHandler[Ledger]) -> Ledger:
        """Pass; the same name, so the two members share one label."""

        return handler(value)


class Chosen(Contract):
    """A contract holding the pair in both orders."""

    chosen: Rows | Ledger = Field(default_factory=lambda: Ledger(ledger=Row(code="0")))
    reverse: Ledger | Rows = Field(default_factory=lambda: Ledger(ledger=Row(code="0")))


def test_a_key_s_own_refusal_ends_the_location_at_its_mapping() -> None:
    """Pydantic's location under a mapping has two forms, `key, ...` for the value under the key and `key, [key]` for the key itself: the second ends at the mapping, so the extras' reading places it and the stored key prints by place in every form.

    A one-label member holding such a mapping keeps its name.

    The walk once followed the key into the value and rejected the marker there, so the field
    reading printed the stored key.
    """

    pattern = "String should match pattern '^[a-z]+$'"
    with pytest.raises(RefusalError) as in_json:
        Form.model_validate_json(
            '{"canonical":{},"detail":{"HiddenKey":1}}', by_name=True
        )
    with pytest.raises(RefusalError) as python:
        Form.model_validate({"canonical": {}, "detail": {"HiddenKey": 1}}, by_name=True)
    with pytest.raises(RefusalError) as strings:
        Form.model_validate_strings(
            {"canonical": {}, "detail": {"HiddenKey": "1"}}, by_name=True
        )

    assert str(in_json.value) == f"a key, a key, [key]: {pattern}"
    assert str(python.value) == f"key 2 of 2, key 1 of 1, [key]: {pattern}"
    assert str(strings.value) == f"key 2 of 2, key 1 of 1, [key]: {pattern}"
    for refused in (in_json, python, strings):
        assert "HiddenKey" not in str(refused.value)

    rows = {"rows": {"Bad Key": {"code": "x"}}}
    marker = {"rows": {"[key]": {"code": "x"}}}
    expected = {
        ("chosen", "Bad Key"): [
            "chosen.Rows.rows {}, [key]: " + pattern,
            "chosen.Ledger.ledger: Field required",
        ],
        ("reverse", "Bad Key"): [
            "reverse.Ledger.ledger: Field required",
            "reverse.Rows.rows {}, [key]: " + pattern,
        ],
        ("chosen", "[key]"): [
            "chosen.Rows.rows {}, [key]: " + pattern,
            "chosen.Ledger.ledger: Field required",
        ],
    }
    for (field, key), lines in expected.items():
        document = {field: rows if key == "Bad Key" else marker}
        with pytest.raises(RefusalError) as json_form:
            Chosen.model_validate_json(json.dumps(document))
        with pytest.raises(RefusalError) as python_form:
            Chosen.model_validate(document)
        with pytest.raises(RefusalError) as strings_form:
            Chosen.model_validate_strings(document)

        assert json_form.value.problems() == [line.format("a key") for line in lines]
        assert python_form.value.problems() == [
            line.format("key 1 of 1") for line in lines
        ]
        assert strings_form.value.problems() == [
            line.format("key 1 of 1") for line in lines
        ]
        assert "Bad Key" not in "".join(json_form.value.problems())


# The two spellings of a union of keys, a patterned text beside one literal, in both orders.
Mark = Literal["*"]
Keys = Label | Mark
Syek = Mark | Label


class Packet(Contract):
    """Form with the extras' inner keys a union: the key's own location goes on after the marker."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[Text, dict[Keys, int]] = Field(init=False)

    detail: Focus = Field(alias="canonical", default_factory=Focus)


class Tekcap(Contract):
    """Packet with the union's members in the other order."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[Text, dict[Syek, int]] = Field(init=False)

    detail: Focus = Field(alias="canonical", default_factory=Focus)


def each_form(
    model: type[Contract],
    document: dict[str, object],
    strings: dict[str, object] | None = None,
    **options: object,
) -> tuple[list[str], list[str], list[str]]:
    """The problems of the document under the model through model_validate_json, model_validate and model_validate_strings, the last over `strings` where the document's leaves are no texts."""

    with pytest.raises(RefusalError) as in_json:
        model.model_validate_json(json.dumps(document), **options)
    with pytest.raises(RefusalError) as python:
        model.model_validate(document, **options)
    with pytest.raises(RefusalError) as as_strings:
        model.model_validate_strings(
            document if strings is None else strings, **options
        )

    return (
        in_json.value.problems(),
        python.value.problems(),
        as_strings.value.problems(),
    )


PATTERN = "String should match pattern '^[a-z]+$'"
STAR = "Input should be '*'"


def test_a_key_s_own_location_follows_the_marker_under_a_union_of_keys() -> None:
    """Pydantic writes a refused key's own location after the marker, a union of keys by the member's label, and the walk reads it under the keys' schema.

    So the member prints by its name and the stored key by place, in both member orders, under
    both spellings of the field beside it, through all three methods.

    The walk once read the marker as the location's end alone, so a label after it left the
    extras' reading unplaced and the field's stood: the stored key printed as the field's alias.
    """

    document: dict[str, object] = {"canonical": {}, "detail": {"HiddenKey": 1}}
    strings: dict[str, object] = {"canonical": {}, "detail": {"HiddenKey": "1"}}
    members = {Packet: ["str", "Literal"], Tekcap: ["Literal", "str"]}
    for model, order in members.items():
        for naming in ({"by_name": True}, {}):
            in_json, python, as_strings = each_form(model, document, strings, **naming)
            ends = [
                f"[key].{member}: {PATTERN if member == 'str' else STAR}"
                for member in order
            ]
            assert in_json == [f"a key, a key, {end}" for end in ends]
            assert python == [f"key 2 of 2, key 1 of 1, {end}" for end in ends]
            assert as_strings == python
            assert "HiddenKey" not in "".join(in_json + python)
    with pytest.raises(RefusalError) as by_alias:
        Packet.model_validate_json('{"canonical":{"HiddenKey":"x"}}')
    assert by_alias.value.problems() == [
        "canonical.HiddenKey: Input should be a valid integer, unable to parse string as an integer"
    ]


class Keyed(Contract):
    """A contract whose extras' own keys are the union."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[Keys, int] = Field(init=False)

    detail: int = 0


class Deyek(Contract):
    """Keyed with the union's members in the other order."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[Syek, int] = Field(init=False)

    detail: int = 0


def test_an_extra_key_s_own_location_follows_the_key_with_no_marker() -> None:
    """Pydantic-core's model validator writes an extra key's own location right after the key, with no marker, the form a mapping's marker tells apart.

    The walk reads it under the extras' values where they place it, else under the extras' keys,
    so the member prints by name and the stored key by place.

    No contract types its extras by a union of keys; the production is pinned for the walk.
    """

    members = {Keyed: ["str", "Literal"], Deyek: ["Literal", "str"]}
    for model, order in members.items():
        in_json, python, as_strings = each_form(
            model, {"HiddenKey": 1}, {"HiddenKey": "1"}
        )
        ends = [f"{member}: {PATTERN if member == 'str' else STAR}" for member in order]
        assert in_json == [f"a key, {end}" for end in ends]
        assert python == [f"key 1 of 1, {end}" for end in ends]
        assert as_strings == python
        assert "HiddenKey" not in "".join(in_json + python)
    with pytest.raises(RefusalError) as value:
        Keyed.model_validate({"ok": "x"})
    assert value.value.problems() == [
        "key 1 of 1: Input should be a valid integer, unable to parse string as an integer"
    ]


class Table(Contract):
    """Rows with the mapping's keys the union, under the shared label."""

    rows: dict[Keys, Row]

    @model_validator(mode="wrap")
    @classmethod
    def wrap(cls, value: object, handler: ModelWrapValidatorHandler[Table]) -> Table:
        """Pass; the wrap's name is the label."""

        return handler(value)


class Choice(Contract):
    """A contract holding Table and Ledger in both orders."""

    selected: Table | Ledger = Field(
        default_factory=lambda: Ledger(ledger=Row(code="0"))
    )
    reverse: Ledger | Table = Field(
        default_factory=lambda: Ledger(ledger=Row(code="0"))
    )


def test_a_one_label_member_keeps_its_name_under_a_union_of_keys() -> None:
    """Two members of one label are told apart by the rest of the location: a key's own location under a union of keys places the member holding the mapping, in both member orders, through all three methods, and a value's under the key places it as before.

    The walk once left the key's own location unplaced past the marker, so the member was lost
    and every part printed as a key.
    """

    rows = {"rows": {"HiddenKey": {"code": "ok"}}}
    missing = "Ledger.ledger: Field required"
    for field in ("selected", "reverse"):
        in_json, python, as_strings = each_form(Choice, {field: rows})
        own = [
            f"{field}.Table.rows {{}}, [key].str: {PATTERN}",
            f"{field}.Table.rows {{}}, [key].Literal: {STAR}",
        ]
        lines = (
            [*own, f"{field}.{missing}"]
            if field == "selected"
            else [f"{field}.{missing}", *own]
        )
        assert in_json == [line.format("a key") for line in lines]
        assert python == [line.format("key 1 of 1") for line in lines]
        assert as_strings == python
        assert "HiddenKey" not in "".join(in_json + python)
    with pytest.raises(RefusalError) as value:
        Choice.model_validate_json('{"selected":{"rows":{"ok":{"code":1}}}}')
    assert value.value.problems() == [
        "selected.Table.rows a key, code: Input should be a valid string",
        f"selected.{missing}",
    ]


class Depths(Contract):
    """A contract with the union of keys at one, two and three mapping depths, a mapping of mappings taking any outer key, a counter and a mapping under tuple keys."""

    one: dict[Keys, int] = Field(default_factory=dict)
    two: dict[Text, dict[Syek, int]] = Field(default_factory=dict)
    three: dict[Text, dict[Text, dict[Keys, int]]] = Field(default_factory=dict)
    loose: dict[Any, dict[Text, int]] = Field(default_factory=dict)
    tight: dict[Text, dict[Text, int]] = Field(default_factory=dict)
    counted: Counter[Label] = Field(default_factory=Counter)
    paired: dict[tuple[int, Label], int] = Field(default_factory=dict)


def test_the_key_s_own_location_is_read_at_every_mapping_depth() -> None:
    """The key marker and the member label after it are read at the mapping the key is under, one, two or three mappings down.

    In either member order, through all three methods; a value's refusal at the deepest mapping
    prints the keys by place as before.
    """

    documents = {
        "one": ({"one": {"Bad": 1}}, {"one": {"Bad": "1"}}, ["str", "Literal"]),
        "two": (
            {"two": {"a": {"Bad": 1}}},
            {"two": {"a": {"Bad": "1"}}},
            ["Literal", "str"],
        ),
        "three": (
            {"three": {"a": {"b": {"Bad": 1}}}},
            {"three": {"a": {"b": {"Bad": "1"}}}},
            ["str", "Literal"],
        ),
    }
    for depth, (field, (document, strings, order)) in enumerate(documents.items(), 1):
        in_json, python, as_strings = each_form(Depths, document, strings)
        ends = [
            f"[key].{member}: {PATTERN if member == 'str' else STAR}"
            for member in order
        ]
        assert in_json == [
            f"{field} {', '.join(['a key'] * depth)}, {end}" for end in ends
        ]
        assert python == [
            f"{field} {', '.join(['key 1 of 1'] * depth)}, {end}" for end in ends
        ]
        assert as_strings == python
        assert "Bad" not in "".join(in_json + python)
    with pytest.raises(RefusalError) as value:
        Depths.model_validate_json('{"three":{"a":{"b":{"ok":"x"}}}}')
    assert value.value.problems() == [
        "three a key, a key, a key: Input should be a valid integer, unable to parse string as an integer"
    ]


def test_a_key_spelled_like_the_marker_is_told_from_it_by_structure_then_by_the_input() -> (
    None
):
    """A key spelled [key] whose value fails prints as a key: under an outer mapping taking any key by structure, under a text key by the error's input.

    Pydantic never refuses a key a mapping takes any of, so no marker follows one, whatever the
    value; under a text key the input is the value, not the key; where that value equals the
    outer key the marker's reading stands, as [key].

    A counter's key and a tuple key refused in Python mode are the same production: the
    marker, then the key's own location, the tuple's index among it.
    """

    integer = "Input should be a valid integer, unable to parse string as an integer"
    with pytest.raises(RefusalError) as loose:
        Depths.model_validate({"loose": {"x": {"[key]": "x"}}})
    with pytest.raises(RefusalError) as tight:
        Depths.model_validate({"tight": {"x": {"[key]": "bad"}}})
    with pytest.raises(RefusalError) as in_json:
        Depths.model_validate_json('{"tight":{"x":{"[key]":"bad"}}}')
    with pytest.raises(RefusalError) as equal:
        Depths.model_validate({"tight": {"x": {"[key]": "x"}}})
    with pytest.raises(RefusalError) as counted:
        Depths.model_validate({"counted": {"Bad": 1}})
    with pytest.raises(RefusalError) as paired:
        Depths.model_validate({"paired": {(1, "Bad"): 1}})

    assert loose.value.problems() == [f"loose key 1 of 1, key 1 of 1: {integer}"]
    assert tight.value.problems() == [f"tight key 1 of 1, key 1 of 1: {integer}"]
    assert in_json.value.problems() == [f"tight a key, a key: {integer}"]
    assert equal.value.problems() == [f"tight key 1 of 1, [key]: {integer}"]
    assert counted.value.problems() == [f"counted key 1 of 1, [key]: {PATTERN}"]
    assert paired.value.problems() == [f"paired key 1 of 1, [key].1: {PATTERN}"]
    assert "Bad" not in "".join(counted.value.problems() + paired.value.problems())


class Spelled(Contract):
    """A contract of a mapping of texts and a mapping of mappings of texts, whose Python keys may spell like a value."""

    questions: dict[Text, Text] = Field(default_factory=dict)
    choices: dict[Text, dict[Text, Text]] = Field(default_factory=dict)


def test_a_key_s_own_refusal_is_told_from_its_value_s_by_the_key_object() -> None:
    """Where a location reads both ways, the error's input is compared with the mapping's key objects, never with their spellings.

    A value None, [] or {} under a key the file spelled [key] is not the key "None", "[]" or "{}",
    so the literal key prints by place, in JSON and Python alike; a key object refused itself is
    the marker.

    The walk once compared the input's spelling with the key's, so a None under a literal key
    beside the key "None" printed as the marker.
    """

    string = "Input should be a valid string"
    for spelling, value in (("None", None), ("[]", []), ("{}", {})):
        document = {"questions": {}, "choices": {spelling: {"[key]": value}}}
        with pytest.raises(RefusalError) as in_json:
            Spelled.model_validate_json(json.dumps(document))
        with pytest.raises(RefusalError) as python:
            Spelled.model_validate(document)

        assert in_json.value.problems() == [f"choices a key, a key: {string}"]
        assert python.value.problems() == [f"choices key 1 of 1, key 1 of 1: {string}"]
    with pytest.raises(RefusalError) as own:
        Spelled.model_validate({"questions": {("t",): "ok"}})
    assert own.value.problems() == [f"questions key 1 of 1, [key]: {string}"]


def test_constructing_a_refusal_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """The place computation is total: a failure inside the walk degrades the place to `a key` by position and never to pydantic's report, which would chain the input values into the traceback.

    One exception planted in the key spelling, reached through a count key beside the planted
    text key, and two documents whose key's repr raises past the digit limit: a list holding
    10**4300 under a literal key, and a tuple key holding it beside a text key; the refusal is
    constructed, the planted key in no line and no traceback.
    """

    string = "Input should be a valid string"
    secret = "Secret" + "Code"
    beside_a_count = {"questions": {secret: 0, 7: "ok"}}
    under_a_literal_key = {"questions": {}, "choices": {secret: {"[key]": [10**4300]}}}
    beside_a_tuple_key = {"questions": {secret: 0, (10**4300,): "ok"}}

    def planted(_key: object) -> object:
        raise RuntimeError("planted")

    with monkeypatch.context() as patch:
        patch.setattr(location_module, "in_location", planted)
        with pytest.raises(RefusalError) as spelled:
            Spelled.model_validate(beside_a_count)
        planted_lines = spelled.value.problems()
    with pytest.raises(RefusalError) as listed:
        Spelled.model_validate(under_a_literal_key)
    with pytest.raises(RefusalError) as keyed:
        Spelled.model_validate(beside_a_tuple_key)

    assert str(spelled.value) == f"a key, a key: {string}"
    assert spelled.value.place == "a key, a key"
    assert planted_lines == [
        f"a key, a key: {string}",
        f"a key, a key, a key: {string}",
    ]
    assert listed.value.problems() == [f"choices key 1 of 1, key 1 of 1: {string}"]
    assert keyed.value.problems() == [
        f"a key, a key: {string}",
        f"a key, a key, a key: {string}",
    ]
    for refused in (spelled, listed, keyed):
        formatted = "".join(traceback.format_exception(refused.value))
        assert secret not in formatted
        assert "During handling" not in formatted
        assert "ValidationError" not in formatted
        assert secret not in "".join(refused.value.problems())


def test_a_root_model_built_by_its_keyword_counts_keys_in_the_root() -> None:
    """A root model's refusal is placed over the root whether the document came positional, by the root keyword or through model_validate, so a stored key prints by its position in every form.

    The keyword form once kept {"root": ...} as the document, so the key printed as an
    unexpected one and its position was lost.
    """

    document = {"ok": 1, PLANTED_KEY: BAD}
    lines = []
    for build in (
        lambda: Json(document),
        lambda: Json(root=document),
        lambda: Json.model_validate(document),
    ):
        with pytest.raises(RefusalError) as refused:
            build()
        lines.append(str(refused.value))

    assert lines == [f"key 2 of 2: {NOT_UNICODE}"] * 3
    assert PLANTED_KEY not in "".join(lines)


class Custom(Contract):
    """A contract whose validator spells a custom error's type from the stored value, the channel a rule of tomorrow could open."""

    code: Text

    @field_validator("code")
    @classmethod
    def spelled(cls, value: str) -> str:
        """Refuse every code by a custom error typed as the code itself."""

        raise PydanticCustomError(value, "unexpected code")


def test_a_custom_error_s_type_is_unlisted_in_the_kinds_and_the_pickle() -> None:
    """A custom error's type is the validator's own spelling, which may hold a stored value: the kinds say the fixed phrase for it, as the line does, and the pickle carries no byte of it, while pydantic's own types pass as themselves."""

    with pytest.raises(RefusalError) as refused:
        Custom(code=PLANTED)
    data = pickle.dumps(refused.value)

    assert refused.value.kinds() == [(UNLISTED, None)]
    assert refused.value.problems() == [f"code: {UNLISTED}"]
    assert PLANTED.encode() not in data
    assert pickle.loads(data).kinds() == [(UNLISTED, None)]
    with pytest.raises(RefusalError) as own:
        Note(text=BAD)
    assert own.value.kinds() == [("value_error", TextReason.NOT_UNICODE)]


class Item(Contract):
    """A contract of one text, a list member's item."""

    name: Text


class Texts(ContractRules, RootModel[list[Text]], metaclass=ContractMeta):
    """A contract root model over texts, a union's member."""


class Either(Contract):
    """A contract whose fields are unions of a text with a list of models and with a root model."""

    items: Text | list[Item] = "x"
    texts: Text | Texts = "x"


def test_a_text_under_a_union_member_is_said_at_the_member() -> None:
    """A text inside a union member is refused at that member, by the member's own word: a list of models by `list` and the item's field, a root model by its class and the index, a bare text by `str`; a plain union lists each member's problem.

    The walk the rule once ran narrowed a union by the value's type and lost a root model's member;
    the renderer's typing labels once said a `list[Model]` branch as an unexpected key.
    """

    with pytest.raises(RefusalError) as listed:
        Either(items=[{"name": BAD}])
    with pytest.raises(RefusalError) as rooted:
        Either(texts=["x", BAD])
    with pytest.raises(RefusalError) as shaped:
        Either(items=[{"nope": 1}])
    with pytest.raises(RefusalError) as scanned:
        ScannedMessage(content=[{"type": "text", "text": BAD}])

    assert listed.value.problems() == [
        "items.str: Input should be a valid string",
        f"items.list.0.name: {NOT_UNICODE}",
    ]
    assert rooted.value.problems() == [
        "texts.str: Input should be a valid string",
        f"texts.Texts.1: {NOT_UNICODE}",
    ]
    assert shaped.value.problems() == [
        "items.str: Input should be a valid string",
        "items.list.0.name: Field required",
    ]
    assert scanned.value.problems() == [
        "content.str: Input should be a valid string",
        f"content.list.0.text: {NOT_UNICODE}",
    ]
    assert Either(items=[{"name": "x"}], texts=["x"]).model_dump_json()


class Named(Contract):
    """A contract holding a text the operator gave on the command line."""

    where: Given


class Queued(Contract):
    """A contract holding texts in a deque, a shape pydantic positions by index."""

    items: deque[Text]


class RootText(ContractRules, RootModel[Text], metaclass=ContractMeta):
    """A root model over a bare text."""


def test_a_path_a_given_text_a_deque_item_and_a_root_text_are_under_the_rule() -> None:
    """A path field, a text as given on the command line, an item of a deque and a root model's one text are texts the record holds: each is refused at its place, the deque's by its index, the root's by the kind alone, and the valid forms write as JSON."""

    with pytest.raises(RefusalError) as path:
        SealedRuns(baseline=f"example{BAD}", picks=[])
    with pytest.raises(RefusalError) as given:
        Named(where=BAD)
    with pytest.raises(RefusalError) as queued:
        Queued(items=["x", BAD])
    with pytest.raises(RefusalError) as bare:
        RootText.model_validate(BAD)

    assert str(path.value) == f"baseline: {NOT_UNICODE}"
    assert str(given.value) == f"where: {NOT_UNICODE}"
    assert str(queued.value) == f"items.1: {NOT_UNICODE}"
    assert str(bare.value) == NOT_UNICODE
    assert SealedRuns(baseline="example", picks=[]).model_dump_json()
    assert Named(where=Given("x")).model_dump_json() == '{"where":"x"}'
    assert Queued(items=["x"]).model_dump_json() == '{"items":["x"]}'
    assert RootText.model_validate("x").root == "x"


def refused_with_the_sentence() -> RefusalError:
    """The refusal of a record whose planted key holds the planted sentence beside a lone surrogate: the key and the sentence both stored values."""

    with pytest.raises(RefusalError) as refused:
        Carrying(arguments={PLANTED_KEY: [f"{PLANTED} {BAD}"]})

    return refused.value


def house_refusals() -> set[type[HouseRefusal]]:
    """Every class under the house's mark the package declares, read by introspection once the modules that declare one are imported.

    A class a test module plants under the mark is that test's own scaffolding, raised and caught
    in one process, so it crosses no worker boundary and has no case here.
    """

    package = HouseRefusal.__module__.partition(".")[0]
    found: set[type[HouseRefusal]] = set()
    pending = [HouseRefusal]
    while pending:
        below = pending.pop().__subclasses__()
        found.update(below)
        pending.extend(below)

    return {
        marked for marked in found if marked.__module__.partition(".")[0] == package
    }


# One built error per class the worker boundary carries: each that keeps a place or a report holds a planted key or is
# built over one, the rule's error beside the house's own classes; a class that carries its line alone, a name and a
# kind, has nothing to plant.
BOUNDARY_ERRORS: dict[type[Exception], Exception] = {
    RefusalError: refused_with_the_sentence(),
    RuleError: RuleError(("selection", PLANTED_KEY), TextReason.NOT_UNICODE),
    RowShapeError: RowShapeError(f"example: row 1: {NOT_UNICODE}", place="row 1"),
    MissingMemberError: MissingMemberError(
        "example: row 1 names a member the archive lacks", place="row 1"
    ),
    MalformedArchiveError: MalformedArchiveError("example", "is not an archive"),
    MergedKeysError: MergedKeysError(("arguments", 1)),
    ProtocolError: ProtocolError("example answered more records than asked"),
    FormError: FormError("location 1 of 2: outside the form a declaration takes"),
}


def test_every_house_refusal_class_has_its_pickle_control_and_strips_what_it_keeps() -> (
    None
):
    """The control below names every class under the house's mark, by introspection, so a class added tomorrow fails here until it has its planted case.

    The base's reducer carries the line and the place alone, so an attribute a class keeps
    stays behind by construction.
    """

    assert house_refusals() <= set(BOUNDARY_ERRORS)

    for error in BOUNDARY_ERRORS.values():
        error.__dict__["planted"] = PLANTED_KEY
        data = pickle.dumps(error)
        del error.__dict__["planted"]
        restored = pickle.loads(data)

        assert PLANTED_KEY.encode() not in data
        assert not hasattr(restored, "planted")
        assert str(restored) == str(error)


@pytest.mark.parametrize(
    "error",
    list(BOUNDARY_ERRORS.values()),
    ids=[
        "a contract's refusal",
        "a rule's error placed under a stored key",
        "a row outside its shape",
        "a member the archive lacks",
        "an archive the library refuses",
        "two keys the scrub would merge",
        "a worker outside the run's protocol",
        "a declaration outside its form",
    ],
)
def test_a_house_refusal_crosses_a_worker_boundary_without_the_input(
    error: Exception,
) -> None:
    """Every refusal a worker may hand back crosses the pickle with its line, a contract's with its place and its rendered problems and kinds too: the planted sentence, the planted key and the surrogate reach neither the pickle nor the restored error.

    A rule's error leaves its place behind, since a part of it may be a document's key; the
    refusal that carries it rendered the place before the boundary. The positive control is
    pydantic's own report, whose pickle carries the sentence and the key. A contract's refusal
    once pickled its document and its report whole, and a rule's error its place.
    """

    data = pickle.dumps(error)
    restored = pickle.loads(data)

    assert PLANTED.encode() not in data
    assert PLANTED_KEY.encode() not in data
    assert BAD.encode("utf-8", "surrogatepass") not in data
    assert str(restored) == str(error)
    if isinstance(error, RuleError):
        assert (error.place, restored.place) == (("selection", PLANTED_KEY), ())
        assert (restored.reason, restored.counts) == (error.reason, error.counts)
    else:
        assert getattr(restored, "place", None) == getattr(error, "place", None)
    if isinstance(error, RefusalError):
        assert isinstance(restored, RefusalError)
        assert restored.problems() == error.problems()
        assert restored.kinds() == error.kinds()
        assert restored.error is None and restored.document is None
        with pytest.raises(TypeError):
            stored_detail(restored)
        with pytest.raises(TypeError, match="no report"):
            restored.over({})
        assert error.error is not None
        assert PLANTED.encode() in pickle.dumps(error.error)
        assert PLANTED_KEY.encode() in pickle.dumps(error.error)


class Loose(Contract):
    """A contract that keeps its extra keys, so a key spelled like the receiver's name reaches it."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: JsonObject = Field(init=False)

    name: Text


def test_the_contract_base_takes_pydantic_s_own_call_forms() -> None:
    """Construction takes an extra named cls, and the three validation methods take their document by pydantic's own keyword, obj or json_data, as well as positionally: the base's wrappers add the renderer to the call and nothing else.

    The base once took cls as its own receiver and the document positional-only.
    """

    loose = Loose(name="x", cls="example")

    assert Loose.model_validate(obj={"name": "x", "cls": "example"}) == loose
    assert (
        Loose.model_validate_json(json_data='{"name": "x", "cls": "example"}') == loose
    )
    assert Loose.model_validate_strings(obj={"name": "x", "cls": "example"}) == loose

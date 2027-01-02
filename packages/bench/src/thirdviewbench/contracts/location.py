"""Where a problem sits under a contract's shape: pydantic's core schema read as a Shape, its location walked by that shape, and a key the document wrote said by its position among its mapping's keys, never by its text.

A location names a declared field by the code's own word, an index by its number, and a key of a
typed mapping by its place in the document when the document is at hand, else as `a key`; the
naming a validation took (by_alias, by_name) decides which spellings a part is read under. The
tags of the JSON kinds, which TextJson's union and a contract's unions over JSON kinds carry,
print nowhere. The words of a problem, the rules and the refusal classes live in refusal.py,
which reads the location from here.
"""

from collections.abc import Collection, Mapping
from types import NoneType, UnionType
from typing import (
    Annotated,
    Any,
    NamedTuple,
    Union,
    get_args,
    get_origin,
)

from pydantic import (
    BaseModel,
    Discriminator,
    TypeAdapter,
)
from pydantic.fields import FieldInfo
from pydantic_core import SchemaValidator, core_schema

# The part pydantic puts last in a location, after a mapping's key, when the key itself was refused.
KEY_ITSELF = "[key]"


# The type of pydantic's error for a key a model forbids: the location's last part is that key, never a field, whatever it is spelled like.
EXTRA_FORBIDDEN = "extra_forbidden"


class Naming(NamedTuple):
    """How a document's keys name a model's fields on one validation, pydantic's by_alias and by_name of the call: each None where the model's own configuration decides, so a location is read by the spellings the validation took."""

    by_alias: bool | None = None
    by_name: bool | None = None


# The model's own naming: no option given on the call.
OWN = Naming()


def encodable(text: str) -> bool:
    """Whether UTF-8 encodes the text: false for a lone surrogate, which Python's str admits and no file carries, and which pydantic's JSON writer refuses at the exit. The one predicate behind the text rule, the Text validator's and the test's."""

    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False

    return True


# The Python types a JSON value arrives as, each the tag of its member in TextJson, as pydantic tags its own JsonValue.
JSON_KINDS = (dict, list, str, bool, int, float, NoneType)


def json_kind(value: object) -> str:
    """The tag a JSON value takes in TextJson's union: its type's name, a subclass by its JSON base, a model instance by dict, its stored form; the name of any other type, which no member takes, so the value is refused by the tag."""

    kind = type(value)
    if kind in JSON_KINDS:
        return kind.__name__
    if isinstance(value, BaseModel):
        return dict.__name__

    for base in JSON_KINDS:
        if isinstance(value, base):
            return base.__name__

    return kind.__name__


def is_part(part: object) -> bool:
    """Whether a value may be a part of a place: a plain str or int by its type alone, so a bool, or a subclass whose own text may differ, is none."""

    return type(part) in (int, str)


def split_annotated(kind: object) -> tuple[object, tuple[object, ...]]:
    """An Annotated annotation as its base and its metadata; any other as itself with none."""

    if get_origin(kind) is Annotated:
        base, *metadata = get_args(kind)
        return base, tuple(metadata)

    return kind, ()


def annotated(field: FieldInfo) -> object:
    """A field's annotation with the field's own metadata, a pattern or a discriminator, put back around it, as the pack's column derivation reads it."""

    if not field.metadata:
        return field.annotation

    return Annotated[field.annotation, *field.metadata]


def discriminator_in(metadata: tuple[object, ...]) -> object:
    """The discriminator an Annotated's metadata names, a field's name or a Discriminator, None where it names none."""

    for item in metadata:
        if isinstance(item, FieldInfo) and item.discriminator is not None:
            return item.discriminator

        if isinstance(item, Discriminator):
            return item

    return None


def peeled(kind: object) -> tuple[object, object]:
    """The annotation with Annotated and None taken off, and the discriminator its metadata named: the base of an Annotated, the one member of an optional; a union of several members stays one."""

    discriminator = None
    while True:
        base, metadata = split_annotated(kind)
        if metadata:
            found = discriminator_in(metadata)
            if found is not None:
                discriminator = found
            kind = base
            continue

        if get_origin(kind) in (Union, UnionType):
            members = [member for member in get_args(kind) if member is not NoneType]
            if len(members) == 1:
                kind = members[0]
                continue

        return kind, discriminator


# The core schema's wrapper nodes: each one layer around the schema it validates, which a location never names.
WRAPPERS = frozenset(
    {
        "function-after",
        "function-before",
        "function-wrap",
        "default",
        "nullable",
        "custom-error",
    }
)


# The word a union member of a plain type prints as where the schema's type is not the Python word.
TYPE_WORDS: dict[str, str] = {"none": "None", "any": "Any", "literal": "Literal"}


# The shapes a part of a location is read under: a model or a typed dict by a field, a mapping by a key, a sequence or a set by an index.
# The mappings are the four kinds pydantic-core writes the key marker under: src/validators/dict.rs, ordered_dict.rs, counter.rs and frozendict.rs in 2.50.5.
FIELDED = ("model", "typed-dict")


MAPPINGS = ("dict", "ordered-dict", "counter", "frozendict")


INDEXED = ("list", "tuple", "set", "frozenset", "deque", "generator")


TEXTS = ("str", "bytes", "literal", "enum")


# One node of a core schema: a mapping with a type and what that type states.
Schema = dict[str, Any]


class Shape:
    """A contract's core schema as the walk reads it, a model's or an annotation's: its definitions table, and the label pydantic-core writes in a location for each choice of each union, computed once from the choice's own schema.

    No part of a location is compared with a label anywhere but under a union, where pydantic puts
    the choice's label and nothing else; the part never prints there, the member's own name does.
    """

    def __init__(self, model: object) -> None:
        self.definitions: dict[str, Schema] = {}
        self.labels: dict[int, list[tuple[str, Schema]]] = {}
        schema = getattr(model, "__pydantic_core_schema__", None)
        if schema is None:
            schema = TypeAdapter(model).core_schema
        self.root = self.opened(schema)

    def opened(self, node: Schema | None) -> Schema | None:
        """The node under its wrappers.

        A definitions table is read on the way, a reference followed, a validator's, a default's,
        an optional's or a custom error's layer taken off, a lax-or-strict or a json-or-python pair
        read by its Python side; None where no shape is stated.
        """

        while node is not None:
            kind = node["type"]
            if kind == "definitions":
                self.definitions.update(
                    {item["ref"]: item for item in node["definitions"]}
                )
                node = node["schema"]
            elif kind == "definition-ref":
                node = self.definitions.get(node["schema_ref"])
            elif kind in WRAPPERS:
                node = node.get("schema")
            elif kind == "lax-or-strict":
                node = node["lax_schema"]
            elif kind == "json-or-python":
                node = node["python_schema"]
            elif kind == "chain":
                node = node["steps"][-1] if node["steps"] else None
            else:
                return node

        return None

    def entered(self, node: Schema | None) -> Schema | None:
        """The node opened, a root model opened to its root's shape too, which a location never names."""

        node = self.opened(node)
        while node is not None and node["type"] == "model" and node.get("root_model"):
            node = self.opened(node["schema"])

        return node

    def choices(self, union: Schema) -> list[tuple[str, Schema]]:
        """Each choice of a union with the label pydantic-core writes in a location for it: a Tag's where the contract gives one, else the choice validator's own name, which pydantic-core spells from the schema and this reads back from it."""

        found = self.labels.get(id(union))
        if found is None:
            found = []
            for choice in union["choices"]:
                schema, label = choice if isinstance(choice, tuple) else (choice, None)
                if label is None:
                    whole = core_schema.definitions_schema(
                        schema, list(self.definitions.values())
                    )
                    label = SchemaValidator(whole).title
                found.append((str(label), schema))
            self.labels[id(union)] = found

        return found


def is_json_kinds(node: Schema) -> bool:
    """Whether the node is a union tagged by the value's type through json_kind: TextJson's own, or a contract's over JSON kinds, a call's arguments among them."""

    return node["type"] == "tagged-union" and node["discriminator"] is json_kind


# Each contract's shape, read once per model class or annotation and kept with it, so the ids its label table is keyed by stay the schema's.
_SHAPES: dict[object, Shape] = {}


def shape_of(model: object) -> Shape:
    """The shape of a contract model, or of an annotation a TypeAdapter reads, read once."""

    shape = _SHAPES.get(model)
    if shape is None:
        shape = _SHAPES[model] = Shape(model)

    return shape


def member_name(shape: Shape, choice: Schema) -> str:
    """The word a union's member prints as: its class's name for a model, an enum or an instance check, else the type word of the shape reached; the schema's own, never the label's text."""

    node = shape.opened(choice)
    if node is None:
        return "a member"

    name = getattr(node.get("cls"), "__name__", None)
    if isinstance(name, str):
        return name

    return TYPE_WORDS.get(node["type"], node["type"])


def model_fields(shape: Shape, node: Schema) -> Schema | None:
    """A model's model-fields node, under its wrappers; None for any other shape."""

    if node["type"] != "model":
        return None

    inner = shape.opened(node["schema"])
    if inner is not None and inner["type"] == "model-fields":
        return inner

    return None


def fields_of(shape: Shape, node: Schema) -> Mapping[str, Schema] | None:
    """The fields a part may name under the node: a model's, through its model-fields, or a typed dict's; None for a shape without fields."""

    if node["type"] == "typed-dict":
        return node["fields"]

    inner = model_fields(shape, node)

    return inner["fields"] if inner is not None else None


def extras_of(shape: Shape, node: Schema) -> Schema | None:
    """The shape of the values a model keeps under the keys it does not declare, where the model allows them and types them; None where it states none, so a part under such a key prints by place alone."""

    inner = model_fields(shape, node)

    return inner.get("extras_schema") if inner is not None else None


def extras_keys_of(shape: Shape, node: Schema) -> Schema | None:
    """The shape of the keys a model keeps its typed extras under; None where it states none, so the keys are the plain texts pydantic-core itself refuses any other key as, with no location of their own."""

    inner = model_fields(shape, node)

    return inner.get("extras_keys_schema") if inner is not None else None


def keyed_by(shape: Shape, node: Schema) -> Schema | None:
    """The shape a mapping refuses a key by; None where it states none or takes any, which pydantic-core never refuses, so no location ever holds the key marker under it."""

    keys = shape.opened(node.get("keys_schema"))

    return None if keys is None or keys["type"] == "any" else keys


def field_named(
    fields: Mapping[str, Schema],
    part: int | str,
    taken: tuple[bool, bool] = (True, False),
) -> Schema | None:
    """The field the part names, by a spelling pydantic writes in a location under the naming taken: its validation alias where the validation took aliases, its name where it has none or the validation took names; None where it names none.

    A field with an alias is otherwise never named by its Python name: pydantic populates it by
    the alias alone, so a key spelled like the name is a stray key the model keeps, and prints by
    place. The census holds every contract to locations by alias, pydantic's default, so a
    location spells the key the document used.
    """

    for name, field in fields.items():
        if part in spellings_of(name, field, taken):
            return field

    return None


def spellings_of(name: str, field: Schema, taken: tuple[bool, bool]) -> list[str]:
    """The spellings a document may name the field by, in the order pydantic reads them: the alias where aliases are taken, then the name where names are taken or the field has no alias."""

    by_alias, by_name = taken
    alias = field.get("validation_alias")
    spellings: list[str] = []
    if isinstance(alias, str) and by_alias:
        spellings.append(alias)
    if by_name or not isinstance(alias, str):
        spellings.append(name)

    return spellings


def field_taken(
    shape: Shape,
    node: Schema,
    fields: Mapping[str, Schema],
    part: Part,
    naming: Naming,
    value: object,
    known: bool,
) -> Schema | None:
    """The field the part names under the naming taken, or None where the part is a key the model kept beside the field.

    Pydantic reads a field's spellings in order, the alias before the name, and takes the first
    the document holds; a second spelling in the same document is a key the model keeps. So the
    part is the field when it is the first spelling, or a later one whose earlier spellings the
    document lacks; with no document at hand, a later spelling is a key the model kept whenever the
    schema under the typed extras places the rest of the location by structure, the reading that
    fails closed, since a field's name is never a stored value and a key may be, and the field
    otherwise.
    """

    taken = names_taken(node, naming)
    for name, field in fields.items():
        spellings = spellings_of(name, field, taken)
        if part.segment not in spellings:
            continue

        earlier = spellings[: spellings.index(part.segment)]
        if not earlier:
            return field

        if known:
            held = isinstance(value, Mapping) and any(key in value for key in earlier)
            return None if held else field

        under_extras = extras_take(shape, node, part.rest, naming, part.ending)
        return None if under_extras else field

    return None


# Where a schema puts the walk after placing one part: the node under it and the next index, or the verdict where the location ends or leaves the schema.
type Placed = tuple[Schema | None, int] | bool


def consumes(
    shape: Shape,
    node: Schema | None,
    parts: tuple[int | str, ...],
    naming: Naming,
    ending: str | None = None,
) -> bool:
    """Whether the schema under the node places every part of the location's rest by structure alone.

    A tagged union by its tag, a union by one choice's label whose schema places the parts after
    it, a model or a typed dict by a field under the naming taken, then by its typed extras, a
    mapping by a key and then by the key's own location after pydantic's marker or by the
    value's under it, a sequence by an index; a leaf places nothing, so a location that goes on
    under one is not this schema's. The one kind read: an error for a key the model forbids ends
    at a stray key under a model, whatever the key is spelled like, and nowhere else. No error's
    type rejects a reading beyond that: the extras' reading, the one that prints no key, stands
    whenever the structure places the location. The one place that rule does not reach: a
    container kind pydantic adds tomorrow places nothing here, so under it the field's reading
    stands.
    """

    index = 0
    while index < len(parts):
        node = shape.entered(node)
        if node is None:
            return False

        if index + 1 == len(parts) and ending == EXTRA_FORBIDDEN:
            return fields_of(shape, node) is not None

        if node["type"] == "union":
            return any(
                consumes(shape, choice, parts[index + 1 :], naming, ending)
                for label, choice in shape.choices(node)
                if label == parts[index]
            )

        placed = next_under(shape, node, parts, index, naming, ending)
        if isinstance(placed, bool):
            return placed

        node, index = placed

    return True


def next_under(
    shape: Shape,
    node: Schema,
    parts: tuple[int | str, ...],
    index: int,
    naming: Naming,
    ending: str | None,
) -> Placed:
    """Where the opened node, no plain union, puts the walk for the part at the index: a tagged union's choice by the tag, a model's or a typed dict's field or extras, a container's item."""

    if node["type"] == "tagged-union":
        choice = node["choices"].get(parts[index])
        return (choice, index + 1) if isinstance(choice, dict) else False

    fields = fields_of(shape, node)
    if fields is not None:
        return under_fields(shape, node, fields, parts, index, naming, ending)

    return under_container(shape, node, parts, index, naming, ending)


def under_fields(
    shape: Shape,
    node: Schema,
    fields: Mapping[str, Schema],
    parts: tuple[int | str, ...],
    index: int,
    naming: Naming,
    ending: str | None,
) -> bool:
    """Whether a model or a typed dict places the part and the rest: under the field the part names, else under the typed extras; a part that is neither is placed nowhere.

    No error but a forbidden key's ends at a stray key, and that one consumes() reads itself.
    """

    rest = parts[index + 1 :]
    field = field_named(fields, parts[index], names_taken(node, naming))
    if field is not None and consumes(shape, field["schema"], rest, naming, ending):
        return True

    return extras_take(shape, node, rest, naming, ending)


def extras_take(
    shape: Shape,
    node: Schema,
    rest: tuple[int | str, ...],
    naming: Naming,
    ending: str | None,
) -> bool:
    """Whether a model's typed extras place the rest of a location after a key they keep: under the values' schema, else under the keys' own.

    Pydantic-core's model validator (src/validators/model_fields.rs in 2.50.5) puts an extra key
    before the key's own location and before its value's alike, with no marker between, so a
    location under an extra key is read under the values first, the keys where the values do not
    place it. A model that types no extras places nothing under a stray key.
    """

    extras = extras_of(shape, node)
    if extras is None:
        return False

    if consumes(shape, extras, rest, naming, ending):
        return True

    return consumes(shape, extras_keys_of(shape, node), rest, naming, ending)


def under_container(
    shape: Shape,
    node: Schema,
    parts: tuple[int | str, ...],
    index: int,
    naming: Naming,
    ending: str | None,
) -> Placed:
    """Where a mapping or a sequence puts the walk for the part: the end of the location at a key's own refusal, a mapping's values under a key, a sequence's item under an index; nowhere under a leaf or a part of the wrong kind.

    Pydantic's location under a mapping is a grammar of two productions, written by the four
    mapping validators of pydantic-core 2.50.5 (src/validators/dict.rs and its ordered-dict,
    counter and frozendict twins): `key, [key], KEY` when the key itself fails, where KEY is the
    keys' schema's own location, empty under a plain text, a member's label under a union, an
    index under a tuple, nested as the schema nests; and `key, VALUE` when the value under the
    key fails, where VALUE is the values' schema's own location. A model's typed extras write a
    third form with no marker, which extras_take() reads. A key spelled like the marker is told
    from it by structure: the marker is the spelling right after a key whose keys' schema places
    the rest after it, and any other spelling of it is a key; where both readings place the
    rest, a key spelled so whose value fails at once, the key's own stands here, and located()
    tells them apart by the error's input, the key itself under the marker.
    """

    part, kind = parts[index], node["type"]
    if kind in MAPPINGS:
        if parts[index + 1 : index + 2] == (KEY_ITSELF,) and key_itself(
            shape, node, parts[index + 2 :], naming, ending
        ):
            return True

        return (node.get("values_schema"), index + 1)

    if (kind == "tuple" or kind in INDEXED) and isinstance(part, int):
        item = tuple_item(node, part) if kind == "tuple" else node.get("items_schema")
        return (item, index + 1)

    return False


def key_itself(
    shape: Shape,
    node: Schema,
    rest: tuple[int | str, ...],
    naming: Naming,
    ending: str | None,
) -> bool:
    """Whether the parts after pydantic's key marker are the mapping's keys' schema's own location: all of them placed under it, none under a mapping that takes any key."""

    keys = keyed_by(shape, node)

    return keys is not None and consumes(shape, keys, rest, naming, ending)


def names_taken(node: Schema | None, naming: Naming) -> tuple[bool, bool]:
    """Whether a field under the node is named by its alias and by its Python name: the call's naming where given, else the model's configuration, else pydantic's defaults, the alias yes and the name no."""

    config: Mapping[str, object] = {}
    if node is not None and node["type"] == "model":
        config = node.get("config", {})

    by_alias = naming.by_alias
    if by_alias is None:
        by_alias = bool(config.get("validate_by_alias", True))
    by_name = naming.by_name
    if by_name is None:
        by_name = bool(config.get("validate_by_name", False))

    return by_alias, by_name


def tuple_item(node: Schema, index: int) -> Schema | None:
    """What a tuple shape states for the item at the index: the element declared there, or the variadic one from its position on; None where it states nothing."""

    items = node.get("items_schema", [])
    variadic = node.get("variadic_item_index")
    if variadic is not None and index >= variadic:
        index = variadic

    return items[index] if index < len(items) else None


def discriminator_field(node: Schema | None) -> str | None:
    """The field a tagged union reads its tag from, None for a callable discriminator or a shape that is no tagged union."""

    if node is None or node["type"] != "tagged-union":
        return None

    discriminator = node["discriminator"]
    if isinstance(discriminator, str):
        return discriminator

    if isinstance(discriminator, list) and discriminator and discriminator[0]:
        first = discriminator[0][0]
        return first if isinstance(first, str) else None

    return None


def takes_value(node: Schema, value: object) -> bool:
    """Whether a validated value of this Python type came through the shape: a mapping through a dict, a model or a typed dict; a text through a text's; any other collection through a shape read by index."""

    kind = node["type"]
    if isinstance(value, Mapping):
        return kind in FIELDED or kind in MAPPINGS

    if isinstance(value, (str, bytes)):
        return kind in TEXTS

    if isinstance(value, Collection):
        return kind in INDEXED

    return False


def takes_part(node: Schema, part: int | str) -> bool:
    """Whether a part of this type sits under the shape, where no document says what value came through: an index under a shape read by position, a text under a mapping, a model, a typed dict or a dataclass."""

    kind = node["type"]
    if isinstance(part, int):
        return kind in INDEXED

    return kind in FIELDED or kind in MAPPINGS


def narrowed(
    shape: Shape, node: Schema, part: int | str, value: object, known: bool
) -> Schema | None:
    """The one choice of a union a rule's part is under, which carries no label.

    A tagged union's by the tag in the document's value where a field holds it, any other's by
    the value's Python type when the document is at hand, else by the part's own type; None where
    no choice or more than one takes it, so the part prints by place.
    """

    if node["type"] == "tagged-union":
        field = discriminator_field(node)
        if known and field is not None:
            tag = value.get(field) if isinstance(value, Mapping) else None
            choice = node["choices"].get(tag) if is_part(tag) else None
            return shape.entered(choice) if isinstance(choice, dict) else None

        candidates = [
            shape.entered(choice)
            for choice in node["choices"].values()
            if isinstance(choice, dict)
        ]
    else:
        candidates = [shape.entered(choice) for _, choice in shape.choices(node)]

    fits = [
        choice
        for choice in candidates
        if choice is not None
        and (takes_value(choice, value) if known else takes_part(choice, part))
    ]

    return fits[0] if len(fits) == 1 else None


class Part(NamedTuple):
    """One part of a location as the walk hands it to a step: its segment, the rest of the location after it, the error's input where the part is the refused key itself (None anywhere else), whether pydantic refused it as a stray key, and the error's type.

    The type says where the location ends.
    """

    segment: int | str
    rest: tuple[int | str, ...] = ()
    given: object = None
    stray: bool = False
    ending: str | None = None


class Step(NamedTuple):
    """One part of a location as the walk reads it: its segment, the joiner before it, the schema under it, and whether it was a stray key under a model, or a key, with the mapping's key schema where the mapping states one."""

    segment: str
    joiner: str
    schema: Schema | None
    stray: bool = False
    key: bool = False
    keyed: Schema | None = None


def labelled_step(
    shape: Shape,
    node: Schema,
    part: Part,
    value: object,
    known: bool,
    naming: Naming = OWN,
) -> Step:
    """The part read under a union as the label pydantic put there.

    A tagged union's tag, one of the contract's own, prints as itself; another union's one choice
    so labelled prints by its own name; a part no choice is labelled by is a key by place under no
    shape, so what follows prints by place too.

    Two choices whose validators spell one label, two models each wrapped by validators of one
    name, are told apart by the rest of the location and the error's ending, which one alone
    places.
    """

    segment = part.segment
    if node["type"] == "tagged-union":
        choice = node["choices"].get(segment)
        if isinstance(choice, dict):
            return Step(str(segment), ".", choice)

        return Step(place_among(value, segment, known), ": ", None, stray=True)

    found = [choice for label, choice in shape.choices(node) if label == segment]
    if len(found) > 1 and part.rest:
        found = [
            choice
            for choice in found
            if consumes(shape, choice, part.rest, naming, part.ending)
        ]
    if len(found) == 1:
        return Step(member_name(shape, found[0]), ".", found[0])

    return Step(place_among(value, segment, known), ": ", None, stray=True)


def indexed_step(node: Schema, index: int) -> Step | None:
    """The part read under a shape that positions its items, a tuple, a list or a set: its number, with the item's shape; None under any other shape."""

    if node["type"] == "tuple":
        return Step(str(index), ".", tuple_item(node, index))

    if node["type"] in INDEXED:
        return Step(str(index), ".", node.get("items_schema"))

    return None


def shaped_step(
    shape: Shape,
    node: Schema | None,
    part: Part,
    value: object,
    known: bool,
    naming: Naming = OWN,
) -> Step:
    """The part read under an opened shape that is no union.

    A declared field by its name, a key of a mapping by its place, an index under a sequence or a
    set by its number, and anything else, a stray key under a model or an index under no stated
    shape among it, as a key by place. A part pydantic refused as a key it did not take is a
    stray key whatever it is spelled like.
    """

    segment = part.segment
    fields = fields_of(shape, node) if node is not None else None
    if fields is not None and node is not None:
        field = (
            None
            if part.stray
            else field_taken(shape, node, fields, part, naming, value, known)
        )
        if field is not None:
            return Step(str(segment), ".", field.get("schema"))

        return Step(
            place_among(value, segment, known, part.given),
            ": ",
            under_extras(shape, node, part, naming),
            stray=True,
        )

    kind = node["type"] if node is not None else None
    if kind in MAPPINGS and node is not None:
        return Step(
            place_among(value, segment, known, part.given),
            " ",
            node.get("values_schema"),
            key=True,
            keyed=node.get("keys_schema"),
        )

    if isinstance(segment, int) and node is not None:
        step = indexed_step(node, segment)
        if step is not None:
            return step

    return Step(place_among(value, segment, known, part.given), " ", None, key=True)


def under_extras(
    shape: Shape, node: Schema, part: Part, naming: Naming
) -> Schema | None:
    """The shape the rest of a location under a stray key is read by: the model's typed extras' values where they place it, else their keys, whose own location pydantic writes after the key with no marker; None where the model types none."""

    extras = extras_of(shape, node)
    if extras is None or not part.rest:
        return extras

    if consumes(shape, extras, part.rest, naming, part.ending):
        return extras

    keys = extras_keys_of(shape, node)
    if consumes(shape, keys, part.rest, naming, part.ending):
        return keys

    return extras


def in_location(key: object) -> object:
    """A mapping's key as pydantic writes it in a location (pydantic-core 2.50.5, src/input/input_python.rs): a text with each byte of a lone surrogate replaced, since a location is spelled in UTF-8, a count as the count, any other key by its repr."""

    if isinstance(key, str):
        if encodable(key):
            return key

        return key.encode("utf-8", "surrogatepass").decode("utf-8", "replace")

    if isinstance(key, int):
        return int(key)

    return repr(key)


def refused_key(value: object, part: int | str, given: object, known: bool) -> bool:
    """Whether the error's input is the key the part spells, which tells a key's own refusal from its value's where the location reads both ways.

    In a Python document the key object itself, among the mapping's keys spelled so, by the
    objects' equality, never by their spellings, since a value and a key may spell alike, None and
    "None"; in a JSON document, where no mapping is at hand, the key's text.
    """

    if not known:
        return isinstance(given, str) and given == part

    if not isinstance(value, Mapping):
        return False

    return any(
        key is given or key == given for key in value if in_location(key) == part
    )


def key_in(
    value: Mapping[object, object], part: int | str, given: object = None
) -> tuple[object | None, bool]:
    """The mapping's key a part of a location names, and whether any key is spelled so.

    The key spelled as the part, itself or through in_location(), when it is one; among several
    of one spelling, two texts whose surrogates spell alike, the one that is `given`, the error's
    own input where the part is the refused key itself and None anywhere above, by the objects'
    equality; None where none or several remain, so the key prints as `a key` and its value is
    not followed.
    """

    spelled = [key for key in value if key == part or in_location(key) == part]
    if len(spelled) == 1:
        return spelled[0], True

    found = next((key for key in spelled if key is given or key == given), None)

    return found, bool(spelled)


def place_among(
    value: object, key: int | str, known: bool = True, given: object = None
) -> str:
    """A key as its place among its mapping's keys, counted from one; as an unexpected key where the document does not hold the mapping; never the key's text.

    `a key` when no document is at hand to count in, when the value is a sequence the shape did
    not resolve, whose index is not worth a stored key, or when two keys share the location's
    spelling and `given`, the error's input for the refused key itself, tells them apart no
    further.
    """

    if not known or isinstance(value, (list, tuple)):
        return "a key"

    if isinstance(value, Mapping):
        found, spelled = key_in(value, key, given)
        if found is not None:
            keys = list(value)
            return f"key {keys.index(found) + 1} of {len(keys)}"

        if spelled:
            return "a key"

    return "an unexpected key"


def under(value: object, part: int | str) -> object:
    """The document's value under the part, None where the path leaves the document: a mapping's by key, as the location spells it, one key alone, a list's or a tuple's by index."""

    if isinstance(value, Mapping):
        found, _ = key_in(value, part)
        return value[found] if found is not None else None

    if isinstance(value, (list, tuple)) and isinstance(part, int):
        return value[part] if part < len(value) else None

    return None


class Located:
    """Where an error sits, rendered, with the shape there for the words that read it.

    Attributes:
        line: the location as one line.
        node: the opened schema at the end of the walk, None where no shape is stated there.
    """

    def __init__(self, line: str, node: Schema | None) -> None:
        self.line = line
        self.node = node


def located(
    loc: tuple[int | str, ...],
    document: object,
    model: object,
    given: object,
    place: tuple[int | str, ...] = (),
    naming: Naming = OWN,
    ending: str | None = None,
) -> Located:
    """Where an error sits, as one line that fails closed: walked() beside the model's core schema, and the positional place where the walk fails.

    The one total point of the renderer: a refusal is constructed inside pydantic's except block,
    where anything raised would chain the report and its input values into the traceback, so a
    failure anywhere in the walk, a key whose repr or equality raises, a spelling pydantic-core
    adds tomorrow, degrades to `a key` for every part of the location, under no shape.
    """

    try:
        return walked(loc, document, model, given, place, naming, ending)
    except Exception:  # noqa: BLE001 - the renderer never raises: by position, never pydantic's report
        return Located(", ".join("a key" for _ in (*loc, *place)), None)


def walked(
    loc: tuple[int | str, ...],
    document: object,
    model: object,
    given: object,
    place: tuple[int | str, ...],
    naming: Naming,
    ending: str | None,
) -> Located:
    """Where an error sits, as one line that fails closed, read beside the model's core schema.

    A part under a model prints as itself when it names a declared field, under a sequence as
    its index, under a union as the one member whose label pydantic put there, by the member's
    own name, under a tagged union as its tag; every other part is a key the file wrote, said by
    its place among its mapping's keys, or as `a key` when the walk has no document to count in;
    an index under no stated shape is a key too. No part is compared with a label anywhere but
    under a union, so a key spelled like a type's or a member's name prints by place.

    `place` holds a rule's own parts after pydantic's, which carry no label: a union there is
    narrowed by the document's value, else by the part's type, and prints no member. The tag
    pydantic writes under a union tagged by the value's type, TextJson's or a contract's over
    JSON kinds, is the value's own type's name: it picks the member and prints nowhere, since
    the part after it, an index under a list or a key's place under a mapping, says the shape,
    and the words say the kind. A key that is no valid Unicode stands in the location with its
    surrogate's bytes replaced, as pydantic-core spells it, and is found by that spelling; two
    keys of one spelling are told apart by the error's input for the refused key alone, and an
    ancestor so spelled prints as `a key`, its value followed no further. `ending`, the error's
    type, says where the location ends: a forbidden key's at a stray key, which prints by place
    whatever field it is spelled like, any other's at a node of its kind.

    A declared part follows a dot, a key of a mapping a space, a stray key a colon, and what
    follows a key of a mapping a comma: "find.overall: key 3 of 3", "selection key 2 of 3, cap".
    Pydantic's marker for a refused key, [key], is read as the marker right after a key of a
    mapping whose keys' schema places the parts after it, the key's own location, and the walk
    goes on under that schema: a union of keys by the member's name, "rows key 2 of 3, [key].str".
    A key the file spelled [key] is told from the marker by structure, and where the structure
    places both readings, a key spelled so whose value fails at once, by the error's input: the
    marker's input is the key object itself, refused_key(), the value's prints by place, or as
    [key], a fixed word, when that value equals the outer key.
    """

    shape = shape_of(model)
    node = shape.entered(shape.root)
    value = document
    known = document is not None
    line = ""
    after_key = False
    marker = False
    keyed: Schema | None = None
    parts = [*((part, False) for part in loc), *((part, True) for part in place)]
    last = len(parts) - 1
    for index, (part, of_rule) in enumerate(parts):
        if not marker and node is not None and is_json_kinds(node) and not of_rule:
            choice = node["choices"].get(part)
            node = shape.entered(choice) if isinstance(choice, dict) else None
            continue

        labelled = node is not None and node["type"] in ("union", "tagged-union")
        rest = tuple(segment for segment, _ in parts[index + 1 :])
        own = False
        if marker:
            taken, next_value = Step(KEY_ITSELF, ".", keyed), value
        elif labelled and not of_rule:
            handed = Part(part, rest, ending=ending)
            taken = labelled_step(shape, node, handed, value, known, naming)
            next_value = value
        else:
            while node is not None and node["type"] in ("union", "tagged-union"):
                node = narrowed(shape, node, part, value, known)
            own = marker_next(shape, node, parts[index + 1 :], naming, ending)
            if own is None:
                own = refused_key(value, part, given, known)
            handed = Part(
                part,
                rest,
                given if own else None,
                ending == EXTRA_FORBIDDEN and index == last and not of_rule,
                ending,
            )
            taken = shaped_step(shape, node, handed, value, known, naming)
            next_value = under(value, part)

        joiner = ", " if after_key and not taken.stray else taken.joiner
        line = taken.segment if line == "" else f"{line}{joiner}{taken.segment}"
        value = next_value
        node = shape.entered(taken.schema)
        after_key = taken.key or taken.stray
        keyed, marker = taken.keyed, own

    return Located(line, node)


def marker_next(
    shape: Shape,
    node: Schema | None,
    after: list[tuple[int | str, bool]],
    naming: Naming,
    ending: str | None,
) -> bool | None:
    """Whether the part at hand is a key of a mapping that the next part, pydantic's marker spelled [key], refuses itself.

    True where the keys' schema alone places the parts after the marker, False where it does not
    or the next part is a rule's, None where the values' schema places the next part as a key
    spelled so too, the tie the error's input settles.
    """

    if (
        node is None
        or node["type"] not in MAPPINGS
        or not after
        or after[0] != (KEY_ITSELF, False)
    ):
        return False

    rest = tuple(segment for segment, _ in after[1:])
    if not key_itself(shape, node, rest, naming, ending):
        return False

    spelled_so = consumes(
        shape, node.get("values_schema"), (KEY_ITSELF, *rest), naming, ending
    )

    return None if spelled_so else True


def whole(number: float) -> int | float:
    """A number as pydantic prints it: an integral float as the integer."""

    if isinstance(number, float) and number.is_integer():
        return int(number)

    return number

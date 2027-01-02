"""The problems of a record a contract refuses, each as one line that carries none of the record's text: where it sits, a key the file wrote said by its place among its mapping's keys, then words from this module's own tables.

A validator's words are a Reason, a member of a listed closed set, its slots Ordinals of this module's
own counting; pydantic's are the renderer's sentence per type, a number from the error's context at
most. Nothing in a line comes from a message composed over the input. Where a problem sits, the walk
of pydantic's location by the contract's shape, is location.py's, read from there.
"""

import re
import sys
from collections.abc import Collection, Iterable, Iterator, Mapping
from enum import Enum, StrEnum
from functools import cached_property
from pathlib import Path
from typing import (
    Annotated,
    ClassVar,
    NewType,
    NoReturn,
    Self,
    get_args,
)

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Discriminator,
    RootModel,
    Tag,
    ValidationError,
    WithJsonSchema,
)
from pydantic._internal._model_construction import ModelMetaclass
from pydantic_core import ErrorDetails, core_schema

from thirdviewbench.contracts.location import (
    EXTRA_FORBIDDEN,
    OWN,
    Located,
    Naming,
    Schema,
    discriminator_field,
    encodable,
    is_part,
    json_kind,
    located,
    whole,
)

# The two types pydantic gives a validator's own error: printed as the RuleError's reason, else by type alone.
OWN_ERRORS = ("value_error", "assertion_error")

# The faults a library's conversion raises through its boundary (a value, a type, an index or key, an attribute, an overflow, a recursion past the limit): a boundary names its library's classes and this tuple, never a hand list.
CONVERSION_FAULTS = (
    ValueError,
    TypeError,
    LookupError,
    AttributeError,
    ArithmeticError,
    RecursionError,
)


# A place a line names an input by: a file's basename, a line or a key of it, a round, a log by
# its basename and the path argument it came under, or a closed set's member. This module alone
# makes one, through the makers below, so a line holding a Place carries no path and no text from
# a file.
Place = NewType("Place", str)


def valid_text(text: str) -> str:
    """The text once the rule admits it, else refused at its own place, which pydantic's location names, a mapping's key and a union's member among them; the reason is TextReason's, listed below.

    Raises:
        RuleError: the text is no valid Unicode.
    """

    if not encodable(text):
        raise RuleError((), TextReason.NOT_UNICODE)

    return text


def valid_path(path: Path) -> Path:
    """The path once its text passes the rule, as valid_text reads a text.

    Raises:
        RuleError: the path's text is no valid Unicode.
    """

    valid_text(str(path))

    return path


# The text rule as a field's metadata: the validator that reads every text a contract holds as it is validated, so no
# record holds a text a file cannot carry; pydantic's location is the text's place. A constraint on the text, a pattern
# or a length, sits before the rule in its Annotated, so pydantic puts it in the str schema the rule wraps: after the
# rule, pydantic chains it onto the validated schema, and the pattern leaves the JSON schema the TypeScript side reads.
# The census over the package holds every str a contract declares, a mapping's keys and a union's members among them, to
# the rule, in that order.
TEXT_RULE = AfterValidator(valid_text)

# A text with no constraint beyond the rule.
Text = Annotated[str, TEXT_RULE]

# An argument's own text as given on the command line, which a line may name: never a path
# resolved from it and never a value read from a file. A field or a parameter of this type is one
# the census of the lines lets through, so a grep for it lists every such value; a record holds
# it under the text rule, as any text.
Given = NewType("Given", Text)

# Every path a contract holds, under the same rule.
TextPath = Annotated[Path, AfterValidator(valid_path)]


# A JSON value whose every text, a key among them, is Text: pydantic's JsonValue with the rule inside, its members tagged
# by the value's type as pydantic tags its own, so a problem is said at one place. Its JSON schema is any value, as
# JsonValue's, so the generated TypeScript keeps its shape. A value nested 255 deep pydantic refuses at the door, as
# recursion_depth_exceeded, as it refuses its own.
type TextJson = Annotated[
    Annotated[dict[Text, TextJson], Tag("dict")]
    | Annotated[list[TextJson], Tag("list")]
    | Annotated[Text, Tag("str")]
    | Annotated[bool, Tag("bool")]
    | Annotated[int, Tag("int")]
    | Annotated[float, Tag("float")]
    | Annotated[None, Tag("NoneType")],
    Discriminator(json_kind),
    WithJsonSchema({}),
]

# How deep a JSON value a contract holds may nest, measured on pydantic-core 2.50.5: its validator refuses the 255th level of
# TextJson's recursion and its serializer the 254th, wherever in a record the value sits (a root model, a call's arguments,
# a message's call under a run read the same), so a value this deep is the deepest that writes, and a deeper one is refused
# at the door instead of at the writer. The pin writes a record at the bound and refuses one past it, so a version that moves
# either limit fails there.
JSON_DEPTH = 253


def within_depth(value: object) -> object:
    """The value, refused when its containers nest past JSON_DEPTH; read with a stack of its own, so a value nested past the interpreter's recursion limit is measured whole.

    Said at the value's own place, pydantic's location of the field or the key that holds it.

    Raises:
        RuleError: a container of the value sits deeper than JSON_DEPTH.
    """

    pending: list[tuple[object, int]] = [(value, 1)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, Mapping):
            below: Iterable[object] = item.values()
        elif isinstance(item, (list, tuple, set, frozenset)):
            below = item
        else:
            continue

        if depth > JSON_DEPTH:
            raise RuleError((), JsonReason.TOO_DEEP)

        pending.extend((child, depth + 1) for child in below)

    return value


# A JSON value as a record holds one: TextJson within JSON_DEPTH, the measure taken once at the value's root. Every field
# and extra that holds a JSON value is typed through this or through JsonObject; the census over the package refuses a
# TextJson reached under no measure.
BoundedJson = Annotated[TextJson, BeforeValidator(within_depth)]

# A JSON object under the rule: a call's arguments, a request's schema, and the keys a model that allows them keeps beside
# its fields, typed through __pydantic_extra__ so pydantic reads them at their place; each value measured on its own.
JsonObject = dict[Text, BoundedJson]


# The two types of a union's tag gone wrong, whose message names the input's tag, so the line names the discriminator alone.
TAG_ERRORS = ("union_tag_invalid", "union_tag_not_found")

# A slot of a Reason's sentence, {0}-style, which takes an Ordinal alone; the braces of a contract's own word, {number}, are no slot.
SLOT = re.compile(r"\{\d+\}")

# The slots a sentence fills from the error's context, each an int or a float there or the line falls back to the type.
NUMERIC_SLOTS = (
    "min_length",
    "max_length",
    "actual_length",
    "gt",
    "ge",
    "lt",
    "le",
    "multiple_of",
)

# The renderer's own sentence per pydantic error type it carries: a numeric slot from the context, the rest from the contract's annotation at the location. Any other type prints the UNLISTED phrase.
WORDS: dict[str, str] = {
    "missing": "Field required",
    "extra_forbidden": "Extra inputs are not permitted",
    "none_required": "Input should be None",
    "string_type": "Input should be a valid string",
    "string_unicode": "Input should be a valid string, unable to parse raw data as a unicode string",
    "int_type": "Input should be a valid integer",
    "int_parsing": "Input should be a valid integer, unable to parse string as an integer",
    "int_from_float": "Input should be a valid integer, got a number with a fractional part",
    "float_type": "Input should be a valid number",
    "float_parsing": "Input should be a valid number, unable to parse string as a number",
    "bool_type": "Input should be a valid boolean",
    "bool_parsing": "Input should be a valid boolean, unable to interpret input",
    "list_type": "Input should be a valid list",
    "tuple_type": "Input should be a valid tuple",
    "set_type": "Input should be a valid set",
    "dict_type": "Input should be a valid dictionary",
    "model_type": "Input should be a valid dictionary or instance of {model}",
    "model_attributes_type": "Input should be a valid dictionary or object to extract fields from",
    "string_too_short": "String should have at least {min_length} {characters}",
    "string_too_long": "String should have at most {max_length} {characters}",
    "too_short": "{container} should have at least {min_length} {items} after validation, not {actual_length}",
    "too_long": "{container} should have at most {max_length} {items} after validation, not {actual_length}",
    "greater_than": "Input should be greater than {gt}",
    "greater_than_equal": "Input should be greater than or equal to {ge}",
    "less_than": "Input should be less than {lt}",
    "less_than_equal": "Input should be less than or equal to {le}",
    "multiple_of": "Input should be a multiple of {multiple_of}",
    "finite_number": "Input should be a finite number",
    "string_pattern_mismatch": "String should match pattern '{pattern}'",
    "literal_error": "Input should be {expected}",
    "enum": "Input should be {expected}",
    "recursion_depth_exceeded": "Recursion error - maximum validation depth exceeded",
}

# What a bound's sentence calls a container, as pydantic calls it, by the schema's type.
CONTAINERS: dict[str, str] = {
    "list": "List",
    "set": "Set",
    "frozenset": "Frozenset",
    "tuple": "Tuple",
    "dict": "Dictionary",
}

# What a line says of an error whose type the tables do not list: a fixed phrase, never the type's name, which a custom error may spell from stored text.
UNLISTED = "an error of a kind the renderer does not list"

# Every error type pydantic-core itself writes, the closed set a kind is one of; any other type is a custom error's own spelling.
KINDS: frozenset[str] = frozenset(get_args(core_schema.ErrorType))

# The package whose modules alone declare the listed Reason enumerations: this module's own.
PACKAGE = __name__.rpartition(".")[0]

# The key that mints an Ordinal: ordinals() alone passes it to Ordinal.__new__, so Ordinal(...) written anywhere else raises.
_MINT = object()


class Reason(StrEnum):
    """The base of a contract's closed set of reasons: each member one fixed sentence, a {0}-style slot in it taking an Ordinal alone, a position of the renderer's own counting, so a validator's words can carry nothing of the record."""


# This registry names Reason, so it sits below the class rather than in the constants block.
# listed() admits a Reason subclass a contracts module binds at module level under its own name and nothing else, so a run-time enumeration is refused even inside such a module.

# The Reason enumerations whose members a RuleError takes, by identity, read through listed_reasons().
_REASONS: set[type[Reason]] = set()


class Ordinal(int):
    """An integer of the renderer's own counting, a position from one, the one value a Reason's slot takes: ordinals() alone mints one, so a document's number, a plain int, fills no slot and casts to none.

    int.__new__ past the seal is a deliberate act, not a cast.

    Raises:
        TypeError: built anywhere but in ordinals(), which alone holds the minting key.
    """

    __slots__ = ()

    def __new__(cls, position: int, key: object = None) -> Self:
        if key is not _MINT:
            raise TypeError(
                "an Ordinal is minted by ordinals() alone, never built from a number"
            )

        return super().__new__(cls, position)

    def __reduce__(self) -> tuple[object, ...]:
        """An Ordinal crosses a pickle as its position, minted again on the other side: a worker's refusal keeps its counts."""

        return (revived_ordinal, (int(self),))


def revived_ordinal(position: int) -> Ordinal:
    """The Ordinal an unpickle rebuilds, the one ordinals() minted before the worker boundary; the mint's key stays this module's."""

    return Ordinal(position, _MINT)


def revived[Error: BaseException](
    cls: type[Error], args: tuple[object, ...], state: dict[str, object]
) -> Error:
    """A house refusal or a rule's error rebuilt from a pickle: its class, its line and every attribute as they were, __init__ not called, since it would render from a document and a report the other side of the boundary does not hold."""

    error = cls.__new__(cls)
    error.__dict__.update(state)
    error.args = args

    return error


def refuse(refusal: BaseException) -> NoReturn:
    """Raise the refusal with nothing of the exception being handled on it, no cause and no context, so a walker of the chain, a crash reporter or a test plugin finds the refusal alone and never a library's words over the input.

    `raise ... from None` sets no cause and keeps the context out of a traceback, but the
    interpreter still sets __context__ at the raise, to the exception the handler holds. So the
    helper raises inside a handler of its own, takes the context off there and re-raises bare,
    which sets none. Every house refusal raised from a caught exception goes through it; the
    census under tests/ holds the package to that.
    """

    try:
        raise refusal from None
    except BaseException as raised:
        raised.__context__ = None
        raise


class HouseRefusal(Exception):  # noqa: N818 - the house's mark, caught by its name, never raised bare
    """The mark of the house's own refusal classes, a base each derives from beside its own kind: each names a place and a kind by its contract and never a value, so a caller may catch the mark alone and re-say one with its words under its own position.

    An exception without the mark is a library's, whose words may carry its input. Each carries
    the place it names as the renderer wrote it, in `place`, None where its line names a position
    alone; a reader of the place reads it there and never from a cause, since a house refusal is
    raised through refuse(), from no cause and no context. Each crosses a worker boundary whole,
    rebuilt by revived() from its attributes.
    """

    place: str | None = None

    def __reduce__(self) -> tuple[object, ...]:
        """The refusal as a pickle rebuilds it across a worker boundary: by revived(), from its class, its line and its place alone, never by __init__.

        Any other attribute a subclass keeps stays behind, since a stored value may sit in it,
        unless the subclass's own reducer says otherwise.
        """

        return (revived, (type(self), self.args, {"place": self.place}))

    def under(self, where: str, source: str | None = None) -> Self:
        """The same refusal re-said under a position: its class and every attribute kept, its one line `source: where: words`, the source's own opening taken off the words first, or `where: words` with no source; the caller raises it through refuse()."""

        words = str(self)
        if source is not None:
            words = words.removeprefix(f"{source}: ")
            line = f"{source}: {where}: {words}"
        else:
            line = f"{where}: {words}"

        said = self.__class__.__new__(self.__class__)
        said.__dict__.update(self.__dict__)
        said.args = (line, *self.args[1:])

        return said


class RuleError(ValueError):
    """A rule of the contract broken at a place: the place as parts, field names, indices and a mapping's keys, which the renderer says by position, and a Reason with its Ordinals. A caller can put no text of its own in one.

    Raises:
        TypeError: a place that is no tuple of plain names, keys and indices, a reason that is no member of a listed Reason enumeration, or slot values that are not one Ordinal per slot.
    """

    def __init__(
        self, place: tuple[int | str, ...], reason: Reason, *counts: Ordinal
    ) -> None:
        if not isinstance(place, tuple) or not all(is_part(part) for part in place):
            raise TypeError(
                "a RuleError's place is a tuple of field names, keys and indices"
            )

        if type(reason) not in _REASONS:
            raise TypeError(
                "a RuleError's reason is a member of a listed Reason enumeration, never text"
            )

        slots = SLOT.findall(reason.value)
        if len(counts) != len(slots) or not all(is_count(count) for count in counts):
            raise TypeError(
                "a RuleError's slots take one Ordinal each, of the renderer's own counting, never a document's number"
            )

        self.place = place
        self.reason = reason
        self.counts = counts
        sentence = reason.value
        for slot, count in zip(slots, counts, strict=True):
            sentence = sentence.replace(slot, str(count), 1)
        super().__init__(sentence)

    def __reduce__(self) -> tuple[object, ...]:
        """The rule's error as a pickle rebuilds it across a worker boundary: by revived(), its sentence, reason and counts kept, its place left behind, since a part of it may be a document's key.

        The refusal that carries a rule's error renders the place before the boundary.
        """

        state: dict[str, object] = {
            "place": (),
            "reason": self.reason,
            "counts": self.counts,
        }

        return (revived, (type(self), self.args, state))


class RefusalError(HouseRefusal, ValueError):
    """A record outside its contract, with the document it was read from and the contract it was read under, so a key the file wrote is said by its place and never by its text, which is the file's own.

    The one refusal a contract model raises on construction and on model_validate, through the
    base every contract derives from: it keeps the report for the renderer, says the first problem
    as its line, and is a ValueError, so a caller that catches a value error catches it; it is
    raised through refuse(), since the report echoes the input. It keeps the naming the validation took,
    pydantic's by_alias and by_name of the call, so every line reads a field by the spellings the
    document could use. Across a worker boundary it carries its line, its place, its model, its
    naming and its rendered problems and kinds alone: the document and the report, which hold the
    input, stay in the process that read them.
    """

    def __init__(
        self,
        error: ValidationError,
        document: object,
        model: type[BaseModel],
        naming: Naming = OWN,
    ) -> None:
        self.error: ValidationError | None = error
        self.document = document
        self.model = model
        self.naming = naming
        super().__init__(first_problem(error, document, model, naming))
        self.place = first_place(self)

    def report(self) -> ValidationError:
        """Pydantic's report the refusal was built from, which never crosses a worker boundary.

        Raises:
            TypeError: the refusal was restored past a boundary and carries its lines alone.
        """

        if self.error is None:
            raise TypeError(
                "a refusal restored past a worker boundary carries its rendered lines and no report"
            )

        return self.error

    @cached_property
    def said(self) -> list[str]:
        """Every problem of the record as one line each, rendered once from the report."""

        return every_problem(self.report(), self.document, self.model, self.naming)

    @cached_property
    def stated(self) -> list[tuple[str, Reason | None]]:
        """Every problem's kind as the validator stated it, read once from the report.

        Pydantic's error type where it is one of pydantic-core's own, else the fixed phrase for
        an unlisted kind, since a custom error spells its type as it likes and a stored value
        could be in it; and the listed Reason a rule of the contract raised, None where pydantic's
        own validation refused.
        """

        return [
            (
                found["type"] if found["type"] in KINDS else UNLISTED,
                rule.reason if (rule := rule_in(found)) is not None else None,
            )
            for found in self.report().errors()
        ]

    def problems(self) -> list[str]:
        """Every problem of the record, one line each."""

        return list(self.said)

    def over(self, document: object) -> RefusalError:
        """The same report said over another document, the profile file as written where base.yaml was merged under it before validation: a key's place is then counted among the file's own keys.

        Raises:
            TypeError: the refusal was restored past a worker boundary and has no report to re-say.
        """

        return RefusalError(self.report(), document, self.model, self.naming)

    def kinds(self) -> list[tuple[str, Reason | None]]:
        """Every problem's kind as the validator stated it: what a test reads to know which validator fired, since a line says a validator's error by its type alone."""

        return list(self.stated)

    def __reduce__(self) -> tuple[object, ...]:
        """The refusal as a pickle rebuilds it, across a worker boundary: by revived(), from its line, its place, its model and its problems and kinds rendered now; never the document nor the report, which echo the input."""

        state: dict[str, object] = {
            "error": None,
            "document": None,
            "model": self.model,
            "naming": self.naming,
            "place": self.place,
            "said": self.said,
            "stated": self.stated,
        }

        return (revived, (type(self), self.args, state))


def file_place(path: Path | str) -> Place:
    """The place of a file: its basename alone, whatever folder it sits in."""

    return Place(Path(path).name)


def given_place(folder: Given, name: str) -> Place:
    """The place of a file under a folder as the command line gave it: the folder's spelling as typed, a leading ./ kept where Path drops it, one separator unless the spelling ends in one, then the file's fixed name; never the resolved path."""

    if folder.endswith("/"):
        return Place(f"{folder}{name}")

    return Place(f"{folder}/{name}")


def log_place(position: int, under: int) -> Place:
    """The place of a log the walk read: its 1-based position among the logs walked, and the position, among the paths given, of the folder it was walked under or of the log named outright; never its name, which a listing may have stored."""

    return Place(f"log {position} under path {under}")


def copy_place(under: int) -> Place:
    """The place of a stored copy the walker was handed: its position among the copies of the sessions read, in index order, never its hash or its file."""

    return Place(f"copy {under} of the store")


def member_place(value: str, members: Collection[str], role: str, number: int) -> Place:
    """A closed set's member as a line names it: the member equal to the value, so the text is the set's own and none of the value's, else the role and the value's number among its kind."""

    for member in members:
        if member == value:
            return Place(member)

    return Place(f"{role} {number}")


def known_place(value: str, members: Collection[str], other: str) -> Place:
    """A closed set's member as a line names it, or the fixed word for any other value: the member equal to the value, so the text is the set's own, else `other`."""

    for member in members:
        if member == value:
            return Place(member)

    return Place(other)


def line_place(place: Place, number: int) -> Place:
    """The place of one line of a file: the file's place, a colon and the line's number, counted from one."""

    return Place(f"{place}:{number}")


def key_place(place: Place, number: int) -> Place:
    """The place of one entry of a file: the file's place and the entry's number, counted from one."""

    return Place(f"{place}: entry {number}")


def field_place(place: Place, field: str) -> Place:
    """The place of one field of a record: the record's place, a colon and the field's name as the contract spells it, never a value the field holds."""

    return Place(f"{place}: {field}")


def named_place(place: Place, role: str, number: int) -> Place:
    """The place of one numbered thing under a place: the place, the role in fixed words and the number, counted from one."""

    return Place(f"{place}: {role} {number}")


def set_place(name: Given, run: int) -> Place:
    """The place of one run of a set of the report: the set's name as the command line gave it and the run's number among the set's runs."""

    return Place(f"set {name} run {run}")


def round_place(number: int, section: str) -> Place:
    """The place of a round of the loop: its number and the section, a word of a closed set."""

    return Place(f"round {number} {section}")


def is_model(kind: object) -> bool:
    """Whether the annotation is a contract model."""

    return isinstance(kind, type) and issubclass(kind, BaseModel)


def is_count(value: object) -> bool:
    """Whether a value is an Ordinal, the one integer a sentence's slot takes; a plain int, a document's number among them, is none."""

    return type(value) is Ordinal


def is_number(value: object) -> bool:
    """Whether a value is a number a sentence may carry from the error's context, a plain int or float by its type alone, a bool being none."""

    return type(value) in (int, float)


def listed(reasons: type[Reason]) -> None:
    """A contract's Reason enumeration listed among the reasons a RuleError takes: the statement after the class, once the module binds the name, which a decorator would run before.

    Raises:
        TypeError: anything but a Reason subclass a module of thirdviewbench.contracts binds at module level under its own name: a run-time enumeration, a class local to a function, an impostor under a declared name.
    """

    if (
        not isinstance(reasons, type)
        or not issubclass(reasons, Reason)
        or reasons is Reason
    ):
        raise TypeError("a listed enumeration is a subclass of Reason")

    module = sys.modules.get(reasons.__module__)
    bound = module is not None and vars(module).get(reasons.__qualname__) is reasons
    if not reasons.__module__.startswith(f"{PACKAGE}.") or not bound:
        raise TypeError(
            f"a listed enumeration is bound at module level by a module of {PACKAGE} under its own name, never built at run time"
        )

    _REASONS.add(reasons)


def listed_reasons() -> frozenset[type[Reason]]:
    """The listed Reason enumerations, read-only: a RuleError takes a member of one of these."""

    return frozenset(_REASONS)


def ordinals[Item](items: Iterable[Item]) -> Iterator[tuple[Ordinal, Item]]:
    """Each item with its position as an Ordinal, counted from one as a reader counts entries: the renderer's own counting, the one form that fills a slot, so a position a validator reports is the code's and never a number the document gave."""

    return ((Ordinal(position, _MINT), item) for position, item in enumerate(items, 1))


def plural(noun: str, count: object) -> str:
    """The noun, pluralized unless the count is one."""

    if count == 1:
        return noun

    return f"{noun}s"


def expected_of(node: Schema | None) -> str | None:
    """The values a Literal or an Enum shape takes, written as pydantic writes them, None for any other shape."""

    if node is None:
        return None

    if node["type"] == "literal":
        values = [
            value.value if isinstance(value, Enum) else value
            for value in node["expected"]
        ]
    elif node["type"] == "enum":
        values = [getattr(member, "value", member) for member in node["members"]]
    else:
        return None

    written = [repr(value) for value in values]
    if len(written) == 1:
        return written[0]

    return f"{', '.join(written[:-1])} or {written[-1]}"


def pattern_of(node: Schema | None) -> str | None:
    """The pattern a text shape constrains its strings to, None where it has none."""

    if node is None or node["type"] != "str":
        return None

    pattern = node.get("pattern")
    if pattern is None:
        return None

    return str(getattr(pattern, "pattern", pattern))


def container_of(node: Schema | None) -> str:
    """What a bound's sentence calls the shape, as pydantic does: List, Set, Frozenset, Tuple, Dictionary, else Value."""

    if node is None:
        return "Value"

    return CONTAINERS.get(node["type"], "Value")


def slot_values(error: ErrorDetails, where: Located) -> dict[str, object]:
    """What the sentence of a listed type may fill its slots with.

    Numbers from the error's context alone, and the contract's own words at the location, read
    from its schema there: a model's name, a container's, a pattern, a Literal's or an Enum's values.
    """

    context = error.get("ctx") or {}
    values: dict[str, object] = {
        name: whole(context[name])
        for name in NUMERIC_SLOTS
        if is_number(context.get(name))
    }
    values["characters"] = plural(
        "character", values.get("min_length", values.get("max_length"))
    )
    values["items"] = plural("item", values.get("min_length", values.get("max_length")))
    values["container"] = container_of(where.node)
    if where.node is not None and where.node["type"] == "model":
        values["model"] = where.node["cls"].__name__
    expected = expected_of(where.node)
    if expected is not None:
        values["expected"] = expected
    pattern = pattern_of(where.node)
    if pattern is not None:
        values["pattern"] = pattern

    return values


def named_kind(kind: str) -> str:
    """An error's type as a line may carry it: pydantic's own names, the listed, the validator's and the tag kinds, else the fixed phrase for an unlisted kind, since a custom error spells its type as it likes."""

    if kind in WORDS or kind in OWN_ERRORS or kind in TAG_ERRORS:
        return kind

    return UNLISTED


def own_words(error: ErrorDetails) -> str:
    """The words of a validator's own error: its RuleError's sentence, or the error's type alone when a validator raised anything else."""

    context = error.get("ctx") or {}
    for value in context.values():
        if isinstance(value, RuleError):
            return str(value)

    return error["type"]


def rule_in(error: ErrorDetails) -> RuleError | None:
    """The RuleError a validator's error carries, None for any other error."""

    context = error.get("ctx") or {}
    for value in context.values():
        if isinstance(value, RuleError):
            return value

    return None


def words_of(error: ErrorDetails, where: Located) -> str:
    """The words of an error from this module's tables alone: a RuleError's sentence, a tag error by the discriminator's name, a listed type's sentence with its slots filled, any other type by the UNLISTED phrase."""

    kind = error["type"]
    if kind in OWN_ERRORS:
        return own_words(error)

    if kind in TAG_ERRORS:
        field = discriminator_field(where.node)
        return (
            f"{kind} under {field if field is not None else 'a callable discriminator'}"
        )

    template = WORDS.get(kind)
    if template is None:
        return UNLISTED

    try:
        return template.format_map(slot_values(error, where))
    except KeyError:
        return kind


def problem(
    error: ErrorDetails,
    document: object,
    model: type[BaseModel],
    naming: Naming = OWN,
) -> str:
    """One of pydantic's errors as a line: where it sits under the contract, read by the naming the validation took, a RuleError's own place after pydantic's, then words from the tables; nothing from a message composed over the input."""

    rule = rule_in(error)
    where = located(
        tuple(error["loc"]),
        document,
        model,
        error.get("input"),
        rule.place if rule is not None else (),
        naming,
        error["type"],
    )
    words = words_of(error, where)
    if where.line == "":
        return words

    return f"{where.line}: {words}"


def first_place(error: RefusalError) -> str:
    """The first problem's place as located() renders it, fields and indices joined by dots and a key by its position, never its text: what a caller that keeps a refusal's place stores, in place of the location's own parts."""

    first = error.report().errors()[0]
    rule = rule_in(first)

    return located(
        tuple(first["loc"]),
        error.document,
        error.model,
        first.get("input"),
        rule.place if rule is not None else (),
        error.naming,
        first["type"],
    ).line


def first_problem(
    error: ValidationError,
    document: object,
    model: type[BaseModel],
    naming: Naming = OWN,
) -> str:
    """The first problem of a record outside its contract, as problem() writes it."""

    return problem(error.errors()[0], document, model, naming)


def refused_record(error: ValidationError) -> str:
    """A record built in memory outside its contract, as a command's line says it: the record's kind, the first problem's field path and its kind from the tables, never the value pydantic echoes.

    For a record read from a file, which has a position, stored_detail() and first_problem()
    say the place instead.
    """

    found = error.errors()[0]
    place = ".".join(str(part) for part in found["loc"])
    kind = own_words(found) if rule_in(found) is not None else named_kind(found["type"])

    return ": ".join(part for part in (error.title, place, kind) if part)


def every_problem(
    error: ValidationError,
    document: object,
    model: type[BaseModel],
    naming: Naming = OWN,
) -> list[str]:
    """Every problem of a record outside its contract, in pydantic's order, one line each."""

    return [problem(found, document, model, naming) for found in error.errors()]


def error_kind(error: ValidationError) -> str:
    """The first error's type and nothing else, for a reader of input a document is not kept for; an unlisted type by the fixed phrase."""

    kind = error.errors()[0]["type"]
    if kind == "json_invalid":
        return kind

    return named_kind(kind)


def stored_detail(error: RefusalError) -> str:
    """A stored file's refusal: the first problem's place and kind, never pydantic's message, whatever validator wrote it and whatever values it interpolated; a RefusalError alone, so no bare ValidationError reaches a line.

    The place is the location's first part (its parent's for an extra key, which the location names)
    under located()'s rule, so a declared field prints and a key the file wrote prints by place; the
    kind is pydantic's error type, an unlisted one by the fixed phrase, and a rule's error its listed
    sentence.

    Raises:
        TypeError: anything but a RefusalError, a bare ValidationError among it.
    """

    if not isinstance(error, RefusalError):
        raise TypeError(
            "a stored detail is read from a RefusalError alone: validate through validated()"
        )

    first = error.report().errors()[0]
    loc = tuple(first["loc"])
    if first["type"] == EXTRA_FORBIDDEN:
        loc = loc[:-1]

    # A rule's error carries its own place and its listed sentence, as the renderer prints them elsewhere.
    rule = rule_in(first)
    place = rule.place if rule is not None else ()
    given = first.get("input")
    if loc:
        where = located(
            loc[:1], error.document, error.model, given, naming=error.naming
        )
    else:
        where = located((), error.document, error.model, given, place[:1], error.naming)
    kind = own_words(first) if rule is not None else named_kind(first["type"])
    if where.line == "":
        return kind

    return f"{where.line}: {kind}"


class TextReason(Reason):
    """The one reason a contract's text is refused for beyond its shape: it is no Unicode a file can hold."""

    NOT_UNICODE = "is not valid Unicode"


listed(TextReason)


class JsonReason(Reason):
    """The one reason a JSON value a contract holds is refused for beyond its shape and its texts: it nests past the depth a record writes."""

    TOO_DEEP = "is nested past the depth a record writes"


listed(JsonReason)


def without_extra(cls: type, options: Mapping[str, object]) -> None:
    """Refuse pydantic's per-call extra option on a contract: the keys a model keeps beside its fields are its own configuration's, typed under the text rule where it allows them, and a call neither widens nor narrows that.

    A call allowing extras on a model that forbids them would hold texts no rule read, reachable
    through model_extra and dict(model) and written by no dump.

    Raises:
        TypeError: the call names extra.
    """

    if "extra" in options:
        raise TypeError(
            f"{cls.__name__} takes no extra on a validation call: a contract's extras are its own configuration's"
        )


def naming_of(options: Mapping[str, object]) -> Naming:
    """The naming a validation call took, from pydantic's own keywords by_alias and by_name among its options, None each where the call left it to the model."""

    by_alias = options.get("by_alias")
    by_name = options.get("by_name")

    return Naming(
        by_alias if isinstance(by_alias, bool) else None,
        by_name if isinstance(by_name, bool) else None,
    )


class ContractMeta(ModelMetaclass):
    """The metaclass every contract model is made by: a construction, `Model(...)`, that the contract refuses is said through the renderer as a RefusalError raised through refuse(), as model_validate says it.

    The class's __init__ stays pydantic's own: a custom __init__ is what pydantic calls to build a
    nested model from its mapping, so a conversion there would run inside the validation and be
    reported as a validator's error, and a mapping with keys that are no names would not even call.
    """

    def __call__[M: BaseModel](cls: type[M], /, *root: object, **data: object) -> M:  # noqa: N805 - a metaclass's receiver is the class
        """The model from its arguments, refused through the renderer; the class positional-only, so a field or an extra named cls passes as data."""

        # The base named, not super(): on a plain call the checker follows typeshed's `cls: type[M]` receiver and types the construction as M.
        try:
            return ModelMetaclass.__call__(cls, *root, **data)
        except ValidationError as error:
            refuse(RefusalError(error, document_of(cls, root, data), cls))


def document_of(
    cls: type, root: tuple[object, ...], data: Mapping[str, object]
) -> object:
    """The document a construction call validated, which the renderer counts keys in: the one positional argument, a root model's `root` keyword, which pydantic reads as the document itself, else the keywords as a mapping."""

    if root:
        return root[0]

    if issubclass(cls, RootModel) and set(data) == {"root"}:
        return data["root"]

    return data


class ContractRules:
    """What every contract model is read under, a mixin so a root model takes it beside its own base, with ContractMeta as its metaclass.

    One rule, which closes a class of leak by construction: a document the contract refuses is
    said through the renderer, by place and kind, as a RefusalError raised through refuse(), never
    as pydantic's report, which echoes the input. A new model takes it with its base. The texts
    are held by their type, Text, whose validator refuses one no file carries at pydantic's own
    place; the census over the package holds every str a contract declares to it.
    """

    @classmethod
    def model_validate(cls, obj: object, **options: object) -> Self:
        """The document under the contract, refused through the renderer; pydantic's own call forms, obj positional or by name, every option but extra, which a contract never takes on a call.

        Raises:
            TypeError: the call names extra.
        """

        without_extra(cls, options)
        try:
            return super().model_validate(obj, **options)
        except ValidationError as error:
            refuse(RefusalError(error, obj, cls, naming_of(options)))

    @classmethod
    def model_validate_json(
        cls, json_data: str | bytes | bytearray, **options: object
    ) -> Self:
        """The JSON text under the contract, refused through the renderer with no document to count keys in; pydantic's own call forms, json_data positional or by name."""

        without_extra(cls, options)
        try:
            return super().model_validate_json(json_data, **options)
        except ValidationError as error:
            refuse(RefusalError(error, None, cls, naming_of(options)))

    @classmethod
    def model_validate_strings(cls, obj: object, **options: object) -> Self:
        """The document of strings under the contract, refused through the renderer; pydantic's own call forms, obj positional or by name."""

        without_extra(cls, options)
        try:
            return super().model_validate_strings(obj, **options)
        except ValidationError as error:
            refuse(RefusalError(error, obj, cls, naming_of(options)))


class Contract(ContractRules, BaseModel, metaclass=ContractMeta):
    """The base of every contract model: a record read under the contract rules, rendered closed, its texts Text."""


class SetContract(Contract):
    """The base of every set read whole from one YAML file through readers.question_sets: `what` is the kind of set the refusal of a file that is no .yaml file names, declared by every set or refused as the class is made."""

    what: ClassVar[str]

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: object) -> None:
        """Pydantic's hook once the class is built: a set that declares no kind, its own or an inherited one, is refused here, not at its first suffix refusal.

        Raises:
            TypeError: the class declares no `what`.
        """

        super().__pydantic_init_subclass__(**kwargs)
        if not hasattr(cls, "what"):
            raise TypeError(
                f"{cls.__name__} declares no `what`, the kind of set its suffix refusal names"
            )

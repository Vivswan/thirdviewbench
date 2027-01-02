"""The one refusal path every YAML-document reader shares: strict_yaml's validated() under any contract, and the rendering of contracts/refusal.py, which prints a key the file wrote by its place and a validator's words only when they are a RuleError's.

So a contract written tomorrow, a dict-keyed field, a union or a validator of its own, cannot print a
stored key or a stored value: the sentinel sweep plants one sentence in every string position of every
contract's example document and reads every line back.
"""

import copy
import pickle
import sys
import traceback
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

import pytest
from helpers.root import placed
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    RootModel,
    Tag,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError, PydanticKnownError

import thirdviewbench.contracts
from thirdviewbench.contracts.build import BuildRecord, RecordReason
from thirdviewbench.contracts.calibration import Unit, UnitReason
from thirdviewbench.contracts.questions import QuestionReason, QuestionSet
from thirdviewbench.contracts.refusal import (
    UNLISTED,
    WORDS,
    HouseRefusal,
    Ordinal,
    Reason,
    RefusalError,
    RuleError,
    TextJson,
    every_problem,
    expected_of,
    first_problem,
    listed,
    listed_reasons,
    ordinals,
    problem,
    refuse,
    stored_detail,
)
from thirdviewbench.contracts.root import (
    Profile,
    ReaderBase,
    Source,
    TierReason,
    Trajectory,
)
from thirdviewbench.contracts.store import TierFile
from thirdviewbench.contracts.survey.run import Message, MessageReason
from thirdviewbench.data.survey.scrub import MergedKeysError
from thirdviewbench.data.survey.sources.records import RowShapeError
from thirdviewbench.readers.json_line import loaded_json
from thirdviewbench.readers.strict_yaml import (
    LoaderReason,
    StrictLoaderError,
    loaded_yaml,
    refusal,
    validated,
)
from thirdviewbench.testing import contracts_modules
from thirdviewbench.workers import PACKAGE

# A sentence planted where a key, a value or a tag is written, which no line of a refusal may carry.
SENTINEL = "could this reader take the answer from the first screen"
SECOND = "would the reader want the point before the setup"

# The sentinel under 300 single-item lists, past the depth pydantic validates a JSON value to.
DEEP: object = SENTINEL
for _ in range(300):
    DEEP = [DEEP]

# Two legitimate counts, the renderer's own from one, for the slot a case leaves well, and REPEAT's sentence over them.
ONE, TWO = (position for position, _ in ordinals("ab"))
REPEATED = "gives entry 1 again as entry 2"

# The twins of the construction guard's cases: the legitimate form at a place, or at none, with the sentence it renders.
BLANK_AT_X = (lambda: RuleError(("x",), QuestionReason.BLANK), "is blank")
BLANK_AT_TEXT = (lambda: RuleError(("text",), QuestionReason.BLANK), "is blank")
BLANK_HERE = (lambda: RuleError((), QuestionReason.BLANK), "is blank")
REPEAT_HERE = (lambda: RuleError((), TierReason.REPEAT, ONE, TWO), REPEATED)

# The example tier and the tests' audit question set, the documents the sweep plants into.
PUBLIC = PACKAGE / "tests" / "data" / "root" / "store" / "data" / "public"
QUESTIONS = PACKAGE / "tests" / "data" / "audit" / "questions.yaml"

# A position in a document: a key of a mapping, renamed or added beside, or a string value.
Position = tuple[str, tuple[int | str, ...], str | None]

# A well-formed document of each shape.
SHAPES = {
    "either": {"kind": "by_name", "name": "x"},
    "pair": [{"kind": "by_count", "count": 1}, {"k": 1}],
    "tagged": {"kind": "by_count", "count": 2},
    "loose": "plain",
    "clash": {"kind": "beta", "alpha": 1},
    "numbered": {"kind": 2, "w": 1},
    "generic": {"a": 1},
    "object_form": {"kind": "by_name", "name": "y"},
}


class Entry(BaseModel):
    """A value under a key the file writes: a list of lines, nothing else."""

    model_config = ConfigDict(extra="forbid")

    lines: list[str]


class Keyed(BaseModel):
    """A contract of tomorrow, defined here alone: a mapping keyed by what the file writes with model values, and a second keyed by a patterned string."""

    model_config = ConfigDict(extra="forbid")

    entries: dict[str, Entry]
    tags: dict[Annotated[str, Field(pattern="^[a-z]+$")], int] = {}


class ByName(BaseModel):
    """One member of a union, told apart by kind, with a string field."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["by_name"]
    name: str


class ByCount(BaseModel):
    """The other member, with an integer field."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["by_count"]
    count: int


class Alpha(BaseModel):
    """A member whose field is named like the other member's tag."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["alpha"]
    beta: str


class Beta(BaseModel):
    """The other member, whose field is named like the first's tag."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["beta"]
    alpha: int


def by_field(value: object) -> str:
    """The Tag a callable discriminator picks: name for a mapping with a name, count otherwise."""

    if isinstance(value, dict) and "name" in value:
        return "name"

    return "count"


class Two(BaseModel):
    """A member told apart by an integer tag."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal[2]
    w: int


class Three(BaseModel):
    """The other member under an integer tag."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal[3]
    v: int


class KindEnum(Enum):
    """An enumeration a Literal tag may take, which pydantic writes by its value."""

    ONE = "one"


class Rooted(RootModel[Annotated[ByName | ByCount, Discriminator("kind")]]):
    """A RootModel over a union told apart by the object form of the discriminator."""


class Shapes(BaseModel):
    """The union and tuple shapes a location walks: a discriminated union of two members with differing fields, a fixed tuple with a keyed mapping second, Tag-labelled members under a callable discriminator, a model beside a plain string.

    Then a union whose tag equals a field name on the other member, one told apart by an integer
    tag, a parameterized member beside a list, and the object form of the discriminator on a field.
    """

    model_config = ConfigDict(extra="forbid")

    either: Annotated[ByName | ByCount, Field(discriminator="kind")]
    pair: tuple[
        Annotated[ByName | ByCount, Field(discriminator="kind")], dict[str, int]
    ]
    tagged: Annotated[
        Annotated[ByName, Tag("name")] | Annotated[ByCount, Tag("count")],
        Discriminator(by_field),
    ]
    loose: ByName | str
    clash: Annotated[Alpha | Beta, Field(discriminator="kind")]
    numbered: Annotated[Two | Three, Field(discriminator="kind")]
    generic: dict[str, int] | list[str]
    object_form: Annotated[ByName | ByCount, Discriminator("kind")]


class Color(Enum):
    """An enumeration, for the enum message."""

    red = "red"


class Inner(BaseModel):
    """A nested model, for the model_type message."""

    x: int


class Words(BaseModel):
    """One field per message type of pydantic's own that a line carries whole, each with a default that passes."""

    model_config = ConfigDict(extra="forbid")

    name: str
    text: str = "t"
    whole: int = 0
    real: float = 0.0
    flag: bool = False
    items: list[str] = []
    pair: tuple[int, int] = (0, 0)
    bag: set[str] = set()
    table: dict[str, int] = {}
    inner: Inner = Inner(x=0)
    who: Annotated[ByName | ByCount, Field(discriminator="kind")] = ByName(
        kind="by_name", name="n"
    )
    nothing: None = None
    short: Annotated[str, Field(min_length=3)] = "abc"
    long: Annotated[str, Field(max_length=3)] = "abc"
    few: Annotated[list[str], Field(min_length=2)] = ["a", "b"]
    many: Annotated[list[str], Field(max_length=1)] = ["a"]
    above: Annotated[int, Field(gt=0)] = 1
    at_least: Annotated[int, Field(ge=0)] = 0
    below: Annotated[int, Field(lt=10)] = 1
    at_most: Annotated[int, Field(le=10)] = 1
    even: Annotated[int, Field(multiple_of=2)] = 2
    finite: Annotated[float, Field(allow_inf_nan=False)] = 1.0
    patterned: Annotated[str, Field(pattern="^[a-z]+$")] = "abc"
    one_of: Literal["a", "b"] = "a"
    color: Color = Color.red
    deep: TextJson = None


class Spoof(BaseModel):
    """A contract whose validator raises pydantic's own error types with planted words: a custom error under an allowed type with a planted template and context, and a known error with planted expected values."""

    model_config = ConfigDict(extra="forbid")

    text: str = "t"
    one_of: Literal["a", "b"] = "a"
    custom: bool = False
    known: bool = False

    @model_validator(mode="after")
    def spoof(self) -> Spoof:
        """Raise the planted error the document asks for."""

        if self.custom:
            raise PydanticCustomError(
                "string_type", "unknown name {name}", {"name": SENTINEL}
            )

        if self.known:
            raise PydanticKnownError("literal_error", {"expected": SENTINEL})

        return self


class KnownSpoof(BaseModel):
    """A contract whose field validator raises pydantic's own literal error with planted expected values."""

    one_of: Literal["a", "b"] = "a"

    @field_validator("one_of")
    @classmethod
    def spoof(cls, value: str) -> str:
        """Raise the planted known error for any value."""

        if value:
            raise PydanticKnownError("literal_error", {"expected": SENTINEL})

        return value


class Spelled(BaseModel):
    """A contract whose validator raises a custom error under a type name of its own spelling, planted words in the name and the message, as no validator of the repository may."""

    text: str = "t"

    @model_validator(mode="after")
    def spell(self) -> Spelled:
        """Raise the custom error under the planted type name."""

        raise PydanticCustomError(
            SENTINEL.replace(" ", "_"), "planted {name}", {"name": SENTINEL}
        )


class Sized(BaseModel):
    """A contract whose validator raises pydantic's own string_too_short with the document's `least` as the context's min_length, so a test can put an int subclass whose own text is planted where the renderer reads a number."""

    least: object = 3

    @model_validator(mode="after")
    def too_short(self) -> Sized:
        """Raise the bound error with the document's `least` in its context."""

        raise PydanticCustomError(
            "string_too_short", "planted {min_length}", {"min_length": self.least}
        )


class Bare(BaseModel):
    """A contract whose validator raises a bare ValueError with the value in it, as no validator of the repository may."""

    text: str

    @model_validator(mode="after")
    def refuse_with_the_value(self) -> Bare:
        """Raise the text itself."""

        raise ValueError(self.text)


class Ruled(BaseModel):
    """A contract whose validator raises the one refusal type, a place and a reason of a closed set."""

    text: str

    @model_validator(mode="after")
    def refuse_by_place(self) -> Ruled:
        """Raise by place and kind alone."""

        raise RuleError(("text",), QuestionReason.BLANK)


class Unlisted(Reason):
    """A Reason enumeration no contract lists, defined here with no listed() statement after it: its member passes no guard, however the enumeration was built."""

    PLANTED = SENTINEL


class Worded(int):
    """An int subclass whose own text is a planted sentence, as a slot must never print."""

    def __str__(self) -> str:
        return SENTINEL


class Said(str):
    """A str subclass equal to a field's name whose own text is a planted sentence, as a place must never print."""

    __slots__ = ()

    def __str__(self) -> str:
        return SENTINEL


class Loud(Ordinal):
    """An Ordinal subclass whose own text is a planted sentence, built past the seal through int.__new__, as a slot must never print."""

    __slots__ = ()

    def __str__(self) -> str:
        return SENTINEL


class Counting(BaseModel):
    """A contract of tomorrow whose validator fills REPEAT's two slots: with the table's key positions through ordinals(), or with a document's number, cast to an Ordinal or handed to ordinals() as a start it does not take, as no validator may."""

    model_config = ConfigDict(extra="forbid")

    table: dict[str, str] = {}
    cast: int | None = None
    start: Literal[0, 1] | None = None

    @model_validator(mode="after")
    def two_keys_are_a_repeat(self) -> Counting:
        """Refuse a table of two keys or more by the first two keys' positions, or by the document's own number, cast or handed as a start, when it gives one."""

        if self.cast is not None:
            raise RuleError(
                ("table",), TierReason.REPEAT, Ordinal(self.cast), Ordinal(self.cast)
            )

        counted = ordinals(self.table)
        if self.start is not None:
            counted = ordinals(self.table, self.start)
        positions = [position for position, _ in counted]
        if len(positions) >= 2:
            raise RuleError(("table",), TierReason.REPEAT, *positions[:2])

        return self


def local_reason() -> type[Reason]:
    """A Reason subclass a function declares, its module spelled as a contracts module's: bound nowhere, its qualname carrying <locals>."""

    class Problem(Reason):
        __module__ = "thirdviewbench.contracts.questions"

        DETAIL = SENTINEL

    return Problem


class Table(RootModel[dict[str, int]]):
    """A RootModel over a mapping keyed by what the file writes, whose location's first part is the document's own key."""


def positions(node: object, path: tuple[int | str, ...] = ()) -> list[Position]:
    """Every string position of a document: each key of each mapping, to rename and to add beside, and each string value."""

    found: list[Position] = []
    if isinstance(node, dict):
        for key, value in node.items():
            found.append(("renamed", path, key))
            found.extend(positions(value, (*path, key)))
        found.append(("added", path, None))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            found.extend(positions(item, (*path, index)))
    elif isinstance(node, str):
        found.append(("value", path, None))

    return found


def planted(document: object, position: Position) -> object:
    """A copy of the document with the sentinel at the position: a key renamed to it, a key of it added, or a value replaced by it."""

    kind, path, key = position
    if kind == "value" and not path:
        return SENTINEL

    copied = copy.deepcopy(document)
    node = copied
    for part in path[:-1] if kind == "value" else path:
        node = node[part]
    if kind == "value":
        node[path[-1]] = SENTINEL
    elif kind == "added":
        node[SENTINEL] = SECOND
    else:
        entries = list(node.items())
        node.clear()
        for name, value in entries:
            node[SENTINEL if name == key else name] = value

    return copied


def tier(relative: str) -> object:
    """A file of the example tier as its document, a profile file read from the profiles tier beside its store."""

    return loaded_yaml(placed(PUBLIC, Path(relative)).read_bytes())


def drafted(relative: str) -> object:
    """A document of the draft's hand-written records folder: a drafted trajectory's YAML."""

    return loaded_yaml(
        (PACKAGE / "tests" / "data" / "root-draft" / relative).read_bytes()
    )


def first_line(path: Path) -> object:
    """The first line of a JSON Lines file as its document."""

    return loaded_json(path.read_bytes().splitlines()[0])


def checks_doubled() -> object:
    """A hand-written profile whose check lines read [A, A, B, B]: two lines, each twice."""

    return {
        "reader": "a reader who skims",
        "conditions": ["dyslexia"],
        "rule": "Short lines.",
        "check": ["is it short", "is it short", "is it plain", "is it plain"],
    }


@pytest.mark.parametrize(
    ("model", "document", "strict"),
    [
        (QuestionSet, loaded_yaml(QUESTIONS.read_bytes()), True),
        (TierFile, tier("tier.yaml"), None),
        (Profile, checks_doubled(), None),
        (Source, tier("sources/example-source/source.yaml"), None),
        (Source, tier("sources/chat-source/source.yaml"), None),
        (Trajectory, drafted("trajectories/t-0001.yaml"), None),
        (ReaderBase, tier("profiles/example/base.yaml"), None),
        (Profile, tier("profiles/baselines/neutral.yaml"), None),
        (Keyed, {"entries": {"one": {"lines": ["a"]}}, "tags": {"ok": 1}}, None),
        (Keyed, {"entries": {"[key]": {"lines": ["a"]}}, "tags": {"ok": 1}}, None),
        (Shapes, SHAPES, None),
        (Rooted, {"kind": "by_count", "count": 1}, None),
        (Table, {"a": 1}, None),
        (Counting, {"table": {"a": "x"}}, None),
        (Spoof, {"text": "t"}, None),
        (
            Unit,
            first_line(PACKAGE / "tests" / "data" / "calibration" / "units.jsonl"),
            None,
        ),
        (
            BuildRecord,
            first_line(PACKAGE / "tests" / "data" / "root-build" / "records.jsonl"),
            None,
        ),
    ],
    ids=[
        "the audit's question set",
        "the example tier file",
        "a profile with two check lines twice, refused as it stands",
        "the agentic source",
        "the chat source",
        "the example trajectory",
        "the example reader base",
        "the neutral profile",
        "a dict-keyed contract defined here",
        "a dict-keyed contract holding a key spelled like the marker",
        "the union and tuple shapes defined here",
        "a RootModel over an object-form discriminator",
        "a RootModel over a mapping",
        "a contract whose validator counts the document's keys",
        "a contract that spoofs pydantic's own types",
        "a units line",
        "a build record",
    ],
)
def test_a_sentinel_planted_in_every_string_position_reaches_no_rendered_line(
    model: type[BaseModel], document: object, strict: bool | None
) -> None:
    """The generalization: with the sentinel at every key, added key, value and tag of a well-formed document in turn, validated through the shared path, no rendered problem carries it, whatever error kind, validator or union the contract has.

    A planted position that still passes is no refusal and proves nothing; the others are the pin.
    """

    refused = 0
    for position in positions(document):
        try:
            validated(planted(document, position), model, strict=strict)
        except RefusalError as refusal:
            refused += 1
            for line in refusal.problems():
                assert SENTINEL not in line, (position, line)

    assert refused > len(positions(document)) // 4


@pytest.mark.parametrize(
    ("build", "text", "twin"),
    [
        (
            lambda: RuleError(("x",), "unknown name " + SENTINEL),
            "never text",
            BLANK_AT_X,
        ),
        (
            lambda: RuleError("find.leaves.2", QuestionReason.BLANK),
            "a tuple of field names",
            (
                lambda: RuleError(("find", "leaves", 2), QuestionReason.BLANK),
                "is blank",
            ),
        ),
        (
            lambda: RuleError((("x",),), QuestionReason.BLANK),
            "a tuple of field names",
            BLANK_AT_X,
        ),
        (
            lambda: RuleError((), QuestionReason.BLANK, ONE),
            "one Ordinal each",
            BLANK_HERE,
        ),
        (lambda: RuleError((), Reason), "never text", BLANK_HERE),
        (
            lambda: RuleError((), TierReason.REPEAT, "1", TWO),
            "one Ordinal each",
            REPEAT_HERE,
        ),
        (
            lambda: RuleError((), TierReason.REPEAT, 1.5, TWO),
            "one Ordinal each",
            REPEAT_HERE,
        ),
        (
            lambda: RuleError((), TierReason.REPEAT, True, TWO),
            "one Ordinal each",
            REPEAT_HERE,
        ),
        (
            lambda: RuleError((), TierReason.REPEAT, ONE),
            "one Ordinal each",
            REPEAT_HERE,
        ),
        (
            lambda: RuleError((True,), QuestionReason.BLANK),
            "a tuple of field names",
            (lambda: RuleError((0,), QuestionReason.BLANK), "is blank"),
        ),
        (
            lambda: RuleError((), TierReason.REPEAT, 1, TWO),
            "one Ordinal each",
            REPEAT_HERE,
        ),
        (
            lambda: RuleError((), TierReason.REPEAT, Worded(1), TWO),
            "one Ordinal each",
            REPEAT_HERE,
        ),
        (
            lambda: RuleError((), TierReason.REPEAT, int.__new__(Loud, 1), TWO),
            "one Ordinal each",
            REPEAT_HERE,
        ),
        (
            lambda: RuleError((Said("text"),), QuestionReason.BLANK),
            "a tuple of field names",
            BLANK_AT_TEXT,
        ),
        (
            lambda: RuleError((TierReason.REPEAT,), QuestionReason.BLANK),
            "a tuple of field names",
            BLANK_AT_TEXT,
        ),
        (
            lambda: RuleError((), Reason("PlantedError", {"ONE": SENTINEL}).ONE),
            "never text",
            BLANK_HERE,
        ),
        (lambda: RuleError((), Unlisted.PLANTED), "never text", BLANK_HERE),
    ],
    ids=[
        "a reason typed as text",
        "a place typed as text",
        "a place holding a nested tuple",
        "a count where the reason has no slot",
        "the Reason base in place of a member",
        "one slot filled with text",
        "one slot filled with a float",
        "one slot filled with a bool",
        "one slot of two left empty",
        "a bool as a part of the place",
        "one slot filled with a plain int, a document's number",
        "one slot filled with an int subclass whose own text is planted",
        "one slot filled with an Ordinal subclass whose own text is planted",
        "a str subclass whose own text is planted as a part of the place",
        "a Reason member as a part of the place",
        "a Reason enumeration built at run time, a planted sentence its member",
        "a Reason subclass left unlisted, no listed() statement after it",
    ],
)
def test_a_rule_error_cannot_be_built_from_text_the_guard(
    build: object, text: str, twin: tuple[object, str]
) -> None:
    """The guard on the validators' route: a RuleError takes a tuple of plain parts, a member of a listed Reason enumeration, by identity, and one Ordinal per slot, so each unsafe form is refused at construction.

    Each case leaves every other value legitimate, so it fails on the one it plants, and its twin, the
    same form with that value legitimate too, builds and renders the sentence.
    """

    with pytest.raises(TypeError, match=text):
        build()

    build_twin, sentence = twin
    assert str(build_twin()) == sentence


@pytest.mark.parametrize(
    ("build", "text"),
    [
        (lambda: Ordinal(1), "minted by ordinals"),
        (lambda: Ordinal(1, object()), "minted by ordinals"),
        (lambda: ordinals("ab", 0), "positional argument"),
        (lambda: ordinals("ab", 1), "positional argument"),
        (lambda: ordinals("ab", 7), "positional argument"),
    ],
    ids=[
        "an Ordinal built from a number",
        "an Ordinal built with a key that is not the mint's",
        "ordinals() handed 0 as a start",
        "ordinals() handed 1 as a start",
        "ordinals() handed a number as a start",
    ],
)
def test_an_ordinal_is_minted_by_ordinals_alone_counting_from_one_the_guard(
    build: object, text: str
) -> None:
    """The seal on the slot type: Ordinal(...) raises wherever it is written and ordinals() takes no start, so a document's number reaches a slot neither by a cast nor as a start, 0 and 1 included.

    The one legitimate count, from one, mints Ordinals in order.
    """

    with pytest.raises(TypeError, match=text):
        build()

    assert [(type(position), int(position)) for position, _ in ordinals("ab")] == [
        (Ordinal, 1),
        (Ordinal, 2),
    ]


@pytest.mark.parametrize(
    ("build", "text"),
    [
        (lambda: Reason("Dynamic", {"PLANTED": SENTINEL}), "bound at module level"),
        (
            lambda: Reason(
                "Problem",
                {"DETAIL": SENTINEL},
                module="thirdviewbench.contracts.questions",
            ),
            "bound at module level",
        ),
        (local_reason, "bound at module level"),
        (
            lambda: Reason(
                "TierReason",
                {"REPEAT": SENTINEL},
                module="thirdviewbench.contracts.root",
            ),
            "bound at module level",
        ),
        (lambda: Unlisted, "bound at module level"),
        (lambda: Reason, "a subclass of Reason"),
        (lambda: TierFile, "a subclass of Reason"),
        (lambda: str, "a subclass of Reason"),
    ],
    ids=[
        "a Reason enumeration built at run time in a test module",
        "a Reason enumeration built at run time inside a contracts module",
        "a Reason subclass local to a function inside a contracts module",
        "an impostor built at run time under a declared name",
        "a Reason subclass a test module declares",
        "the Reason base itself",
        "a contract class of the package that is no Reason",
        "a class that is no Reason",
    ],
)
def test_listed_admits_a_contracts_module_level_reason_enumeration_alone_the_guard(
    build: object, text: str
) -> None:
    """The registry's boundary: listed() takes a Reason subclass a module of thirdviewbench.contracts binds at module level under its own name, by identity, and nothing else, so an enumeration built at run time is refused even inside such a module.

    The registry is read through listed_reasons(), a frozenset with no public mutation, and stays as it was.
    """

    before = listed_reasons()

    with pytest.raises(TypeError, match=text):
        listed(build())

    assert listed_reasons() == before
    assert isinstance(before, frozenset)
    assert {QuestionReason, TierReason, UnitReason, RecordReason} <= before


def test_every_reason_enumeration_of_the_contracts_is_listed_the_guard() -> None:
    """The list is opt-in, so a contract's Reason enumeration left unlisted tomorrow would fail first in production, at its first RuleError: every Reason subclass a contracts module binds at module level is in listed_reasons().

    The control is this module's own Unlisted, a subclass the walk sees and the list lacks.
    """

    package = thirdviewbench.contracts
    contracts_modules()

    walked: set[type[Reason]] = set()
    pending = [Reason]
    while pending:
        found = pending.pop().__subclasses__()
        walked.update(found)
        pending.extend(found)
    of_contracts = {
        found
        for found in walked
        if found.__module__.startswith(f"{package.__name__}.")
        and vars(sys.modules[found.__module__]).get(found.__qualname__) is found
    }

    assert Unlisted in walked and Unlisted not in listed_reasons()
    assert {QuestionReason, TierReason, UnitReason, RecordReason} <= of_contracts
    # The survey's six live in a subpackage: the walk reaches them, as it reaches a flat module's.
    assert {found.__name__ for found in of_contracts} >= {
        "CompanionReason",
        "EntryReason",
        "MessageReason",
        "RunReason",
        "TiersReason",
        "TreeReason",
    }
    assert of_contracts <= listed_reasons()


def test_every_listed_reason_enumeration_says_one_sentence_per_member() -> None:
    """A rendered line names its rule by the member's sentence alone, so two members on one sentence read as one rule: over every listed enumeration, the sentences are as many as the members.

    The control is a two-member enumeration built here on one sentence, which the StrEnum folds
    to one member.
    """

    contracts_modules()

    class Folded(Reason):
        ONE = "is the same sentence"
        TWO = "is the same sentence"

    assert len(list(Folded)) == 1
    for reasons in listed_reasons():
        sentences = [member.value for member in reasons]
        assert len(set(sentences)) == len(reasons.__members__), reasons.__name__


def test_a_slot_takes_the_renderers_own_count_and_never_a_number_the_document_gave_the_guard() -> (
    None
):
    """The guard on the slots through a validator: a document's number cast to an Ordinal is refused at construction, before any rendering, and one handed to ordinals() as a start, 0 or 1 from a Literal field, finds no parameter to land in.

    The same validator counting the document's keys through ordinals() renders its positions as before.
    """

    with pytest.raises(TypeError, match="minted by ordinals"):
        validated({"cast": 7491}, Counting)
    with pytest.raises(TypeError, match="positional argument"):
        validated({"table": {"a": "x", "b": "y"}, "start": 0}, Counting)
    with pytest.raises(TypeError, match="positional argument"):
        validated({"table": {"a": "x", "b": "y"}, "start": 1}, Counting)
    with pytest.raises(RefusalError) as refusal:
        validated({"table": {SENTINEL: "x", SECOND: "y"}}, Counting)

    assert refusal.value.problems() == [f"table: {REPEATED}"]


def test_a_list_giving_two_entries_twice_is_refused_for_both_pairs() -> None:
    """The regression: a list that read [A, A, B, B] was refused for the first pair alone, the second lost until the first was fixed; now every repeat is one problem by its positions, in the list validator's form.

    The committed tier file reads whole.
    """

    with pytest.raises(RefusalError) as refusal:
        validated(checks_doubled(), Profile)

    assert refusal.value.problems() == [
        "check: gives entry 1 again as entry 2",
        "check: gives entry 3 again as entry 4",
    ]
    assert validated(tier("tier.yaml"), TierFile).seed == 7


def test_a_model_less_call_does_not_exist_the_guard() -> None:
    """The guard on the renderer's route: problem(), first_problem(), every_problem(), refusal() and stored_detail() take no bare ValidationError without its document and contract.

    So no caller can print pydantic's own location or words; each refuses the form by type.
    """

    with pytest.raises(ValidationError) as bare:
        Words.model_validate({"name": [SENTINEL]})

    document = {"name": [SENTINEL]}
    details = bare.value.errors()[0]
    with pytest.raises(TypeError):
        first_problem(bare.value)
    with pytest.raises(TypeError):
        first_problem(bare.value, document)
    with pytest.raises(TypeError):
        problem(details)
    with pytest.raises(TypeError):
        problem(details, document)
    with pytest.raises(TypeError):
        every_problem(bare.value)
    with pytest.raises(TypeError):
        every_problem(bare.value, document)
    with pytest.raises(TypeError, match="validate through validated"):
        refusal(bare.value)
    with pytest.raises(TypeError, match="validate through validated"):
        stored_detail(bare.value)
    assert every_problem(bare.value, document, Words) == [
        "name: Input should be a valid string"
    ]


def test_a_stored_detail_of_an_unlisted_type_prints_the_fixed_phrase_the_guard() -> (
    None
):
    """The guard on the stored path: a custom error under a type name of the validator's own spelling prints the UNLISTED phrase through stored_detail() as through the sentence route, never the name, which may carry stored text."""

    with pytest.raises(RefusalError) as refusal:
        validated({"text": "t"}, Spelled)

    assert stored_detail(refusal.value) == UNLISTED
    assert str(refusal.value) == UNLISTED
    assert "could_this" not in stored_detail(refusal.value)


@pytest.mark.parametrize(
    ("model", "document", "detail"),
    [
        (Table, {SENTINEL: "x"}, "key 1 of 1: int_parsing"),
        (Words, {"name": [SENTINEL]}, "name: string_type"),
        (Rooted, {"kind": "by_count", "count": SENTINEL}, "by_count: int_parsing"),
        (Words, {"name": "n", SENTINEL: 1}, "extra_forbidden"),
        (
            Keyed,
            {"entries": {SENTINEL: {"lines": [], SECOND: 1}}},
            "entries: extra_forbidden",
        ),
    ],
    ids=[
        "a RootModel over a mapping, whose first part is the document's own key",
        "a declared field",
        "a union label at the root",
        "a stray key of the model itself, which the location names and the detail does not",
        "a stray key under a keyed entry, named by its parent's first part",
    ],
)
def test_a_stored_details_first_part_follows_the_located_rule_the_guard(
    model: type[BaseModel], document: dict[str, object], detail: str
) -> None:
    """The guard on the stored path's place: the location's first part goes through located()'s rule, so a declared field or a union label prints and a key the file wrote prints by place.

    A RootModel over a mapping once printed the document's own key verbatim there.
    """

    with pytest.raises(RefusalError) as refusal:
        validated(document, model)

    assert stored_detail(refusal.value) == detail
    assert SENTINEL not in detail


@pytest.mark.parametrize(
    ("build", "text"),
    [
        (lambda: StrictLoaderError("free text", None), "never text"),
        (
            lambda: StrictLoaderError(LoaderReason.UNBUILDABLE, None, SENTINEL),
            "LOADER_WORDS",
        ),
        (
            lambda: StrictLoaderError(LoaderReason.KEY_AGAIN, None, "!!int"),
            "LOADER_WORDS",
        ),
        (lambda: StrictLoaderError(LoaderReason.UNBUILDABLE, None), "LOADER_WORDS"),
    ],
    ids=[
        "a problem typed as text",
        "a slot word outside the loader's words",
        "a word where the reason has no slot",
        "a slot left empty",
    ],
)
def test_a_loader_refusal_cannot_be_built_from_text_the_guard(
    build: object, text: str
) -> None:
    """The guard on the loader's route: a StrictLoaderError takes a LoaderReason and, for a slot, a word of LOADER_WORDS, the safe schema's tags and Python's exception names, so a problem a caller composed is refused at construction."""

    with pytest.raises(TypeError, match=text):
        build()

    assert (
        StrictLoaderError(LoaderReason.UNBUILDABLE, None, "!!int").problem
        == "a !!int value could not be built from its text"
    )


class Frozen(BaseModel):
    """A frozenset field with a bound, for the container's word."""

    items: Annotated[frozenset[str], Field(min_length=1)]


def test_a_frozenset_bound_names_its_container_as_pydantic_does() -> None:
    """A bound on a frozenset says Frozenset, as pydantic's own sentence does, not Set."""

    with pytest.raises(RefusalError) as refusal:
        validated({"items": []}, Frozen)

    assert refusal.value.problems() == [
        "items: Frozenset should have at least 1 item after validation, not 0"
    ]


@pytest.mark.parametrize(
    ("model", "document", "lines"),
    [
        (Spoof, {"text": "t", "custom": True}, ["Input should be a valid string"]),
        (Spoof, {"text": "t", "known": True}, ["literal_error"]),
        (KnownSpoof, {"one_of": "a"}, ["one_of: Input should be 'a' or 'b'"]),
    ],
    ids=[
        "a custom error under an allowed type with a planted template and context",
        "a known error with planted expected values where no annotation says them",
        "a known error with planted expected values at a field, read from its annotation",
    ],
)
def test_a_spoofed_pydantic_type_prints_the_tables_words_the_guard(
    model: type[BaseModel], document: dict[str, object], lines: list[str]
) -> None:
    """The guard on the message route: a validator that raises pydantic's own types with planted words gets the renderer's sentence for the type, its expected values from the contract's annotation at the location and never from the message or the context.

    Where no annotation says the values, the type alone prints; the sentinel cannot pass that way.
    """

    with pytest.raises(RefusalError) as refusal:
        validated(document, model)

    assert refusal.value.problems() == lines
    assert all(SENTINEL not in line for line in lines)


@pytest.mark.parametrize(
    ("document", "lines"),
    [
        (
            {**SHAPES, "either": {"kind": "by_count", "count": SENTINEL}},
            [
                "either.by_count.count: Input should be a valid integer, unable to parse string as an integer"
            ],
        ),
        (
            {**SHAPES, "pair": [{"kind": "by_name", "name": "x"}, {SENTINEL: "no"}]},
            [
                "pair.1 key 1 of 1: Input should be a valid integer, unable to parse string as an integer"
            ],
        ),
        (
            {**SHAPES, "tagged": {"kind": "by_count", "count": SENTINEL}},
            [
                "tagged.count.count: Input should be a valid integer, unable to parse string as an integer"
            ],
        ),
        (
            {**SHAPES, "loose": {"kind": "by_name", "name": 5}},
            [
                "loose.ByName.name: Input should be a valid string",
                "loose.str: Input should be a valid string",
            ],
        ),
        (
            {**SHAPES, "clash": {"kind": "beta", "alpha": SENTINEL}},
            [
                "clash.beta.alpha: Input should be a valid integer, unable to parse string as an integer"
            ],
        ),
        (
            {**SHAPES, "clash": {"kind": SENTINEL, "alpha": 1}},
            ["clash: union_tag_invalid under kind"],
        ),
        (
            {**SHAPES, "clash": {"alpha": 1}},
            ["clash: union_tag_not_found under kind"],
        ),
        (
            {**SHAPES, "numbered": {"kind": 3, "v": SENTINEL}},
            [
                "numbered.3.v: Input should be a valid integer, unable to parse string as an integer"
            ],
        ),
        (
            {**SHAPES, "generic": {SENTINEL: "no"}},
            [
                "generic.dict key 1 of 1: Input should be a valid integer, unable to parse string as an integer",
                "generic.list: Input should be a valid list",
            ],
        ),
        (
            {**SHAPES, "object_form": {"kind": "by_count", "count": SENTINEL}},
            [
                "object_form.by_count.count: Input should be a valid integer, unable to parse string as an integer"
            ],
        ),
    ],
    ids=[
        "a discriminated union narrowed to the member the tag selects",
        "a fixed tuple's second element, a keyed mapping",
        "Tag-labelled members under a callable discriminator",
        "a model beside a plain string, each member by its own label",
        "a tag that equals a field name on the other member",
        "a tag no member takes, named by the discriminator alone",
        "no tag at all, named by the discriminator alone",
        "an integer tag",
        "a parameterized member, labelled as pydantic writes it",
        "the object form of the discriminator on a model field",
    ],
)
def test_a_union_or_tuple_location_prints_the_contracts_own_labels_and_a_key_by_place(
    document: dict[str, object], lines: list[str]
) -> None:
    """A union's tag in a location is matched against the contract's own labels for that union.

    A discriminator's literal, an integer among them, a Tag or the label pydantic writes for a
    member narrows the walk to that member, printed by its class name or type word.

    A fixed tuple's element is typed by its index.

    A key under either prints by place, and a tag no member takes names the discriminator and never
    the tag.
    """

    with pytest.raises(RefusalError) as refusal:
        validated(document, Shapes)

    assert refusal.value.problems() == lines
    assert all(SENTINEL not in line for line in lines)


def test_a_root_model_over_an_object_form_discriminator_narrows_to_the_member() -> None:
    """A RootModel whose root is a union under the object form of the discriminator, which pydantic keeps in the field's metadata and not in its discriminator slot, still narrows to the member the tag selects."""

    with pytest.raises(RefusalError) as refusal:
        validated({"kind": "by_count", "count": SENTINEL}, Rooted)

    assert refusal.value.problems() == [
        "by_count.count: Input should be a valid integer, unable to parse string as an integer"
    ]


def test_literal_values_are_written_as_pydantic_writes_a_tag() -> None:
    """An Enum member of a Literal is written by its value, as pydantic puts it in a location, and a plain value as itself, read from the literal's schema."""

    assert expected_of({"type": "literal", "expected": [KindEnum.ONE, 2, "x"]}) == (
        "'one', 2 or 'x'"
    )


@pytest.mark.parametrize(
    ("kind", "document", "strict"),
    [
        ("missing", {}, None),
        ("extra_forbidden", {"name": "n", SENTINEL: 1}, None),
        ("none_required", {"name": "n", "nothing": SENTINEL}, None),
        ("string_type", {"name": "n", "text": [SENTINEL]}, None),
        ("string_unicode", {"name": "n", "text": b"\xff"}, None),
        ("int_type", {"name": "n", "whole": SENTINEL}, True),
        ("int_parsing", {"name": "n", "whole": SENTINEL}, None),
        ("int_from_float", {"name": "n", "whole": 1.5}, None),
        ("float_type", {"name": "n", "real": SENTINEL}, True),
        ("float_parsing", {"name": "n", "real": SENTINEL}, None),
        ("bool_type", {"name": "n", "flag": SENTINEL}, True),
        ("bool_parsing", {"name": "n", "flag": SENTINEL}, None),
        ("list_type", {"name": "n", "items": SENTINEL}, None),
        ("tuple_type", {"name": "n", "pair": SENTINEL}, None),
        ("set_type", {"name": "n", "bag": SENTINEL}, None),
        ("dict_type", {"name": "n", "table": SENTINEL}, None),
        ("model_type", {"name": "n", "inner": SENTINEL}, None),
        ("model_attributes_type", {"name": "n", "who": SENTINEL}, None),
        ("string_too_short", {"name": "n", "short": "a"}, None),
        ("string_too_long", {"name": "n", "long": SENTINEL}, None),
        ("too_short", {"name": "n", "few": [SENTINEL]}, None),
        ("too_long", {"name": "n", "many": [SENTINEL, SECOND]}, None),
        ("greater_than", {"name": "n", "above": 0}, None),
        ("greater_than_equal", {"name": "n", "at_least": -1}, None),
        ("less_than", {"name": "n", "below": 10}, None),
        ("less_than_equal", {"name": "n", "at_most": 11}, None),
        ("multiple_of", {"name": "n", "even": 3}, None),
        ("finite_number", {"name": "n", "finite": float("inf")}, None),
        ("string_pattern_mismatch", {"name": "n", "patterned": SENTINEL}, None),
        ("literal_error", {"name": "n", "one_of": SENTINEL}, None),
        ("enum", {"name": "n", "color": SENTINEL}, None),
        ("recursion_depth_exceeded", {"name": "n", "deep": DEEP}, None),
    ],
)
def test_each_listed_message_type_prints_the_tables_sentence_and_names_no_input(
    kind: str, document: dict[str, object], strict: bool | None
) -> None:
    """Each message type the table lists prints the renderer's own sentence for it, which reads as pydantic's, with the sentinel as the offending input nowhere in the line: the table's claim, read for every entry."""

    with pytest.raises(RefusalError) as refusal:
        validated(document, Words, strict=strict)

    first = refusal.value.error.errors()[0]
    assert first["type"] == kind
    assert str(refusal.value).endswith(first["msg"])
    assert SENTINEL not in str(refusal.value)


def test_the_listed_message_types_are_exactly_the_pinned_ones() -> None:
    """The table in the module and the pin above move together: a type added to one without the other is a claim no test reads."""

    marks = [
        mark
        for mark in test_each_listed_message_type_prints_the_tables_sentence_and_names_no_input.pytestmark
        if mark.name == "parametrize"
    ]
    pinned = {case[0] for case in marks[0].args[1]}

    assert set(WORDS) == pinned


def test_a_validators_own_words_print_only_as_a_rule_error() -> None:
    """A bare ValueError from a validator prints by its type alone, whatever it says, and a RuleError prints its reason at its place: the one door a validator's words have."""

    with pytest.raises(RefusalError) as bare:
        validated({"text": SENTINEL}, Bare)
    with pytest.raises(RefusalError) as ruled:
        validated({"text": SENTINEL}, Ruled)

    assert bare.value.problems() == ["value_error"]
    assert ruled.value.problems() == ["text: is blank"]


@pytest.mark.parametrize(
    ("error", "document", "model", "line"),
    [
        (
            {
                "type": "int_parsing",
                "loc": ("either", SENTINEL, "count"),
                "msg": SENTINEL,
                "input": "x",
            },
            SHAPES,
            Shapes,
            "either: an unexpected key, an unexpected key: Input should be a valid integer, unable to parse string as an integer",
        ),
        (
            {
                "type": "string_type",
                "loc": ("loose", SENTINEL),
                "msg": SENTINEL,
                "input": 1,
            },
            SHAPES,
            Shapes,
            "loose: an unexpected key: Input should be a valid string",
        ),
        (
            {
                "type": "uuid_parsing",
                "loc": ("text",),
                "msg": SENTINEL,
                "input": SENTINEL,
                "ctx": {"error": SENTINEL},
            },
            {"text": "t"},
            Words,
            "text: an error of a kind the renderer does not list",
        ),
        (
            {
                "type": "extra_forbidden",
                "loc": (SENTINEL,),
                "msg": SENTINEL,
                "input": 1,
            },
            None,
            Words,
            "a key: Extra inputs are not permitted",
        ),
        (
            {
                "type": "string_too_short",
                "loc": ("short",),
                "msg": SENTINEL,
                "input": "a",
                "ctx": {"min_length": SENTINEL},
            },
            {"short": "a"},
            Words,
            "short: string_too_short",
        ),
        (
            {
                "type": "string_pattern_mismatch",
                "loc": ("tags", "abc", "[key]"),
                "msg": SENTINEL,
                "input": SENTINEL,
                "ctx": {"pattern": SENTINEL},
            },
            {"entries": {}, "tags": {"abc": 1}},
            Keyed,
            "tags key 1 of 1, [key]: String should match pattern '^[a-z]+$'",
        ),
    ],
    ids=[
        "an unknown union tag in a location",
        "a part that is no index under a scalar kind",
        "a pydantic type outside the table",
        "a stray key with no document at hand",
        "a numeric slot the context fills with text",
        "a marker after a key whose input is not the key, read by structure as the marker",
    ],
)
def test_the_renderers_fallbacks_print_by_place_or_by_type_alone(
    error: dict[str, object], document: object, model: type[BaseModel], line: str
) -> None:
    """The branches no contract reaches today, fed pydantic's error shape by hand: an unknown union tag, a part under a scalar kind, a type outside the table, a stray key with no document, a text-filled slot, a marker after a key with another input.

    The structure alone reads that last one as the marker, since the values place no key spelled
    so.

    Each prints by place or by type alone, the sentinel nowhere.
    """

    rendered = problem(error, document, model)

    assert rendered == line
    assert SENTINEL not in rendered


@pytest.mark.parametrize(
    ("least", "line"),
    [(Worded(3), "string_too_short"), (3, "String should have at least 3 characters")],
    ids=["an int subclass whose own text is planted", "a plain int, its twin"],
)
def test_a_numeric_slot_takes_a_number_by_its_exact_type_so_a_planted_int_subclass_prints_the_kind_alone(
    least: int, line: str
) -> None:
    """is_number reads the type itself, where an isinstance check would take an int subclass: one whose own text is a planted sentence fills no slot, so the line is the kind alone, as a text-filled slot prints; the plain-int twin prints the sentence."""

    with pytest.raises(RefusalError) as refusal:
        validated({"least": least}, Sized)

    assert refusal.value.problems() == [line]
    assert SENTINEL not in str(refusal.value)


@pytest.mark.parametrize(
    ("document", "lines"),
    [
        (
            {"entries": {SENTINEL: {"lines": "x"}}},
            ["entries key 1 of 1, lines: Input should be a valid list"],
        ),
        (
            {"entries": {SENTINEL: 3}},
            [
                "entries key 1 of 1: Input should be a valid dictionary or instance of Entry"
            ],
        ),
        (
            {"entries": {"fine": {"lines": []}, SENTINEL: {"lines": [], SECOND: 1}}},
            ["entries key 2 of 2: key 2 of 2: Extra inputs are not permitted"],
        ),
        (
            {"entries": {}, "tags": {SENTINEL: 1}},
            ["tags key 1 of 1, [key]: String should match pattern '^[a-z]+$'"],
        ),
        (
            {"entries": {}, "tags": {"[key]": 1}},
            ["tags key 1 of 1, [key]: String should match pattern '^[a-z]+$'"],
        ),
        (
            {"entries": {SENTINEL: {"lines": [1, "a", 2]}}},
            [
                "entries key 1 of 1, lines.0: Input should be a valid string",
                "entries key 1 of 1, lines.2: Input should be a valid string",
            ],
        ),
        (
            {"entries": {}, SENTINEL: 1},
            ["key 2 of 2: Extra inputs are not permitted"],
        ),
        (
            {"entries": {}, "[key]": 1},
            ["key 2 of 2: Extra inputs are not permitted"],
        ),
        (
            {"entries": {"[key]": {"lines": [], SECOND: 1}}},
            ["entries key 1 of 1: key 2 of 2: Extra inputs are not permitted"],
        ),
        (
            {"entries": {}, "tags": {"[key]": 1}, SENTINEL: 2},
            [
                "tags key 1 of 1, [key]: String should match pattern '^[a-z]+$'",
                "key 3 of 3: Extra inputs are not permitted",
            ],
        ),
    ],
    ids=[
        "a value of the wrong kind under a key",
        "a key whose value is no model",
        "a stray key under a keyed entry",
        "a key the pattern refuses",
        "a key spelled like the marker, which the pattern refuses too",
        "two items of the wrong kind under a key",
        "a stray key of the model itself",
        "a stray key spelled like the marker",
        "a stray key under a key spelled like the marker",
        "the marker ending the location, a stray key of the model beside it",
    ],
)
def test_a_contract_defined_here_names_a_key_the_file_wrote_by_its_place_in_every_error(
    document: dict[str, object], lines: list[str]
) -> None:
    """A dict-keyed field needs no registration to be rendered by place: a model this test alone defines, validated through the shared path, has every error under a key the document wrote said by the key's place among its mapping's keys.

    A stray key under such a key is said by its own place, a refused key by its place with pydantic's
    marker, and a key spelled like the marker by its place like any other, a stray key beside either
    by its own.
    """

    with pytest.raises(RefusalError) as refusal:
        validated(document, Keyed)

    assert refusal.value.problems() == lines
    assert str(refusal.value) == lines[0]
    assert all(SENTINEL not in line and SECOND not in line for line in lines)


class Nested(BaseModel):
    """A mapping keyed by a patterned string whose values are mappings again, for the marker under an outer key."""

    outer: dict[Annotated[str, Field(pattern="^[a-z]+$")], dict[str, int]]


@pytest.mark.parametrize(
    ("document", "lines"),
    [
        (
            {"outer": {"BAD": {"[key]": "x"}}},
            [
                "outer key 1 of 1, [key]: String should match pattern '^[a-z]+$'",
                "outer key 1 of 1, key 1 of 1: Input should be a valid integer, unable to parse string as an integer",
            ],
        ),
        (
            {"outer": {"ok": {"[key]": "x"}}},
            [
                "outer key 1 of 1, key 1 of 1: Input should be a valid integer, unable to parse string as an integer"
            ],
        ),
        (
            {"outer": {"ok": {"[key]": "ok"}}},
            [
                "outer key 1 of 1, [key]: Input should be a valid integer, unable to parse string as an integer"
            ],
        ),
    ],
    ids=[
        "a refused outer key and the literal key under it, two errors at one location",
        "the literal key alone, under an outer key the pattern takes",
        "the literal key whose value equals its outer key, read as the marker, a fixed word",
    ],
)
def test_the_marker_after_a_key_is_told_from_a_literal_key_by_the_input(
    document: dict[str, object], lines: list[str]
) -> None:
    """The marker edge where the structure places both readings: [key] after a key under a mapping of mappings is pydantic's marker or a key the file spelled so, and the error's input tells them apart.

    The marker's input is the key itself, the key's own refusal; the spelled key's is the value
    under it, which fails at once.

    A refused outer key and a literal key under it give two errors at one location, told apart so.
    """

    with pytest.raises(RefusalError) as refusal:
        validated(document, Nested)

    assert refusal.value.problems() == lines


def test_a_clean_document_under_the_contract_defined_here_reads_whole() -> None:
    """The control: the same contract reads a well-formed document into the model, keys and all."""

    read = validated(
        {"entries": {SENTINEL: {"lines": ["a"]}}, "tags": {"ok": 1}}, Keyed
    )

    assert read == Keyed(entries={SENTINEL: Entry(lines=["a"])}, tags={"ok": 1})


def attributes_of(error: BaseException) -> dict[str, object]:
    """An exception's attributes in a form two can be compared in: a report by its title and its errors' kinds and places, a model by its name, anything else as it is."""

    read: dict[str, object] = {}
    for name, value in vars(error).items():
        if isinstance(value, ValidationError):
            read[name] = (
                value.title,
                [(found["type"], found["loc"]) for found in value.errors()],
            )
        elif isinstance(value, type):
            read[name] = value.__name__
        else:
            read[name] = value

    return read


@pytest.mark.parametrize(
    "case",
    [
        "a contract refusal",
        "a row shape refusal re-said under a position",
        "a merged keys refusal",
        "a rule's error with its counts",
    ],
)
def test_every_house_refusal_crosses_a_pickle_whole(case: str) -> None:
    """A refusal raised in a worker reaches the parent through a pickle.

    Each house class comes back of its class with its line and its attributes, the place among
    them, rebuilt from the attributes and never by __init__, whose arguments the parent does not
    hold. A contract refusal comes back with its line, its place, its model and its problems and
    kinds rendered; the document and pydantic's report, which hold the input, stay behind, and
    the restored refusal says so when asked to re-say the report. A rule's error comes back with
    its sentence, reason and counts and no place, since a part of a place may be a document's key.

    A contract refusal once came back as a TypeError for its constructor's missing arguments, then
    with its document and report whole, and a merged keys refusal with its whole sentence joined by
    dots as its place.
    """

    one, two = (count for count, _ in ordinals(["a", "b"]))
    with pytest.raises(RefusalError) as refusal:
        Message(role="tool", text="w", kind="human", provenance="recorded")
    error: BaseException = {
        "a contract refusal": refusal.value,
        "a row shape refusal re-said under a position": RowShapeError(
            "example: row 1: malformed JSON", "row 1"
        ).under("group 0 row 1", "example"),
        "a merged keys refusal": MergedKeysError(
            ("messages", 1, "tool_calls", 0, "arguments")
        ),
        "a rule's error with its counts": RuleError(
            ("table",), TierReason.REPEAT, one, two
        ),
    }[case]

    back = pickle.loads(pickle.dumps(error))

    assert type(back) is type(error)
    assert (back.args, str(back)) == (error.args, str(error))
    expected = attributes_of(error)
    if isinstance(error, RefusalError):
        expected.update(
            error=None,
            document=None,
            said=error.problems(),
            stated=error.kinds(),
        )
    if isinstance(error, RuleError):
        expected["place"] = ()
    assert attributes_of(back) == expected
    if isinstance(error, RefusalError):
        assert back.kinds() == [("value_error", MessageReason.KIND_AGAINST_ROLE)]
        assert back.place == error.place == "kind"
        assert back.problems() == error.problems()
        with pytest.raises(TypeError, match="no report"):
            back.over({})


# A path and a sentence planted in a caught library exception: no line, cause or context of a refusal raised through refuse() carries either.
PLANTED_PATH = "/example/planted/secret-folder/records.jsonl"
PLANTED_SENTENCE = "the planted sentence a library composed over the input"


class PlantedError(HouseRefusal, ValueError):
    """A house refusal of the test's own, raised from a caught exception below."""


def planted_cause() -> ValueError:
    """A library's exception as a reader catches one: its text holds the planted path and sentence."""

    return ValueError(f"{PLANTED_SENTENCE}: {PLANTED_PATH}")


def chain_of(error: BaseException) -> list[BaseException]:
    """The exception, then each cause or context behind it, as a walker of the chain reads it."""

    found = []
    behind: BaseException | None = error
    while behind is not None:
        found.append(behind)
        behind = behind.__cause__ or behind.__context__

    return found


def test_refuse_raises_the_refusal_with_no_cause_and_no_context() -> None:
    """A refusal raised through refuse() inside an except carries no cause, no context and suppresses none: a walker of the chain, a crash reporter or a test plugin finds the refusal alone, and the planted path and sentence stand in no rendered traceback.

    A refusal handed in with a cause and a context already set is cleared the same, so the
    guarantee is the helper's and not the caller's.
    """

    hostile = PlantedError("place: ValueError")
    hostile.__cause__ = planted_cause()
    hostile.__context__ = planted_cause()
    for given in (PlantedError("place: ValueError"), hostile):
        with pytest.raises(PlantedError) as caught:
            try:
                raise planted_cause()
            except ValueError:
                refuse(given)

        assert caught.value is given
        assert (
            caught.value.__cause__,
            caught.value.__context__,
            caught.value.__suppress_context__,
        ) == (None, None, True)
        assert chain_of(caught.value) == [caught.value]
        rendered = "".join(traceback.format_exception(caught.value))
        assert PLANTED_PATH not in rendered and PLANTED_SENTENCE not in rendered


def test_refuse_two_handlers_deep_leaves_neither_handled_exception_behind() -> None:
    """A refusal raised through refuse() inside an except inside another except carries neither handled exception: the interpreter would set the inner one as the context, and the helper takes it off."""

    with pytest.raises(PlantedError) as caught:
        try:
            raise KeyError(PLANTED_PATH)
        except KeyError:
            try:
                raise planted_cause()
            except ValueError:
                refuse(PlantedError("place: ValueError"))

    assert chain_of(caught.value) == [caught.value]
    assert caught.value.__context__ is None


@pytest.mark.parametrize(
    "bypass",
    ["from None", "from error"],
    ids=["from None keeps the context", "from error keeps the cause"],
)
def test_a_raise_beside_the_helper_keeps_the_caught_exception_the_control(
    bypass: str,
) -> None:
    """The positive control: the same refusal raised beside the helper keeps the planted exception.

    Raised with `from None` it keeps it in its context, raised `from error` in its cause, so the
    pins above would fail without the helper, and a chain walker reaches the planted path either
    way.
    """

    with pytest.raises(PlantedError) as caught:
        try:
            raise planted_cause()
        except ValueError as error:
            if bypass == "from None":
                raise PlantedError("place: ValueError") from None

            raise PlantedError("place: ValueError") from error

    behind = chain_of(caught.value)
    assert len(behind) == 2 and PLANTED_PATH in str(behind[1])
    if bypass == "from None":
        assert caught.value.__context__ is behind[1] and caught.value.__cause__ is None
    else:
        assert caught.value.__cause__ is behind[1]
        assert PLANTED_PATH in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    ("text", "tag"),
    [
        ('seed: !!int ""', "!!int"),
        ('seed: !!float ""', "!!float"),
        ("seed: !!timestamp bad", "!!timestamp"),
        ("seed: !!bool maybe", "!!bool"),
        ("seed: !!timestamp 2001-13-01", "!!timestamp"),
    ],
    ids=[
        "an empty int, IndexError",
        "an empty float, IndexError",
        "a timestamp outside its pattern, AttributeError",
        "a bool outside the table, KeyError",
        "a month past twelve, ValueError",
    ],
)
def test_a_scalar_a_constructor_cannot_build_is_refused_by_its_tag_whatever_the_conversion_raised(
    text: str, tag: str
) -> None:
    """The constructor boundary names the conversion classes that reach through the library.

    Each scalar is refused by its tag at the node's mark and none escapes as the conversion's
    own traceback; an empty int once escaped as IndexError and a timestamp outside its pattern
    as AttributeError.
    """

    with pytest.raises(StrictLoaderError) as refused:
        loaded_yaml(text.encode("utf-8"))

    assert refused.value.problem == f"a {tag} value could not be built from its text"
    assert refused.value.problem_mark is not None
    assert (refused.value.problem_mark.line, refused.value.problem_mark.column) == (
        0,
        6,
    )


def test_a_document_nested_past_the_interpreter_s_limit_is_refused_as_the_reader_raising() -> (
    None
):
    """The reader boundary names RecursionError through the one tuple.

    Five thousand brackets never closed are refused as the reader raising it, by the class's
    name, and no traceback of the composer's recursion escapes.
    """

    with pytest.raises(StrictLoaderError) as refused:
        loaded_yaml(b"[" * 5000)

    assert refused.value.problem == "the reader raised RecursionError"

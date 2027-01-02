"""The guarantee's census over the audit, the tune loop, the benchmark runner, the scoring and the pack: every line a command prints or persists about an input is rendered from a position and fixed words.

No stored value, no free-text record field and no path from a record or resolved from an
argument reaches a line.

The scope is every module under data/audit and data/tune but the labeling kit, whose own census
on main binds it, every module under run/, score/ and pack/, and arguments.py. The runner's records keep the session's and the reply's text by design, under --out by
hash: those texts are tainted values here, and the one writer that lands them is the named copier. The census
closes accidental omissions and analysis gaps, not deliberate hiding: it reads the source, not
the run.

The taint. An expression carries a PATH when it is a Path-bound name (a parameter annotated with
Path, a name assigned from or looped over something that carries one), a record field typed Path
or named as a path, a Path part off one, a Path() call, a Path-returning function of the scope,
or a / join. It carries TEXT when it is a str field of a contracts model the audit or the tune
reads from disk, a figure (a sha256, a uuid) and a closed enumeration excepted, or a record
handed whole to a line; a container, a comprehension, an f-string, a str concatenation, a .join,
a .format, a str() or a method over either carries it on, and so does a name assigned from it or
a loop over it, a mapping's keys included. A name whose annotation names a contracts model is
read by that model's own fields; any other record is read by its field names, whatever its root.
The sanitizers: .name, .stem and .suffix off a path that is no folder step, len(), a position, a
fixed word, a figure, a closed-enum member, the renderer's Place, which contracts.refusal alone
makes, the two texts of the route's own the posting seam makes each in one function, an ErrorLine by
scrubbed() and a StopReason by stop_word(), and an argument echoed as given through the flags'
as_given, which carries its arguments alone, whatever its receiver.

The sinks: the arguments of a raise, of print(), say(), an argparse error() and a write to
stderr or stdout; every f-string and every str.format of the scope, wherever it sits, but inside
the functions that assemble the classify request, whose text is the input itself; and, one
level in, the arguments a call hands to a parameter the callee sinks, the where and detail
parameters among them. A dictionary whose keys carry taint taints the names looped over it, so a
reason raised through a loop variable is read at the dictionary.
"""

import ast
import builtins
import collections.abc
import dataclasses
import importlib
import typing
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel
from pydantic.fields import FieldInfo

from thirdviewbench import contracts, pack, score
from thirdviewbench import run as runner
from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.audit import AuditRecord, Chosen, Counts
from thirdviewbench.contracts.pack import (
    ARCHIVE_NAME,
    COLUMN_NAME,
    COMMIT_OID,
    placed_form,
)
from thirdviewbench.contracts.questions import Measured
from thirdviewbench.contracts.refusal import Given, Place
from thirdviewbench.contracts.root import SOURCE_NAME, aware_instant
from thirdviewbench.contracts.run import MEMBER_NAME, RuleName
from thirdviewbench.contracts.sessions import SHA256, lowercase_uuid
from thirdviewbench.contracts.tune.words import ANONYMIZED
from thirdviewbench.data import audit, tune
from thirdviewbench.data.audit.chat import ErrorLine, StopReason
from thirdviewbench.readers.needles import NEEDLE_ID
from thirdviewbench.testing import contracts_modules

# The packages the census reads, module by module, the labeling kit left out: its own census on main binds it.
PACKAGES = (
    Path(tune.__file__).parent,
    Path(audit.__file__).parent,
    Path(runner.__file__).parent,
    Path(score.__file__).parent,
    Path(pack.__file__).parent,
)
LEFT_OUT = ("labeling",)

# The modules left out by their path under the package: none since the sessions pack, the one left out, retired with the blob archive.
LEFT_OUT_PATHS: tuple[str, ...] = ()
SOURCE = Path(tune.__file__).parents[2]

# The modules outside the packages the census reads whole: the flags' home, the code reader beside it, and the provider client's home.
WHOLE_MODULES = (SOURCE / "arguments.py", SOURCE / "code.py", SOURCE / "client.py")

# The functions that assemble the classify request's text, the reply and its window, which the call posts and no line
# carries, the call's own three that spell the questions, the state and an image into the body, the runner's three
# that open a user turn with the rule, spell a call as the record's text and cut a turn at its start, the context's own
# text, and the harness driver's four that lay the rule as the placement's file and spell a call of the harness's request
# as the record's text: their f-strings are no sinks, their raises and prints are.
REQUEST_BUILDERS = {
    "data/audit/run.py": ("marker_of", "span_lines", "window_of"),
    "data/audit/classify.py": ("question_lines", "prompt", "data_url"),
    "data/audit/walk.py": ("requests_file",),
    "run/replay/contexts.py": ("opened_with", "call_line", "recut"),
    "run/replay/harness.py": (
        "skill_text",
        "hook_settings",
        "placement_files",
        "part_texts",
    ),
}

# The contracts modules the audit and the tune read records through: their models' fields are the text and the paths the taint follows, and their text fields' names taint an unknown root's attribute of that name.
RECORD_MODULES = ("audit", "tune", "sessions", "classify", "questions", "calibration")

# The contracts modules the runner, the scoring and the pack read records through: their models are read by type and their
# constructions guarded, but their fields' names join no by-name list, since id, session and endpoint among them would taint
# every unknown root of the audit.
TYPED_MODULES = ("run", "harness", "votes", "score", "pack")

# The patterns of a figure: a str field constrained to one is no text. A trajectory's position and the tier file's hash
# are figures: the plan records the hash and the runner's lines name the tier as given; a session's id is the SHA-256 of its
# messages' identity bytes, SHA256 above; the same spelling names a source folder, which no line of the runner prints. A rule's name, the
# profile files' names, a tier profile's reader/stem or a standalone file's stem, plus-joined in the set's order, each
# a source name's spelling, which the plan line names the rule by, is one too.
TRAJECTORY_ID = rf"^{SOURCE_NAME}$"
RULE_NAME = rf"^{MEMBER_NAME}(\+{MEMBER_NAME})*$"
# A table column's name is a figure too, a record's field name or two dotted, and so is an archive file's name: both spelled by the contract and never by a file.
COLUMN_NAME_FIGURE = rf"^{COLUMN_NAME}$"
ARCHIVE_NAME_FIGURE = rf"^{ARCHIVE_NAME}$"
# A hub commit's id, forty hex digits, and a needle's id, sixty-four, are figures too, opaque ids as a sha256 is. A file's path
# under the store, StorePath, is no figure: it carries a source folder's name, every row's source field, so it is the
# transfer's and the report's and no line's.
COMMIT_OID_FIGURE = rf"^{COMMIT_OID}$"
NEEDLE_ID_FIGURE = rf"^{NEEDLE_ID}$"
FIGURES = (
    SHA256,
    ANONYMIZED,
    TRAJECTORY_ID,
    RULE_NAME,
    COLUMN_NAME_FIGURE,
    ARCHIVE_NAME_FIGURE,
    COMMIT_OID_FIGURE,
    NEEDLE_ID_FIGURE,
)

# The validators of a figure: a str field the contract reads through one is no text either, the uuid in its lowercase text
# form, and a file's place under the store, the pack's spelling for its lines, whose grammar holds no path under a source folder.
FIGURE_RULES = (lowercase_uuid, placed_form)

# The validators of a bounded form: a str field the contract reads through one holds no free text, the stamp. A validator on free text, a profile's line, bounds nothing.
BOUNDED_RULES = (aware_instant,)

# The type of an argument's own text as given, which a line may name: the flags' module declares it, the census honours it, and a grep for it lists every such value.
GIVEN = Given.__name__

# The calls whose result is a path whatever they were given, and those whose result carries what their argument did.
PATH_MAKERS = ("Path", "fspath")

# The return annotations that make a function of the scope a Path maker: a Path itself, or none; a container of paths is read from its returns.
PATH_RETURNS = ("Path", "Path | None", "None | Path")

# The methods that read a file whole: their result is the file's text, free text whatever the file.
READS = ("read_bytes", "read_text", "read")
# The plain calls that return a file's content, by name: the shared regular-file read every library reader takes its bytes through.
CONTENT_READERS = ("regular_bytes",)

# The sink calls that write a file or a stream; in a request builder and in a copier they are no sinks.
WRITES = ("write", "write_text", "write_bytes")
TEXT_MAKERS = ("str", "repr", "format", "word_place")

# The exceptions whose text carries a path, a system's or pydantic's words over the input: every
# builtin exception by the builtins' own hierarchy, pydantic's and json's by name; a name bound
# over one by an except clause is text. The house's own refusal classes, whose messages name a
# place and a kind by contract, and argparse's, raised here with fixed words, are not among them.
TAINTED_BY_NAME = ("ValidationError", "JSONDecodeError")
HOUSE_EXCEPTIONS = (
    "PlacedError",
    "FileRefusalError",
    "RefusalError",
    "RuleError",
    "WorkerShapeError",
    "WorkerError",
    "StaleGeneratedError",
    "JsonLineError",
    "LogChangedError",
    "ArgumentTypeError",
    "CalibrateError",
    "RunError",
    "LogError",
    "ScoreError",
    "HeldBackError",
    "UnreadAnswerError",
    "PackError",
    "PlanRefusalError",
    "UnwritableError",
)

# The helper every refusal raised from a caught exception goes through: the exception in its call is read as a raise's.
HELPER = "refuse"

# The house's renderers of an exception's kind and place, whose result carries nothing of its text.
KIND_RENDERERS = (
    "one_line",
    "why",
    "kind_of",
    "os_words",
    "refusal",
    "collapsed",
    "exit_words",
    "stored_detail",
    "located",
    "first_problem",
    "every_problem",
    "error_kind",
    "named_kind",
)

# pydantic's own validation calls, which raise a report echoing the input: outside the renderer's wrapper each is a finding.
# The two wrappers in the scope render a command-line figure's refusal and a reply's record through the report's kind alone, in fixed words.
VALIDATOR_CALLS = (
    "model_validate",
    "model_validate_json",
    "model_validate_strings",
    "validate_python",
    "validate_json",
    "validate_strings",
)
WRAPPERS = {
    ("data/tune/util.py", "probability_of_text"),
    ("data/audit/classify.py", "answered_record"),
    ("contracts/refusal.py", "model_validate"),
    ("contracts/refusal.py", "model_validate_json"),
    ("contracts/refusal.py", "model_validate_strings"),
}

# The Path attributes and methods whose result is a path or its text.
PATH_PARTS = (
    "resolve",
    "absolute",
    "expanduser",
    "as_posix",
    "as_uri",
    "parent",
    "parents",
    "with_name",
    "with_stem",
    "with_suffix",
    "joinpath",
)

# The attributes that step to a folder, whose name is a folder's: no sanitizer off them.
FOLDER_PARTS = ("parent", "parents")

# The field names that hold a path on whatever their root, where the root's own model is not known.
PATH_NAMES = (
    "path",
    "paths",
    "file",
    "filename",
    "filename2",
    "out",
    "root",
    "rounds_path",
    "lock_path",
    "replay_path",
    "store",
)

# The attributes that take the folder off a path, its basename, stem or suffix: the one sanitizer of a
# Path-bound name under the lax reading; under the strict one nothing sanitizes a path, and a basename
# reaches a line only where the sanction table below allows a label.
SAFE_PARTS = ("name", "stem", "suffix")

# Under the strict reading, the renderer's file_place carries its argument's kind like str() does, and an exception's strerror is text whatever its root.
STRICT_MAKERS = ("file_place",)
ERROR_TEXTS = ("strerror",)

# The iterables that pass an iterable's items on to a loop's target; enumerate counts them first and zip pairs them.
PASS_THROUGH = ("sorted", "reversed", "list", "tuple", "set", "frozenset")

# The methods of a mapping or a sequence whose result is made of its items.
ITEMS_OF = ("items", "values", "keys", "get", "pop")

# The methods that dump a record whole into text; any other method of a record yields what its arguments carry.
DUMPS = ("model_dump_json", "model_dump", "json", "dict")

# The methods of a text that answer with a figure or a truth, never with the text: a call to one carries nothing.
FIGURE_METHODS = (
    "find",
    "rfind",
    "index",
    "rindex",
    "count",
    "startswith",
    "endswith",
    "isdigit",
    "isalpha",
    "isalnum",
    "isspace",
    "isupper",
    "islower",
    "isidentifier",
    "hexdigest",
    "digest",
)

# The names of the typing containers, which an annotation reads through collections.abc as well as the builtins.
MAPPINGS = ("Mapping", "MutableMapping")
SEQUENCES = ("Sequence", "MutableSequence", "Iterable", "Collection", "Set")

# The records whose str fields hold the operator's own argument text as the flags gave it, never a stored value: a model as NAME:model, and the groups a command line opens while it is read.
# Their text is read as nothing, as the build's census reads them; the records they hold are kept.
GIVEN_RECORDS = ("GroupedModel", "Groups", "Endpoint")

# The house exceptions that take the error they wrap as a value, by argument position, and render it by its place and kind, never its text: that argument is no sink.
WRAPPED_ERRORS = {"PlacedError": 1}

# The calls that print or write a line, and placed_at(), whose argument names a place: a sink for every argument.
SINK_CALLS = (
    "print",
    "placed_at",
    "say",
    "error",
    "write",
    "write_text",
    "write_bytes",
    "exit_on_problems",
)

# The methods that widen a mapping or a sequence in place: a statement calling one binds its root name to the wider shape.
MUTATORS = ("update", "setdefault", "append", "extend", "add", "insert")

# The functions that write an input's bytes on whole by design, per module: the cover's publish lands a flagged log's
# copy in the store under its sha256, and the runner's writer lands its records under --out by hash and by position;
# their writes are no sinks, their lines are.
COPIES = {
    "data/audit/cover.py": ("publish",),
    "run/replay/store.py": ("land_bytes",),
}

# The models a worker is asked with, built from the input by design and never persisted: their construction is no sink, as the request builders' lines are none.
REQUESTS = (
    "ClassifyRequest",
    "SessionsRequest",
    "RenderRequest",
    "HarnessRequest",
    "PlacementFile",
    "PredicateQuestion",
    "ChoiceQuestion",
    "Choice",
    "Image",
)

# The runner's records that carry the session's text and the reply's by design, persisted under --out by hash and read
# by the later stages, never by a line: the messages as sent with their calls, the context, the nudge and the generation; their
# construction is no sink, as a request's is none.
STORED_TEXT = (
    "SentSystem",
    "SentUser",
    "SentAssistant",
    "SentTool",
    "SentToolCall",
    "PlainCell",
    "HarnessCell",
    "Context",
    "Nudge",
    "Generation",
)

# The renderer's module, the one that builds a Place, and the name a Place is built by.
PLACE_HOME = "contracts/refusal.py"
PLACE_NAME = Place.__name__

# The posting seam's two texts of the route's own, each by the one function of that module that makes it: what the route said of a refused request, checked for a needle in every form as the maker's last step, and its stop word, one token.
ROUTE_WORDS_HOME = "data/audit/chat.py"
ROUTE_WORDS_MAKERS = {ErrorLine.__name__: "scrubbed", StopReason.__name__: "stop_word"}

# The flags' method that echoes an argument as given: the typed spelling with a name under it, the renderer's Place,
# so a call carries what its arguments carry and nothing of its receiver, whatever the root, a namespace attribute
# named out among them, which the name alone reads as a path.
AS_GIVEN = GivenFolder.as_given.__name__

# A kind: a path, text, or the two probes a callee's parameter is tainted with to learn whether it reaches a line, which behave as a path and as text and outrank both.
# A bounded kind is a record's str field validated at read against a pattern of its own, a name or a version: it reaches no line either, but it may build another record, which free text may not.
type Kind = Literal["path", "text", "bounded", "probe_path", "probe_text"] | None

# The mark a parameter carries beside its sunk kinds when free text handed to it builds a record.
BUILDS = "builds"

# A record whose fields the census reads by type: a contracts model, or a dataclass or NamedTuple of the scope.
type Record = type[BaseModel] | type
PATHLIKE = ("path", "probe_path")
KINDS: tuple[Kind, ...] = ("probe_path", "probe_text", "path", "text", "bounded")

# What a name or an expression is known to hold: a kind, a record of a model, a sequence or a mapping of shapes, or the pair a mapping's items yield.
type Shape = (
    tuple[Literal["clean"]]
    | tuple[Literal["kind"], Kind]
    | tuple[Literal["model"], Record]
    | tuple[Literal["seq"], "Shape"]
    | tuple[Literal["map"], "Shape", "Shape"]
    | tuple[Literal["pair"], "Shape", "Shape"]
    | None
)

PATH: Shape = ("kind", "path")
TEXT: Shape = ("kind", "text")

# A value known clean by its type, an argument's own text, a closed set's member, a figure, a number: it carries nothing, and no name guess overrides it.
CLEAN: Shape = ("clean",)
BOUNDED: Shape = ("kind", "bounded")
PROBE_TEXT: Shape = ("kind", "probe_text")

# One function of the scope as a call sees it: its module, its parameters in order, and the kinds each parameter sinks.
type Signature = tuple[str, list[str], dict[str, set[Kind]]]


def modules() -> list[Path]:
    """Every module the census reads, in path order: the two packages but the labeling kit, and the whole modules outside them."""

    found = [
        path
        for package in PACKAGES
        for path in package.rglob("*.py")
        if not set(LEFT_OUT) & set(path.relative_to(package).parts)
        and str(path.relative_to(SOURCE)) not in LEFT_OUT_PATHS
    ]
    found.extend(WHOLE_MODULES)

    return sorted(found)


def record_models(
    modules: tuple[str, ...] = (*RECORD_MODULES, *TYPED_MODULES),
) -> dict[str, type[BaseModel]]:
    """Every pydantic model the given contracts modules bind, by name: the record modules and the typed ones unless named."""

    found: dict[str, type[BaseModel]] = {}
    for loaded in contracts_modules(modules):
        found.update(
            {
                value.__name__: value
                for value in vars(loaded).values()
                if isinstance(value, type)
                and issubclass(value, BaseModel)
                and value is not BaseModel
                and value.__module__ == loaded.__name__
            }
        )

    return found


def aliases(
    modules: tuple[str, ...] = (*RECORD_MODULES, *TYPED_MODULES),
) -> dict[str, object]:
    """Every module-level name of the given contracts modules that is an annotation: the figures, the versions, the probabilities, the Literals and the unions, which a parameter may be annotated with; the record modules and the typed ones unless named."""

    found: dict[str, object] = {}
    for loaded in contracts_modules(modules):
        found.update(
            {
                key: value
                for key, value in vars(loaded).items()
                if typing.get_origin(value) in (Annotated, Literal, typing.Union)
            }
        )

    return found


def is_record(value: object) -> bool:
    """Whether a value is a class the census reads by its fields: a pydantic model, a dataclass or a NamedTuple."""

    return isinstance(value, type) and (
        (issubclass(value, BaseModel) and value is not BaseModel)
        or dataclasses.is_dataclass(value)
        or hasattr(value, "_fields")
    )


def module_name(path: Path) -> str:
    """The dotted name of a module of the package by its path."""

    parts = path.relative_to(SOURCE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def scope_records() -> dict[str, Record]:
    """Every dataclass and NamedTuple a module of the scope binds, by name, read by their type hints as the contracts' models are by their fields."""

    found: dict[str, Record] = {}
    for path in modules():
        loaded = importlib.import_module(module_name(path))
        found.update(
            {
                value.__name__: value
                for value in vars(loaded).values()
                if is_record(value)
                and not issubclass(value, BaseModel)
                and value.__module__ == loaded.__name__
            }
        )

    return found


MODELS: dict[str, Record] = {**record_models(), **scope_records()}
ALIASES = aliases()


def fields_of(record: Record) -> dict[str, object]:
    """A record's fields by name with their annotations: a model's fields, a dataclass's or a NamedTuple's type hints."""

    if issubclass(record, BaseModel):
        return {
            name: (
                Annotated[(field.annotation, *field.metadata)]
                if field.metadata
                else field.annotation
            )
            for name, field in record.model_fields.items()
        }

    try:
        return typing.get_type_hints(record, include_extras=True)
    except NameError, TypeError:
        return {}


def patterns_in(metadata: tuple[object, ...]) -> set[str]:
    """Every pattern an annotation's metadata constrains it to: a constraint's own, or those inside a Field() given as metadata."""

    found: set[str] = set()
    for meta in metadata:
        pattern = getattr(meta, "pattern", None)
        if isinstance(pattern, str):
            found.add(pattern)
        found.update(patterns_in(tuple(getattr(meta, "metadata", ()))))

    return found


def rules_in(metadata: tuple[object, ...]) -> set[object]:
    """Every validator an annotation's metadata reads the value through: an AfterValidator's own function, or those inside a Field() given as metadata."""

    found: set[object] = set()
    for meta in metadata:
        func = getattr(meta, "func", None)
        if callable(func):
            found.add(func)
        found.update(rules_in(tuple(getattr(meta, "metadata", ()))))

    return found


def figure_pattern(metadata: tuple[object, ...]) -> bool:
    """Whether an annotation's metadata constrains it to a figure's pattern, or reads it through a figure's validator."""

    return bool(patterns_in(metadata) & set(FIGURES)) or bool(
        rules_in(metadata) & set(FIGURE_RULES)
    )


def worse(*kinds: Kind) -> Kind:
    """The stronger of some kinds: a probe over a path over text over a bounded word over none."""

    return next((kind for kind in KINDS if kind in kinds), None)


def kind_of_shape(shape: Shape) -> Kind:
    """The kind a shape carries into a line: its kind, a record or a container of records handed whole is text, a container of a kind that kind."""

    if shape is None or shape == CLEAN:
        return None

    if shape[0] == "kind":
        return shape[1]

    if shape[0] == "model":
        return "text"

    return worse(*(kind_of_shape(part) for part in shape[1:]))


def argument_kind(shape: Shape) -> Kind:
    """The kind a value carries into a call it is handed to whole: as into a line, but a record or a container of records, handed as data, nothing."""

    if shape is None or shape == CLEAN or shape[0] == "model":
        return None

    if shape[0] == "kind":
        return shape[1]

    return worse(*(argument_kind(part) for part in shape[1:]))


def worst(*shapes: Shape) -> Shape:
    """The shape a container of some shapes is read as: the first record or container among them, else the worst kind."""

    for shape in shapes:
        if shape is not None and shape[0] not in ("kind", "clean"):
            return shape

    kind = worse(*(kind_of_shape(shape) for shape in shapes))
    if kind:
        return ("kind", kind)

    return CLEAN if any(shape == CLEAN for shape in shapes) else None


def container_shape(origin: object, arguments: tuple[object, ...]) -> Shape:
    """What a mapping, a pair or a sequence annotation holds, by its arguments: a tuple of two types a pair, a tuple of one type and an ellipsis a sequence."""

    if origin is dict or getattr(origin, "__name__", "") in MAPPINGS:
        if len(arguments) != 2:
            return None

        return ("map", shape_of_type(arguments[0]), shape_of_type(arguments[1]))

    if origin is tuple and len(arguments) == 2 and arguments[1] is not Ellipsis:
        return ("pair", shape_of_type(arguments[0]), shape_of_type(arguments[1]))

    return ("seq", worst(*(a for a in map(shape_of_type, arguments) if a is not None)))


def shape_of_type(kind: object) -> Shape:
    """What a value of an annotation holds: Path a path; str text, a figure or a Literal nothing; a model a record; a list or set of X a sequence of X's shape; a dict of K to V a mapping of their shapes; a union the worst of its members."""

    origin = typing.get_origin(kind)
    arguments = typing.get_args(kind)
    containers = (list, set, tuple, frozenset, dict)
    shape: Shape = None
    if origin is Annotated:
        base, *metadata = arguments
        if figure_pattern(tuple(metadata)):
            shape = CLEAN
        elif base is str and (
            patterns_in(tuple(metadata))
            or rules_in(tuple(metadata)) & set(BOUNDED_RULES)
        ):
            shape = BOUNDED
        else:
            shape = shape_of_type(base)
    elif kind is Given:
        shape = CLEAN
    elif kind is Path or kind is str:
        shape = PATH if kind is Path else TEXT
    elif isinstance(kind, type) and issubclass(kind, BaseException):
        shape = TEXT
    elif is_record(kind):
        shape = ("model", kind)
    elif origin is Literal or isinstance(kind, type):
        shape = CLEAN
    elif not arguments:
        shape = None
    elif origin in containers or getattr(origin, "__name__", "") in (
        *MAPPINGS,
        *SEQUENCES,
    ):
        shape = container_shape(origin, arguments)
    elif "Union" in str(origin) or "UnionType" in str(type(kind)):
        shape = worst(*(shape_of_type(argument) for argument in arguments))

    return shape


def item_of(shape: Shape) -> Shape:
    """What iterating a shape yields: a sequence's item, a mapping's key, a kind itself."""

    if shape is None or shape[0] == "model":
        return None

    if shape[0] in ("seq", "map"):
        return shape[1]

    return shape


def field_shape(record: Record, attr: str) -> Shape | Literal["unknown"]:
    """What a record's field holds, by its own annotation, a str field named as a path a path, a given record's text nothing; "unknown" for a name that is no field."""

    fields = fields_of(record)
    if attr not in fields:
        return "unknown"

    shape = shape_of_type(fields[attr])
    if record.__name__ in GIVEN_RECORDS:
        return without_text(shape)

    if attr in PATH_NAMES and shape == TEXT:
        return PATH

    return shape


def holds_text(shape: Shape) -> bool:
    """Whether a field's values are text themselves: a str, a sequence of str, a mapping to str; a record is not, nor a mapping whose keys alone are str, since its keys name its entries."""

    if shape is None or shape == CLEAN or shape[0] == "model":
        return False

    if shape[0] == "kind":
        return shape[1] in ("text", "bounded")

    return holds_text(shape[-1])


def text_field_names() -> set[str]:
    """The names of the contracts' text fields, the taint of an attribute whose root the census does not know: a str field, a container of str, a mapping to str."""

    names = {
        name
        for model in record_models(RECORD_MODULES).values()
        for name, annotation in fields_of(model).items()
        if holds_text(shape_of_type(annotation))
    }

    return names - set(PATH_NAMES)


TEXT_ATTRS = text_field_names()

# The names an annotation may use when the census reads it: the models, the aliases, Path and the typing names.
NAMESPACE: dict[str, object] = {
    **MODELS,
    **ALIASES,
    "Path": Path,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "Sequence": collections.abc.Sequence,
    "Mapping": collections.abc.Mapping,
    "Iterable": collections.abc.Iterable,
    "Collection": collections.abc.Collection,
    "Literal": Literal,
    PLACE_NAME: Place,
    GIVEN: Given,
    ErrorLine.__name__: ErrorLine,
    StopReason.__name__: StopReason,
}


class Unknown:
    """A name an annotation uses that the census does not know: any subscript, attribute or union of it is itself."""

    def __getitem__(self, item: object) -> Unknown:
        return self

    def __getattr__(self, item: str) -> Unknown:
        return self

    def __or__(self, other: object) -> Unknown:
        return self

    def __ror__(self, other: object) -> Unknown:
        return self


class Names(dict[str, object]):
    """The annotation namespace with every unknown name an Unknown."""

    def __missing__(self, key: str) -> object:
        return Unknown()


def without_text(shape: Shape) -> Shape:
    """A shape less its text: a str annotation says nothing about where a value came from, so a parameter or a local annotated str, or a container of str, starts unknown.

    A path, a record, a bounded word and a clean value stay, each a claim its type makes.
    """

    if shape is None or shape == TEXT:
        return None

    if shape in (CLEAN, BOUNDED):
        return shape

    if shape[0] in ("seq", "map", "pair"):
        parts = [without_text(part) for part in shape[1:]]
        return (shape[0], *parts) if any(parts) else None

    return shape


def evaluated(text: str, aliases: dict[str, object]) -> object | None:
    """An annotation's text evaluated through the record modules' names and the module's `aliases`, a name outside them standing unknown: the type, or None where the text does not evaluate or stands on an unknown name."""

    try:
        kind = eval(text, {"__builtins__": {}}, Names({**NAMESPACE, **aliases}))
    except Exception:  # noqa: BLE001
        return None

    return None if isinstance(kind, Unknown) else kind


def shape_of_annotation(
    annotation: ast.expr | None, aliases: dict[str, object] | None = None
) -> Shape:
    """What a parameter or a variable annotated so holds, read through the record modules' own types and the module's `aliases`, its text dropped: a path where the annotation names Path among things the census does not know, nothing for the rest."""

    if annotation is None:
        return None

    text = ast.unparse(annotation)
    if text == PLACE_NAME:
        return None

    kind = evaluated(text, aliases or {})
    if kind is None:
        return PATH if "Path" in text else None

    return without_text(shape_of_type(kind))


def inner_parts(node: ast.AST) -> list[ast.expr]:
    """The expressions a container expression is made of: an f-string's interpolations, a literal's items, a dictionary literal's keys, a conditional's branches, a boolean's operands, a comprehension's made parts; none for a leaf."""

    parts: list[ast.expr] = []
    if isinstance(node, ast.JoinedStr):
        parts = [
            part.value for part in node.values if isinstance(part, ast.FormattedValue)
        ]
    elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        parts = list(node.elts)
    elif isinstance(node, ast.BoolOp):
        parts = list(node.values)
    elif isinstance(node, ast.Dict):
        parts = [key for key in node.keys if key is not None]
    elif isinstance(node, ast.IfExp):
        parts = [node.body, node.orelse]
    elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        parts = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]

    return parts


def names_a_folder(node: ast.expr) -> bool:
    """Whether an expression steps to a folder, .parent or an item of .parents, so that its .name is a folder's name."""

    if isinstance(node, ast.Subscript):
        return names_a_folder(node.value)

    return isinstance(node, ast.Attribute) and node.attr in FOLDER_PARTS


def as_kind(kind: Kind) -> Shape:
    """A kind as a shape, nothing for none."""

    return ("kind", kind) if kind else None


def either(first: Shape, second: Shape) -> Shape:
    """What a conditional expression holds: the shape its branches share, the one branch's that holds anything, or the two as a pair, so a dump or a line over it is judged by the worse branch."""

    if first == second or second is None:
        return first

    if first is None:
        return second

    return ("pair", first, second)


def mapped(shape: Shape) -> Shape:
    """What dict() over a shape holds: a mapping itself, a sequence of pairs a mapping of their parts, anything else nothing."""

    if shape is None or shape[0] == "map":
        return shape

    item = item_of(shape)
    if item is not None and item[0] == "pair":
        return ("map", item[1], item[2])

    return None


@dataclasses.dataclass
class Known:
    """What the whole scope's first passes know when one function is read: the Path makers, every function's returns by name and by module and name, and the sunk parameters of every function by name."""

    makers: set[str]
    returns: dict[str, Shape] = dataclasses.field(default_factory=dict)
    signatures: dict[str, list[Signature]] = dataclasses.field(default_factory=dict)
    strict: bool = False


@dataclasses.dataclass(frozen=True)
class Module:
    """One module of the scope as the census reads it.

    Its name; the types it imports and its own type aliases, which its annotations are read
    through; its request builders, whose f-strings and writes are no sinks; its copiers, whose
    writes alone are none.
    """

    name: str = ""
    aliases: dict[str, object] = dataclasses.field(default_factory=dict)
    builders: tuple[str, ...] = ()
    copies: tuple[str, ...] = ()


def annotation_like(value: object) -> bool:
    """Whether an imported name can stand in an annotation: a class, a NewType, a type alias, or a parameterized type such as an Annotated, a Literal or a union."""

    return (
        isinstance(value, (type, typing.NewType, typing.TypeAliasType))
        or typing.get_origin(value) is not None
    )


def imported_types(tree: ast.Module) -> dict[str, object]:
    """The names a module imports from the package by `from ... import`, each resolved to its object when it can stand in an annotation: the module's own reading of a name two modules bind, a Unit of the calibration against a Unit of the walk."""

    found: dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
            continue
        if node.module.split(".")[0] != contracts.__name__.split(".")[0]:
            continue
        loaded = importlib.import_module(node.module)
        for alias in node.names:
            value = getattr(loaded, alias.name, None)
            if value is not None and annotation_like(value):
                found[alias.asname or alias.name] = value

    return found


def type_aliases(tree: ast.Module, imported: dict[str, object]) -> dict[str, object]:
    """A module's own type aliases: each `type Name = ...` statement's value, evaluated through the record modules' names and the module's imports, so a parameter annotated with the alias is read by type; one the names cannot evaluate is left out."""

    found: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.TypeAlias) and isinstance(node.name, ast.Name):
            value = evaluated(ast.unparse(node.value), {**imported, **found})
            if value is not None:
                found[node.name.id] = value

    return found


def own_types(name: str) -> dict[str, object]:
    """The classes a module of the scope defines itself, by name, so its own annotations are read by type: the module imported by its path under the package; nothing for a source outside the package."""

    dotted = f"{contracts.__name__.split('.')[0]}.{name.removesuffix('.py').replace('/', '.')}"
    try:
        loaded = importlib.import_module(dotted)
    except ImportError:
        return {}

    return {
        key: value
        for key, value in vars(loaded).items()
        if annotation_like(value) and getattr(value, "__module__", None) == dotted
    }


def module_of(name: str, tree: ast.Module) -> Module:
    """A module of the scope by name and tree: its imports, its own classes and its aliases read, its builders and copiers looked up."""

    imported = {**imported_types(tree), **own_types(name)}
    aliases = {**imported, **type_aliases(tree, imported)}

    return Module(name, aliases, REQUEST_BUILDERS.get(name, ()), COPIES.get(name, ()))


class Scope:
    """What the census knows while it reads one function: the shapes its names hold, the whole scope's knowledge and the module read."""

    def __init__(
        self,
        shapes: dict[str, Shape],
        known: Known,
        module: Module | None = None,
    ) -> None:
        self.shapes = shapes
        self.known = known
        self.module = module or Module()
        self.by_name = True

    @property
    def makers(self) -> set[str]:
        """The Path makers of the scope."""

        return self.known.makers

    @property
    def aliases(self) -> dict[str, object]:
        """The module's own type aliases."""

        return self.module.aliases

    def returned(self, name: str) -> Shape:
        """What a call by `name` returns: the module's own function under that name when it defines one, whatever it carries, else the worst over the scope's."""

        key = f"{self.module.name}:{name}"
        if key in self.known.returns:
            return self.known.returns[key]

        return self.known.returns.get(name)

    def kind_of(self, node: ast.AST) -> Kind:
        """The kind an expression carries into a line."""

        return kind_of_shape(self.shape_of(node))

    def items_of(self, receiver: Shape, method: str) -> Shape:
        """What a mapping's items(), values(), keys(), get() or pop() yield, read off the mapping's shape; a sequence's get or pop its item; a kind itself."""

        if receiver is None or receiver[0] in ("kind", "model", "pair", "clean"):
            return receiver

        if receiver[0] == "seq":
            return receiver[1] if method in ("get", "pop") else receiver

        keys, values = receiver[1], receiver[2]
        if method == "items":
            return ("seq", ("pair", keys, values))

        if method == "keys":
            return ("seq", keys)

        return ("seq", values) if method == "values" else values

    def shape_of_call(self, node: ast.Call) -> Shape:
        """What a call's result holds.

        A Path() or a Path-returning function a path; str(), repr() and format() the worst of
        their arguments as a kind; a kind renderer nothing; a function of the scope what its
        returns carry; any other plain call, the renderer's makers and len() among them, nothing;
        a Path part a path; a mapping's or sequence's item methods its items; a record's dump the
        worst kind of the record's fields and its other methods what their arguments carry; any
        other method the worst kind of its receiver and its arguments.
        """

        arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
        over = worst(*(self.shape_of(argument) for argument in arguments))
        shape: Shape = None
        if isinstance(node.func, ast.Name):
            if node.func.id in PATH_MAKERS or node.func.id in self.makers:
                shape = PATH
            elif node.func.id in CONTENT_READERS:
                shape = TEXT
            elif (
                node.func.id in TEXT_MAKERS
                or node.func.id == PLACE_NAME
                or (self.known.strict and node.func.id in STRICT_MAKERS)
            ):
                shape = as_kind(kind_of_shape(over))
            elif node.func.id in KIND_RENDERERS:
                shape = None
            elif node.func.id in PASS_THROUGH and node.args:
                inner = self.shape_of(node.args[0])
                shape = ("seq", item_of(inner)) if item_of(inner) is not None else None
            elif node.func.id == "dict" and node.args:
                shape = mapped(self.shape_of(node.args[0]))
            elif node.func.id in MODELS:
                shape = ("model", MODELS[node.func.id])
            elif node.func.id not in self.shapes:
                shape = self.returned(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            shape = self.shape_of_method(node.func, over)

        return shape

    def shape_of_method(self, func: ast.Attribute, over: Shape) -> Shape:
        """What a method call's result holds, by the receiver and the method, the arguments' worst shape `over` read as data.

        A dict.fromkeys a mapping of the iterable's items; a Path part a path; a figure method
        nothing; an item method the items; a read a file's text; self's own method its returns; a dump what the
        receiver's dump carries, a record's by its fields and a pair's or a sequence's by its
        parts; a record's other methods what the arguments carry; an argument echoed as given,
        the flags' as_given, what the arguments carry whatever the receiver; any other method the
        worse of the receiver and the arguments.
        """

        receiver = self.shape_of(func.value)
        shape: Shape
        if func.attr == "fromkeys" and isinstance(func.value, ast.Name):
            shape = ("map", item_of(over), None)
        elif func.attr == AS_GIVEN:
            shape = as_kind(argument_kind(over))
        elif func.attr in PATH_PARTS:
            shape = PATH
        elif func.attr in FIGURE_METHODS:
            shape = None
        elif func.attr in ITEMS_OF:
            shape = self.items_of(receiver, func.attr)
        elif func.attr in READS:
            shape = TEXT
        elif (
            isinstance(func.value, ast.Name)
            and func.value.id == "self"
            and self.returned(func.attr) is not None
        ):
            shape = self.returned(func.attr)
        elif func.attr in DUMPS and receiver is not None:
            dumped = shape_dump_kind(receiver, frozenset())
            shape = as_kind(worse(dumped, argument_kind(over)))
        elif receiver is not None and receiver[0] == "model":
            shape = as_kind(argument_kind(over))
        else:
            shape = as_kind(worse(kind_of_shape(receiver), argument_kind(over)))

        return shape

    def shape_of_attribute(self, node: ast.Attribute) -> Shape:
        """What an attribute holds.

        Off a known record its field's own shape; a path name a path whatever the root; off a
        path, .name, .stem and .suffix nothing unless a folder step, a path part a path, anything
        else nothing; off text or a container nothing; off an unknown root a path part a path and
        a text name text.
        """

        root = self.shape_of(node.value)
        if root is not None and root[0] == "model":
            found = field_shape(root[1], node.attr)
            if found != "unknown":
                return found

            root = None

        shape: Shape = None
        strict = self.known.strict
        if node.attr in PATH_NAMES:
            shape = PATH
        elif strict and node.attr in ERROR_TEXTS:
            shape = TEXT
        elif root is not None and root[0] == "kind" and root[1] in PATHLIKE:
            if node.attr in SAFE_PARTS:
                shape = root if strict or names_a_folder(node.value) else None
            else:
                shape = root if node.attr in PATH_PARTS else None
        elif root is not None and root[0] == "kind" and node.attr == "args":
            shape = root
        elif root is None and self.by_name:
            if node.attr in PATH_PARTS:
                shape = PATH
            elif node.attr in TEXT_ATTRS:
                shape = TEXT

        return shape

    def shape_of(self, node: ast.AST) -> Shape:
        """What an expression holds, by the taint in the module docstring."""

        if isinstance(node, ast.Name):
            return self.shapes.get(node.id)

        if isinstance(node, ast.Attribute):
            return self.shape_of_attribute(node)

        if isinstance(node, ast.Call):
            return self.shape_of_call(node)

        if isinstance(node, ast.Starred):
            return self.shape_of(node.value)

        return self.shape_of_compound(node)

    def shape_of_compound(self, node: ast.AST) -> Shape:
        """What a subscript, a joined expression or a container holds.

        A slice the sequence itself, a sequence's or a mapping's item, a kind's own index, the
        worse kind of two joined, a conditional's worse branch, a container's worst part, a tuple
        a sequence of it.
        """

        shape: Shape = None
        if isinstance(node, ast.Subscript):
            root = self.shape_of(node.value)
            if isinstance(node.slice, ast.Slice):
                shape = root
            elif root is not None and root[0] in ("seq", "map"):
                shape = root[-1]
            elif root is not None and root[0] != "model":
                shape = root
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Div, ast.Add, ast.Mod)):
                shape = as_kind(
                    worse(self.kind_of(node.left), self.kind_of(node.right))
                )
        elif isinstance(node, ast.IfExp):
            shape = either(self.shape_of(node.body), self.shape_of(node.orelse))
        elif isinstance(node, (ast.Dict, ast.DictComp)):
            keys = [node.key] if isinstance(node, ast.DictComp) else node.keys
            values = [node.value] if isinstance(node, ast.DictComp) else node.values
            key = worst(*(self.shape_of(k) for k in keys if k is not None))
            value = worst(*(self.shape_of(v) for v in values))
            shape = (
                ("map", key, value) if key is not None or value is not None else None
            )
        else:
            parts = [
                item_of(self.shape_of(part.value))
                if isinstance(part, ast.Starred)
                else self.shape_of(part)
                for part in inner_parts(node)
            ]
            shape = worst(*parts)
            sequences = (
                ast.Tuple,
                ast.List,
                ast.Set,
                ast.ListComp,
                ast.SetComp,
                ast.GeneratorExp,
            )
            if isinstance(node, sequences) and shape is not None:
                shape = ("seq", shape)

        return shape


def iterated(iterable: ast.expr, scope: Scope) -> Shape:
    """What a loop over `iterable` binds its target to: the iterable's item, through sorted, list and their kind; enumerate pairs a position with the item, zip the items of each."""

    if isinstance(iterable, ast.Call) and isinstance(iterable.func, ast.Name):
        name = iterable.func.id
        if name == "enumerate" and iterable.args:
            return ("pair", None, item_of(scope.shape_of(iterable.args[0])))

        if name == "zip" and iterable.args:
            items = [item_of(scope.shape_of(argument)) for argument in iterable.args]
            return ("pair", items[0], worst(*items[1:]))

        if name in PASS_THROUGH and iterable.args:
            return item_of(scope.shape_of(iterable.args[0]))

    return item_of(scope.shape_of(iterable))


def names_in(target: ast.AST) -> set[str]:
    """Every name a target binds: a name, a tuple's or list's names, a starred one's; none for a store into a subscript or an attribute."""

    if isinstance(target, ast.Name):
        return {target.id}

    if isinstance(target, (ast.Tuple, ast.List)):
        return {name for item in target.elts for name in names_in(item)}

    if isinstance(target, ast.Starred):
        return names_in(target.value)

    return set()


def bindings(target: ast.AST, shape: Shape) -> dict[str, Shape]:
    """What a target binds from a shape: a pair's halves to a two-name target, a sequence's item to each name of a longer one, the shape itself to a name."""

    if isinstance(target, (ast.Tuple, ast.List)):
        if shape is not None and shape[0] == "pair" and len(target.elts) == 2:
            return {
                **bindings(target.elts[0], shape[1]),
                **bindings(target.elts[1], shape[2]),
            }

        each = item_of(shape) if shape is not None and shape[0] == "seq" else shape
        return {name: each for item in target.elts for name in names_in(item)}

    if isinstance(target, ast.Starred):
        return bindings(target.value, shape)

    return {target.id: shape} if isinstance(target, ast.Name) else {}


def own_nodes(statements: list[ast.stmt]) -> list[ast.AST]:
    """Every node of `statements` short of nested functions, classes and lambdas, which bind their own names."""

    found: list[ast.AST] = []
    pending: list[ast.AST] = list(statements)
    while pending:
        node = pending.pop()
        found.append(node)
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue

        pending.extend(ast.iter_child_nodes(node))

    return found


def merged(existing: Shape, widening: Shape) -> Shape:
    """A shape widened by another, as a mutation widens a container: two mappings key by key and value by value, two sequences item by item, anything else the worse of the two."""

    if existing is None:
        return widening
    if widening is None:
        return existing
    if existing[0] == "map" and widening[0] == "map":
        return (
            "map",
            worst(existing[1], widening[1]),
            merged(existing[2], widening[2]),
        )
    if existing[0] == "seq" and widening[0] == "seq":
        return ("seq", merged(existing[1], widening[1]))

    return worst(existing, widening)


def bound_by(node: ast.AST, scope: Scope) -> dict[str, Shape]:
    """What one statement binds: an annotated or plain assignment, a walrus, a loop or a comprehension target, a with item or an except clause; an annotation and a value typed by the known types widen each other, a name guess never widens an annotation."""

    if isinstance(node, ast.AnnAssign):
        shape = shape_of_annotation(node.annotation, scope.aliases)
        if node.value is not None:
            value = scope.shape_of(node.value)
            if shape is None:
                shape = value
            elif not scope.by_name:
                shape = merged(shape, value)
        return bindings(node.target, shape)

    if isinstance(node, ast.Assign):
        shape = scope.shape_of(node.value)
        found: dict[str, Shape] = {}
        for target in node.targets:
            found.update(bindings(target, shape))
        return found

    if isinstance(node, ast.NamedExpr):
        return bindings(node.target, scope.shape_of(node.value))

    if isinstance(node, (ast.For, ast.comprehension)):
        return bindings(node.target, iterated(node.iter, scope))

    return bound_by_clause(node, scope)


def widening_of(call: ast.Call, scope: Scope) -> tuple[str, Shape] | None:
    """What a mutating call widens, and by which shape: the root name of its receiver, through a setdefault chain, and the shape the call adds; None for a call that mutates nothing the census follows."""

    func = call.func
    if not isinstance(func, ast.Attribute) or func.attr not in MUTATORS:
        return None

    arguments = [*call.args, *(keyword.value for keyword in call.keywords)]
    added: Shape = None
    if func.attr in ("update", "extend") and arguments:
        added = scope.shape_of(arguments[0])
        if added is not None and added[0] == "kind":
            added = ("seq", added)
    elif func.attr == "setdefault" and len(arguments) == 2:
        added = ("map", scope.shape_of(arguments[0]), scope.shape_of(arguments[1]))
    elif func.attr == "insert" and len(arguments) == 2:
        added = ("seq", scope.shape_of(arguments[1]))
    elif func.attr in ("append", "add") and arguments:
        added = ("seq", scope.shape_of(arguments[0]))

    receiver = func.value
    while isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Attribute):
        inner = receiver.func
        if inner.attr == "setdefault" and len(receiver.args) >= 1:
            added = ("map", scope.shape_of(receiver.args[0]), added)
        receiver = inner.value

    if not isinstance(receiver, ast.Name):
        return None

    return receiver.id, added


def widened_by(node: ast.AST, scope: Scope) -> tuple[str, Shape] | None:
    """What a statement widens in place: a mutating call, an augmented assignment to a name, or an assignment into a subscript, which adds a key and a value to its root mapping."""

    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        return widening_of(node.value, scope)

    if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
        return node.target.id, scope.shape_of(node.value)

    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        added = scope.shape_of(node.value)
        while isinstance(target, ast.Subscript):
            added = ("map", scope.shape_of(target.slice), added)
            target = target.value
        if isinstance(target, ast.Name) and isinstance(node.targets[0], ast.Subscript):
            return target.id, added

    return None


def bound_by_clause(node: ast.AST, scope: Scope) -> dict[str, Shape]:
    """What a with item or an except clause binds: the entered value's shape, or text for an exception whose text is tainted."""

    if isinstance(node, ast.withitem) and node.optional_vars is not None:
        return bindings(node.optional_vars, scope.shape_of(node.context_expr))

    if isinstance(node, ast.ExceptHandler) and node.name is not None:
        return {node.name: as_kind("text") if names_tainted(node.type) else None}

    return {}


def tainted_exception(name: str | None) -> bool:
    """Whether an exception class by its name carries tainted text: a builtin exception, pydantic's or json's; never one of the house's own or argparse's."""

    if name is None or name in HOUSE_EXCEPTIONS:
        return False

    if name in TAINTED_BY_NAME:
        return True

    found = getattr(builtins, name, None)

    return isinstance(found, type) and issubclass(found, BaseException)


def names_tainted(caught: ast.expr | None) -> bool:
    """Whether an except clause names an exception whose text is tainted, alone or in a tuple; a bare clause catches everything."""

    if caught is None:
        return True

    parts = caught.elts if isinstance(caught, ast.Tuple) else [caught]

    return any(
        tainted_exception(
            part.id if isinstance(part, ast.Name) else getattr(part, "attr", None)
        )
        for part in parts
    )


def bound_in(
    statements: list[ast.stmt], seed: dict[str, Shape], scope: Scope
) -> dict[str, Shape]:
    """The shapes the names of `statements` hold, from `seed` to a fixpoint.

    Assigned from, annotated as, looped over, entered with or widened by something, every binding
    of a name merged into what it held, so no order of the statements decides; the known types
    first, then the names, so a root the first pass settles is never read by its field names.
    """

    shapes = dict(seed)
    scope.shapes = shapes
    for by_name in (False, True):
        scope.by_name = by_name
        grown = True
        while grown:
            grown = False
            for node in own_nodes(statements):
                for name, shape in bound_by(node, scope).items():
                    combined = merged(shapes.get(name), shape)
                    if combined != shapes.get(name):
                        shapes[name] = combined
                        grown = True
                widened = widened_by(node, scope)
                if widened is not None:
                    name, added = widened
                    shape = merged(shapes.get(name), added)
                    if shape != shapes.get(name):
                        shapes[name] = shape
                        grown = True

    return shapes


def parameters_of(function: ast.FunctionDef) -> list[ast.arg]:
    """A function's parameters in order, the *args among them."""

    arguments = function.args
    parameters = [*arguments.posonlyargs, *arguments.args]
    if arguments.vararg is not None:
        parameters.append(arguments.vararg)
    parameters.extend(arguments.kwonlyargs)

    return parameters


def function_seed(
    function: ast.FunctionDef,
    enclosing: dict[str, Shape],
    aliases: dict[str, object] | None = None,
) -> dict[str, Shape]:
    """The shapes in force at a function's start: its enclosing scope's, each parameter what its annotation says through the module's `aliases`, nothing for one unannotated or annotated as the renderer's Place."""

    seed = dict(enclosing)
    for parameter in parameters_of(function):
        seed[parameter.arg] = shape_of_annotation(parameter.annotation, aliases)

    return seed


def is_contract(record: object) -> bool:
    """Whether a name is a contract's record, a pydantic model of any record module but a worker's request, whose construction refuses a value outside its shape with a report echoing it or persists it."""

    return (
        isinstance(record, type)
        and issubclass(record, BaseModel)
        and record.__name__ not in REQUESTS
        and record.__name__ not in STORED_TEXT
    )


def dumped_kind(record: Record, seen: frozenset[object] = frozenset()) -> Kind:
    """The kind a record's dump carries into a line or a file: text where any field, a nested record's or a container's items among them, is free text; a bounded word, a figure and a path the record keeps by design none."""

    if record in seen:
        return None

    kinds: list[Kind] = []
    for name in fields_of(record):
        shape = field_shape(record, name)
        if shape == "unknown":
            continue
        kinds.append(shape_dump_kind(shape, seen | {record}))

    return worse(*kinds)


def shape_dump_kind(shape: Shape, seen: frozenset[object]) -> Kind:
    """What a shape contributes to a dump: free text, a record its fields', a container its parts'; a bounded word or a path nothing."""

    if shape is None or shape == CLEAN:
        return None

    if shape[0] == "kind":
        return shape[1] if shape[1] in ("text", "probe_text") else None

    if shape[0] == "model":
        return dumped_kind(shape[1], seen)

    return worse(*(shape_dump_kind(part, seen) for part in shape[1:]))


def handed_kind(shape: Shape) -> Kind:
    """The kind a value carries into a parameter: a kind itself, a record what its dump carries, a container the worst of its parts."""

    if shape is None or shape == CLEAN:
        return None

    if shape[0] == "kind":
        return shape[1]

    if shape[0] == "model":
        return dumped_kind(shape[1])

    return worse(*(handed_kind(part) for part in shape[1:]))


def built_into(record: Record, node: ast.Call) -> list[ast.expr]:
    """Every argument of a record's construction: free text handed into any field is a finding, a constrained field refusing it with a report echoing it and a plain one persisting it."""

    del record

    return [*node.args, *(keyword.value for keyword in node.keywords)]


def built_arguments(statements: list[ast.stmt]) -> list[ast.expr]:
    """The arguments handed into a constrained field of a contract's record under construction anywhere in some statements: the one sink free text has into a record."""

    return [
        argument
        for node in own_nodes(statements)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and is_contract(MODELS.get(node.func.id))
        for argument in built_into(MODELS[node.func.id], node)
    ]


def sink_arguments(node: ast.Call, writes: bool = True) -> list[ast.expr]:
    """The arguments a call sinks: all of them for print, say, an error() and, when `writes` says so, any write to a stream or a file; none for any other call."""

    func = node.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    if name not in SINK_CALLS or (name in WRITES and not writes):
        return []

    return [*node.args, *(keyword.value for keyword in node.keywords)]


def refused_exception(node: ast.Call) -> ast.expr | None:
    """The exception a call of the helper raises, read as a raise's; None for any other call."""

    if isinstance(node.func, ast.Name) and node.func.id == HELPER and node.args:
        return node.args[0]

    return None


def exception_arguments(exception: ast.expr) -> list[ast.expr]:
    """What a raise exposes: a call's arguments but the error a wrapping exception takes as a value; a name or an attribute raised bare is an exception object handed on whole, which the boundary renders, so nothing."""

    if not isinstance(exception, ast.Call):
        return []

    wrapped = WRAPPED_ERRORS.get(getattr(exception.func, "id", None), None)
    arguments = [
        argument for index, argument in enumerate(exception.args) if index != wrapped
    ]

    return [*arguments, *(keyword.value for keyword in exception.keywords)]


def exposed_in(
    statements: list[ast.stmt], strings: bool, copying: bool = False
) -> list[ast.expr]:
    """The expressions some statements expose to a line: a raise's arguments, a sink call's arguments, the writes' when neither a builder's nor a copier's, and, when `strings` says so, every f-string and str.format."""

    exposed: list[ast.expr] = []
    for node in own_nodes(statements):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exposed.extend(exception_arguments(node.exc))
        elif isinstance(node, ast.Call):
            raised = refused_exception(node)
            if raised is not None:
                exposed.extend(exception_arguments(raised))
            exposed.extend(sink_arguments(node, writes=strings and not copying))
            formats = (
                isinstance(node.func, ast.Attribute) and node.func.attr == "format"
            )
            if strings and formats:
                exposed.append(node)
        elif isinstance(node, ast.JoinedStr) and strings:
            exposed.append(node)

    return exposed


def probed(shape: Shape, probe: Kind) -> Shape:
    """A parameter's annotated shape with a probe in every kind's place, the probe itself for one annotated as nothing: a container of words is probed by its items; None for a shape holding a record, which the census reads by type."""

    if shape is None or shape[0] == "kind" or shape == CLEAN:
        return ("kind", probe)

    if shape[0] == "model":
        return None

    parts = [probed(part, probe) for part in shape[1:]]
    if any(part is None for part in parts):
        return None

    return (shape[0], *parts)


def is_place(parameter: ast.arg) -> bool:
    """Whether a parameter is annotated as the renderer's Place."""

    return parameter.annotation is not None and (
        ast.unparse(parameter.annotation) == PLACE_NAME
    )


def handed_arguments(
    call: ast.Call, parameters: list[str]
) -> list[tuple[str, ast.expr]]:
    """The arguments of a call by the parameter each lands in, positionally then by keyword; a *args or **kwargs is left out."""

    handed: list[tuple[str, ast.expr]] = []
    for position, argument in enumerate(call.args):
        if isinstance(argument, ast.Starred):
            break

        if position < len(parameters):
            handed.append((parameters[position], argument))

    handed.extend(
        (keyword.arg, keyword.value) for keyword in call.keywords if keyword.arg
    )

    return handed


def fits(call: ast.Call, parameters: list[str]) -> bool:
    """Whether a call's arguments fit a parameter list: no more positional arguments than parameters, and every keyword among them."""

    positional = [a for a in call.args if not isinstance(a, ast.Starred)]
    keywords = [k.arg for k in call.keywords if k.arg is not None]

    return len(positional) <= len(parameters) and all(k in parameters for k in keywords)


def callees_of(
    signatures: dict[str, list[Signature]], module: str, name: str, call: ast.Call
) -> list[Signature]:
    """The functions a call by `name` from `module` may reach: the module's own when it defines one, else every function of the scope under that name whose parameters the call's arguments fit, else every one under that name."""

    entries = signatures.get(name, [])
    own = [entry for entry in entries if entry[0] == module]
    fitting = [entry for entry in entries if fits(call, entry[1])]

    return own or fitting or entries


def handed_on(
    statements: list[ast.stmt],
    scope: Scope,
    probe: Kind,
    signatures: dict[str, list[Signature]],
) -> tuple[bool, bool]:
    """Whether the probe, bound in `scope`, reaches a parameter some callee sinks, and whether one some callee builds a record from, through any call of the statements to a function of the scope, the module's own first."""

    base = "path" if probe == "probe_path" else "text"
    sinks = builds = False
    for node in own_nodes(statements):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        callees = callees_of(signatures, scope.module.name, node.func.id, node)
        for _, parameters, sunk in callees:
            for parameter, argument in handed_arguments(node, parameters):
                if scope.kind_of(argument) != probe:
                    continue
                kinds = sunk.get(parameter, set())
                sinks = sinks or base in kinds
                builds = builds or (base == "text" and BUILDS in kinds)

    return sinks, builds


def sunk_kinds(
    function: ast.FunctionDef, known: Known, module: Module
) -> dict[str, set[Kind]]:
    """Per parameter, the kinds a function sinks.

    Each one tainted alone with a probe, as a path and as text in turn, the others read by their
    annotations, and found to carry the probe into an exposed expression of the body, or into a
    parameter a callee sinks under the signatures known; a parameter that sinks text sinks a
    bounded word too; one whose text probe
    reaches a record under construction, here or in a callee, builds, which free text handed to
    it is a finding for and a bounded word is not; one annotated as the renderer's Place takes a
    Place alone, so it sinks every kind unprobed; one annotated as a record or a container of
    records, which the census reads by type, is never probed; one annotated as a container of
    words is probed by its items.
    """

    sunk: dict[str, set[Kind]] = {}
    strings = function.name not in module.builders
    exposed = exposed_in(function.body, strings, function.name in module.copies)
    built = built_arguments(function.body)
    for parameter in parameters_of(function):
        annotated = shape_of_annotation(parameter.annotation, module.aliases)
        if is_place(parameter):
            sunk[parameter.arg] = {"path", "text", "bounded"}
            continue

        for kind in ("path", "text"):
            probe: Kind = "probe_path" if kind == "path" else "probe_text"
            seed = probed(annotated, probe)
            if seed is None:
                continue
            scope = Scope({}, known, module)
            typed = function_seed(function, {}, module.aliases)
            bound_in(function.body, {**typed, parameter.arg: seed}, scope)
            sinks, builds = handed_on(function.body, scope, probe, known.signatures)
            if sinks or any(scope.kind_of(e) == probe for e in exposed):
                sunk.setdefault(parameter.arg, set()).add(kind)
                if kind == "text":
                    sunk[parameter.arg].add("bounded")
            built_from = any(scope.shape_of(a) == PROBE_TEXT for a in built)
            if kind == "text" and (builds or built_from):
                sunk.setdefault(parameter.arg, set()).add(BUILDS)

    return sunk


def functions_in(tree: ast.Module) -> list[ast.FunctionDef]:
    """Every function of a module, nested ones and methods included."""

    return [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]


class Reading:
    """One module read under the whole scope's knowledge: its findings, each `scope: expression`."""

    def __init__(self, known: Known, module: Module) -> None:
        self.scope = Scope({}, known, module)
        self.known = known
        self.module = module
        self.renderer = module.name == PLACE_HOME
        self.found: list[str] = []

    def note(self, where: str, node: ast.AST) -> None:
        """Keep a finding when an expression carries a kind into a line."""

        if self.scope.kind_of(node) is not None:
            self.found.append(f"{where}: {ast.unparse(node)}")

    def read_call(
        self, where: str, node: ast.Call, strings: bool, copying: bool
    ) -> None:
        """A call's sinks: its sunk arguments, the writes' outside a builder and a copier, a str.format over a tainted receiver, a Place or a route text built outside its maker, and an argument handed to a parameter the callee sinks.

        The Place's maker is the renderer, a route text's the ErrorLine's or the StopReason's
        function; the handed argument sinks for its kind.
        """

        for argument in sink_arguments(node, writes=strings and not copying):
            self.note(where, argument)

        func = node.func
        if strings and isinstance(func, ast.Attribute) and func.attr == "format":
            self.note(where, node)

        self.read_construction(where, node)

        if isinstance(func, ast.Name):
            if func.id == PLACE_NAME and not self.renderer:
                self.found.append(f"{where}: {ast.unparse(node)} outside the renderer")

            maker = ROUTE_WORDS_MAKERS.get(func.id)
            if maker is not None and (self.module.name, where) != (
                ROUTE_WORDS_HOME,
                maker,
            ):
                self.found.append(f"{where}: {ast.unparse(node)} outside its maker")

            for parameters, sunk in self.callees(func.id, node):
                for parameter, argument in handed_arguments(node, parameters):
                    kind = handed_kind(self.scope.shape_of(argument))
                    kinds = sunk.get(parameter, set())
                    if kind in kinds:
                        self.found.append(f"{where}: {ast.unparse(argument)}")
                        break
                    if kind == "text" and BUILDS in kinds:
                        self.found.append(
                            f"{where}: {ast.unparse(argument)} builds a record"
                        )
                        break

    def read_construction(self, where: str, node: ast.Call) -> None:
        """A validation call outside the renderer's wrapper, and free text handed into a constrained field of a record under construction, each a finding."""

        func = node.func
        validates = isinstance(func, ast.Attribute) and func.attr in VALIDATOR_CALLS
        if validates and (self.module.name, where) not in WRAPPERS:
            self.found.append(
                f"{where}: {ast.unparse(node)} outside the renderer's wrapper"
            )

        if isinstance(func, ast.Name) and is_contract(MODELS.get(func.id)):
            for argument in built_into(MODELS[func.id], node):
                if self.scope.shape_of(argument) in (TEXT, PROBE_TEXT):
                    self.found.append(
                        f"{where}: {ast.unparse(argument)} builds a record"
                    )

    def callees(
        self, name: str, call: ast.Call
    ) -> list[tuple[list[str], dict[str, set[Kind]]]]:
        """The functions a call by `name` may reach, the module's own first."""

        chosen = callees_of(self.known.signatures, self.module.name, name, call)

        return [(parameters, sunk) for _, parameters, sunk in chosen]

    def read_statements(self, where: str, statements: list[ast.stmt]) -> None:
        """Every sink of some statements under the shapes in force: raises, sink calls, f-strings, formats and handed arguments; the f-strings and formats of a request builder are no sinks."""

        strings = where not in self.module.builders
        copying = where in self.module.copies
        for node in own_nodes(statements):
            if isinstance(node, ast.Raise) and node.exc is not None:
                for argument in exception_arguments(node.exc):
                    self.note(where, argument)
            elif isinstance(node, ast.Call):
                raised = refused_exception(node)
                if raised is not None:
                    for argument in exception_arguments(raised):
                        self.note(where, argument)
                self.read_call(where, node, strings, copying)
            elif isinstance(node, ast.JoinedStr) and strings:
                self.note(where, node)

    def read_function(
        self, function: ast.FunctionDef, enclosing: dict[str, Shape]
    ) -> None:
        """One function with its enclosing shapes, then each function nested in it with this one's."""

        seed = function_seed(function, enclosing, self.scope.aliases)
        shapes = bound_in(function.body, seed, self.scope)
        self.read_statements(function.name, function.body)
        for node in own_nodes(function.body):
            if isinstance(node, ast.FunctionDef):
                self.read_function(node, shapes)
                self.scope.shapes = shapes

    def read_module(self, tree: ast.Module) -> None:
        """A module: its top-level statements under its module-level shapes, then each function and each class's methods."""

        module_shapes = bound_in(tree.body, {}, self.scope)
        self.read_statements("module", tree.body)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                self.read_function(node, module_shapes)
            elif isinstance(node, ast.ClassDef):
                for method in node.body:
                    if isinstance(method, ast.FunctionDef):
                        self.read_function(method, module_shapes)


def census(sources: dict[str, str], strict: bool = False) -> dict[str, list[str]]:
    """The findings per module over the sources given by name.

    First the whole scope's Path-returning functions, signatures and sunk parameters, then each
    module read under them; `strict` reads a basename and a strerror as what they come off.
    """

    trees = {name: ast.parse(source) for name, source in sources.items()}
    modules = {name: module_of(name, tree) for name, tree in trees.items()}
    known = Known(
        {
            function.name
            for tree in trees.values()
            for function in functions_in(tree)
            if function.returns is not None
            and ast.unparse(function.returns) in PATH_RETURNS
        },
        strict=strict,
    )
    returns_of(trees, known, modules)
    for _ in range(2):
        signatures: dict[str, list[Signature]] = {}
        for name, tree in trees.items():
            for function in functions_in(tree):
                parameters = [p.arg for p in parameters_of(function)]
                sunk = sunk_kinds(function, known, modules[name])
                signatures.setdefault(function.name, []).append(
                    (name, parameters, sunk)
                )
        known.signatures = signatures

    found: dict[str, list[str]] = {}
    for name, tree in trees.items():
        reading = Reading(known, modules[name])
        reading.read_module(tree)
        if reading.found:
            found[name] = reading.found

    return found


def returns_of(
    trees: dict[str, ast.Module], known: Known, modules: dict[str, Module]
) -> None:
    """What each function of the scope returns, into `known`: the worst shape over its return statements, read under its parameters' annotations and the returns found so far, by module and name, and by name alone.

    Read twice over the scope, so a helper's helper counts; under a name alone, two functions
    sharing it take the worse, and a module's own function is read first.
    """

    for _ in range(2):
        for name, tree in trees.items():
            for function in functions_in(tree):
                scope = Scope({}, known, modules[name])
                seed = function_seed(function, {}, modules[name].aliases)
                bound_in(function.body, seed, scope)
                shapes = [
                    scope.shape_of(node.value)
                    for node in own_nodes(function.body)
                    if isinstance(node, ast.Return) and node.value is not None
                ]
                own = worst(*shapes)
                known.returns[f"{name}:{function.name}"] = own
                shared = worst(known.returns.get(function.name), own)
                if shared is not None:
                    known.returns[function.name] = shared


def sources_of_the_scope() -> dict[str, str]:
    """Every module's source by its path under src/thirdviewbench."""

    return {
        str(path.relative_to(SOURCE)): path.read_text(encoding="utf-8")
        for path in modules()
    }


def test_the_census_reads_the_audit_the_tune_loop_the_runner_and_the_pack_but_the_labeling_kit() -> (
    None
):
    """The modules read are the four packages' own, the audit's command module among them, the flags' module and the provider client's home, and none of the labeling kit.

    Among the packages' own: the report, round and prepare packages, the runner's command and its
    replay modules, and the run pack's.
    """

    sources = sources_of_the_scope()

    assert {"data/tune/access.py", "data/tune/commands.py", "data/tune/util.py"} <= set(
        sources
    )
    assert {
        "data/audit/run.py",
        "data/audit/report.py",
        "data/audit/records.py",
    } <= set(sources)
    assert {"run/cli.py", "run/replay/contexts.py", "run/replay/generate.py"} <= set(
        sources
    )
    assert {"score/read.py", "score/pass_lines.py"} <= set(sources)
    assert {
        "pack/run.py",
        "pack/work.py",
        "pack/data.py",
        "pack/plan.py",
        "pack/needles.py",
    } <= set(sources)
    assert {"arguments.py", "data/audit/cli.py", "client.py"} <= set(sources)
    assert not any(part in LEFT_OUT for name in sources for part in name.split("/"))
    assert not set(LEFT_OUT_PATHS) & set(sources)


def test_the_taint_reads_the_record_modules_fields_by_type_and_the_rest_by_name() -> (
    None
):
    """A known record's field is read by its own type, a figure, a Literal, a given text and a count clean by type, a str text, a Path a path.

    An unknown root's attribute is text when any record has such a str field, and .name off it
    is text while .name off a path is clean.
    """

    assert field_shape(MODELS["CandidateFile"], "name") == BOUNDED
    assert field_shape(MODELS["Turn"], "text") == TEXT
    assert field_shape(MODELS["CandidateFile"], "sha256") == CLEAN
    assert field_shape(MODELS["Candidate"], "questions") == PATH
    assert field_shape(MODELS["Plan"], "units") == CLEAN
    assert field_shape(MODELS["SectionStatus"], "status") == CLEAN
    assert field_shape(MODELS["SetRun"], "name") == CLEAN
    assert field_shape(MODELS["Session"], "id") == CLEAN
    assert field_shape(MODELS["Ended"], "error") == TEXT
    assert {"model", "name"} <= TEXT_ATTRS
    assert not {"tokenizer", "backend"} & TEXT_ATTRS
    assert not {"sha256", "questions_sha256", "path", "root"} & TEXT_ATTRS


def test_no_line_of_the_audit_or_the_tune_loop_carries_a_stored_value_or_a_path() -> (
    None
):
    """Over the scope as it is, the census finds nothing: no raise, print, error, write, f-string or format carries a path or a record's text, and no call hands one to a parameter its callee sinks."""

    sources = sources_of_the_scope()

    assert census(sources) == {}


# The tune loop's lines that name a file by the basename of a stored path, each a label in a status
# line a command prints and never a refusal, with the one word on why it stays: the strict census's
# sanction table, every entry a finding and nothing else one.
BASENAME_LABELS = {
    ("data/tune/commands.py", "select"): "label",
    ("data/tune/commands.py", "rounds_append"): "label",
    ("data/tune/commands.py", "rounds_status"): "label",
    ("data/tune/commands.py", "lock"): "label",
    ("data/tune/gate.py", "selection_words"): "label",
    ("data/tune/gate.py", "text_of"): "label",
    ("data/tune/locks.py", "text_of"): "label",
}


def strict_findings(sources: dict[str, str]) -> set[tuple[str, str]]:
    """The tune loop's functions the strict census finds a basename, a str() of a path or an exception's text in, by module and function."""

    found = census(sources, strict=True)

    return {
        (module, line.split(":", 1)[0])
        for module, lines in found.items()
        if module.startswith("data/tune/")
        for line in lines
    }


def test_no_refusal_of_the_tune_loop_names_a_file_by_a_basename_outside_the_sanctioned_labels() -> (
    None
):
    """Under the strict reading the tune loop's findings are exactly the sanction table's labels.

    There a basename off a path, file_place() over one and an exception's strerror carry what
    they come off, so every refusal names a file by the place its argument gave or its role in a
    record, never by a stored or resolved path's name, and no OS error by its own words.
    """

    sources = sources_of_the_scope()

    assert strict_findings(sources) == set(BASENAME_LABELS)
    assert set(BASENAME_LABELS.values()) == {"label"}


def test_the_strict_census_names_a_basename_of_a_stored_path_and_a_strerror_in_a_refusal() -> (
    None
):
    """A raise over the basename of a record's path, over file_place() of one, or over an OS error's strerror is a finding under the strict reading alone; the lax reading, which keeps the audit's own lines, says nothing of it."""

    sources = sources_of_the_scope()
    module = "data/tune/frame.py"
    planted = (
        "\n\ndef planted(file: CandidateFile, error: OSError) -> None:\n"
        '    raise ValueError(f"{Path(file.path).name}: {error.strerror}")\n'
        "\n\ndef planted_place(file: CandidateFile) -> None:\n"
        '    raise ValueError(f"{file_place(file.path)}: planted")\n'
    )
    sources[module] = sources[module] + planted

    assert census(sources) == {}
    assert strict_findings(sources) == {
        *BASENAME_LABELS,
        (module, "planted"),
        (module, "planted_place"),
    }


# The planted leaks, one per rule: a name, the module to plant in, a function appended to it, with no caller in the scope, and the findings the census must say of it, in order.
PLANTS = [
    (
        "a file's bytes through the shared regular-file read, raised whole",
        "data/audit/units.py",
        (
            "def planted(path: Path) -> None:\n"
            '    raise ValueError(f"{regular_bytes(path)}: planted")\n'
        ),
        [
            "planted: f'{regular_bytes(path)}: planted'",
            "planted: f'{regular_bytes(path)}: planted'",
        ],
    ),
    (
        "a Path parameter raised whole",
        "data/tune/util.py",
        'def planted(path: Path) -> None:\n    raise ValueError(f"{path}: planted")\n',
        ["planted: f'{path}: planted'", "planted: f'{path}: planted'"],
    ),
    (
        "a Path parameter raised whole through the helper",
        "data/tune/util.py",
        (
            "def planted(path: Path) -> None:\n    try:\n        path.stat()\n"
            '    except OSError:\n        refuse(ValueError(f"{path}: planted"))\n'
        ),
        ["planted: f'{path}: planted'", "planted: f'{path}: planted'"],
    ),
    (
        "a str() of a Path parameter",
        "data/tune/util.py",
        "def planted(path: Path) -> None:\n    raise ValueError(str(path))\n",
        ["planted: str(path)"],
    ),
    (
        "a local pre-bound from a Path parameter's f-string",
        "data/tune/util.py",
        'def planted(path: Path) -> None:\n    msg = f"{path}: planted"\n    raise ValueError(msg)\n',
        ["planted: msg", "planted: f'{path}: planted'"],
    ),
    (
        "a Path-returning function of another module",
        "data/tune/frame.py",
        (
            "def planted(loop: Loop, section: Section) -> None:\n"
            '    raise ValueError(f"{selection_path(loop, 1, section)}: planted")\n'
        ),
        [
            "planted: f'{selection_path(loop, 1, section)}: planted'",
            "planted: f'{selection_path(loop, 1, section)}: planted'",
        ],
    ),
    (
        "a record's path field",
        "data/tune/frame.py",
        'def planted(loop: Loop) -> None:\n    raise ValueError(f"{loop.rounds_path}: planted")\n',
        [
            "planted: f'{loop.rounds_path}: planted'",
            "planted: f'{loop.rounds_path}: planted'",
        ],
    ),
    (
        "a join off a Path parameter",
        "data/tune/util.py",
        'def planted(path: Path, what: str) -> None:\n    raise ValueError(f"{path / what}: planted")\n',
        ["planted: f'{path / what}: planted'", "planted: f'{path / what}: planted'"],
    ),
    (
        "a loop target over Path-bound items",
        "data/tune/util.py",
        (
            "def planted(*paths: Path) -> None:\n"
            "    for path in paths:\n"
            '        raise ValueError(f"{path}: planted")\n'
        ),
        ["planted: f'{path}: planted'", "planted: f'{path}: planted'"],
    ),
    (
        "a print of a Path",
        "data/audit/run.py",
        'def planted(out: Path) -> None:\n    print(f"{records_path(out)}: planted")\n',
        [
            "planted: f'{records_path(out)}: planted'",
            "planted: f'{records_path(out)}: planted'",
        ],
    ),
    (
        "a say of a record's text field",
        "data/audit/run.py",
        'def planted(options: Options) -> None:\n    say(f"{options.prompts.texts.opening}: planted")\n',
        [
            "planted: f'{options.prompts.texts.opening}: planted'",
            "planted: f'{options.prompts.texts.opening}: planted'",
            "planted: f'{options.prompts.texts.opening}: planted'",
        ],
    ),
    (
        "a dictionary key raised through a loop variable",
        "data/tune/util.py",
        (
            "def planted(path: Path) -> None:\n"
            '    problems = {f"{path}: planted": True}\n'
            "    for problem in problems:\n"
            "        raise ValueError(problem)\n"
        ),
        ["planted: problem", "planted: f'{path}: planted'"],
    ),
    (
        "a str of a Path handed to a where parameter",
        "data/tune/util.py",
        'def planted(path: Path) -> None:\n    document_of(b"{}", str(path))\n',
        ["planted: str(path)"],
    ),
    (
        "a str.format over a Path",
        "data/tune/util.py",
        "def planted(path: Path) -> None:\n    raise ValueError('{}: planted'.format(path))\n",
        [
            "planted: '{}: planted'.format(path)",
            "planted: '{}: planted'.format(path)",
        ],
    ),
    (
        "an argparse error over a resolved argument",
        "data/audit/cli.py",
        (
            "def planted(args: argparse.Namespace, out: Path) -> None:\n"
            '    args.command.error(f"{out.resolve()}: planted")\n'
        ),
        [
            "planted: f'{out.resolve()}: planted'",
            "planted: f'{out.resolve()}: planted'",
        ],
    ),
    (
        "a .name off a record",
        "data/tune/frame.py",
        'def planted(file: CandidateFile) -> None:\n    raise ValueError(f"{file.name}: planted")\n',
        ["planted: f'{file.name}: planted'", "planted: f'{file.name}: planted'"],
    ),
    (
        "a record dumped whole",
        "data/audit/run.py",
        "def planted(turn: Turn) -> None:\n    raise ValueError(turn.model_dump_json())\n",
        ["planted: turn.model_dump_json()"],
    ),
    (
        "a mapping's key looped into a line",
        "data/tune/round/validate.py",
        'def planted(tags: Tags) -> None:\n    for place in tags.clauses:\n        print(f"{place}: planted")\n',
        ["planted: f'{place}: planted'", "planted: f'{place}: planted'"],
    ),
    (
        "a word_place of a record's field",
        "data/tune/frame.py",
        'def planted(file: CandidateFile) -> None:\n    raise ValueError(f"{word_place(file.name)}: planted")\n',
        [
            "planted: f'{word_place(file.name)}: planted'",
            "planted: f'{word_place(file.name)}: planted'",
        ],
    ),
    (
        "a model_validate outside the renderer's wrapper",
        "data/tune/frame.py",
        "def planted(document: dict) -> Loop:\n    return Loop.model_validate(document)\n",
        ["planted: Loop.model_validate(document) outside the renderer's wrapper"],
    ),
    (
        "an exception's string",
        "data/audit/run.py",
        'def planted(path: Path) -> None:\n    try:\n        path.read_bytes()\n    except OSError as error:\n        raise ValueError(f"{error}") from error\n',
        ["planted: f'{error}'", "planted: f'{error}'"],
    ),
    (
        "a record built from free text",
        "data/audit/report.py",
        'def planted(turn: Turn) -> MissingUnit:\n    return MissingUnit(session=turn.text, uuid="x")\n',
        ["planted: turn.text builds a record"],
    ),
    (
        "a helper's return printed",
        "data/audit/run.py",
        "def helper(path: Path) -> str:\n    return str(path)\n\n\ndef planted(path: Path) -> None:\n    print(helper(path))\n",
        ["planted: helper(path)"],
    ),
    (
        "a record built from a local bound to free text",
        "data/audit/report.py",
        'def planted(turn: Turn) -> MissingUnit:\n    text = turn.text\n    return MissingUnit(session=text, uuid="x")\n',
        ["planted: text builds a record"],
    ),
    (
        "a record built from free text in a helper",
        "data/audit/cover.py",
        "def planted(turn: Turn) -> Copy:\n    return Copy(session_id=turn.text)\n",
        ["planted: turn.text builds a record"],
    ),
    (
        "a caught builtin exception printed",
        "data/audit/cover.py",
        'def planted(path: Path) -> None:\n    try:\n        path.mkdir()\n    except FileExistsError as error:\n        print(f"{error}")\n',
        ["planted: f'{error}'", "planted: f'{error}'"],
    ),
    (
        "a record's dump printed past a validator on its free text",
        "data/audit/run.py",
        "from thirdviewbench.contracts.root import Profile\n\n\ndef planted(profile: Profile) -> None:\n    print(profile.model_dump_json())\n",
        ["planted: profile.model_dump_json()"],
    ),
    (
        "a record's dump printed",
        "data/audit/run.py",
        "def planted(turn: Turn) -> None:\n    print(turn.model_dump_json())\n",
        ["planted: turn.model_dump_json()"],
    ),
    (
        "a record's dump written to a file",
        "data/audit/run.py",
        'def planted(turn: Turn, sink: IO[str]) -> None:\n    sink.write(turn.model_dump_json() + "\\n")\n',
        ["planted: turn.model_dump_json() + '\\n'"],
    ),
    (
        "a mapping's keys widened from a record's free text and built into a record",
        "data/audit/report.py",
        (
            "def planted(turns: list[Turn]) -> MissingUnit:\n"
            "    seen: dict = {}\n"
            "    for turn in turns:\n"
            "        seen.setdefault(turn.text, {}).update(dict.fromkeys([turn.text]))\n"
            "    for key in seen:\n"
            '        return MissingUnit(session=key, uuid="x")\n'
            '    raise ValueError("none")\n'
        ),
        ["planted: key builds a record"],
    ),
    (
        "a bounded word handed to a Place",
        "data/tune/frame.py",
        'def planted(file: CandidateFile) -> None:\n    document_of(b"{}", file.name)\n',
        ["planted: file.name"],
    ),
    (
        "a Place built outside the renderer",
        "data/tune/util.py",
        "def planted(path: Path) -> None:\n    raise ValueError(Place(str(path)))\n",
        [
            "planted: Place(str(path))",
            "planted: Place(str(path)) outside the renderer",
        ],
    ),
    (
        "an ErrorLine built outside scrubbed, the route's line made after the needle check",
        "data/audit/chat.py",
        "def planted(error: APIStatusError) -> ErrorLine:\n    return ErrorLine(str(error.body))\n",
        ["planted: ErrorLine(str(error.body)) outside its maker"],
    ),
    (
        "a StopReason built outside stop_word, in another module of the scope",
        "data/audit/run.py",
        "def planted(turn: Turn) -> str:\n    return f'stop {StopReason(turn.text)}'\n",
        ["planted: StopReason(turn.text) outside its maker"],
    ),
    (
        "a planned file's path under the store in a plan line, where its place belongs",
        "pack/plan.py",
        (
            "def planted(node: str, item: Planned) -> str:\n"
            '    return f"{node}: {item.in_repository}: {item.size} byte(s)"\n'
        ),
        ["planted: f'{node}: {item.in_repository}: {item.size} byte(s)'"],
    ),
]


@pytest.mark.parametrize(
    ("module", "plant", "finding"),
    [plant[1:] for plant in PLANTS],
    ids=[plant[0] for plant in PLANTS],
)
def test_the_census_names_a_planted_leak_by_its_function_and_expression(
    module: str, plant: str, finding: list[str]
) -> None:
    """Each leak, planted as a function appended to its module, is the finding of that module, said once per sink it reaches, and the scope is otherwise clean."""

    sources = sources_of_the_scope()
    sources[module] = sources[module] + "\n\n" + plant

    assert census(sources) == {module: finding}


def test_an_argument_echoed_as_given_passes_off_any_root_and_a_path_handed_to_it_does_not() -> (
    None
):
    """The incident: a success line naming --out as the operator typed it, through the flags' as_given off a namespace attribute named out, was read as the path that name promises, the second pack module the census misfired on.

    as_given renders the typed spelling with a name under it, the renderer's Place, so it carries
    what its arguments carry and nothing of its receiver: a print of it off the namespace or off a
    typed GivenFolder passes, as .given does, and a path handed to it is the finding, as a Path
    parameter printed whole is.
    """

    echoed = (
        "import argparse\n"
        "from thirdviewbench.arguments import GivenFolder\n"
        "def read(args: argparse.Namespace, out: GivenFolder, number: int) -> None:\n"
        "    print(f\"{args.out.as_given('rows.parquet')}: {number} row(s)\")\n"
        "    print(f\"{out.as_given('rows.parquet')}: {number} row(s)\")\n"
        '    print(f"under {args.out.given}: {number} row(s)")\n'
    )
    handed = (
        "import argparse\n"
        "from pathlib import Path\n"
        "def read(args: argparse.Namespace, path: Path) -> None:\n"
        '    print(f"{args.out.as_given(str(path))}: planted")\n'
    )

    assert census({"echoed.py": echoed}) == {}
    assert census({"handed.py": handed}) == {
        "handed.py": [
            "read: f'{args.out.as_given(str(path))}: planted'",
            "read: f'{args.out.as_given(str(path))}: planted'",
        ]
    }


def test_the_name_and_the_stem_pass_off_a_path_alone() -> None:
    """A raise over .name or .stem off a Path-bound name, a position or a figure is no finding; the same off .parent, off a record, over a str() or over the Path itself is."""

    clean = (
        "from pathlib import Path\n"
        "def read(path: Path, number: int) -> None:\n"
        '    raise ValueError(f"{path.name}:{number}: {path.stem} is not a figure")\n'
    )
    folder = (
        "from pathlib import Path\n"
        "def read(path: Path) -> None:\n"
        '    raise ValueError(f"{path.parent.name}: under the folder")\n'
    )
    record = (
        "from thirdviewbench.contracts.tune.inputs import CandidateFile\n"
        "def read(file: CandidateFile) -> None:\n"
        '    raise ValueError(f"{file.name}: the record\'s own text")\n'
    )

    assert census({"clean.py": clean}) == {}
    assert census({"folder.py": folder}) == {
        "folder.py": [
            "read: f'{path.parent.name}: under the folder'",
            "read: f'{path.parent.name}: under the folder'",
        ]
    }
    assert census({"record.py": record}) == {
        "record.py": [
            'read: f"{file.name}: the record\'s own text"',
            'read: f"{file.name}: the record\'s own text"',
        ]
    }


def test_a_given_folder_is_a_path_and_its_given_text_is_not() -> None:
    """The flags' GivenFolder carries the text as given, which a line may name, beside the path, which it may not: the census keeps the two apart by the field."""

    assert GivenFolder._fields == ("given", "path")
    assert "given" not in TEXT_ATTRS and "path" in PATH_NAMES


def test_the_place_is_made_in_the_renderer_alone() -> None:
    """The renderer's module may build a Place; a copy of it under another name may not: the census says so for the copy and not for the original."""

    renderer = (SOURCE / PLACE_HOME).read_text(encoding="utf-8")

    found = census({PLACE_HOME: renderer, "elsewhere.py": renderer})
    built = [
        line for line in found.get("elsewhere.py", []) if "outside the renderer" in line
    ]

    assert not any("outside the renderer" in line for line in found.get(PLACE_HOME, []))
    assert len(built) >= 6


def read_kinds(source: str, function: str) -> Callable[[str], Kind]:
    """The kinds of expressions inside `function` of `source`, for a test that asks about one."""

    tree = ast.parse(source)
    module = module_of("", tree)
    scope = Scope({}, Known(set()), module)
    node = next(f for f in functions_in(tree) if f.name == function)
    bound_in(node.body, function_seed(node, {}, module.aliases), scope)

    return lambda text: scope.kind_of(ast.parse(text, mode="eval").body)


def test_a_known_records_fields_are_read_by_their_own_types() -> None:
    """Inside a function whose parameter is a GateVerdict, a count is clean, a candidate's name text, a pinned path a path, and a loop over a selection's entries binds each to its record."""

    source = (
        "from thirdviewbench.contracts.tune.gate import GateVerdict, Selection\n"
        "def read(verdict: GateVerdict, selection: Selection) -> None:\n"
        "    for entry in selection.candidates:\n"
        "        pass\n"
    )

    kind = read_kinds(source, "read")

    assert kind("verdict.reading.candidate_val.val.units") is None
    assert kind("verdict.candidate.name") == "bounded"
    assert kind("verdict.incumbent_pinned.path") == "path"
    assert kind("entry.candidate.name") == "bounded"
    assert kind("entry.tune.score") is None


def with_field(
    monkeypatch: pytest.MonkeyPatch,
    model: type[BaseModel],
    name: str,
    annotation: object,
) -> None:
    """A record's field annotated otherwise for one test, as a copy of the contract with that shape would read: the census reads a record's fields as its class holds them."""

    monkeypatch.setitem(
        model.__pydantic_fields__, name, FieldInfo.from_annotation(annotation)
    )


def sorted_census(sources: dict[str, str]) -> dict[str, list[str]]:
    """The census's findings per module, each module's sorted, for a pin over more than one."""

    return {module: sorted(found) for module, found in census(sources).items()}


def test_a_records_mapping_keys_loosened_to_text_reach_the_reports_rows_and_the_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chosen.probabilities as a mapping from plain text: its keys flow through the offered classes' setdefault chain into the classes choice_report builds its rows from, and the record's dump the tally writes carries them; both named, nothing else."""

    with_field(monkeypatch, Chosen, "probabilities", dict[str, float])
    sources = sources_of_the_scope()

    assert sorted_census(sources) == {
        "data/audit/report.py": ["questions_of: classes builds a record"],
        "data/audit/run.py": ["record: record.model_dump_json() + '\\n'"],
    }


def test_a_measured_leaf_loosened_to_text_reaches_the_reports_rows_and_both_dumps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measured.leaves as a list of plain text: a leaf's name is built into the report's rows, and the counts' dump, printed by the command and written by the run, carries it."""

    with_field(monkeypatch, Measured, "leaves", list[str])
    sources = sources_of_the_scope()

    assert sorted_census(sources) == {
        "data/audit/cli.py": ["run_audit: result.model_dump_json(indent=2)"],
        "data/audit/report.py": [
            "questions_of: name builds a record",
            "questions_of: name builds a record",
        ],
        "data/audit/run.py": ["audit: counts.model_dump_json(indent=2) + '\\n'"],
    }


def test_a_planted_free_text_field_filled_from_a_turn_is_found_at_the_construction_and_the_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An AuditRecord with a planted str field, filled from unit.turn.text where record_of builds the record: the construction is named, and so is the tally's write of the record's dump, a persisted record a sink over its free text as a printed one is."""

    with_field(monkeypatch, AuditRecord, "planted", str)
    sources = sources_of_the_scope()
    line = "        timestamp=unit.turn.timestamp,\n"
    assert sources["data/audit/run.py"].count(line) == 1
    sources["data/audit/run.py"] = sources["data/audit/run.py"].replace(
        line, line + "        planted=unit.turn.text,\n"
    )

    assert sorted_census(sources) == {
        "data/audit/run.py": [
            "record: record.model_dump_json() + '\\n'",
            "record_of: unit.turn.text builds a record",
        ],
    }


def test_a_planted_free_text_field_on_the_counts_is_found_at_the_commands_print_and_the_runs_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counts with a planted str field: the command's print of the run's result, a conditional over the plan and the counts, and the run's write of counts.json are both named; the plan's branch alone would hide the counts'."""

    with_field(monkeypatch, Counts, "planted", str)
    sources = sources_of_the_scope()

    assert sorted_census(sources) == {
        "data/audit/cli.py": ["run_audit: result.model_dump_json(indent=2)"],
        "data/audit/run.py": ["audit: counts.model_dump_json(indent=2) + '\\n'"],
    }


def test_a_call_reads_the_modules_own_function_before_a_namesake_of_another_module() -> (
    None
):
    """Two modules each defining spread_of, one returning records and one a figure: the figure's module says its own spread_of in a line with nothing to find, the records' module is found."""

    sources = {
        "a.py": (
            "from thirdviewbench.contracts.sessions import Turn\n"
            "def spread_of(turns: list[Turn]) -> list[Turn]:\n"
            "    return turns\n"
            "def say_a(turns: list[Turn]) -> None:\n"
            "    print(f'{spread_of(turns)}')\n"
        ),
        "b.py": (
            "def spread_of(figures: list[float]) -> float:\n"
            "    return max(figures) - min(figures)\n"
            "def say_b(figures: list[float]) -> None:\n"
            "    print(f'{spread_of(figures)}')\n"
        ),
    }

    assert census(sources) == {
        "a.py": ["say_a: f'{spread_of(turns)}'", "say_a: f'{spread_of(turns)}'"]
    }


def test_a_modules_type_alias_is_read_through_its_own_imports() -> None:
    """A module importing the calibration's Unit and aliasing a pair of it with a record: a loop over the alias reads unit.choices by the calibration's own type, a bounded class name, never by the field's name as text as the walk's namesake Unit would."""

    source = (
        "from collections.abc import Sequence\n"
        "from thirdviewbench.contracts.audit import AuditRecord\n"
        "from thirdviewbench.contracts.calibration import Unit\n"
        "type Covered = tuple[Unit, AuditRecord]\n"
        "def read(covered: Sequence[Covered]) -> None:\n"
        "    for unit, record in covered:\n"
        "        pass\n"
    )

    kind = read_kinds(source, "read")

    assert kind("unit.choices['q']") == "bounded"
    assert kind("record.find.answers['q'].choice") == "bounded"


def test_a_conditional_is_read_by_its_worse_branch() -> None:
    """A name bound to one of two records by a flag: its dump is text when either record keeps free text, nothing when neither does."""

    source = (
        "from thirdviewbench.contracts.audit import Chosen\n"
        "from thirdviewbench.contracts.sessions import Turn\n"
        "def read(flag: bool, turn: Turn, chosen: Chosen) -> None:\n"
        "    either = chosen if flag else turn\n"
        "    only = chosen if flag else chosen\n"
    )

    kind = read_kinds(source, "read")

    assert kind("either.model_dump_json()") == "text"
    assert kind("only.model_dump_json()") is None


def test_a_local_mapping_widened_in_place_carries_the_keys_it_took() -> None:
    """A local annotated as a mapping and widened by |= from a record's text, then read back through dict() and list(): its keys are text; a mapping's keys are values too."""

    source = (
        "from thirdviewbench.contracts.sessions import Turn\n"
        "def read(turns: list[Turn]) -> None:\n"
        "    seen: dict[str, None] = {}\n"
        "    for turn in turns:\n"
        "        seen |= {turn.text: None}\n"
    )

    kind = read_kinds(source, "read")

    assert kind("list(seen)[0]") == "text"
    assert kind("list(dict(seen))[0]") == "text"


def test_the_rule_name_figure_is_the_fields_own_pattern() -> None:
    """RULE_NAME is the pattern RuleName constrains a field to, so the figure list and the contract cannot drift apart."""

    assert patterns_in(typing.get_args(RuleName)[1:]) == {RULE_NAME}


def test_a_record_kept_in_a_subpackage_of_the_contracts_is_read_as_a_flat_modules_is() -> (
    None
):
    """A record kept in a subpackage is read by name as one in a flat module is, and a PEP 604 union among its aliases is collected.

    The contracts modules are read through every module under them; the package's own namespace,
    the control, binds no model.
    """

    package = contracts_modules(("survey",))[0]
    assert not any(
        isinstance(value, type) and issubclass(value, BaseModel)
        for value in vars(package).values()
    )
    assert (
        record_models(("survey",))["RunSummary"].__module__
        == f"{package.__name__}.summary"
    )
    # typing.Union is types.UnionType from CPython 3.14, so a PEP 604 alias is collected under the one spelling.
    assert typing.get_origin(aliases(("survey",))["FieldFilter"]) is typing.Union

"""The refusal of a file a command reads: said by the file, the problem's place and its kind, never by the file's text or the operator's."""

import importlib
import os
import pkgutil
from collections.abc import Iterator
from functools import cache
from types import ModuleType

from pydantic import BaseModel, ValidationError

from thirdviewbench.contracts.refusal import (
    RefusalError,
    RuleError,
    every_problem,
    is_model,
    is_number,
    named_kind,
)


class FileRefusalError(ValueError):
    """A file outside what a reader takes, named by its path or its fixed name, the place of the problem and the kind.

    The message carries no text of the file and no value the operator typed beyond the path, so a
    command may print it whole; a built-in ValueError gives no such word, so a command prints a
    built-in's kind alone.
    """


def errno_words(number: int) -> str:
    """The system's words for an errno, the closed table no path enters: what every line of the Python side says an OS error's kind by, and, emitted into generated/ by the contracts, what every worker says it by."""

    return os.strerror(number)


class StatRefusedError(OSError):
    """A stat the system refused, said by the errno's words alone: its text, its args, its repr and a traceback carry the kind and never the system's strerror or the path.

    The system's filename stays on the error as an attribute alone, for a handler that names a
    place by the path's given spelling; no rendering of the error reads it.

    Attributes:
        kind: the words the error was worded with, what why() and os_words() say of it too.
    """

    def __init__(self, error: OSError) -> None:
        self.kind = why(error)
        super().__init__(error.errno or 0, self.kind)
        self.filename = error.filename
        self.filename2 = error.filename2

    def __str__(self) -> str:
        return self.kind


class NotRegularFileError(OSError):
    """What is at a path is no regular file, a FIFO or a device among them, which a plain read waits on or never ends: said by the kind alone, never the path.

    Attributes:
        kind: the words the error is said by, what why() and os_words() say of it too.
    """

    kind = "not a regular file"

    def __init__(self) -> None:
        super().__init__(0, self.kind)

    def __str__(self) -> str:
        return self.kind


def why(error: OSError) -> str:
    """An OS error's kind alone: the words a StatRefusedError or a NotRegularFileError was worded with, else the system's words for its errno, a closed table no path enters.

    Never the error's own strerror, which a library may fill with a path, and never an attribute
    of a foreign error, which a library may fill the same way; the error's class when it carries
    no errno.
    """

    if isinstance(error, (StatRefusedError, NotRegularFileError)):
        return error.kind

    if not error.errno:
        return type(error).__name__

    return errno_words(error.errno)


class PlacedError(OSError):
    """An OS error at a place a command's line may name: a flag's file as the operator gave it, or a fixed role, with the error's kind; never the error's own path, which may be one the command resolved, a link's target among them."""

    def __init__(self, place: str, error: OSError) -> None:
        super().__init__(error.errno or 0, why(error))
        self.place = place

    def __str__(self) -> str:
        return f"{self.place}: {self.strerror}"


def os_words(error: OSError) -> str:
    """An OS error as a command's line says it: its place and its kind when a placed_at() block raised it, else its kind alone; never the path the error names, which may be one the command resolved, a link's target among them."""

    if isinstance(error, PlacedError):
        return str(error)

    return why(error)


def causes(error: BaseException) -> Iterator[BaseException]:
    """The error, then what it was raised from or during, nearest first."""

    behind: BaseException | None = error
    while behind is not None:
        yield behind
        behind = behind.__cause__ or behind.__context__


def contract_modules() -> Iterator[ModuleType]:
    """Every module under thirdviewbench.contracts, imported once, the packages below it and their modules too.

    The one discovery of the contracts' namespaces: the renderer's registry and, through
    thirdviewbench.testing.namespaces, every census read it, so no walker reads the top level
    alone (a contract module may move into a package, as the survey's did). A package's own
    module is yielded with the rest; it declares no model.
    """

    from thirdviewbench import contracts

    for info in pkgutil.walk_packages(contracts.__path__, f"{contracts.__name__}."):
        yield importlib.import_module(info.name)


@cache
def contract_models() -> dict[str, type[BaseModel] | None]:
    """Every contract model by its class name, the name pydantic titles a report with, the modules of thirdviewbench.contracts imported once; a name two modules declare maps to None, since a title cannot tell them apart."""

    found: dict[str, type[BaseModel] | None] = {}
    for module in contract_modules():
        for name, value in vars(module).items():
            if not is_model(value) or value.__module__ != module.__name__:
                continue

            found[name] = None if name in found and found[name] is not value else value

    return found


# The words for an error's type under a shape the contracts do not declare, from the type alone: a slot takes the input's type
# name, a number from the error's context, or a RuleError's sentence; nothing else of the context, an expected value or a
# tag a validator wrote among it, reaches a line. Any other type prints UNSHAPED.
CLOSED_WORDS: dict[str, str] = {
    "missing": "is missing",
    "extra_forbidden": "is no field of the shape",
    "none_required": "is {given}, not None",
    "string_type": "is {given}, not str",
    "string_unicode": "is not valid Unicode",
    "int_type": "is {given}, not int",
    "int_parsing": "is no integer",
    "int_from_float": "is a number with a fraction, not int",
    "float_type": "is {given}, not float",
    "float_parsing": "is no number",
    "bool_type": "is {given}, not bool",
    "bool_parsing": "is no boolean",
    "list_type": "is {given}, not list",
    "tuple_type": "is {given}, not tuple",
    "set_type": "is {given}, not set",
    "dict_type": "is {given}, not dict",
    "model_type": "is {given}, not a mapping",
    "model_attributes_type": "is {given}, not a mapping",
    "string_too_short": "is shorter than {min_length}",
    "string_too_long": "is longer than {max_length}",
    "too_short": "holds fewer than {min_length}",
    "too_long": "holds more than {max_length}",
    "string_pattern_mismatch": "is outside its pattern",
    "literal_error": "is none of the literal's values",
    "enum": "is none of the enum's members",
    "union_tag_invalid": "the tag is none of the union's",
    "union_tag_not_found": "the tag is missing",
    "value_error": "{reason}",
    "recursion_depth_exceeded": "is nested too deep",
}

# What a line says of an error whose type the closed table does not list, or whose slot the context cannot fill: a fixed phrase, never pydantic's message, which is composed over the input.
UNSHAPED = "outside the shape"


def closed_place(loc: tuple[int | str, ...]) -> str:
    """A report's location under a shape the contracts do not declare, failing closed: every part as `a key`, an index among them, since nothing says whether a part is a declared name, a key the input wrote or a position worth printing."""

    return ".".join("a key" for _ in loc)


def closed_words(problem: dict[str, object]) -> str:
    """An error's words under a shape the contracts do not declare, from its type alone.

    The closed table's sentence with its slots filled from the input's type name, the context's
    numbers and a rule's listed sentence, never another word of the context, which an undeclared
    model's validator fills with its own; UNSHAPED where the type is unlisted or a slot has no value.
    """

    template = CLOSED_WORDS.get(str(problem["type"]), UNSHAPED)
    context = problem.get("ctx") or {}
    if not isinstance(context, dict):
        context = {}
    values: dict[str, object] = {"given": type(problem.get("input")).__name__}
    values.update(
        (key, value)
        for key, value in context.items()
        if key in ("min_length", "max_length") and is_number(value)
    )
    rule = next((v for v in context.values() if isinstance(v, RuleError)), None)
    if rule is not None:
        values["reason"] = str(rule)

    try:
        return template.format_map(values)
    except KeyError:
        return UNSHAPED


def collapsed(
    report: ValidationError,
    model: type[BaseModel] | None = None,
    document: object = None,
) -> str:
    """A pydantic report as one line: the model, then each problem's place and its words, never the input the report echoes nor its documentation line.

    The place is walked by the contract's shape, the model given or the contract model the report's
    title names when one model alone bears that name: a declared field prints by its name, the
    code's own word, an index by its number, and a key of a typed mapping by its position among the
    keys when the document is at hand, else as `a key`. A report of a shape the contracts do not
    declare, a title two models share among them, prints every part as `a key` and its words from
    the error's type alone: pydantic's message, composed over the input, never reaches a line.
    """

    shape = model if model is not None else contract_models().get(report.title)
    if shape is not None:
        return f"{report.title}: {'; '.join(every_problem(report, document, shape))}"

    problems = []
    for problem in report.errors():
        place = closed_place(tuple(problem["loc"]))
        words = closed_words(dict(problem))
        problems.append(": ".join(part for part in (place, words) if part))

    return f"{report.title}: {'; '.join(problems)}"


def by_contract(refusal: RefusalError) -> str:
    """A refusal re-said by its contract: the model's name, then every problem on the one line as the refusal rendered them, under the naming the validation took, the same in the process that read the record and restored past a worker boundary."""

    return f"{refusal.model.__name__}: {'; '.join(refusal.problems())}"


def refused_detail(error: RefusalError) -> str:
    """A refusal as a command's line says it, before or past a worker boundary alike: the record's kind, the first problem's place as located, a key by its position, and its kind by name, a rule's by its listed words.

    refused_record() joins the report's location as it is, which names a key by its text, and
    reads the report, which a refusal restored past a boundary no longer carries; this reads the
    place and the kinds the refusal keeps on both sides.
    """

    kind, reason = error.kinds()[0]
    if reason is not None:
        words = error.problems()[0].removeprefix(f"{error.place}: ")
    else:
        words = named_kind(kind)

    return ": ".join(
        part for part in (error.model.__name__, error.place, words) if part
    )


def one_line(error: BaseException) -> str:
    """A refusal's reason on one line, never a record's text and never a path.

    An OS error is said as os_words() says one, its place when a placed_at() block gave it one
    and the errno's kind, never its own path or strerror; a contract's refusal, whose line is its
    first problem by place and kind, stands as it is; behind another error, whose text holds the
    refusal's line or its report, it is re-said there by its contract, the model's name before
    every problem, from the lines it carries where it was restored past a worker boundary; a
    pydantic report anywhere else behind the error, which renders over several lines with the
    input echoed, is collapsed where its text stands; any lines left are joined by "; ".

    The refusal keeps its report as an attribute and never as its context, which refuse() takes
    off, so the report is read there.
    """

    if isinstance(error, OSError):
        return os_words(error)

    text = str(error)
    refusal = next((e for e in causes(error) if isinstance(e, RefusalError)), None)
    if refusal is not None:
        rendered = by_contract(refusal)
        if refusal.error is not None and str(refusal.error) in text:
            text = text.replace(str(refusal.error), rendered)
        elif refusal is not error:
            text = text.replace(str(refusal), rendered)
    else:
        report = next(
            (e for e in causes(error) if isinstance(e, ValidationError)), None
        )
        if report is not None:
            text = text.replace(str(report), collapsed(report))

    return "; ".join(line.strip() for line in text.splitlines() if line.strip())

"""The refusal census engine: every command-line refusal of a module that renders the text the operator supplied or a built-in exception's string, read from its syntax tree.

The guarantee a tree's census closes a gap of: every line that describes a refusal is a member of a
closed set of fixed words, a figure, or a position (a flag, a file's basename, a line), so no value
from argv, the environment or a file reaches stderr. The message of every refusal call is a string
literal, a module constant, or an f-string that interpolates neither the supplied text nor a name
bound by an except clause, except through the house's kind renderers; a parsed int or float figure,
a namespace attribute among them, stays allowed. The supplied text is held by position, whatever
its name: the first positional parameter of a function argparse is given as a type anywhere in the
tree, the one it passes, and every parameter of an error() override, argparse's own message, until
the body binds the name again, as the house's rewrite does. A name bound by an except clause over
the house's own refusal classes alone may be interpolated, since each of those names a place and a
kind by its contract and never a value.
"""

import ast
from collections.abc import Set as AbstractSet
from functools import cache
from pathlib import Path

# The public package, every module of which the public census reads and a --sources-dir tree's census reads for the types argparse is given.
PACKAGE = Path(__file__).resolve().parents[1]

# The receivers of the implicit first parameter a method is given, which no caller supplies.
RECEIVERS = {"self", "cls"}

# The renderers that say an exception's kind and never its text, which an f-string may call on a bound name.
KIND_RENDERERS = {"why", "stored_detail", "exit_kind", "unread_kind"}

# The folds: a call that folds a message's line breaks and renders nothing of its own, judged by its one argument.
FOLDS = {"one_line"}

# The house's own refusal classes, whose messages name a place and a kind by contract: a name bound over these alone may be rendered.
HOUSE = {
    "ArgumentTypeError",
    "BoundaryError",
    "BudgetError",
    "CalibrateError",
    "CodeError",
    "DoorError",
    "GitError",
    "GradeError",
    "InputError",
    "InputRefusalError",
    "JsonLineError",
    "OtherRunError",
    "FileRefusalError",
    "PlacedError",
    "RefusalError",
    "RegistryError",
    "StaleGeneratedError",
    "StartError",
    "StoppedError",
    "StoreError",
    "WorkerError",
    "WorkerShapeError",
}


def package_modules() -> list[Path]:
    """Every module of the public package, in path order: the public census's scope, found by the census itself, so a parser built through another module's helper is covered as the command modules are."""

    return sorted(PACKAGE.rglob("*.py"))


def names_of(node: ast.expr) -> set[str]:
    """The names an exception type expression spells: one, or each of a tuple."""

    parts = node.elts if isinstance(node, ast.Tuple) else [node]
    found = set()
    for part in parts:
        if isinstance(part, ast.Name):
            found.add(part.id)
        elif isinstance(part, ast.Attribute):
            found.add(part.attr)

    return found


def parameters_of(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """The names of the function's parameters, which a message may pass through as given."""

    arguments = function.args

    return {
        argument.arg
        for argument in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    }


def positional_of(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """The function's positional parameters in order, a method's receiver left out."""

    arguments = function.args

    return [
        argument.arg
        for argument in [*arguments.posonlyargs, *arguments.args]
        if argument.arg not in RECEIVERS
    ]


def registered_types(modules: list[Path]) -> set[str]:
    """The names argparse is given as a `type=` anywhere in `modules`: the functions it calls with the operator's text as their first argument."""

    found = set()
    for module in modules:
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            for keyword in node.keywords:
                if keyword.arg != "type":
                    continue
                if isinstance(keyword.value, ast.Name):
                    found.add(keyword.value.id)
                elif isinstance(keyword.value, ast.Attribute):
                    found.add(keyword.value.attr)

    return found


@cache
def package_types() -> frozenset[str]:
    """The functions argparse calls as types anywhere in the public package, registered in one module and defined in another as often as not, read once."""

    return frozenset(registered_types(package_modules()))


def rebound_in(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """The names the function's body binds again, which no longer hold the text as supplied: the house's own rewrite of argparse's message."""

    bound = set()
    for node in ast.walk(function):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AugAssign | ast.AnnAssign | ast.NamedExpr):
            targets = [node.target]
        bound.update(target.id for target in targets if isinstance(target, ast.Name))

    return bound


def supplied_of(
    function: ast.FunctionDef | ast.AsyncFunctionDef, types: AbstractSet[str]
) -> set[str]:
    """The parameters that hold the text as supplied: the first positional parameter of a function argparse is given as a type, whatever its name; every parameter of an error() override, argparse's message; neither once the body binds it again."""

    positional = positional_of(function)
    supplied: set[str] = set()
    if function.name == "error":
        supplied.update(positional)
    elif positional and function.name in types:
        supplied.add(positional[0])

    return supplied - rebound_in(function)


def house_handler(handler: ast.ExceptHandler) -> bool:
    """Whether every type the except clause catches is a house refusal class."""

    caught = names_of(handler.type) if handler.type is not None else set()

    return bool(caught) and caught <= HOUSE


def is_refusal_call(node: ast.Call) -> bool:
    """Whether the call builds a refusal: an ArgumentTypeError, or a parser's error()."""

    callee = node.func
    if isinstance(callee, ast.Name):
        return callee.id == "ArgumentTypeError"

    return isinstance(callee, ast.Attribute) and callee.attr in {
        "ArgumentTypeError",
        "error",
    }


def rendered_name(
    node: ast.expr, bound: dict[str, bool], supplied: set[str]
) -> str | None:
    """The forbidden name a formatted expression renders, or None: a supplied parameter, or a built-in exception's binding outside the kind renderers."""

    for inner in ast.walk(node):
        renderer = isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name)
        if renderer and inner.func.id in KIND_RENDERERS:
            return None

        if not isinstance(inner, ast.Name):
            continue

        if inner.id in supplied:
            return inner.id

        if inner.id in bound and not bound[inner.id]:
            return inner.id

    return None


def is_kind_rendering(message: ast.expr) -> bool:
    """Whether the message is one call of a kind renderer, which says an exception's kind and never its text."""

    return (
        isinstance(message, ast.Call)
        and isinstance(message.func, ast.Name)
        and message.func.id in KIND_RENDERERS
    )


def is_fold(message: ast.expr) -> bool:
    """Whether the message is one fold call: one positional argument and no keyword, the folded text to judge in its place."""

    return (
        isinstance(message, ast.Call)
        and isinstance(message.func, ast.Name)
        and message.func.id in FOLDS
        and len(message.args) == 1
        and not message.keywords
    )


def passes_as_given(
    message: ast.expr, parameters: set[str], supplied: set[str]
) -> bool:
    """Whether the message passes as given: a string literal, a parameter passed through that is not the supplied text, a module constant, or one call of a kind renderer.

    The supplied text is known by its position, whatever its name, so an uppercase name of it
    is no constant.
    """

    if isinstance(message, ast.Constant):
        return isinstance(message.value, str)

    if isinstance(message, ast.Name):
        if message.id in supplied:
            return False

        return message.id in parameters or message.id.isupper()

    return is_kind_rendering(message)


def fault_of(
    message: ast.expr, bound: dict[str, bool], parameters: set[str], supplied: set[str]
) -> str | None:
    """Why the refusal's message is outside the rule, or None: not a literal, a module constant, a parameter passed through, a kind renderer's call or an f-string, or an f-string rendering a forbidden name.

    A fold is judged by what it folds.
    """

    if is_fold(message):
        return fault_of(message.args[0], bound, parameters, supplied)

    if passes_as_given(message, parameters, supplied):
        return None

    if not isinstance(message, ast.JoinedStr):
        return "the message is no literal and no f-string"

    for part in message.values:
        if not isinstance(part, ast.FormattedValue):
            continue

        name = rendered_name(part.value, bound, supplied)
        if name is not None:
            return f"the f-string renders {name}"

    return None


def refusals_under(
    node: ast.AST, bound: dict[str, bool]
) -> list[tuple[ast.Call, dict[str, bool]]]:
    """Every refusal call under `node` with the except bindings in scope at it, an except clause's own name bound over its body alone."""

    found = []
    if isinstance(node, ast.ExceptHandler) and node.name is not None:
        bound = {**bound, node.name: house_handler(node)}

    if isinstance(node, ast.Call) and is_refusal_call(node) and node.args:
        found.append((node, bound))

    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
            continue

        found.extend(refusals_under(child, bound))

    return found


def census(module: Path, root: Path, types: AbstractSet[str]) -> list[str]:
    """Every refusal call of `module` outside the rule, each by its path under `root`, line and fault; `types` the names argparse is given as types, the public package's and a tree's own together for a module of a --sources-dir tree."""

    tree = ast.parse(module.read_text(encoding="utf-8"))
    findings = []
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            continue

        parameters = parameters_of(function)
        supplied = supplied_of(function, types)
        for node, bound in refusals_under(function, {}):
            fault = fault_of(node.args[0], bound, parameters, supplied)
            if fault is not None:
                findings.append(f"{module.relative_to(root)}:{node.lineno}: {fault}")

    return findings

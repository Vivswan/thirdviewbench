"""Tests of util.py: the refusal's one formatting place, the probe's kinds, and the census that every touch of an input across the kit sits inside the probe in util.py and that every refusal of chunk.py, merge.py and panel.py puts no path into words."""

import argparse
import ast
import os
import signal
from pathlib import Path
from types import ModuleType

import pytest

from thirdviewbench.data.tune.labeling import chunk, merge, panel, util
from thirdviewbench.data.tune.labeling.util import (
    BatchUnit,
    GivenFile,
    Input,
    InputRefusalError,
    existing_file,
    given,
    parsed,
    read_input,
)
from thirdviewbench.readers.json_text import LONG_INTEGER, NESTED, NESTING

# The modules whose raises the taint rule reads; util.py is the formatting place, its words the renderer's and the system's.
TAINT_MODULES = (chunk, merge, panel)

# The modules whose every touch of an input the primitive rule reads, util.py among them.
KIT_MODULES = (chunk, merge, panel, util)

# What a raise may construct: the refusal by its two makers, main's exit, and a contract rule inside a model.
ALLOWED_RAISES = (
    "InputRefusalError.at(",
    "InputRefusalError.under(",
    "SystemExit(",
    "RuleError(",
)

# The calls whose result is a path or its text, so a name bound from one is Path-bound.
PATH_MAKERS = ("Path", "str", "repr", "format", "fspath")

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

# The attributes that hand a path on whatever their root, an Input's file among them.
PATH_ATTRS = ("file", "path")

# The two attributes that take the folder off a path: the one way a Path-bound name reaches a message.
SAFE_PARTS = ("name", "stem")

# The iterables that pass a Path-bound iterable's items on to a loop's target.
PASS_THROUGH = ("enumerate", "zip", "sorted", "reversed", "list", "tuple", "set")

# The filesystem, decoder and validator names, the folder step and the file writes among them, whose every call sits inside util's probed block.
PRIMITIVES = (
    "open",
    "read_text",
    "read_bytes",
    "regular_bytes",
    "write_text",
    "write_bytes",
    "read_json",
    "is_file",
    "exists",
    "found_at",
    "is_there",
    "is_file_at",
    "is_folder_at",
    "is_link_at",
    "resolve",
    "iterdir",
    "loads",
    "load",
    "mkdir",
    "model_validate",
    "model_validate_json",
    "validate_python",
    "validate_json",
    "validate_strings",
)

# The readers' planted leaks: the module, the line to plant after, the plant, and the words the census must say.
PLANTS = [
    (
        "the shared regular-file read outside util",
        chunk,
        "    source = read_input(template)\n",
        "    regular_bytes(template)\n",
        "module: calls regular_bytes outside util",
    ),
    (
        "the shared regular-file read outside the probe's block",
        util,
        "    return Input(file, data, digest(data), text)\n",
        '    regular_bytes(Path("x"))\n',
        "util: calls regular_bytes outside probed",
    ),
    (
        "a given-file parameter formatted whole",
        chunk,
        "    source = read_input(template)\n",
        '    raise InputRefusalError.at(template, f"bad {template}")\n',
        "pinned_template: template",
    ),
    (
        "a loop variable bound to a Path",
        merge,
        "        family = path.stem\n",
        '        raise InputRefusalError.at(path, f"bad {path}")\n',
        "family_paths: path",
    ),
    (
        "a loop variable bound to a Path, refused through the helper",
        merge,
        "        family = path.stem\n",
        '        refuse(InputRefusalError.at(path, f"bad {path}"))\n',
        "family_paths: path",
    ),
    (
        "a str() wrapper",
        chunk,
        "    source = read_input(template)\n",
        '    raise InputRefusalError.at(template, f"{str(template)}")\n',
        "pinned_template: str(template)",
    ),
    (
        "a pre-bound local",
        chunk,
        "    source = read_input(template)\n",
        '    msg = f"{template}: bad"\n    raise InputRefusalError.at(template, msg)\n',
        "pinned_template: msg",
    ),
    (
        "a raise inside a class body",
        merge,
        "    rows: tuple[FamilyRow, ...]\n",
        '    raise ValueError("planted")\n',
        "Votes: ValueError",
    ),
    (
        "a nested def using the outer scope's Path",
        merge,
        "        family = path.stem\n",
        '        def inner() -> None:\n            raise InputRefusalError.at(path, f"bad {path}")\n\n        inner()\n',
        "inner: path",
    ),
    (
        "a str() wrapper as the fault keyword",
        chunk,
        "    source = read_input(template)\n",
        "    raise InputRefusalError.at(template, fault=str(template))\n",
        "pinned_template: str(template)",
    ),
    (
        "a pre-bound local as the fault keyword",
        chunk,
        "    source = read_input(template)\n",
        '    msg = f"{template}: bad"\n    raise InputRefusalError.at(template, fault=msg)\n',
        "pinned_template: msg",
    ),
    (
        "an open() on the template outside util",
        chunk,
        "    source = read_input(template)\n",
        "    template.open()\n",
        "module: calls template.open outside util",
    ),
    (
        "a format() over the path on a literal receiver",
        chunk,
        "    source = read_input(template)\n",
        "    raise InputRefusalError.at(template, f\"{'{}'.format(template)}\")\n",
        "pinned_template: '{}'.format(template)",
    ),
    (
        "a path inside a dict comprehension",
        merge,
        "        family = path.stem\n",
        '        raise InputRefusalError.at(path, f"{ {name: path for name in by_family} }")\n',
        "family_paths: {name: path for name in by_family}",
    ),
    (
        "a bare raise inside an except",
        merge,
        "        family = path.stem\n",
        "        try:\n            by_family.get(family)\n        except KeyError:\n            raise\n",
        "family_paths: bare raise",
    ),
    (
        "a len() over a str() of the path",
        chunk,
        "    source = read_input(template)\n",
        '    raise InputRefusalError.at(template, f"{len(str(template))}")\n',
        "pinned_template: len(str(template))",
    ),
    (
        "a read inside the probe's own with item",
        util,
        "    with probed(file):\n        data = regular_bytes(file.path)\n",
        '    with probed(Path("x").read_bytes()):\n        pass\n',
        "util: calls Path('x').read_bytes outside probed",
    ),
    (
        "a direct write of an output",
        chunk,
        "        write_file(chunk_path, data)\n",
        "        chunk_path.write_bytes(data)\n",
        "module: calls chunk_path.write_bytes outside util",
    ),
    (
        "the resolved path as the file a refusal names",
        merge,
        "    for index, leaf in enumerate(row.leaves):\n",
        '        raise InputRefusalError.at(source.file.path, "planted")\n',
        "require_within: the file source.file.path",
    ),
    (
        "the resolved path's name as the file a refusal names",
        merge,
        "    for index, leaf in enumerate(row.leaves):\n",
        '        raise InputRefusalError.at(source.file.path.name, "planted")\n',
        "require_within: the file source.file.path.name",
    ),
]


# The annotations that bind a name to a path: Path itself, and the given-file value, whose resolved path a format of it would carry.
PATH_BOUND = ("Path", "GivenFile")


def mentions_path(annotation: ast.expr | None) -> bool:
    """Whether an annotation binds a path anywhere in it: Path or GivenFile themselves, Path | None, list[Path], dict[str, GivenFile]."""

    return annotation is not None and any(
        name in ast.unparse(annotation) for name in PATH_BOUND
    )


def inner_parts(node: ast.AST) -> list[ast.expr]:
    """The expressions a container expression is made of: an f-string's interpolations, a subscript's value, a literal's items, a conditional's branches, a comprehension's made parts and iterables; none for a leaf."""

    if isinstance(node, ast.JoinedStr):
        return [
            part.value for part in node.values if isinstance(part, ast.FormattedValue)
        ]

    if isinstance(node, ast.Subscript):
        return [node.value]

    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return list(node.elts)

    if isinstance(node, ast.IfExp):
        return [node.body, node.orelse]

    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        made = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        return [*made, *(generator.iter for generator in node.generators)]

    return []


# carries_call and carries are mutually recursive, so one of the two sits above its caller.
def carries_call(node: ast.Call, bound: set[str], makers: set[str]) -> bool:
    """Whether a call's result carries a path: a path maker or a Path-returning function by name, len() over one, a Path part by method, or any method whose receiver or arguments carry one."""

    arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
    over_one = any(carries(argument, bound, makers) for argument in arguments)
    if isinstance(node.func, ast.Name):
        made = node.func.id in PATH_MAKERS or node.func.id in makers
        return made or (node.func.id == "len" and over_one)

    if not isinstance(node.func, ast.Attribute):
        return False

    if node.func.attr in PATH_PARTS:
        return True

    return over_one or carries(node.func.value, bound, makers)


def carries(node: ast.AST, bound: set[str], makers: set[str]) -> bool:
    """Whether an expression carries a path: a Path-bound name, a path attribute, any other attribute of one but .name or .stem straight off it, a call as carries_call says, a / join off one, or a container holding one."""

    if isinstance(node, ast.Name):
        return node.id in bound

    if isinstance(node, ast.Attribute):
        if node.attr in PATH_ATTRS:
            return True

        safe = node.attr in SAFE_PARTS and isinstance(node.value, ast.Name)
        return not safe and carries(node.value, bound, makers)

    if isinstance(node, ast.Call):
        return carries_call(node, bound, makers)

    if isinstance(node, ast.BinOp):
        return isinstance(node.op, ast.Div) and carries(node.left, bound, makers)

    return any(carries(part, bound, makers) for part in inner_parts(node))


def passes_items(iterable: ast.expr, bound: set[str], makers: set[str]) -> bool:
    """Whether a loop over `iterable` binds its target to a path: the iterable carries one, or passes one through enumerate, zip or sorted."""

    passing = isinstance(iterable, ast.Call) and isinstance(iterable.func, ast.Name)
    if passing and iterable.func.id in PASS_THROUGH:
        return any(carries(argument, bound, makers) for argument in iterable.args)

    return carries(iterable, bound, makers)


def names_in(target: ast.AST) -> set[str]:
    """Every name a target binds: a name, a tuple's or list's names, a starred one's; none for a store into a subscript or an attribute."""

    if isinstance(target, ast.Name):
        return {target.id}

    if isinstance(target, (ast.Tuple, ast.List)):
        return {name for item in target.elts for name in names_in(item)}

    if isinstance(target, ast.Starred):
        return names_in(target.value)

    return set()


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


def path_bound(
    statements: list[ast.stmt], seed: set[str], makers: set[str]
) -> set[str]:
    """The names bound to a path within `statements`, from `seed` to a fixpoint: assigned from, annotated as, or looped over something that carries one."""

    bound = set(seed)
    grown = True
    while grown:
        grown = False
        for node in own_nodes(statements):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                annotated = isinstance(node, ast.AnnAssign) and mentions_path(
                    node.annotation
                )
                binds = annotated or (
                    node.value is not None and carries(node.value, bound, makers)
                )
            elif isinstance(node, (ast.For, ast.comprehension)):
                targets = [node.target]
                binds = passes_items(node.iter, bound, makers)
            else:
                continue

            names = {name for target in targets for name in names_in(target)}
            if binds and not names <= bound:
                bound |= names
                grown = True

    return bound


def function_bound(
    function: ast.FunctionDef, enclosing: set[str], makers: set[str]
) -> set[str]:
    """The Path-bound names inside `function`: its enclosing scope's, its parameters annotated with Path, and what its body binds from them."""

    arguments = function.args
    parameters = arguments.posonlyargs + arguments.args + arguments.kwonlyargs
    seed = enclosing | {
        parameter.arg for parameter in parameters if mentions_path(parameter.annotation)
    }

    return path_bound(function.body, seed, makers)


def refused_in(node: ast.AST) -> ast.expr | None:
    """The exception a call of refuse() raises, the helper every refusal raised from a caught exception goes through; None for any other node."""

    helper = (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "refuse"
    )

    return node.args[0] if helper and node.args else None


def raises_in(
    tree: ast.Module, makers: set[str]
) -> list[tuple[str, ast.expr | None, set[str]]]:
    """Every raise of the module, outright or through refuse(), as its exception (None for a bare raise) with the name of its function or class and the Path-bound names in force there, a nested function seeing its enclosing scope's."""

    module_bound = path_bound(tree.body, set(), makers)
    found: list[tuple[str, ast.expr | None, set[str]]] = []

    def visit(node: ast.AST, scope: str, bound: set[str]) -> None:
        for child in ast.iter_child_nodes(node):
            refused = refused_in(child)
            if isinstance(child, ast.FunctionDef):
                visit(child, child.name, function_bound(child, bound, makers))
            elif isinstance(child, ast.ClassDef):
                visit(child, child.name, bound)
            elif isinstance(child, ast.Raise):
                found.append((scope, child.exc, bound))
            elif refused is not None:
                found.append((scope, refused, bound))
            else:
                visit(child, scope, bound)

    visit(tree, "module", module_bound)

    return found


def message_faults(exception: ast.expr) -> list[str]:
    """What is wrong with the message of a refusal's call, the second argument or the fault keyword: a name or a call where a literal or an f-string belongs."""

    if not isinstance(exception, ast.Call):
        return []

    keyed = [keyword.value for keyword in exception.keywords if keyword.arg == "fault"]
    for message in [*exception.args[1:2], *keyed]:
        literal = isinstance(message, ast.Constant) and isinstance(message.value, str)
        if not literal and not isinstance(message, ast.JoinedStr):
            return [ast.unparse(message)]

    return []


def file_faults(exception: ast.expr) -> list[str]:
    """What is wrong with the file a refusal's call names, the first argument or the file keyword: a resolved path, which any `.path` in its attribute chain hands on, where the file as given belongs."""

    if not isinstance(exception, ast.Call):
        return []

    keyed = [keyword.value for keyword in exception.keywords if keyword.arg == "file"]
    for file in [*exception.args[:1], *keyed]:
        chain = file
        while isinstance(chain, ast.Attribute):
            if chain.attr == "path":
                return [f"the file {ast.unparse(file)}"]

            chain = chain.value

    return []


def interpolation_faults(
    exception: ast.expr, bound: set[str], makers: set[str]
) -> list[str]:
    """Every interpolation of an f-string under a raise that is a call but len() over clean names, or carries a path."""

    faults = []
    for part in ast.walk(exception):
        if not isinstance(part, ast.FormattedValue):
            continue

        value = part.value
        is_call = isinstance(value, ast.Call)
        is_len = is_call and isinstance(value.func, ast.Name) and value.func.id == "len"
        if (is_call and not is_len) or carries(value, bound, makers):
            faults.append(ast.unparse(value))

    return faults


def primitive_name(func: ast.expr) -> str | None:
    """The filesystem, decoder or validator name a call's function is, None for any other."""

    if isinstance(func, ast.Name) and func.id in PRIMITIVES:
        return func.id

    if isinstance(func, ast.Attribute) and func.attr in PRIMITIVES:
        return func.attr

    return None


def is_probed(expression: ast.expr) -> bool:
    """Whether a with item is the probe."""

    return isinstance(expression, ast.Call) and ast.unparse(expression.func).endswith(
        "probed"
    )


def primitive_faults(name: str, tree: ast.Module) -> list[str]:
    """Every call of a filesystem, decoder or validator name outside util.py, or inside it but outside a probed block's body, the block's own items outside it."""

    faults: list[str] = []

    def visit(node: ast.AST, inside: bool) -> None:
        if isinstance(node, ast.Call) and primitive_name(node.func) is not None:
            if name != "util":
                faults.append(f"module: calls {ast.unparse(node.func)} outside util")
            elif not inside:
                faults.append(f"util: calls {ast.unparse(node.func)} outside probed")

        if isinstance(node, ast.With):
            probing = any(is_probed(item.context_expr) for item in node.items)
            for item in node.items:
                visit(item, inside)
            for statement in node.body:
                visit(statement, inside or probing)
            return

        for child in ast.iter_child_nodes(node):
            visit(child, inside)

    visit(tree, False)

    return faults


def taint_faults(tree: ast.Module) -> list[str]:
    """Every way a module's raises break the taint rule: a bare raise, a raise that is not the refusal, a message that is a name or a call, an interpolation that is a call or carries a path, or a file named by its resolved path."""

    makers = {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and mentions_path(node.returns)
    }
    found: list[str] = []
    for scope, raised, bound in raises_in(tree, makers):
        if raised is None:
            found.append(f"{scope}: bare raise")
            continue

        exception = ast.unparse(raised)
        if not exception.startswith(ALLOWED_RAISES):
            found.append(f"{scope}: {exception.split('(')[0]}")
            continue

        if exception.startswith("InputRefusalError."):
            found.extend(f"{scope}: {fault}" for fault in message_faults(raised))
            found.extend(f"{scope}: {fault}" for fault in file_faults(raised))
        found.extend(
            f"{scope}: {fault}" for fault in interpolation_faults(raised, bound, makers)
        )

    return found


def short_name(module: ModuleType) -> str:
    """The module's own name, chunk, merge, panel or util."""

    return module.__name__.rsplit(".", 1)[-1]


def source_of(module: ModuleType) -> str:
    """The module's source text."""

    return Path(module.__file__).read_text(encoding="utf-8")


def violations(module: ModuleType, source: str) -> list[str]:
    """Every finding of both rules over `source` read as `module`."""

    tree = ast.parse(source)

    return primitive_faults(short_name(module), tree) + taint_faults(tree)


def test_a_refusal_names_the_file_alone_the_line_when_given_or_the_flag(
    tmp_path: Path,
) -> None:
    """InputRefusalError.at prints the file's name and its line, never its folder; .under prints the flag.

    existing_file refuses a missing path as `no such file` and a FIFO as `not a regular file`,
    each the same way as an argparse type error and at once, never waiting on a writer.
    """

    file = tmp_path / "deep" / "records.jsonl"

    assert (
        str(InputRefusalError.at(file, "no unit listed"))
        == "records.jsonl: no unit listed"
    )
    assert (
        str(InputRefusalError.at(file, "is listed twice", 7))
        == "records.jsonl:7: is listed twice"
    )
    assert (
        str(InputRefusalError.under("--families", "1 given")) == "--families: 1 given"
    )
    with pytest.raises(argparse.ArgumentTypeError) as caught:
        existing_file(str(file))
    assert str(caught.value) == "records.jsonl: no such file"

    fifo = tmp_path / "units.jsonl"
    os.mkfifo(fifo)

    def expired(_signum: int, _frame: object) -> None:
        raise TimeoutError("the argument's probe waited on the FIFO")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(1)
    try:
        with pytest.raises(argparse.ArgumentTypeError) as held:
            existing_file(str(fifo))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    assert str(held.value) == "units.jsonl: not a regular file"


def test_the_probe_turns_each_failure_kind_into_one_line_by_the_file_name(
    tmp_path: Path,
) -> None:
    """A missing file, a value past the parser's integer limit and a nesting past its depth each end in one refusal naming the file alone and the kind, never the text or the folder."""

    file = tmp_path / "deep" / "x.jsonl"
    digits = '{"session": ' + "1" * 4301 + "}"
    deep = "[" * (NESTING + 1)

    with pytest.raises(InputRefusalError) as missing:
        read_input(given(file))
    with pytest.raises(InputRefusalError) as limit:
        parsed(BatchUnit, Input(GivenFile(file.name, file), b"", "", digits))
    with pytest.raises(InputRefusalError) as nested:
        parsed(BatchUnit, Input(GivenFile(file.name, file), b"", "", deep))

    assert str(missing.value) == "x.jsonl: No such file or directory"
    assert str(limit.value) == f"x.jsonl: {LONG_INTEGER}"
    assert str(nested.value) == f"x.jsonl: {NESTED}"
    assert not any(
        str(tmp_path) in str(caught.value) for caught in (missing, limit, nested)
    )


@pytest.mark.parametrize("module", KIT_MODULES, ids=short_name)
def test_every_touch_of_an_input_sits_inside_the_probe_in_util(
    module: ModuleType,
) -> None:
    """Across the four modules no call of a filesystem, decoding, validating or writing name sits outside util.py, and inside util.py each sits inside a with probed block, so every failure of reading an input or writing an output is one refusal line."""

    assert primitive_faults(short_name(module), ast.parse(source_of(module))) == []


@pytest.mark.parametrize("module", TAINT_MODULES, ids=short_name)
def test_every_raise_of_the_kit_is_the_refusal_and_puts_no_path_into_words(
    module: ModuleType,
) -> None:
    """Under the taint rule every raise of the three modules is the refusal, main's exit or a contract rule, never bare, its message a literal or an f-string with no call but len() and no Path-bound name past .name or .stem.

    The file a refusal names is the one as given, never its resolved path.
    """

    assert taint_faults(ast.parse(source_of(module))) == []


@pytest.mark.parametrize(
    ("case", "module", "anchor", "plant", "words"),
    PLANTS,
    ids=lambda value: value if isinstance(value, str) and " " in value else None,
)
def test_the_census_turns_red_on_each_planted_leak(
    case: str, module: ModuleType, anchor: str, plant: str, words: str
) -> None:
    """The census is seen failing on its bug: each of the planted shapes, put into the module's source, is reported by its scope and its words."""

    source = source_of(module)
    assert source.count(anchor) == 1, case

    found = violations(module, source.replace(anchor, anchor + plant))

    assert words in found, (case, found)

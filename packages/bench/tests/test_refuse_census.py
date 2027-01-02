"""A census over the package's refusals raised from a caught exception: each goes through refuse(), under an except clause that names its cause classes, with a line that carries the cause's kind by name and never its text.

What would drift silently: a `raise ... from None` inside an except leaves the handled exception in
__context__, where a walker of the chain, a crash reporter or a test plugin reads a library's words
over the input, a path or a sentence of the file among them. refuse() takes the context off
(tests/test_refusal.py pins that); this census holds every raise inside an except body, and every
raise with a from-clause naming a bound exception or None, to the helper (a raise outside an except
body chaining a group it builds on the spot is a deliberate chain of the house's own). Around the helper, the except clause names declared cause
classes and never Exception or BaseException, so a cause no one named surfaces instead of being
worded as a refusal; and the helper's call renders the cause as its class's name, through a kind
renderer, or as an attribute that is a figure or a word of a library's closed set, never as its
str, its args, its filename or any text a library composed over the input. A cause that is a house
refusal names a place and a kind by its own contract, so a handler over house refusal classes alone
may re-say its words, as HouseRefusal.under() does. At a library boundary the clause names the
library's own classes and CONVERSION_FAULTS, the one tuple of the faults a library's conversion
raises through any boundary, declared once in the helper's home, never a hand list: a set
enumerated from the happy path let four conversions escape as tracebacks, then a recursion a
third time; the census holds every listed boundary to the tuple by its name. The limit stands: an
exception outside the tuple still propagates as a failure (an injected RuntimeError through every
boundary), and the declared set promises no clean traceback for a class outside it. The scope is
the tree's: every module under the package, every exception class it defines.
"""

import ast
import builtins
import sys
from pathlib import Path

import pytest

from thirdviewbench.workers import PACKAGE

SOURCE = PACKAGE / "src" / "thirdviewbench"

# The package's folder as a path under the bench member's root: what a module's path under that root carries before its path under the package.
PACKAGE_PREFIX = "src/thirdviewbench/"

# The modules censused: every module of the package.
MODULES = sorted(SOURCE.rglob("*.py"))

# The helper every refusal raised from a caught exception goes through, and its home, whose own raise inside the helper is the one with a from-clause.
HELPER = "refuse"
HELPER_HOME = "contracts/refusal.py"

# The mark of the house's own refusal classes, defined in the helper's home and imported everywhere else: a class over it is worded by the house wherever it is defined.
MARK = "HouseRefusal"

# The one raise an except body keeps outside the helper: a command's exit, which carries a code and a line already printed.
EXIT = "SystemExit"

# The one tuple of conversion faults a library boundary names beside its library's own classes, declared in the helper's home.
FAULTS = "CONVERSION_FAULTS"

# The classes the tuple covers, by name: a boundary names none of them by hand beside the tuple.
FAMILY = {
    "ValueError",
    "UnicodeError",
    "UnicodeDecodeError",
    "UnicodeEncodeError",
    "TypeError",
    "LookupError",
    "IndexError",
    "KeyError",
    "AttributeError",
    "ArithmeticError",
    "OverflowError",
    "ZeroDivisionError",
    "RecursionError",
}

# The library boundaries by module path: the library's classes named beside the tuple, and how many clauses stand on the tuple; a listed module keeps that count and names no family member by hand beside it.
BOUNDARIES: dict[str, tuple[frozenset[str], int]] = {
    "contracts/survey/tiers.py": (frozenset({"error", "Warning"}), 2),
    "data/store.py": (frozenset({"ArrowException"}), 1),
    "data/survey/sources/loader.py": (
        frozenset({"ImportError", "SyntaxError", "NameError", "error"}),
        1,
    ),
    "readers/strict_yaml.py": (frozenset(), 2),
    "data/survey/sources/formats/tar_zstd.py": (frozenset({"ArrowException"}), 1),
}

# The except clauses that name no cause class.
BROAD = {"Exception", "BaseException"}

# The builtins that turn a value into text in place: a cause under one is its text.
TEXT_MAKERS = {"str", "repr", "format", "ascii"}

# The attribute path that names a cause's class, as type(error).__name__ does.
CLASS_PARTS = {"__class__", "__name__"}

# The house refusal classes that take a cause whole and render it by its kind alone: pydantic's report by the contract's shape, an OS error by its errno.
WRAPPING = {"RefusalError", "PlacedError", "StatRefusedError"}

# The OS error classes an except clause names, whose one attribute a line may carry is the errno.
OS_ERRORS = {
    "OSError",
    "IOError",
    "EnvironmentError",
    "PermissionError",
    "FileNotFoundError",
    "FileExistsError",
    "IsADirectoryError",
    "NotADirectoryError",
    "InterruptedError",
    "TimeoutError",
    "BlockingIOError",
    "ChildProcessError",
    "ConnectionError",
    "BrokenPipeError",
    "ProcessLookupError",
}

# The attributes of a cause a line may carry, by the class the except clause names: a figure, an errno, or a word of the library's closed set; an attribute under a class not listed, or under one of a tuple that is, is the cause's text.
FIGURES: dict[str, frozenset[str]] = {
    **dict.fromkeys(OS_ERRORS, frozenset({"errno"})),
    "UnicodeError": frozenset({"start", "end", "reason"}),
    "UnicodeDecodeError": frozenset({"start", "end", "reason"}),
    "UnicodeEncodeError": frozenset({"start", "end", "reason"}),
    "JSONDecodeError": frozenset({"pos", "lineno", "colno"}),
    "CalledProcessError": frozenset({"returncode"}),
    "ValidationError": frozenset({"title"}),
}

# Every exception class Python itself defines, by name: a house class built over these alone, or over other such house classes, is worded by the house.
BUILTIN_EXCEPTIONS = frozenset(
    name
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException)
)


def names_of(node: ast.expr | None) -> set[str]:
    """The names an exception type expression spells: one, each of a tuple, none for a bare except; any other expression as written, so it matches no class."""

    if node is None:
        return set()

    parts = node.elts if isinstance(node, ast.Tuple) else [node]
    found = set()
    for part in parts:
        named = part.value if isinstance(part, ast.Starred) else part
        if isinstance(named, ast.Name):
            found.add(named.id)
        elif isinstance(named, ast.Attribute):
            found.add(named.attr)
        else:
            found.add(ast.unparse(named))

    return found


def house_worded(modules: list[Path]) -> frozenset[str]:
    """The classes whose words are the house's own.

    Every exception class the modules define over Python's own exception classes, over the
    house's mark or over other such classes. A class over a library's exception, whose words may
    quote the input, is none.
    """

    bases_by_name: dict[str, list[set[str]]] = {}
    for module in modules:
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef):
                bases = {name for base in node.bases for name in names_of(base)}
                bases_by_name.setdefault(node.name, []).append(bases)

    worded: set[str] = set()
    grown = True
    while grown:
        grown = False
        for name, definitions in bases_by_name.items():
            known = BUILTIN_EXCEPTIONS | worded | {MARK}
            if name not in worded and all(
                bases and bases <= known for bases in definitions
            ):
                worded.add(name)
                grown = True

    return frozenset(worded)


def is_exit(exc: ast.expr) -> bool:
    """Whether the raised expression is a SystemExit, called or bare."""

    callee = exc.func if isinstance(exc, ast.Call) else exc

    return isinstance(callee, ast.Name) and callee.id == EXIT


def is_helper_call(node: ast.AST) -> bool:
    """Whether the node calls the helper by its name."""

    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == HELPER
    )


def own_nodes(node: ast.AST) -> list[ast.AST]:
    """Every node under `node` in the same scope: a nested function, lambda or class is left to its own reading."""

    found = []
    pending = list(ast.iter_child_nodes(node))
    while pending:
        child = pending.pop()
        if isinstance(
            child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef
        ):
            continue

        found.append(child)
        pending.extend(ast.iter_child_nodes(child))

    return found


def refuses(handler: ast.ExceptHandler) -> bool:
    """Whether the handler's body, nested handlers included, calls the helper or raises anything but an exit."""

    for node in own_nodes(handler):
        if is_helper_call(node):
            return True

        if (
            isinstance(node, ast.Raise)
            and node.exc is not None
            and not is_exit(node.exc)
        ):
            return True

    return False


def raise_fault(node: ast.Raise, handlers: list[ast.ExceptHandler]) -> str | None:
    """Why the raise is outside the rule, or None.

    Inside an except body, or with a from-clause naming a bound exception or None, which the
    helper alone writes; a bare re-raise and an exit are no refusals, and a raise outside an
    except body whose from-clause builds its cause on the spot (a group of collected failures)
    is a deliberate chain of the house's own, outside the rule.
    """

    if node.exc is None or is_exit(node.exc):
        return None

    if handlers:
        return f"a raise inside an except body, not through {HELPER}()"

    if isinstance(node.cause, ast.Name | ast.Constant):
        return f"a raise with a from-clause, which {HELPER}() alone writes"

    return None


def text_uses(node: ast.AST, name: str, allowed: frozenset[str]) -> list[str]:
    """Every use of the bound cause in the expression that renders its text.

    The name itself, under a text maker or handed to a class other than a wrapping one, and any
    attribute but its class's name or one `allowed`; a cause handed to a function is that
    function's to render, and type() names its class.
    """

    if isinstance(node, ast.Call):
        callee = node.func
        head = None
        if isinstance(callee, ast.Name):
            head = callee.id
        elif isinstance(callee, ast.Attribute):
            head = callee.attr

        found = []
        rest: list[ast.AST] = [callee]
        for argument in [*node.args, *(keyword.value for keyword in node.keywords)]:
            if not (isinstance(argument, ast.Name) and argument.id == name):
                rest.append(argument)
            elif head in TEXT_MAKERS:
                found.append(f"renders {head}({name})")
            elif head is not None and head[:1].isupper() and head not in WRAPPING:
                found.append(f"hands {name} to {head}, whose line is its text")

        for part in rest:
            found.extend(text_uses(part, name, allowed))

        return found

    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id != name or node.attr in CLASS_PARTS or node.attr in allowed:
            return []

        return [f"renders {name}.{node.attr}"]

    if isinstance(node, ast.Name):
        return [f"renders {name}"] if node.id == name else []

    return [
        use
        for child in ast.iter_child_nodes(node)
        for use in text_uses(child, name, allowed)
    ]


def call_faults(
    call: ast.Call,
    handlers: list[ast.ExceptHandler],
    worded: frozenset[str],
) -> list[str]:
    """Why the helper's call is outside the rule: each rendering of a bound cause's text, under every handler in scope but one over house refusal classes alone."""

    faults = []
    arguments = [*call.args, *(keyword.value for keyword in call.keywords)]
    for handler in handlers:
        caught = names_of(handler.type)
        if handler.name is None or (caught and caught <= worded):
            continue

        allowed = (
            frozenset[str].intersection(
                *(FIGURES.get(name, frozenset()) for name in caught)
            )
            if caught
            else frozenset()
        )
        for argument in arguments:
            faults.extend(text_uses(argument, handler.name, allowed))

    return faults


def boundary_faults(
    tree: ast.Module, library: frozenset[str], expected: int
) -> list[tuple[int, str]]:
    """Why a listed boundary module is outside the rule, by line.

    A clause naming the library's classes without the tuple, a clause naming a member of the
    family by hand beside the tuple, and, at line 1, fewer or more clauses on the tuple than the
    module states; one of two handlers turned back into a hand list once left the census green.
    """

    faults = []
    named = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue

        caught = names_of(node.type)
        if FAULTS in caught:
            named += 1
            faults.extend(
                (node.lineno, f"names {member} by hand beside {FAULTS}")
                for member in sorted(caught & FAMILY)
            )
        else:
            faults.extend(
                (node.lineno, f"names {own} without {FAULTS}")
                for own in sorted(caught & library)
            )

    if named != expected:
        faults.append(
            (1, f"names {FAULTS} in {named} except clause(s), {expected} expected")
        )

    return faults


def package_path(where: str) -> str:
    """A module's path under the package from its path under the root, the repository's prefix taken off.

    So a listed boundary matches under the tree's root and under a planted one alike; the rule once
    matched nothing, its keys under the package and the scan's paths under the root.
    """

    return where.removeprefix(PACKAGE_PREFIX)


def census(
    module: Path,
    root: Path = PACKAGE,
    worded: frozenset[str] | None = None,
    boundaries: dict[str, tuple[frozenset[str], int]] | None = None,
) -> list[str]:
    """Every site of `module` outside the rule, each by its path under `root`, line and fault; `worded` the house's own classes and `boundaries` the library boundaries, the tree's unless given."""

    where = str(module.relative_to(root))
    classes = WORDED if worded is None else worded
    listed = BOUNDARIES if boundaries is None else boundaries
    findings: list[tuple[int, str]] = []

    def visit(node: ast.AST, handlers: list[ast.ExceptHandler]) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            if node.name == HELPER and where.endswith(HELPER_HOME):
                return

            handlers = []
        elif isinstance(node, ast.Lambda | ast.ClassDef):
            handlers = []
        elif isinstance(node, ast.ExceptHandler):
            handlers = [*handlers, node]
            if (node.type is None or names_of(node.type) & BROAD) and refuses(node):
                findings.append(
                    (node.lineno, "a refusal under an except that names no cause class")
                )
        elif isinstance(node, ast.Raise):
            fault = raise_fault(node, handlers)
            if fault is not None:
                findings.append((node.lineno, fault))
        elif is_helper_call(node):
            findings.extend(
                (node.lineno, fault) for fault in call_faults(node, handlers, classes)
            )

        for child in ast.iter_child_nodes(node):
            visit(child, handlers)

    tree = ast.parse(module.read_text(encoding="utf-8"))
    visit(tree, [])
    boundary = listed.get(package_path(where))
    if boundary is not None:
        findings.extend(boundary_faults(tree, *boundary))

    return [f"{where}:{line}: {fault}" for line, fault in sorted(findings)]


# The house's own classes over the tree, read once.
WORDED = house_worded(MODULES)


def test_every_refusal_raised_from_a_caught_exception_goes_through_the_helper() -> None:
    """Over the package as it is, the four rules hold.

    No raise inside an except body or with a from-clause outside refuse(); no refusal under a
    bare, Exception or BaseException clause; no helper call rendering a caught cause's text; and
    every listed library boundary on CONVERSION_FAULTS by name.
    """

    assert [finding for module in MODULES for finding in census(module)] == []


def test_the_house_s_own_classes_are_those_over_python_s_exceptions_alone(
    tmp_path: Path,
) -> None:
    """The house-worded set is read from the tree's class definitions.

    A refusal over a builtin, a subclass of one, and a class over the house's mark, imported, are
    in it; a class over a library's exception, whose str may quote the file, is not; nor is a
    model or a plain class.
    """

    assert {
        "HouseRefusal",
        "RefusalError",
        "RowShapeError",
        "FileRefusalError",
        "JsonLineError",
        "HubError",
        "RuleError",
    } <= WORDED
    assert "StrictLoaderError" not in WORDED
    assert "Contract" not in WORDED

    planted = tmp_path / "planted.py"
    planted.write_text(
        "class Own(ValueError):\n    pass\n\n\n"
        "class Below(Own):\n    pass\n\n\n"
        "class Marked(HouseRefusal, TypeError):\n    pass\n\n\n"
        "class Foreign(yaml.YAMLError):\n    pass\n\n\n"
        "class Mixed(Own, ConstructorError):\n    pass\n\n\n"
        "class Model(BaseModel):\n    pass\n\n\n"
        "class Plain:\n    pass\n",
        encoding="utf-8",
    )

    assert house_worded([planted]) == frozenset({"Own", "Below", "Marked"})


PLANTED = '''\
from thirdviewbench.contracts.refusal import HouseRefusal, refuse
from thirdviewbench.readers.refused import PlacedError, why


class Planted(ValueError):
    """The planted refusal."""


class Marked(HouseRefusal, ValueError):
    """A house refusal of the planted module's own."""


def raised_from_the_cause(path):
    try:
        return path.read_bytes()
    except OSError as error:
        raise Planted("x") from error


def raised_from_none(path):
    try:
        return path.read_bytes()
    except OSError:
        raise Planted("x") from None


def raised_bare(path):
    try:
        return path.read_bytes()
    except OSError:
        raise Planted("x")


def exits(path):
    try:
        return path.read_bytes()
    except OSError:
        raise SystemExit(2)


def re_raised(path):
    try:
        return path.read_bytes()
    except OSError:
        raise


def chained_outside(stored):
    raise Planted("x") from stored


def under_a_broad_clause(path):
    try:
        return path.read_bytes()
    except Exception as error:
        refuse(Planted(type(error).__name__))


def renders_the_text(path):
    try:
        return path.read_bytes()
    except OSError as error:
        refuse(Planted(f"{path.name}: {error}"))


def renders_the_filename(path):
    try:
        return path.read_bytes()
    except OSError as error:
        refuse(Planted(error.filename))


def renders_str(path):
    try:
        return path.read_bytes()
    except OSError as error:
        refuse(Planted(str(error)))


def hands_the_cause(path):
    try:
        return path.read_bytes()
    except OSError as error:
        refuse(Planted(error))


def renders_under_a_mixed_clause(path):
    try:
        return path.read_bytes()
    except (Marked, ValueError) as error:
        refuse(Planted(f"{error}"))


def renders_the_object(data):
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        refuse(Planted(f"{error.object}"))


def says_the_kind(path):
    try:
        return path.read_bytes()
    except OSError as error:
        refuse(Planted(f"{path.name}: {why(error)}, errno {error.errno}, {type(error).__name__}"))


def re_says_a_house_refusal(path):
    try:
        return read(path)
    except Marked as error:
        refuse(Planted(f"{path.name}: {error}"))


def wraps_the_cause(path):
    try:
        return path.read_bytes()
    except OSError as error:
        refuse(PlacedError("place", error))


def says_the_position(data):
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        refuse(Planted(f"not UTF-8: {error.reason} at byte {error.start}"))

'''

# The planted module's sites outside the rule, by line and fault; the clean sites at its end stand in no finding.
PLANTED_FINDINGS = [
    "planted.py:17: a raise inside an except body, not through refuse()",
    "planted.py:24: a raise inside an except body, not through refuse()",
    "planted.py:31: a raise inside an except body, not through refuse()",
    "planted.py:49: a raise with a from-clause, which refuse() alone writes",
    "planted.py:55: a refusal under an except that names no cause class",
    "planted.py:63: renders error",
    "planted.py:70: renders error.filename",
    "planted.py:77: renders str(error)",
    "planted.py:84: hands error to Planted, whose line is its text",
    "planted.py:91: renders error",
    "planted.py:98: renders error.object",
]


def test_each_planted_site_is_found_by_line_and_fault_and_the_clean_ones_are_not(
    tmp_path: Path,
) -> None:
    """The negative control through the census's own reading: each planted site is found by line.

    A raise from the cause, from None and bare inside an except, a from-clause outside one, a
    refusal under `except Exception`, a cause rendered whole, by its filename, through str(),
    handed to the refusal's class, rendered under a clause mixing a house class with ValueError,
    and a decode error's object.

    An exit and a bare re-raise inside an except, a kind said through why(), the errno and the
    class's name, a house refusal re-said under a position, a cause handed to a wrapping class, a
    decode error's reason and position are no findings.
    """

    planted = tmp_path / "planted.py"
    planted.write_text(PLANTED, encoding="utf-8")

    assert census(planted, tmp_path, house_worded([planted])) == PLANTED_FINDINGS


BOUNDARY_PLANT = """\
from thirdviewbench.contracts.refusal import CONVERSION_FAULTS, refuse


def hand_list(path):
    try:
        return read(path)
    except (ArrowException, OSError, ValueError):
        refuse(StoreError("not a store"))


def member_beside_the_tuple(path):
    try:
        return read(path)
    except (ArrowException, *CONVERSION_FAULTS, OverflowError):
        refuse(StoreError("not a store"))


def on_the_tuple(path):
    try:
        return read(path)
    except (ArrowException, OSError, *CONVERSION_FAULTS):
        refuse(StoreError("not a store"))
"""


def test_a_listed_boundary_on_a_hand_list_or_without_the_tuple_is_found(
    tmp_path: Path,
) -> None:
    """The negative control for the boundary rule: each planted clause outside it is found by line.

    In a module listed with ArrowException as its library's class, a clause naming it with a hand
    list of conversion classes and a clause naming OverflowError beside the tuple are found; the
    clause on the library's classes and the tuple alone is not; a listed module with no clause on
    the tuple is found at line 1.
    """

    planted = tmp_path / "boundary.py"
    planted.write_text(BOUNDARY_PLANT, encoding="utf-8")
    listed = {"boundary.py": (frozenset({"ArrowException"}), 2)}

    assert census(planted, tmp_path, frozenset(), listed) == [
        "boundary.py:7: names ArrowException without CONVERSION_FAULTS",
        "boundary.py:14: names OverflowError by hand beside CONVERSION_FAULTS",
    ]

    bare = tmp_path / "bare.py"
    bare.write_text(
        "def read_all(path):\n    try:\n        return read(path)\n"
        "    except (ArrowException, OSError):\n        refuse(StoreError('x'))\n",
        encoding="utf-8",
    )
    listed = {"bare.py": (frozenset({"ArrowException"}), 1)}

    assert census(bare, tmp_path, frozenset(), listed) == [
        "bare.py:1: names CONVERSION_FAULTS in 0 except clause(s), 1 expected",
        "bare.py:4: names ArrowException without CONVERSION_FAULTS",
    ]


def test_the_default_scan_reaches_every_listed_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The positive control for the rule's reach: through the default invocation, the root and the boundaries as the tree's own scan gives them, boundary_faults() runs once per listed module, each a file of the package.

    The rule once ran zero times over the tree: its keys sat under the package while the scan's
    paths sat under the repository root, and the tree passed with the rule never asked.
    """

    reached: list[tuple[frozenset[str], int]] = []
    real = boundary_faults

    def spy(
        tree: ast.Module, library: frozenset[str], expected: int
    ) -> list[tuple[int, str]]:
        reached.append((library, expected))
        return real(tree, library, expected)

    monkeypatch.setattr(sys.modules[__name__], "boundary_faults", spy)
    for where in BOUNDARIES:
        assert (SOURCE / where).is_file(), where
        assert census(SOURCE / where) == []

    assert reached == list(BOUNDARIES.values())


def test_a_hand_list_planted_in_a_listed_module_is_found_under_the_tree_s_layout(
    tmp_path: Path,
) -> None:
    """The negative control through the default boundaries: a listed module's own text with its clause turned back into a hand list, under a root laid out as the repository is, is found by line, and the module's real text under the same root is not."""

    where = "data/store.py"
    copy = tmp_path / PACKAGE_PREFIX / where
    copy.parent.mkdir(parents=True)
    on_the_tuple = (
        "    except (pa.ArrowException, OSError, *CONVERSION_FAULTS) as error:\n"
    )
    text = (SOURCE / where).read_text(encoding="utf-8")
    assert text.count(on_the_tuple) == 1
    number = text.count("\n", 0, text.index(on_the_tuple)) + 1

    copy.write_text(text, encoding="utf-8")
    assert census(copy, tmp_path) == []

    copy.write_text(
        text.replace(
            on_the_tuple,
            "    except (pa.ArrowException, OSError, ValueError) as error:\n",
        ),
        encoding="utf-8",
    )

    assert census(copy, tmp_path) == [
        f"{PACKAGE_PREFIX}{where}:1: names CONVERSION_FAULTS in 0 except clause(s), 1 expected",
        f"{PACKAGE_PREFIX}{where}:{number}: names ArrowException without CONVERSION_FAULTS",
    ]


def test_one_of_two_handlers_turned_back_into_a_hand_list_is_found_by_the_count(
    tmp_path: Path,
) -> None:
    """The count holds both of a module's clauses to the tuple.

    The YAML reader's text with one of its two CONVERSION_FAULTS handlers turned into
    `except ValueError:` is found at line 1, where a presence check alone stayed green.
    """

    where = "readers/strict_yaml.py"
    copy = tmp_path / PACKAGE_PREFIX / where
    copy.parent.mkdir(parents=True)
    text = (SOURCE / where).read_text(encoding="utf-8")
    narrowed = "    except CONVERSION_FAULTS as error:\n"
    assert text.count(narrowed) == 1

    copy.write_text(text, encoding="utf-8")
    assert census(copy, tmp_path) == []

    copy.write_text(
        text.replace(narrowed, "    except ValueError as error:\n"), encoding="utf-8"
    )

    assert census(copy, tmp_path) == [
        f"{PACKAGE_PREFIX}{where}:1: names CONVERSION_FAULTS in 1 except clause(s), 2 expected",
    ]

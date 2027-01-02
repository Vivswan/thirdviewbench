"""Every handler of an OS error under src/thirdviewbench says the error by its errno's kind and the place it knows, never by the error's own text.

An OSError carries a path in its filename and, filled by a library, in its strerror, and str()
of it renders both. A handler that builds a refusal, an exit, an error line or any text from
those attributes, or from the error itself, leaks the path the system named. The census reads
every except clause over an OS error class, with the error bound to a name, and reds on a
message built from that name other than through its errno or through a function, why() the one
meant for it.
"""

import ast
from pathlib import Path

import pytest

import thirdviewbench

SOURCE = Path(thirdviewbench.__file__).parent

# The OS error classes an except clause names, the base and the builtins' subclasses.
OS_ERRORS = frozenset(
    {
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
)

# The error's one attribute a message may carry: the errno, which why() turns into a closed table's words.
ALLOWED_ATTRIBUTE = "errno"

# The builtins that turn a value into text in place.
TEXT_MAKERS = frozenset({"str", "repr", "format", "ascii"})

# The calls whose arguments reach a line: an exit, a parser's error, a print, a write.
SINK_NAMES = frozenset({"SystemExit", "print"})
SINK_ATTRIBUTES = frozenset({"error", "write", "exit"})

# The house's exceptions that take the error whole to render it by its errno: handed the bare error each is clean, a place argument is read like any other.
WRAPPING_ERRORS = frozenset({"PlacedError", "StatRefusedError"})

# The helper every refusal raised from a caught exception goes through: the exception built in its call is read as a raise's.
HELPER = "refuse"


def names_an_os_error(kind: ast.expr | None) -> bool:
    """Whether an except clause's type names an OS error class, alone or among a tuple."""

    if isinstance(kind, ast.Tuple):
        return any(names_an_os_error(part) for part in kind.elts)

    return isinstance(kind, ast.Name) and kind.id in OS_ERRORS


def uses_text(node: ast.AST, error: str) -> bool:
    """Whether an expression, read as part of a message, carries the bound error's text.

    The name itself, or an attribute of it other than the errno; a use under a call to a function
    is that function's to render and is not counted, a call to a text maker apart.
    """

    if isinstance(node, ast.Name):
        return node.id == error

    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == error:
            return node.attr != ALLOWED_ATTRIBUTE

        return uses_text(node.value, error)

    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in TEXT_MAKERS:
            return any(uses_text(argument, error) for argument in node.args)

        return False

    return any(uses_text(child, error) for child in ast.iter_child_nodes(node))


def refused_in(node: ast.Call) -> ast.Call | None:
    """The exception a call of the helper raises, when the call builds it; None for any other call."""

    helper = isinstance(node.func, ast.Name) and node.func.id == HELPER
    if helper and node.args and isinstance(node.args[0], ast.Call):
        return node.args[0]

    return None


def raised_arguments(exception: ast.Call, error: str) -> list[ast.expr]:
    """The arguments a raised exception exposes: all of them, but the bare error a wrapping exception takes to render by its errno."""

    wrapping = (
        isinstance(exception.func, ast.Name) and exception.func.id in WRAPPING_ERRORS
    )
    found = [
        argument
        for argument in exception.args
        if not (wrapping and isinstance(argument, ast.Name) and argument.id == error)
    ]
    found.extend(keyword.value for keyword in exception.keywords)

    return found


def constructions(body: list[ast.stmt], error: str) -> list[ast.expr]:
    """Every expression of a handler's body that builds a message.

    An f-string, a text maker's call, a percent format, the arguments of a raised exception,
    raised outright or through the helper, and of a sink call; the bare error handed to a wrapping
    exception is that exception's to render.
    """

    found: list[ast.expr] = []
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.JoinedStr) or (
                isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod)
            ):
                found.append(node)
            elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                found.extend(raised_arguments(node.exc, error))
            elif isinstance(node, ast.Call):
                refused = refused_in(node)
                if refused is not None:
                    found.extend(raised_arguments(refused, error))
                func = node.func
                is_sink = (isinstance(func, ast.Name) and func.id in SINK_NAMES) or (
                    isinstance(func, ast.Attribute) and func.attr in SINK_ATTRIBUTES
                )
                if is_sink or (isinstance(func, ast.Name) and func.id in TEXT_MAKERS):
                    found.extend(node.args)
                    found.extend(keyword.value for keyword in node.keywords)

    return found


def handlers_building_from_the_error(source: str) -> list[tuple[int, str]]:
    """Every OS error handler of a module's source that builds a message from the error's text, by the handler's line and the construction."""

    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ExceptHandler) or node.name is None:
            continue

        if not names_an_os_error(node.type):
            continue

        hits = {
            (node.lineno, ast.unparse(construction))
            for construction in constructions(node.body, node.name)
            if uses_text(construction, node.name)
        }
        found.extend(sorted(hits))

    return found


def census() -> dict[str, list[tuple[int, str]]]:
    """The findings per module under the package, by path from the package's folder."""

    found = {}
    for path in sorted(SOURCE.rglob("*.py")):
        hits = handlers_building_from_the_error(path.read_text(encoding="utf-8"))
        if hits:
            found[str(path.relative_to(SOURCE))] = hits

    return found


def test_no_os_error_handler_builds_its_words_from_the_errors_text() -> None:
    """Over the package as it is, no except clause over an OS error raises, exits, prints or formats a message from the error's filename, strerror, args or str(); each says the errno's kind through why() and the place the handler knows."""

    assert census() == {}


PLANTS = [
    (
        "strerror in a raise",
        (
            "def read(path):\n    try:\n        return path.read_bytes()\n"
            "    except OSError as error:\n"
            '        raise ValueError(f"{path.name}: {error.strerror}") from error\n'
        ),
        [(4, "f'{path.name}: {error.strerror}'")],
    ),
    (
        "the error itself in an exit",
        (
            "def run():\n    try:\n        go()\n"
            "    except (OSError, ValueError) as error:\n"
            '        raise SystemExit(f"run: {error}") from error\n'
        ),
        [(4, "f'run: {error}'")],
    ),
    (
        "filename as a place",
        (
            "def run():\n    try:\n        go()\n"
            "    except PermissionError as error:\n"
            "        raise PlacedError(error.filename or 'x', error) from error\n"
        ),
        [(4, "error.filename or 'x'")],
    ),
    (
        "filename as a place through the helper",
        (
            "def run():\n    try:\n        go()\n"
            "    except PermissionError as error:\n"
            "        refuse(PlacedError(error.filename or 'x', error))\n"
        ),
        [(4, "error.filename or 'x'")],
    ),
    (
        "str() kept in a local, then raised",
        (
            "def run():\n    try:\n        go()\n"
            "    except FileNotFoundError as error:\n"
            "        words = str(error)\n        raise ValueError(words) from error\n"
        ),
        [(4, "error")],
    ),
    (
        "a parser's error call",
        (
            "def run(args):\n    try:\n        go()\n"
            "    except OSError as unread:\n"
            '        args.command.error(f"--flag: {unread.strerror}")\n'
        ),
        [(4, "f'--flag: {unread.strerror}'")],
    ),
]


@pytest.mark.parametrize(
    ("case", "source", "finding"), PLANTS, ids=[p[0] for p in PLANTS]
)
def test_the_census_names_a_handler_that_builds_from_the_error(
    case: str, source: str, finding: list[tuple[int, str]]
) -> None:
    """Each planted handler is found by its line and the construction, and the same handler saying why(error) and the place is not."""

    assert handlers_building_from_the_error(source) == finding, case


def test_a_handler_saying_the_kind_and_the_place_is_clean() -> None:
    """why(error), the errno, a call handed the error to render, a refusal through the helper saying the kind, and a re-raise with the error as the cause are no findings; a handler without a bound name has nothing to leak."""

    clean = (
        "def read(path, where):\n    try:\n        return path.read_bytes()\n"
        "    except OSError as error:\n"
        '        raise ValueError(f"{where}: {why(error)}") from error\n'
        "    except FileExistsError as there:\n"
        '        refuse(ValueError(f"{where}: {why(there)}"))\n'
        "    except NotADirectoryError as other:\n"
        "        refuse(PlacedError(where, other))\n"
        "    except PermissionError as denied:\n"
        "        raise refusal(os_words(denied)) from denied\n"
        "    except FileNotFoundError as gone:\n"
        "        code = gone.errno\n"
        '        raise ValueError(f"{where}: {code}") from gone\n'
        "    except IsADirectoryError:\n"
        '        raise ValueError(f"{where}: a folder")\n'
        "    except OSError as kept:\n"
        "        kept.filename = str(where)\n        raise\n"
    )

    assert handlers_building_from_the_error(clean) == []


def test_the_bare_error_handed_to_the_placed_error_is_clean_and_its_place_is_read() -> (
    None
):
    """PlacedError takes the error whole and says it by its errno; a place built from the error's filename is a finding all the same."""

    wrapped = (
        "def run(place):\n    try:\n        go()\n"
        "    except OSError as error:\n"
        "        raise PlacedError(place, error) from error\n"
    )
    leaking = (
        "def run():\n    try:\n        go()\n"
        "    except OSError as error:\n"
        "        raise PlacedError(error.filename or 'x', error) from error\n"
    )

    assert handlers_building_from_the_error(wrapped) == []
    assert handlers_building_from_the_error(leaking) == [(4, "error.filename or 'x'")]

"""No stat predicate of pathlib or os.path is referenced anywhere under src but in the seam, readers/unread.py; every probe goes through its found_at and the readers over it, or arguments.py's found_along.

exists(), is_dir(), is_file(), is_symlink() and the rest of pathlib's predicate family, and
os.path's exists, isdir, isfile, islink and theirs, answer False to every OS error since CPython
3.14, so a stat the system refused would read as absent wherever one is called, and a boundary
around it would word nothing.

The census reads every REFERENCE by its syntax, under the names a module's imports bind: a call,
a bound method passed as a value or an argument, a qualified pathlib.Path attribute, an os.path
function under os (`import os`, `import os as x`, `import os.path`), under an os.path alias
(`import os.path as x`, `from os import path [as x]`, posixpath, ntpath, genericpath) or imported
by name (`from os.path import isdir [as x]`). It REFUSES outright what it cannot follow: os or
os.path as a value anywhere but the base of an attribute (a rebinding by assignment, by
unpacking, by a conditional, by a walrus, by a with item or a loop, or a passing as an argument
or a default) and a wildcard import from os or os.path, which pyproject's ruff selection (F403,
F405) bans as well. Outside it, and named here: a lookup by string (`getattr(path, "exists")`), and a
name rebound from a predicate reference, which is found at the reference, not at the call.
"""

import ast
from pathlib import Path

import pytest

import thirdviewbench

SOURCE = Path(thirdviewbench.__file__).parent

# The seam: the one module that stats a path for every probe and words a refused stat itself.
SEAM = "readers/unread.py"

# pathlib's predicates that answer False to a stat the system refused.
PATH_PREDICATES = frozenset(
    {
        "exists",
        "lexists",
        "is_dir",
        "is_file",
        "is_symlink",
        "is_mount",
        "is_junction",
        "is_block_device",
        "is_char_device",
        "is_fifo",
        "is_socket",
    }
)

# os.path's predicates that answer the same way.
OS_PATH_PREDICATES = frozenset(
    {
        "exists",
        "lexists",
        "isdir",
        "isfile",
        "islink",
        "ismount",
        "isjunction",
        "isdevdrive",
    }
)

# The modules whose functions os.path's are: os.path itself and the modules it is one of.
OS_PATH_MODULES = frozenset({"os.path", "posixpath", "ntpath", "genericpath"})

# What the census refuses outright rather than follows: os or os.path as a value anywhere but the base of an attribute, and a wildcard import of either.
REBOUND = "os.path as a value"
WILDCARD = "a wildcard import of os.path"

# A reference that must stay on pathlib's or os.path's own reading, by module path and its text, with its reason beside it: none today.
EXEMPT: dict[str, frozenset[str]] = {}


def os_path_bindings(
    tree: ast.AST,
) -> tuple[frozenset[str], frozenset[str], dict[str, str]]:
    """The names a module's imports bind os to, the names they bind an os.path module to, and the names they bind an os.path predicate to, each with the predicate it is."""

    os_names = set()
    modules = set()
    functions = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os" or (alias.name == "os.path" and not alias.asname):
                    os_names.add(alias.asname or "os")
                elif alias.name in OS_PATH_MODULES:
                    modules.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            modules.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "path"
            )
        elif isinstance(node, ast.ImportFrom) and node.module in OS_PATH_MODULES:
            for alias in node.names:
                if alias.name in OS_PATH_PREDICATES:
                    functions[alias.asname or alias.name] = alias.name

    return frozenset(os_names), frozenset(modules), functions


def reference_of(
    node: ast.AST,
    os_names: frozenset[str],
    modules: frozenset[str],
    functions: dict[str, str],
) -> str | None:
    """The predicate a node references, `.is_dir` for pathlib's under any receiver and `os.path.isdir` for os.path's under any import name, None for any other node."""

    if isinstance(node, ast.Name) and node.id in functions:
        return f"os.path.{functions[node.id]}"

    if not isinstance(node, ast.Attribute):
        return None

    value = node.value
    through_os_path = (
        isinstance(value, ast.Attribute)
        and value.attr == "path"
        and isinstance(value.value, ast.Name)
        and value.value.id in os_names
    )
    through_an_alias = isinstance(value, ast.Name) and value.id in modules
    if (through_os_path or through_an_alias) and node.attr in OS_PATH_PREDICATES:
        return f"os.path.{node.attr}"

    if node.attr in PATH_PREDICATES:
        return f".{node.attr}"

    return None


def predicate_references(source: str) -> list[tuple[int, str]]:
    """Every reference to a stat predicate in a module's source, by line and predicate."""

    tree = ast.parse(source)
    os_names, modules, functions = os_path_bindings(tree)

    def is_os_or_os_path(value: ast.AST) -> bool:
        if isinstance(value, ast.Name):
            return value.id in os_names or value.id in modules
        return (
            isinstance(value, ast.Attribute)
            and value.attr == "path"
            and isinstance(value.value, ast.Name)
            and value.value.id in os_names
        )

    # The nodes an attribute is read off: os or os.path there is a use of the module, anywhere else a value.
    bases = {
        id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }

    found = set()
    for node in ast.walk(tree):
        predicate = reference_of(node, os_names, modules, functions)
        if predicate is not None and ast.unparse(node) not in EXEMPT_TEXTS:
            assert isinstance(node, ast.expr)
            found.add((node.lineno, predicate))
        if is_os_or_os_path(node) and id(node) not in bases:
            assert isinstance(node, ast.expr)
            found.add((node.lineno, REBOUND))
        wildcard = (
            isinstance(node, ast.ImportFrom)
            and node.module in OS_PATH_MODULES | {"os"}
            and any(alias.name == "*" for alias in node.names)
        )
        if wildcard:
            found.add((node.lineno, WILDCARD))

    return sorted(found)


# The exempt references' texts, whichever module they sit in, for the walk.
EXEMPT_TEXTS = frozenset().union(*EXEMPT.values()) if EXEMPT else frozenset()


def census() -> dict[str, list[tuple[int, str]]]:
    """The predicate references per module under the package but the seam, by path from the package's folder."""

    found = {}
    for path in sorted(SOURCE.rglob("*.py")):
        name = str(path.relative_to(SOURCE))
        if name == SEAM:
            continue

        hits = predicate_references(path.read_text(encoding="utf-8"))
        if hits:
            found[name] = hits

    return found


def test_no_module_but_the_seam_references_a_stat_predicate_of_pathlib_or_os_path() -> (
    None
):
    """Over the package as it is, no reference to a pathlib or os.path stat predicate anywhere but the seam: each probe reads through found_at(), which raises a refused stat by the errno's words alone.

    Under CPython 3.14 the output guard passed an --out whose stat was denied, the score command
    said "not a folder" for a name too long, a pack's placed reads took a denied stat for a
    missing file, a helper called from inside a boundary let a denied symlink check through, and
    a predicate passed as an argument to the scan's guard escaped a census of calls.
    """

    assert census() == {}


PLANTS = [
    (
        "a call inside a boundary",
        "def folder(text):\n    path = Path(text)\n    with probing():\n        is_dir = path.is_dir()\n    return is_dir\n",
        [(4, ".is_dir")],
    ),
    (
        "a call outside any boundary",
        "def read(out):\n    if not out.path.exists():\n        return None\n    return out.path.read_bytes()\n",
        [(2, ".exists")],
    ),
    (
        "a bound method as a value",
        "def probe(path):\n    exists = path.exists\n    return exists\n",
        [(2, ".exists")],
    ),
    (
        "a bound method as an argument",
        "def root_of(label, path):\n    return guarded(label, Path(path).is_dir)\n",
        [(2, ".is_dir")],
    ),
    (
        "a qualified class attribute",
        "def is_file_at(given):\n    return probe(given, pathlib.Path.is_file)\n",
        [(2, ".is_file")],
    ),
    (
        "the rest of the family",
        "def kinds(p):\n    return p.is_fifo(), p.is_socket(), p.is_mount(), p.lexists()\n",
        [(2, ".is_fifo"), (2, ".is_mount"), (2, ".is_socket"), (2, ".lexists")],
    ),
    (
        "os.path under os",
        "import os\n\n\ndef check(out):\n    return os.path.isdir(out)\n",
        [(5, "os.path.isdir")],
    ),
    (
        "os under an alias, as a call and as a value",
        "import os as system\n\n\ndef check(out):\n    return system.path.isdir(out), system.path.isfile\n",
        [(5, "os.path.isdir"), (5, "os.path.isfile")],
    ),
    (
        "import os.path binds os",
        "import os.path\n\n\ndef check(out):\n    return os.path.islink(out)\n",
        [(5, "os.path.islink")],
    ),
    (
        "os.path under an alias",
        "import os.path as op\n\n\ndef check(out):\n    return op.isfile(out)\n",
        [(5, "os.path.isfile")],
    ),
    (
        "path from os",
        "from os import path\n\n\ndef check(out):\n    return path.islink(out)\n",
        [(5, "os.path.islink")],
    ),
    (
        "a function imported from os.path under another name",
        "from os.path import isdir as folder\n\n\ndef check(out):\n    return folder(out)\n",
        [(5, "os.path.isdir")],
    ),
    (
        "posixpath",
        "import posixpath\n\n\ndef check(out):\n    return posixpath.exists(out)\n",
        [(5, "os.path.exists")],
    ),
    (
        "a rebinding of os.path, refused where it is bound",
        "import os\n\npaths = os.path\n\n\ndef check(out):\n    return paths.isfile(out)\n",
        [(3, REBOUND)],
    ),
    (
        "a rebinding of os, annotated, and a walrus",
        "import os\nfrom types import ModuleType\n\nsystem: ModuleType = os\n\n\ndef check(out):\n    return (p := os.path).isdir(out)\n",
        [(4, REBOUND), (8, REBOUND)],
    ),
    (
        "a wildcard import, refused",
        "from os.path import *  # noqa: F403\nfrom os import *  # noqa: F403\n\n\ndef check(out):\n    return isdir(out)  # noqa: F405\n",
        [(1, WILDCARD), (2, WILDCARD)],
    ),
    (
        "found_at, its readers, stat and lstat",
        "def folder(text):\n    path = Path(text)\n    with probing():\n        found = found_at(path)\n    return found, is_there(path), is_folder_at(path), is_file_at(path), is_link_at(path), path.stat(), path.lstat()\n",
        [],
    ),
    (
        "os.path's other functions and a plain name",
        "import os\n\n\ndef where(a, b):\n    exists = True\n    return os.path.join(a, b), os.path.realpath(a), exists\n",
        [],
    ),
    (
        "a record field of another name",
        "def files(entries):\n    return [entry.location for entry in entries if entry.regular]\n",
        [],
    ),
    (
        "a tuple unpacking that carries os.path",
        "import os\npaths, sep = os.path, os.sep\nprobe = paths.isfile\n",
        [(2, REBOUND)],
    ),
    (
        "a conditional choosing an os.path module",
        'import os\nimport ntpath\nimport posixpath\npaths = ntpath if os.name == "nt" else posixpath\nprobe = paths.isfile\n',
        [(4, REBOUND)],
    ),
    (
        "os.path passed as an argument",
        "import os\nprobe = chosen(os.path).isfile\n",
        [(2, REBOUND)],
    ),
    (
        "os.path's own attributes as values",
        "import os\nsep = os.path.sep\njoined = os.path.join(os.sep, os.curdir)\n",
        [],
    ),
]


@pytest.mark.parametrize(
    ("case", "source", "finding"), PLANTS, ids=[plant[0] for plant in PLANTS]
)
def test_the_census_finds_each_planted_reference_form_and_no_other(
    case: str, source: str, finding: list[tuple[int, str]]
) -> None:
    """The negative control of the census: a reference planted in each form is found at its line, a rebinding or a wildcard is refused where it is bound, and what is no stat predicate is not.

    Found: a call inside or outside a boundary, a bound method as a value or as an argument, a
    qualified class attribute, the rest of pathlib's family, and os.path's functions under os,
    an alias of os, `import os.path`, an alias of os.path, `from os import path`, a renamed
    import and posixpath; refused: os or os.path as a value by assignment, by unpacking, by a
    conditional, by a walrus, by a with item or as an argument, and a wildcard import. Not
    found: found_at and its readers, stat and lstat, os.path's other functions and attributes,
    a plain name and a record's field.
    """

    assert predicate_references(source) == finding, case

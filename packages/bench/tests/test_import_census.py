"""The import census over the test tree: a test module imports no test module, since what two test modules share lives under helpers/, which pytest's collection never reaches.

SCOPE: every import statement anywhere in a module under packages/bench/tests/test_*.py whose
module name is a test module's, `from test_... import ...` and `import test_...` alike, named by
file and line; a helper module's imports and the package's own are outside it, and so is an
import of a test module from anywhere but a test module; a relative form (`from .test_x import`,
which the folder spells no way without an `__init__.py`) and a dynamic one (importlib,
`__import__`) are outside it too.
"""

import ast
from pathlib import Path

from thirdviewbench.workers import PACKAGE

TESTS = PACKAGE / "tests"


def imported_test_modules(node: ast.Import | ast.ImportFrom) -> list[str]:
    """The test modules the import statement `node` names: a `from` import's module when it is one and absolute, an `import` statement's names that are."""

    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        named = node.level == 0 and module.split(".")[0].startswith("test_")
        return [module] if named else []

    return [
        alias.name
        for alias in node.names
        if alias.name.split(".")[0].startswith("test_")
    ]


def census(folder: Path = TESTS) -> list[str]:
    """Every import of a test module by a test module under `folder`, as `<file>:<line>: <statement>`, in file and line order."""

    found = []
    for path in sorted(folder.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        # ast.walk is breadth-first, so an import nested deeper in an earlier function comes after a shallower one of a later line; the sort puts the lines in order.
        statements = sorted(
            (
                node
                for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom))
                and imported_test_modules(node)
            ),
            key=lambda node: (node.lineno, node.col_offset),
        )
        found.extend(
            f"{path.name}:{node.lineno}: {ast.unparse(node)}" for node in statements
        )

    return found


def test_no_test_module_imports_a_test_module() -> None:
    """The census over the tree is empty: every definition two test modules share is a helper's."""

    assert census() == []


def test_the_census_names_each_import_of_a_test_module_by_file_and_line(
    tmp_path: Path,
) -> None:
    """The control: a planted module's imports of a test module are named by file and line, in line order, and nothing else is.

    The planted shapes: a `from` import at the top, an `import` nested under an `if` in an earlier
    function, and a plain `import ... as` in a later function, so the nested earlier line comes
    before the shallower later one; the module's helper and package imports are not named, and a
    module importing no test module adds nothing.
    """

    (tmp_path / "test_alpha.py").write_text("ALPHA = 1\n", encoding="utf-8")
    (tmp_path / "test_beta.py").write_text(
        "from helpers.example import thing\n"
        "import thirdviewbench\n"
        "from test_alpha import ALPHA\n"
        "\n"
        "\n"
        "def test_deep() -> None:\n"
        "    if ALPHA:\n"
        "        import test_alpha\n"
        "\n"
        "\n"
        "def test_shallow() -> None:\n"
        "    import test_alpha as again\n",
        encoding="utf-8",
    )

    assert census(tmp_path) == [
        "test_beta.py:3: from test_alpha import ALPHA",
        "test_beta.py:8: import test_alpha",
        "test_beta.py:12: import test_alpha as again",
    ]

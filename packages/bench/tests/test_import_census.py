"""The import census over the test tree: a test module imports no test module, since what two test modules share lives under helpers/, and no helper imports one either.

pytest collects a file of the test shapes anywhere under the folder, helpers/ included, which is
why the census walks every file there.

SCOPE: a test module is a file pytest collects by its default python_files, `test_*.py` and
`*_test.py`, at any depth under packages/bench/tests; every import statement in every `.py` file
under that folder, the test modules, helpers/ with its subpackages and conftest.py alike, names
one when any dotted component of its target has that shape, the `from` module's parts, an
`import` target's parts and a name imported from a package among them (the name's shape alone,
whatever it binds), and is named by file and line, the file relative to the tests folder; the
relative form (`from .test_x import`) and the dynamic ones (importlib, `__import__`) are outside
it.
"""

import ast
import tomllib
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from thirdviewbench.workers import PACKAGE, ROOT

TESTS = PACKAGE / "tests"

# The shapes pytest collects a test module by when python_files is not set, which the pin below holds pyproject.toml to.
TEST_MODULE_GLOBS = ("test_*.py", "*_test.py")


def is_test_module(component: str) -> bool:
    """Whether one dotted component names a module of a shape pytest collects."""

    return any(fnmatchcase(f"{component}.py", glob) for glob in TEST_MODULE_GLOBS)


def imported_test_modules(node: ast.Import | ast.ImportFrom) -> list[str]:
    """The test modules the import statement `node` names: an absolute `from` import whose module has a component of the shape, a name of the shape imported from a package, and each `import` target with such a component."""

    if isinstance(node, ast.ImportFrom):
        if node.level:
            return []
        module = node.module or ""
        named = [module] if any(map(is_test_module, module.split("."))) else []
        named.extend(
            f"{module}.{alias.name}"
            for alias in node.names
            if is_test_module(alias.name)
        )
        return named

    return [
        alias.name
        for alias in node.names
        if any(map(is_test_module, alias.name.split(".")))
    ]


def census(folder: Path = TESTS) -> list[str]:
    """Every import of a test module by any `.py` file under `folder`, at any depth, as `<file>:<line>: <statement>` with the file relative to `folder`, in file and line order."""

    found = []
    for path in sorted(folder.rglob("*.py")):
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
            f"{path.relative_to(folder).as_posix()}:{node.lineno}: {ast.unparse(node)}"
            for node in statements
        )

    return found


def test_the_module_shapes_are_pytests_own(pytestconfig: pytest.Config) -> None:
    """The shapes the census reads are the ones pytest collects by: pyproject.toml's pytest options set no python_files, and pytest's effective patterns equal TEST_MODULE_GLOBS, so a third shape tomorrow fails here, never the census in silence."""

    options = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert "python_files" not in options["tool"]["pytest"]["ini_options"]
    assert tuple(pytestconfig.getini("python_files")) == TEST_MODULE_GLOBS


def test_no_test_module_imports_a_test_module() -> None:
    """The census over the whole tree is empty: every definition two test modules share is a helper's, and no helper reaches back into a test module."""

    assert census() == []


def test_the_census_names_each_import_of_a_test_module_by_file_and_line(
    tmp_path: Path,
) -> None:
    """The control: every planted import of a test module is named by file and line, the files in path order and a file's lines in line order, and nothing else is.

    The planted shapes: in test_beta.py a `from` import at the top, an `import` nested under an
    `if` in an earlier function, and a plain `import ... as` in a later function, so the nested
    earlier line comes before the shallower later one; in sub/test_nested.py one import, a test
    module pytest collects at that depth; in helpers/shared.py one import, a helper reaching back
    into a test module; in test_gamma.py the two other shapes of a target, plum_test.py and
    grove/inner/test_pear.py, each by the plain form, the dotted form and, for the nested one, the
    from-package form. The modules' helper and package imports are not named, `testing` and
    `conftest` among them, and a module under sub/ importing helpers and the package alone adds
    nothing.
    """

    (tmp_path / "test_alpha.py").write_text("ALPHA = 1\n", encoding="utf-8")
    (tmp_path / "plum_test.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "grove" / "inner").mkdir(parents=True)
    (tmp_path / "grove" / "inner" / "test_pear.py").write_text(
        "VALUE = 2\n", encoding="utf-8"
    )
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "test_nested.py").write_text(
        "from helpers.example import thing\n\n\n"
        "def test_it() -> None:\n"
        "    import test_alpha\n",
        encoding="utf-8",
    )
    (tmp_path / "sub" / "test_plain.py").write_text(
        "from helpers.example import thing\n"
        "import thirdviewbench\n"
        "from thirdviewbench.testing import OUTPUTS\n"
        "import conftest\n",
        encoding="utf-8",
    )
    (tmp_path / "helpers").mkdir()
    (tmp_path / "helpers" / "shared.py").write_text(
        "from test_alpha import ALPHA\n", encoding="utf-8"
    )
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
    (tmp_path / "test_gamma.py").write_text(
        "import plum_test\n"
        "import grove.inner.test_pear\n"
        "from plum_test import VALUE\n"
        "from grove.inner.test_pear import VALUE as PEAR\n"
        "from grove.inner import test_pear\n",
        encoding="utf-8",
    )

    assert census(tmp_path) == [
        "helpers/shared.py:1: from test_alpha import ALPHA",
        "sub/test_nested.py:5: import test_alpha",
        "test_beta.py:3: from test_alpha import ALPHA",
        "test_beta.py:8: import test_alpha",
        "test_beta.py:12: import test_alpha as again",
        "test_gamma.py:1: import plum_test",
        "test_gamma.py:2: import grove.inner.test_pear",
        "test_gamma.py:3: from plum_test import VALUE",
        "test_gamma.py:4: from grove.inner.test_pear import VALUE as PEAR",
        "test_gamma.py:5: from grove.inner import test_pear",
    ]

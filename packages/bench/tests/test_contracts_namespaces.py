"""The censuses read the contracts through one walker, thirdviewbench.testing.contracts_modules, which reaches a module kept in a subpackage as it reaches a flat module, and no module of this tree reads the package shallowly beside it.

What would drift silently without this: contracts/survey became a package, and two test walkers,
pkgutil.iter_modules over the package and vars() of a module imported by name, read none of its
models and none of its Reason enumerations, so the build census lost the survey's stored text fields
from its taint and the refusal guards lost three enumerations, every test green. The walker is the
one route, and the census over the sources holds every module to it. The census reads calls alone:
a module object taken by an import statement and read with vars() is outside it; and it refuses
pkgutil.iter_modules over any package, not the contracts alone, since a shallow walk misses a
subpackage wherever it is made and walk_packages is the house form.
"""

import ast
from pathlib import Path

from pydantic import BaseModel

from thirdviewbench import contracts
from thirdviewbench.testing import contracts_modules
from thirdviewbench.workers import PACKAGE

# The sources the census walks, every module of each; the hand-written data under tests/data is no source.
FOLDERS = (PACKAGE / "src", PACKAGE / "tests")

# The one module that may import a contracts module by a computed name: the walker's own.
WALKER = PACKAGE / "src" / "thirdviewbench" / "testing" / "namespaces.py"


def shallow_reads(source: str) -> list[str]:
    """The calls in `source` that read the contracts package shallowly: pkgutil.iter_modules anywhere, and importlib.import_module with an argument whose text names the contracts, each as `line: call`."""

    found: list[tuple[int, int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue

        callee = (
            node.func.attr
            if isinstance(node.func, ast.Attribute)
            else getattr(node.func, "id", None)
        )
        if callee == "iter_modules":
            found.append((node.lineno, node.col_offset, f"{node.lineno}: iter_modules"))
        if callee != "import_module":
            continue

        named = [keyword.value for keyword in node.keywords if keyword.arg == "name"]
        target = node.args[0] if node.args else named[0] if named else None
        if target is not None and "contracts" in ast.unparse(target):
            found.append(
                (
                    node.lineno,
                    node.col_offset,
                    f"{node.lineno}: import_module({ast.unparse(target)})",
                )
            )

    # ast.walk visits breadth-first; the census reads in source order.
    return [text for _, _, text in sorted(found)]


def sources() -> dict[str, Path]:
    """Every module under the walked folders by its path from the member's root, the data folders left out."""

    return {
        str(path.relative_to(PACKAGE)): path
        for folder in FOLDERS
        for path in sorted(folder.rglob("*.py"))
        if path != WALKER and "data" not in path.relative_to(PACKAGE).parts[:2]
    }


def test_the_walker_reaches_a_module_kept_in_a_subpackage() -> None:
    """A model kept in a subpackage is reached by name and by the whole-package walk; the control is the package's own namespace, what a shallow read binds, which holds no model."""

    package = contracts_modules(("survey",))[0]
    assert package.__name__ == f"{contracts.__name__}.survey"
    assert not any(
        isinstance(value, type) and issubclass(value, BaseModel)
        for value in vars(package).values()
    )

    named = {module.__name__ for module in contracts_modules(("survey",))}
    assert f"{contracts.__name__}.survey.summary" in named
    whole = {module.__name__ for module in contracts_modules()}
    assert {
        f"{contracts.__name__}.survey.summary",
        f"{contracts.__name__}.root",
    } <= whole


def test_no_module_reads_the_contracts_shallowly_beside_the_walker() -> None:
    """Every module under src/ and tests/ reaches a contracts namespace through the walker alone.

    No pkgutil.iter_modules call, and no import_module call naming the contracts outside the
    walker's own module; the control is a planted shallow reader the census names by line.
    """

    planted = (
        "import pkgutil\n"
        "for found in pkgutil.iter_modules(package.__path__):\n"
        "    importlib.import_module(f'{contracts.__name__}.{found.name}')\n"
        "importlib.import_module(name=f'{contracts.__name__}.root')\n"
    )
    assert shallow_reads(planted) == [
        "2: iter_modules",
        "3: import_module(f'{contracts.__name__}.{found.name}')",
        "4: import_module(f'{contracts.__name__}.root')",
    ]

    readers = {
        name: shallow_reads(path.read_text(encoding="utf-8"))
        for name, path in sources().items()
    }
    assert {name: calls for name, calls in readers.items() if calls} == {}

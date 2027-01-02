"""Each facade's members are the frozen list beside this test, by module and name, and each is the public object it names.

The facades: thirdviewbench.adapters, every public name a sources tree outside this repository
imports, and thirdviewbench.testing, the helpers its tests and this tree's share.

What would drift silently without this: a public rename or move of a name that sources tree
imports breaks it at its next import, and nothing in this repository says so first.
A facade's own import lines name the member here, and the frozen list makes a member added or
dropped a deliberate edit of its file under tests/data/, never a side effect of a sweep.
"""

import importlib
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import pytest

from thirdviewbench import adapters, testing
from thirdviewbench.workers import PACKAGE

# The frozen list of each facade: one member per line as `module name`, sorted by module and then by the order ruff keeps __all__ in, so a diff of the file reads as the change of the contract.
FACADES: dict[str, tuple[ModuleType, Path]] = {
    "adapters": (adapters, PACKAGE / "tests" / "data" / "adapters" / "members.txt"),
    "testing": (testing, PACKAGE / "tests" / "data" / "testing" / "members.txt"),
}


def house_order(name: str) -> tuple[int, str]:
    """The order ruff's RUF022 keeps __all__ in, which the frozen list and the facade follow: constants, then classes, then the rest, by codepoint within each."""

    if name.isupper():
        rank = 0
    elif name[0].isupper():
        rank = 1
    else:
        rank = 2

    return (rank, name)


def frozen_members(members_file: Path) -> list[tuple[str, str]]:
    """The frozen list's (module, name) pairs, in the file's order."""

    pairs = []
    for line in members_file.read_text(encoding="utf-8").splitlines():
        module, name = line.split(" ")
        pairs.append((module, name))

    return pairs


def drift(exported: Sequence[str], frozen: Sequence[str]) -> list[str]:
    """Each name on one side and not the other, as a line naming the member and the side it is missing from."""

    exported_names = set(exported)
    frozen_names = set(frozen)

    return [
        *(
            f"{name}: in the facade, not in the frozen list"
            for name in sorted(exported_names - frozen_names)
        ),
        *(
            f"{name}: in the frozen list, not in the facade"
            for name in sorted(frozen_names - exported_names)
        ),
    ]


@pytest.mark.parametrize(("facade", "members_file"), FACADES.values(), ids=FACADES)
def test_the_facade_exports_the_frozen_list_and_each_member_is_the_public_object_it_names(
    facade: ModuleType, members_file: Path
) -> None:
    """The frozen list is sorted and holds each member once; the facade's __all__ is its names in the house order and nothing else; and each member bound in the facade is the attribute of the public module the list names."""

    pairs = frozen_members(members_file)
    names = [name for _, name in pairs]
    moved = [
        f"{module} {name}"
        for module, name in pairs
        if getattr(facade, name) is not getattr(importlib.import_module(module), name)
    ]

    assert pairs == sorted(set(pairs), key=lambda pair: (pair[0], house_order(pair[1])))
    assert drift(facade.__all__, names) == []
    assert list(facade.__all__) == sorted(names, key=house_order)
    assert moved == []


@pytest.mark.parametrize(
    "members_file", [file for _, file in FACADES.values()], ids=FACADES
)
def test_a_member_on_one_side_alone_is_named(members_file: Path) -> None:
    """The pin is seen failing: a name the facade exports past the list, and one the list keeps past the facade, are each reported by name and side."""

    names = [name for _, name in frozen_members(members_file)]

    assert drift([*names[1:], "planted"], names) == [
        "planted: in the facade, not in the frozen list",
        f"{names[0]}: in the frozen list, not in the facade",
    ]

"""The contracts namespaces a census reads records through: each module named under thirdviewbench.contracts and, where one is a package, every module under it, so a record kept in a subpackage is read as one in a flat module is."""

from types import ModuleType

from thirdviewbench import contracts
from thirdviewbench.readers.refused import contract_modules


def contracts_modules(names: tuple[str, ...] | None = None) -> list[ModuleType]:
    """The modules under thirdviewbench.contracts a census reads, imported: those `names` names, each followed by every module under it when it is a package; every module of the package, the subpackages' included, when `names` is None.

    The one route to a contracts namespace by name, over the renderer's own discovery
    (readers.refused.contract_modules): a reader that walked the package shallowly,
    pkgutil.iter_modules over it or vars() of a package's own namespace, read none of a
    subpackage, and packages/bench/tests/test_contracts_namespaces.py holds every module of the tree
    to this one.
    """

    every = list(contract_modules())
    if names is None:
        return every

    modules = []
    for name in names:
        own = f"{contracts.__name__}.{name}"
        modules.extend(
            module
            for module in every
            if module.__name__ == own or module.__name__.startswith(f"{own}.")
        )

    return modules

"""The registries a survey reads sources from: the public one, the package's own, and each --sources-dir, a sources tree of the package's own shape loaded by path from outside the public tree, no entry point, no environment variable, no discovery.

A directory holds registry.py at its root, which binds NAME, its registry's name, and SOURCES,
its sources by name through records.registered, and pillar folders of adapter modules, which
import the public package's contracts and format readers and which registry.py imports relative
to itself. The directory is loaded as a package named by its path, the same name in the parent and
in every worker; a Work carries a directory's source with every function of it detached, and the
worker attaches its own module's from the registry it loaded under the same pin, so no function of
the directory is ever pickled by reference across a code move.
The public registry comes first and each directory in its order; a source name, an adapter module
name or a registry name present twice is refused by the position of the second. A directory is
pinned as it loads, its tree code read before any of its modules import and stamped on each of its
sources as their origin, so a source never leaves here without the code it came from and a
directory that is no clean clone is refused here, before any run and before any import. Its
modules compile from their bytes, no bytecode cache read or written, and a directory loaded again
in one process under another pin is dropped from the module cache and imported afresh, so the code
that runs is the code the pin hashes.
"""

import hashlib
import importlib
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import partial
from importlib.abc import MetaPathFinder
from importlib.machinery import (
    ModuleSpec,
    NamespaceLoader,
    PathFinder,
    SourceFileLoader,
    SourcelessFileLoader,
)
from importlib.util import module_from_spec
from pathlib import Path
from types import CodeType, ModuleType
from typing import ClassVar

from thirdviewbench.arguments import why
from thirdviewbench.code import CodeError, directory_code
from thirdviewbench.contracts.refusal import CONVERSION_FAULTS, refuse
from thirdviewbench.contracts.survey.declared import REGISTRY_NAME
from thirdviewbench.data.survey.sources import registry
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.records import (
    Origin,
    PinnedDir,
    Reader,
    Row,
    RowGroup,
    Source,
)
from thirdviewbench.readers.unread import is_file_at
from thirdviewbench.workers import ROOT

# The registry file at a sources directory's root.
REGISTRY_FILE = "registry.py"

# What a loaded directory's package is named: this prefix and the hash of its path, no name of the path itself.
PACKAGE_PREFIX = "thirdviewbench_sources_"


@dataclass(frozen=True)
class Loaded:
    """One registry as loaded: its name, and its sources, each stamped with its origin."""

    name: str
    sources: dict[str, Source]


class RegistryError(ValueError):
    """Why a sources directory is refused: its position among the directories and the place, never a name read from it."""


class SourceOnlyLoader(SourceFileLoader):
    """A directory module's loader: the file's bytes compiled at every import, no bytecode cache read or written.

    The default loader trusts a .pyc whose recorded size and mtime match the source, so an edit of
    the same size with its timestamp kept would run under a pin that hashes other bytes.
    """

    def get_code(self, fullname: str) -> CodeType:
        """The module's code, compiled from its source bytes now."""

        path = self.get_filename(fullname)

        return self.source_to_code(self.get_data(path), path)


class SourcesFinder(MetaPathFinder):
    """The finder for every loaded directory's modules, under their package names: the path finder's answer with the source-only loader in place of the default, a module with no .py source refused.

    Python's sourceless loader would run a .pyc beside a deleted .py, code the pin holds no
    source for; a folder without __init__.py stays the namespace package the path finder makes.
    """

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        """The spec of a module under a directory's package, None for any other name."""

        del target
        if not fullname.startswith(PACKAGE_PREFIX):
            return None

        spec = PathFinder.find_spec(fullname, path)
        if (
            spec is None
            or spec.loader is None
            or isinstance(spec.loader, NamespaceLoader)
        ):
            return spec

        if isinstance(spec.loader, SourceFileLoader):
            spec.loader = SourceOnlyLoader(fullname, spec.loader.path)
            return spec

        package, relative = fullname.split(".", 1)
        pin = KNOWN.pins.get(package)
        place = "a sources dir" if pin is None else f"sources dir {pin.position}"
        if isinstance(spec.loader, SourcelessFileLoader):
            raise RegistryError(f"{place}: {relative} has bytecode but no source")

        raise RegistryError(f"{place}: {relative} is no source module")


# The one finder, put before every other once a directory's package is made in this process.
FINDER = SourcesFinder()


def inside_public_tree(folder: Path) -> bool:
    """Whether the directory resolves inside the public tree, the package's own root: a sources directory there is the public package itself or a tree a commit could take, so the flag refuses it."""

    return folder.resolve().is_relative_to(ROOT)


def package_name(folder: Path) -> str:
    """The package a directory is loaded as, by its resolved path's hash: the same in every process given the same path."""

    digest = hashlib.sha256(str(folder.resolve()).encode("utf-8")).hexdigest()

    return f"{PACKAGE_PREFIX}{digest[:16]}"


def package_of(folder: Path) -> ModuleType:
    """The directory as a package under sys.modules, made once per process: its registry and its pillar folders import under it."""

    name = package_name(folder)
    if name in sys.modules:
        return sys.modules[name]

    if FINDER not in sys.meta_path:
        sys.meta_path.insert(0, FINDER)

    spec = ModuleSpec(name, None, is_package=True)
    spec.submodule_search_locations = [str(folder)]
    package = module_from_spec(spec)
    sys.modules[name] = package

    return package


def require_registry_file(folder: Path, position: int) -> None:
    """Refuse a directory with no registry.py at its root, before its pin is read and before any import.

    Raises:
        RegistryError: no registry.py at the root, by position.
    """

    if not is_file_at(folder / REGISTRY_FILE):
        raise RegistryError(f"sources dir {position}: no {REGISTRY_FILE} at its root")


def registry_module(folder: Path, position: int) -> ModuleType:
    """The directory's registry.py imported under its package.

    Raises:
        RegistryError: no registry.py at the root, or one that does not import, said by the directory's position and the error's kind, an OS error by its errno's words;
            chained to nothing, since a chained frame prints its source line, an adapter's declared values with it.
    """

    require_registry_file(folder, position)
    package_of(folder)
    try:
        return importlib.import_module(f"{package_name(folder)}.registry")
    except RegistryError:
        raise
    except OSError as error:
        refuse(
            RegistryError(
                f"sources dir {position}: {REGISTRY_FILE} does not import: {why(error)}"
            )
        )
    except (ImportError, SyntaxError, NameError, re.error, *CONVERSION_FAULTS) as error:
        # The import machinery's own classes, a name the module body gets wrong, and the conversion faults its code raises, said by the class's name.
        refuse(
            RegistryError(
                f"sources dir {position}: {REGISTRY_FILE} does not import: {type(error).__name__}"
            )
        )


class Known:
    """What this process has loaded of the directories' registries: their sources, and each directory's pin by its package name.

    None until registries() loads a directory. The public registry is read live, never kept. The pin is
    what the cached modules were imported under: a load under another drops them first.
    """

    from_dirs: ClassVar[dict[str, Source]] = {}
    pins: ClassVar[dict[str, PinnedDir]] = {}


KNOWN = Known()


def forgotten(name: str) -> None:
    """The package and every module under it dropped from the module cache, so the next import reads the directory afresh."""

    for key in [
        key for key in sys.modules if key == name or key.startswith(f"{name}.")
    ]:
        del sys.modules[key]


def pinned(folder: Path, position: int) -> PinnedDir:
    """The directory pinned now, before any of its modules import, so a directory that is no clean clone is never imported; a package this process loaded under another pin is dropped first, so the modules the next import caches are the ones the pin hashes.

    Raises:
        CodeError: the directory is outside git, has an uncommitted path or git could not answer, by position and kind.
    """

    pin = PinnedDir(folder, position, directory_code(folder, position))
    name = package_name(folder)
    before = KNOWN.pins.get(name)
    if before is not None and before.code != pin.code:
        forgotten(name)

    KNOWN.pins[name] = pin

    return pin


def loaded(folder: Path, position: int) -> Loaded:
    """The directory's registry: its NAME, a registry name, and its SOURCES, each a Source by its own name, stamped with the directory's origin: the name, and the directory pinned by its tree code before its modules imported.

    Raises:
        RegistryError: the directory or its registry.py is refused, by position and place.
        CodeError: the directory is outside git, has an uncommitted path or git could not answer, by position and kind.
    """

    require_registry_file(folder, position)
    pin = pinned(folder, position)
    module = registry_module(folder, position)
    name = getattr(module, "NAME", None)
    sources = getattr(module, "SOURCES", None)
    if not isinstance(name, str) or re.fullmatch(REGISTRY_NAME, name) is None:
        raise RegistryError(
            f"sources dir {position}: {REGISTRY_FILE}: NAME is no registry name"
        )

    if not isinstance(sources, dict) or any(
        not isinstance(source, Source) or key != source.name
        for key, source in sources.items()
    ):
        raise RegistryError(
            f"sources dir {position}: {REGISTRY_FILE}: SOURCES is no registry"
        )

    origin = Origin(name, pin)

    return Loaded(
        name, {key: replace(source, origin=origin) for key, source in sources.items()}
    )


def adapter_of(source: Source) -> str:
    """The adapter module's own name, the last part of the module its run_of is defined in, a partial unwrapped to the function it carries, whose module would otherwise read as functools."""

    run_of = source.run_of
    while isinstance(run_of, partial):
        run_of = run_of.func

    return run_of.__module__.rsplit(".", 1)[-1]


def merged(registries: Sequence[Loaded]) -> dict[str, Source]:
    """Every source of the registries by name, each stamped with its origin, the public one first.

    Raises:
        RegistryError: a registry name, a source name or an adapter module name present twice, said by the position of the second among the directories and of the source in its registry.
    """

    known: dict[str, Source] = {}
    names: set[str] = set()
    adapters: set[str] = set()
    for position, loaded_registry in enumerate(registries):
        if loaded_registry.name in names:
            raise RegistryError(
                f"sources dir {position}: {REGISTRY_FILE}: NAME names a registry loaded already"
            )

        names.add(loaded_registry.name)
        for index, source in enumerate(loaded_registry.sources.values(), 1):
            if source.name in known:
                raise RegistryError(
                    f"sources dir {position}: source {index} names a source registered already"
                )

            # One registry may list two sources of one module, a subset beside the whole; a second registry may not take a module's name.
            if adapter_of(source) in adapters:
                raise RegistryError(
                    f"sources dir {position}: source {index} names an adapter module of an earlier registry"
                )

            known[source.name] = source

        adapters.update(adapter_of(source) for source in known.values())

    return known


def public() -> Loaded:
    """The package's own registry."""

    return Loaded(registry.NAME, registry.SOURCES)


def known() -> Mapping[str, Source]:
    """Every source registered in this process, by name: the public registry's as it stands, then the directories' last loaded."""

    return {**registry.SOURCES, **KNOWN.from_dirs}


def registries(folders: Sequence[Path]) -> dict[str, Source]:
    """Every source the survey may read: the public registry's and each directory's, in order, each stamped with its origin, kept as what the process knows.

    Raises:
        RegistryError: a directory is refused, or a name is present twice, by position.
        CodeError: a directory is no clean clone, by position and kind.
    """

    sources = merged(
        [
            public(),
            *(loaded(folder, position) for position, folder in enumerate(folders, 1)),
        ]
    )
    Known.from_dirs = {
        name: source
        for name, source in sources.items()
        if source.origin.registry != registry.NAME
    }

    return sources


def pins_of(folders: Sequence[Path]) -> tuple[PinnedDir, ...]:
    """Each directory's pin as this process loaded it, for the workers to hold theirs to; a directory this process never loaded is pinned now."""

    return tuple(
        KNOWN.pins.get(package_name(folder)) or pinned(folder, position)
        for position, folder in enumerate(folders, 1)
    )


def load_pinned(folders: Sequence[Path], pins: Sequence[PinnedDir]) -> None:
    """Each directory held to the pin the parent loaded it under, then its registry imported under its package, as a worker does before its first Work unpickles.

    A directory that moved since the parent loaded it, or is no clean clone now, is refused by
    position and kind before any module of it loads, so no adapter the parent ran is resolved
    against other code.

    Raises:
        RegistryError: a directory's tree is not the pinned one, cannot be read (the code reader's kind), or its registry.py does not import.
    """

    for position, (folder, pin) in enumerate(zip(folders, pins, strict=True), 1):
        require_registry_file(folder, position)
        try:
            now = directory_code(folder, position)
        except CodeError as error:
            refuse(RegistryError(f"{error}"))

        if now != pin.code:
            raise RegistryError(
                f"sources dir {position}: the code moved under the survey"
            )

        KNOWN.pins[package_name(folder)] = pin
        registry_module(folder, position)


# What a Work carries in place of a directory source's functions, which it never pickles by reference: a renamed or moved adapter would fail in multiprocessing's unpickling, the module's path in the traceback.
DETACHED = "a directory source's functions are attached from the worker's own registry before any row is read"


def detached_callable(*args: object, **named: object) -> object:
    """What stands in for a directory source's function outside its reader in a Work: never called."""

    del args, named
    raise RuntimeError(DETACHED)


def detached_groups(
    boundary: Boundary, location: str, columns: Sequence[str], /
) -> list[RowGroup]:
    """What stands in for a directory source's groups function in a Work: never called."""

    del boundary, location, columns
    raise RuntimeError(DETACHED)


def detached_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None, /
) -> Iterator[Row]:
    """What stands in for a directory source's rows function in a Work: never called."""

    del boundary, group, columns, limit
    raise RuntimeError(DETACHED)


DETACHED_READER = Reader(groups=detached_groups, rows=detached_rows)


def code_fields(source: Source) -> tuple[str, ...]:
    """The fields of the source that hold code, in declaration order: a callable, or a Reader of two, whichever field holds it today or tomorrow."""

    return tuple(
        field.name
        for field in fields(source)
        if callable(getattr(source, field.name))
        or isinstance(getattr(source, field.name), Reader)
    )


def detached(source: Source) -> Source:
    """The source as a Work carries it into a worker: a directory source with a stand-in in every field that holds code, so no function of a directory's module is pickled by reference; a public source as it is."""

    if source.origin.pinned_dir is None:
        return source

    stand_ins = {
        name: DETACHED_READER
        if isinstance(getattr(source, name), Reader)
        else detached_callable
        for name in code_fields(source)
    }

    return replace(source, **stand_ins)


def attached(source: Source) -> Source:
    """The source with its own module's code in every field that holds code, from the registry this process loaded under the pin, for a directory source; a public source as it is.

    Raises:
        RegistryError: the registry loaded here names no such source: the code moved under the survey.
    """

    pinned_dir = source.origin.pinned_dir
    if pinned_dir is None:
        return source

    module = sys.modules.get(f"{package_name(pinned_dir.folder)}.registry")
    sources = getattr(module, "SOURCES", None)
    own = sources.get(source.name) if isinstance(sources, dict) else None
    if not isinstance(own, Source):
        raise RegistryError(
            f"sources dir {pinned_dir.position}: the code moved under the survey"
        )

    return replace(source, **{name: getattr(own, name) for name in code_fields(source)})

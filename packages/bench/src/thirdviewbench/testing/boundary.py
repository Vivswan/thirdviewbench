"""The boundary scanner: each line of a module that names a hub primitive or reads or lists the disk itself, read from its syntax tree.

The hub's and the system's primitives are named in declared.py, where the boundary is, and in
hub.py, where they live, and nowhere else in a sources tree, so no reader or adapter can read a
location the declaration excludes or print its path. Each tree's census walks its own modules and
calls direct_calls on each.
"""

import ast
from pathlib import Path

HUB_MODULE = "thirdviewbench.data.survey.sources.formats.hub"
FORMATS = "thirdviewbench.data.survey.sources.formats"
FACADE = "thirdviewbench.adapters"

# The modules a `hub` name is imported from: the formats package, and the facade a sources tree outside this repository takes every public name through.
HUB_HOMES = frozenset({FORMATS, FACADE})

# The hub's primitives behind the boundary, by hub.py's names: the open, the probe, the listing, the stream, the retry wrapper, the client and its raw requests.
HUB_PRIMITIVES = frozenset(
    {
        "opened",
        "HubFile",
        "hub_entries",
        "streamed",
        "with_retries",
        "hub_client",
        "tree_page",
        "ranged",
        "files_at",
        "revision_record",
    }
)

# The system's reads and listings, as a path's or a module's attribute, beside the built-in open.
DISK_PRIMITIVES = frozenset(
    {
        "open",
        "read_bytes",
        "read_text",
        "stat",
        "rglob",
        "glob",
        "iterdir",
        "scandir",
        "listdir",
        "walk",
    }
)


def resolved(node: ast.ImportFrom, package: str | None) -> str:
    """The module an import-from names in full: as written when absolute, else the module's own package climbed `level - 1` steps with the written part under it; a relative import in a module of unknown package stays as written."""

    if not node.level or package is None:
        return node.module or ""

    base = package.split(".")
    parent = base[: len(base) - (node.level - 1)]

    return ".".join([*parent, node.module] if node.module else parent)


def hub_names(tree: ast.AST, package: str | None) -> set[str]:
    """Every name the module binds to hub.py: `hub` itself or an alias, by `import ... as`, or by `from ... import hub [as]` out of the formats package or the facade, absolute or relative."""

    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == HUB_MODULE
            )

        if isinstance(node, ast.ImportFrom) and resolved(node, package) in HUB_HOMES:
            names.update(
                alias.asname or "hub" for alias in node.names if alias.name == "hub"
            )

    return names


def hub_calls(tree: ast.AST, package: str | None) -> list[tuple[int, str]]:
    """Each line of the module that names a hub primitive directly: imported from hub.py, absolutely or relatively, or reached through any name bound to hub.py, or through the module's full dotted path."""

    names = hub_names(tree, package)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and resolved(node, package) == HUB_MODULE:
            found.extend(
                (node.lineno, f"imports {alias.name} from hub")
                for alias in node.names
                if alias.name in HUB_PRIMITIVES
            )

        if not isinstance(node, ast.Attribute) or node.attr not in HUB_PRIMITIVES:
            continue

        through = ast.unparse(node.value)
        if through in names or through == HUB_MODULE:
            found.append((node.lineno, f"{through}.{node.attr}"))

    return found


def disk_calls(tree: ast.AST) -> list[tuple[int, str]]:
    """Each line of the module that calls a system read or listing itself: a path's read, stat or walk, os.walk, or open(); an open over a stream, by fileobj, is none, qualified or imported bare."""

    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        called = node.func
        # tarfile's and gzip's open over a stream already read: the fileobj keyword is the standard library's own mark, on the qualified call and on the bare name imported from the module alike.
        over_stream = any(keyword.arg == "fileobj" for keyword in node.keywords)
        if isinstance(called, ast.Name) and called.id == "open":
            if not over_stream:
                found.append((node.lineno, "open()"))
            continue

        if not isinstance(called, ast.Attribute) or called.attr not in DISK_PRIMITIVES:
            continue

        on_os = isinstance(called.value, ast.Name) and called.value.id == "os"
        if called.attr == "walk" and not on_os:
            continue

        if called.attr == "open" and over_stream:
            continue

        # zipfile's member stream over an archive already open, called by the class's own full name.
        if called.attr == "open" and ast.unparse(called.value) == "zipfile.ZipFile":
            continue

        found.append((node.lineno, f".{called.attr}()"))

    return found


def direct_calls(
    module: Path, with_disk: bool, package: str | None = None
) -> list[str]:
    """Every direct call of a primitive in the module, the hub's always and the system's when asked, each as `name:line: what` in line order; `package` is the module's own, which a relative import resolves against."""

    tree = ast.parse(module.read_text(encoding="utf-8"))
    found = hub_calls(tree, package)
    if with_disk:
        found.extend(disk_calls(tree))

    return [f"{module.name}:{line}: {what}" for line, what in sorted(found)]

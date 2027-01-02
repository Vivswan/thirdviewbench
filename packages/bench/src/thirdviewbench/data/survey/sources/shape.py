"""The public registry's shape as the public guard reads it, through Python's own parser: the pillars BLOCKS declares and every import by the module it names, or the refusal by line and kind, so no registry read otherwise passes with a check skipped.

scripts/public-guard.mts runs this file under the interpreter uv finds over the registry of each
commit a push publishes, the source on stdin and one JSON object on stdout: the pillars and the
imports, each import the module it names with the line of the name, or `refused` with the kind and
the line, null where the whole file is the place. A relative import resolves against the registry's
own package, and `import a.b as c` names a.b alone. Stdlib alone, so it runs outside the project's
environment too, and it never imports the registry it reads.
"""

import ast
import json
import sys
from dataclasses import asdict, dataclass

# The registry's own package, which a relative import resolves against.
PACKAGE = "thirdviewbench.data.survey.sources"

# The name the registry binds its pillar blocks to.
BLOCKS = "BLOCKS"


@dataclass(frozen=True)
class Refused:
    """Why the registry is not read: the kind, and the line, None where the whole file is the place."""

    kind: str
    line: int | None = None


def targets_of(node: ast.stmt) -> list[ast.expr]:
    """The names a statement binds, for an assignment with or without an annotation; none for any other statement."""

    if isinstance(node, ast.Assign):
        return node.targets
    if isinstance(node, ast.AnnAssign):
        return [node.target]

    return []


def blocks_of(module: ast.Module) -> ast.Dict | Refused:
    """The dict literal the module binds BLOCKS to, once, at module level; else the refusal."""

    bound = [
        node
        for node in module.body
        if any(
            isinstance(target, ast.Name) and target.id == BLOCKS
            for target in targets_of(node)
        )
    ]
    if len(bound) != 1:
        return Refused("no one BLOCKS binding")

    value = getattr(bound[0], "value", None)
    if not isinstance(value, ast.Dict):
        return Refused("BLOCKS is no dict literal", bound[0].lineno)

    return value


def pillars_of(blocks: ast.Dict) -> list[str] | Refused:
    """BLOCKS's keys, each a string constant, at least one; else the refusal by the key's line."""

    pillars: list[str] = []
    for key in blocks.keys:
        if key is None:
            return Refused("BLOCKS unpacks a mapping", blocks.lineno)

        if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
            return Refused("a BLOCKS key is no string", key.lineno)

        pillars.append(key.value)

    if not pillars:
        return Refused("BLOCKS is empty", blocks.lineno)

    return pillars


def base_of(node: ast.ImportFrom) -> str | None:
    """The package a from-import reads from, a relative one resolved against the registry's package; None when it climbs above it."""

    if node.level == 0:
        return node.module or ""

    parts = PACKAGE.split(".")
    climbed = node.level - 1
    if climbed >= len(parts):
        return None

    kept = parts[: len(parts) - climbed]

    return ".".join([*kept, node.module] if node.module else kept)


def imports_of(module: ast.Module) -> list[dict[str, int | str]] | Refused:
    """Every module the registry's imports name, with the line of each name; a star import or a relative import above the package refuses."""

    found: list[dict[str, int | str]] = []
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            found.extend(
                {"module": alias.name, "line": alias.lineno} for alias in node.names
            )
        if not isinstance(node, ast.ImportFrom):
            continue

        base = base_of(node)
        if base is None:
            return Refused("a relative import above the package", node.lineno)

        for alias in node.names:
            if alias.name == "*":
                return Refused("a star import", alias.lineno)

            module_name = f"{base}.{alias.name}" if base else alias.name
            found.append({"module": module_name, "line": alias.lineno})

    return found


def shape_of(source: str) -> dict[str, object]:
    """The registry's shape, JSON-ready: its pillars and imports, or `refused` with the kind and the line."""

    try:
        module = ast.parse(source)
    except SyntaxError as error:
        return {"refused": asdict(Refused("does not parse", error.lineno))}
    except ValueError:
        return {"refused": asdict(Refused("does not parse"))}

    blocks = blocks_of(module)
    if isinstance(blocks, Refused):
        return {"refused": asdict(blocks)}

    pillars = pillars_of(blocks)
    if isinstance(pillars, Refused):
        return {"refused": asdict(pillars)}

    imports = imports_of(module)
    if isinstance(imports, Refused):
        return {"refused": asdict(imports)}

    return {"pillars": pillars, "imports": imports}


if __name__ == "__main__":
    json.dump(shape_of(sys.stdin.read()), sys.stdout)

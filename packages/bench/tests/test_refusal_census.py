"""A census over the tree's command-line refusals: no ArgumentTypeError and no parser error() call renders the text the operator supplied or a built-in exception's string.

The rule and its engine are the package's (thirdviewbench.testing.refusals), the one a sources
tree outside this repository calls over its own modules; this module holds this tree's scope, every
module under src/thirdviewbench found by the census itself, so a module that builds a parser
through another's helper is covered as the command modules are, and the --out flags' census beside
it.
"""

import ast
from pathlib import Path

import pytest

from thirdviewbench.testing import (
    census,
    package_modules,
    package_types,
    registered_types,
)
from thirdviewbench.workers import PACKAGE

SOURCE = PACKAGE / "src" / "thirdviewbench"

# The modules censused: every module of the package, so the scope is the tree's and no parser built outside a cli module escapes it.
MODULES = package_modules()

# The types a --out flag takes: the house folder guards, the scan's wrapper over the first, and the file guards, output_file and the draft's wrapper over it; any other type resolves the operator's text itself.
OUT_TYPES = {
    "output_folder",
    "given_output_folder",
    "out_folder",
    "output_file",
    "records_file",
}

# The --out flags sanctioned outside OUT_TYPES, by the module's path under the package and the reason: none today.
SANCTIONED_OUTS: dict[str, str] = {}


def test_no_refusal_of_the_tree_renders_the_supplied_text_or_a_built_in_exceptions_string() -> (
    None
):
    """A refusal that interpolated the text it refused, or an exception whose string carried a path the operator typed, echoed a key typed in the wrong place: the census over every module holds no such call."""

    types = package_types()

    assert [
        finding for module in MODULES for finding in census(module, PACKAGE, types)
    ] == []


@pytest.mark.parametrize("planted_in", ["tier", "source"])
def test_two_parsers_over_one_predicate_are_each_read_at_their_own_raise(
    tmp_path: Path, planted_in: str
) -> None:
    """Two names under one folder rule are parsed by two registered functions over a shared predicate, each raising its own refusal.

    A plant of the supplied text in either parser's refusal is found at that parser's line,
    where a raise delegated to an unregistered helper would hide it.
    """

    refusals = {
        "tier": 'f"no tier name: {text}"' if planted_in == "tier" else '"no tier name"',
        "source": 'f"no source name: {text}"'
        if planted_in == "source"
        else '"no source name"',
    }
    planted = tmp_path / "planted.py"
    source = (
        "import argparse\nimport re\n\n\n"
        "def outside(text: str) -> bool:\n"
        '    return re.fullmatch("[a-z]+", text) is None\n'
        "\n\n"
        "def tier_name(text: str) -> str:\n"
        "    if outside(text):\n"
        f"        raise argparse.ArgumentTypeError({refusals['tier']})\n"
        "    return text\n"
        "\n\n"
        "def source_name(text: str) -> str:\n"
        "    if outside(text):\n"
        f"        raise argparse.ArgumentTypeError({refusals['source']})\n"
        "    return text\n"
        "\n\n"
        "def parser() -> argparse.ArgumentParser:\n"
        "    built = argparse.ArgumentParser()\n"
        '    built.add_argument("--tier", type=tier_name)\n'
        '    built.add_argument("--source", type=source_name)\n'
        "    return built\n"
    )
    planted.write_text(source, encoding="utf-8")
    # The planted parser's raise is the one line of the generated text that holds its f-string.
    line = next(
        number
        for number, text in enumerate(source.splitlines(), 1)
        if refusals[planted_in] in text
    )

    assert census(planted, tmp_path, registered_types([planted])) == [
        f"planted.py:{line}: the f-string renders text"
    ]


def test_a_module_outside_the_command_modules_that_renders_the_supplied_text_is_found(
    tmp_path: Path,
) -> None:
    """The scope is the tree's and the rule is by position: a module that builds its parser through a helper and interpolates the text it refused, under a parameter named neither text nor value, is found by the same census.

    A list of command modules and a list of parameter names would both have left it out.
    """

    planted = tmp_path / "planted.py"
    planted.write_text(
        "import argparse\n\n\n"
        "def cap(raw: str) -> int:\n"
        "    try:\n"
        "        return int(raw)\n"
        "    except ValueError as error:\n"
        '        raise argparse.ArgumentTypeError(f"{raw} is no cap") from error\n'
        "\n\n"
        "def parser() -> argparse.ArgumentParser:\n"
        "    built = argparse.ArgumentParser()\n"
        '    built.add_argument("--cap", type=cap)\n'
        "    return built\n",
        encoding="utf-8",
    )

    assert census(planted, tmp_path, registered_types([planted])) == [
        "planted.py:8: the f-string renders raw"
    ]


def test_a_folded_message_is_judged_by_what_it_folds(tmp_path: Path) -> None:
    """A refusal folds its message through one_line so a typed line break never splits a line, and the fold renders nothing of its own, so the census judges the folded text.

    A folded f-string rendering the supplied text is found at its line; a folded literal and a
    folded constant pass.
    """

    planted = tmp_path / "planted.py"
    planted.write_text(
        "import argparse\n\n"
        'UNUSABLE = "a path the system cannot look at"\n\n\n'
        "def one_line(text: str) -> str:\n"
        '    return text.replace("\\n", " ")\n\n\n'
        "def cap(raw: str) -> int:\n"
        "    try:\n"
        "        return int(raw)\n"
        "    except ValueError as error:\n"
        '        raise argparse.ArgumentTypeError(one_line(f"{raw} is no cap")) from error\n\n\n'
        "def run(args: argparse.Namespace) -> None:\n"
        "    if args.cap is None:\n"
        '        args.command.error(one_line("--cap: a number is wanted"))\n'
        "    if args.cap < 0:\n"
        '        args.command.error(one_line(f"--cap: {UNUSABLE}"))\n\n\n'
        "def parser() -> argparse.ArgumentParser:\n"
        "    built = argparse.ArgumentParser()\n"
        '    built.add_argument("--cap", type=cap)\n'
        "    return built\n",
        encoding="utf-8",
    )

    assert census(planted, tmp_path, registered_types([planted])) == [
        "planted.py:14: the f-string renders raw"
    ]


def test_a_supplied_parameter_is_known_by_its_position_whatever_its_case(
    tmp_path: Path,
) -> None:
    """The supplied text is the type function's first positional parameter by position, so an uppercase name of it is no module constant: rendered bare or folded, it is found at its line."""

    planted = tmp_path / "planted.py"
    planted.write_text(
        "import argparse\n\n\n"
        "def one_line(text: str) -> str:\n"
        '    return text.replace("\\n", " ")\n\n\n'
        "def cap(RAW: str) -> int:\n"
        "    if not RAW:\n"
        "        raise argparse.ArgumentTypeError(RAW)\n"
        '    if RAW == "-":\n'
        "        raise argparse.ArgumentTypeError(one_line(RAW))\n"
        "    return int(RAW)\n\n\n"
        "def parser() -> argparse.ArgumentParser:\n"
        "    built = argparse.ArgumentParser()\n"
        '    built.add_argument("--cap", type=cap)\n'
        "    return built\n",
        encoding="utf-8",
    )

    assert census(planted, tmp_path, registered_types([planted])) == [
        "planted.py:10: the message is no literal and no f-string",
        "planted.py:12: the message is no literal and no f-string",
    ]


def type_name(typed: ast.expr | None) -> str:
    """The name a --out flag's type keyword gives, as a line says it: a plain name as itself, any other expression as written, and none as untyped."""

    if typed is None:
        return "untyped"

    if isinstance(typed, ast.Name):
        return typed.id

    return ast.unparse(typed)


def out_flags(module: Path, root: Path = SOURCE) -> list[str]:
    """Every `--out` a parser of the module declares, among whatever option strings stand beside it, with a type outside OUT_TYPES, one line each: the module's path under `root`, the line, and the type's name."""

    findings = []
    for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue

        if node.func.attr != "add_argument" or not node.args:
            continue

        options = [word.value for word in node.args if isinstance(word, ast.Constant)]
        if "--out" not in options:
            continue

        typed = next((word.value for word in node.keywords if word.arg == "type"), None)
        name = type_name(typed)
        if name not in OUT_TYPES:
            findings.append(
                f"{module.relative_to(root)}:{node.lineno}: --out typed {name}"
            )

    return findings


def test_every_out_flag_of_the_tree_goes_through_a_house_output_guard() -> None:
    """Every `--out` a parser of the tree declares is typed by a house output guard or a wrapper over one, so an empty name, a file or a tracked place is refused at the flag before any run writes.

    A module in SANCTIONED_OUTS stands outside the rule by its reason. Three commands once took a bare Path, and
    `--out ""` wrote into the working directory.
    """

    found = [
        finding
        for module in MODULES
        if str(module.relative_to(SOURCE)) not in SANCTIONED_OUTS
        for finding in out_flags(module)
    ]

    assert found == []


def test_an_out_flag_typed_as_a_bare_path_is_found(tmp_path: Path) -> None:
    """The rule is read from the parser call itself: a planted `--out` taking a bare Path, one with no type at all, and one declared after a short option are all found by line and type.

    The short-option form once slipped past a read of the first option string alone.
    """

    planted = tmp_path / "planted.py"
    planted.write_text(
        "import argparse\nfrom pathlib import Path\n\n\n"
        "def arguments() -> argparse.Namespace:\n"
        "    parser = argparse.ArgumentParser()\n"
        '    parser.add_argument("--out", type=Path, required=True)\n'
        '    parser.add_argument("--out", required=True)\n'
        '    parser.add_argument("-o", "--out", type=Path, required=True)\n'
        "    return parser.parse_args()\n",
        encoding="utf-8",
    )

    findings = out_flags(planted, tmp_path)

    assert [finding.split(": ", 1)[1] for finding in findings] == [
        "--out typed Path",
        "--out typed untyped",
        "--out typed Path",
    ]


# The folder of read-time forwards and one-off rewrites that no longer exists: a record whose shape changed is regenerated, never read through a shim.
MIGRATIONS = SOURCE / "contracts" / "migrations"
MIGRATIONS_MODULE = "thirdviewbench.contracts.migrations"

# The members a contract once kept for a record from before a field: the forward's mark and its kind on an audit line, and the unrecorded arm of a code, a revision or an endpoint group.
OLD_SHAPE_FIELDS = {"forwarded_by", "left_as_reported"}
OLD_SHAPE_WORD = "unrecorded"
OLD_SHAPE_CLASS = "Unrecorded"


def imported_migrations(module: Path) -> list[str]:
    """Every import of the module that names the migrations package or a module under it, as the line spells it."""

    found = []
    for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            names = [
                node.module,
                *(f"{node.module}.{alias.name}" for alias in node.names),
            ]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue

        found.extend(name for name in names if name.startswith(MIGRATIONS_MODULE))

    return found


def old_shape_arms(module: Path) -> list[str]:
    """Every arm a contract keeps for an old shape alone: a field named as the forward's mark or kind, a Literal member spelling the unrecorded word, or a class named after it, each by its line."""

    found = []
    for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in OLD_SHAPE_FIELDS:
                found.append(f"{module.name}:{node.lineno}: {node.target.id}")
        elif isinstance(node, ast.ClassDef) and node.name.startswith(OLD_SHAPE_CLASS):
            found.append(f"{module.name}:{node.lineno}: class {node.name}")
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if node.value.id != "Literal":
                continue

            members = (
                node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            )
            if any(
                isinstance(m, ast.Constant) and m.value == OLD_SHAPE_WORD
                for m in members
            ):
                found.append(f"{module.name}:{node.lineno}: Literal {OLD_SHAPE_WORD}")

    return found


def test_no_migrations_package_exists_and_no_module_of_the_tree_imports_one() -> None:
    """The package knows the current shape alone: no module under contracts/migrations (a stale bytecode cache there is no module), and no module under the package imports a module of that name, so no reader brings a stored record forward."""

    assert sorted(MIGRATIONS.rglob("*.py")) == []
    assert {
        module.relative_to(SOURCE).as_posix(): imported_migrations(module)
        for module in MODULES
        if imported_migrations(module)
    } == {}


def test_no_contract_keeps_an_arm_for_an_old_shape() -> None:
    """Every contract field is required or absent by the current shape: no forwarded_by or left_as_reported member, no Literal spelling unrecorded, and no class named after it under contracts/."""

    assert [
        arm
        for module in sorted((SOURCE / "contracts").rglob("*.py"))
        for arm in old_shape_arms(module)
    ] == []

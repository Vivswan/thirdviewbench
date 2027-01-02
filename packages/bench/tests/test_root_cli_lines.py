"""Every line the root commands display passes through the one place that folds a line break: a flag's text as typed, a listing name or an error's place can hold one, and a line that splits in two misreads the next line as a second problem.

The module data/build/cli.py keeps two primitives, line_out and line_err, each a print of one_line
over its text, and nothing else of the module prints, writes to stdout or stderr, hands lines to the
shared problem tail, or gives argparse a message outside one_line. This census reads the module's
syntax tree and names each breach by its function and line, so a new displayed line tomorrow is
written through the primitives or named here; its negative controls plant each breach in a source
of the module's shape and read it back.
"""

import ast
from pathlib import Path

import pytest

import thirdviewbench.data.build.cli as cli_module

# The module read, and the two functions that alone may print.
CLI = Path(cli_module.__file__)
PRIMITIVES = ("line_out", "line_err")

# The shared problem tail of arguments.py, which prints each line unchanged: the root commands end on their own tail instead.
SHARED_TAIL = "exit_on_problems"

# The argparse method whose message reaches stderr as given.
PARSER_ERROR = "error"

# A planted breach of each kind, written as a function of the module's shape, and the finding it must give.
PLANTED = {
    "a bare print": (
        "def planted(text: str) -> None:\n    print(text)\n",
        "planted:2: print outside line_out and line_err",
    ),
    "a write to stderr": (
        "def planted(text: str) -> None:\n    sys.stderr.write(text)\n",
        "planted:2: sys.stderr outside line_out and line_err",
    ),
    "a stdout attribute": (
        "def planted(text: str) -> None:\n    sys.stdout.flush()\n",
        "planted:2: sys.stdout outside line_out and line_err",
    ),
    "the shared tail": (
        "def planted(problems: list[str]) -> None:\n    exit_on_problems(problems, 'under x')\n",
        "planted:2: exit_on_problems, the shared tail, prints each line unchanged",
    ),
    "an argparse message outside one_line": (
        "def planted(args: argparse.Namespace, text: str) -> None:\n    args.command.error(f'--report: {text}')\n",
        "planted:2: a parser error message outside one_line",
    ),
}


def enclosing(tree: ast.Module) -> dict[ast.AST, str]:
    """Every node of the tree by the name of the function it sits in, module level as an empty name."""

    names: dict[ast.AST, str] = {}

    def walk(node: ast.AST, name: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = name
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = child.name
            names[child] = inner
            walk(child, inner)

    walk(tree, "")

    return names


def is_one_line_call(node: ast.expr) -> bool:
    """Whether the expression is a call of one_line."""

    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "one_line"
    )


def breaches(source: str) -> list[str]:
    """Every displayed line of the source outside the primitives, each as function:line: the breach.

    A print or a sys.stdout or sys.stderr attribute outside line_out and line_err, a call of the
    shared tail anywhere, and a parser error whose one argument is not a one_line call.
    """

    tree = ast.parse(source)
    inside = enclosing(tree)
    found = []
    for node in ast.walk(tree):
        where = inside.get(node, "")
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "print" and where not in PRIMITIVES:
                found.append(f"{where}:{line}: print outside line_out and line_err")

            if node.func.id == SHARED_TAIL:
                found.append(
                    f"{where}:{line}: {SHARED_TAIL}, the shared tail, prints each line unchanged"
                )

        parser_error = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == PARSER_ERROR
        )
        if parser_error and not (
            len(node.args) == 1 and not node.keywords and is_one_line_call(node.args[0])
        ):
            found.append(f"{where}:{line}: a parser error message outside one_line")

        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "sys"
            and node.attr in ("stdout", "stderr")
            and where not in PRIMITIVES
        ):
            found.append(
                f"{where}:{line}: sys.{node.attr} outside line_out and line_err"
            )

    return sorted(found)


def test_every_displayed_line_of_the_root_commands_passes_through_the_primitives() -> (
    None
):
    """What would drift silently: a new print, a write to a stream, a line handed to the shared tail or an argparse message outside one_line would split a displayed line on a text with a line break in it.

    Over the module as it is, the census finds nothing.
    """

    assert breaches(CLI.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    ("source", "finding"), list(PLANTED.values()), ids=list(PLANTED)
)
def test_each_planted_breach_is_named_by_its_function_and_line(
    source: str, finding: str
) -> None:
    """The negative control: each breach planted in a source of the module's shape, the two primitives after it, is found and named by its line, and the primitives alone are not."""

    primitives = (
        "def line_out(text: str) -> None:\n    print(one_line(text))\n\n"
        "def line_err(text: str) -> None:\n    print(one_line(text), file=sys.stderr)\n\n"
    )

    assert breaches(source + primitives) == [finding]
    assert breaches(primitives) == []

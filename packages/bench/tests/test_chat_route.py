"""The census over the shared chat route: an ordered Route answers by arrival, so a list of two or more distinct answers never meets a window above one.

Two calls in flight reach the route in either order, so a pin under such a window answers each
request by its content, as test_draft.py's NamedRoute does. Twice an ordered route under a window
of two landed its answer on the wrong request on some interpreters: the classify stop pin's held
503, and the draft window pin's facts reply.

Not read: an answer list a name stands for, a tuple literal, and answers passed by keyword; the
census reads the list literal in a Route or exchanged call's first argument alone. A route held
by a `with ... as` name, or reaching a nested function as a closure, is not followed either.
"""

import ast

import pytest

from thirdviewbench.workers import PACKAGE

TESTS = PACKAGE / "tests"

# The calls whose first argument is the ordered route's answer list: the route itself, and the helper of each module that builds one.
ANSWER_TAKERS = ("Route", "exchanged")

# The calls that take a window, by the position of the window among their positional arguments: drafted(client, posting, requests, window), classified(client, posting, texts, requests, window).
WINDOW_TAKERS = {"drafted": 3, "classified": 4}

# The shapes the census must read as it says: each incident's form and its kin fault, and the forms beside them do not.
PLANTS = [
    (
        "the draft window pin fed by arrival order",
        "def test_pin():\n    exchanged([TEXT, FACTS, TEXT], [A, B, C], window=2)\n",
        ["planted.py:2: [FACTS, TEXT] under window 2"],
    ),
    (
        "the classify stop pin's held status by arrival order",
        "def test_pin():\n    route = Route([Canned('unavailable.json', 503), OK], R)\n    client = client_of(E, V, route.client())\n    list(classified(client, posting, P, [T, T], 2))\n",
        ["planted.py:2: [Canned('unavailable.json', 503), OK] under window 2"],
    ),
    (
        "a route built inline in the call that consumes it",
        "def test_pin():\n    list(classified(client_of(E, V, Route([A, B], R).client()), posting, P, [T], 2))\n",
        ["planted.py:2: [A, B] under window 2"],
    ),
    (
        "one answer repeated under a window",
        "def test_pin():\n    exchanged([OK, OK], window=2)\n",
        [],
    ),
    (
        "distinct answers under window 1",
        "def test_pin():\n    route = Route([A, B], R)\n    client = client_of(E, V, route.client())\n    list(classified(client, posting, P, [T, T], 1))\n",
        [],
    ),
    (
        "a route keyed by the request under a window",
        "def test_pin():\n    route = NamedRoute({'a': [A], 'b': [B]})\n    list(drafted(client, posting, [T, T], 2))\n",
        [],
    ),
    (
        "another call's window in the same function",
        "def test_pin():\n    route = Route([DECLINED, OK], R)\n    exchanged([OK, OK], requests, window=2)\n    client = client_of(E, V, route.client())\n    list(classified(client, posting, P, [T], 1))\n",
        [],
    ),
    (
        "a nested function's window",
        "def test_pin():\n    route = Route([DECLINED, OK], R)\n\n    def inner():\n        list(classified(other, posting, P, [T], 2))\n\n    list(classified(client_of(E, V, route.client()), posting, P, [T], 1))\n",
        [],
    ),
    (
        "a client name rebound to another route before the window",
        (
            "def test_pin():\n    route = Route([DECLINED, OK], R)\n    client = client_of(E, V, route.client())\n"
            "    list(classified(client, posting, P, [T], 1))\n    client = client_of(E, V, other.client())\n    list(classified(client, posting, P, [T], 2))\n"
        ),
        [],
    ),
    (
        "a client name rebound to the route before the window",
        (
            "def test_pin():\n    client = client_of(E, V, other.client())\n    list(classified(client, posting, P, [T], 1))\n"
            "    route = Route([DECLINED, OK], R)\n    client = client_of(E, V, route.client())\n    list(classified(client, posting, P, [T], 2))\n"
        ),
        ["planted.py:4: [DECLINED, OK] under window 2"],
    ),
    (
        "a walrus rebinding the client to another route inside the window's call",
        "def test_pin():\n    route = Route([DECLINED, OK], R)\n    client = client_of(E, V, route.client())\n    list(classified(client, posting, P, [T], 1))\n    list(classified((client := client_of(E, V, other.client())), posting, P, [T], 2))\n",
        [],
    ),
    (
        "a walrus binding the client to the route inside the window's call",
        "def test_pin():\n    route = Route([DECLINED, OK], R)\n    list(classified((client := client_of(E, V, route.client())), posting, P, [T], 2))\n",
        ["planted.py:2: [DECLINED, OK] under window 2"],
    ),
]


def call_name(call: ast.Call) -> str:
    """The name a call is made by: a bare name, the attribute of a dotted one, empty for any other callee."""

    if isinstance(call.func, ast.Name):
        return call.func.id

    if isinstance(call.func, ast.Attribute):
        return call.func.attr

    return ""


def distinct_answers(call: ast.Call) -> list[str] | None:
    """The distinct answers of a Route or exchanged call whose first argument is a list literal, sorted by their text; None for any other call, or a list a name stands for."""

    if call_name(call) not in ANSWER_TAKERS or not call.args:
        return None

    answers = call.args[0]
    if not isinstance(answers, ast.List):
        return None

    return sorted({ast.unparse(item) for item in answers.elts})


def window_of(call: ast.Call) -> str | None:
    """The window a call passes, as its text: the window keyword's value, else the positional at the callee's window position; None where the call passes none."""

    for keyword in call.keywords:
        if keyword.arg == "window":
            return ast.unparse(keyword.value)

    position = WINDOW_TAKERS.get(call_name(call))
    if position is not None and len(call.args) > position:
        return ast.unparse(call.args[position])

    return None


def own_nodes(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
    """Every node of `function`'s body short of nested functions, classes and lambdas, which bind their own names."""

    found: list[ast.AST] = []
    pending: list[ast.AST] = list(function.body)
    while pending:
        node = pending.pop()
        found.append(node)
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue

        pending.extend(ast.iter_child_nodes(node))

    return found


def names_in(target: ast.AST) -> set[str]:
    """Every name a target binds: a name, a tuple's or list's names, a starred one's; none for a store into a subscript or an attribute."""

    if isinstance(target, ast.Name):
        return {target.id}

    if isinstance(target, (ast.Tuple, ast.List)):
        return {name for item in target.elts for name in names_in(item)}

    if isinstance(target, ast.Starred):
        return names_in(target.value)

    return set()


def mentions(node: ast.AST, names: set[str]) -> bool:
    """Whether a name among `names` is read anywhere under `node`; a store into one (an assignment or walrus target) is no read."""

    return any(
        isinstance(part, ast.Name)
        and isinstance(part.ctx, ast.Load)
        and part.id in names
        for part in ast.walk(node)
    )


def holds(node: ast.AST, call: ast.Call) -> bool:
    """Whether `call` sits anywhere under `node`, `node` itself included."""

    return any(part is call for part in ast.walk(node))


def windows_met(route: ast.Call, nodes: list[ast.AST]) -> list[str]:
    """The windows the calls of a function pass while taking `route`, or a name holding it at that point.

    Read in source order, an assignment reading the route or a holding name binds its targets
    to it, and a later assignment of another value frees them.
    """

    placed = sorted(
        (node for node in nodes if isinstance(node, (ast.stmt, ast.expr))),
        key=lambda node: (node.lineno, node.col_offset),
    )
    bound: set[str] = set()
    met: list[str] = []
    for node in placed:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            if node.value is None:
                continue

            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {name for target in targets for name in names_in(target)}
            taken = holds(node.value, route) or mentions(node.value, bound)
            bound = bound | names if taken else bound - names
        elif isinstance(node, ast.Call):
            window = window_of(node)
            if window is not None and (holds(node, route) or mentions(node, bound)):
                met.append(window)

    return met


def route_faults(module: str, tree: ast.Module) -> list[str]:
    """Every list of two or more distinct answers in `tree` that meets a window other than 1.

    An exchanged call is judged by its own window; a Route by the window of each call in the
    same function that takes the route, or a name holding it at that point, among its arguments.
    """

    faults: list[str] = []
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for function in functions:
        nodes = own_nodes(function)
        calls = sorted(
            (node for node in nodes if isinstance(node, ast.Call)),
            key=lambda call: call.lineno,
        )

        for call in calls:
            answers = distinct_answers(call)
            if answers is None or len(answers) < 2:
                continue

            if call_name(call) == "exchanged":
                own = window_of(call)
                windows = [] if own is None else [own]
            else:
                windows = windows_met(call, nodes)

            listed = ", ".join(answers)
            faults.extend(
                f"{module}:{call.lineno}: [{listed}] under window {window}"
                for window in windows
                if window != "1"
            )

    return faults


def test_no_ordered_route_with_distinct_answers_serves_a_window_above_one() -> None:
    """Across tests/*.py no Route or exchanged list of two or more distinct answers meets a window other than 1, since the ordered route answers by arrival and two calls in flight arrive in either order.

    The walk's reach: the two modules whose pins met the class are among the files read.
    """

    modules = sorted(TESTS.glob("*.py"))
    found = [
        fault
        for path in modules
        for fault in route_faults(
            path.name, ast.parse(path.read_text(encoding="utf-8"))
        )
    ]

    assert {"test_draft.py", "test_classify.py"} <= {path.name for path in modules}
    assert found == []


@pytest.mark.parametrize(
    ("case", "source", "faults"), PLANTS, ids=[case for case, _, _ in PLANTS]
)
def test_the_census_reads_each_planted_shape_as_it_says(
    case: str, source: str, faults: list[str]
) -> None:
    """The census is seen failing on its bug and passing on its neighbours.

    The incidents' forms and their kin (the inline call, a client rebound to the route by an
    assignment or a walrus) are reported by line, list and window; the forms beside them (a
    repeated answer, a window of 1, a keyed route, another call's window, a nested function's,
    a client rebound to another route) are not.
    """

    assert route_faults("planted.py", ast.parse(source)) == faults, case

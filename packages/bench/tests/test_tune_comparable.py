"""The reading-comparability check at the entry of every combiner.

Two readings over the same units asked under different prompts files combine into no result. The
mean, the KL and the gate refused them while delta_under and noise_of took them, so a bootstrap
delta of 0.0 and a Round-0 noise of 0.0 once read as agreement across prompts files; one shared
check now stands at every combiner's entry, with the refusal by the call and the view, never a hash.
"""

import ast
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from helpers.tune import LEAVES, synthetic

import thirdviewbench.data.tune as tune_package
from thirdviewbench.contracts.refusal import Place
from thirdviewbench.data.tune.constants import FIND
from thirdviewbench.data.tune.gate import delta_under
from thirdviewbench.data.tune.reading import Reading
from thirdviewbench.data.tune.spreads import (
    baseline_reading,
    baseline_tune_reading,
    exact_reading,
    noise_of,
    pairing_reading,
    section_noise,
    view_noise,
)

OTHER_PROMPTS = "ab" * 32
MEASURED = list(LEAVES[:2])
WHERE = Place("runs.json")
# The three halves of the check itself, which the census over the takers of a run list leaves out.
CHECKERS = {"same_units", "same_prompts", "comparable"}
# A parameter typed over a sequence of readings, however the sequence is spelled: the abstract kinds and the builtins, the fixed and the variadic tuple alike.
RUN_LIST = re.compile(
    r"\b(Sequence|Iterable|Collection|Iterator|list|tuple|set|frozenset)\[Reading\b"
)
# Every spelling of a taker the census must find, and the one it must not credit: a parent whose nested helper alone runs the check.
PLANTED_TAKERS = """\
from collections.abc import Sequence

from thirdviewbench.data.tune.reading import Reading, comparable


def ordinary(runs: Sequence[Reading]) -> None: ...


def variadic(runs: tuple[Reading, ...]) -> None: ...


def starred(*runs: Reading) -> None: ...


async def stream(runs: list[Reading]) -> None: ...


def parent(runs: Sequence[Reading]) -> None:
    def nested(inner: Sequence[Reading]) -> None:
        comparable(inner, "nested")

    nested(runs)


def checked(runs: Sequence[Reading]) -> None:
    comparable(runs, "checked")
"""
# Every other combiner over a list of runs, with the call it refuses by: each takes two readings alike but for their prompts files.
LIST_COMBINERS: list[tuple[str, str, Callable[[Reading, Reading], object]]] = [
    ("view_noise", "noise find", lambda a, b: view_noise(FIND, [a, b], MEASURED)),
    (
        "section_noise",
        "noise find",
        lambda a, b: section_noise(FIND, {FIND: [a, b]}, {FIND: 2}, MEASURED),
    ),
    ("exact_reading", "runs.json", lambda a, b: exact_reading([a, b], 2, FIND, WHERE)),
    (
        "baseline_reading",
        "runs.json",
        lambda a, b: baseline_reading([a, b], FIND, 1, WHERE),
    ),
    (
        "baseline_tune_reading",
        "runs.json",
        lambda a, b: baseline_tune_reading([a, b], FIND, 1, 2, WHERE),
    ),
    ("pairing_reading", "pairing", lambda a, b: pairing_reading([a, b], 2, (1, 2))),
]


def test_delta_under_refuses_readings_asked_under_different_prompts_files() -> None:
    """A candidate and an incumbent over the same units and probabilities under different prompts files are refused at the entry, before any replicate; the same file gives the 0.0 delta the control expects."""

    reading = synthetic(1)
    other = replace(reading, prompts_sha256=OTHER_PROMPTS)

    with pytest.raises(ValueError) as refused:
        delta_under({FIND: reading}, {FIND: other}, MEASURED, 0.0)

    assert (
        str(refused.value)
        == "delta find: readings of find asked under different prompts files"
    )
    assert OTHER_PROMPTS[:8] not in str(refused.value)
    delta = delta_under({FIND: reading}, {FIND: reading}, MEASURED, 0.0)
    assert delta(np.ones(reading.units)) == 0.0


def test_noise_of_refuses_baseline_runs_asked_under_different_prompts_files() -> None:
    """Two baseline Val runs over the same units and probabilities under different prompts files are refused at the entry, before any pairing; the same file gives the 0.0 spread the control expects."""

    reading = synthetic(1)
    other = replace(reading, prompts_sha256=OTHER_PROMPTS)

    with pytest.raises(ValueError) as refused:
        noise_of({FIND: [reading, other]}, {FIND: MEASURED})

    assert (
        str(refused.value)
        == "noise find: readings of find asked under different prompts files"
    )
    assert OTHER_PROMPTS[:8] not in str(refused.value)
    views, sections = noise_of({FIND: [reading, reading]}, {FIND: MEASURED})
    assert (views[FIND].spread, sections[FIND].spread) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("call", "combine"),
    [(call, combine) for _, call, combine in LIST_COMBINERS],
    ids=[name for name, _, _ in LIST_COMBINERS],
)
def test_every_combiner_over_a_list_of_runs_refuses_readings_asked_under_different_prompts_files(
    call: str, combine: Callable[[Reading, Reading], object]
) -> None:
    """Each combiner over a list of runs refuses two readings alike but for their prompts files at its own entry, by its call and the view, never a hash.

    noise_of's check protected its own callers alone: a test or a new caller reaching view_noise
    or section_noise directly combined the two.
    """

    reading = synthetic(1)
    other = replace(reading, prompts_sha256=OTHER_PROMPTS)

    with pytest.raises(ValueError) as refused:
        combine(reading, other)

    assert (
        str(refused.value)
        == f"{call}: readings of find asked under different prompts files"
    )
    assert OTHER_PROMPTS[:8] not in str(refused.value)


type Function = ast.FunctionDef | ast.AsyncFunctionDef
# The function nodes the census visits, and the scopes a call search never descends into.
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = (*FUNCTIONS, ast.Lambda, ast.ClassDef)


def takes_a_run_list(function: Function) -> bool:
    """Whether a parameter of the function is typed over a sequence of readings, a variadic `*runs: Reading` among them."""

    arguments = function.args
    typed = [
        ast.unparse(a.annotation)
        for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
        if a.annotation
    ]
    variadic = arguments.vararg
    if variadic is not None and variadic.annotation is not None:
        typed.append(f"tuple[{ast.unparse(variadic.annotation)}, ...]")

    return any(RUN_LIST.search(annotation) for annotation in typed)


def own_calls(function: Function) -> set[str]:
    """The names the function's own body calls, a nested function, lambda or class left out: a helper's check is not its parent's."""

    names = set()
    pending = list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, SCOPES):
            continue

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            names.add(node.func.id)
        pending.extend(ast.iter_child_nodes(node))

    return names


def run_list_takers(module: Path) -> dict[str, bool]:
    """Every function of the module with a parameter typed over a sequence of readings, async and nested ones included, by name, and whether its own body calls the one check."""

    return {
        node.name: "comparable" in own_calls(node)
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8")))
        if isinstance(node, FUNCTIONS) and takes_a_run_list(node)
    }


def test_every_function_over_a_list_of_runs_calls_the_one_check() -> None:
    """A new combiner over a list of runs that forgets the check fails here by name, so the convention is loud.

    Over every module of data/tune, every function with a parameter typed over a sequence of
    readings, the check's own halves aside, calls comparable; mean_of among them is the positive
    control. The pair combiners (kl_of, delta_under, gate_of, the sealed verdict) take two
    readings by role and are held by their own entries and pins.
    """

    package = Path(tune_package.__file__).parent
    takers = {
        (module.relative_to(package).as_posix(), name): checks
        for module in sorted(package.rglob("*.py"))
        for name, checks in run_list_takers(module).items()
        if name not in CHECKERS
    }

    assert ("reading.py", "mean_of") in takers
    assert {key for key, checks in takers.items() if not checks} == set()


def test_the_census_finds_every_spelling_of_a_taker_and_credits_no_parent_with_its_helpers_check(
    tmp_path: Path,
) -> None:
    """The census's negative control over a planted module: every unchecked taker reads False, the nested helper and a checked taker True.

    The module holds a taker under each spelling (Sequence, the variadic tuple, a starred
    Reading, an async def) and a parent whose nested helper alone calls the check.
    """

    planted = tmp_path / "planted.py"
    planted.write_text(PLANTED_TAKERS, encoding="utf-8")

    assert run_list_takers(planted) == {
        "ordinary": False,
        "variadic": False,
        "starred": False,
        "stream": False,
        "parent": False,
        "nested": True,
        "checked": True,
    }

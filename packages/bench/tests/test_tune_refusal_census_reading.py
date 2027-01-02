"""The tune census's reading of a hand-written source, one rule per test; the census itself is helpers/census/tune.py.

An argument echoed as given, a path's name and stem, the flags' GivenFolder, the renderer's
Place, a known record's fields by their own types, a field loosened to free text, a module's own
function before a namesake, a type alias, a conditional, a mapping widened in place, the rule-name
figure, and a record under a contracts subpackage.
"""

import ast
import typing
from collections.abc import Callable

import pytest
from helpers.census.tune import (
    PATH_NAMES,
    PLACE_HOME,
    RULE_NAME,
    SOURCE,
    TEXT_ATTRS,
    Kind,
    Known,
    Scope,
    aliases,
    bound_in,
    census,
    function_seed,
    functions_in,
    module_of,
    patterns_in,
    record_models,
    sources_of_the_scope,
)
from pydantic import BaseModel
from pydantic.fields import FieldInfo

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.audit import AuditRecord, Chosen, Counts
from thirdviewbench.contracts.questions import Measured
from thirdviewbench.contracts.run import RuleName
from thirdviewbench.testing import contracts_modules


def test_an_argument_echoed_as_given_passes_off_any_root_and_a_path_handed_to_it_does_not() -> (
    None
):
    """The incident: a success line naming --out as the operator typed it, through the flags' as_given off a namespace attribute named out, was read as the path that name promises, the second pack module the census misfired on.

    as_given renders the typed spelling with a name under it, the renderer's Place, so it carries
    what its arguments carry and nothing of its receiver: a print of it off the namespace or off a
    typed GivenFolder passes, as .given does, and a path handed to it is the finding, as a Path
    parameter printed whole is.
    """

    echoed = (
        "import argparse\n"
        "from thirdviewbench.arguments import GivenFolder\n"
        "def read(args: argparse.Namespace, out: GivenFolder, number: int) -> None:\n"
        "    print(f\"{args.out.as_given('rows.parquet')}: {number} row(s)\")\n"
        "    print(f\"{out.as_given('rows.parquet')}: {number} row(s)\")\n"
        '    print(f"under {args.out.given}: {number} row(s)")\n'
    )
    handed = (
        "import argparse\n"
        "from pathlib import Path\n"
        "def read(args: argparse.Namespace, path: Path) -> None:\n"
        '    print(f"{args.out.as_given(str(path))}: planted")\n'
    )

    assert census({"echoed.py": echoed}) == {}
    assert census({"handed.py": handed}) == {
        "handed.py": [
            "read: f'{args.out.as_given(str(path))}: planted'",
            "read: f'{args.out.as_given(str(path))}: planted'",
        ]
    }


def test_the_name_and_the_stem_pass_off_a_path_alone() -> None:
    """A raise over .name or .stem off a Path-bound name, a position or a figure is no finding; the same off .parent, off a record, over a str() or over the Path itself is."""

    clean = (
        "from pathlib import Path\n"
        "def read(path: Path, number: int) -> None:\n"
        '    raise ValueError(f"{path.name}:{number}: {path.stem} is not a figure")\n'
    )
    folder = (
        "from pathlib import Path\n"
        "def read(path: Path) -> None:\n"
        '    raise ValueError(f"{path.parent.name}: under the folder")\n'
    )
    record = (
        "from thirdviewbench.contracts.tune.inputs import CandidateFile\n"
        "def read(file: CandidateFile) -> None:\n"
        '    raise ValueError(f"{file.name}: the record\'s own text")\n'
    )

    assert census({"clean.py": clean}) == {}
    assert census({"folder.py": folder}) == {
        "folder.py": [
            "read: f'{path.parent.name}: under the folder'",
            "read: f'{path.parent.name}: under the folder'",
        ]
    }
    assert census({"record.py": record}) == {
        "record.py": [
            'read: f"{file.name}: the record\'s own text"',
            'read: f"{file.name}: the record\'s own text"',
        ]
    }


def test_a_given_folder_is_a_path_and_its_given_text_is_not() -> None:
    """The flags' GivenFolder carries the text as given, which a line may name, beside the path, which it may not: the census keeps the two apart by the field."""

    assert GivenFolder._fields == ("given", "path")
    assert "given" not in TEXT_ATTRS and "path" in PATH_NAMES


def test_the_place_is_made_in_the_renderer_alone() -> None:
    """The renderer's module may build a Place; a copy of it under another name may not: the census says so for the copy and not for the original."""

    renderer = (SOURCE / PLACE_HOME).read_text(encoding="utf-8")

    found = census({PLACE_HOME: renderer, "elsewhere.py": renderer})
    built = [
        line for line in found.get("elsewhere.py", []) if "outside the renderer" in line
    ]

    assert not any("outside the renderer" in line for line in found.get(PLACE_HOME, []))
    assert len(built) >= 6


def read_kinds(source: str, function: str) -> Callable[[str], Kind]:
    """The kinds of expressions inside `function` of `source`, for a test that asks about one."""

    tree = ast.parse(source)
    module = module_of("", tree)
    scope = Scope({}, Known(set()), module)
    node = next(f for f in functions_in(tree) if f.name == function)
    bound_in(node.body, function_seed(node, {}, module.aliases), scope)

    return lambda text: scope.kind_of(ast.parse(text, mode="eval").body)


def test_a_known_records_fields_are_read_by_their_own_types() -> None:
    """Inside a function whose parameter is a GateVerdict, a count is clean, a candidate's name text, a pinned path a path, and a loop over a selection's entries binds each to its record."""

    source = (
        "from thirdviewbench.contracts.tune.gate import GateVerdict, Selection\n"
        "def read(verdict: GateVerdict, selection: Selection) -> None:\n"
        "    for entry in selection.candidates:\n"
        "        pass\n"
    )

    kind = read_kinds(source, "read")

    assert kind("verdict.reading.candidate_val.val.units") is None
    assert kind("verdict.candidate.name") == "bounded"
    assert kind("verdict.incumbent_pinned.path") == "path"
    assert kind("entry.candidate.name") == "bounded"
    assert kind("entry.tune.score") is None


def with_field(
    monkeypatch: pytest.MonkeyPatch,
    model: type[BaseModel],
    name: str,
    annotation: object,
) -> None:
    """A record's field annotated otherwise for one test, as a copy of the contract with that shape would read: the census reads a record's fields as its class holds them."""

    monkeypatch.setitem(
        model.__pydantic_fields__, name, FieldInfo.from_annotation(annotation)
    )


def sorted_census(sources: dict[str, str]) -> dict[str, list[str]]:
    """The census's findings per module, each module's sorted, for a pin over more than one."""

    return {module: sorted(found) for module, found in census(sources).items()}


def test_a_records_mapping_keys_loosened_to_text_reach_the_reports_rows_and_the_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chosen.probabilities as a mapping from plain text: its keys flow through the offered classes' setdefault chain into the classes choice_report builds its rows from, and the record's dump the tally writes carries them; both named, nothing else."""

    with_field(monkeypatch, Chosen, "probabilities", dict[str, float])
    sources = sources_of_the_scope()

    assert sorted_census(sources) == {
        "data/audit/report.py": ["questions_of: classes builds a record"],
        "data/audit/run.py": ["record: record.model_dump_json() + '\\n'"],
    }


def test_a_measured_leaf_loosened_to_text_reaches_the_reports_rows_and_both_dumps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measured.leaves as a list of plain text: a leaf's name is built into the report's rows, and the counts' dump, printed by the command and written by the run, carries it."""

    with_field(monkeypatch, Measured, "leaves", list[str])
    sources = sources_of_the_scope()

    assert sorted_census(sources) == {
        "data/audit/cli.py": ["run_audit: result.model_dump_json(indent=2)"],
        "data/audit/report.py": [
            "questions_of: name builds a record",
            "questions_of: name builds a record",
        ],
        "data/audit/run.py": ["audit: counts.model_dump_json(indent=2) + '\\n'"],
    }


def test_a_planted_free_text_field_filled_from_a_turn_is_found_at_the_construction_and_the_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An AuditRecord with a planted str field, filled from unit.turn.text where record_of builds the record: the construction is named, and so is the tally's write of the record's dump, a persisted record a sink over its free text as a printed one is."""

    with_field(monkeypatch, AuditRecord, "planted", str)
    sources = sources_of_the_scope()
    line = "        timestamp=unit.turn.timestamp,\n"
    assert sources["data/audit/run.py"].count(line) == 1
    sources["data/audit/run.py"] = sources["data/audit/run.py"].replace(
        line, line + "        planted=unit.turn.text,\n"
    )

    assert sorted_census(sources) == {
        "data/audit/run.py": [
            "record: record.model_dump_json() + '\\n'",
            "record_of: unit.turn.text builds a record",
        ],
    }


def test_a_planted_free_text_field_on_the_counts_is_found_at_the_commands_print_and_the_runs_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counts with a planted str field: the command's print of the run's result, a conditional over the plan and the counts, and the run's write of counts.json are both named; the plan's branch alone would hide the counts'."""

    with_field(monkeypatch, Counts, "planted", str)
    sources = sources_of_the_scope()

    assert sorted_census(sources) == {
        "data/audit/cli.py": ["run_audit: result.model_dump_json(indent=2)"],
        "data/audit/run.py": ["audit: counts.model_dump_json(indent=2) + '\\n'"],
    }


def test_a_call_reads_the_modules_own_function_before_a_namesake_of_another_module() -> (
    None
):
    """Two modules each defining spread_of, one returning records and one a figure: the figure's module says its own spread_of in a line with nothing to find, the records' module is found."""

    sources = {
        "a.py": (
            "from thirdviewbench.contracts.sessions import Turn\n"
            "def spread_of(turns: list[Turn]) -> list[Turn]:\n"
            "    return turns\n"
            "def say_a(turns: list[Turn]) -> None:\n"
            "    print(f'{spread_of(turns)}')\n"
        ),
        "b.py": (
            "def spread_of(figures: list[float]) -> float:\n"
            "    return max(figures) - min(figures)\n"
            "def say_b(figures: list[float]) -> None:\n"
            "    print(f'{spread_of(figures)}')\n"
        ),
    }

    assert census(sources) == {
        "a.py": ["say_a: f'{spread_of(turns)}'", "say_a: f'{spread_of(turns)}'"]
    }


def test_a_modules_type_alias_is_read_through_its_own_imports() -> None:
    """A module importing the calibration's Unit and aliasing a pair of it with a record: a loop over the alias reads unit.choices by the calibration's own type, a bounded class name, never by the field's name as text as the walk's namesake Unit would."""

    source = (
        "from collections.abc import Sequence\n"
        "from thirdviewbench.contracts.audit import AuditRecord\n"
        "from thirdviewbench.contracts.calibration import Unit\n"
        "type Covered = tuple[Unit, AuditRecord]\n"
        "def read(covered: Sequence[Covered]) -> None:\n"
        "    for unit, record in covered:\n"
        "        pass\n"
    )

    kind = read_kinds(source, "read")

    assert kind("unit.choices['q']") == "bounded"
    assert kind("record.find.answers['q'].choice") == "bounded"


def test_a_conditional_is_read_by_its_worse_branch() -> None:
    """A name bound to one of two records by a flag: its dump is text when either record keeps free text, nothing when neither does."""

    source = (
        "from thirdviewbench.contracts.audit import Chosen\n"
        "from thirdviewbench.contracts.sessions import Turn\n"
        "def read(flag: bool, turn: Turn, chosen: Chosen) -> None:\n"
        "    either = chosen if flag else turn\n"
        "    only = chosen if flag else chosen\n"
    )

    kind = read_kinds(source, "read")

    assert kind("either.model_dump_json()") == "text"
    assert kind("only.model_dump_json()") is None


def test_a_local_mapping_widened_in_place_carries_the_keys_it_took() -> None:
    """A local annotated as a mapping and widened by |= from a record's text, then read back through dict() and list(): its keys are text; a mapping's keys are values too."""

    source = (
        "from thirdviewbench.contracts.sessions import Turn\n"
        "def read(turns: list[Turn]) -> None:\n"
        "    seen: dict[str, None] = {}\n"
        "    for turn in turns:\n"
        "        seen |= {turn.text: None}\n"
    )

    kind = read_kinds(source, "read")

    assert kind("list(seen)[0]") == "text"
    assert kind("list(dict(seen))[0]") == "text"


def test_the_rule_name_figure_is_the_fields_own_pattern() -> None:
    """RULE_NAME is the pattern RuleName constrains a field to, so the figure list and the contract cannot drift apart."""

    assert patterns_in(typing.get_args(RuleName)[1:]) == {RULE_NAME}


def test_a_record_kept_in_a_subpackage_of_the_contracts_is_read_as_a_flat_modules_is() -> (
    None
):
    """A record kept in a subpackage is read by name as one in a flat module is, and a PEP 604 union among its aliases is collected.

    The contracts modules are read through every module under them; the package's own namespace,
    the control, binds no model.
    """

    package = contracts_modules(("survey",))[0]
    assert not any(
        isinstance(value, type) and issubclass(value, BaseModel)
        for value in vars(package).values()
    )
    assert (
        record_models(("survey",))["RunSummary"].__module__
        == f"{package.__name__}.summary"
    )
    # typing.Union is types.UnionType from CPython 3.14, so a PEP 604 alias is collected under the one spelling.
    assert typing.get_origin(aliases(("survey",))["FieldFilter"]) is typing.Union

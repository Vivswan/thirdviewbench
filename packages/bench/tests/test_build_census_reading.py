"""The build census's reading of a hand-written source, one rule per test; the census itself is helpers/census/build.py.

A known record's fields by their own types, an OS error an except clause binds, the calls the
census knows and the ones it does not, a record under a contracts subpackage, and a name two record
modules declare.
"""

import ast
import types
import typing
from collections.abc import Callable
from typing import Literal

from helpers.census.build import (
    KNOWN_CALLS,
    PASS_THROUGH,
    RESOLVING_CALLS,
    RETURNS,
    Kind,
    Scope,
    aliases,
    bound_in,
    function_seed,
    functions_in,
    models,
    names_of,
    record_models,
    records_in,
    shared_names,
    signatures_of,
    text_field_names,
)
from pydantic import BaseModel, create_model

from thirdviewbench import contracts
from thirdviewbench.testing import contracts_modules


def read_kinds(
    source: str, function: str, module: str = "read.py"
) -> Callable[[str], Kind]:
    """The kinds of expressions inside `function` of `source`, for a test that asks about one, read in the namespace of `module`: the shared names alone under a name that is no module of the tree, the module's own globals over them for one that is."""

    tree = ast.parse(source)
    names = names_of(module)
    signatures = signatures_of({module: tree}, {module: names})
    scope = Scope({}, signatures, names, module)
    node = next(f for f in functions_in(tree) if f.name == function)
    bound_in(node.body, function_seed(node, {}, names), scope)

    return lambda text: scope.kind_of(ast.parse(text, mode="eval").body)


def test_a_known_records_fields_are_read_by_their_own_types() -> None:
    """Inside a function whose parameters are a Kept, a Tier, a TierFile and the fill's Stored.

    A line number and a session id are clean, a source id and a source name text, the tier's
    stored sessions by their keys text, the tier file's embedder id text, and a loop over the
    stored embedding rows binds each to its record.
    """

    source = (
        "def read(item: Kept, tier: Tier, declared: TierFile, stored: Stored) -> None:\n"
        "    for row in stored.rows:\n"
        "        pass\n"
    )

    # Two modules of the scope declare a Stored, so the read is placed in the one whose Stored it means; the other three names one module alone declares.
    kind = read_kinds(source, "read", "data/build/embed/embed.py")

    assert kind("item.line") is None
    assert kind("item.session_sha256") is None
    assert kind("item.record.source_id") == "text"
    assert kind("item.source") == "text"
    assert kind("tier.stored.by_session") == "text"
    assert kind("tier.stored.numbers") == "text"
    assert kind("declared.embedder.model") == "text"
    assert kind("row.embed_model") == "text"
    assert kind("row.session_sha256") is None


def test_an_os_error_an_except_clause_binds_is_a_resolved_path_through_its_parts_and_a_path_made_of_them() -> (
    None
):
    """Inside an except clause over OSError, or a class under it, the error, its filename, filename2 and strerror are a resolved path, and so are a Path made of one and that Path's basename.

    The shared renderer over the error, a function the census does not know, and a count over
    the error's arguments are clean.
    """

    source = (
        "def read(out: GivenFile) -> None:\n"
        "    try:\n"
        "        out.path.read_bytes()\n"
        "    except (ValueError, PermissionError) as error:\n"
        "        pass\n"
    )

    kind = read_kinds(source, "read")

    assert kind("error") == "resolved"
    assert kind("error.filename") == "resolved"
    assert kind("error.filename2") == "resolved"
    assert kind("error.strerror") == "resolved"
    assert kind("error.errno") is None
    assert kind("Path(str(error.filename)).name") == "resolved"
    assert kind("os_words(error)") is None
    assert kind("first_problem(error, out, GivenFile)") is None
    assert kind("len(error.args)") is None
    assert kind("one_line(error)") == "resolved"
    assert kind("os.readlink(out.path)") == "resolved"
    assert kind("Path(os.path.realpath(out.given)).name") == "resolved"
    assert kind("Path(out.given)") == "given"
    assert kind("out.path.read_bytes()") is None


def test_a_broad_except_clause_binds_an_os_error_and_an_annotated_name_holds_the_stronger_shape() -> (
    None
):
    """An except clause over Exception binds its error as a resolved path, since an OS error is one; a name annotated Path and assigned a resolved path holds the resolved path.

    A helper of the scope returning its argument's part carries the argument's kind to its
    call, and nothing for an argument that is no leak.
    """

    source = (
        "def part(path: Path) -> str:\n"
        "    return path.name\n"
        "\n"
        "def read(out: GivenFile, root: Path) -> None:\n"
        "    resolved: Path = root.resolve()\n"
        "    try:\n"
        "        out.path.read_bytes()\n"
        "    except Exception as error:\n"
        "        pass\n"
    )

    kind = read_kinds(source, "read")

    assert kind("error") == "resolved"
    assert kind("resolved") == "resolved"
    assert kind("resolved.name") == "resolved"
    assert kind("part(out.path)") == "resolved"
    assert kind("part(root)") is None


def test_every_known_call_says_what_it_returns_and_no_other_call_escapes_with_a_tainted_argument() -> (
    None
):
    """Each row of KNOWN_CALLS is a name and one of the Returns words, enumerated here.

    A call outside the table, by any name, carries a tainted argument's kind, positional,
    keyword, starred, spread or inside a dict literal; a known call its stated kind.
    """

    assert KNOWN_CALLS
    assert all(name.isidentifier() for name in KNOWN_CALLS)
    assert set(KNOWN_CALLS.values()) <= set(RETURNS)
    assert set(RESOLVING_CALLS) == {"readlink", "realpath", "abspath"}
    assert "sorted" in PASS_THROUGH

    kind = read_kinds(
        "def read(out: GivenFile, item: Kept) -> None:\n    pass\n", "read"
    )

    assert kind("unlisted(out.path)") == "resolved"
    assert kind("unlisted(1, where=out.path)") == "resolved"
    assert kind("unlisted(*[out.path])") == "resolved"
    assert kind("unlisted(**{'where': out.path})") == "resolved"
    assert kind("unlisted({'k': out.path})") == "resolved"
    assert kind("unlisted(item.source)") == "text"
    assert kind("min(out.path.name, 'a')") == "resolved"
    assert kind("os.path.join('source', out.path.name)") == "resolved"
    assert kind("len(out.path.parts)") is None
    assert kind("', '.join(sorted([out.name]))") == "given"


def test_a_record_kept_in_a_subpackage_of_the_contracts_is_read_as_a_flat_modules_is() -> (
    None
):
    """The record modules are read through every module under them, so the survey's models and aliases, kept in the package contracts/survey/, feed the taint as a flat module's would, a PEP 604 union among the aliases collected.

    The control is the package's own namespace, what a shallow read binds: no model at all, so the
    names below come from the walk alone.
    """

    package = contracts_modules(("survey",))[0]
    shallow = [
        value
        for value in vars(package).values()
        if isinstance(value, type) and issubclass(value, BaseModel)
    ]
    assert shallow == []

    found = record_models()
    assert (f"{package.__name__}.summary", "RunSummary") in found
    assert (f"{package.__name__}.run", "RunDate") in found
    assert {
        "task",
        "task_sha256",
        "raw_session_sha256",
        "repository",
    } <= text_field_names()
    assert typing.get_origin(aliases()["Grading"]) is Literal
    # typing.Union is types.UnionType from CPython 3.14, so a PEP 604 alias is collected under the one spelling.
    assert typing.get_origin(aliases()["FieldFilter"]) is typing.Union


def test_a_name_two_record_modules_declare_keeps_both_records_and_leaves_the_shared_names() -> (
    None
):
    """What would drift silently: a bare-name map over the record modules, where the later module's record overwrites the earlier's, the census reading one of the pair and skipping the other's fields.

    A planted pair must both appear under their modules; the shared names, read where a module's
    own globals bind nothing, hold the name one module alone declares; the contracts' own pairs,
    Run among them, both stand, and the fields the overwritten records alone hold are text.
    """

    alpha = types.ModuleType("planted.alpha")
    beta = types.ModuleType("planted.beta")
    alpha.Same = create_model("Same", words=(str, ...), __module__=alpha.__name__)
    beta.Same = create_model("Same", count=(int, ...), __module__=beta.__name__)
    beta.Only = create_model("Only", __module__=beta.__name__)
    survey_run = f"{contracts.__name__}.survey.run"

    found = records_in([alpha, beta])

    assert set(found) == {
        ("planted.alpha", "Same"),
        ("planted.beta", "Same"),
        ("planted.beta", "Only"),
    }
    assert shared_names(found) == {"Only": beta.Only}
    assert {(survey_run, "Run"), (f"{contracts.__name__}.audit", "Run")} <= set(
        record_models()
    )
    assert "Run" not in shared_names(models())
    assert names_of("data/build/draft/input.py")["Run"] is models()[(survey_run, "Run")]
    assert {"arguments_json", "companion_path"} <= text_field_names()

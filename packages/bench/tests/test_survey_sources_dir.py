"""A --sources-dir registry over a hand-written directory, a clean clone of its own.

Loaded by path and merged after the public registry, a duplicate source, adapter module or
registry name refused by position, a missing registry file refused, a directory inside the
public tree refused by the flag and the kind, and the registry's name on every record the
survey writes, the workers reading the directory's adapter too.
"""

import argparse
import errno
import json
import os
import re
import sys
import traceback
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from helpers.code import CODE
from helpers.sources_dir import committed, written_dir

from thirdviewbench import cli
from thirdviewbench.cli import build_parser
from thirdviewbench.code import directory_code
from thirdviewbench.data.survey.cli import run_survey, sources_dir
from thirdviewbench.data.survey.run import Options, survey
from thirdviewbench.data.survey.sources.loader import (
    RegistryError,
    adapter_of,
    known,
    registries,
)
from thirdviewbench.data.survey.sources.registry import NAME as PUBLIC
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.workers import PACKAGE


def test_an_adapter_is_named_by_the_module_of_its_run_of_through_a_partial() -> None:
    """A source whose run_of is a functools.partial once read as the module functools, so a second registry taking its module's name went unseen: the partial is unwrapped to the function it carries."""

    source = SOURCES["deepswe-leaderboard"]

    assert adapter_of(source) == "deepswe_leaderboard"
    assert (
        adapter_of(replace(source, run_of=partial(source.run_of)))
        == "deepswe_leaderboard"
    )


def test_a_directory_s_registry_is_merged_after_the_public_one_with_its_name(
    tmp_path: Path,
) -> None:
    """Every public source stays under the public name, the directory's source comes under the directory's registry name, and the process's view follows the merge."""

    folder = written_dir(tmp_path)

    merged = registries([folder])

    assert set(merged) == set(SOURCES) | {"example-dir-set"}
    assert {
        source.origin.registry for name, source in merged.items() if name in SOURCES
    } == {PUBLIC}
    assert merged["example-dir-set"].origin.registry == "example-private"
    assert merged["example-dir-set"].pillar == "coding"
    assert known()["example-dir-set"].origin.registry == "example-private"

    registries([])

    assert "example-dir-set" not in known()


@pytest.mark.parametrize(
    ("second", "refusal"),
    [
        (
            {"registry_name": "example-other", "source_name": "deepswe-leaderboard"},
            "sources dir 2: source 1 names a source registered already",
        ),
        (
            {
                "registry_name": "example-other",
                "source_name": "example-other-set",
                "module": "deepswe_leaderboard",
            },
            "sources dir 2: source 1 names an adapter module of an earlier registry",
        ),
        (
            {"registry_name": "example-private", "source_name": "example-other-set"},
            "sources dir 2: registry.py: NAME names a registry loaded already",
        ),
        (
            {"registry_name": "public", "source_name": "example-other-set"},
            "sources dir 2: registry.py: NAME names a registry loaded already",
        ),
    ],
    ids=[
        "a public source's name",
        "a public adapter module's name",
        "an earlier directory's registry name",
        "the public registry's name",
    ],
)
def test_a_name_present_twice_is_refused_by_the_position_of_the_second(
    tmp_path: Path, second: dict[str, str], refusal: str
) -> None:
    """A second registry may not take a source, an adapter module or a registry name an earlier one holds; the refusal names the position, never the name read from the directory."""

    first = written_dir(tmp_path / "one")
    other = written_dir(tmp_path / "two", **second)

    with pytest.raises(RegistryError, match=f"^{re.escape(refusal)}$"):
        registries([first, other])


def test_a_directory_without_a_registry_file_or_with_one_that_does_not_import_is_refused(
    tmp_path: Path,
) -> None:
    """No registry.py at the root, a registry.py raising at import, and one whose NAME is no registry name each refuse by the directory's position and the kind, with no path in the line.

    Each broken state is committed, since a directory is pinned before it imports.
    """

    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(
        RegistryError, match=r"^sources dir 1: no registry\.py at its root$"
    ):
        registries([empty])

    broken = written_dir(tmp_path / "broken", registry_name="example-broken")
    (broken / "registry.py").write_text("raise ValueError('x')\n", encoding="utf-8")
    committed(broken, "broken")

    with pytest.raises(
        RegistryError,
        match=r"^sources dir 1: registry\.py does not import: ValueError$",
    ):
        registries([broken])

    denied = written_dir(tmp_path / "denied", registry_name="example-denied")
    (denied / "registry.py").write_text(
        "raise OSError(13, 'Permission denied', '/an/example/path')\n", encoding="utf-8"
    )
    committed(denied, "denied")

    with pytest.raises(
        RegistryError,
        match=r"^sources dir 1: registry\.py does not import: Permission denied$",
    ):
        registries([denied])

    unnamed = written_dir(tmp_path / "unnamed", registry_name="example-unnamed")
    (unnamed / "registry.py").write_text(
        (unnamed / "registry.py")
        .read_text(encoding="utf-8")
        .replace('NAME = "example-unnamed"', "NAME = 7"),
        encoding="utf-8",
    )
    committed(unnamed, "unnamed")

    with pytest.raises(
        RegistryError, match=r"^sources dir 1: registry\.py: NAME is no registry name$"
    ):
        registries([unnamed])


def test_a_name_declared_inline_in_an_adapter_is_in_no_traceback_of_the_loader(
    tmp_path: Path,
) -> None:
    """An adapter declaring its source's name inline, on the Source(...) line itself, once put the name into the loader's uncaught traceback: the RegistryError chained the ValueError, and Python prints each chained frame's source line.

    The loader raises its refusal chained to nothing, so a direct registries() call says the
    position and the kind alone and the formatted traceback is free of the name; the positive
    control is the name in the adapter file.
    """

    folder = written_dir(
        tmp_path / "inline",
        registry_name="example-inline",
        source_name="ExampleLab",
        module="lab",
    )
    adapter = folder / "coding" / "lab.py"
    adapter.write_text(
        adapter.read_text(encoding="utf-8").replace(
            "SOURCE = Source(\n    name=NAME,", 'SOURCE = Source(name="ExampleLab",'
        ),
        encoding="utf-8",
    )
    committed(folder, "inline")

    with pytest.raises(
        RegistryError,
        match=r"^sources dir 1: registry\.py does not import: ValueError$",
    ) as refused:
        registries([folder])
    printed = "".join(traceback.format_exception(refused.value))

    assert 'Source(name="ExampleLab",' in adapter.read_text(encoding="utf-8")
    assert "ExampleLab" not in printed
    assert refused.value.__cause__ is None
    assert refused.value.__suppress_context__


def test_every_record_of_a_survey_names_the_registry_its_source_came_from(
    tmp_path: Path,
) -> None:
    """The funnel, every summary and the shortlist carry the directory's registry name, the funnel its tree code as the sources side, and the two spawned workers read the directory's adapter.

    The workers load it by the same package name before their first Work. The directory's three
    runs all reach the pool: a run the adapter cannot build stands as an unread run with the
    registry name on it and runs_in unchanged, so runs_in alone once hid an adapter outside the
    contract. The source carries its origin from the load, so a directory source's options cannot
    stand without its directory's code.
    """

    folder = written_dir(tmp_path)
    source = registries([folder])["example-dir-set"]
    options = Options(
        code=CODE,
        source=source,
        sources_dirs=(folder,),
        out=tmp_path / "out",
        tokenizer="words",
        workers=2,
    )

    funnel = survey(options)

    summaries = [
        json.loads(line)
        for line in (tmp_path / "out" / "summaries.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    shortlist = json.loads((tmp_path / "out" / "shortlist.json").read_text())

    assert (funnel.registry, funnel.runs_in, funnel.runs_out) == (
        "example-private",
        3,
        3,
    )
    assert source.origin.pinned_dir is not None
    assert (funnel.code, funnel.sources_code) == (CODE, source.origin.pinned_dir.code)
    assert funnel.sources_code == directory_code(folder, 1)
    assert {s["registry"] for s in summaries} == {"example-private"}
    assert shortlist["registry"] == "example-private"


def test_the_command_takes_the_flag_resolves_the_source_at_run_time_and_refuses_an_unknown_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A name outside every registry exits 2 at the command, a directory refused exits 2 naming the flag, and a name of the directory's registry runs through the command."""

    folder = written_dir(tmp_path)
    parser = build_parser()

    with pytest.raises(SystemExit) as unknown:
        run_survey(
            parser.parse_args(
                ["survey", "no-such-source", "--out", str(tmp_path / "a")]
            )
        )

    assert unknown.value.code == 2
    assert (
        "neither the public registry nor a --sources-dir registry"
        in capsys.readouterr().err
    )

    with pytest.raises(SystemExit) as unregistered:
        run_survey(
            parser.parse_args(
                [
                    "survey",
                    "example-dir-set",
                    "--sources-dir",
                    str(tmp_path),
                    "--out",
                    str(tmp_path / "b"),
                ]
            )
        )

    assert unregistered.value.code == 2
    assert (
        "--sources-dir: sources dir 1: no registry.py at its root"
        in capsys.readouterr().err
    )

    run_survey(
        parser.parse_args(
            [
                "survey",
                "example-dir-set",
                "--sources-dir",
                str(folder),
                "--out",
                str(tmp_path / "c"),
                "--tokenizer",
                "words",
                "--workers",
                "1",
            ]
        )
    )

    printed = json.loads(capsys.readouterr().out)

    assert (printed["source"], printed["registry"]) == (
        "example-dir-set",
        "example-private",
    )


def test_a_directory_inside_the_public_tree_is_refused_by_the_flag_and_the_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A directory resolving inside the public tree, the package's own root, a link from outside included, is refused through the type and the command line by the flag and the kind, never the path resolved; one outside comes back as given, its .. kept."""

    inside = PACKAGE / "src" / "thirdviewbench" / "data" / "survey" / "sources"
    link = tmp_path / "link"
    link.symlink_to(inside)
    (tmp_path / "one").mkdir()
    given = tmp_path / "one" / ".." / written_dir(tmp_path).name

    for folder in (inside, link):
        with pytest.raises(
            argparse.ArgumentTypeError, match=r"^inside the public tree$"
        ):
            sources_dir(str(folder))

    assert sources_dir(str(given)) == given

    with pytest.raises(SystemExit) as exited:
        build_parser().parse_args(
            ["survey", "example-dir-set", "--sources-dir", str(link)]
        )

    err = capsys.readouterr().err
    assert exited.value.code == 2
    assert (
        err.splitlines()[-1]
        == "thirdviewbench survey: error: argument --sources-dir: inside the public tree"
    )
    assert str(inside) not in err


def test_a_registry_file_the_system_will_not_stat_ends_the_command_by_its_name_and_the_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A --sources-dir whose registry.py is a symlink to itself ends `survey` on one line, the command and ELOOP's words, exit 1, never a traceback with the path.

    The registry check runs under a handler for the registry's own refusals, and the seam words
    what the stat raises.
    """

    folder = written_dir(tmp_path / "zzToken414")
    (folder / "registry.py").unlink()
    (folder / "registry.py").symlink_to("registry.py")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "thirdviewbench",
            "survey",
            "example-dir-set",
            "--sources-dir",
            str(folder),
            "--out",
            str(tmp_path / "out"),
        ],
    )

    with pytest.raises(SystemExit) as ending:
        cli.main()

    captured = capsys.readouterr()
    assert ending.value.code == 1
    assert captured.err.splitlines()[-1] == f"survey: {os.strerror(errno.ELOOP)}"
    assert "zzToken414" not in captured.err and "Traceback" not in captured.err


# A registry.py body per class the import boundary names, and the class's name the refusal carries.
IMPORT_FAILURES = [
    ("import example_module_that_is_not_there\n", "ModuleNotFoundError"),
    ("def (\n", "SyntaxError"),
    ("NAME = undefined_example_name\n", "NameError"),
    ("import os\n\nos.no_such_attribute\n", "AttributeError"),
    ("NAME = 1 + ''\n", "TypeError"),
    ("NAME = int('x')\n", "ValueError"),
    ("NAME = {}['example']\n", "KeyError"),
    ("NAME = 1 / 0\n", "ZeroDivisionError"),
    ("import re\n\nFORM = re.compile('[')\n", "PatternError"),
    (
        "import re\n\nFORM = re.compile('(' * 2000 + 'x' + ')' * 2000)\n",
        "RecursionError",
    ),
]


@pytest.mark.parametrize(
    ("body", "kind"), IMPORT_FAILURES, ids=[kind for _, kind in IMPORT_FAILURES]
)
def test_a_registry_that_raises_at_import_is_refused_by_the_class_s_name_whatever_the_class(
    tmp_path: Path, body: str, kind: str
) -> None:
    """The import boundary names the import machinery's classes and the conversions a registry's code raises.

    Each refuses by the directory's position and the class's name, with no path in the line; a
    pattern that does not compile once escaped as its own traceback, the sources directory in it.
    """

    broken = written_dir(tmp_path / "broken", registry_name="example-broken")
    (broken / "registry.py").write_text(body, encoding="utf-8")
    committed(broken, "broken")

    with pytest.raises(
        RegistryError,
        match=rf"^sources dir 1: registry\.py does not import: {kind}$",
    ):
        registries([broken])

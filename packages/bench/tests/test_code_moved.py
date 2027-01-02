"""The code pinned on both sides and held to the end of the run.

A --sources-dir directory reads as the tree code over its one code path, itself, a clean clone or
inside one, refused by its position and the kind otherwise; a survey pins it beside the public tree,
reads both again before the funnel is written, refuses the funnel by the side that moved and
publishes nothing; the audit holds its one side the same way before counts.json.
"""

import json
import os
import pickle
import py_compile
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import fields
from hashlib import sha256
from importlib.util import cache_from_source
from pathlib import Path

import pytest
from helpers.audit import options as audit_options
from helpers.audit import records_text
from helpers.code import CODE, OTHER_CODE
from helpers.sources_dir import committed, written_dir
from helpers.survey import PINNED

import thirdviewbench.code as code_module
from thirdviewbench.cli import build_parser
from thirdviewbench.code import CodeError, directory_code
from thirdviewbench.contracts.code import TreeCode
from thirdviewbench.data.audit.run import audit
from thirdviewbench.data.survey import run as survey_run
from thirdviewbench.data.survey.cli import run_survey
from thirdviewbench.data.survey.outputs.outputs import PUBLISHED
from thirdviewbench.data.survey.run import Options, survey
from thirdviewbench.data.survey.sources.loader import (
    RegistryError,
    attached,
    detached,
    registries,
)
from thirdviewbench.data.survey.sources.records import PinnedDir, Source
from thirdviewbench.testing import options_of
from thirdviewbench.workers import PACKAGE

# A pinned survey folder whose funnel.json names both sides.
SURVEYED = PACKAGE / "tests" / "data" / "survey" / "example-issues"

# The directory's one source, as its registry names it, and the adapter module the move tests rewrite.
SOURCE = "example-dir-set"
ADAPTER = Path("coding") / "example_dir_set.py"

# A folder name a planted path carries, which no line may print.
TOKEN = "zzPlantedToken414"

# How a directory with an uncommitted path is refused, after its position.
DIRTY = (
    "dirty: {count} uncommitted path(s) under the directory, a tracked edit or an "
    "untracked file; a run pins the code it ran under, so commit them or run from a clean clone"
)


def tree_id_of(folder: Path) -> str:
    """The id the contract defines for a directory: sha256 over one line, its one code path ./, a space, the directory's tree id at HEAD resolved from inside it, and a newline, the tree id asked of git by this test."""

    asked = subprocess.run(
        ["git", "rev-parse", "HEAD:./"],
        cwd=folder,
        capture_output=True,
        text=True,
        check=True,
    )

    return sha256(f"./ {asked.stdout.strip()}\n".encode()).hexdigest()


def refusal_of(reader: Callable[[], object]) -> str:
    """The reader's refusal as one line."""

    with pytest.raises(CodeError) as refused:
        reader()

    return str(refused.value)


def rewritten(folder: Path) -> None:
    """The directory's adapter module with one line more, a tracked edit under it."""

    adapter = folder / ADAPTER
    adapter.write_text(
        adapter.read_text(encoding="utf-8") + "\n# moved\n", encoding="utf-8"
    )


def directory_options(folder: Path, out: Path) -> Options:
    """A survey's options over the directory's one source, both sides pinned as the command pins them: the planted public code, and the source as the registries loaded it, the directory's tree code on its origin."""

    return Options(
        code=CODE,
        source=registries([folder])[SOURCE],
        sources_dirs=(folder,),
        out=out,
        tokenizer="words",
        workers=2,
    )


def moving_settle(folder: Path, commit: bool) -> Callable[..., object]:
    """The survey's settle with the directory rewritten first, committed or left as an edit: the phase after the workers read and before the funnel is written."""

    real = survey_run.settle

    def settle(*args: object, **named: object) -> object:
        rewritten(folder)
        if commit:
            committed(folder, "moved")

        return real(*args, **named)

    return settle


def test_a_sources_directory_reads_as_the_sha256_over_its_own_tree_at_head_wherever_it_sits(
    tmp_path: Path,
) -> None:
    """The id is the contract's line over the directory's one code path, itself, so the same tree nested in another repository reads the same at any position among the flags.

    A commit elsewhere in its repository keeps it, a commit under it changes it, and the bytecode
    cache the directory ignores changes nothing.
    """

    folder = written_dir(tmp_path)
    first = directory_code(folder, 1)
    cache = folder / "coding" / "__pycache__"
    cache.mkdir()
    (cache / "example_dir_set.cpython-313.pyc").write_bytes(b"\x00")
    with_cache = directory_code(folder, 1)

    repository = tmp_path / "repository"
    nested = repository / "sources" / "example-private"
    shutil.copytree(
        folder, nested, ignore=shutil.ignore_patterns(".git", "__pycache__")
    )
    (repository / "README.md").write_text("# A page\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    committed(repository, "root")
    as_nested = directory_code(nested, 2)
    (repository / "README.md").write_text("# A page, edited\n", encoding="utf-8")
    committed(repository, "the page")
    after_page = directory_code(nested, 2)
    rewritten(nested)
    committed(repository, "the adapter")
    after_adapter = directory_code(nested, 2)

    assert first == with_cache == as_nested == after_page
    assert first == TreeCode(id=tree_id_of(folder))
    assert after_adapter == TreeCode(id=tree_id_of(nested)) and after_adapter != first


def test_a_directory_is_pinned_as_its_registry_loads_so_its_source_never_stands_without_its_code(
    tmp_path: Path,
) -> None:
    """The source the registries hand out carries the directory's tree code on its origin, so a survey's options take it with its pin or not at all.

    A directory with an uncommitted path is refused at the load, before any run, by its position
    and the kind.
    """

    folder = written_dir(tmp_path)
    source = registries([folder])[SOURCE]
    (folder / "coding" / "stray.py").write_text("VALUE = 1\n", encoding="utf-8")

    line = refusal_of(lambda: registries([folder]))

    assert source.origin.pinned_dir == PinnedDir(
        folder, 1, TreeCode(id=tree_id_of(folder))
    )
    assert line == f"sources dir 1: {DIRTY.format(count=1)}"
    assert str(tmp_path) not in line


def test_a_sources_directory_outside_git_or_with_an_uncommitted_path_is_refused_by_its_position_and_the_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plain folder and a directory with a tracked edit and an untracked file are refused by their position among the flags, the kind and the count, no path in the line; the command refuses the dirty one at --sources-dir, exit 2, before any survey."""

    plain = tmp_path / "plain"
    plain.mkdir()
    folder = written_dir(tmp_path)
    rewritten(folder)
    (folder / "coding" / "stray.py").write_text("VALUE = 1\n", encoding="utf-8")

    lines = [
        refusal_of(lambda: directory_code(plain, 1)),
        refusal_of(lambda: directory_code(folder, 2)),
    ]
    with pytest.raises(SystemExit) as exited:
        run_survey(
            build_parser().parse_args(
                [
                    "survey",
                    SOURCE,
                    "--sources-dir",
                    str(folder),
                    "--out",
                    str(tmp_path / "out"),
                ]
            )
        )
    err = capsys.readouterr().err

    assert lines == [
        "sources dir 1: outside git, which no record can name",
        f"sources dir 2: {DIRTY.format(count=2)}",
    ]
    assert exited.value.code == 2
    assert err.rstrip().endswith(
        f"--sources-dir: sources dir 1: {DIRTY.format(count=2)}"
    )
    assert str(tmp_path) not in err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("moved", "line"),
    [
        ("sources, committed", "the code moved under the survey: sources"),
        ("sources, an edit", f"sources dir 1: {DIRTY.format(count=1)}"),
        ("public", "the code moved under the survey: public"),
    ],
)
def test_a_survey_under_which_a_side_moved_after_the_workers_read_refuses_by_the_side_and_publishes_nothing(
    moved: str, line: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory committed again or edited between the workers' reads and the funnel, or a public tree that reads as another code at the end, refuses the funnel and leaves nothing under --out.

    The refusal names the side, or the kind of the edit; no staging stays either: a mixed-version
    funnel is no evidence.
    """

    folder = written_dir(tmp_path)
    options = directory_options(folder, tmp_path / "out")
    if moved == "public":
        monkeypatch.setattr(code_module, "code_of", lambda: OTHER_CODE)
    else:
        monkeypatch.setattr(
            survey_run, "settle", moving_settle(folder, moved == "sources, committed")
        )

    with pytest.raises(CodeError) as refused:
        survey(options)

    assert str(refused.value) == line
    assert list((tmp_path / "out").iterdir()) == []


def test_the_command_ends_a_moved_survey_as_one_survey_line_at_exit_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The end's refusal is a survey: line and exit 1 like every other failure of the run, never a usage error and never an uncaught traceback."""

    folder = written_dir(tmp_path)
    monkeypatch.setattr(survey_run, "settle", moving_settle(folder, True))
    args = build_parser().parse_args(
        [
            "survey",
            SOURCE,
            "--sources-dir",
            str(folder),
            "--out",
            str(tmp_path / "out"),
            "--tokenizer",
            "words",
            "--workers",
            "1",
        ]
    )

    with pytest.raises(SystemExit) as ended:
        args.run(args)

    assert str(ended.value) == "survey: the code moved under the survey: sources"
    assert list((tmp_path / "out").iterdir()) == []


def test_a_survey_whose_sides_stand_writes_both_identities_in_the_funnel(
    tmp_path: Path,
) -> None:
    """The funnel carries the public code and the directory's tree code, the contract's sha256 over its one path, the file names both as figures, and a public source's funnel names the public code on both sides."""

    folder = written_dir(tmp_path)
    options = directory_options(folder, tmp_path / "out")

    funnel = survey(options)
    public = survey(options_of(PINNED, "example-issues", tmp_path / "public"))

    written = json.loads((tmp_path / "out" / "funnel.json").read_text(encoding="utf-8"))
    assert (funnel.code, funnel.sources_code) == (CODE, TreeCode(id=tree_id_of(folder)))
    assert (written["code"], written["sources_code"]) == (
        CODE.model_dump(),
        funnel.sources_code.model_dump(),
    )
    assert (public.code, public.sources_code) == (CODE, CODE)


def test_an_audit_under_which_the_public_tree_moved_refuses_the_counts_by_the_side_and_leaves_the_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The classify worker is a process spawned per session from the tree on disk, so the tree is read again before counts.json, and one that reads as another code refuses the counts by the side.

    The records appended stand, and a rerun under the pinned code resumes over them and writes
    the counts.
    """

    out = tmp_path / "out"
    monkeypatch.setattr(code_module, "code_of", lambda: OTHER_CODE)

    with pytest.raises(CodeError, match=r"^the code moved under the audit: public$"):
        audit(audit_options(out))
    appended = records_text(out).count("\n")
    counted = (out / "counts.json").exists()
    monkeypatch.setattr(code_module, "code_of", lambda: CODE)
    resumed = audit(audit_options(out))

    assert appended > 0 and not counted
    assert (resumed.run.code, resumed.run.calls) == (CODE, 0)
    assert (out / "counts.json").exists()


def edited_registry(folder: Path, name: str) -> None:
    """The directory's registry.py naming the registry `name` in place of the one written_dir wrote."""

    registry = folder / "registry.py"
    registry.write_text(
        registry.read_text(encoding="utf-8").replace('"example-private"', f'"{name}"'),
        encoding="utf-8",
    )


def test_a_directory_loaded_again_in_one_process_after_a_committed_change_reports_the_new_code(
    tmp_path: Path,
) -> None:
    """A second load in one process once stamped the tree as it then stood onto the modules Python had cached from the first, so a survey ran the old adapter under the new pin.

    The loader drops a directory's modules when its pin moved and imports it afresh, so the source
    reports the new version, the new registry name and the new pin.
    """

    folder = written_dir(tmp_path)
    first = registries([folder])[SOURCE]
    adapter = folder / ADAPTER
    adapter.write_text(
        adapter.read_text(encoding="utf-8").replace('version="1"', 'version="2"'),
        encoding="utf-8",
    )
    edited_registry(folder, "example-renamed")
    committed(folder, "the adapter and the name")

    again = registries([folder])[SOURCE]

    assert (first.version, first.origin.registry) == ("1", "example-private")
    assert (again.version, again.origin.registry) == ("2", "example-renamed")
    assert again.origin.pinned_dir == PinnedDir(
        folder, 1, TreeCode(id=tree_id_of(folder))
    )
    assert again.origin.pinned_dir != first.origin.pinned_dir


def test_an_equal_size_edit_keeping_the_timestamp_beside_a_stale_bytecode_cache_reports_the_new_version(
    tmp_path: Path,
) -> None:
    """Python trusts a .pyc whose recorded size and mtime match the source, so an edit of the same size with the timestamp kept ran the cached code under a pin that hashed other bytes.

    The directory's modules compile from their bytes, no bytecode cache read, so the loaded
    version is the committed one.
    """

    folder = written_dir(tmp_path)
    adapter = folder / ADAPTER
    py_compile.compile(
        str(adapter), cfile=cache_from_source(str(adapter)), doraise=True
    )
    stat = adapter.stat()
    adapter.write_text(
        adapter.read_text(encoding="utf-8").replace('version="1"', 'version="2"'),
        encoding="utf-8",
    )
    os.utime(adapter, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    committed(folder, "an edit of the same size")

    source = registries([folder])[SOURCE]

    assert adapter.stat().st_size == stat.st_size
    assert adapter.stat().st_mtime_ns == stat.st_mtime_ns
    assert source.version == "2"
    assert (
        not any(folder.rglob("*.pyc")) or Path(cache_from_source(str(adapter))).exists()
    )


def test_a_dirty_load_then_the_file_restored_reloads_clean_with_the_restored_name(
    tmp_path: Path,
) -> None:
    """A dirty directory imported before its pin refused it would keep the refused registry name in the process, and a clean reload after the file was restored would keep it too.

    The pin is read before any import, the dirty load caches nothing, and the restored directory
    reloads under its name.
    """

    folder = written_dir(tmp_path)
    first = registries([folder])[SOURCE]
    original = (folder / "registry.py").read_text(encoding="utf-8")
    edited_registry(folder, "example-edited")

    line = refusal_of(lambda: registries([folder]))
    (folder / "registry.py").write_text(original, encoding="utf-8")
    restored = registries([folder])[SOURCE]

    assert line == f"sources dir 1: {DIRTY.format(count=1)}"
    assert (first.origin.registry, restored.origin.registry) == (
        "example-private",
        "example-private",
    )
    assert restored.origin.pinned_dir == first.origin.pinned_dir


def test_a_directory_renamed_after_planning_and_before_the_first_worker_starts_is_the_commands_own_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A worker that could not import the directory once printed the chained import traceback, the directory's path in it, and the command ended on a broken pool.

    The worker keeps the refusal for its first task, the parent raises it, and the command refuses
    at --sources-dir by position and kind, exit 2, no traceback, the planted folder name in no
    stream.
    """

    folder = written_dir(tmp_path / TOKEN)
    real = survey_run.worker_pool

    def renamed_before(*args: object, **named: object) -> object:
        folder.rename(folder.with_name("moved"))

        return real(*args, **named)

    monkeypatch.setattr(survey_run, "worker_pool", renamed_before)
    # Two workers: the refusal is the pool's, at the workers' start; one worker reads in this process and starts none.
    args = build_parser().parse_args(
        [
            "survey",
            SOURCE,
            "--sources-dir",
            str(folder),
            "--out",
            str(tmp_path / "out"),
            "--tokenizer",
            "words",
            "--workers",
            "2",
        ]
    )

    with pytest.raises(SystemExit) as exited:
        args.run(args)
    out, err = capfd.readouterr()

    assert exited.value.code == 2
    assert err.rstrip().endswith(
        "--sources-dir: sources dir 1: no registry.py at its root"
    )
    assert "Traceback" not in err and TOKEN not in out + err
    assert list((tmp_path / "out").iterdir()) == []


def test_an_adapter_function_renamed_between_planning_and_the_workers_is_the_commands_own_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A Work once carried the adapter's function by reference, so a worker importing the directory after a commit that renamed it failed in multiprocessing's unpickling, the module's path in the traceback on its stderr.

    The worker holds the directory to the parent's pin before any Work reaches it, so the commit
    is the command's own refusal at --sources-dir by position and kind, exit 2, no traceback,
    the planted parent name in no stream, under a relative --sources-dir from another directory.
    """

    folder = written_dir(tmp_path / TOKEN)
    adapter = folder / ADAPTER
    real = survey_run.worker_pool

    def renamed_before(*args: object, **named: object) -> object:
        text = adapter.read_text(encoding="utf-8")
        adapter.write_text(
            text.replace("def run_of(", "def make_run(").replace(
                "run_of=run_of,", "run_of=make_run,"
            ),
            encoding="utf-8",
        )
        committed(folder, "the function renamed")

        return real(*args, **named)

    monkeypatch.setattr(survey_run, "worker_pool", renamed_before)
    monkeypatch.chdir(tmp_path)
    # Two workers, as above: the pool's own refusal at the workers' start.
    args = build_parser().parse_args(
        [
            "survey",
            SOURCE,
            "--sources-dir",
            f"{TOKEN}/example-private",
            "--out",
            str(tmp_path / "out"),
            "--tokenizer",
            "words",
            "--workers",
            "2",
        ]
    )

    with pytest.raises(SystemExit) as exited:
        args.run(args)
    out, err = capfd.readouterr()

    assert exited.value.code == 2
    assert err.rstrip().endswith(
        "--sources-dir: sources dir 1: the code moved under the survey"
    )
    assert "Traceback" not in err and TOKEN not in out + err
    assert list((tmp_path / "out").iterdir()) == []


def test_a_bytecode_file_beside_a_deleted_source_is_refused_by_the_module_and_the_kind_in_this_process_and_a_fresh_one(
    tmp_path: Path,
) -> None:
    """Python's sourceless loader once ran a .pyc beside a deleted .py, so a survey ran code the pin held no source for.

    The finder admits a module from its .py bytes alone and refuses the bytecode by the module's
    path under the directory and the kind, never the file's path, in this process and in a fresh
    one.
    """

    folder = written_dir(tmp_path)
    (folder / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    committed(folder, "the caches ignored")
    adapter = folder / ADAPTER
    py_compile.compile(
        str(adapter), cfile=str(adapter.with_suffix(".pyc")), doraise=True
    )
    adapter.unlink()
    committed(folder, "the source deleted")
    line = "sources dir 1: coding.example_dir_set has bytecode but no source"

    with pytest.raises(RegistryError) as refused_load:
        registries([folder])
    refused = str(refused_load.value)
    fresh = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "from pathlib import Path\n"
                "from thirdviewbench.data.survey.sources.loader import RegistryError, registries\n"
                "try:\n"
                "    registries([Path(sys.argv[1])])\n"
                "except RegistryError as error:\n"
                "    print(error)\n"
            ),
            str(folder),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert refused == line
    assert (
        fresh.stdout.strip() == line
        and str(tmp_path) not in fresh.stdout + fresh.stderr
    )


# The fields of a Source that hold code, which a Work never carries for a directory source, and the ones that hold data, which it does: every field is one or the other, so a field added tomorrow is classified here first.
CODE_FIELDS = {"reader", "run_of", "opener", "fielded"}
DATA_FIELDS = {
    "name",
    "record",
    "entries",
    "columns",
    "version",
    "replacements",
    "subsets",
    "field_filters",
    "skip_files",
    "declared_model",
    "grading",
    "companion",
    "weight",
    "opener_place",
    "origin",
    "domain",
}

# An opener defined at the adapter's module level, and one a factory makes, which no pickle can name.
MODULE_OPENER = "\n\ndef open_turn(row, files):\n    return None\n\n"
FACTORY_OPENER = (
    "\n\ndef make_opener():\n    def open_turn(row, files):\n        return None\n\n"
    "    return open_turn\n\n"
)


def with_opener(folder: Path, definition: str, expression: str) -> None:
    """The directory's adapter declaring `expression` as its source's opener, `definition` defined above the declaration, committed."""

    adapter = folder / ADAPTER
    text = adapter.read_text(encoding="utf-8")
    text = text.replace("\n\nSOURCE = Source(", definition + "\nSOURCE = Source(")
    text = text.replace(
        "    run_of=run_of,\n", f"    run_of=run_of,\n    opener={expression},\n"
    )
    adapter.write_text(text, encoding="utf-8")
    committed(folder, "the opener")


@pytest.mark.parametrize(
    ("definition", "expression", "picklable"),
    [
        pytest.param(MODULE_OPENER, "open_turn", True, id="a module-level opener"),
        pytest.param(
            FACTORY_OPENER, "make_opener()", False, id="a factory-made opener"
        ),
    ],
)
def test_a_work_carries_no_function_of_a_directory_source_whatever_field_holds_it(
    definition: str, expression: str, picklable: bool, tmp_path: Path
) -> None:
    """Every field of a Source is code or data here, so a field added tomorrow is classified first; a Work pickles no function of a directory source under any code field, and the worker attaches its own.

    A survey over a source whose opener a factory made, which no pickle could name, runs
    through the workers.
    """

    folder = written_dir(tmp_path)
    with_opener(folder, definition, expression)
    source = registries([folder])[SOURCE]

    carried = pickle.dumps(detached(source))
    again = attached(pickle.loads(carried))
    if picklable:
        assert b"thirdviewbench_sources_" in pickle.dumps(source)
    else:
        with pytest.raises((pickle.PicklingError, AttributeError)):
            pickle.dumps(source)
    funnel = survey(directory_options(folder, tmp_path / "out"))

    assert {field.name for field in fields(Source)} == CODE_FIELDS | DATA_FIELDS
    assert b"thirdviewbench_sources_" not in carried
    assert source.opener is not None and callable(source.opener)
    assert (again.reader, again.run_of, again.opener) == (
        source.reader,
        source.run_of,
        source.opener,
    )
    assert funnel.runs_out == 3
    assert {path.name for path in (tmp_path / "out").iterdir()} == set(PUBLISHED)

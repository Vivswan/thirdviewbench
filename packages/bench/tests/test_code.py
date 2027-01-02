"""Every run record names the code it ran under, read once at the run's start: a clean clone by the tree id over its code paths, an installed distribution by its version and content hash, anything else refused by kind.

A clone with a tracked edit or an untracked file under a code path is refused before any call
and before any file is written, by the kind and the count alone; an edit outside the code paths,
a page, leaves the id as it is, and so does a commit of one, while a commit under a code path
gives another id. A resume under another code is refused in each runner's own form, and the
refilter writes its own code and refuses nothing.

This module imports the reader by name before any test runs, so it reads the real one over the
temporary repositories here; conftest patches the name the leaves read it through.
"""

import ast
import errno
import importlib.metadata
import io
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from helpers.audit import LOGS, QUESTIONS_FILE, exit_and_stderr, options, records_text
from helpers.code import CODE, OTHER_CODE
from helpers.endpoint import AUDIT_ARGV
from helpers.graders import BASE, GUIDE, grade_argv, profile_file, ran
from helpers.root_draft import FORBIDDEN_SCRIPTS, MODELS_ARGV
from helpers.root_draft import LOGS as DRAFT_LOGS
from helpers.root_draft import options as draft_options

import thirdviewbench.code as code_module
from thirdviewbench.cli import build_parser
from thirdviewbench.code import (
    CODE_PATHS,
    CodeError,
    code_of,
    installed_distribution,
)
from thirdviewbench.contracts.code import (
    TreeCode,
    WheelCode,
)
from thirdviewbench.data.audit.run import audit, plan
from thirdviewbench.data.build.draft import run as draft_run
from thirdviewbench.data.build.draft import writer as draft_writer
from thirdviewbench.data.build.draft.records import Report
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.build.draft.run import plan as draft_plan
from thirdviewbench.data.build.draft.writer import report_path
from thirdviewbench.data.build.folder.hashes import folder_hash
from thirdviewbench.workers import PACKAGE
from thirdviewbench.workers import ROOT as PINNED_ROOT

CALIBRATION = PACKAGE / "tests" / "data" / "calibration"
SURVEYED = PACKAGE / "tests" / "data" / "survey" / "example-issues"

# The one line the leaves say when the reader refuses, planted in place of a read of the clone.
DIRTY = "dirty: 2 uncommitted path(s) under the code paths"

# The words the leaves' usage error ends on after the reader's refusal.
REFUSED_BY_LEAF = f"error: {DIRTY}"

# The functions of the reader that read the installed package, which installed_code() alone calls, inside its boundary.
PACKAGE_READERS = {"installed_distribution", "owns_the_package", "package_hash"}

# A planted wheel's metadata and RECORD: the version, and the package's files after an empty line and a malformed one.
METADATA_TEXT = "Metadata-Version: 2.1\nName: thirdviewbench\nVersion: 1.2.3\n"
RECORD_LINES = (
    "\n,,\nthirdviewbench/__init__.py,,\nthirdviewbench/data/set.yaml,,\n"
    "thirdviewbench-1.2.3.dist-info/METADATA,,\nthirdviewbench-1.2.3.dist-info/RECORD,,\n"
)

# The metadata without its Version line, and with a version outside the contract's shape.
VERSIONLESS = "Metadata-Version: 2.1\nName: thirdviewbench\n"
MALFORMED = f"{VERSIONLESS}Version: not a version!\n"

# A byte that starts a two-byte UTF-8 sequence and ends the file: no UTF-8.
TRUNCATED = b"\xc3"

# The modules whose every call reads the install, and the package the census walks.
INSTALL_MODULES = ("importlib.metadata", "importlib_metadata")
SRC = Path(code_module.__file__).parent

# A fresh interpreter's run of the command, the METADATA read failing before any import: the site first on the path, the package imported from it.
PROBE = """
import errno
import sys
from pathlib import Path

site, target = sys.argv[1], Path(sys.argv[2])
original = Path.read_text


def refused(path, *arguments, **options):
    if path == target:
        raise OSError(errno.EIO, "Input/output error", str(path))
    return original(path, *arguments, **options)


Path.read_text = refused
sys.path.insert(0, site)
from thirdviewbench.cli import main

sys.argv = ["thirdviewbench", *sys.argv[3:]]
main()
"""


def committed(clone: Path, message: str) -> None:
    """Every change under the clone committed under an example identity, so no test reads the machine's git config."""

    subprocess.run(["git", "add", "-A"], cwd=clone, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=a@example.com",
            "-c",
            "user.name=a",
            "commit",
            "-q",
            "-m",
            message,
        ],
        cwd=clone,
        check=True,
    )


def clone_of(tmp_path: Path) -> Path:
    """A clean clone under tmp_path holding one file under every code path and a page beside them, all committed."""

    clone = tmp_path / "clone"
    clone.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=clone, check=True)
    for path in CODE_PATHS:
        target = clone / path
        if "." in Path(path).name:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"# {path}\n", encoding="utf-8")
            continue

        target.mkdir(parents=True)
        (target / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (clone / "README.md").write_text("# A page\n", encoding="utf-8")
    committed(clone, "root")

    return clone


def tree_id_of(clone: Path) -> str:
    """The id the contract defines: sha256 over one line per code path, the path, a space, its object id at HEAD and a newline, each id asked of git by this test."""

    digest = sha256()
    for path in CODE_PATHS:
        asked = subprocess.run(
            ["git", "rev-parse", f"HEAD:{path}"],
            cwd=clone,
            capture_output=True,
            text=True,
            check=True,
        )
        digest.update(f"{path} {asked.stdout.strip()}\n".encode())

    return digest.hexdigest()


def refusal_of(reader: Callable[[], object]) -> str:
    """The reader's refusal as one line."""

    with pytest.raises(CodeError) as refused:
        reader()

    return str(refused.value)


def test_a_clean_clone_reads_as_its_tree_id_which_a_page_commit_keeps_and_a_code_commit_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The id ties a run to the code paths alone: it is the sha256 the contract states over their object ids, a page edited or committed beside them leaves it as it is, and a commit under one of them gives another."""

    clone = clone_of(tmp_path)
    monkeypatch.setattr(code_module, "ROOT", clone)
    first = code_of()
    first_id = tree_id_of(clone)

    (clone / "README.md").write_text("# A page, edited\n", encoding="utf-8")
    edited_page = code_of()
    committed(clone, "the page")
    committed_page = code_of()

    (clone / "packages" / "bench" / "src" / "thirdviewbench" / "module.py").write_text(
        "VALUE = 2\n", encoding="utf-8"
    )
    committed(clone, "the code")
    committed_code = code_of()

    assert first == edited_page == committed_page == TreeCode(id=first_id)
    assert committed_code == TreeCode(id=tree_id_of(clone))
    assert committed_code.id != first_id


def edited_module(clone: Path) -> None:
    """A tracked module under src edited."""

    (clone / "packages" / "bench" / "src" / "thirdviewbench" / "module.py").write_text(
        "VALUE = 3\n", encoding="utf-8"
    )


def stray_module(clone: Path) -> None:
    """An untracked module under src, importable by name."""

    (clone / "packages" / "bench" / "src" / "thirdviewbench" / "stray.py").write_text(
        "", encoding="utf-8"
    )


def stray_worker(clone: Path) -> None:
    """An untracked worker under scripts."""

    (clone / "scripts" / "stray.mts").write_text("", encoding="utf-8")


def edited_lock(clone: Path) -> None:
    """The Python dependency lock edited."""

    (clone / "uv.lock").write_text("moved\n", encoding="utf-8")


def two_strays(clone: Path) -> None:
    """One untracked file under each tree."""

    stray_module(clone)
    stray_worker(clone)


@pytest.mark.parametrize(
    ("planted", "count"),
    [
        (edited_module, 1),
        (stray_module, 1),
        (stray_worker, 1),
        (edited_lock, 1),
        (two_strays, 2),
    ],
    ids=[
        "a tracked edit under src",
        "an untracked module under src",
        "an untracked worker under scripts",
        "a dependency lock edited",
        "two paths, one under each tree",
    ],
)
def test_a_tracked_edit_or_an_untracked_file_under_a_code_path_is_refused_by_the_kind_and_the_count(
    planted: Callable[[Path], None],
    count: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An untracked module is importable, so untracked counts as dirty beside a tracked edit; the refusal says the kind and how many paths, never one of them and never the clone's own path."""

    clone = clone_of(tmp_path)
    monkeypatch.setattr(code_module, "ROOT", clone)
    planted(clone)

    line = refusal_of(code_of)

    assert line.startswith(f"dirty: {count} uncommitted path(s) under the code paths")
    assert str(tmp_path) not in line and "stray" not in line and "module" not in line


def planted_site(tmp_path: Path) -> tuple[Path, Path]:
    """A site folder under tmp_path as a wheel install leaves it: the package with a question set and a bytecode cache, and the dist-info whose RECORD lists the package's files after an empty line and a malformed one.

    Returns:
        The site folder and the package folder under it.
    """

    site = tmp_path / "site"
    package = site / "thirdviewbench"
    (package / "data").mkdir(parents=True)
    (package / "__pycache__").mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "data" / "set.yaml").write_text("version: 1\n", encoding="utf-8")
    (package / "__pycache__" / "__init__.cpython-313.pyc").write_bytes(b"\0")
    info = site / "thirdviewbench-1.2.3.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(METADATA_TEXT, encoding="utf-8")
    (info / "RECORD").write_text(RECORD_LINES, encoding="utf-8")

    return site, package


def test_a_wheel_on_the_import_path_that_does_not_own_the_imported_package_leaves_the_clone_the_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wheel installed beside a clone's own source, the clone first on the import path, must not lend the dirty clone its code.

    The distribution counts only when the package folder its RECORD lists, resolved against its
    site, is the one imported, so the clone's status stays the truth, clean or dirty.
    """

    site, _ = planted_site(tmp_path)
    monkeypatch.syspath_prepend(str(site))
    clone = clone_of(tmp_path)
    monkeypatch.setattr(code_module, "ROOT", clone)

    clean = code_of()
    stray_module(clone)
    line = refusal_of(code_of)

    assert installed_distribution() is None
    assert clean == TreeCode(id=tree_id_of(clone))
    assert line.startswith("dirty: 1 uncommitted path(s) under the code paths")


def test_an_untracked_name_outside_utf8_under_a_code_path_is_counted_never_decoded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With core.quotePath off git prints a name's bytes as they are, and a decoding reader ended on one outside UTF-8 instead of refusing: the status is counted as bytes, so the name is one uncommitted path and no text."""

    clone = clone_of(tmp_path)
    subprocess.run(["git", "config", "core.quotePath", "false"], cwd=clone, check=True)
    stray = (
        clone
        / "packages"
        / "bench"
        / "src"
        / "thirdviewbench"
        / os.fsdecode(b"stray-\xff.py")
    )
    stray.write_text("", encoding="utf-8")
    monkeypatch.setattr(code_module, "ROOT", clone)

    line = refusal_of(code_of)

    assert line.startswith("dirty: 1 uncommitted path(s) under the code paths")
    assert str(tmp_path) not in line


def test_the_workers_run_from_the_pinned_tree_so_a_bunfig_in_the_callers_folder_never_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bun loads bunfig.toml from its working directory, so a worker inheriting the caller's ran a preload the pinned code never named, under the same id.

    The one spawn runs every worker from ROOT: a marker preload planted in the caller's folder
    leaves no trace through an audit run from there, while bun started in that folder loads it.
    """

    caller = tmp_path / "caller"
    caller.mkdir()
    marker = tmp_path / "marker.txt"
    (caller / "preload.ts").write_text(
        f'import {{ writeFileSync }} from "node:fs";\nwriteFileSync({json.dumps(str(marker))}, "loaded");\n',
        encoding="utf-8",
    )
    (caller / "bunfig.toml").write_text(
        'preload = ["./preload.ts"]\n', encoding="utf-8"
    )
    (caller / "empty.mts").write_text("", encoding="utf-8")
    monkeypatch.chdir(caller)

    audit(options(tmp_path / "out"))
    through_the_audit = marker.exists()
    subprocess.run(
        ["bun", "--no-env-file", str(caller / "empty.mts")], cwd=caller, check=True
    )

    assert Path.cwd() == caller and PINNED_ROOT != caller
    assert (through_the_audit, marker.exists()) == (False, True)


def test_a_folder_outside_git_with_no_installed_distribution_is_refused_as_neither(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unpacked archive is neither a clone nor a distribution: no record can name it, so the run is refused by the kind, the folder's path on no line."""

    archive = tmp_path / "archive"
    archive.mkdir()
    monkeypatch.setattr(code_module, "ROOT", archive)

    line = refusal_of(code_of)

    assert line.startswith("neither a clone nor an installed distribution")
    assert str(tmp_path) not in line


def test_a_clone_whose_status_git_cannot_give_is_refused_by_gits_exit_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A status that fails is no clean clone: the refusal carries git's exit kind and nothing git printed, which names the path."""

    clone = clone_of(tmp_path)
    monkeypatch.setattr(code_module, "ROOT", clone)
    real = code_module.git

    def failing(folder: Path, *args: str, **named: object) -> object:
        if "status" in args:
            return subprocess.CompletedProcess(
                ["git"], 128, stdout="", stderr=f"fatal: {clone}"
            )
        return real(folder, *args, **named)

    monkeypatch.setattr(code_module, "git", failing)

    line = refusal_of(code_of)

    assert line == "the clone's status: git exited 128"


def test_an_installed_distribution_reads_as_its_version_and_the_hash_of_the_package_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wheel's RECORD lists the package's own files, which the editable install's RECORD does not.

    A planted site folder reads as its version and the content hash over the package folder, the
    question set in it and the bytecode cache out, an empty and a malformed RECORD line read past;
    the tests' own editable install reads as no distribution.
    """

    site, package = planted_site(tmp_path)
    editable = installed_distribution()
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setattr(code_module, "PACKAGE", package)

    read = code_of()

    assert editable is None
    assert read == WheelCode(
        version="1.2.3",
        hash=folder_hash(package, [Path("__init__.py"), Path("data/set.yaml")]),
    )


@pytest.mark.parametrize(
    ("make", "kind"),
    [
        (
            lambda file: PermissionError(errno.EACCES, "Permission denied", file),
            "Permission denied",
        ),
        (lambda file: OSError(f"a broken read of {file}"), "OSError"),
    ],
    ids=["an errno, the system's words for it", "no errno, the class name"],
)
def test_an_unreadable_file_under_the_installed_package_is_refused_by_the_kind_never_by_the_path(
    make: Callable[[str], OSError],
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read the system refuses under a wheel's package folder would escape the leaves as a traceback naming the absolute path.

    The reader's boundary says the installed package and the error's kind, its errno's system
    words or its class, and a leaf ends on that line, exit 2, writing nothing.
    """

    site, package = planted_site(tmp_path)
    unreadable = str(package / "__init__.py")

    def refusing(*_: object) -> str:
        raise make(unreadable)

    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setattr(code_module, "PACKAGE", package)
    monkeypatch.setattr(code_module, "folder_hash", refusing)
    monkeypatch.setattr(code_module, "code_of", code_of)
    out = tmp_path / "out"

    line = refusal_of(code_of)
    exit_code, err = exit_and_stderr(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            str(LOGS),
            *AUDIT_ARGV,
            "--out",
            str(out),
            "--dry-run",
        ]
    )

    assert line == f"the installed package: {kind}"
    assert (exit_code, err.rstrip().endswith(f"error: {line}"), out.exists()) == (
        2,
        True,
        False,
    )
    assert str(tmp_path) not in line and str(tmp_path) not in err


def refusing_read(
    monkeypatch: pytest.MonkeyPatch, target: Path, error: OSError
) -> None:
    """Path.read_text raises `error` on `target` and answers as before elsewhere: an injected failure of one file's read, since CI runs as root and no mode would refuse it."""

    original = Path.read_text

    def refused(path: Path, *arguments: object, **options: object) -> str:
        if path == target:
            raise error
        return original(path, *arguments, **options)

    monkeypatch.setattr(Path, "read_text", refused)


def exit_out_err(argv: list[str]) -> tuple[int | str | None, str, str]:
    """The command's exit code, stdout and stderr, run from its line."""

    out, err = io.StringIO(), io.StringIO()
    code: int | str | None = 0
    with redirect_stdout(out), redirect_stderr(err):
        try:
            args = build_parser().parse_args(argv)
            args.run(args)
        except SystemExit as exited:
            code = exited.code

    return code, out.getvalue(), err.getvalue()


@pytest.mark.parametrize(
    ("file", "failing", "content", "kind"),
    [
        (
            "METADATA",
            lambda path: PermissionError(errno.EACCES, "Permission denied", str(path)),
            None,
            "no version in its metadata",
        ),
        (
            "RECORD",
            lambda path: OSError(errno.EIO, "Input/output error", str(path)),
            None,
            "Input/output error",
        ),
        (
            "METADATA",
            lambda path: OSError(errno.EIO, "Input/output error", str(path)),
            None,
            "Input/output error",
        ),
        ("METADATA", None, VERSIONLESS.encode(), "no version in its metadata"),
        (
            "METADATA",
            None,
            MALFORMED.encode(),
            "metadata outside the contract: string_pattern_mismatch",
        ),
        ("RECORD", None, RECORD_LINES.encode() + TRUNCATED, "invalid UTF-8"),
        ("METADATA", None, METADATA_TEXT.encode() + TRUNCATED, "invalid UTF-8"),
    ],
    ids=[
        "METADATA unreadable beside a readable RECORD, mode 000 to any reader but root",
        "an I/O error on the RECORD read",
        "an I/O error on the METADATA read",
        "METADATA without a version line",
        "a version outside the contract's shape",
        "a RECORD that is no UTF-8",
        "a METADATA that is no UTF-8",
    ],
)
def test_a_read_of_the_installed_packages_metadata_that_fails_is_refused_by_the_kind_never_by_the_path(
    file: str,
    failing: Callable[[Path], OSError] | None,
    content: bytes | None,
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The discovery, the RECORD, the metadata and the hash are read under one boundary.

    A METADATA no reader may open leaves the distribution without a version, which importlib
    swallows (into an empty message on 3.13, into its not-found error on 3.15), a read the system
    fails raises, and a file that is no UTF-8 raises on its decoding; each escaped the leaves as a
    traceback naming the absolute path. Each is the one line by the kind, exit 2, nothing
    written, no path in stdout or stderr; a version the contract refuses the same way.
    """

    site, package = planted_site(tmp_path)
    info = site / "thirdviewbench-1.2.3.dist-info"
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setattr(code_module, "PACKAGE", package)
    monkeypatch.setattr(code_module, "code_of", code_of)
    if content is not None:
        (info / file).write_bytes(content)
    if failing is not None:
        refusing_read(monkeypatch, info / file, failing(info / file))
    out = tmp_path / "out"

    line = refusal_of(code_of)
    exit_code, stdout, stderr = exit_out_err(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            str(LOGS),
            *AUDIT_ARGV,
            "--out",
            str(out),
            "--dry-run",
        ]
    )

    assert line == f"the installed package: {kind}"
    assert (exit_code, stdout, stderr.rstrip().endswith(f"error: {line}")) == (
        2,
        "",
        True,
    )
    assert not out.exists()
    assert str(tmp_path) not in line and str(tmp_path) not in stderr


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (
            FileNotFoundError("No package metadata was found."),
            "no version in its metadata",
        ),
        (
            FileNotFoundError(
                errno.ENOENT, "No such file or directory", "/planted/METADATA"
            ),
            "No such file or directory",
        ),
    ],
    ids=[
        "the library's not-found error, no errno",
        "the system's error, with its errno",
    ],
)
def test_a_metadata_read_the_library_ends_with_an_error_is_no_version_or_the_errnos_words(
    error: OSError, kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library's own not-found error for metadata it could not read reads as no version in the metadata on every interpreter, never as the library's class name.

    importlib.metadata.MetadataNotFound, since 3.15, is a FileNotFoundError with no errno; a
    FileNotFoundError with an errno from the same read is the system's and goes by the errno's
    words, never the path.
    """

    site, package = planted_site(tmp_path)
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setattr(code_module, "PACKAGE", package)

    def raising(_distribution: object) -> object:
        raise error

    monkeypatch.setattr(importlib.metadata.Distribution, "metadata", property(raising))

    line = refusal_of(code_of)

    assert line == f"the installed package: {kind}"
    assert "/planted" not in line


def called(expression: ast.expr) -> str | None:
    """The name an expression calls or spells: a call's callee, a bare name or an attribute's last part."""

    if isinstance(expression, ast.Call):
        return called(expression.func)

    if isinstance(expression, ast.Name):
        return expression.id

    if isinstance(expression, ast.Attribute):
        return expression.attr

    return None


def dotted(expression: ast.expr) -> str:
    """The dotted text of a name or an attribute chain, empty for any other expression."""

    if isinstance(expression, ast.Name):
        return expression.id

    if isinstance(expression, ast.Attribute):
        head = dotted(expression.value)
        return f"{head}.{expression.attr}" if head else ""

    return ""


def install_aliases(tree: ast.Module) -> set[str]:
    """The names a module binds to the install's readers: what it imports from importlib.metadata or importlib_metadata, and any alias it imports either module under."""

    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in INSTALL_MODULES:
            names |= {alias.asname or alias.name for alias in node.names}
        if isinstance(node, ast.Import):
            names |= {
                alias.asname
                for alias in node.names
                if alias.name in INSTALL_MODULES and alias.asname is not None
            }

    return names


def reads_the_install(call: ast.Call, aliases: set[str]) -> bool:
    """Whether the call reads the install: importlib.metadata or importlib_metadata by its dotted name or an alias, or one of the reader's own readers."""

    text = dotted(call.func)
    head = text.split(".")[0]

    return (
        any(text.startswith(f"{module}.") for module in INSTALL_MODULES)
        or head in aliases
        or called(call.func) in PACKAGE_READERS
    )


def reads_outside_the_boundary(root: Path) -> list[str]:
    """Every call under `root` that reads the install outside the one boundary, as path:line: at module level, or in a function that is neither one of the reader module's own readers nor under a `with reading_the_package()` block."""

    found: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aliases = install_aliases(tree)
        guarded = {
            id(inner)
            for node in ast.walk(tree)
            if isinstance(node, ast.With)
            and [called(item.context_expr) for item in node.items]
            == ["reading_the_package"]
            for inner in ast.walk(node)
        }
        owned = {
            id(inner)
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name in PACKAGE_READERS
            and path.name == Path(code_module.__file__).name
            for inner in ast.walk(node)
        }
        found.extend(
            f"{path.relative_to(root).as_posix()}:{node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and reads_the_install(node, aliases)
            and id(node) not in guarded | owned
        )

    return found


def test_every_read_of_the_install_anywhere_in_the_package_sits_inside_the_one_boundary(
    tmp_path: Path,
) -> None:
    """A read of the install added tomorrow in any module would escape the boundary again, as the user agent's version read at import did.

    The census over every module under src refuses a call to importlib.metadata, to
    importlib_metadata or to one of the reader's own readers that sits at module level or in a
    function outside the reader's readers and outside a `with reading_the_package()` block, by its
    place: the control plants a module-level version, a function-level one through an imported
    name, and a call to a reader from another module, and the tree passes.
    """

    planted = tmp_path / "pkg"
    planted.mkdir()
    shutil.copy(Path(code_module.__file__), planted / "code.py")
    (planted / "other.py").write_text(
        "import importlib.metadata\n"
        "from importlib.metadata import version\n\n"
        'VERSION = importlib.metadata.version("example")\n\n\n'
        "def agent() -> str:\n"
        '    return version("example")\n\n\n'
        "def code() -> object:\n"
        "    from thirdviewbench.code import installed_distribution\n\n"
        "    return installed_distribution()\n",
        encoding="utf-8",
    )

    assert reads_outside_the_boundary(planted) == [
        "other.py:4",
        "other.py:8",
        "other.py:14",
    ]
    assert reads_outside_the_boundary(SRC) == []


def test_a_metadata_read_that_fails_before_any_import_of_the_command_is_refused_by_the_kind_in_a_fresh_process(
    tmp_path: Path,
) -> None:
    """The user agent once read the distribution's version at import, before the boundary existed, and a failing METADATA read ended the command in a traceback naming the absolute path.

    In a fresh interpreter, the package imported from a planted site whose METADATA read fails
    before any import of the command, the command exits 2 on the kind line with no path in
    stdout or stderr and nothing written: no read of the install happens at import.
    """

    site = tmp_path / "site"
    shutil.copytree(
        SRC, site / "thirdviewbench", ignore=shutil.ignore_patterns("__pycache__")
    )
    info = site / "thirdviewbench-1.2.3.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(METADATA_TEXT, encoding="utf-8")
    (info / "RECORD").write_text(RECORD_LINES, encoding="utf-8")
    out = tmp_path / "out"
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        *AUDIT_ARGV,
        "--out",
        str(out),
        "--dry-run",
    ]

    completed = subprocess.run(
        [sys.executable, "-c", PROBE, str(site), str(info / "METADATA"), *argv],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    assert completed.stderr.rstrip().endswith(
        "error: the installed package: Input/output error"
    )
    assert completed.stdout == "" and not out.exists()
    assert str(tmp_path) not in completed.stderr


def test_every_leaf_that_runs_a_model_reads_the_code_before_any_call_and_refuses_by_kind_writing_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit run, survey, root draft and grade each read the code once their arguments are read, a dry run included: a dirty clone is a usage error, exit 2, by the kind and the count, with no output folder or file made and no path on stderr."""

    def dirty() -> TreeCode:
        raise CodeError(DIRTY)

    monkeypatch.setattr(code_module, "code_of", dirty)
    out = tmp_path / "out"
    records = tmp_path / "records.jsonl"
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    lines = [
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            str(LOGS),
            *AUDIT_ARGV,
            "--out",
            str(out),
            "--dry-run",
        ],
        ["survey", "deepswe-leaderboard", "--out", str(out)],
        [
            "root",
            "draft",
            "--log-folder",
            str(DRAFT_LOGS),
            "--out",
            str(records),
            "--score",
            "0.5",
            "--similarity",
            "0.9",
            *MODELS_ARGV,
            "--dry-run",
        ],
        grade_argv(tmp_path, profile, query=False),
    ]

    outcomes = [exit_and_stderr(argv) for argv in lines]

    assert [code for code, _ in outcomes] == [2, 2, 2, 2]
    assert all(err.rstrip().endswith(REFUSED_BY_LEAF) for _, err in outcomes)
    assert all(str(tmp_path) not in err for _, err in outcomes)
    assert not out.exists() and not records.exists()
    assert not report_path(records).exists()


def test_the_graders_store_header_names_the_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store's first line is the run's identity, which Store.opened compares field by field on a rerun: the code is among its fields, so a store bought under another code is another run."""

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    code, _, _ = ran(grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch)
    header = (
        (tmp_path / "out" / "answers.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )

    assert code == 0
    assert json.loads(header)["code"] == CODE.model_dump()


def test_the_draft_report_names_the_code_at_the_start_and_the_end_and_another_code_is_another_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report written before the first call and again at the end carries the code among the settings a resume holds equal, outside the per-run ones.

    So a records file drafted under another code is refused by the report's existing guard naming
    code, and the dry run's report carries it too.
    """

    written: list[Report] = []
    real = draft_writer.write_report

    def watching(out: object, report: Report) -> None:
        written.append(report)
        real(out, report)

    monkeypatch.setattr(draft_run, "write_report", watching)
    out = tmp_path / "records.jsonl"

    draft(draft_options(out))
    dry = draft_plan(draft_options(out, scripts=FORBIDDEN_SCRIPTS))

    assert [report.settings.code for report in written] == [CODE, CODE]
    assert (
        Report.model_validate_json(report_path(out).read_bytes()).settings.code == CODE
    )
    assert dry.settings.code == CODE
    with pytest.raises(
        ValueError,
        match=r"other settings, code: another setting is a new --out$",
    ):
        draft(draft_options(out, code=OTHER_CODE))


def forward_without_code(line: dict[str, object]) -> dict[str, object]:
    """The line without its code, so the raw contract's refusal is the code field's alone."""

    without = dict(line)
    del without["code"]

    return without


def test_the_audit_refuses_a_records_file_under_another_code_in_its_existing_form_and_resumes_under_the_same(
    tmp_path: Path,
) -> None:
    """Every records line names the run's code, the resume guard compares it as it compares the tokenizer, and counts.json names it on the run.

    A file under another code is a new --out, the same code resumes with nothing to send; the dry
    run, the report mode, reads across code pins, since it audits nothing, and counts the file as
    done.
    """

    out = tmp_path / "out"
    first = audit(options(out))
    lines = records_text(out).splitlines()
    under_other = replace(options(out), code=OTHER_CODE)

    with pytest.raises(
        ValueError, match=r"^records\.jsonl:1: written under another code: a new --out$"
    ):
        audit(under_other)
    assert plan(under_other).units == 0
    resumed = audit(options(out))

    assert first.run.code == CODE and resumed.run.code == CODE
    assert [json.loads(line)["code"] for line in lines] == [CODE.model_dump()] * len(
        lines
    )
    assert (resumed.turns, resumed.run.calls) == (first.turns, 0)

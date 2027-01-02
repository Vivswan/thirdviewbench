"""generated/ held to the contracts, and the contracts to the bun sources.

The emit writes the modules the bun sources import and no other; the audit refuses to start a
worker while a schema module is missing or behind; a worker whose schema declares no field it
reads ends the run with one line and no run again.
"""

import errno
import json
import os
import re
import shutil
import signal
import subprocess
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pytest
from helpers.audit import (
    EXPECTED_RECORDS,
    FORBIDDEN_CLASSIFY,
    LOGS,
    QUESTIONS_FILE,
    options,
    records_text,
)
from helpers.endpoint import AUDIT_ARGV
from pydantic import BaseModel

import thirdviewbench.data.audit.call.retry as retry_module
import thirdviewbench.data.audit.walk.walk as walk_module
import thirdviewbench.workers as workers_module
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.emit import (
    HEADER,
    OS_WORDS_HEADER,
    OS_WORDS_MODULE,
    emit,
    leftover,
    sources,
    stale,
)
from thirdviewbench.data.audit.call.retry import fatal
from thirdviewbench.data.audit.run import Workers, audit, plan
from thirdviewbench.readers.refused import PlacedError, why
from thirdviewbench.workers import GATEWAY, GENERATED, StaleGeneratedError, WorkerError
from thirdviewbench.workers import ROOT as REPOSITORY

# The preload that serves the real sessions worker its schema as an emission before the turn gained its reader rule, by $BEHIND_SCHEMA.
BEHIND_SCHEMA = GATEWAY / "tests" / "helpers" / "behind-schema.ts"

# The sessions worker's module, the one each case puts behind.
SESSIONS_MODULE = "sessions.schema.ts"

# Every module, in the emitter's order, as a folder gone whole is named.
MODULES = list(sources())

# The one line to run, as every refusal of a stale generated/ ends.
NEXT = "run bun run bootstrap, then rerun"

# The TypeScript compiler over the tsconfig of the folder it runs in, stopping once the program is built, every module resolution traced in its own words.
TRACE = [
    "bun",
    "node_modules/.bin/tsc",
    "-p",
    "tsconfig.json",
    "--listFilesOnly",
    "--traceResolution",
]

# The trace's lines around one resolution, the opening one naming the specifier and the importer, the closing one the file reached or that none was; a path runs to the closing delimiter, since a quote in a folder's name is printed as it is.
RESOLVING = re.compile(
    r"^======== Resolving module '(?P<name>.*?)' from '(?P<importer>.*)'\. ========$"
)
RESOLVED = re.compile(
    r"^======== Module name '.*?' was successfully resolved to '(?P<path>.*?)'"
    r"(?: with Package ID '.*')?\. ========$"
)
UNRESOLVED = re.compile(r"^======== Module name '.*' was not resolved\. ========$")


def started(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The worker scripts started from here on, by name in start order, recorded at the one seam the walk and the sessions in flight start a worker through."""

    starts: list[str] = []
    run = workers_module.run_worker

    def recorded(
        script: Path,
        args: list[str],
        requests: Iterable[BaseModel],
        record: type[BaseModel],
        window: int = 1,
    ) -> Iterable[BaseModel]:
        starts.append(script.name)
        return run(script, args, requests, record, window)

    monkeypatch.setattr(retry_module, "run_worker", recorded)
    monkeypatch.setattr(walk_module, "run_worker", recorded)
    return starts


def behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of generated/ under tmp_path, which the audit reads as its generated/ from here on with tmp_path as its root, so a refusal names generated/<module> as production does, wherever tmp_path sits."""

    copy = tmp_path / "generated"
    shutil.copytree(GENERATED, copy)
    monkeypatch.setattr(workers_module, "ROOT", tmp_path)
    monkeypatch.setattr(workers_module, "GENERATED", copy)
    return copy


def module_gone(copy: Path) -> None:
    """The sessions module missing, as before the first bootstrap."""

    (copy / SESSIONS_MODULE).unlink()


def field_gone(copy: Path) -> None:
    """The sessions module as emitted before the turn gained its reader rule: the turn's property and its required entry gone, the tail's, which came after the rule, left as they are."""

    path = copy / SESSIONS_MODULE
    head, turn, rest = path.read_text().partition("export const turnSchema")
    rest, properties = re.subn(
        r',\n    "reader_rule": \{\n(?:      [^\n]*\n)*    \}', "", rest, count=1
    )
    rest, required = re.subn(r',\n    "reader_rule"(?=,\n)', "", rest, count=1)
    assert (turn, properties, required) == ("export const turnSchema", 1, 1)
    path.write_text(head + turn + rest)


def earlier_emitter(copy: Path) -> None:
    """The sessions module as an earlier emitter wrote it, the same schema under another header."""

    path = copy / SESSIONS_MODULE
    text = path.read_text()
    assert text.count(HEADER) == 1
    path.write_text(text.replace(HEADER, "// Generated by an earlier emitter."))


def two_gone(copy: Path) -> None:
    """Two modules missing, named in the emitter's order whatever the folder's."""

    (copy / "render.schema.ts").unlink()
    (copy / SESSIONS_MODULE).unlink()


def folder_gone(copy: Path) -> None:
    """generated/ not there at all, as before the first bootstrap of a clone."""

    shutil.rmtree(copy)


def bun_options(flag: str, path: Path) -> str:
    """The BUN_OPTIONS giving `flag` the value `path`. bun reads the value as its own shell line: a space splits it, a bare quote, apostrophe or backslash is dropped, and any of the four after a backslash is kept, so each one in the path gets one."""

    escaped = re.sub(r"""[ "'\\]""", r"\\\g<0>", str(path))
    return f"{flag} {escaped}"


def behind_line(stale: str) -> tuple[str, str]:
    """The module and the one line a worker ends on for `stale`, the module, the schema and the field three words apart."""

    module, name, field = stale.split(" ")
    line = (
        f"{name} declares no {field} const: packages/gateway/generated/ is behind "
        "packages/bench/src/thirdviewbench/contracts, run bun run bootstrap"
    )
    return module, line


def ended_on(error: WorkerError, script: str, stale: str) -> None:
    """The run ended on `script`'s one line for `stale`: the module as the path, the line as the error, no request named, read as the worker's own failure."""

    module, line = behind_line(stale)

    assert str(error) == f"{script} refused, exit 1"
    assert error.report is not None
    assert (
        fatal(error),
        error.report.on_request,
        error.report.path,
        error.report.error,
    ) == (True, False, module, line)


def resolutions(trace: str) -> Iterator[tuple[str, Path, Path | None]]:
    """Each module resolution of the compiler's trace: the specifier, the importing file, and the file reached, None for none."""

    name, importer = "", Path()
    for line in trace.splitlines():
        opened = RESOLVING.match(line)
        if opened is not None:
            name, importer = opened["name"], Path(opened["importer"])
            continue

        resolved = RESOLVED.match(line)
        if resolved is not None:
            yield name, importer, Path(resolved["path"])
        elif UNRESOLVED.match(line) is not None:
            yield name, importer, None


def looked_for(name: str, importer: Path, reached: Path | None) -> Path | None:
    """The file one resolution reached, or, for a relative specifier the compiler found no file for, the file it looked for beside the importer; None for a package specifier that reached nothing, which no module under generated/ answers."""

    if reached is not None:
        return reached.resolve()

    if name.startswith("."):
        return (importer.parent / name).resolve()

    return None


def imported_modules(root: Path, generated: Path | None = None) -> set[str]:
    """The modules under `generated`, `root`'s own generated/ when None, that the bun sources under `root` import.

    The imports are read by the TypeScript compiler's own module resolution over the tsconfig at `root`, so a
    re-export and a type-only import count and a commented line does not.

    An import of a module nothing emits reaches no file and counts under the name it looked for,
    so it shows as imported and emitted by nothing.
    """

    generated = (root / "generated" if generated is None else generated).resolve()
    trace = subprocess.run(TRACE, cwd=root, capture_output=True, text=True, check=False)
    assert trace.returncode == 0, trace.stderr

    paths = (looked_for(*resolution) for resolution in resolutions(trace.stdout))
    return {
        str(path.relative_to(generated))
        for path in paths
        if path is not None and path.is_relative_to(generated)
    }


@pytest.mark.parametrize(
    ("put_behind", "files", "named"),
    [
        (module_gone, [SESSIONS_MODULE], f"generated/{SESSIONS_MODULE} is"),
        (field_gone, [SESSIONS_MODULE], f"generated/{SESSIONS_MODULE} is"),
        (earlier_emitter, [SESSIONS_MODULE], f"generated/{SESSIONS_MODULE} is"),
        (
            two_gone,
            [SESSIONS_MODULE, "render.schema.ts"],
            f"generated/{SESSIONS_MODULE}, generated/render.schema.ts are",
        ),
        (folder_gone, MODULES, "generated/ is"),
    ],
    ids=[
        "a module missing",
        "a field gone from a module",
        "a module from an earlier emitter",
        "two modules missing",
        "the folder missing",
    ],
)
def test_a_generated_folder_behind_the_contracts_is_refused_by_file_before_any_worker_starts(
    put_behind: Callable[[Path], None],
    files: list[str],
    named: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A generated/ emitted before a contract changed is one line naming the module and bun run bootstrap, at exit 2 from the command line, before any read, any worker start and any paid call.

    Without it the sessions worker crashed at startup on the field the module did not declare, and
    the audit ran it again as a death until the retries were spent, ending on the exit code alone.
    The dry run and the run refuse alike, the comparison is byte for byte, so a module an earlier
    emitter wrote is behind whatever it parses to, and a folder gone whole is named once.
    """

    copy = behind(tmp_path, monkeypatch)
    put_behind(copy)
    starts = started(monkeypatch)
    out = tmp_path / "out"
    reason = (
        f"{named} missing or behind packages/bench/src/thirdviewbench/contracts: {NEXT}"
    )

    assert stale(copy) == [copy / name for name in files]

    args = build_parser().parse_args(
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
    with pytest.raises(SystemExit) as refusal:
        args.run(args)

    err = capsys.readouterr().err
    error_line = f"{args.command.prog}: error: {reason}"
    assert (
        refusal.value.code,
        error_line in err.splitlines(),
        str(tmp_path) in err,
    ) == (
        2,
        True,
        False,
    )

    for entry in (plan, audit):
        with pytest.raises(StaleGeneratedError) as refused:
            entry(options(out))

        assert str(refused.value) == reason

    assert (starts, out.exists()) == ([], False)


def test_a_module_left_by_a_retired_contract_is_counted_at_the_refusal_and_removed_by_the_emit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A contract's retirement leaves its module in every clone bootstrapped before it, and the check over the expected modules alone passed that clone, so a worker could still import the retired shape.

    The leftover is counted in the refusal line, never named, its name being the folder's listing;
    the emit removes it; an entry without the emitter's mark is neither counted nor removed,
    whatever folder --out named.
    """

    copy = behind(tmp_path, monkeypatch)
    starts = started(monkeypatch)
    out = tmp_path / "out"
    gone = copy / "zz_gone.schema.ts"
    gone.write_text(f"{HEADER}\n\nexport const zzGoneSchema = {{}} as const;\n")
    note = copy / "notes.txt"
    note.write_text("hand-written\n")
    one = (
        "1 module of a retired contract is missing or behind "
        f"packages/bench/src/thirdviewbench/contracts: {NEXT}"
    )

    assert (stale(copy), leftover(copy)) == ([], [gone])

    args = build_parser().parse_args(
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
    with pytest.raises(SystemExit) as refusal:
        args.run(args)

    err = capsys.readouterr().err
    assert (refusal.value.code, f"{args.command.prog}: error: {one}" in err) == (
        2,
        True,
    )
    assert "zz_gone" not in err

    for entry in (plan, audit):
        with pytest.raises(StaleGeneratedError) as refused:
            entry(options(out))

        assert str(refused.value) == one

    (copy / "zz_gone_too.schema.ts").write_text(f"{OS_WORDS_HEADER}\n")
    (copy / SESSIONS_MODULE).unlink()
    with pytest.raises(StaleGeneratedError) as both:
        plan(options(out))

    assert str(both.value) == (
        f"generated/{SESSIONS_MODULE}, 2 modules of retired contracts are missing or behind"
        f" packages/bench/src/thirdviewbench/contracts: {NEXT}"
    )

    written = emit(copy)

    assert (stale(copy), leftover(copy), gone.exists(), note.read_text()) == (
        [],
        [],
        False,
        "hand-written\n",
    )
    assert [path.name for path in written] == MODULES
    assert sorted(path.name for path in copy.iterdir()) == sorted(
        [*MODULES, "notes.txt"]
    )
    assert (starts, out.exists()) == ([], False)


def test_an_entry_of_no_contract_the_check_cannot_read_is_refused_at_the_folder_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listed entry's name is the folder's listing, a stored value, so an entry no contract produces that the check cannot stat or read is refused at generated/ with the errno's kind and never its name.

    An expected module is named, its name being the emitter's own. The entry here is a link to
    itself, which every stat refuses with a link loop.
    """

    copy = behind(tmp_path, monkeypatch)
    starts = started(monkeypatch)
    out = tmp_path / "out"
    looped = copy / "zz_looped.schema.ts"
    looped.symlink_to(looped)
    said = f"generated/: {os.strerror(errno.ELOOP)}"

    with pytest.raises(PlacedError) as raised:
        audit(options(out))

    assert str(raised.value) == said

    args = build_parser().parse_args(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            str(LOGS),
            *AUDIT_ARGV,
            "--out",
            str(out),
        ]
    )
    with pytest.raises(SystemExit) as refusal:
        args.run(args)

    assert refusal.value.code == f"audit run: {said}"
    assert "zz_looped" not in str(refusal.value.code)
    assert (starts, out.exists()) == ([], False)


@pytest.mark.parametrize(
    ("errno", "named"),
    [(13, True), (5, False)],
    ids=["a permission error naming the file", "an I/O error naming none"],
)
def test_a_generated_module_that_cannot_be_read_is_refused_by_its_place_under_generated_and_the_kind(
    errno: int,
    named: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A module the check cannot read is refused by the generated folder's name and the module's, the package's own text, and the errno's kind: never the checkout's absolute path, never the error's own words, which are planted here, and no worker starts.

    The system names no file on some failures, an I/O error among them, and the module is named
    all the same.
    """

    behind(tmp_path, monkeypatch)
    starts = started(monkeypatch)
    out = tmp_path / "out"
    read_bytes = Path.read_bytes

    def refused(path: Path) -> bytes:
        if path.name != SESSIONS_MODULE:
            return read_bytes(path)

        given = (
            (errno, "planted words", str(path)) if named else (errno, "planted words")
        )
        raise OSError(*given)

    monkeypatch.setattr(Path, "read_bytes", refused)
    said = f"generated/{SESSIONS_MODULE}: {os.strerror(errno)}"

    with pytest.raises(PlacedError) as raised:
        audit(options(out))

    assert str(raised.value) == said

    args = build_parser().parse_args(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            str(LOGS),
            *AUDIT_ARGV,
            "--out",
            str(out),
        ]
    )
    with pytest.raises(SystemExit) as refusal:
        args.run(args)

    assert refusal.value.code == f"audit run: {said}"
    assert "planted" not in str(refusal.value.code)
    assert (starts, out.exists()) == ([], False)


@pytest.mark.parametrize(
    ("errno", "strerror"),
    [(13, "Permission denied"), (5, "Input/output error")],
    ids=["a permission error", "an I/O error"],
)
def test_an_error_naming_no_file_passes_as_it_is(
    errno: int, strerror: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OSError the comparison raises with no file named, a permission error or an I/O error, passes through the check as it is, its sense kept, where naming it from the root would have failed on the missing name."""

    def nameless(folder: Path) -> list[Path]:
        raise OSError(errno, f"{strerror} under {folder.name}")

    monkeypatch.setattr(workers_module, "stale", nameless)
    starts = started(monkeypatch)
    out = tmp_path / "out"

    with pytest.raises(OSError) as passed:
        audit(options(out))

    assert str(passed.value) == f"[Errno {errno}] {strerror} under generated"
    assert (starts, out.exists()) == ([], False)


def test_a_current_generated_folder_is_what_the_emitter_writes_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control: generated/ as bootstrapped is byte for byte what the emitter writes now, the check passes it, and the run starts its workers and writes the records as before, so the check costs the run nothing but the read."""

    starts = started(monkeypatch)
    out = tmp_path / "out"
    emitted = tmp_path / "emitted"

    assert stale(GENERATED) == []
    assert stale(emitted) == [emitted / name for name in MODULES]

    written = emit(emitted)

    assert stale(emitted) == []
    assert [path.name for path in written] == MODULES
    assert [path.read_bytes() for path in written] == [
        (GENERATED / name).read_bytes() for name in MODULES
    ]

    audit(options(out))

    assert records_text(out) == EXPECTED_RECORDS
    assert starts == ["sessions.mts"]


def test_the_emit_writes_exactly_the_modules_the_bun_sources_import(
    tmp_path: Path,
) -> None:
    """What would drift silently: a schema emitted for no bun import, which every bootstrap writes and the stale check holds every worker to for nothing, or an import of a module nothing emits, which the typecheck alone names.

    Both read as one difference: the files emit() writes against the modules the TypeScript
    compiler resolves under generated/ for the bun sources.
    """

    emitted = {path.name for path in emit(tmp_path)}

    imported = imported_modules(REPOSITORY, GENERATED)

    assert imported == emitted, (
        f"emitted for no bun import: {sorted(emitted - imported)}; "
        f"imported and emitted by nothing: {sorted(imported - emitted)}"
    )


# A worker importing one module, one for its type alone, one re-exported and one nothing emits, with one import commented out.
WORKER = """\
import { kept } from "../generated/kept.schema.ts";
import type { Typed } from "../generated/typed.schema.ts";
export { again } from "../generated/reexported.schema.ts";
// import { commented } from "../generated/commented.schema.ts";
import { missing } from "../generated/missing.schema.ts";
console.log(kept, missing);
"""

# What each module of the worker's folder exports, enough for every line of WORKER.
MODULE = "export const kept = 1 as const;\nexport type Typed = number;\nexport const again = 2 as const;\n"


@pytest.mark.parametrize(
    "folder",
    ["with space", 'with "quotes"', "with 'quotes'"],
    ids=["a space", "double quotes", "apostrophes"],
)
def test_the_imports_are_read_whole_under_a_folder_named_with_a_space_or_a_quote(
    folder: str, tmp_path: Path
) -> None:
    """What would drift silently: the trace names each path between quotes and prints a quote inside a folder's name as it is.

    A parse stopping at the first quote read a checkout under such a folder as importing
    nothing, and the pin called every module unused. The module imported, the one imported for
    its type alone, the one re-exported and the one nothing emits count; the commented line does
    not, though its module is there.
    """

    root = tmp_path / folder
    (root / "scripts").mkdir(parents=True)
    (root / "generated").mkdir()
    shutil.copy(REPOSITORY / "tsconfig.json", root / "tsconfig.json")
    (root / "node_modules").symlink_to(REPOSITORY / "node_modules")
    (root / "scripts" / "worker.mts").write_text(WORKER)
    for name in ("kept", "typed", "reexported", "commented"):
        (root / "generated" / f"{name}.schema.ts").write_text(MODULE)

    assert imported_modules(root) == {
        "kept.schema.ts",
        "typed.schema.ts",
        "reexported.schema.ts",
        "missing.schema.ts",
    }


@pytest.mark.parametrize(
    "folder",
    ["with space", 'with "quotes"', "with 'quotes'", "with\\backslash"],
    ids=["a space", "double quotes", "apostrophes", "a backslash"],
)
def test_bun_options_keeps_each_character_bun_splits_on_or_drops(
    folder: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path under a folder named with a space, double quotes, apostrophes or a backslash reaches bun's flag whole through BUN_OPTIONS, which bun reads as its own shell line, read back as the env file it loads from there.

    Unescaped, bun splits at the space or drops the quote or the backslash, and no file is found.
    The read-back goes through --env-file, a path bun opens as a file on every version, where the
    resolver behind --preload finds no module under a backslash on bun 1.4.4 and does on 1.5.0.

    bun keeps a MARK the parent carries over the file's, so one is set here to another value and
    left out of the child's environment: the file's value read back says the child started
    without it.
    """

    env_file = tmp_path / folder / "mark.env"
    env_file.parent.mkdir()
    env_file.write_text("MARK=read\n")
    monkeypatch.setenv("MARK", "inherited")
    env = {key: value for key, value in os.environ.items() if key != "MARK"}
    env["BUN_OPTIONS"] = bun_options("--env-file", env_file)

    outcome = subprocess.run(
        ["bun", "-e", "console.log(process.env.MARK)"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert (outcome.returncode, outcome.stdout, outcome.stderr) == (0, "read\n", "")


@pytest.mark.parametrize(
    "kind", ["property", "const"], ids=["no reader_rule property", "no const on it"]
)
def test_the_sessions_worker_served_a_schema_behind_its_contract_ends_the_run_after_one_start(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real sessions worker, served its generated schema as an emission before the turn gained its reader rule, ends the audit at its first start with one line, no request named, so the run ends on it with no run again.

    The line names the module, the schema and the field. Without it the read threw a TypeError the
    audit took for a death and ran the worker again until the retries were spent. generated/ itself
    is current, so the audit's own check passes and the worker alone meets the stale schema, through
    a preload bun takes from its environment, here under a scratch path with a space in it.
    """

    preload = tmp_path / "with space" / BEHIND_SCHEMA.name
    preload.parent.mkdir()
    preload.write_bytes(BEHIND_SCHEMA.read_bytes())
    monkeypatch.setenv("BUN_OPTIONS", bun_options("--preload", preload))
    monkeypatch.setenv("BEHIND_SCHEMA", kind)
    starts = started(monkeypatch)
    out = tmp_path / "out"
    workers = Workers(classify=FORBIDDEN_CLASSIFY)

    with pytest.raises(WorkerError) as failure:
        audit(options(out, workers=workers))

    ended_on(
        failure.value,
        "sessions.mts",
        "packages/gateway/generated/sessions.schema.ts turnSchema reader_rule",
    )
    assert starts == ["sessions.mts"]
    assert (records_text(out), (out / "counts.json").exists()) == ("", False)


def test_the_os_words_module_says_an_errno_as_why_does(tmp_path: Path) -> None:
    """The one table for both sides: the emitted words for a missing file, a denial and a folder are what why() says of the same errno.

    The table is keyed by the constant name node puts on an error's code, so a worker's line and a
    Python line say one failure alike. The denial's word is pinned here, since no test produces one
    while the suite runs as root.
    """

    emit(tmp_path)
    module = (tmp_path / OS_WORDS_MODULE).read_text(encoding="utf-8")
    table = json.loads(module[module.index("{") : module.rindex("}") + 1])

    assert [table[name] for name in ("ENOENT", "EACCES", "EISDIR")] == [
        why(OSError(number, "planted words", "planted path"))
        for number in (errno.ENOENT, errno.EACCES, errno.EISDIR)
    ]
    assert table["EACCES"] == "Permission denied"
    assert "planted" not in module


def test_a_fifo_in_a_modules_place_is_behind_and_never_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FIFO where a generated module should be is behind, named by stale() without a read: a read of a FIFO with no writer blocks, and the check once opened every object there; a two-second alarm ends the test if it blocks."""

    copy = behind(tmp_path, monkeypatch)
    module = copy / "sessions.schema.ts"
    module.unlink()
    os.mkfifo(module)

    def expired(*_: object) -> None:
        raise TimeoutError("the stale check blocked on the FIFO")

    monkeypatch.setattr(signal, "alarm", signal.alarm)
    earlier = signal.signal(signal.SIGALRM, expired)
    signal.alarm(2)
    try:
        names = [path.name for path in stale(copy)]
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, earlier)

    assert names == ["sessions.schema.ts"]

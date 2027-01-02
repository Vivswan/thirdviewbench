"""The shared output guard from the operator's side: on every command whose output goes through it, a refusal is one line naming the flag and the kind, never a path, git's text or a traceback, and a plain folder beside the checkout passes."""

import argparse
import errno
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple, NoReturn

import pytest
from helpers.audit import LOGS as AUDIT_LOGS
from helpers.audit import QUESTIONS_FILE
from helpers.endpoint import AUDIT_ARGV, ENDPOINT_ARGV
from helpers.root_draft import LOGS as DRAFT_LOGS
from helpers.root_draft import MODELS_ARGV

from thirdviewbench import arguments, cli
from thirdviewbench.arguments import (
    GivenFile,
    GivenFolder,
    Parser,
    PlacedError,
    placed_at,
)
from thirdviewbench.cli import build_parser
from thirdviewbench.data.survey.cli import CACHE_VARIABLE, cache_root
from thirdviewbench.readers.refused import os_words
from thirdviewbench.workers import PACKAGE

CALIBRATION = PACKAGE / "tests" / "data" / "calibration"
GRADERS = PACKAGE / "tests" / "data" / "graders"

# A profile file for profile derive's positional, which the parser reads for being a file alone, and for grade's --profile, which reads it whole.
PROFILE = b"reader: a reader who skims\nconditions: []\nrule: Reply.\n"

# The refusals a failing call ends in: the kind, then git's exit kind, never its text.
NOT_LAUNCHED = "git could not say which checkout holds it: git could not be launched"
EXITED = "git could not say which checkout holds it: git exited 128"
NOT_ANSWERED = "git could not say whether it ignores it: git exited 128"
TRACKED = (
    "inside a checkout where git would track it. Pick a folder outside any checkout, "
    "or one git ignores, such as work/audit."
)

# A name past NAME_MAX, 255 bytes on Linux and macOS alike, which every stat of it refuses with no injection.
TOO_LONG = "a" * 256


class Refusal(NamedTuple):
    """One refusal: where --out points, under given/, the test's folder holding the file notes.txt, or checkout/, a checkout with the repository's ignore rules, what is made to fail on the way, and the words after the flag.

    "stat" fails the stat of every path under given/, which each probe of the guard reaches, is_dir
    and exists alike, so an --out that exists trips it as one that does not.
    """

    out: str
    failing: str
    words: str


class Command(NamedTuple):
    """One command's line, OUT and PROFILE standing for the paths the test fills in, an --out that passes, the refusals its kind of output meets, and the type its parser hands the run."""

    line: list[str]
    good: str
    refusals: dict[str, Refusal]
    takes: type


FOLDER_REFUSALS = {
    "a file": Refusal("given/notes.txt", "", "a file, not a folder"),
    "under a file": Refusal(
        "given/notes.txt/deeper/audit-out",
        "",
        "under a file, so nothing can be made there",
    ),
    "a stat denied": Refusal("given/audit-out", "stat", "Permission denied"),
    "a stat denied on a folder there": Refusal("given", "stat", "Permission denied"),
    "a name too long": Refusal(f"given/{TOO_LONG}", "", "File name too long"),
    "a NUL byte in the name": Refusal("given/au\0dit-out", "", "not a usable path"),
    "git not launched": Refusal("given/audit-out", "launch", NOT_LAUNCHED),
    "git failing": Refusal("given/audit-out", "rev-parse", EXITED),
    "check-ignore failing": Refusal(
        "checkout/work/audit-out", "check-ignore", NOT_ANSWERED
    ),
    "tracked": Refusal("checkout/src/audit-out", "", TRACKED),
}

FILE_REFUSALS = {
    "a folder": Refusal("given", "", "a folder, not a file"),
    "named as a folder": Refusal("given/missing/", "", "named as a folder, not a file"),
    "in a file": Refusal("given/notes.txt/records.jsonl", "", "a file, not a folder"),
    "under a file": Refusal(
        "given/notes.txt/deeper/records.jsonl",
        "",
        "under a file, so nothing can be made there",
    ),
    "a stat denied": Refusal("given/out/records.jsonl", "stat", "Permission denied"),
    "a stat denied on a folder there": Refusal("given", "stat", "Permission denied"),
    "a name too long": Refusal(f"given/{TOO_LONG}", "", "File name too long"),
    "a NUL byte in the name": Refusal("given/rec\0ords.jsonl", "", "not a usable path"),
    "git not launched": Refusal("given/out/records.jsonl", "launch", NOT_LAUNCHED),
    "git failing": Refusal("given/out/records.jsonl", "rev-parse", EXITED),
    "check-ignore failing": Refusal(
        "checkout/work/records.jsonl", "check-ignore", NOT_ANSWERED
    ),
    "tracked": Refusal("checkout/src/records.jsonl", "", TRACKED),
}

COMMANDS = {
    "audit run": Command(
        [
            "audit",
            "run",
            "--questions",
            str(QUESTIONS_FILE),
            str(AUDIT_LOGS),
            *AUDIT_ARGV,
            "--out",
            "OUT",
        ],
        "given/audit-out",
        FOLDER_REFUSALS,
        Path,
    ),
    "grade": Command(
        [
            "grade",
            "--out",
            "OUT",
            "--profile",
            "PROFILE",
            "--reply",
            str(GRADERS / "reply.md"),
            "--judges",
            "example:judge-1",
            *ENDPOINT_ARGV,
        ],
        "given/audit-out",
        FOLDER_REFUSALS,
        GivenFolder,
    ),
    "survey": Command(
        ["survey", "deepswe-leaderboard", "--out", "OUT"],
        "given/audit-out",
        FOLDER_REFUSALS,
        Path,
    ),
    "profile derive": Command(
        ["profile", "derive", "PROFILE", "--out", "OUT"],
        "given/audit-out",
        FOLDER_REFUSALS,
        GivenFolder,
    ),
    "contracts emit": Command(
        ["contracts", "emit", "--out", "OUT"],
        "given/audit-out",
        FOLDER_REFUSALS,
        GivenFolder,
    ),
    "audit report": Command(
        [
            "audit",
            "report",
            "--questions",
            str(QUESTIONS_FILE),
            str(CALIBRATION / "records.jsonl"),
            "--units",
            str(CALIBRATION / "units.jsonl"),
            "--out",
            "OUT",
        ],
        "given/out/records.jsonl",
        FILE_REFUSALS,
        Path,
    ),
    "root draft": Command(
        [
            "root",
            "draft",
            "--log-folder",
            str(DRAFT_LOGS),
            "--out",
            "OUT",
            "--score",
            "0.7",
            "--similarity",
            "0.9",
            *MODELS_ARGV,
        ],
        "given/out/records.jsonl",
        FILE_REFUSALS,
        GivenFile,
    ),
}


def given(tmp_path: Path) -> Path:
    """The test's own folder given/ under tmp_path, holding the file notes.txt, with the profile file and the checkout conftest makes beside it, so a stat failing under given/ never reaches a command's other arguments."""

    folder = tmp_path / "given"
    folder.mkdir()
    (folder / "notes.txt").write_text("kept\n", encoding="utf-8")
    (tmp_path / "profile.yaml").write_bytes(PROFILE)

    return folder


def line_of(command: str, tmp_path: Path, out: str) -> list[str]:
    """The command's line with OUT filled as `out` under tmp_path, joined as text so a trailing slash survives, and PROFILE as the profile file beside given/."""

    filled = {
        "OUT": f"{tmp_path}/{out}",
        "PROFILE": str(tmp_path / "profile.yaml"),
    }

    return [filled.get(word, word) for word in COMMANDS[command].line]


def failing(kind: str, under: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make one call on the guard's way fail by `kind`, the stat of a path under `under`, git's launch, or git's rev-parse or check-ignore answer, each naming a path in its own words, which the refusal must drop."""

    stat = Path.stat
    run = subprocess.run

    def denied(path: Path, **kwargs: bool) -> os.stat_result:
        if path.is_relative_to(under):
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return stat(path, **kwargs)

    def not_launched(*_args: object, **_kwargs: object) -> NoReturn:
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", "git")

    def exited(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if kind not in args:
            return run(args, **kwargs)
        return subprocess.CompletedProcess(
            args,
            128,
            b"",
            f"fatal: cannot change to '{under}': Permission denied\n".encode(),
        )

    if kind == "stat":
        monkeypatch.setattr(Path, "stat", denied)
    elif kind == "launch":
        monkeypatch.setattr(subprocess, "run", not_launched)
    elif kind:
        monkeypatch.setattr(subprocess, "run", exited)


@pytest.mark.usefixtures("checkout")
@pytest.mark.parametrize(
    ("command", "kind"),
    [(command, kind) for command, taker in COMMANDS.items() for kind in taker.refusals],
    ids=lambda value: value.replace(" ", "-"),
)
def test_a_refusal_of_the_output_guard_is_the_flag_and_the_kind_on_every_command(
    command: str,
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The operator reads one line, the flag argparse names and the kind: a path would repeat what they typed, git's line names it, and an error under the guard would be a traceback where a usage error exits 2.

    Each failure is made to name the path in its own words, so the line proves they were dropped. The
    file guard once probed outside the catch: a stat denied on a folder that exists, or a name too
    long for the file system, reached the operator as a traceback with the path from `audit report`
    and `root draft`. A NUL byte in the name raised a ValueError, which argparse printed with the
    path as an invalid value; argv and the environment cannot carry one, so only a call reaches it.
    Since CPython 3.14 pathlib's exists() and is_dir() answer False to every OS error, so the guard
    passed an --out whose stat was denied or whose name was too long, and the file guard called a
    folder whose stat was denied a folder; the guard stats for itself now.
    """

    folder = given(tmp_path)
    refused = COMMANDS[command].refusals[kind]
    failing(refused.failing, folder, monkeypatch)

    with pytest.raises(SystemExit) as exited:
        build_parser().parse_args(line_of(command, tmp_path, refused.out))

    err = capsys.readouterr().err
    assert exited.value.code == 2
    assert (
        err.splitlines()[-1]
        == f"thirdviewbench {command}: error: argument --out: {refused.words}"
    )
    assert str(tmp_path) not in err


@pytest.mark.parametrize("command", list(COMMANDS))
def test_an_out_in_a_plain_folder_outside_any_checkout_passes_on_every_command(
    command: str, tmp_path: Path
) -> None:
    """The control of the refusals above: the same lines with --out under a plain folder outside any checkout parse, and args.out is the path resolved, in the type each command's parser hands its run.

    A guard refusing more than it should fails here rather than passing above.
    """

    given(tmp_path)
    good = COMMANDS[command].good

    args = build_parser().parse_args(line_of(command, tmp_path, good))

    taken = COMMANDS[command].takes
    out = args.out if isinstance(args.out, Path) else args.out.path
    assert (isinstance(args.out, taken), out) == (True, (tmp_path / good).resolve())


@pytest.mark.parametrize(
    ("named", "taken"),
    [("given", arguments.folder), ("given/notes.txt", arguments.file)],
    ids=["a-folder", "a-file"],
)
def test_a_denied_stat_on_a_folder_or_file_that_is_there_is_the_errnos_words(
    named: str,
    taken: Callable[[str], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The types behind every flag naming a folder or a file that is there, a tier's root and a loop record among them: a stat the system refuses is the errno's words, never "not a folder" or "not a file".

    pathlib's is_dir() and is_file() answer False to every OS error since CPython 3.14, so a denied
    stat once read as no folder and no file.
    """

    folder = given(tmp_path)
    failing("stat", folder, monkeypatch)

    with pytest.raises(argparse.ArgumentTypeError, match=r"^Permission denied$"):
        taken(str(tmp_path / named))


@pytest.mark.parametrize("named", ["--cache", CACHE_VARIABLE])
def test_the_cache_root_is_refused_in_the_guards_words_after_its_own_name(
    named: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A folder the command resolves through the guard itself, outside argparse's type call, names the flag or the variable where argparse would name --out, then the same kind, so one grammar reaches the operator from every flag."""

    folder = given(tmp_path)
    monkeypatch.delenv(CACHE_VARIABLE, raising=False)
    line = ["survey", "deepswe-leaderboard", "--out", str(folder / "out")]
    if named == "--cache":
        line.extend(["--cache", str(folder / "notes.txt")])
    else:
        monkeypatch.setenv(named, str(folder / "notes.txt"))
    args = build_parser().parse_args(line)

    with pytest.raises(SystemExit) as exited:
        cache_root(args)

    err = capsys.readouterr().err
    assert exited.value.code == 2
    assert (
        err.splitlines()[-1]
        == f"thirdviewbench survey: error: {named}: a file, not a folder"
    )
    assert str(tmp_path) not in err


def test_an_os_error_is_said_by_its_place_and_its_kind_never_by_the_path_it_names() -> (
    None
):
    """os_words once appended the basename of the error's filename, a path the command resolved, a link's target among them: the kind alone now.

    Under placed_at the place comes first, the nearer of two places; an error the system gave
    no words for is said by its errno's name.
    """

    denied = PermissionError(
        errno.EACCES, "Permission denied", "/planted/planted-target.report.json"
    )

    assert os_words(denied) == "Permission denied"

    with (
        pytest.raises(PlacedError) as placed,
        placed_at("the report beside records.jsonl"),
    ):
        raise denied

    assert (
        os_words(placed.value) == "the report beside records.jsonl: Permission denied"
    )
    assert "planted" not in f"{placed.value}"
    assert (placed.value.errno, placed.value.filename) == (errno.EACCES, None)

    with pytest.raises(PlacedError) as nearer, placed_at("outer"), placed_at("inner"):
        raise denied

    assert os_words(nearer.value) == "inner: Permission denied"
    assert os_words(OSError()) == "OSError"

    worded = OSError(
        errno.EACCES,
        "Failed to open local file '/planted/secret/embeddings.parquet.part'. Detail: [errno 13] Permission denied",
    )

    assert os_words(worded) == "Permission denied"
    assert (
        os_words(FileNotFoundError("/planted/secret/words.parquet"))
        == "FileNotFoundError"
    )


@pytest.mark.parametrize(
    "command",
    [name for name, one in COMMANDS.items() if one.refusals is FOLDER_REFUSALS],
)
def test_an_empty_out_is_refused_as_no_folder_on_every_folder_out_command(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--out ""` is refused at the flag, value-free, exit 2, on every command whose --out is a folder, grade and profile derive among them: an empty name once resolved to the working directory, and a run wrote there naming its files from the root."""

    given(tmp_path)
    filled = {"OUT": "", "PROFILE": str(tmp_path / "profile.yaml")}
    argv = [filled.get(word, word) for word in COMMANDS[command].line]

    with pytest.raises(SystemExit) as ending:
        build_parser().parse_args(argv)

    assert ending.value.code == 2
    assert (
        capsys.readouterr()
        .err.splitlines()[-1]
        .endswith("argument --out: an empty name is no folder")
    )


def test_contracts_emit_spells_each_file_under_out_as_typed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`contracts emit --out ./alias/schemas` prints each written file under the folder as typed, the link's target reaching no line, and the files land under the target: a bare Path once printed whatever the type resolved."""

    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "alias").symlink_to(real, target_is_directory=True)
    monkeypatch.chdir(tmp_path)

    args = build_parser().parse_args(["contracts", "emit", "--out", "./alias/schemas"])
    args.run(args)

    lines = capsys.readouterr().out.splitlines()
    assert lines and all(line.startswith("./alias/schemas/") for line in lines)
    assert all(str(real) not in line for line in lines)
    assert sorted(path.name for path in (real / "schemas").iterdir()) == sorted(
        Path(line).name for line in lines
    )


def test_contracts_emit_refuses_a_directory_in_a_modules_way_by_its_typed_place(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory occupying a module's name under an --out given through a link is refused as one line, the module's place by the folder's typed spelling and the errno's words, exit 1, no traceback, the link's target absent from every line.

    The run once passed the resolved path on and caught nothing, so a traceback named the target.
    """

    hidden = tmp_path / "hidden"
    (hidden / "forms" / "sessions.schema.ts").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(hidden, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["contracts", "emit", "--out", "./alias/forms"])

    with pytest.raises(SystemExit) as ending:
        args.run(args)

    captured = capsys.readouterr()
    assert ending.value.code == 1
    assert captured.err.splitlines() == [
        "contracts emit: ./alias/forms/sessions.schema.ts: Is a directory"
    ]
    assert captured.out == ""
    assert "hidden" not in captured.err


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="writes to /dev/full")
def test_contracts_emit_refuses_a_module_whose_write_fails_by_its_typed_place(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module linked to /dev/full under an --out given through a link fails on the write, not the open, and is refused as one line, its place by the folder's typed spelling and the errno's words, exit 1, no traceback, the link's target in neither stream.

    The run once said `contracts emit: --out: No space left on device`, falling back to the flag,
    since the system names no file on a write that fails.
    """

    hidden = tmp_path / "hidden"
    (hidden / "forms").mkdir(parents=True)
    (hidden / "forms" / "sessions.schema.ts").symlink_to("/dev/full")
    (tmp_path / "alias").symlink_to(hidden, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["contracts", "emit", "--out", "./alias/forms"])

    with pytest.raises(SystemExit) as ending:
        args.run(args)

    captured = capsys.readouterr()
    assert ending.value.code == 1
    assert captured.err.splitlines() == [
        "contracts emit: ./alias/forms/sessions.schema.ts: No space left on device"
    ]
    assert captured.out == ""
    assert "hidden" not in captured.err + captured.out


def leaf_parsers(parser: argparse.ArgumentParser) -> list[argparse.ArgumentParser]:
    """The parsers of the tree under `parser` that have no subparsers of their own, each once, whatever aliases name it."""

    children = [
        child
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
        for child in dict.fromkeys(action.choices.values())
    ]
    if not children:
        return [parser]

    return [leaf for child in children for leaf in leaf_parsers(child)]


def test_every_leaf_parser_names_itself_as_the_command_in_its_defaults() -> None:
    """Every leaf of the tree carries itself as `command` in its defaults, set where its subparsers action made it, so a line said by the command's name has the leaf's name wherever the parse ended.

    Eight leaves once set none, and the net said the program's name for them.
    """

    leaves = leaf_parsers(build_parser())

    assert len(leaves) >= 8
    assert [leaf.get_default("command") is leaf for leaf in leaves] == [True] * len(
        leaves
    )


def test_an_os_error_no_boundary_worded_ends_the_command_by_the_leaf_s_name_and_the_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OS error no nearer boundary words, a full disk under the command's own output line, ends the command on one line, the leaf's name and the errno's words, exit 1, never a traceback: `contracts emit: No space left on device`."""

    monkeypatch.setattr(
        sys,
        "argv",
        ["thirdviewbench", "contracts", "emit", "--out", str(tmp_path / "generated")],
    )

    def full(_text: str) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(sys.stdout, "write", full)

    with pytest.raises(SystemExit) as ending:
        cli.main()

    captured = capsys.readouterr()
    assert ending.value.code == 1
    assert (
        captured.err.splitlines()[-1] == f"contracts emit: {os.strerror(errno.ENOSPC)}"
    )
    assert "Traceback" not in captured.err


# The flags every command that calls a model takes beside its endpoint group, and the names its in-flight bound goes by.
RATE_FLAGS = {"--retries", "--backoff", "--backoff-cap"}
IN_FLIGHT_FLAGS = {"--parallel", "--window", "--workers"}


def flags_of(parser: argparse.ArgumentParser) -> set[str]:
    """The flags the parser takes."""

    return {flag for action in parser._actions for flag in action.option_strings}


def lacking(parser: argparse.ArgumentParser) -> list[str]:
    """The commands under `parser` that open an endpoint group without the three retry flags or without an in-flight flag."""

    return [
        sub.prog
        for sub in leaf_parsers(parser)
        if "--endpoint" in flags_of(sub)
        and not (RATE_FLAGS <= flags_of(sub) and IN_FLIGHT_FLAGS & flags_of(sub))
    ]


def test_every_command_that_calls_a_model_has_the_retry_flags_and_an_in_flight_flag() -> (
    None
):
    """A command that opens an endpoint group calls a model, so it takes the three retry flags and an in-flight bound.

    --retries, --backoff and --backoff-cap, and one of the in-flight names in use; a command added
    tomorrow with the group alone fails here, as the bare parser shows.
    """

    root = build_parser()
    calling = sorted(
        sub.prog for sub in leaf_parsers(root) if "--endpoint" in flags_of(sub)
    )
    bare = Parser(prog="bare")
    bare.add_argument("--endpoint")

    assert lacking(root) == []
    assert calling == [
        "thirdviewbench audit run",
        "thirdviewbench grade",
        "thirdviewbench root continue",
        "thirdviewbench root draft",
        "thirdviewbench root embed",
        "thirdviewbench run",
    ]
    assert lacking(bare) == ["bare"]

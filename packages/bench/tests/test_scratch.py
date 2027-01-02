"""The scratch root's teardown seen from outside, three cases, and the two steps of its removal a sweep never reaches.

A pytest run of a stand-in, given a temp dir of its own, leaves nothing in it however the run ends,
a SIGKILL included, which the reaper covers after the run, and a root a dead run left goes at the
next run's start while a live run's stays. The reaper handed a link, and the give-back of a folder
no one may read, are read on the helpers themselves, since both sweeps drop a link before the
removal and a removal passes under root whatever the modes.
"""

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Generator
from pathlib import Path

import pytest
from helpers.scratch_common import opened

ROOT = Path(__file__).resolve().parent.parent
STANDINS = Path("tests") / "helpers" / "standins"
PREFIX = "thirdviewbench-pytest-"

# A suffix no pid can be, forty nines, which names no root and must survive a sweep.
BEYOND_ANY_PID = "9" * 40

# pytest's exit on an interrupt, which both signals become.
INTERRUPTED = 2

# The most a wait on the child holds, in seconds: its start up to the marker, its end after the signal and the reaper's removal after a kill each take under a second alone, and a machine shared with other suites needs the margin.
PATIENCE = 60.0

# What a child run never inherits: the temp dir, which each test sets for the child alone, and PYTEST_ADDOPTS, which pytest would put in front of the child's own arguments, a shard's list on CI among them.
NOT_INHERITED = ("TMPDIR", "PYTEST_ADDOPTS")


def environment(**given: str) -> dict[str, str]:
    """This process's environment for a child pytest run: less NOT_INHERITED, with `given` set."""

    kept = {key: value for key, value in os.environ.items() if key not in NOT_INHERITED}

    return {**kept, **given}


@contextlib.contextmanager
def running(
    standin: str, area: Path, flags: tuple[str, ...] = ()
) -> Generator[subprocess.Popen[bytes]]:
    """A pytest run of `standin` from the repository root, its temp dir `area`, the interpreter given `flags`, killed on the way out if it still runs, so a failed assertion leaves no child behind."""

    child = subprocess.Popen(
        [
            sys.executable,
            *flags,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            str(STANDINS / standin),
        ],
        cwd=ROOT,
        env=environment(TMPDIR=str(area)),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        yield child
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def ended(child: subprocess.Popen[bytes]) -> tuple[int, bytes, bytes]:
    """The child's exit code, stdout and stderr, waited for up to PATIENCE."""

    out, err = child.communicate(timeout=PATIENCE)

    return child.returncode, out, err


def within(condition: Callable[[], bool]) -> bool:
    """Whether `condition` holds within PATIENCE, read every fifty milliseconds: what the tests wait on is a file's presence, which nothing signals."""

    end = time.monotonic() + PATIENCE
    while not condition():
        if time.monotonic() >= end:
            return False
        time.sleep(0.05)

    return True


def emptied(area: Path) -> bool:
    """Whether `area` empties within PATIENCE: a run that ended on a signal it saw removed its root before it exited, and after a kill the reaper removes it once it sees the run gone."""

    return within(lambda: not any(area.iterdir()))


def marker_of(area: Path, child: subprocess.Popen[bytes]) -> bool:
    """Whether the child's root under `area` holds the stand-in's marker within PATIENCE, so the signal lands while the root is in use. A child that ends first ends the wait, since no marker follows."""

    marker = area / f"{PREFIX}{child.pid}" / "worker-left"
    within(lambda: marker.exists() or child.poll() is not None)

    return marker.exists()


def unmarked(child: subprocess.Popen[bytes]) -> str:
    """Why the child's marker never came, for the assertion: it still runs, or it ended, with its code and output. A child still running is not waited for, so the failure stays within one PATIENCE."""

    if child.poll() is None:
        return "the child still runs"

    return f"the child ended: {ended(child)}"


def reapers_of(pid: int) -> list[int]:
    """The reaper processes started for the run with `pid`, read from the process table under /proc."""

    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            arguments = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if (
            any(a.endswith(b"scratch_reaper.py") for a in arguments)
            and str(pid).encode() in arguments
        ):
            found.append(int(entry.name))

    return found


def dead_pid() -> int:
    """The pid of a process that has ended, for a root no live run owns."""

    gone = subprocess.Popen(["true"])
    gone.wait()

    return gone.pid


def linked_target(tmp_path: Path) -> Path:
    """A folder outside any root, with a folder inside, both at mode 755, for a link under the prefix to point at."""

    target = tmp_path / "target"
    (target / "inside").mkdir(parents=True)
    target.chmod(0o755)
    (target / "inside").chmod(0o755)

    return target


def modes_of(target: Path) -> list[int]:
    """The permission bits of `target` and its inner folder."""

    return [path.stat().st_mode & 0o777 for path in (target, target / "inside")]


def test_a_run_whose_test_fails_leaves_nothing_and_no_reaper(tmp_path: Path) -> None:
    """The stand-in saw its marker under the root, the run failed, and the temp dir is empty after it.

    The release stopped the reaper, which is for an abrupt end alone: under -W default no
    ResourceWarning of a running subprocess is printed at exit, and none is left in the process
    table where /proc gives one.
    """

    area = tmp_path / "area"
    area.mkdir()
    with running("scratch_failing.py", area, ("-W", "default")) as child:
        code, out, err = ended(child)

    assert (code, b"1 failed, 1 passed" in out, b"ResourceWarning" in err) == (
        1,
        True,
        False,
    )
    assert list(area.iterdir()) == []
    # The process table is read from /proc; on a system without one the warning alone reads the reaper's end.
    if Path("/proc").is_dir():
        assert reapers_of(child.pid) == []


@pytest.mark.parametrize(
    ("sent", "exit_code"),
    [
        (signal.SIGINT, INTERRUPTED),
        (signal.SIGTERM, INTERRUPTED),
        (signal.SIGKILL, -signal.SIGKILL),
    ],
)
def test_a_run_ended_by_a_signal_leaves_nothing(
    sent: signal.Signals, exit_code: int, tmp_path: Path
) -> None:
    """The signal lands while the root is in use, the run ends as the signal has it, interrupted or killed, and the temp dir empties after it: by the run's own release on a signal it sees, by the reaper after a kill."""

    area = tmp_path / "area"
    area.mkdir()
    with running("scratch_sleeping.py", area) as child:
        assert marker_of(area, child), unmarked(child)
        child.send_signal(sent)
        code, _, _ = ended(child)

    assert code == exit_code
    assert emptied(area)


def test_a_root_a_dead_run_left_goes_at_the_next_start_a_live_one_and_a_link_stay(
    tmp_path: Path,
) -> None:
    """A root named with a dead pid is gone after the next run, a folder no one may read inside it included; the run itself ran, as its failure shows.

    Kept: a root named with a live pid, one named beyond any pid, and a dead-pid name that is a
    link to an unrelated folder, whose target keeps its folders and their modes.
    """

    area = tmp_path / "area"
    area.mkdir()
    locked = area / f"{PREFIX}{dead_pid()}" / "locked"
    locked.mkdir(parents=True)
    (locked / "inside").write_text("")
    locked.chmod(0)
    (area / f"{PREFIX}{os.getpid()}").mkdir()
    (area / f"{PREFIX}{BEYOND_ANY_PID}").mkdir()
    target = linked_target(tmp_path)
    link = area / f"{PREFIX}{dead_pid()}"
    link.symlink_to(target)

    with running("scratch_failing.py", area) as child:
        code, _, _ = ended(child)

    assert code == 1
    assert {entry.name for entry in area.iterdir()} == {
        f"{PREFIX}{os.getpid()}",
        f"{PREFIX}{BEYOND_ANY_PID}",
        link.name,
    }
    assert (link.is_symlink(), modes_of(target)) == (True, [0o755, 0o755])


def test_the_reaper_given_a_link_leaves_it_and_its_target_alone(tmp_path: Path) -> None:
    """The reaper removes only a folder: handed a link to an unrelated folder as the root, it ends with the link, the target and the target's modes as they were. The sweeps drop a link before the removal, so only the reaper reaches this guard."""

    target = linked_target(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(target)
    outcome = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests" / "helpers" / "scratch_reaper.py"),
            str(dead_pid()),
            str(link),
        ],
        check=False,
        capture_output=True,
        timeout=60,
    )

    assert (outcome.returncode, link.is_symlink(), modes_of(target)) == (
        0,
        True,
        [0o755, 0o755],
    )


def test_opened_gives_every_folder_of_a_tree_back_to_its_owner(tmp_path: Path) -> None:
    """The give-back step the removal goes through, read off the modes themselves: a mode-0 folder, a mode-0 folder under it and the root read back as owner rwx alone after opened(), the file inside untouched.

    A removal passes under root whatever the modes, so only the modes read back prove the step there.
    The tree is locked from the inside out, each mode read as it is set, so every read works without root.
    """

    root = tmp_path / "root"
    locked = root / "locked"
    inner = locked / "inner"
    inner.mkdir(parents=True)
    (inner / "inside").write_text("", encoding="utf-8")
    (inner / "inside").chmod(0o600)
    before = {}
    for folder, mode in ((inner, 0), (locked, 0), (root, 0o755)):
        folder.chmod(mode)
        before[folder.relative_to(root)] = folder.stat().st_mode & 0o777

    opened(root)

    after = {
        folder.relative_to(root): folder.stat().st_mode & 0o777
        for folder in (root, locked, inner)
    }
    assert before == {Path("locked/inner"): 0, Path("locked"): 0, Path(): 0o755}
    assert after == {
        Path(): 0o700,
        Path("locked"): 0o700,
        Path("locked/inner"): 0o700,
    }
    assert (inner / "inside").stat().st_mode & 0o777 == 0o600

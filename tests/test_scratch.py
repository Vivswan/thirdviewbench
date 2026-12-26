"""The scratch root's teardown seen from outside.

A pytest run of a stand-in, given a temp dir of its own, leaves nothing in it however the run ends,
a SIGKILL included, which the reaper covers after the run, and a root a dead run left goes at the
next run's start while a live run's stays.
"""

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STANDINS = Path("tests") / "helpers" / "standins"
PREFIX = "thirdviewbench-pytest-"

# A suffix no pid can be, forty nines, which names no root and must survive a sweep.
BEYOND_ANY_PID = "9" * 40

# Two runs in one interpreter, each under a temp dir of its own, the first dir gone before the second run: tempfile's dir must be back to unset between them, or the second run looks for the first dir.
TWO_RUNS = """
import os, shutil, sys, tempfile
import pytest
first, second, standin = sys.argv[1:4]
assert tempfile.tempdir is None
os.environ["TMPDIR"] = first
a = pytest.main(["-q", "-p", "no:cacheprovider", standin])
assert tempfile.tempdir is None, tempfile.tempdir
shutil.rmtree(first)
os.environ["TMPDIR"] = second
b = pytest.main(["-q", "-p", "no:cacheprovider", standin])
assert tempfile.tempdir is None, tempfile.tempdir
print(int(a), int(b))
"""

# A caller with a tempfile dir of its own meeting the nested --basetemp refusal: the refusal must leave that dir as it was.
REFUSED_KEEPS_TEMPDIR = """
import os, sys, tempfile
import pytest
area, mine, standin = sys.argv[1:4]
os.environ["TMPDIR"] = area
tempfile.tempdir = mine
code = pytest.main(["-q", "-p", "no:cacheprovider", f"--basetemp={area}", standin])
print(int(code), tempfile.tempdir == mine)
"""

# A refusal met with tempfile's dir unset, the refused dir then removed and TMPDIR pointed elsewhere: the next run must find its own dir, so tempfile's dir must be back to unset.
REFUSED_THEN_ANOTHER_RUN = """
import os, shutil, sys, tempfile
import pytest
first, second, standin = sys.argv[1:4]
assert tempfile.tempdir is None
os.environ["TMPDIR"] = first
a = pytest.main(["-q", "-p", "no:cacheprovider", f"--basetemp={first}", standin])
assert tempfile.tempdir is None, tempfile.tempdir
shutil.rmtree(first)
os.environ["TMPDIR"] = second
b = pytest.main(["-q", "-p", "no:cacheprovider", standin])
assert tempfile.tempdir is None, tempfile.tempdir
print(int(a), int(b))
"""

# A caller that ignores SIGTERM around two runs, pytest --help and the failing stand-in: the reaper inherits the disposition, so a stop by SIGTERM would hang, and the caller's handler must be back afterwards.
IGNORING_SIGTERM = """
import os, signal, sys
import pytest
area, standin = sys.argv[1:3]
os.environ["TMPDIR"] = area
signal.signal(signal.SIGTERM, signal.SIG_IGN)
a = pytest.main(["--help", "-p", "no:cacheprovider"])
b = pytest.main(["-q", "-p", "no:cacheprovider", standin])
assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN, signal.getsignal(signal.SIGTERM)
print(int(a), int(b))
"""

# pytest's exit on an interrupt, which both signals become.
INTERRUPTED = 2


@contextlib.contextmanager
def running(
    standin: str, area: Path, flags: tuple[str, ...] = (), options: tuple[str, ...] = ()
) -> Iterator[subprocess.Popen[bytes]]:
    """A pytest run of `standin` from the repository root, its temp dir `area`, the interpreter given `flags` and pytest `options`, killed on the way out if it still runs, so a failed assertion leaves no child behind."""

    child = subprocess.Popen(
        [
            sys.executable,
            *flags,
            "-m",
            "pytest",
            *options,
            "-q",
            "-p",
            "no:cacheprovider",
            str(STANDINS / standin),
        ],
        cwd=ROOT,
        env={**os.environ, "TMPDIR": str(area)},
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
    """The child's exit code, stdout and stderr, waited for up to a minute."""

    out, err = child.communicate(timeout=60)

    return child.returncode, out, err


def emptied(area: Path) -> bool:
    """Whether `area` empties within a few seconds, the time the reaper takes to see the run gone."""

    for _ in range(100):
        if not any(area.iterdir()):
            return True
        time.sleep(0.05)

    return False


def marker_of(area: Path, pid: int) -> bool:
    """Wait until the child's root under `area` holds the stand-in's marker, so the signal lands while the root is in use."""

    marker = area / f"{PREFIX}{pid}" / "worker-left"
    for _ in range(400):
        if marker.exists():
            return True
        time.sleep(0.05)

    return False


def test_a_run_whose_test_fails_leaves_nothing(tmp_path: Path) -> None:
    """The stand-in saw its marker under the root, the run failed, and the temp dir is empty after it."""

    area = tmp_path / "area"
    area.mkdir()
    with running("scratch_failing.py", area) as child:
        code, out, _ = ended(child)

    assert (code, b"1 failed, 1 passed" in out) == (1, True)
    assert list(area.iterdir()) == []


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
    """The signal lands while the root is in use, the run ends as the signal has it, interrupted or killed, and the temp dir empties after it."""

    area = tmp_path / "area"
    area.mkdir()
    with running("scratch_sleeping.py", area) as child:
        assert marker_of(area, child.pid)
        child.send_signal(sent)
        code, _, _ = ended(child)

    assert code == exit_code
    assert emptied(area)


def test_a_root_a_dead_run_left_goes_at_the_next_start_a_live_one_stays(
    tmp_path: Path,
) -> None:
    """A root named with a dead pid is gone after the next run, one named with a live pid is kept, one named beyond any pid is kept too, and the run itself ran, as its failure shows."""

    area = tmp_path / "area"
    area.mkdir()
    gone = subprocess.Popen(["true"])
    gone.wait()
    (area / f"{PREFIX}{gone.pid}").mkdir()
    (area / f"{PREFIX}{os.getpid()}").mkdir()
    (area / f"{PREFIX}{BEYOND_ANY_PID}").mkdir()

    with running("scratch_failing.py", area) as child:
        code, _, _ = ended(child)

    assert code == 1
    assert {entry.name for entry in area.iterdir()} == {
        f"{PREFIX}{os.getpid()}",
        f"{PREFIX}{BEYOND_ANY_PID}",
    }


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


def test_a_completed_run_leaves_no_reaper_and_no_warning_of_one(tmp_path: Path) -> None:
    """The run's release stops its reaper, which is for an abrupt end alone, so none outlives a run that ended on its own, and under -W default no ResourceWarning of a running subprocess is printed at exit."""

    if not Path("/proc").is_dir():
        pytest.skip("the process table is read from /proc")
    area = tmp_path / "area"
    area.mkdir()
    with running("scratch_failing.py", area, ("-W", "default")) as child:
        code, _, err = ended(child)

    assert (code, reapers_of(child.pid), b"ResourceWarning" in err) == (1, [], False)


def test_two_runs_in_one_interpreter_each_under_its_own_temp_dir(
    tmp_path: Path,
) -> None:
    """The dir tempfile answers goes back to unset after a run, so the second run, under another temp dir with the first gone, finds its own."""

    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    outcome = subprocess.run(
        [
            sys.executable,
            "-c",
            TWO_RUNS,
            str(first),
            str(second),
            str(STANDINS / "scratch_failing.py"),
        ],
        cwd=ROOT,
        env={key: value for key, value in os.environ.items() if key != "TMPDIR"},
        capture_output=True,
        check=False,
        timeout=120,
    )

    # The inner runs print their own reports first, so the two exit codes are the last line.
    assert (outcome.returncode, outcome.stdout.strip().splitlines()[-1]) == (
        0,
        b"1 1",
    ), outcome.stderr.decode()
    assert list(second.iterdir()) == []


def test_a_caller_that_ignores_sigterm_still_gets_its_runs_ended_and_the_root_gone(
    tmp_path: Path,
) -> None:
    """The reaper inherits the ignored SIGTERM, so it is stopped with SIGKILL: both runs end, the caller's handler is back, and the temp dir is empty."""

    area = tmp_path / "area"
    area.mkdir()
    outcome = subprocess.run(
        [
            sys.executable,
            "-c",
            IGNORING_SIGTERM,
            str(area),
            str(STANDINS / "scratch_failing.py"),
        ],
        cwd=ROOT,
        env={key: value for key, value in os.environ.items() if key != "TMPDIR"},
        capture_output=True,
        check=False,
        timeout=120,
    )

    assert (outcome.returncode, outcome.stdout.strip().splitlines()[-1]) == (
        0,
        b"0 1",
    ), outcome.stderr.decode()
    assert list(area.iterdir()) == []


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ({}, "{area}/data-gym-cache"),
        ({"DATA_GYM_CACHE_DIR": "{area}/given"}, None),
        ({"TIKTOKEN_CACHE_DIR": "{area}/mine"}, "{area}/mine"),
    ],
    ids=["neither given", "DATA_GYM_CACHE_DIR given", "TIKTOKEN_CACHE_DIR given"],
)
def test_tiktoken_cache_dir_is_defaulted_only_when_neither_name_is_given(
    given: dict[str, str], expected: str | None, tmp_path: Path
) -> None:
    """With neither name set the cache is pointed at the incoming temp dir's data-gym-cache, and a name the caller set, DATA_GYM_CACHE_DIR included, is left to stand."""

    area = tmp_path / "area"
    area.mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in (
            "TMPDIR",
            "TIKTOKEN_CACHE_DIR",
            "DATA_GYM_CACHE_DIR",
            "EXPECTED_TIKTOKEN_CACHE_DIR",
        )
    }
    env.update(
        {key: value.format(area=area) for key, value in given.items()}, TMPDIR=str(area)
    )
    if expected is not None:
        env["EXPECTED_TIKTOKEN_CACHE_DIR"] = expected.format(area=area)
    outcome = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            str(STANDINS / "scratch_cache.py"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        check=False,
        timeout=60,
    )

    assert outcome.returncode == 0, outcome.stdout.decode()


def test_a_folder_no_one_may_read_goes_with_the_root_and_with_a_dead_root(
    tmp_path: Path,
) -> None:
    """A test killed after a chmod(0) leaves such a folder: the run's release removes it with the root, and the next run removes a dead root holding one."""

    area = tmp_path / "area"
    area.mkdir()
    with running("scratch_locked.py", area) as child:
        code, _, _ = ended(child)
    assert (code, list(area.iterdir())) == (0, [])

    gone = subprocess.Popen(["true"])
    gone.wait()
    dead = area / f"{PREFIX}{gone.pid}"
    locked = dead / "locked"
    locked.mkdir(parents=True)
    (locked / "inside").write_text("")
    locked.chmod(0)
    with running("scratch_failing.py", area) as child:
        code, _, _ = ended(child)

    assert (code, list(area.iterdir())) == (1, [])


def test_the_conftest_collects_under_the_importlib_import_mode(tmp_path: Path) -> None:
    """Importlib leaves sys.path alone, so the shared module is loaded by its path: the stand-in runs and fails as always rather than collection failing."""

    area = tmp_path / "area"
    area.mkdir()
    with running(
        "scratch_failing.py", area, options=("--import-mode=importlib",)
    ) as child:
        code, out, _ = ended(child)

    assert (code, b"1 failed, 1 passed" in out, list(area.iterdir())) == (1, True, [])


@pytest.mark.parametrize(
    ("temp", "base"),
    [("area", "area"), ("area/inner", "area")],
    ids=["--basetemp equal to TMPDIR", "--basetemp a parent of TMPDIR"],
)
def test_a_basetemp_the_root_would_sit_in_is_refused_before_anything_is_made(
    temp: str, base: str, tmp_path: Path
) -> None:
    """Pytest clears a given --basetemp at its first tmp_path, which would take the root with it, so the run refuses the pair with one line, exit 4, and nothing is left in either."""

    (tmp_path / "area" / "inner").mkdir(parents=True)
    outcome = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--basetemp={tmp_path / base}",
            str(STANDINS / "scratch_failing.py"),
        ],
        cwd=ROOT,
        env={**os.environ, "TMPDIR": str(tmp_path / temp)},
        capture_output=True,
        check=False,
        timeout=60,
    )

    assert (outcome.returncode, b"would nest" in outcome.stderr) == (4, True), (
        outcome.stderr.decode()
    )
    assert sorted(entry.name for entry in (tmp_path / "area").iterdir()) == ["inner"]
    assert list((tmp_path / "area" / "inner").iterdir()) == []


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


def test_a_link_under_the_prefix_is_left_alone_by_the_sweep_its_target_untouched(
    tmp_path: Path,
) -> None:
    """A dead-pid name that is a link to an unrelated folder is no root: the sweep neither follows it nor removes it, and the target keeps its folders and their modes."""

    area = tmp_path / "area"
    area.mkdir()
    target = linked_target(tmp_path)
    gone = subprocess.Popen(["true"])
    gone.wait()
    link = area / f"{PREFIX}{gone.pid}"
    link.symlink_to(target)

    with running("scratch_failing.py", area) as child:
        code, _, _ = ended(child)

    assert (code, link.is_symlink(), [entry.name for entry in area.iterdir()]) == (
        1,
        True,
        [link.name],
    )
    assert modes_of(target) == [0o755, 0o755]


def test_the_reaper_given_a_link_leaves_it_and_its_target_alone(tmp_path: Path) -> None:
    """The reaper removes only a folder: handed a link to an unrelated folder as the root, it ends with the link, the target and the target's modes as they were."""

    target = linked_target(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(target)
    gone = subprocess.Popen(["true"])
    gone.wait()
    outcome = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests" / "helpers" / "scratch_reaper.py"),
            str(gone.pid),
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


def test_a_refused_basetemp_leaves_the_caller_tempfile_dir_as_it_was(
    tmp_path: Path,
) -> None:
    """The refusal comes before anything of the run is made, so a tempfile dir the caller set is still theirs after exit 4."""

    area = tmp_path / "area"
    mine = tmp_path / "mine"
    area.mkdir()
    mine.mkdir()
    outcome = subprocess.run(
        [
            sys.executable,
            "-c",
            REFUSED_KEEPS_TEMPDIR,
            str(area),
            str(mine),
            str(STANDINS / "scratch_failing.py"),
        ],
        cwd=ROOT,
        env={key: value for key, value in os.environ.items() if key != "TMPDIR"},
        capture_output=True,
        check=False,
        timeout=60,
    )

    assert (outcome.returncode, outcome.stdout.strip().splitlines()[-1]) == (
        0,
        b"4 True",
    ), outcome.stderr.decode()


def test_a_refusal_leaves_tempfile_unset_so_the_next_run_under_another_dir_succeeds(
    tmp_path: Path,
) -> None:
    """With tempfile's dir unset before, the refusal puts it back unset rather than on the refused dir, so after that dir is gone a run under another TMPDIR finds its own."""

    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    outcome = subprocess.run(
        [
            sys.executable,
            "-c",
            REFUSED_THEN_ANOTHER_RUN,
            str(first),
            str(second),
            str(STANDINS / "scratch_failing.py"),
        ],
        cwd=ROOT,
        env={key: value for key, value in os.environ.items() if key != "TMPDIR"},
        capture_output=True,
        check=False,
        timeout=120,
    )

    assert (outcome.returncode, outcome.stdout.strip().splitlines()[-1]) == (
        0,
        b"4 1",
    ), outcome.stderr.decode()
    assert list(second.iterdir()) == []

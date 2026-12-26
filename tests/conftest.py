"""One root for this test run under the OS temp dir, named by the process id.

pytest's tmp_path folders sit under it unless the caller gave --basetemp, and TMPDIR points there,
so whatever a worker the tests spawn makes with the OS temp dir lands there too. The root is made in
pytest_configure and released with the config, which every end of the run reaches, a
KeyboardInterrupt and pytest --help included. A reaper process removes it should this one die
without releasing it, and the next run removes a root a killed run left, by its dead pid, so no test
relies on the OS temp cleaner.
"""

import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import FrameType, ModuleType

import pytest

from thirdviewbench.workers import ROOT

HELPERS = Path(__file__).resolve().parent / "helpers"


def loaded(name: str, path: Path) -> ModuleType:
    """The module at `path` under `name`, by the path alone, so the import holds under every import mode, importlib's included, which leaves sys.path as it is."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"no module at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


# What the reaper shares with this file: the pid rule, the liveness probe and the removal that reaches a folder no one may read.
common = loaded("scratch_common", HELPERS / "scratch_common.py")
alive = common.alive
pid_of = common.pid_of
remove_tree = common.remove_tree

# A root's name: this prefix and the pid of the run that owns it.
PREFIX = "thirdviewbench-pytest-"

# The script that removes the root once this process is gone, for an end no hook here sees: a kill.
REAPER = HELPERS / "scratch_reaper.py"

# What signal.getsignal answers, put back when the root is released.
type Handler = Callable[[int, FrameType | None], object] | int | signal.Handlers | None


def root_pid(entry: Path) -> int | None:
    """The pid a root's name carries, or None for any other entry of the temp dir: a link or a file under the prefix, or a suffix no pid can be."""

    rest = entry.name.removeprefix(PREFIX)
    if rest == entry.name:
        return None
    try:
        if entry.is_symlink() or not entry.is_dir():
            return None
    except OSError:
        # Gone since the listing, another run's root removed between the two reads: no root to sweep.
        return None

    return pid_of(rest)


def sweep_stale(temp: Path) -> None:
    """Remove the roots of runs whose process is gone, a killed run's among them, and a root of this pid, a dead run's since no live sibling has it. A live run's is left alone."""

    for entry in temp.iterdir():
        pid = root_pid(entry)
        if pid is None or (pid != os.getpid() and alive(pid)):
            continue
        remove_tree(entry)


def interrupted(_signum: int, _frame: FrameType | None) -> None:
    """Raise the interrupt pytest finishes the session on, so SIGTERM releases the root as Ctrl-C does."""

    raise KeyboardInterrupt


def put_back(name: str, value: str | None) -> None:
    """The environment variable `name` as it was: `value`, or absent."""

    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def tempfile_back(tempdir: str | None) -> None:
    """The dir tempfile answers, put back as it was before the run looked: unset when the value found was the environment's answer or nothing, the caller's own value otherwise. The one restore both the release and the refusal make."""

    tempfile.tempdir = tempdir


def released(
    root: Path,
    reaper: subprocess.Popen[bytes],
    tmpdir: str | None,
    tempdir: str | None,
    cache: str | None,
    handler: Handler,
) -> None:
    """Stop the run's reaper, which is for an abrupt end alone, remove the root, and put back what making it changed, TMPDIR, tempfile's dir, TIKTOKEN_CACHE_DIR and the SIGTERM handler, so a second run in this process starts clean."""

    # SIGKILL, since a caller that ignores SIGTERM hands that down to the reaper, and a terminate would be waited on forever.
    reaper.kill()
    reaper.wait()
    remove_tree(root)
    put_back("TMPDIR", tmpdir)
    tempfile_back(tempdir)
    put_back("TIKTOKEN_CACHE_DIR", cache)
    signal.signal(signal.SIGTERM, handler)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Make the run's root before the tmp_path plugin reads the basetemp option, and register its release with the config."""

    # tempfile's dir as found. pytest's capture fills the cache from the environment before any conftest loads, so a value equal to the environment's own answer is that cache, put back as unset, and any other value is the caller's own, put back as it was.
    found = tempfile.tempdir
    tempfile.tempdir = None
    temp = Path(tempfile.gettempdir())
    tempdir = None if found in (None, str(temp)) else found
    root = temp / f"{PREFIX}{os.getpid()}"
    # pytest clears a --basetemp the caller gave at its first tmp_path, so a root under it would go with it, and a basetemp under the root would go with the root: neither nesting is taken.
    given = config.option.basetemp
    if given is not None:
        base = Path(given).resolve()
        if root.resolve().is_relative_to(base) or base.is_relative_to(root.resolve()):
            # Refused before anything of the run's is made: tempfile's dir goes back as the release would put it.
            tempfile_back(tempdir)
            raise pytest.UsageError(
                f"--basetemp {given} and the run's scratch root {root} would nest, and pytest clears a given basetemp at its first use: give --basetemp outside the temp dir, or TMPDIR outside --basetemp"
            )
    sweep_stale(temp)
    root.mkdir()
    reaper = subprocess.Popen(
        [sys.executable, str(REAPER), str(os.getpid()), str(root)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "TMPDIR": str(temp)},
        start_new_session=True,
    )
    config.add_cleanup(
        partial(
            released,
            root,
            reaper,
            os.environ.get("TMPDIR"),
            tempdir,
            os.environ.get("TIKTOKEN_CACHE_DIR"),
            signal.getsignal(signal.SIGTERM),
        )
    )
    # A --basetemp the caller gave is theirs: tmp_path goes there, and the workers' TMPDIR stays here.
    if config.option.basetemp is None:
        config.option.basetemp = str(root / "tmp")
    os.environ["TMPDIR"] = str(root)
    tempfile.tempdir = str(root)
    # tiktoken keeps its encodings under the temp dir's data-gym-cache unless TIKTOKEN_CACHE_DIR or, after it, DATA_GYM_CACHE_DIR says where, so with neither given the cache stays where it was rather than going cold with the root.
    if (
        "TIKTOKEN_CACHE_DIR" not in os.environ
        and "DATA_GYM_CACHE_DIR" not in os.environ
    ):
        os.environ["TIKTOKEN_CACHE_DIR"] = str(temp / "data-gym-cache")
    # SIGTERM's default action ends the process with no release, so it becomes the interrupt pytest already finishes on.
    signal.signal(signal.SIGTERM, interrupted)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A git checkout under tmp_path holding this repository's ignore rules and nothing else, so a check that asks git is asked about folders made and unmade at will, never the real ones."""

    folder = tmp_path / "checkout"
    folder.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    shutil.copy(ROOT / ".gitignore", folder / ".gitignore")

    return folder

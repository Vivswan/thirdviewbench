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
from collections.abc import Callable, Iterator, Mapping
from functools import partial
from pathlib import Path
from types import FrameType, ModuleType

import pytest
from helpers.survey_companion import StandIn, loopback_hosts
from hypothesis import settings
from hypothesis.configuration import set_hypothesis_home_dir

from thirdviewbench.arguments import NEEDLE_FILE, SCRATCH_VARIABLE, STORE_VARIABLE
from thirdviewbench.data.survey.sources import companion as companions
from thirdviewbench.data.survey.sources.companion import Listings
from thirdviewbench.workers import ENDING, LIVE_LOCK, ROOT

HELPERS = Path(__file__).resolve().parent / "helpers"

# The property tests' one profile: no example database; the examples a function of the test alone, so a run reproduces on every machine; no deadline, which a loaded CI runner trips on a slow example.
# Hypothesis still caches the constants it mines from the code under its home directory, which pytest_configure puts under the run's root, so nothing of it outlives the run.
settings.register_profile("house", database=None, derandomize=True, deadline=None)
settings.load_profile("house")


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

# The endpoint the tests' command lines name, loaded the same way: its key variable is set for every test below.
endpoint = loaded("endpoint", HELPERS / "endpoint.py")

# The code the tests' runs name, loaded the same way: the reader every command line reads it through is patched to it below.
planted_code = loaded("planted_code", HELPERS / "code.py")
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
    scratch: str | None,
    store: str | None,
    handlers: Mapping[signal.Signals, Handler],
) -> None:
    """Stop the run's reaper, remove the root, and put back what making it changed, so a second run starts clean.

    The reaper is for an abrupt end alone. Put back are TMPDIR, tempfile's dir,
    TIKTOKEN_CACHE_DIR, the scratch and store variables, and the handler of each signal in
    `handlers`, SIGTERM and SIGINT.
    """

    # SIGKILL, since a caller that ignores SIGTERM hands that down to the reaper, and a terminate would be waited on forever.
    reaper.kill()
    reaper.wait()
    remove_tree(root)
    put_back("TMPDIR", tmpdir)
    tempfile_back(tempdir)
    put_back("TIKTOKEN_CACHE_DIR", cache)
    put_back(SCRATCH_VARIABLE, scratch)
    put_back(STORE_VARIABLE, store)
    for signum, handler in handlers.items():
        signal.signal(signum, handler)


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
    set_hypothesis_home_dir(root / "hypothesis")
    reaper = subprocess.Popen(
        [sys.executable, str(REAPER), str(os.getpid()), str(root)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "TMPDIR": str(temp)},
        start_new_session=True,
    )
    # A scratch store the shell exports is for real runs: a test's renders go where the test says, never there.
    scratch = os.environ.pop(SCRATCH_VARIABLE, None)
    # The store too, and since a run that names none falls back to the checkout's own under work/, the run's root stands in for a test that names none.
    store = os.environ.pop(STORE_VARIABLE, None)
    config.add_cleanup(
        partial(
            released,
            root,
            reaper,
            os.environ.get("TMPDIR"),
            tempdir,
            os.environ.get("TIKTOKEN_CACHE_DIR"),
            scratch,
            store,
            {
                signum: signal.getsignal(signum)
                for signum in (signal.SIGTERM, signal.SIGINT)
            },
        )
    )
    os.environ[STORE_VARIABLE] = str(root / "store")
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
    # A run a shell backgrounded starts with SIGINT ignored, which Python keeps and every child inherits, so a signal a test sends itself or a child would land on nothing: pytest's own handler goes in, and each child's exec then gives it the default.
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A git checkout under tmp_path holding this repository's ignore rules and nothing else, so a check that asks git is asked about folders made and unmade at will, never the real ones."""

    folder = tmp_path / "checkout"
    folder.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    shutil.copy(ROOT / ".gitignore", folder / ".gitignore")

    return folder


@pytest.fixture(scope="session")
def score_runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The scoring's composed set, three run folders under the run's root, made once a session: tests/helpers/score.py writes them from its outcome letters, and tests/data/score/score.yaml pins what the score command makes of them."""

    # The composer imports the runner, which a run of other tests need not load.
    from helpers.score import compose

    root = tmp_path_factory.mktemp("score-runs")
    compose(root)

    return root


@pytest.fixture(autouse=True, scope="session")
def code_read() -> Iterator[None]:
    """The code every command line reads, the tests' planted tree id in place of the clone's, for the whole session.

    The reader is patched at the one name the leaves read it through, never through the
    environment, so an uncommitted edit under the tree refuses no test and no override reaches a
    real run. The reader's own tests import it by name before this runs and so read the real one.
    Session-wide, since an audit run while a session-scoped value is made, before any
    function-scoped patch, reads the code again before its counts.
    """

    patched = pytest.MonkeyPatch()
    patched.setattr("thirdviewbench.code.code_of", lambda: planted_code.CODE)
    yield
    patched.undo()


@pytest.fixture(autouse=True)
def key_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    """The variables --api-key-env names on the tests' command lines, one per group, each set with an example value, so the parser's presence check passes; the stand-ins read no key."""

    monkeypatch.setenv(endpoint.KEY_VARIABLE, endpoint.TOKEN)
    monkeypatch.setenv(endpoint.OTHER_KEY_VARIABLE, endpoint.OTHER_TOKEN)


@pytest.fixture(autouse=True)
def no_needle_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """The needle file's pointer unset for every test: the draft's parser reads the machine's own needle file by it, and no test reads a file the suite did not write."""

    monkeypatch.delenv(NEEDLE_FILE, raising=False)


@pytest.fixture(autouse=True)
def no_ending_left() -> Iterator[None]:
    """The worker registry's end at once over once the test is, read after every test, so the test that left it set is the one named.

    A command's stop arm run in this process leaves ENDING set, and every sessions worker a later
    test of the same xdist worker starts is then terminated at its start, exit -15, a red in
    whichever module the durations split puts behind it. The flag is cleared after the read, so
    the tests behind a culprit run as written and a second culprit is named too.
    """

    yield

    with LIVE_LOCK:
        left = ENDING.is_set()
        ENDING.clear()
    assert not left, (
        "the test left the worker registry ending: a command's stop arm ran in this process; a stop pin runs the command in a child"
    )


@pytest.fixture
def fresh_listings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The process's listings empty, as a worker starts, so no test reads another's."""

    monkeypatch.setattr(companions, "LISTINGS", Listings())


@pytest.fixture
def stand_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[type[StandIn]]:
    """The stand-in on the loopback under loopback_hosts for the test."""

    with loopback_hosts(monkeypatch, tmp_path) as hosts:
        yield hosts

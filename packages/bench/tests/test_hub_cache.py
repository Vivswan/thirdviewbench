"""The survey's cache of whole hub files, against a stand-in hub on the loopback: its tree API and the range reads of two commits of hand-written parquet files, its revision API standing unasked by a pinned run, no network."""

import errno
import fcntl
import hashlib
import json
import os
import runpy
import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import httpx2
import huggingface_hub.constants
import pytest
from helpers.survey import (
    HUB_COMMIT,
    HUB_LOCATION,
    HUB_REPOSITORY,
    PINNED,
    SHELL_PREFIXES,
    SHELL_SUFFIX,
    START_SECONDS,
    bare_hub_shell,
)

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.funnel import Funnel
from thirdviewbench.contracts.survey.hub import HubCommit, HubCopy
from thirdviewbench.data.audit.call.retry import Retry
from thirdviewbench.data.survey import cli
from thirdviewbench.data.survey.run import Options, survey, works_of
from thirdviewbench.data.survey.sources.formats import hub as hub_module
from thirdviewbench.data.survey.sources.formats.hub import HubCost
from thirdviewbench.data.survey.worker.pool import worker_pool
from thirdviewbench.data.survey.worker.worker import read_group
from thirdviewbench.testing import options_of, rows_of, summaries_in, write_rows
from thirdviewbench.workers import PACKAGE

# The source whose hand-written rows the stand-in hub serves, as one parquet file per commit.
SOURCE = "example-issues"

# The stand-in's two commits: A, the one the shared location pins, holds the rows in their written order, B the same rows reversed, where a renewed pin would point.
# Each commit holds the rows as one file, and again split in two, so a source of two files can be planned.
COMMIT_A = HUB_COMMIT
COMMIT_B = "fedcba9876543210fedcba9876543210fedcba98"
WHOLE = "rows.parquet"
PARTS = ("part-1.parquet", "part-2.parquet")

# The file's git oid in the stand-in's listing, and the content's oid under LFS when the listing carries an LFS block.
BLOB_OID = "89abcdef0123456789abcdef0123456789abcdef"
CONTENT_OID = "fedcba9876543210" * 4

# The stand-in's control path: a GET lets a held range answer go.
RELEASE = "/release"

# A path a planted OS error names in its own strerror, as a library may fill it: the shape no line may carry.
PLANTED_PATH = "/planted-strerror/rows.hub_module.part"

# A retry policy for the stand-in hub: two retries, and a base and cap of zero, so a resume after a cut body waits for nothing.
NO_WAIT = Retry(retries=2, backoff=0.0, cap=0.0)

# How long the waiter of the two-process pin polls for the lock to be held before giving up.
POLL_SECONDS = 0.01

# The loopback-only guard: a socket connect to anything but the loopback raises, in this process when run here and in every spawned worker as the sitecustomize PYTHONPATH names, so a pin under it proves no request can leave the machine.
LOOPBACK_GUARD = """\
import socket

REAL_CONNECT = socket.socket.connect


class LoopbackOnlyError(ConnectionRefusedError):
    pass


def loopback_only(sock, address):
    if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "localhost", "::1"):
        raise LoopbackOnlyError(f"a connect left the loopback for {address[0]}")
    return REAL_CONNECT(sock, address)


socket.socket.connect = loopback_only
"""

# What the guard's own control reads in a process where the guard is in force: the connect in place is the guard's, and a connect elsewhere raises the guard's own error, never the operating system's.
GUARDED = ("loopback_only", "LoopbackOnlyError")

# An address of the documentation range, which no guard-free connect would reach either: what the guard's own control connects to.
ELSEWHERE = ("192.0.2.1", 9)

# The outputs a run writes whose bytes a cache must not change.
UNCHANGED = ("summaries.jsonl", "lengths.json", "reach.json", "hand-check.jsonl")

# The funnel's fields a cache changes, cut before two funnels are compared, beside the one no run pins.
BYTE_FIELDS = ("wall_seconds", "bytes_read", "bytes_cached")


class HubServer(BaseHTTPRequestHandler):
    """A stand-in hub on the loopback, the bytes served and the paths asked kept for the assertions.

    The revision API resolves main to the commit `main` names and a commit to itself, so a run that
    asked it would show in the asked list, the tree API lists a commit's files with their oids, and
    a resolve URL answers a range request with part of that commit's file, held until RELEASE is
    asked while `held` is on, or cut short after `break_after` bytes once, moving main to COMMIT_B
    as it does.
    """

    commits: ClassVar[dict[str, dict[str, bytes]]] = {}
    main: ClassVar[str] = COMMIT_A
    served: ClassVar[list[int]] = []
    asked: ClassVar[list[str]] = []
    lfs: ClassVar[bool] = True
    held: ClassVar[bool] = False
    release: ClassVar[threading.Event] = threading.Event()
    break_after: ClassVar[int | None] = None
    endpoint: ClassVar[str] = ""

    def do_GET(self) -> None:
        """The release, the revision, the listing, or the range asked for, and a 404 naming any other path, so a request the reader should not make shows in the asked list and never as a traceback."""

        type(self).asked.append(self.path)
        if self.path == RELEASE:
            type(self).release.set()
            self.send_response(204)
            self.end_headers()
        elif "/api/" in self.path and "/revision/" in self.path:
            self.answer_json({"sha": self.commit_of(self.path.split("/revision/")[1])})
        elif "/api/" in self.path and "/tree/" in self.path:
            revision = self.path.split("/tree/")[1].split("?")[0].split("/")[0]
            commit = self.commit_of(revision)
            self.answer_json(
                [
                    self.entry(commit, name)
                    for name in sorted(type(self).commits[commit])
                ]
            )
        elif "/resolve/" in self.path:
            self.answer_range()
        else:
            self.send_error(404, f"the stand-in hub has no answer for {self.path}")

    def commit_of(self, revision: str) -> str:
        """The commit a revision names: main's current one, or the commit itself."""

        if revision == "main":
            return type(self).main

        return revision

    def entry(self, commit: str, name: str) -> dict[str, object]:
        """The file's entry as the tree API lists it at the commit, its LFS block included while the stand-in says so."""

        size = len(type(self).commits[commit][name])
        entry: dict[str, object] = {
            "type": "file",
            "oid": BLOB_OID,
            "size": size,
            "path": name,
        }
        if type(self).lfs:
            entry["lfs"] = {"oid": CONTENT_OID, "size": size, "pointerSize": 131}

        return entry

    def answer_json(self, record: object) -> None:
        """One JSON answer, whole."""

        body = json.dumps(record).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def answer_range(self) -> None:
        """The range asked for of the commit the resolve URL names, as the hub answers it: after the release when held, cut short once when told to."""

        revision, _, name = self.path.split("/resolve/")[1].partition("/")
        data = type(self).commits[self.commit_of(revision)][name]
        header = self.headers.get("Range", "")
        start, end = (int(part) for part in header.removeprefix("bytes=").split("-"))
        piece = data[start : end + 1]
        if type(self).held:
            type(self).release.wait(START_SECONDS)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(len(piece)))
        self.end_headers()

        cut = type(self).break_after
        if cut is not None:
            type(self).break_after = None
            type(self).main = COMMIT_B
            piece = piece[:cut]
            self.close_connection = True

        # Counted before the write: the client may have the bytes, and the test its assertion, before this
        # thread runs again.
        type(self).served.append(len(piece))
        self.wfile.write(piece)

    def log_message(self, format: str, *args: object) -> None:
        """Nothing on stderr."""

        del format, args


class ProxyRecorder(BaseHTTPRequestHandler):
    """A stand-in proxy on the loopback: every request handed to it is kept and refused with 403, so a run whose client honoured the shell's proxy variables shows here."""

    asked: ClassVar[list[str]] = []

    def do_GET(self) -> None:
        """Refuse, the request kept."""

        type(self).asked.append(self.path)
        self.send_error(403, "the stand-in proxy answers nothing")

    def log_message(self, format: str, *args: object) -> None:
        """Nothing on stderr."""

        del format, args


class StandInFunnel:
    """The funnel run_survey prints, as much of it as it reads."""

    def model_dump_json(self, **_: object) -> str:
        return "{}"


@dataclass(frozen=True)
class Found:
    """What a run finds in the copy's folder, each from the file's bytes or the listing's record, and the range answers it then fetches: the whole file, the rest, or none."""

    copy: Callable[[bytes], bytes] | None
    part: Callable[[bytes], bytes] | None
    sidecar: Callable[[HubCopy], str] | None
    fetched: Callable[[int], list[int]]


def files_of(folder: Path, rows: list[dict[str, object]]) -> dict[str, bytes]:
    """One commit's files by name: the rows whole under WHOLE, and split in two halves under PARTS, each written under the folder in the survey tests' parquet shape."""

    half = len(rows) // 2
    folder.mkdir()
    halves = (rows[:half], rows[half:])
    files = {WHOLE: write_rows(folder / WHOLE, rows).read_bytes()}
    for name, part in zip(PARTS, halves, strict=True):
        files[name] = write_rows(folder / name, part).read_bytes()

    return files


def file_of(hub: type[HubServer], commit: str = COMMIT_A, name: str = WHOLE) -> bytes:
    """One file's bytes at a commit of the stand-in."""

    return hub.commits[commit][name]


def forget() -> None:
    """Forget what this process keeps of the hub: the client and the listings, which the next stand-in answers anew."""

    hub_module.CLIENTS.clear()
    hub_module.FOLDERS.clear()


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[type[HubServer]]:
    """The stand-in hub serving SOURCE's rows at COMMIT_A and the same rows reversed at COMMIT_B, main at A, and no cache root set once the test ends.

    The hub endpoint is pointed at it for this process by its constants and for the workers it
    spawns by HF_ENDPOINT, under bare_hub_shell, so a request the hub library would make on its own
    reaches the stand-in and shows, whatever this shell sets.
    """

    HubServer.commits = {
        COMMIT_A: files_of(tmp_path / "a", rows_of(PINNED, SOURCE)),
        COMMIT_B: files_of(tmp_path / "b", list(reversed(rows_of(PINNED, SOURCE)))),
    }
    HubServer.main = COMMIT_A
    HubServer.served = []
    HubServer.asked = []
    HubServer.lfs = True
    HubServer.held = False
    HubServer.release = threading.Event()
    HubServer.break_after = None
    server = ThreadingHTTPServer(("127.0.0.1", 0), HubServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    HubServer.endpoint = f"http://127.0.0.1:{server.server_port}"
    bare_hub_shell(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_ENDPOINT", HubServer.endpoint)
    monkeypatch.setattr(huggingface_hub.constants, "ENDPOINT", HubServer.endpoint)
    monkeypatch.setattr(
        huggingface_hub.constants,
        "HUGGINGFACE_CO_URL_TEMPLATE",
        HubServer.endpoint + "/{repo_id}/resolve/{revision}/{filename}",
    )
    forget()
    try:
        yield HubServer
    finally:
        HubServer.release.set()
        server.shutdown()
        server.server_close()
        thread.join(START_SECONDS)
        forget()
        hub_module.configure_hub(Retry())


@pytest.fixture
def inherited_shell(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[ProxyRecorder]]:
    """A shell as a developer's may be, set before the hub stand-in strips it: a proxy for every request in upper, lower and mixed case and no exemption, a hub variable the library does not know yet, and a proxy variable of another tool in mixed case."""

    ProxyRecorder.asked = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), ProxyRecorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    proxy = f"http://127.0.0.1:{server.server_port}"
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "Http_Proxy",
    ):
        monkeypatch.setenv(name, proxy)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_EXAMPLE_FUTURE", "1")
    monkeypatch.setenv("Example_Tool_Proxy", "1")
    try:
        yield ProxyRecorder
    finally:
        server.shutdown()
        server.server_close()
        thread.join(START_SECONDS)


@pytest.fixture
def loopback_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """LOOPBACK_GUARD in force for this process and every worker it spawns: written as a sitecustomize the workers import from PYTHONPATH, and run here, with the real connect put back after the test."""

    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(LOOPBACK_GUARD, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(guard))
    # The undo of this no-op puts the real connect back once the guard below has replaced it.
    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)
    runpy.run_path(str(guard / "sitecustomize.py"))


def refused_elsewhere() -> tuple[str, str]:
    """A worker's job under the guard: the name of the connect in place, and the name of the error a connect to ELSEWHERE raises.

    A guard that never loaded and an operating system's own refusal both read apart from GUARDED,
    and nothing is connected to where the guard is absent.
    """

    in_place = socket.socket.connect.__name__
    if in_place != GUARDED[0]:
        return in_place, "not attempted"

    try:
        with socket.create_connection(ELSEWHERE, timeout=1):
            return in_place, "connected"
    except OSError as error:
        return in_place, type(error).__name__


def shell_names() -> list[str]:
    """The names in this process's environment the hub library or a proxy-honouring client would read, sorted: a worker's job too, so the shell it inherited is seen from inside."""

    return sorted(
        name
        for name in os.environ
        if name.startswith(SHELL_PREFIXES) or name.lower().endswith(SHELL_SUFFIX)
    )


def hub_options(folder: Path, cache: Path | None) -> Options:
    """The survey tests' options for SOURCE, its file the stand-in hub's location, with the cache root given."""

    options = options_of(PINNED, SOURCE, folder, cache=cache)

    return replace(
        options, source=replace(options.source, entries=(FileEntry(path=HUB_LOCATION),))
    )


def copy_under(root: Path, commit: str = COMMIT_A) -> Path:
    """Where the file's copy at the commit sits under the root: by kind, repository and commit."""

    return (
        root
        / "hub"
        / "datasets"
        / "example-org"
        / "example-set"
        / commit
        / "rows.parquet"
    )


def beside(copy: Path, suffix: str) -> Path:
    """The file beside the copy under its name and the suffix: the sidecar, the part or the lock."""

    return copy.with_name(copy.name + suffix)


def resolves_asked(asked: list[str]) -> list[str]:
    """The resolve URLs among the paths asked: the range requests, the API calls aside."""

    return [path for path in asked if "/resolve/" in path]


def at_commit(commit: str, name: str = WHOLE) -> str:
    """The stand-in's file named at the commit, as a source names one."""

    return f"{HUB_REPOSITORY}@{commit}/{name}"


def revisions_asked(asked: list[str]) -> list[str]:
    """The revision API's URLs among the paths asked: what a pinned run never asks."""

    return [path for path in asked if "/revision/" in path]


def ids_of(path: Path) -> list[str]:
    """The source ids of a run's summaries, in the order written."""

    return [summary.source_id for summary in summaries_in(path)]


def ids_in(rows: list[dict[str, object]]) -> list[str]:
    """The rows' source ids in their order."""

    return [str(row["trajectory_id"]) for row in rows]


def surveyed(
    hub: type[HubServer], folder: Path, cache: Path | None
) -> tuple[Funnel, dict[str, str], list[int], list[str]]:
    """One run over the stand-in hub: its funnel, its outputs by name, the range answers served and the paths asked, both counted from a clean slate."""

    hub.served = []
    hub.asked = []
    funnel = survey(hub_options(folder, cache))
    out = folder / "out"
    outputs = {name: (out / name).read_text(encoding="utf-8") for name in UNCHANGED}

    return funnel, outputs, list(hub.served), list(hub.asked)


def comparable(funnel: Funnel) -> dict[str, object]:
    """The funnel without the fields a cache or the clock changes."""

    return {
        name: value
        for name, value in funnel.model_dump().items()
        if name not in BYTE_FIELDS
    }


def test_a_cache_changes_where_the_bytes_come_from_and_nothing_else(
    hub: type[HubServer], tmp_path: Path
) -> None:
    """The four outputs are byte-identical across a streamed run, a first run with the cache and a rerun, the funnels differ in the two byte counts alone, and all three name the pinned commit with no revision request made.

    The two byte counts add up from the planner's own reads and the workers'.
    Without a cache the run streams by range, a size probe at each open, no listing and no other
    request at all, the hub library's agent registry lookup included, and keeps nothing, as before.
    With one, the first run lists the folder at the pinned commit and fetches the whole file once
    under it, the listing's LFS oid and size in the sidecar, and the rerun fetches no file contents
    at all.
    """

    root = tmp_path / "cache"
    size = len(file_of(hub))

    streamed, outputs, served, asked = surveyed(hub, tmp_path / "streamed", None)

    assert not root.exists()
    assert streamed.bytes_read == sum(served) > 0
    assert streamed.bytes_cached == 0
    assert served[0] == 1 and len(served) > 1
    assert [path for path in asked if "/resolve/" not in path] == []
    assert streamed.revision == HubCommit(commit=COMMIT_A)

    filled, filled_outputs, served, asked = surveyed(hub, tmp_path / "filled", root)

    copy = copy_under(root)
    assert served == [size]
    assert (len(resolves_asked(asked)), revisions_asked(asked)) == (1, [])
    assert (filled.bytes_read, filled.bytes_cached > 0) == (size, True)
    assert copy.read_bytes() == file_of(hub)
    assert HubCopy.model_validate_json(
        beside(copy, ".hub.json").read_bytes()
    ) == HubCopy(oid=CONTENT_OID, size=size)
    assert sorted(path.name for path in copy.parent.iterdir()) == [
        "rows.parquet",
        "rows.parquet.hub.json",
        "rows.parquet.lock",
    ]
    assert list(copy.parent.parent.iterdir()) == [copy.parent]

    rerun, rerun_outputs, served, asked = surveyed(hub, tmp_path / "rerun", root)

    assert (served, resolves_asked(asked), revisions_asked(asked)) == ([], [], [])
    assert (rerun.bytes_read, rerun.bytes_cached) == (0, filled.bytes_cached)
    assert outputs == filled_outputs == rerun_outputs
    assert comparable(streamed) == comparable(filled) == comparable(rerun)

    hub_module.configure_hub(Retry(), cache=root)
    before = hub_module.hub_cost()
    works, _ = works_of(hub_options(tmp_path / "plan", root), ())
    planner = hub_module.hub_cost() - before
    workers = sum((read_group(work).cost for work in works), HubCost())

    assert planner.cached > 0
    assert rerun.bytes_cached == planner.cached + workers.cached


@pytest.mark.usefixtures("loopback_only")
def test_an_inherited_proxy_and_unknown_hub_variables_never_reach_the_run(
    inherited_shell: type[ProxyRecorder], hub: type[HubServer], tmp_path: Path
) -> None:
    """A streamed run under a shell with a proxy for everything, a hub variable the library does not know yet and a stray proxy variable asks the stand-in alone.

    The proxy sees no request, and neither the parent nor a spawned worker carries any of the three,
    only what the stand-in set. The run goes under the loopback-only guard, whose own control shows
    the guard in place and refusing a connect elsewhere with its own error, in the parent and in a
    worker, so no request left the machine.
    """

    streamed, _, served, asked = surveyed(hub, tmp_path / "streamed", None)

    with worker_pool(1) as pool:
        in_a_worker = pool.submit(shell_names).result(timeout=START_SECONDS)
        worker_refusal = pool.submit(refused_elsewhere).result(timeout=START_SECONDS)

    kept = ["HF_ENDPOINT", "HF_HOME", "NO_PROXY", "no_proxy"]
    assert (refused_elsewhere(), worker_refusal) == (GUARDED, GUARDED)
    assert inherited_shell.asked == []
    assert [path for path in asked if "/resolve/" not in path] == []
    assert streamed.bytes_read == sum(served) > 0
    assert (shell_names(), in_a_worker) == (kept, kept)


def found_states() -> dict[str, Found]:
    """Each state a copy's folder can be found in, by name, with what a run then fetches: nothing for a trusted copy, the rest for a part under the listing, and the whole file for anything else."""

    def recorded(expected: HubCopy) -> str:
        return expected.model_dump_json()

    def malformed(expected: HubCopy) -> str:
        del expected
        return "{"

    def empty(expected: HubCopy) -> str:
        del expected
        return "{}"

    def truncated(expected: HubCopy) -> str:
        return expected.model_dump_json()[:-5]

    def none(size: int) -> list[int]:
        del size
        return []

    def whole(size: int) -> list[int]:
        return [size]

    return {
        "a trusted copy": Found(lambda data: data, None, recorded, none),
        "a copy under another oid": Found(
            lambda data: data,
            None,
            lambda expected: recorded(expected.model_copy(update={"oid": "another"})),
            whole,
        ),
        "a copy shorter than listed": Found(
            lambda data: data[:-7], None, recorded, whole
        ),
        "a copy with a malformed sidecar": Found(
            lambda data: data, None, malformed, whole
        ),
        "a copy with an empty-object sidecar": Found(
            lambda data: data, None, empty, whole
        ),
        "a copy with a truncated sidecar": Found(
            lambda data: data, None, truncated, whole
        ),
        "a copy without a sidecar": Found(lambda data: data, None, None, whole),
        "a part under the listing": Found(
            None, lambda data: data[:100], recorded, lambda size: [size - 100]
        ),
        "a part under another size": Found(
            None,
            lambda data: data[:100],
            lambda expected: recorded(
                expected.model_copy(update={"size": expected.size + 1})
            ),
            whole,
        ),
        "a part longer than listed": Found(
            None, lambda data: data + b"x", recorded, whole
        ),
        "nothing": Found(None, None, None, whole),
    }


@pytest.mark.parametrize("state", list(found_states()))
def test_a_copy_is_trusted_by_its_sidecar_and_a_part_resumed_under_it(
    state: str, hub: type[HubServer], tmp_path: Path
) -> None:
    """A copy is served without a fetch only under a sidecar matching the listing and at the listed size, and a part goes on from its end only under such a sidecar and when no longer than the file.

    Every other state is fetched whole, the file read through the copy is the file in every case,
    and the git oid is recorded when the listing has no LFS block.
    """

    hub.lfs = False
    found = found_states()[state]
    data = file_of(hub)
    root = tmp_path / "cache"
    copy = copy_under(root)
    copy.parent.mkdir(parents=True)
    expected = HubCopy(oid=BLOB_OID, size=len(data))
    if found.copy is not None:
        copy.write_bytes(found.copy(data))
    if found.part is not None:
        beside(copy, ".part").write_bytes(found.part(data))
    if found.sidecar is not None:
        beside(copy, ".hub.json").write_text(found.sidecar(expected), encoding="utf-8")
    hub_module.configure_hub(Retry(), cache=root)
    before = hub_module.hub_cost()

    with hub_module.HubFile(HUB_LOCATION) as file:
        read = file.read()

    cost = hub_module.hub_cost() - before
    assert read == data
    assert hub.served == found.fetched(len(data))
    assert (cost.fetched, cost.cached) == (sum(hub.served), len(data))
    assert copy.read_bytes() == data
    assert (
        HubCopy.model_validate_json(beside(copy, ".hub.json").read_bytes()) == expected
    )
    assert not beside(copy, ".part").exists()


@pytest.mark.parametrize("mid_body", [False, True], ids=["between", "mid-body"])
def test_a_fill_fetches_the_commit_it_listed_however_the_ref_moves(
    mid_body: bool, hub: type[HubServer], tmp_path: Path
) -> None:
    """A copy keyed by commit A holds A's bytes though main points at B from before the fill, or from a body cut short to the retry that resumes it.

    Every range request names the pinned commit, so where main points changes nothing, and two
    commits of one repository are two copies, each read as itself.
    """

    root = tmp_path / "cache"
    a = file_of(hub)
    hub_module.configure_hub(NO_WAIT, cache=root)

    copy = hub_module.copy_of(root, HUB_LOCATION)
    if mid_body:
        hub.break_after = 100
    else:
        hub.main = COMMIT_B
    hub_module.filled(copy, HUB_LOCATION)

    resolves = resolves_asked(hub.asked)
    assert resolves and all(f"/resolve/{COMMIT_A}/" in path for path in resolves)
    assert hub.main == COMMIT_B
    assert copy.path == copy_under(root)
    assert copy.path.read_bytes() == a
    assert sum(hub.served) == len(a)

    with hub_module.HubFile(at_commit(COMMIT_A)) as file:
        read_a = file.read()
    with hub_module.HubFile(at_commit(COMMIT_B)) as file:
        read_b = file.read()

    assert (read_a, read_b) == (a, file_of(hub, COMMIT_B))
    assert copy_under(root, COMMIT_B).read_bytes() == file_of(hub, COMMIT_B)


def test_the_plan_pins_the_commit_so_a_worker_reads_what_the_planner_listed(
    hub: type[HubServer], tmp_path: Path
) -> None:
    """A worker handed a plan made at commit A reads A's rows in A's order though main moved to B before it started: the plan carries the file at the resolved commit, so the worker resolves nothing and opens A's copy."""

    root = tmp_path / "cache"
    options = hub_options(tmp_path, root)
    hub_module.configure_hub(options.retry, cache=root)

    works, _ = works_of(options, ())
    hub.main = COMMIT_B
    hub.asked = []
    dones = [read_group(work) for work in works]

    assert {work.ticket.path for work in works} == {at_commit(COMMIT_A)}
    read = [summary.source_id for done in dones for summary in done.summaries]
    assert read == ids_in(rows_of(PINNED, SOURCE))
    assert not any("/revision/" in path or "/resolve/" in path for path in hub.asked)


def test_two_surveys_in_one_process_at_two_pins_read_each_commit_and_remember_neither(
    hub: type[HubServer], tmp_path: Path
) -> None:
    """Two surveys in one process, the source pinned at A then at B as a renewed pin would be, read A then B with main left at A: each fills its own copy beside the other's, names its commit, and no commit or listing is remembered across surveys."""

    root = tmp_path / "cache"
    renewed = hub_options(tmp_path / "second", root)
    renewed = replace(
        renewed,
        source=replace(renewed.source, entries=(FileEntry(path=at_commit(COMMIT_B)),)),
    )

    first = survey(hub_options(tmp_path / "first", root))
    hub.served = []
    second = survey(renewed)

    assert ids_of(tmp_path / "first" / "out" / "summaries.jsonl") == ids_in(
        rows_of(PINNED, SOURCE)
    )
    assert ids_of(tmp_path / "second" / "out" / "summaries.jsonl") == ids_in(
        list(reversed(rows_of(PINNED, SOURCE)))
    )
    assert (first.revision, second.revision) == (
        HubCommit(commit=COMMIT_A),
        HubCommit(commit=COMMIT_B),
    )
    assert first.bytes_read == len(file_of(hub))
    assert second.bytes_read == sum(hub.served) == len(file_of(hub, COMMIT_B))
    assert copy_under(root, COMMIT_A).read_bytes() == file_of(hub)
    assert copy_under(root, COMMIT_B).read_bytes() == file_of(hub, COMMIT_B)
    assert revisions_asked(hub.asked) == []


def test_a_source_of_two_files_is_planned_at_its_pin_with_no_revision_request(
    hub: type[HubServer], tmp_path: Path
) -> None:
    """A source of two files pinned at A is planned with no revision request and both files at A, though main points at B throughout: the run reads every row of A in its order, names A, and no copy exists under B."""

    hub.main = COMMIT_B
    root = tmp_path / "cache"
    options = hub_options(tmp_path, root)
    options = replace(
        options,
        source=replace(
            options.source,
            entries=tuple(FileEntry(path=at_commit(COMMIT_A, name)) for name in PARTS),
        ),
    )

    funnel = survey(options)

    assert revisions_asked(hub.asked) == []
    assert funnel.revision == HubCommit(commit=COMMIT_A)
    assert funnel.runs_in == len(rows_of(PINNED, SOURCE))
    assert ids_of(tmp_path / "out" / "summaries.jsonl") == ids_in(
        rows_of(PINNED, SOURCE)
    )
    assert sorted(copy_under(root).parent.parent.iterdir()) == [copy_under(root).parent]
    assert sorted(
        path.name for path in copy_under(root).parent.glob("*.parquet")
    ) == list(PARTS)


def read_through_cache(root: Path, location: str) -> tuple[int, int, str]:
    """What a worker process reads of the location through the cache under the root: the bytes it fetched, the bytes the copy served, and the digest of what it read."""

    hub_module.configure_hub(Retry(), cache=root)
    with hub_module.HubFile(location) as file:
        data = file.read()

    cost = hub_module.hub_cost()

    return cost.fetched, cost.cached, hashlib.sha256(data).hexdigest()


def lock_is_held(lock: Path) -> bool:
    """Whether some process holds the copy's lock: a non-blocking take fails. No lock file yet is no holder yet."""

    if not lock.exists():
        return False

    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True

    return False


class ReleasingLock:
    """fcntl as the waiter's hub module sees it: the blocking take of the lock first lets the stand-in hub answer the process holding it, so the waiter blocks on the lock itself, every time, and finds the copy whole under it."""

    LOCK_EX = fcntl.LOCK_EX

    def __init__(self, release_url: str) -> None:
        self.release_url = release_url

    def flock(self, handle: object, operation: int) -> None:
        """Release the holder, then take the lock as fcntl does."""

        httpx2.get(self.release_url)
        fcntl.flock(handle, operation)


def read_once_the_lock_is_held(
    root: Path, location: str, release_url: str
) -> tuple[int, int, str]:
    """The waiter's job: wait until another process holds the copy's lock mid-fill, then read through the cache with a lock that releases that process just before blocking on it, so the read waits on the lock and finds the copy whole under it."""

    lock = beside(copy_under(root), ".lock")
    deadline = time.monotonic() + START_SECONDS
    while not lock_is_held(lock):
        if time.monotonic() > deadline:
            raise TimeoutError("no process took the lock")
        time.sleep(POLL_SECONDS)

    hub_module.fcntl = ReleasingLock(release_url)

    return read_through_cache(root, location)


def test_two_processes_wanting_one_file_make_one_fetch_and_both_read_it(
    hub: type[HubServer], tmp_path: Path
) -> None:
    """Two worker processes opening the same file over an empty cache make one range request between them: the first fetches the whole file, the second fetches nothing, and both read the file from the copy.

    The hub holds the first answer until the second process is about to block on the lock, so the
    second waits on the lock while the first fills, every time, and finds the copy whole under it.
    """

    hub.held = True
    root = tmp_path / "cache"
    release_url = hub.endpoint + RELEASE

    with worker_pool(2) as pool:
        first = pool.submit(read_through_cache, root, HUB_LOCATION)
        second = pool.submit(
            read_once_the_lock_is_held, root, HUB_LOCATION, release_url
        )
        results = [
            first.result(timeout=START_SECONDS),
            second.result(timeout=START_SECONDS),
        ]

    data = file_of(hub)
    digest = hashlib.sha256(data).hexdigest()
    assert results == [(len(data), len(data), digest), (0, len(data), digest)]
    assert hub.served == [len(data)]
    assert len(resolves_asked(hub.asked)) == 1


@pytest.mark.parametrize(
    "full_disk",
    [
        pytest.param(False, id="a-file-where-the-root-should-be"),
        pytest.param(
            True,
            id="a-full-disk",
            marks=pytest.mark.skipif(
                not Path("/dev/full").exists(), reason="writes to /dev/full"
            ),
        ),
    ],
)
def test_a_root_that_cannot_be_written_or_a_full_disk_is_refused_with_the_part_kept(
    full_disk: bool, hub: type[HubServer], tmp_path: Path
) -> None:
    """A root nothing can be made under is refused naming the path, and a disk that takes no more bytes is refused naming the location and the errno's words, never the part's path; the part stays beside its sidecar for the next run to go on from.

    The refusal is an OSError the command turns into its one line, never a traceback or a silent
    short copy.
    """

    root = tmp_path / "cache"
    copy = copy_under(root)
    if full_disk:
        copy.parent.mkdir(parents=True)
        beside(copy, ".hub.json").write_text(
            HubCopy(oid=CONTENT_OID, size=len(file_of(hub))).model_dump_json(),
            encoding="utf-8",
        )
        beside(copy, ".part").symlink_to("/dev/full")
        named = beside(copy, ".part")
    else:
        root.write_bytes(b"")
        named = root
    hub_module.configure_hub(Retry(), cache=root)

    with pytest.raises(OSError) as refused:
        hub_module.HubFile(HUB_LOCATION)

    assert not copy.exists()
    if full_disk:
        assert str(refused.value) == f"{HUB_LOCATION}: {os.strerror(errno.ENOSPC)}"
        assert str(named) not in str(refused.value)
        assert beside(copy, ".part").is_symlink()
        assert beside(copy, ".hub.json").is_file()
    else:
        assert str(named) in str(refused.value)


@pytest.mark.parametrize(
    ("kind", "raised", "words"),
    [
        (
            OSError,
            (errno.EACCES, f"planted at {PLANTED_PATH}"),
            os.strerror(errno.EACCES),
        ),
        (OSError, (f"planted at {PLANTED_PATH}",), "OSError"),
        (PermissionError, (f"planted at {PLANTED_PATH}",), "PermissionError"),
    ],
    ids=["an errno with a planted strerror", "no errno", "a subclass with no errno"],
)
def test_a_part_the_system_will_not_write_is_refused_by_the_location_and_the_errnos_words(
    kind: type[OSError],
    raised: tuple[object, ...],
    words: str,
    hub: type[HubServer],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write of the part the system refuses ends in one OSError naming the location and the system's words for the errno, the error's class alone when it has none.

    Never the error's own strerror, which a library may fill with a path, and never the part's
    path.
    """

    root = tmp_path / "cache"
    copy = copy_under(root)
    copy.parent.mkdir(parents=True)
    beside(copy, ".hub.json").write_text(
        HubCopy(oid=CONTENT_OID, size=len(file_of(hub))).model_dump_json(),
        encoding="utf-8",
    )
    part = beside(copy, ".part")
    part.write_bytes(b"")
    original = Path.open

    def refusing(self: Path, *rest: object, **named: object) -> object:
        if self.name == part.name and rest[:1] == ("ab",):
            raise kind(*raised)

        return original(self, *rest, **named)

    monkeypatch.setattr(Path, "open", refusing)
    hub_module.configure_hub(Retry(), cache=root)

    with pytest.raises(OSError) as refused:
        hub_module.HubFile(HUB_LOCATION)

    assert str(refused.value) == f"{HUB_LOCATION}: {words}"
    assert PLANTED_PATH not in str(refused.value)
    assert str(part) not in str(refused.value)


def stubbed(monkeypatch: pytest.MonkeyPatch) -> list[Path | None]:
    """The command's survey and refilter replaced by one recorder of the cache root each call was handed, so no test of the command's guards can reach the hub or write an output, whatever a guard does."""

    taken: list[Path | None] = []

    def stand_in(options: Options) -> StandInFunnel:
        taken.append(options.cache)
        return StandInFunnel()

    monkeypatch.setattr(cli, "survey", stand_in)
    monkeypatch.setattr(cli, "refilter", stand_in)

    return taken


@pytest.mark.parametrize(
    ("variable", "argv", "expected"),
    [
        (None, [], None),
        ("", [], None),
        ("from-variable", [], "from-variable"),
        ("from-variable", ["--cache", ""], None),
        (None, ["--cache", "from-flag"], "from-flag"),
        ("from-variable", ["--cache", "from-flag"], "from-flag"),
        ("tracked", ["--refilter"], None),
    ],
    ids=[
        "neither",
        "empty-variable",
        "variable",
        "empty-flag-over-variable",
        "flag",
        "flag-over-variable",
        "refilter-reads-no-root",
    ],
)
def test_the_flag_overrides_the_variable_and_an_empty_value_in_either_is_no_cache(
    variable: str | None,
    argv: list[str],
    expected: str | None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The cache root run_survey hands the survey is --cache when given, else THIRDVIEWBENCH_CACHE, an empty value in either spelling meaning no cache.

    So a set variable is overridden back to none from the command line, and --refilter reads no
    root at all, a tracked one included.
    The environment is read when the command runs, never at import, so a shell that exports the
    variable after the install is read too.
    """

    roots = {"from-variable": tmp_path / "variable", "from-flag": tmp_path / "flag"}
    roots["tracked"] = PACKAGE / "src"
    taken = stubbed(monkeypatch)
    if variable is None:
        monkeypatch.delenv(cli.CACHE_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(cli.CACHE_VARIABLE, str(roots.get(variable, variable)))
    argv = [str(roots.get(part, part)) for part in argv]
    out = ["--out", str(tmp_path / "out")]
    args = build_parser().parse_args(["survey", "deepswe-leaderboard", *out, *argv])

    args.run(args)

    assert taken == [None if expected is None else roots[expected]]
    assert capsys.readouterr().out.strip() == "{}"


@pytest.mark.parametrize("by_flag", [True, False], ids=["flag", "variable"])
def test_a_cache_where_git_would_track_is_refused_from_the_flag_and_the_variable_alike(
    by_flag: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A cache root inside the checkout where git would track it exits 2 naming the rule and the flag or variable that carried it, before any survey runs, since hub copies under a tracked folder would be staged with the next add.

    The survey is a stub and the output a temporary folder, so a guard that lets the root through
    fails here and reaches neither the hub nor the checkout's own outputs.
    """

    tracked = str(PACKAGE / "src")
    taken = stubbed(monkeypatch)
    monkeypatch.delenv(cli.CACHE_VARIABLE, raising=False)
    argv = ["survey", "deepswe-leaderboard", "--out", str(tmp_path / "out")]
    if by_flag:
        argv.extend(["--cache", tracked])
    else:
        monkeypatch.setenv(cli.CACHE_VARIABLE, tracked)
    args = build_parser().parse_args(argv)

    with pytest.raises(SystemExit) as refused:
        args.run(args)

    named = "--cache" if by_flag else cli.CACHE_VARIABLE
    err = capsys.readouterr().err
    assert refused.value.code == 2
    assert f"{named}:" in err and "would track" in err
    assert taken == []

"""thirdviewbench pack upload over hand-written stores and a loopback hub stand-in: the store mirrored in one commit at its own paths and read back, the dry run's plan, the refusals before any request, a hub refusal said by place and kind.

The flag's token is the bearer on every hub request and in no output, and a hub refusal is said by the
flag and the answer's kind, never by the server's words. The stand-in answers the hub library's
routes, preupload, the LFS batch, its storage and verification, commit, paths-info and the Xet write
token, on 127.0.0.1 and keeps every request with its headers, so the pins hold the library's own wire
form: no live call, no token but a planted one, every value hand-written. The shell is a bare one
with the library's telemetry on, HF_TOKEN and the saved login holding another planted token, and a
planted origin and hostname in reach, so a header the library would compose from the machine is seen
kept out. The Xet transfer itself talks to a content store no stand-in serves, so every pin but the
write token's runs with the library's Xet switch off, the classic LFS path.
"""

import base64
import getpass
import hashlib
import importlib
import json
import shutil
import socket
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar, NamedTuple
from urllib.parse import parse_qs

import httpx2
import huggingface_hub.constants
import huggingface_hub.utils._headers
import huggingface_hub.utils._http
import pytest
from helpers.pack_store import (
    NEEDLES,
    PHRASE,
    PUBLIC,
    RUN,
    a_store,
    a_store_named,
    needle_file,
    plan_lines,
    planned,
    run,
    with_continuation_text,
    with_session_text,
)
from helpers.survey import bare_hub_shell
from huggingface_hub import HfApi
from huggingface_hub.utils import build_hf_headers, close_session
from huggingface_hub.utils.sha import git_hash

from thirdviewbench.arguments import NO_VARIABLE_NAME
from thirdviewbench.contracts.pack import ARCHIVE_FILES, SCORE_FILE, UploadReport
from thirdviewbench.contracts.root import TIER_NAMES
from thirdviewbench.contracts.store import CONTINUATIONS_FILE, SESSIONS_FILE
from thirdviewbench.pack.upload import (
    NO_COMMIT_ID,
    NO_REPOSITORY_ID,
    PROGRAM,
    REPORT_FILE,
    WORK_FOLDER,
)
from thirdviewbench.readers.needles import needle_id

# Every tier the upload sends, the contract's list in its order.
TIERS = list(TIER_NAMES)

# The repository every upload names, and the commit the stand-in answers.
REPOSITORY = "example-org/example-set"
OID = "0123456789abcdef0123456789abcdef01234567"

# The variable the flag names and the token it holds; another planted token sits in HF_TOKEN and the library's saved login, which no request may carry.
TOKEN_VARIABLE = "EXAMPLE_HUB_TOKEN"
TOKEN = "example-planted-token"
OTHER_TOKEN = "example-environment-token"

# The words a refusing or warning stand-in puts in its headers and body, which no line may carry.
NEEDLE = "planted-server-words-7f3a"

# What the library's own user agent would name from the shell: an origin in its constant and a hostname in the environment.
ORIGIN = "planted-origin-host.example"
HOSTNAME = "planted-hostname.example"

# How the command's refusals and lines open.
UPLOAD = "pack upload: "

# The run's id as its work folder is named, and its archive's folder under the store.
RUN_ID = "example"
ARCHIVE = f"runs/{PUBLIC}/{RUN_ID}"

# The library's progress-bar module, by its module name: the package attribute of that name is the tqdm class once the library resolved its lazy export.
HUB_BARS = importlib.import_module("huggingface_hub.utils.tqdm")

# The LFS pointer a hub keeps for an LFS file, whose git blob id paths-info answers as the entry's oid.
POINTER = (
    "version https://git-lfs.github.com/spec/v1\noid sha256:{sha256}\nsize {size}\n"
)


class Seen(NamedTuple):
    """One request the stand-in took: the method, the path, the headers by lower-cased name, the body."""

    method: str
    path: str
    headers: dict[str, str]
    body: bytes


class Refusal(NamedTuple):
    """How the stand-in refuses a request: the status and the X-Error-Code header, None for none."""

    status: int
    code: str | None


class HubStandIn(BaseHTTPRequestHandler):
    """The hub's routes on the loopback, every request kept with its headers: preupload, commit, paths-info, the LFS batch with storage and verification routes here, and the Xet write token, refused.

    Preupload answers each file's mode, commit keeps the files it holds and paths-info reads them
    back. The script, per test: the upload mode per path, the paths the repository ignores, a warning header
    on the preupload answer, a status the first preupload answers with, a refusal of every API request,
    the LFS batch's error, a refusal of the Xet write token, a refusal of the storage's PUT or of the
    verification, the first request dropped after the library's session is closed, and a wrong digest
    paths-info answers for a path. The state: the bytes the storage holds by oid, and the files the
    commit holds by path.
    """

    seen: ClassVar[list[Seen]] = []
    endpoint: ClassVar[str] = ""
    lock: ClassVar[threading.Lock] = threading.Lock()
    modes: ClassVar[dict[str, str]] = {}
    ignored: ClassVar[frozenset[str]] = frozenset()
    warning: ClassVar[str | None] = None
    first_status: ClassVar[int | None] = None
    refusal: ClassVar[Refusal | None] = None
    batch_error: ClassVar[bool] = False
    xet_refusal: ClassVar[Refusal | None] = None
    storage_refusal: ClassVar[Refusal | None] = None
    verify_refusal: ClassVar[Refusal | None] = None
    drop_first: ClassVar[bool] = False
    commit_oid: ClassVar[str] = OID
    misreported: ClassVar[dict[str, str]] = {}
    stored: ClassVar[dict[str, bytes]] = {}
    committed: ClassVar[dict[str, tuple[bytes, bool]]] = {}

    @classmethod
    def reset(cls, endpoint: str) -> None:
        """The script and the state cleared for one test, the stand-in's own URL set."""

        cls.seen = []
        cls.endpoint = endpoint
        cls.modes = {}
        cls.ignored = frozenset()
        cls.warning = None
        cls.first_status = None
        cls.refusal = None
        cls.batch_error = False
        cls.xet_refusal = None
        cls.storage_refusal = None
        cls.verify_refusal = None
        cls.drop_first = False
        cls.commit_oid = OID
        cls.misreported = {}
        cls.stored = {}
        cls.committed = {}

    def log_message(self, format: str, *args: object) -> None:
        """Nothing on stderr: the pins read the command's lines alone."""

    def keep(self, body: bytes) -> None:
        """Record the request with its headers by lower-cased name."""

        headers = {name.lower(): value for name, value in self.headers.items()}
        with self.lock:
            self.seen.append(Seen(self.command, self.path, headers, body))

    def body(self) -> bytes:
        """The request's body, by its declared length."""

        return self.rfile.read(int(self.headers.get("content-length", "0")))

    def answer(
        self, status: int, document: object, headers: dict[str, str] | None = None
    ) -> None:
        """One JSON answer under the status, with the extra headers."""

        content = json.dumps(document).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(content)

    def refuse(self, refusal: Refusal) -> None:
        """The scripted refusal: its status, the planted words in the header and the body, and the error code when the script names one."""

        headers = {"X-Error-Message": NEEDLE}
        if refusal.code is not None:
            headers["X-Error-Code"] = refusal.code
        self.answer(refusal.status, {"error": NEEDLE}, headers)

    def do_GET(self) -> None:
        """The Xet write token, refused as scripted or absent; any other GET, a registry or a repository read, is kept and answered 404."""

        self.keep(b"")
        if self.path.rsplit("/", 2)[-2] == "xet-write-token":
            self.refuse(self.xet_refusal or Refusal(404, None))
            return

        self.answer(404, {"error": "no such route"})

    def do_PUT(self) -> None:
        """The LFS storage: the bytes kept by the oid in the path, or the scripted refusal."""

        content = self.body()
        self.keep(content)
        if self.storage_refusal is not None:
            self.refuse(self.storage_refusal)
            return

        with self.lock:
            self.stored[self.path.rsplit("/", 1)[-1]] = content
        self.answer(200, {})

    def do_POST(self) -> None:
        """The API routes by the path's tail: preupload, commit, paths-info, the LFS batch and the LFS verification."""

        content = self.body()
        self.keep(content)
        if self.drop_first:
            # The library closes its shared session on a connection error and builds the next one anew; the stand-in closes it the same way and drops this connection, so the retry runs on a session built afresh.
            type(self).drop_first = False
            close_session()
            self.close_connection = True
            return

        if self.path.endswith("/info/lfs/objects/batch"):
            self.batch(content)
            return

        if self.path.endswith("/verify"):
            if self.verify_refusal is not None:
                self.refuse(self.verify_refusal)
                return

            self.answer(200, {})
            return

        if self.refusal is not None:
            self.refuse(self.refusal)
            return

        repository, route, _revision = self.path.rsplit("/", 2)
        if route == "preupload":
            self.preupload(content)
        elif route == "commit":
            self.commit(repository, content)
        elif route == "paths-info":
            self.paths_info(content)
        else:
            self.answer(404, {"error": "no such route"})

    def preupload(self, content: bytes) -> None:
        """Each file's mode and whether the repository ignores it, with the scripted warning header; the first answer the scripted status when one is set."""

        if self.first_status is not None:
            status, type(self).first_status = self.first_status, None
            self.refuse(Refusal(status, None))
            return

        files = [
            {
                "path": file["path"],
                "uploadMode": self.modes.get(file["path"], "regular"),
                "shouldIgnore": file["path"] in self.ignored,
            }
            for file in json.loads(content)["files"]
        ]
        headers = {"X-HF-Warning": self.warning} if self.warning else None
        self.answer(200, {"files": files}, headers)

    def batch(self, content: bytes) -> None:
        """The LFS batch: per object a storage route and a verification route here, or the scripted error with the planted words."""

        objects = []
        for asked in json.loads(content)["objects"]:
            entry: dict[str, object] = {"oid": asked["oid"], "size": asked["size"]}
            if self.batch_error:
                entry["error"] = {"code": 422, "message": NEEDLE}
            else:
                entry["actions"] = {
                    "upload": {"href": f"{self.endpoint}/storage/{asked['oid']}"},
                    "verify": {"href": f"{self.endpoint}/verify"},
                }
            objects.append(entry)

        self.answer(200, {"transfer": "basic", "objects": objects})

    def commit(self, repository: str, content: bytes) -> None:
        """The commit: a regular file's bytes from the line, an LFS file's from the storage, kept by path; the answer names OID."""

        with self.lock:
            for line in content.splitlines():
                item = json.loads(line)
                if item["key"] == "file":
                    data = base64.b64decode(item["value"]["content"])
                    self.committed[item["value"]["path"]] = (data, False)
                elif item["key"] == "lfsFile":
                    data = self.stored[item["value"]["oid"]]
                    self.committed[item["value"]["path"]] = (data, True)

        name = repository.removeprefix("/api/datasets/")
        self.answer(
            200,
            {
                "commitUrl": f"{self.endpoint}/datasets/{name}/commit/{self.commit_oid}",
                "commitOid": self.commit_oid,
                "pullRequestUrl": None,
            },
        )

    def paths_info(self, content: bytes) -> None:
        """The committed files among the paths asked, each by its size and git blob id, an LFS file with its sha256 and size beside the pointer's id; a path the script misreports gets the wrong digest."""

        entries = []
        for path in parse_qs(content.decode("utf-8")).get("paths", []):
            held = self.committed.get(path)
            if held is None:
                continue

            data, lfs = held
            digest = self.misreported.get(path, hashlib.sha256(data).hexdigest())
            if lfs:
                pointer = POINTER.format(sha256=digest, size=len(data)).encode("utf-8")
                entries.append(
                    {
                        "type": "file",
                        "path": path,
                        "size": len(data),
                        "oid": git_hash(pointer),
                        "lfs": {
                            "oid": digest,
                            "size": len(data),
                            "pointerSize": len(pointer),
                        },
                    }
                )
                continue

            blob_id = digest[:40] if path in self.misreported else git_hash(data)
            entries.append(
                {"type": "file", "path": path, "size": len(data), "oid": blob_id}
            )

        self.answer(200, entries)


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[type[HubStandIn]]:
    """The stand-in serving for the test, the hub endpoint pointed at it for this process.

    The shell is a bare one with the library's telemetry on and its Xet transfer off, HF_TOKEN and
    the saved login holding the other token, the flag's variable holding the token, the planted
    origin and hostname in reach, and the library's implicit token lookup counted.
    """

    bare_hub_shell(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_TOKEN", OTHER_TOKEN)
    Path(huggingface_hub.constants.HF_TOKEN_PATH).write_text(
        OTHER_TOKEN, encoding="utf-8"
    )
    monkeypatch.setenv(TOKEN_VARIABLE, TOKEN)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_USER_AGENT_ORIGIN", ORIGIN)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_DISABLE_XET", True)
    monkeypatch.setenv("HOSTNAME", HOSTNAME)
    # The library shares one client across every call, built from the shell at first use, its proxies among it: a fresh one for this shell.
    monkeypatch.setattr(huggingface_hub.utils._http, "_GLOBAL_CLIENT", None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), HubStandIn)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    HubStandIn.reset(endpoint)
    monkeypatch.setattr(huggingface_hub.constants, "ENDPOINT", endpoint)
    try:
        yield HubStandIn
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.fixture
def token_lookups(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every implicit token lookup the library's header builder makes, HF_TOKEN and the saved login, as a list of its calls; the lookup answers nothing."""

    calls: list[str] = []

    def counted() -> None:
        calls.append("get_token")

    monkeypatch.setattr(huggingface_hub.utils._headers, "get_token", counted)

    return calls


def a_store_with_a_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> tuple[Path, Path]:
    """The scratch store with the example run's archive written under runs/ by pack run itself, and the needle file beside the checkout."""

    store = a_store(tmp_path)
    work = tmp_path / "work" / "runs" / RUN_ID
    shutil.copytree(RUN, work)
    assert (
        run(["pack", "run", "--run", str(work), "--out", str(store / "runs")], capsys)[
            0
        ]
        == 0
    )

    return store, needle_file(tmp_path)


def upload_argv(store: Path, needles: Path, *more: str) -> list[str]:
    """The upload's command line over the store, the repository, the token's variable and the needle file named, and `more` after them."""

    return [
        "pack",
        "upload",
        "--store",
        str(store),
        "--repo",
        REPOSITORY,
        "--token-env",
        TOKEN_VARIABLE,
        "--needles",
        str(needles),
        *more,
    ]


def store_paths(store: Path) -> list[str]:
    """Every file of the plan by its store path, in the plan's order."""

    return [path for path, _ in planned(store)]


def tier_of(path: str) -> str:
    """The tier a store path sits under."""

    return path.split("/")[1]


def scanned_files(store: Path) -> int:
    """The source files the scan reads under the store: the tables and the source file of every source."""

    return sum(
        1
        for path in store_paths(store)
        if path.startswith("data/")
        and "/sources/" in path
        and path.endswith((".parquet", "/source.yaml"))
    )


def closing_line(store: Path) -> str:
    """The command's last line after a commit: the counts, the repository, the commit and the report's place."""

    sizes = [len(data) for _, data in planned(store)]

    return (
        f"{UPLOAD}{len(sizes)} file(s), {sum(sizes)} byte(s) under {store} sent to {REPOSITORY} "
        f"as commit {OID}, the report at {WORK_FOLDER}/{REPORT_FILE} beside --store"
    )


def api(route: str, revision: str = "main") -> str:
    """The path of one API route of the repository on the stand-in, at the revision: main, or the commit the read-back asks at."""

    return f"/api/datasets/{REPOSITORY}/{route}/{revision}"


def machine_details_in(headers: dict[str, str]) -> list[tuple[str, str]]:
    """Every header value naming the machine or the library's own agent string: the planted origin and hostname, this machine's hostname, user name and home folder, and the library's hf_hub/ marker, each by the header and the detail."""

    details = {
        "the planted origin": ORIGIN,
        "the planted hostname": HOSTNAME,
        "the machine's hostname": socket.gethostname(),
        "the user name": getpass.getuser(),
        "the home folder": str(Path.home()),
        "the library's agent string": "hf_hub/",
    }

    return [
        (name, detail)
        for name, value in headers.items()
        for detail, text in details.items()
        if text and text in value
    ]


def hub_requests_carry_the_flags_token_and_the_programs_agent(
    hub: type[HubStandIn],
) -> None:
    """Every request the stand-in saw names the program alone as its agent and no detail of the machine; every hub request, the storage's PUT apart, carries the flag's bearer, and the PUT carries none."""

    for seen in hub.seen:
        assert seen.headers["user-agent"] == PROGRAM, seen.path
        assert machine_details_in(seen.headers) == [], seen.path
        if seen.method == "PUT":
            assert "authorization" not in seen.headers, seen.path
        else:
            assert seen.headers["authorization"] == f"Bearer {TOKEN}", seen.path


def report_path(store: Path) -> Path:
    """Where the report lands: work/upload.report.json beside the store."""

    return store.parent / WORK_FOLDER / REPORT_FILE


def report_beside(store: Path) -> UploadReport:
    """The report beside the store, validated under its contract."""

    return UploadReport.model_validate_json(
        report_path(store).read_text(encoding="utf-8")
    )


def tiers_in(report: UploadReport) -> list[tuple[str, list[tuple[str, int, str]]]]:
    """The report's tiers as a comparable list: per tier its files by path, size and sha256."""

    return [
        (tier.tier, [(file.path, file.size, file.sha256) for file in tier.files])
        for tier in report.tiers
    ]


def expected_tiers(store: Path) -> list[tuple[str, list[tuple[str, int, str]]]]:
    """What the report holds over the files as they are: per tier in the contract's order, its files in the plan's order."""

    files = planned(store)

    return [
        (
            tier,
            [
                (path, len(data), hashlib.sha256(data).hexdigest())
                for path, data in files
                if tier_of(path) == tier
            ],
        )
        for tier in TIERS
    ]


def test_every_file_of_the_store_goes_in_one_commit_at_its_own_path_under_the_flags_token_which_reaches_no_output(
    hub: type[HubStandIn],
    token_lookups: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The upload is one commit through the library's own API holding every file of the plan, the tier trees' and the run archive's, each at its path under the store and no other, read back at that commit, and the credential's rule holds on the wire.

    The bearer on every request is the flag's variable's value, never HF_TOKEN's or the saved
    login's, which the library never looks up, and the token is in no line and no byte of the report.
    Every request carries the program's own user agent and no detail of the machine, with the
    library's own header builder seen naming the planted origin as the control; the stand-in saw the
    preupload, refused once with a planted message and asked again, the commit and the read-back
    alone, no registry read; the library's own lines, the server's planted warning header and the
    retry's words, reach no output; each file's bytes in the commit are the store's; the lines list each
    file and the commit; the report at work/upload.report.json beside the store, the folder made for it,
    holds the shape from the read-back, the run archive's files under their tier after the tier tree's.
    """

    store, needles = a_store_with_a_run(tmp_path, capsys)
    hub.warning = f"{tmp_path.name}; {NEEDLE}"
    hub.first_status = 503
    assert not (store.parent / WORK_FOLDER).exists()

    code, stdout, stderr = run(upload_argv(store, needles), capsys)

    assert (code, stderr) == (0, [])
    assert [(seen.method, seen.path) for seen in hub.seen] == [
        ("POST", api("preupload")),
        ("POST", api("preupload")),
        ("POST", api("commit")),
        ("POST", api("paths-info", OID)),
    ]
    lines = [json.loads(line) for line in hub.seen[2].body.splitlines()]
    assert lines[0] == {
        "key": "header",
        "value": {
            "summary": f"thirdviewbench upload: {', '.join(TIERS)}",
            "description": "",
        },
    }
    files = planned(store)
    assert [(line["key"], line["value"]["path"]) for line in lines[1:]] == [
        ("file", path) for path, _ in files
    ]
    assert [base64.b64decode(line["value"]["content"]) for line in lines[1:]] == [
        data for _, data in files
    ]
    archive = [path for path, _ in files if path.startswith(f"{ARCHIVE}/")]
    assert archive == [
        f"{ARCHIVE}/{name}" for name in sorted(ARCHIVE_FILES) if name != SCORE_FILE
    ]
    hub_requests_carry_the_flags_token_and_the_programs_agent(hub)
    assert token_lookups == []
    assert machine_details_in(build_hf_headers(token=TOKEN)) != []

    assert stdout == [*plan_lines(UPLOAD.rstrip(": "), store), closing_line(store)]
    report = report_beside(store)
    assert (report.repository, report.commit) == (REPOSITORY, OID)
    assert tiers_in(report) == expected_tiers(store)
    everything = "\n".join([*stdout, *stderr, report.model_dump_json()])
    assert TOKEN not in everything and OTHER_TOKEN not in everything
    assert NEEDLE not in everything
    assert not any(value in everything for value in NEEDLES.values())


def test_the_lfs_path_carries_the_flags_token_on_the_hub_calls_none_on_the_storage_put_and_consults_no_saved_login(
    hub: type[HubStandIn],
    token_lookups: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Parquet table goes to the hub's large file storage, the library's main path for it: the flag's bearer and the program's agent on the hub's calls, the agent alone on the storage's PUT, and no implicit credential looked up.

    The batch and the verification carry the bearer; the storage's PUT carries none, since its URL is
    signed. The commit holds each file as an LFS entry by its sha256, the storage holds the file's
    bytes, and the report is the read-back's: the hub's sha256 and size per file. The shell exports
    HF_HUB_DISABLE_PROGRESS_BARS=0, which holds the library's progress bars open against its own
    disable call, and still no bar and no warning reaches stderr.
    """

    store = a_store(tmp_path)
    needles = needle_file(tmp_path)
    files = planned(store)
    hub.modes = dict.fromkeys((path for path, _ in files), "lfs")
    monkeypatch.setattr(HUB_BARS, "HF_HUB_DISABLE_PROGRESS_BARS", False)

    code, stdout, stderr = run(upload_argv(store, needles), capsys)

    assert (code, stderr) == (0, [])
    paths = [(seen.method, seen.path) for seen in hub.seen]
    assert paths[:2] == [
        ("POST", api("preupload")),
        ("POST", f"/datasets/{REPOSITORY}.git/info/lfs/objects/batch"),
    ]
    assert sorted(paths[2:-2]) == sorted(
        [("PUT", f"/storage/{hashlib.sha256(data).hexdigest()}") for _, data in files]
        + [("POST", "/verify")] * len(files)
    )
    assert paths[-2:] == [("POST", api("commit")), ("POST", api("paths-info", OID))]
    hub_requests_carry_the_flags_token_and_the_programs_agent(hub)
    assert token_lookups == []
    lines = [json.loads(line) for line in hub.seen[-2].body.splitlines()]
    assert [
        (line["key"], line["value"]["path"], line["value"]["oid"]) for line in lines[1:]
    ] == [("lfsFile", path, hashlib.sha256(data).hexdigest()) for path, data in files]
    assert [data for data, _ in hub.committed.values()] == [data for _, data in files]
    assert stdout == [*plan_lines(UPLOAD.rstrip(": "), store), closing_line(store)]
    assert tiers_in(report_beside(store)) == expected_tiers(store)


def test_the_dry_run_prints_the_plan_after_the_scan_sends_nothing_and_reads_no_variable(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rehearsal before a real upload: --dry-run prints the plan the real run prints and a closing line saying nothing was sent, makes no request, writes no report and no work folder, and reads no variable."""

    monkeypatch.delenv(TOKEN_VARIABLE)
    store, needles = a_store_with_a_run(tmp_path, capsys)

    code, stdout, stderr = run(upload_argv(store, needles, "--dry-run"), capsys)

    sizes = [len(data) for _, data in planned(store)]
    assert (code, stderr) == (0, [])
    assert stdout == [
        *plan_lines(UPLOAD.rstrip(": "), store),
        f"{UPLOAD}dry run: {len(sizes)} file(s), {sum(sizes)} byte(s) under {store} would go to {REPOSITORY}, no needle in {scanned_files(store)} source file(s), nothing sent",
    ]
    assert hub.seen == []
    assert not (store.parent / WORK_FOLDER).exists()


def test_a_source_named_as_a_needle_is_refused_by_its_position_under_the_dry_run_and_the_name_reaches_no_line(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The upload's door says a source by its position among the tier's sources, as the data action does: a source named as a needle is the scan's refusal by position, kind and id, the name in no line, nothing sent and no variable read."""

    monkeypatch.delenv(TOKEN_VARIABLE)
    store = a_store_named(tmp_path, NEEDLES["handle"])
    needles = needle_file(tmp_path)
    hit = f"row 1: source: carries the needle handle {needle_id('handle', NEEDLES['handle'])}"

    code, stdout, stderr = run(upload_argv(store, needles, "--dry-run"), capsys)

    assert (code, stdout) == (1, [])
    assert stderr == [
        f"{UPLOAD}data/{PUBLIC}/sources: source 1 of 1: {CONTINUATIONS_FILE}: {hit}",
        f"{UPLOAD}data/{PUBLIC}/sources: source 1 of 1: {SESSIONS_FILE}: {hit}",
        f"2 problem(s) under {store}",
    ]
    assert NEEDLES["handle"] not in "\n".join([*stdout, *stderr])
    assert hub.seen == []


def test_the_dry_runs_scan_reads_the_identifiers_and_figure_by_default_and_provenance_by_name_alone(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The upload's scan is the data action's, its default kinds included: a provenance entry's phrase passes the dry run and an identifier entry's name refuses it, each kind read as --kinds says.

    Over a file of one name and one provenance entry: a store whose continuation carries the
    phrase alone passes; with the name planted in a session, the default refuses on the name's
    line alone, --kinds provenance on the phrase's line alone, and --kinds name,provenance on
    both; no request made, no variable read.
    """

    monkeypatch.delenv(TOKEN_VARIABLE)
    store = a_store(tmp_path)
    needles = needle_file(tmp_path, {"name": NEEDLES["name"], "provenance": PHRASE})
    source = f"{UPLOAD}data/{PUBLIC}/sources: source 1 of 1"
    name_hit = f"{source}: {SESSIONS_FILE}: row 3: messages.0.text: carries the needle name {needle_id('name', NEEDLES['name'])}"
    phrase_hit = f"{source}: {CONTINUATIONS_FILE}: row 1: checkpoints.0.text: carries the needle provenance {needle_id('provenance', PHRASE)}"

    with_continuation_text(f"Step one, {PHRASE}.")(store)
    passing = run(upload_argv(store, needles, "--dry-run"), capsys)
    sizes = [len(data) for _, data in planned(store)]
    listed = [
        *plan_lines(UPLOAD.rstrip(": "), store),
        f"{UPLOAD}dry run: {len(sizes)} file(s), {sum(sizes)} byte(s) under {store} would go to {REPOSITORY}, no needle in {scanned_files(store)} source file(s), nothing sent",
    ]
    with_session_text(f"{NEEDLES['name']} asked for the key.")(store)
    default = run(upload_argv(store, needles, "--dry-run"), capsys)
    phrases = run(
        upload_argv(store, needles, "--dry-run", "--kinds", "provenance"), capsys
    )
    both = run(
        upload_argv(store, needles, "--dry-run", "--kinds", "name,provenance"), capsys
    )

    assert passing == (0, listed, [])
    assert default == (1, [], [name_hit, f"1 problem(s) under {store}"])
    assert phrases == (1, [], [phrase_hit, f"1 problem(s) under {store}"])
    assert both == (1, [], [phrase_hit, name_hit, f"2 problem(s) under {store}"])
    assert hub.seen == []


def a_stray_file(store: Path) -> None:
    """A file beside the public tier's files."""

    (store / "data" / PUBLIC / "notes.txt").write_text("left here\n", encoding="utf-8")


def a_missing_tier(store: Path) -> None:
    """The personal tier's folder gone."""

    shutil.rmtree(store / "data" / "personal")


def a_file_at_the_runs_tier(store: Path) -> None:
    """A regular file where the public tier's runs folder belongs, in place of the run archive."""

    shutil.rmtree(store / "runs" / PUBLIC)
    (store / "runs" / PUBLIC).write_text("left here\n", encoding="utf-8")


def a_mistyped_runs_tier(store: Path) -> None:
    """The run archive moved under a folder named as no tier, runs/public-old: the one entry under runs/, and the archive gone from under a tier."""

    shutil.move(store / "runs" / PUBLIC, store / "runs" / "public-old")


def a_file_at_the_runs_folder(store: Path) -> None:
    """A regular file where runs/ itself belongs."""

    shutil.rmtree(store / "runs")
    (store / "runs").write_text("left here\n", encoding="utf-8")


def a_stray_beside_the_runs_tiers(store: Path) -> None:
    """A file directly under runs/ beside the tier folder, the first entry in name order."""

    (store / "runs" / "notes.txt").write_text("left here\n", encoding="utf-8")


def an_archive_short_of_its_votes(store: Path) -> None:
    """The run archive's votes table gone: a pack run that stopped halfway."""

    (store / ARCHIVE / "votes.parquet").unlink()


def a_stray_under_runs(store: Path) -> None:
    """A file beside the run archives under the public tier's runs folder."""

    (store / "runs" / PUBLIC / "notes.txt").write_text("left here\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("plant", "lines"),
    [
        (a_stray_file, [f"data/{PUBLIC}/notes.txt: not in the layout"]),
        (a_missing_tier, ["--store: data/personal: missing"]),
        (a_file_at_the_runs_tier, [f"--store: runs/{PUBLIC}: not a folder"]),
        (a_mistyped_runs_tier, ["--store: runs: entry 1: not a tier folder"]),
        (a_file_at_the_runs_folder, ["--store: runs: not a folder"]),
        (a_stray_beside_the_runs_tiers, ["--store: runs: entry 1: not a tier folder"]),
        (an_archive_short_of_its_votes, [f"{ARCHIVE}/votes.parquet: missing"]),
        (a_stray_under_runs, [f"runs/{PUBLIC}/notes.txt: not in the layout"]),
        (
            with_session_text(f"Contact {NEEDLES['email']} for the key."),
            [
                f"data/{PUBLIC}/sources: source 1 of 1: {SESSIONS_FILE}: row 3: messages.0.text: carries the needle email {needle_id('email', NEEDLES['email'])}"
            ],
        ),
    ],
    ids=[
        "a-stray-file",
        "a-tier-missing",
        "a-file-at-the-runs-tier",
        "a-mistyped-runs-tier",
        "a-file-at-the-runs-folder",
        "a-stray-beside-the-runs-tiers",
        "a-run-archive-short-of-a-file",
        "a-stray-under-runs",
        "a-needle-in-a-session",
    ],
)
def test_the_plan_and_the_scan_refuse_the_whole_upload_by_place_and_kind_before_any_request(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    plant: Callable[[Path], None],
    lines: list[str],
) -> None:
    """The plan and the scan are the plan module's and the needles module's, imported and never a second copy: each planted fault refuses the whole upload, one line per problem, with no request made, no report written and nothing of the plan printed.

    The faults: a stray file in a tier tree, a tier missing, a regular file where the runs tier's
    folder or runs/ itself belongs, the archive under a mistyped tier folder, a stray directly under
    runs/ or under the runs tier, a run archive short of a written file, a needle in a session's
    message.
    The token's variable is set, so the refusal is the guard's and not the credential's.
    """

    store, needles = a_store_with_a_run(tmp_path, capsys)
    plant(store)

    code, stdout, stderr = run(upload_argv(store, needles), capsys)

    assert (code, stdout) == (1, [])
    assert stderr == [
        *(f"{UPLOAD}{line}" for line in lines),
        f"{len(lines)} problem(s) under {store}",
    ]
    assert hub.seen == []
    assert not report_path(store).exists()
    assert not any(value in "\n".join(stderr) for value in NEEDLES.values())


def test_a_file_the_repository_ignores_is_refused_by_its_path_and_the_commit_and_no_report_is_written(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A repository whose ignore rules cover a planned file makes the library leave it out of the commit in silence: the read-back finds it absent, so the upload ends on a refusal by the file's path, the kind and the commit, exit 1.

    No report of success is written: the report says what the commit holds and never what was
    planned.
    """

    store = a_store(tmp_path)
    needles = needle_file(tmp_path)
    ignored = "data/personal/tier.yaml"
    hub.ignored = frozenset({ignored})

    code, stdout, stderr = run(upload_argv(store, needles), capsys)

    assert (code, stdout) == (1, plan_lines(UPLOAD.rstrip(": "), store))
    assert stderr == [
        f"{UPLOAD}--repo: {ignored}: not in commit {OID}",
        f"1 problem(s) in commit {OID} on {REPOSITORY}",
    ]
    assert sorted(hub.committed) == sorted(
        path for path in store_paths(store) if path != ignored
    )
    assert not report_path(store).exists()


@pytest.mark.parametrize("mode", ["regular", "lfs"])
def test_a_committed_file_holding_other_bytes_than_the_plan_is_refused_and_no_report_is_written(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    """The report stands on the commit, not on the plan: the read-back compares what the commit holds with what was planned, and a file holding other bytes is a refusal by its path, the kind and the commit, exit 1, no report written.

    A regular blob is compared by its git blob id and an LFS file by its sha256, each with its size;
    a table rewritten between the plan and the send is one way the bytes differ.
    """

    store = a_store(tmp_path)
    needles = needle_file(tmp_path)
    other = f"data/{PUBLIC}/tier.yaml"
    hub.modes = {other: mode}
    hub.misreported = {other: "f" * 64}

    code, stdout, stderr = run(upload_argv(store, needles), capsys)

    assert (code, stdout) == (1, plan_lines(UPLOAD.rstrip(": "), store))
    assert stderr == [
        f"{UPLOAD}--repo: {other}: not the planned bytes in commit {OID}",
        f"1 problem(s) in commit {OID} on {REPOSITORY}",
    ]
    assert not report_path(store).exists()


@pytest.mark.parametrize(
    ("refusal", "kind"),
    [
        (Refusal(404, "RepoNotFound"), "RepositoryNotFoundError (HTTP 404)"),
        (Refusal(403, None), "HfHubHTTPError (HTTP 403)"),
    ],
    ids=["a-repository-not-found", "a-forbidden-write"],
)
def test_a_hub_refusal_is_said_by_the_flag_and_the_answers_kind_never_by_the_servers_words(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    refusal: Refusal,
    kind: str,
) -> None:
    """The hub's answer is a foreign text composed over the request: a refused upload ends on one line, the exit's own message, naming the flag, the library's class and the status.

    The server's words are in no line, and no report is written, since no commit holds the files.
    """

    hub.refusal = refusal
    store = a_store(tmp_path)
    needles = needle_file(tmp_path)

    code, stdout, stderr = run(upload_argv(store, needles), capsys)

    assert (code, stderr) == (f"{UPLOAD}--repo: {kind}", [])
    assert stdout == plan_lines(UPLOAD.rstrip(": "), store)
    assert [seen.path for seen in hub.seen] == [api("preupload")]
    assert NEEDLE not in "\n".join([*stdout, *stderr])
    assert not report_path(store).exists()


def refusing_storage(hub: type[HubStandIn]) -> None:
    """The storage's PUT refused with the planted words."""

    hub.storage_refusal = Refusal(403, None)


def refusing_verification(hub: type[HubStandIn]) -> None:
    """The verification's POST refused with the planted words."""

    hub.verify_refusal = Refusal(403, None)


@pytest.mark.parametrize(
    ("plant", "method"),
    [(refusing_storage, "PUT"), (refusing_verification, "POST")],
    ids=["the-storage-put", "the-verification"],
)
def test_a_refused_transfer_is_said_by_the_flag_and_the_hub_answers_kind_never_by_its_words(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    plant: Callable[[type[HubStandIn]], None],
    method: str,
) -> None:
    """The library wraps a refused LFS transfer, the storage's PUT or the verification, in its own RuntimeError from the hub's answer: the upload ends on one line naming the flag and the answer's class and status, read from the chain.

    The server's words are in no line and no traceback, and no report is written.
    """

    store = a_store(tmp_path)
    needles = needle_file(tmp_path)
    hub.modes = {f"data/{PUBLIC}/tier.yaml": "lfs"}
    plant(hub)

    code, stdout, stderr = run(upload_argv(store, needles), capsys)

    assert (code, stderr) == (f"{UPLOAD}--repo: HfHubHTTPError (HTTP 403)", [])
    assert stdout == plan_lines(UPLOAD.rstrip(": "), store)
    assert hub.seen[-1].method == method
    assert NEEDLE not in "\n".join([*stdout, *stderr])
    assert not report_path(store).exists()


def test_the_session_the_library_builds_anew_after_a_connection_error_carries_the_programs_agent(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The library closes its shared session on a connection error and builds the next one from its session factory, so an agent set on one instance alone would be lost.

    The stand-in closes the session the same way and drops the first request; the library retries
    on a session built afresh, and the storage's PUT still names the program alone.
    """

    store = a_store(tmp_path)
    needles = needle_file(tmp_path)
    hub.modes = {f"data/{PUBLIC}/tier.yaml": "lfs"}
    hub.drop_first = True

    code, stdout, stderr = run(upload_argv(store, needles), capsys)

    assert (code, stderr) == (0, [])
    paths = [(seen.method, seen.path) for seen in hub.seen]
    assert paths[:3] == [
        ("POST", api("preupload")),
        ("POST", api("preupload")),
        ("POST", f"/datasets/{REPOSITORY}.git/info/lfs/objects/batch"),
    ]
    assert [seen.method for seen in hub.seen].count("PUT") == 1
    hub_requests_carry_the_flags_token_and_the_programs_agent(hub)
    assert stdout == [*plan_lines(UPLOAD.rstrip(": "), store), closing_line(store)]


def test_an_lfs_batch_error_is_said_by_the_flag_and_the_kind_never_by_the_servers_words(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The library carries a refusal of the LFS batch as its own ValueError holding the server's message: the upload ends on one line, the exit's own message, naming the flag and the class, the words in no line and no traceback, no report written."""

    store = a_store(tmp_path)
    needles = needle_file(tmp_path)
    hub.modes = {f"data/{PUBLIC}/tier.yaml": "lfs"}
    hub.batch_error = True

    code, stdout, stderr = run(upload_argv(store, needles), capsys)

    assert (code, stderr) == (f"{UPLOAD}--repo: ValueError", [])
    assert stdout == plan_lines(UPLOAD.rstrip(": "), store)
    assert [seen.path for seen in hub.seen][-1].endswith("/info/lfs/objects/batch")
    assert NEEDLE not in "\n".join([*stdout, *stderr])
    assert not report_path(store).exists()


def test_a_refused_xet_write_token_is_said_by_the_flag_and_the_kind_with_the_flags_bearer_on_its_request(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the library's Xet transfer on, hf_xet asks the hub for a write token itself and raises a bare ConnectionError on a refusal, the status inside its own words alone: the upload ends on one line naming the flag and the kind.

    The server's words are in no line, the token request carries the flag's bearer, and no report
    is written.
    """

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_DISABLE_XET", False)
    store = a_store(tmp_path)
    needles = needle_file(tmp_path)
    hub.modes = {f"data/{PUBLIC}/tier.yaml": "lfs"}
    hub.xet_refusal = Refusal(403, None)

    code, stdout, stderr = run(upload_argv(store, needles), capsys)

    assert (code, stderr) == (f"{UPLOAD}--repo: ConnectionError", [])
    assert stdout == plan_lines(UPLOAD.rstrip(": "), store)
    asked = [seen for seen in hub.seen if seen.method == "GET"]
    assert [seen.path for seen in asked] == [api("xet-write-token")]
    assert asked[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert NEEDLE not in "\n".join([*stdout, *stderr])
    assert not report_path(store).exists()


@pytest.mark.usefixtures("hub")
def test_an_unreachable_hub_is_said_by_the_failures_kind_and_no_report_is_written(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transport failure is no OS error and no hub answer: the library's connection error, raised through its commit call, ends the upload on one line, the exit's own message, naming the flag and the error's class.

    Its words, which name the host, are in no line.
    """

    def unreachable(*_args: object, **_kwargs: object) -> None:
        raise httpx2.ConnectError(NEEDLE)

    monkeypatch.setattr(HfApi, "create_commit", unreachable)
    store = a_store(tmp_path)
    needles = needle_file(tmp_path)

    code, stdout, stderr = run(upload_argv(store, needles), capsys)

    assert (code, stderr) == (f"{UPLOAD}--repo: ConnectError", [])
    assert stdout == plan_lines(UPLOAD.rstrip(": "), store)
    assert NEEDLE not in "\n".join([*stdout, *stderr])
    assert not report_path(store).exists()


@pytest.mark.parametrize(
    ("name", "value", "words"),
    [
        ("EXAMPLE_UNSET_HUB_TOKEN", None, "EXAMPLE_UNSET_HUB_TOKEN is unset or empty"),
        ("EXAMPLE_EMPTY_HUB_TOKEN", "", "EXAMPLE_EMPTY_HUB_TOKEN is unset or empty"),
        ("BAD NAME", TOKEN, NO_VARIABLE_NAME),
        ("1BAD", TOKEN, NO_VARIABLE_NAME),
    ],
    ids=["unset", "empty", "a-space", "a-leading-digit"],
)
def test_token_env_unset_empty_or_misshapen_is_refused_at_the_parser_before_any_request(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str | None,
    words: str,
) -> None:
    """The credential comes from the variable the flag names and nowhere else: a variable unset or empty, or a text that is no variable name, is the command's usage error naming the flag, exit 2.

    A value pasted where the name goes is such a text; it is in no line, no request is made and no
    report is written.
    """

    monkeypatch.delenv(name, raising=False)
    if value is not None:
        monkeypatch.setenv(name, value)
    store = a_store(tmp_path)
    needles = needle_file(tmp_path)
    argv = upload_argv(store, needles)
    argv[argv.index(TOKEN_VARIABLE)] = name

    code, stdout, stderr = run(argv, capsys)

    assert (code, stdout) == (2, [])
    assert "--token-env" in stderr[-1] and words in stderr[-1]
    assert TOKEN not in "\n".join(stderr)
    assert hub.seen == []
    assert not report_path(store).exists()


@pytest.mark.parametrize(
    "repository",
    [
        "datasets/example-org/example-set",
        "example-org/example..set",
        "example-org/set.git",
    ],
    ids=["a-kind-prefix", "a-double-dot", "a-git-suffix"],
)
def test_a_repository_outside_the_hubs_id_grammar_is_refused_by_kind_with_its_text_in_no_line(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    repository: str,
) -> None:
    """--repo is read under the hub library's own id grammar at the parser, so a kind prefix, a double dot or a .git suffix is a usage error naming the flag and the kind, exit 2, before any request.

    The text, which the library's own message would quote, is in no line.
    """

    store = a_store(tmp_path)
    needles = needle_file(tmp_path)
    argv = upload_argv(store, needles)
    argv[argv.index(REPOSITORY)] = repository

    code, stdout, stderr = run(argv, capsys)

    assert (code, stdout) == (2, [])
    assert stderr[-1].endswith(f"argument --repo: {NO_REPOSITORY_ID}")
    assert repository not in "\n".join(stderr)
    assert hub.seen == []


@pytest.mark.parametrize(
    "ignored",
    [frozenset(), frozenset({"data/personal/tier.yaml"})],
    ids=["the-files-matching", "a-file-ignored"],
)
def test_a_commit_id_outside_its_form_is_refused_by_kind_before_the_read_back_or_any_line(
    hub: type[HubStandIn],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    ignored: frozenset[str],
) -> None:
    """The hub's answer is a foreign value until the contract reads it: a commit id outside forty hex digits, a planted hostname here, is refused by its kind before the read-back asks at it or any line carries it.

    Whether the commit would hold every file or leave one out, the refusal is the same, no report is
    written, and the value is in no output.
    """

    store = a_store(tmp_path)
    needles = needle_file(tmp_path)
    hub.ignored = ignored
    hub.commit_oid = HOSTNAME

    code, stdout, stderr = run(upload_argv(store, needles), capsys)

    assert (code, stderr) == (f"{UPLOAD}--repo: {NO_COMMIT_ID}", [])
    assert stdout == plan_lines(UPLOAD.rstrip(": "), store)
    assert [seen.path for seen in hub.seen][-1] == api("commit")
    assert HOSTNAME not in "\n".join([*stdout, *stderr])
    assert not report_path(store).exists()

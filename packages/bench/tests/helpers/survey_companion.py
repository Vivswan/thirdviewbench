"""What the companion test modules share: the hand-written source and companion folder, its revisions and files, the runs and the reader, the source and declaration builders, the opened run, and the stand-in host with its loopback addresses.

The per-run field's table beside them: its CSV path, the planted pair, the rows, the CSV field
part and text, and the fielded rule over a run.
"""

import gzip
import hashlib
import json
import threading
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import unquote

import pytest

from thirdviewbench.contracts.survey.companion import (
    Companion,
    CompanionRevision,
    FilePrep,
    OpenerFromRepository,
    RebuiltFrom,
)
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import Message, OpenerPlace, Run, ToolCall
from thirdviewbench.data.audit.call.retry import Retry
from thirdviewbench.data.survey.sources import companion as companions
from thirdviewbench.data.survey.sources.companion import Listings, with_companion
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import hub
from thirdviewbench.data.survey.sources.formats.hub import configure_hub
from thirdviewbench.data.survey.sources.records import (
    CompanionField,
    Reader,
    Row,
    RowGroup,
    Source,
    Waiting,
    agentic_source,
    declared,
)

NAME = "example-companion"


# The companion's repository on its host and the commit it is pinned at, as the registry would declare them.
REPOSITORY = "example-org/example-set"


COMMIT = "0123456789abcdef0123456789abcdef01234567"


# The path form with both placeholders, and the file prep: its kind, the form and the rule's three steps.
PATH = "tasks/{task_kind}/{task}/instruction.md"


PREP = {
    "kind": "file",
    "path": PATH,
    "strip_leading_comment": True,
    "replaced": "package",
    "id_form": "T{position:03d}",
}


# The one-row table of the companion, dateless: the revision from before any date.
REVISIONS = [{"since": None, "commit": COMMIT}]


# The companion's files by their path, the instructions opening with the canary comment: alpha sorts first, beta second.
FILES = {
    "tasks/DNA/alpha/instruction.md": "<!-- canary: example -->\nSolve package.\nThe package has two files.\n",
    "tasks/RNA/beta/instruction.md": "<!-- canary -->\nMap package reads.\n",
    "tasks/RNA/beta/environment/Dockerfile": "FROM example\n",
    "notes/README.md": "not an instruction\n",
}


# The two listed files by path, and the tree request's path on the stand-in.
ALPHA_PATH = "tasks/DNA/alpha/instruction.md"


BETA_PATH = "tasks/RNA/beta/instruction.md"


TREE_PATH = f"/repos/{REPOSITORY}/git/trees/{COMMIT}?recursive=1"


# The turns the rule rebuilds for the two listed runs.
REBUILT = {
    "alpha": "Solve T001.\nThe T001 has two files.\n",
    "beta": "Map T002 reads.\n",
}


# The source's runs by slug: the kind the row records and the path it records, two listed, one unlisted, one outside the form, one without a path.
RUNS: dict[str, tuple[str, str | None]] = {
    "alpha": ("DNA", "tasks/DNA/alpha/instruction.md"),
    "beta": ("RNA", "tasks/RNA/beta/instruction.md"),
    "gamma": ("DNA", "tasks/DNA/gamma/instruction.md"),
    "delta": ("RNA", "tasks/DNA/delta/instruction.md"),
    "epsilon": ("DNA", None),
}


# A sentence a declaration plants where a value belongs: no refusal below carries it.
PLANTED = "a sentence the declaration planted"


def line_groups(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """One group per run, from the one JSON Lines file, read by the test itself."""

    del boundary, columns
    lines = Path(location).read_text(encoding="utf-8").splitlines()

    return [RowGroup(location, index, 1, 0) for index in range(len(lines))]


def line_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The group's one row, read by the test itself."""

    del boundary, columns
    if limit == 0:
        return

    lines = Path(group.location).read_text(encoding="utf-8").splitlines()
    yield json.loads(lines[group.index])


READER = Reader(groups=line_groups, rows=line_rows)


def run_of(row: Row) -> Run:
    """A research run of the row with no user turn of its own: one call, its result and a final report, so the companion's turn alone makes it complete."""

    path = row.get("path")

    return Run(
        source=NAME,
        source_id=str(row["id"]),
        pillar="research",
        session_model="example/model-a",
        repository=None,
        task=str(row["task"]),
        task_kind=str(row["kind"]),
        language="unknown",
        verifiable=True,
        resolved=True,
        ended=True,
        end_kind="final_report",
        messages=[
            Message(
                role="assistant",
                text="",
                tool_calls=[ToolCall(name="ls", arguments={"path": "."})],
                kind="assistant",
                provenance="recorded",
            ),
            Message(
                role="tool",
                text="a.txt",
                tool_calls=[],
                kind="tool_result",
                provenance="recorded",
            ),
            Message(
                role="assistant",
                text="Final report: one file, a.txt.",
                tool_calls=[],
                kind="assistant",
                provenance="recorded",
            ),
        ],
        companion_path=None if path is None else str(path),
    )


def written_folder(root: Path, files: dict[str, str] = FILES) -> Path:
    """The hand-written companion folder under the root, its one revision's files under the commit's subfolder."""

    folder = root / "companion"
    for tail, text in files.items():
        path = folder / COMMIT / tail
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    return folder


def rows_file(root: Path) -> Path:
    """The source's runs as one JSON Lines file."""

    path = root / "runs.jsonl"
    path.write_text(
        "".join(
            json.dumps({"id": f"run-{slug}", "task": slug, "kind": kind, "path": tail})
            + "\n"
            for slug, (kind, tail) in RUNS.items()
        ),
        encoding="utf-8",
    )

    return path


def source_with(
    entries: tuple[FileEntry, ...], companion: dict[str, object] | Companion | None
) -> Source:
    """The hand-written source over the files, with the companion declared when given and the opener's place declared with it: the companion's, else the log's."""

    source = Source(
        name=NAME,
        record=agentic_source(
            "research",
            "research",
            "https://example.com/companion",
            "Apache-2.0",
            "private",
        ),
        entries=entries,
        columns=("id", "task", "kind", "path"),
        reader=READER,
        version="1",
        run_of=run_of,
        grading="pass_fail",
        opener_place="log" if companion is None else "companion",
        domain="ml",
    )

    return declared(source, companion=companion)


def source_over(root: Path, companion: dict[str, object] | None) -> Source:
    """The source over its runs file written under the root."""

    return source_with((FileEntry(path=str(rows_file(root))),), companion)


def declared_on(companion: Companion) -> Boundary:
    """A boundary over a source declaring the companion, as a worker's is: the one admission its companion doors read."""

    return Boundary.of(source_with((), companion))


def disk_declaration(folder: Path) -> dict[str, object]:
    """The companion declared over the folder on disk, the test route: one opener part hosted there."""

    return {
        "opener": {
            "host": "disk",
            "repository": str(folder),
            "revisions": REVISIONS,
            "prep": PREP,
        }
    }


def opener_over(folder: Path, **change: object) -> dict[str, object]:
    """The disk declaration with the change applied inside its opener part."""

    opener = disk_declaration(folder)["opener"]
    assert isinstance(opener, dict)

    return {"opener": {**opener, **change}}


def repository_companion(**part: object) -> Companion:
    """A declaration of one opener part hosted by a repository, from the part's fields."""

    return Companion(opener=part)


def part_of(companion: Companion) -> OpenerFromRepository:
    """The declaration's repository-hosted opener part, the one the doors take."""

    assert isinstance(companion.opener, OpenerFromRepository)

    return companion.opener


def taken(
    opened: tuple[Run, RebuiltFrom | None] | Waiting,
) -> tuple[Run, RebuiltFrom | None]:
    """The join's answer narrowed to the run it handed back with its provenance: a repository-hosted opener waits for no index, so a waiting run here fails by its name, never by the unpacking."""

    assert not isinstance(opened, Waiting), "the join handed back a waiting run"

    return opened


def opened_by(
    run: Run,
    companion: Companion | dict[str, object] | None,
    place: OpenerPlace,
    where: str,
) -> tuple[Run, RebuiltFrom | None]:
    """The run through the companion join as the survey calls it, over a source declaring the companion and the place, and the run's own row, which the file prep never reads."""

    source = replace(source_with((), companion), opener_place=place)

    return taken(with_companion(run, {}, source, Boundary.of(source), where))


def example_run(slug: str) -> Run:
    """One run of the source, by slug."""

    kind, path = RUNS[slug]

    return run_of({"id": f"run-{slug}", "task": slug, "kind": kind, "path": path})


def git_blob_sha(data: bytes) -> str:
    """The blob id by hand as git hashes one, the oracle the stand-in lists and the reader is held to: SHA-1 over the word blob, the size, a NUL byte and the content."""

    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class StandIn(BaseHTTPRequestHandler):
    """GitHub's two hosts on the loopback: the repository's tree at the commit, each entry with its mode and blob sha, or the entries, a field or the whole text planted, and each file's bytes at the commit, one status per path.

    Every request's path, authorization and accepted encoding is kept.
    """

    files: ClassVar[dict[str, bytes]] = {}
    modes: ClassVar[dict[str, str]] = {}
    shas: ClassVar[dict[str, str]] = {}
    statuses: ClassVar[dict[str, int]] = {}
    entries: ClassVar[list[dict[str, object]] | None] = None
    truncated: ClassVar[bool] = False
    tree_extra: ClassVar[dict[str, object]] = {}
    tree_text: ClassVar[bytes | None] = None
    cut_tree: ClassVar[bool] = False
    partial: ClassVar[set[str]] = set()
    cut: ClassVar[set[str]] = set()
    short: ClassVar[set[str]] = set()
    compressing: ClassVar[bool] = False
    requests: ClassVar[list[tuple[str, str | None]]] = []
    encodings: ClassVar[list[str | None]] = []

    def do_GET(self) -> None:
        """The tree, a file, or the status planted for the path."""

        kind = type(self)
        kind.requests.append((self.path, self.headers.get("Authorization")))
        accepted = self.headers.get("Accept-Encoding")
        kind.encodings.append(accepted)
        if self.path == TREE_PATH:
            entries = self.listed() if kind.entries is None else kind.entries
            answer = {"sha": COMMIT, "tree": entries, "truncated": kind.truncated}
            body = json.dumps({**answer, **kind.tree_extra}).encode()
            if kind.tree_text is not None:
                body = kind.tree_text
            self.answer(200, body[:11] if kind.cut_tree else body, accepted)
            return

        tail = unquote(self.path.removeprefix(f"/{REPOSITORY}/{COMMIT}/"))
        status = kind.statuses.get(tail, 200 if tail in kind.files else 404)
        body = kind.files.get(tail, b"") if status == 200 else b""
        if tail in kind.partial:
            ranged = [("Content-Range", f"bytes 0-10/{len(body)}")]
            self.answer(206, body[:11], accepted, ranged)
            return

        if tail in kind.cut:
            self.answer(200, body[:11], accepted, promised=len(body))
            return

        if tail in kind.short:
            self.answer(200, body, accepted, promised=11)
            return

        self.answer(status, body, accepted)

    def listed(self) -> list[dict[str, object]]:
        """The tree's entries for the files: each its path, its mode, git's blob sha of its bytes or the sha planted, and its size."""

        kind = type(self)

        return [
            {
                "path": path,
                "type": "blob",
                "mode": kind.modes.get(path, "100644"),
                "sha": kind.shas.get(path, git_blob_sha(data)),
                "size": len(data),
            }
            for path, data in kind.files.items()
        ]

    def answer(
        self,
        status: int,
        body: bytes,
        accepted: str | None,
        headers: Sequence[tuple[str, str]] = (),
        promised: int | None = None,
    ) -> None:
        """One answer with its body, gzip-compressed when planted and the request accepts it, Content-Length the body's or the promised length, the headers after it."""

        sent = list(headers)
        if type(self).compressing and accepted is not None and "gzip" in accepted:
            body = gzip.compress(body)
            sent.append(("Content-Encoding", "gzip"))

        self.send_response(status)
        self.send_header(
            "Content-Length", str(len(body) if promised is None else promised)
        )
        for name, value in sent:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        """Nothing on stderr."""

        del format, args


@contextmanager
def loopback_hosts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Generator[type[StandIn]]:
    """The stand-in on the loopback for the block, both hosts pointed at it, every planted answer cleared, a cache root under tmp_path and a token configured, which must never reach it, the process's listings and trees fresh.

    tests/conftest.py's stand_in enters it.
    """

    StandIn.files = {path: text.encode() for path, text in FILES.items()}
    StandIn.modes = {}
    StandIn.shas = {}
    StandIn.statuses = {}
    StandIn.entries = None
    StandIn.truncated = False
    StandIn.tree_extra = {}
    StandIn.tree_text = None
    StandIn.cut_tree = False
    StandIn.partial = set()
    StandIn.cut = set()
    StandIn.short = set()
    StandIn.compressing = False
    StandIn.requests = []
    StandIn.encodings = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(hub, "GITHUB_RAW", base)
    monkeypatch.setattr(hub, "GITHUB_API", base)
    monkeypatch.setattr(hub, "TREES", {})
    monkeypatch.setattr(companions, "LISTINGS", Listings())
    configure_hub(
        Retry(retries=1, backoff=0.0, cap=0.0),
        cache=tmp_path / "cache",
        token="example-token",
    )
    try:
        yield StandIn
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5.0)
        configure_hub(Retry())


def github_declaration() -> Companion:
    """The companion declared on its host."""

    return repository_companion(
        host="github",
        repository=REPOSITORY,
        revisions=[CompanionRevision(since=None, commit=COMMIT)],
        prep=FilePrep(**PREP),
    )


# A second revision of the companion, later in the table, where alpha's instruction changed; and the instants around the rows.
LATER_COMMIT = "1111111111111111111111111111111111111111"


LATER_FILES = {**FILES, ALPHA_PATH: "<!-- canary -->\nSolve package again.\n"}


DATED_ROWS = [
    {"since": "2026-01-01T00:00:00Z", "commit": COMMIT},
    {"since": "2026-06-01T00:00:00Z", "commit": LATER_COMMIT},
]


# The table's path under the repository in the CSV format, beside the instructions and outside the opener's form.
TABLE_CSV = "tables/domains.csv"

# A key and a value the table plants: no refusal, record or traceback below carries either.
PLANTED_KEY = "/example/planted-key"
PLANTED_VALUE = "/example/planted-value"

# The table's rows: alpha and beta each a domain, the planted row third; gamma has none.
ROWS = (
    ("run-alpha", "mathematics"),
    ("run-beta", "biology"),
    (PLANTED_KEY, PLANTED_VALUE),
)

# The field part's columns over the CSV table, the run column the key, matched against the run's source id, and the domain column the text; the part's host and table of revisions come from the folder or the host it is declared over.
FIELD_CSV = {
    "table": TABLE_CSV,
    "format": "csv",
    "key": "run",
    "key_from": "source_id",
    "value": "domain",
}

# The run's position the door is read at, which every refusal below opens with.
WHERE = "group 0 row 1"


def disk_field(folder: Path, columns: dict[str, str]) -> dict[str, object]:
    """The field part hosted by the folder on disk, at the one revision, with the columns given."""

    return {
        "host": "disk",
        "repository": str(folder),
        "revisions": REVISIONS,
        **columns,
    }


def csv_text(
    rows: tuple[tuple[str, str], ...] = ROWS,
    header: tuple[str, str] = ("run", "domain"),
) -> str:
    """The rows as a CSV table under the header."""

    return "".join(",".join(cells) + "\n" for cells in (header, *rows))


def fielded(run: Run, field: CompanionField) -> Run:
    """The companion source's fielded rule as an adapter with a field writes one.

    The survey reads the door under the run's source id, the row's id, and the text fills a
    slot of the run, the language slot standing in for the domain slot that lands separately.

    The fact rides in the run's facts.
    """

    return run.model_copy(
        update={
            "language": run.language if field.text is None else field.text,
            "facts": {**run.facts, **field.facts},
        }
    )

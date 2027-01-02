"""The hub reader over a stand-in client: locations, listings, range reads, retries, the bytes charged and the token."""

import gzip
import hashlib
import io
import json
import random
import tarfile
import threading
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, ClassVar, Self

import httpx2
import huggingface_hub.constants
import pytest
from helpers.survey import (
    HUB_COMMIT,
    HUB_LOCATION,
    HUB_REPOSITORY,
    ISSUES,
    PINNED,
    bare_hub_shell,
)
from huggingface_hub.utils import build_hf_headers

from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.hub import HubCopy
from thirdviewbench.data.audit.call.retry import Retry
from thirdviewbench.data.audit.call.tokens import WORDS
from thirdviewbench.data.survey.sources.coding import deepswe_leaderboard
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import hub, json_files, parquet
from thirdviewbench.data.survey.sources.formats.folder import (
    files_under,
    folder_above,
    folders_under,
    read_bytes,
)
from thirdviewbench.data.survey.worker.worker import Work, read_group
from thirdviewbench.testing import SCAFFOLD, reading, rows_file

# A retry policy for the stand-in hub: two retries, and a base and cap of zero, so every wait is zero.
NO_WAIT = Retry(retries=2, backoff=0.0, cap=0.0)


def zero_wait(low: float, high: float) -> float:
    """A generator a Work may carry, which a worker must not keep: the parent's generator state would make every worker's waits alike."""

    del low, high
    return 0.0


# A signed URL as the hub's content store answers redirects with: its query must never reach an error line.
SIGNED_URL = "https://cdn.example.test/x?Signature=example-value"


def status_error(status: int) -> httpx2.HTTPStatusError:
    """The client's error for a status on a range read, Retry-After zero, at the signed URL a redirect lands on."""

    request = httpx2.Request("GET", SIGNED_URL)
    response = httpx2.Response(status, headers={"Retry-After": "0"}, request=request)

    return httpx2.HTTPStatusError(
        f"HTTP {status} at {SIGNED_URL}", request=request, response=response
    )


class StandInResponse:
    """What the stand-in client's stream answers: a status, headers, and the body streamed in pieces only when asked, breaking after its first piece while a mid-body failure is owed."""

    piece_size: ClassVar[int] = 512
    mid_body_failures_left: ClassVar[int] = 0

    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.status_code = status
        self.headers = headers
        self.body = body
        self.reads = 0
        self.delivered = 0

    def iter_bytes(self) -> Iterator[bytes]:
        """The body in pieces, each counted as delivered, the stream broken after the first piece of a body longer than one while a failure is owed."""

        self.reads += 1
        size = type(self).piece_size
        for start in range(0, len(self.body), size):
            piece = self.body[start : start + size]
            self.delivered += len(piece)
            yield piece
            if type(self).mid_body_failures_left > 0 and start + size < len(self.body):
                type(self).mid_body_failures_left -= 1
                raise httpx2.ReadError("the connection broke mid-body")

    def iter_raw(self) -> Iterator[bytes]:
        """The body as the whole-file stream reads it: the same pieces, counted the same."""

        return self.iter_bytes()

    def raise_for_status(self) -> None:
        """The client's own status error for a status that is no success."""

        if self.status_code >= 400:
            raise status_error(self.status_code)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: object) -> None:
        return None


class StandInClient:
    """A stand-in for the process's HTTP client: serves the local parquet by range, after the failures still owed, or whole when told to ignore the range."""

    path: ClassVar[Path] = Path()
    failures_left: ClassVar[int] = 0
    failure: ClassVar[Callable[[], Exception]] = staticmethod(lambda: OSError("unset"))
    ignores_range: ClassVar[bool] = False
    short_by: ClassVar[int] = 0
    responses: ClassVar[list[StandInResponse]] = []
    pages: ClassVar[list[tuple[list[dict[str, object]], str | None]]] = []
    urls: ClassVar[list[str]] = []

    @classmethod
    def page(cls, url: str) -> httpx2.Response:
        """One page of the tree API: the next page's URL in a Link header while pages remain."""

        cls.urls.append(url)
        entries, following = cls.pages.pop(0)
        headers = {} if following is None else {"Link": f'<{following}>; rel="next"'}
        request = httpx2.Request("GET", url)

        return httpx2.Response(200, json=entries, headers=headers, request=request)

    def stream(
        self, method: str, url: str, headers: dict[str, str]
    ) -> StandInResponse | nullcontext[httpx2.Response]:
        """A planted page of the tree API for a request with no Range while pages remain, else part of the file as the Range header asks, or the failure owed, or the whole file as a server that ignores Range would."""

        del method
        if type(self).failures_left > 0:
            type(self).failures_left -= 1
            raise type(self).failure()

        if "Range" not in headers and type(self).pages:
            return nullcontext(type(self).page(url))

        data = type(self).path.read_bytes()
        if type(self).ignores_range:
            response = StandInResponse(200, {}, data)
        else:
            start, end = (
                int(part) for part in headers["Range"].removeprefix("bytes=").split("-")
            )
            piece = data[start : end + 1 - type(self).short_by]
            response = StandInResponse(
                206, {"Content-Range": f"bytes {start}-{end}/{len(data)}"}, piece
            )

        type(self).responses.append(response)
        return response


@pytest.fixture
def stand_in_hub(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[type[StandInClient]]:
    """The reader's client replaced by the stand-in over the example issues' parquet, the no-wait policy set and unset again."""

    StandInClient.path = rows_file(PINNED, "example-issues", tmp_path)
    StandInClient.failures_left = 0
    StandInResponse.mid_body_failures_left = 0
    StandInClient.ignores_range = False
    StandInClient.short_by = 0
    StandInClient.responses = []
    StandInClient.pages = []
    StandInClient.urls = []
    monkeypatch.setattr(hub, "hub_client", StandInClient)
    hub.configure_hub(NO_WAIT)
    yield StandInClient
    hub.configure_hub(Retry())


def test_a_location_outside_the_grammar_is_refused_by_kind_never_by_its_text() -> None:
    """A location the hub library's grammar cannot read once came back in the parser's words with the location in them, a stored value through the survey: it is a ValueError of the kind alone, as is a repository named where a file is wanted."""

    with pytest.raises(ValueError) as outside:
        hub.located("hf://datasets/example-org")

    assert str(outside.value) == "not a hub location"

    with pytest.raises(ValueError) as no_file:
        hub.HubFile("hf://datasets/example-org/example-set")

    assert str(no_file.value) == "names no file in its repository"


@pytest.mark.parametrize(
    ("revision", "resolve"),
    [
        ("refs/convert/parquet", "refs%2Fconvert%2Fparquet"),
        ("refs%2Fconvert%2Fparquet", "refs%2Fconvert%2Fparquet"),
        ("refs/pr/3", "refs%2Fpr%2F3"),
        ("feature%2Fbranch", "feature%2Fbranch"),
        ("v2", "v2"),
    ],
    ids=["convert", "convert-encoded", "pull-request", "branch-with-slash", "tag"],
)
def test_a_listed_file_opens_at_the_resolve_url_its_own_location_does(
    revision: str, resolve: str, stand_in_hub: type[StandInClient]
) -> None:
    """Whatever revision a folder names, each file it lists opens at the resolve URL the file's own location opens at, the revision quoted once by the library: a slashed branch comes back from the listing in the grammar's encoded spelling, never split."""

    stand_in_hub.pages = [
        (
            [
                {
                    "type": "file",
                    "path": "data/a.parquet",
                    "oid": "example-oid",
                    "size": 10,
                }
            ],
            None,
        )
    ]

    [entry] = hub.hub_entries(f"hf://datasets/example-org/example-set@{revision}/data")
    listed = hub.HubFile(entry.location).url
    direct = hub.HubFile(
        f"hf://datasets/example-org/example-set@{revision}/data/a.parquet"
    ).url

    assert listed == direct
    assert listed.endswith(f"/resolve/{resolve}/data/a.parquet")
    assert hub.located(entry.location).path_in_repo == "data/a.parquet"


@pytest.mark.usefixtures("stand_in_hub")
def test_a_listing_asks_the_tree_api_as_the_library_spells_it() -> None:
    """A repository's root lists under /tree/<revision> with no empty segment, a folder with a space under its quoted path, the location without an @ on the default revision, and a model repository under its own folder of the grammar."""

    StandInClient.pages = [
        ([{"type": "file", "path": "x.parquet", "oid": "example-oid", "size": 1}], None)
    ]
    [dataset] = hub.hub_entries("hf://datasets/example-org/example-set")
    StandInClient.pages = [
        ([{"type": "file", "path": "x.parquet", "oid": "example-oid", "size": 1}], None)
    ]
    [model] = hub.hub_entries("hf://example-org/example-model")
    StandInClient.pages = [
        (
            [
                {
                    "type": "file",
                    "path": "a b/x.parquet",
                    "oid": "example-oid",
                    "size": 1,
                }
            ],
            None,
        )
    ]
    [spaced] = hub.hub_entries("hf://datasets/example-org/example-set@v2/a b")

    assert [url.split("/api/", 1)[1] for url in StandInClient.urls] == [
        "datasets/example-org/example-set/tree/main?recursive=false&expand=false",
        "models/example-org/example-model/tree/main?recursive=false&expand=false",
        "datasets/example-org/example-set/tree/v2/a%20b?recursive=false&expand=false",
    ]
    assert dataset.location == "hf://datasets/example-org/example-set/x.parquet"
    assert hub.HubFile(model.location).url.endswith(
        "/example-org/example-model/resolve/main/x.parquet"
    )
    assert hub.located(spaced.location).path_in_repo == "a b/x.parquet"


@pytest.mark.usefixtures("stand_in_hub")
def test_a_recursive_listing_walks_the_tree_api_under_the_same_policy() -> None:
    """A listing asked for recursively asks the tree API for the whole subtree, page by page under the same client and policy, each nested path rendered back in the grammar: one listing hosted here, with a flag, for a source of many folders."""

    StandInClient.pages = [
        (
            [
                {"type": "directory", "path": "data/a", "oid": "example-oid"},
                {
                    "type": "file",
                    "path": "data/a/x.parquet",
                    "oid": "example-oid",
                    "size": 1,
                },
            ],
            "https://hub.example/api/next",
        ),
        (
            [
                {
                    "type": "file",
                    "path": "data/b c/y.parquet",
                    "oid": "example-oid",
                    "size": 2,
                }
            ],
            None,
        ),
    ]

    entries = hub.hub_entries(
        "hf://datasets/example-org/example-set@v2/data", recursive=True
    )

    assert StandInClient.urls[0].endswith("/tree/v2/data?recursive=true&expand=false")
    assert [(entry.location, entry.regular) for entry in entries] == [
        ("hf://datasets/example-org/example-set@v2/data/a", False),
        ("hf://datasets/example-org/example-set@v2/data/a/x.parquet", True),
        ("hf://datasets/example-org/example-set@v2/data/b c/y.parquet", True),
    ]
    assert hub.located(entries[2].location).path_in_repo == "data/b c/y.parquet"


@pytest.mark.usefixtures("stand_in_hub")
def test_folders_under_asks_the_hub_for_the_folder_alone_and_keeps_its_folders() -> (
    None
):
    """A folder's folders on the hub come from one listing of that folder and no subtree, its files left out and each path back in the grammar, in path order.

    A folder the hub lists nothing under is refused by name, since a missing folder lists the same
    as an empty one.
    """

    StandInClient.pages = [
        (
            [
                {"type": "directory", "path": "raw/jobs/b", "oid": "example-oid"},
                {
                    "type": "file",
                    "path": "raw/jobs/x.txt",
                    "oid": "example-oid",
                    "size": 1,
                },
                {"type": "directory", "path": "raw/jobs/a", "oid": "example-oid"},
            ],
            None,
        ),
        ([], None),
    ]

    folders = folders_under(
        reading(PINNED, folders=["hf://datasets/example-org/example-set@v2/raw/jobs/"]),
        "hf://datasets/example-org/example-set@v2/raw/jobs/",
    )

    assert folders == [
        "hf://datasets/example-org/example-set@v2/raw/jobs/a",
        "hf://datasets/example-org/example-set@v2/raw/jobs/b",
    ]
    assert [url.split("/api/", 1)[1] for url in StandInClient.urls] == [
        "datasets/example-org/example-set/tree/v2/raw/jobs?recursive=false&expand=false"
    ]

    with pytest.raises(FileNotFoundError, match=r"^no folder under it$"):
        folders_under(
            reading(
                PINNED,
                folders=["hf://datasets/example-org/example-set@v2/raw/jobs/none"],
            ),
            "hf://datasets/example-org/example-set@v2/raw/jobs/none",
        )


# The stand-in hub's jobs folder for the leaderboard reader: one job, one run folder, listed page by page.
JOBS = f"{HUB_REPOSITORY}@{HUB_COMMIT}/raw/jobs"
JOB_PAGES: list[tuple[list[dict[str, object]], str | None]] = [
    ([{"type": "directory", "path": "raw/jobs/j1", "oid": "example-oid"}], None),
    ([{"type": "directory", "path": "raw/jobs/j1/r1", "oid": "example-oid"}], None),
]


@pytest.mark.parametrize(
    ("status", "failures", "kind"),
    [(403, 1, "HTTP 403"), (500, 3, "HTTP 500 after 3 attempt(s)")],
    ids=["a 403 refused at once", "a 500 past the retries"],
)
def test_a_run_folder_s_file_the_hub_refuses_or_fails_is_refused_by_row_and_status_never_by_path(
    status: int, failures: int, kind: str, stand_in_hub: type[StandInClient]
) -> None:
    """A result.json the hub answers 403, or 500 on every attempt, is one line naming the row, the file and the status, never the listed job or run folder's path: a path from a listing is a stored value."""

    stand_in_hub.pages = list(JOB_PAGES)
    columns = deepswe_leaderboard.COLUMNS
    [group] = deepswe_leaderboard.groups_of(
        reading(PINNED, folders=[JOBS]), JOBS, columns
    )
    stand_in_hub.failures_left = failures
    stand_in_hub.failure = staticmethod(lambda: status_error(status))

    with pytest.raises(ValueError) as refused:
        list(
            deepswe_leaderboard.rows_of(
                reading(PINNED, group.location), group, columns, None
            )
        )

    assert str(refused.value) == f"deepswe-leaderboard: row 1 result.json: {kind}"
    assert "/j1" not in str(refused.value)


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (PermissionError("a path"), "HTTP 403"),
        (OSError("a path"), "HTTP 500"),
        (PermissionError(13, "a message", "a path"), "Permission denied"),
    ],
    ids=["a 403 listing the job", "a 500 past the retries", "a system refusal"],
)
def test_a_job_folder_that_cannot_be_listed_is_refused_by_its_position_and_kind(
    error: OSError, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job folder whose listing the hub refuses or fails, or the system will not read, is one line naming the job by its position and the failure by its status or kind, never the folder's path."""

    if kind.startswith("HTTP"):
        error.__cause__ = status_error(int(kind.split()[1]))

    def listing(boundary: Boundary, location: str) -> list[str]:
        del boundary
        if location.rstrip("/") == JOBS:
            return [f"{JOBS}/j1"]

        raise error

    monkeypatch.setattr(deepswe_leaderboard, "folders_under", listing)

    with pytest.raises(ValueError) as refused:
        deepswe_leaderboard.groups_of(
            reading(PINNED, folders=[JOBS]), JOBS, deepswe_leaderboard.COLUMNS
        )

    assert str(refused.value) == f"deepswe-leaderboard: job 1: {kind}"


def test_a_bucket_location_is_refused_by_kind() -> None:
    """A bucket location is within the hub library's grammar and names no repository, so it is refused by its kind, the location itself left out, instead of reaching a repository URL."""

    with pytest.raises(ValueError, match=r"^not a repository on the hub: a bucket"):
        hub.located("hf://buckets/example-org/example-bucket/x.parquet")


@pytest.mark.parametrize(
    ("retries", "outcome"),
    [(0, "refused"), (1, "listed")],
    ids=["retries-0", "retries-1"],
)
def test_a_listing_goes_through_the_policy_like_a_read(
    retries: int, outcome: str, stand_in_hub: type[StandInClient]
) -> None:
    """A listing answered 503 then 200 is refused under retries 0 after one attempt and listed under retries 1 with one retry recorded: the tree API through the process's own client, page by page, never the hub library's filesystem with its own waits."""

    hub.configure_hub(Retry(retries=retries, backoff=0.0, cap=0.0))
    stand_in_hub.failures_left = 1
    stand_in_hub.failure = staticmethod(lambda: status_error(503))
    stand_in_hub.pages = [
        (
            [
                {
                    "type": "file",
                    "path": "data/a.parquet",
                    "oid": "example-oid",
                    "size": 10,
                }
            ],
            "https://hub.example/api/next",
        ),
        (
            [
                {"type": "directory", "path": "data/sub", "oid": "example-oid"},
                {
                    "type": "file",
                    "path": "data/b.parquet",
                    "oid": "example-oid",
                    "size": 20,
                },
            ],
            None,
        ),
    ]
    folder = "hf://datasets/example-org/example-set@refs/convert/parquet/data"
    before = hub.hub_cost().retried

    if outcome == "refused":
        with pytest.raises(OSError, match=r"HTTP 503 after 1 attempt") as failed:
            hub.hub_entries(folder)
        assert folder in str(failed.value)
        assert hub.hub_cost().retried == before
        return

    entries = hub.hub_entries(folder)

    assert hub.hub_cost().retried - before == 1
    assert [(entry.location, entry.regular, entry.size) for entry in entries] == [
        (
            "hf://datasets/example-org/example-set@refs/convert/parquet/data/a.parquet",
            True,
            10,
        ),
        (
            "hf://datasets/example-org/example-set@refs/convert/parquet/data/sub",
            False,
            0,
        ),
        (
            "hf://datasets/example-org/example-set@refs/convert/parquet/data/b.parquet",
            True,
            20,
        ),
    ]


@pytest.mark.parametrize(
    "failure",
    [
        lambda: status_error(429),
        lambda: status_error(502),
        lambda: httpx2.ConnectError("refused"),
    ],
    ids=["429", "502", "transport"],
)
@pytest.mark.usefixtures("stand_in_hub")
def test_a_hub_read_that_fails_twice_then_serves_is_retried_and_counted(
    failure: Callable[[], Exception],
) -> None:
    """Two failures within the retries are two retries recorded and a whole read, on a rate limit, a server failure and a transport failure alike, and a later read is charged no earlier read's retries."""

    columns = ISSUES.columns
    StandInClient.failures_left = 2
    StandInClient.failure = staticmethod(failure)
    before = hub.hub_cost().retried

    groups = parquet.row_groups(reading(PINNED, HUB_LOCATION), HUB_LOCATION, columns)
    after_footer = hub.hub_cost().retried
    rows = [
        row
        for group in groups
        for row in parquet.rows_of(
            reading(PINNED, group.location), group, columns, None
        )
    ]

    assert [group.rows for group in groups] == [2, 2, 2]
    assert after_footer - before == 2
    assert hub.hub_cost().retried == after_footer
    assert len(rows) == 6


@pytest.mark.usefixtures("stand_in_hub")
def test_bytes_delivered_before_a_mid_body_failure_are_charged() -> None:
    """A read that delivers part of a body, breaks and is tried again charges every byte the hub sent, the partial body and the whole one, so bytes_read is every range answer's bytes as the funnel promises.

    The one retry is recorded and the rows come whole.
    """

    columns = ISSUES.columns
    StandInResponse.mid_body_failures_left = 1
    fetched_before, retries_before = (
        hub.hub_cost().fetched,
        hub.hub_cost().retried,
    )

    groups = parquet.row_groups(reading(PINNED, HUB_LOCATION), HUB_LOCATION, columns)
    rows = [
        row
        for group in groups
        for row in parquet.rows_of(
            reading(PINNED, group.location), group, columns, None
        )
    ]

    delivered = sum(response.delivered for response in StandInClient.responses)
    broken = [
        response
        for response in StandInClient.responses
        if response.delivered < len(response.body)
    ]
    assert len(broken) == 1 and 0 < broken[0].delivered < len(broken[0].body)
    assert hub.hub_cost().fetched - fetched_before == delivered
    assert hub.hub_cost().retried - retries_before == 1
    assert len(rows) == 6


@pytest.mark.usefixtures("stand_in_hub")
def test_each_group_is_charged_its_own_retries_across_one_worker() -> None:
    """A worker that reads several groups charges each the retries and the bytes made for it alone, one failure on the first read one retry on the first and none on the second, the bytes the hub served, and its waits come from its own generator."""

    source = replace(
        ISSUES, entries=(FileEntry(path=HUB_LOCATION),), replacements=SCAFFOLD
    )
    boundary = Boundary.of(source)
    groups = parquet.row_groups(boundary, HUB_LOCATION, source.columns)
    carried = replace(NO_WAIT, uniform=zero_wait)
    works = [
        Work(
            source,
            boundary.ticket_of(1, group),
            None,
            WORDS,
            SCAFFOLD,
            (),
            carried,
            0,
            0,
        )
        for group in groups[:2]
    ]
    StandInClient.failures_left = 1
    StandInClient.failure = staticmethod(lambda: status_error(429))
    served_before = sum(len(response.body) for response in StandInClient.responses)

    dones = [read_group(work) for work in works]

    served = (
        sum(len(response.body) for response in StandInClient.responses) - served_before
    )
    assert [done.cost.retried for done in dones] == [1, 0]
    assert all(done.cost.fetched > 0 for done in dones)
    assert sum(done.cost.fetched for done in dones) == served
    assert hub.HUB.retry.uniform is random.uniform

    before = hub.hub_cost().fetched
    hub.charge_fetched(1234)
    assert hub.hub_cost().fetched - before == 1234


@pytest.mark.usefixtures("stand_in_hub")
def test_a_hub_read_that_fails_past_the_retries_says_the_attempts_and_never_the_url() -> (
    None
):
    """Three failures against two retries end the read as an OSError saying the status and the three attempts, never the location, a stored value through the boundary, nor the signed URL the hub redirected to."""

    StandInClient.failures_left = 3
    StandInClient.failure = staticmethod(lambda: status_error(503))

    with pytest.raises(OSError, match=r"^HTTP 503 after 3 attempt") as failed:
        parquet.row_groups(reading(PINNED, HUB_LOCATION), HUB_LOCATION, ISSUES.columns)

    assert HUB_LOCATION not in str(failed.value)
    assert "Signature" not in str(failed.value)
    assert "cdn.example.test" not in str(failed.value)


@pytest.mark.parametrize(
    ("status", "kind"),
    [(401, PermissionError), (403, PermissionError), (404, FileNotFoundError)],
    ids=["401", "403", "404"],
)
@pytest.mark.usefixtures("stand_in_hub")
def test_a_denial_is_refused_at_once_with_its_status(
    status: int, kind: type[OSError]
) -> None:
    """No token, no right and no such file are not retried and not mislabeled: each is its own OSError naming the status, after one attempt, the size probe included."""

    StandInClient.failures_left = 5
    StandInClient.failure = staticmethod(lambda: status_error(status))
    before = hub.hub_cost().retried

    with pytest.raises(kind, match=f"HTTP {status}"):
        parquet.row_groups(reading(PINNED, HUB_LOCATION), HUB_LOCATION, ISSUES.columns)

    assert hub.hub_cost().retried == before


@pytest.mark.usefixtures("stand_in_hub")
def test_a_server_that_ignores_range_is_refused_unread() -> None:
    """A whole file in answer to a range request is refused before its body is read, never downloaded."""

    StandInClient.ignores_range = True

    with pytest.raises(OSError, match="HTTP 200 to a range request"):
        parquet.row_groups(reading(PINNED, HUB_LOCATION), HUB_LOCATION, ISSUES.columns)

    assert all(response.reads == 0 for response in StandInClient.responses)


@pytest.mark.usefixtures("stand_in_hub")
def test_a_short_range_answer_is_refused_not_misread() -> None:
    """A 206 shorter than the bytes asked for must end the read with the counts named, never advance the position as if the bytes had come."""

    StandInClient.short_by = 1

    with pytest.raises(OSError, match=r"bytes to a request for"):
        parquet.row_groups(reading(PINNED, HUB_LOCATION), HUB_LOCATION, ISSUES.columns)


@pytest.mark.parametrize(
    "header", ["-5", "nan", "inf", "soon"], ids=["negative", "nan", "inf", "date"]
)
def test_a_retry_after_the_sleep_cannot_take_is_ignored(header: str) -> None:
    """A negative, infinite or dated Retry-After must fall back to the policy's own wait, not reach time.sleep and end the run."""

    assert hub.seconds_of(header) is None
    assert hub.seconds_of("2.5") == 2.5


@pytest.mark.parametrize(
    ("retries", "outcome"),
    [(0, "refused"), (1, "listed")],
    ids=["retries-0", "retries-1"],
)
def test_a_pattern_over_a_hub_folder_lists_through_the_policy(
    retries: int, outcome: str, stand_in_hub: type[StandInClient]
) -> None:
    """A documents pattern is one listing of its folder under the policy, 503 then 200 refused under retries 0 and listed under retries 1 with one retry recorded, the files matching the pattern kept with their sizes, a folder and another name left out."""

    hub.configure_hub(Retry(retries=retries, backoff=0.0, cap=0.0))
    stand_in_hub.failures_left = 1
    stand_in_hub.failure = staticmethod(lambda: status_error(503))
    stand_in_hub.pages = [
        (
            [
                {
                    "type": "file",
                    "path": "data/history_1.json",
                    "oid": "example-oid",
                    "size": 10,
                },
                {"type": "directory", "path": "data/history_old", "oid": "example-oid"},
                {
                    "type": "file",
                    "path": "data/notes.json",
                    "oid": "example-oid",
                    "size": 5,
                },
                {
                    "type": "file",
                    "path": "data/history_2.json",
                    "oid": "example-oid",
                    "size": 20,
                },
            ],
            None,
        )
    ]
    pattern = "hf://datasets/example-org/example-set/data/history_*.json"
    before = hub.hub_cost().retried

    if outcome == "refused":
        with pytest.raises(OSError, match=r"^HTTP 503 after 1 attempt") as failed:
            json_files.listed(reading(PINNED, globs=[pattern]), pattern)
        assert "example-org/example-set/data" not in str(failed.value)
        assert hub.hub_cost().retried == before
        return

    assert json_files.listed(reading(PINNED, globs=[pattern]), pattern) == [
        ("hf://datasets/example-org/example-set/data/history_1.json", 10),
        ("hf://datasets/example-org/example-set/data/history_2.json", 20),
    ]
    assert hub.hub_cost().retried - before == 1


@pytest.mark.parametrize(
    ("status", "kind"),
    [(401, PermissionError), (403, PermissionError), (404, FileNotFoundError)],
    ids=["401", "403", "404"],
)
def test_a_literal_hub_file_is_sized_by_its_probe_and_a_denial_refused_by_status(
    status: int, kind: type[OSError], stand_in_hub: type[StandInClient]
) -> None:
    """A literal name is never listed, since the hub's glob answered a missing or denied file with an empty listing: its size comes from the one-byte probe, and no token, no right or no such file is its own OSError naming the status, after one attempt."""

    assert json_files.listed(reading(PINNED, HUB_LOCATION), HUB_LOCATION) == [
        (HUB_LOCATION, stand_in_hub.path.stat().st_size)
    ]

    stand_in_hub.failures_left = 5
    stand_in_hub.failure = staticmethod(lambda: status_error(status))
    before = hub.hub_cost().retried

    with pytest.raises(kind, match=f"HTTP {status}"):
        json_files.listed(reading(PINNED, HUB_LOCATION), HUB_LOCATION)

    assert hub.hub_cost().retried == before


@pytest.mark.parametrize(
    ("path", "levels", "folder"),
    [
        ("hf://datasets/org/set/traces/session.jsonl", 2, "hf://datasets/org/set"),
        (
            "hf://datasets/org/set/runs/run-1/tasks/task-1",
            2,
            "hf://datasets/org/set/runs/run-1",
        ),
        ("/tmp/staged/sub/job/run-1", 2, "/tmp/staged/sub"),
    ],
)
def test_the_folder_above_keeps_the_hub_scheme(
    path: str, levels: int, folder: str
) -> None:
    """A real run once opened hf:/datasets/... as a disk path: a path class folds the scheme's two slashes, so the folder above a unit is cut at its slashes instead."""

    assert folder_above(path, levels) == folder


class RecordingClient(StandInClient):
    """The stand-in client that also keeps every method and URL it was asked for."""

    asked: ClassVar[list[tuple[str, str]]] = []

    def stream(
        self, method: str, url: str, headers: dict[str, str]
    ) -> StandInResponse | nullcontext[httpx2.Response]:
        """The stand-in's answer, the request recorded first."""

        type(self).asked.append((method, url))
        return super().stream(method, url, headers)


@pytest.fixture
def recording_hub(
    monkeypatch: pytest.MonkeyPatch, stand_in_hub: type[StandInClient]
) -> type[RecordingClient]:
    """The stand-in hub with the recording client in the reader's place."""

    del stand_in_hub
    RecordingClient.asked = []
    monkeypatch.setattr(hub, "hub_client", RecordingClient)

    return RecordingClient


def test_a_hub_folder_is_listed_in_one_recursive_walk_and_a_missing_one_refused(
    recording_hub: type[RecordingClient],
) -> None:
    """A folder reader lists a whole subtree in one paginated tree listing, recursive, never one call per folder, and the hub's empty answer for a missing folder is refused naming the folder instead of surveying no runs."""

    recording_hub.pages = [
        (
            [
                {
                    "path": "runs/b/x.json",
                    "type": "file",
                    "size": 7,
                    "oid": "example-oid",
                },
                {
                    "path": "runs/a",
                    "type": "directory",
                    "size": 0,
                    "oid": "example-oid",
                },
            ],
            "https://hub.example.test/page-2",
        ),
        (
            [
                {
                    "path": "runs/a/y.json",
                    "type": "file",
                    "size": 3,
                    "oid": "example-oid",
                }
            ],
            None,
        ),
    ]

    listed = files_under(
        reading(PINNED, folders=["hf://datasets/example-org/example-set/runs/"]),
        "hf://datasets/example-org/example-set/runs/",
    )

    assert listed == [
        ("hf://datasets/example-org/example-set/runs/a/y.json", 3),
        ("hf://datasets/example-org/example-set/runs/b/x.json", 7),
    ]
    assert len(recording_hub.asked) == 2
    assert "recursive=true" in recording_hub.asked[0][1]
    assert recording_hub.asked[1] == ("GET", "https://hub.example.test/page-2")

    recording_hub.pages = [([], None)]
    with pytest.raises(FileNotFoundError, match=r"^no files under it$"):
        files_under(
            reading(PINNED, folders=["hf://datasets/example-org/example-set/runs"]),
            "hf://datasets/example-org/example-set/runs",
        )


def test_a_hub_file_is_fetched_by_one_get_and_a_denial_refused(
    recording_hub: type[RecordingClient],
) -> None:
    """A whole-file read is one GET of the file's own resolve URL through the process's client, its body read once, and a denial comes back as the policy's own refusal naming the location, never the URL.

    A read that breaks mid-body and is tried again charges every byte of both attempts, the partial
    body and the whole one, as the range read does: the first fold charged the joined body alone.
    """

    recording_hub.ignores_range = True
    location = "hf://datasets/example-org/example-set/runs/a/result.json"

    data = read_bytes(reading(PINNED, location), location)

    assert data == recording_hub.path.read_bytes()
    assert [response.reads for response in recording_hub.responses] == [1]
    assert recording_hub.asked == [
        (
            "GET",
            f"{huggingface_hub.constants.ENDPOINT}/datasets/example-org/example-set/resolve/main/runs/a/result.json",
        )
    ]

    StandInResponse.mid_body_failures_left = 1
    recording_hub.responses = []
    before = hub.hub_cost().fetched

    assert read_bytes(reading(PINNED, location), location) == data

    delivered = [response.delivered for response in recording_hub.responses]
    assert len(delivered) == 2 and 0 < delivered[0] < delivered[1] == len(data)
    assert hub.hub_cost().fetched - before == sum(delivered)

    recording_hub.failures_left = 1
    recording_hub.failure = staticmethod(lambda: status_error(403))
    with pytest.raises(PermissionError) as denied:
        read_bytes(reading(PINNED, location), location)

    assert str(denied.value) == "HTTP 403"
    assert SIGNED_URL not in str(denied.value)


class WholeFileServer(BaseHTTPRequestHandler):
    """A stand-in for the hub's content store on the loopback: one file served whole, 200 with its length, and every path asked kept.

    Each body is counted before it is written, so no client reads ahead of the count, for a
    whole-file GET and an archive stream checked against it.
    """

    data: ClassVar[bytes] = b""
    served: ClassVar[list[int]] = []
    asked: ClassVar[list[str]] = []

    def do_GET(self) -> None:
        """The whole file, whatever the path."""

        type(self).asked.append(self.path)
        self.send_response(200)
        self.send_header("Content-Length", str(len(type(self).data)))
        self.end_headers()
        type(self).served.append(len(type(self).data))
        self.wfile.write(type(self).data)

    def log_message(self, format: str, *args: object) -> None:
        """Nothing on stderr."""

        del format, args


@pytest.fixture
def whole_file_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[type[WholeFileServer]]:
    """The loopback server with the hub endpoint pointed there for this process, under bare_hub_shell, and the process's client remade."""

    bare_hub_shell(monkeypatch, tmp_path)
    WholeFileServer.served = []
    WholeFileServer.asked = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), WholeFileServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(huggingface_hub.constants, "ENDPOINT", endpoint)
    monkeypatch.setattr(
        huggingface_hub.constants,
        "HUGGINGFACE_CO_URL_TEMPLATE",
        endpoint + "/{repo_id}/resolve/{revision}/{filename}",
    )
    hub.CLIENTS.clear()
    try:
        yield WholeFileServer
    finally:
        hub.CLIENTS.clear()
        server.shutdown()


class TreePageServer(BaseHTTPRequestHandler):
    """A stand-in for the hub's tree API on the loopback: one page of no entries with the next link the case plants, every path asked kept, so the real client builds the next request from the link or refuses to."""

    next_link: ClassVar[str] = ""
    asked: ClassVar[list[str]] = []

    def do_GET(self) -> None:
        """An empty page with the planted next link, whatever the path."""

        type(self).asked.append(self.path)
        body = b"[]"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Link", f'<{type(self).next_link}>; rel="next"')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        """Nothing on stderr."""

        del format, args


@pytest.fixture
def tree_page_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[type[TreePageServer]]:
    """The loopback tree API with the hub endpoint pointed there for this process, under bare_hub_shell, and the process's client remade."""

    bare_hub_shell(monkeypatch, tmp_path)
    TreePageServer.asked = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), TreePageServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(
        huggingface_hub.constants, "ENDPOINT", f"http://127.0.0.1:{server.server_port}"
    )
    hub.CLIENTS.clear()
    try:
        yield TreePageServer
    finally:
        hub.CLIENTS.clear()
        server.shutdown()


@pytest.mark.parametrize(
    "next_link",
    [
        "https:/example-page?cursor=example-value",
        "https://[::1/example-page",
        "/example-page?cursor=example-value",
    ],
    ids=["no host under https", "a bracket left open", "no scheme"],
)
def test_a_next_link_outside_the_url_form_is_refused_by_its_page_never_by_its_text(
    next_link: str, tree_page_server: type[TreePageServer]
) -> None:
    """A page's next link is the hub's own value: one the client would refuse before transport is refused at the Link read, by the page that carried it, as a HubError the retry policy and the survey word, with no request built from it.

    httpx2 2.18.4 raises InvalidURL, no HTTPError, when a request is built from a host-less https URL,
    outside with_retries and failures_worded and with the URL in its words; 2.18.2 said
    UnsupportedProtocol after one attempt. The refusal chains nothing, so no traceback carries the link.
    """

    tree_page_server.next_link = next_link
    folder = "hf://datasets/example-org/example-set"

    with pytest.raises(hub.HubError) as refused:
        hub.hub_entries(folder)

    error = refused.value
    assert str(error) == f"{folder}: page 1: a next link outside the URL form"
    assert (error.location, error.kind) == (
        folder,
        "page 1: a next link outside the URL form",
    )
    assert isinstance(error, OSError)
    assert error.__cause__ is None
    assert error.__context__ is None or error.__suppress_context__
    assert all(
        word not in error.kind
        for word in ("example-page", "cursor", "example-value", "[::1")
    )
    assert len(tree_page_server.asked) == 1


def test_the_hub_token_is_the_configured_one_never_the_environment_s_nor_the_saved_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    whole_file_server: type[WholeFileServer],
) -> None:
    """The client carries the token configure_hub was handed and none otherwise, with HF_TOKEN set in the environment and the hub library's saved token file in reach.

    The reader once took HF_TOKEN implicitly, which the owner's rule for credentials forbids. The
    control shows the library alone would read that file. It runs in a bare hub shell, with the
    library's telemetry off and its endpoint a loopback recorder, which must stay unasked: with
    telemetry on, the library's header builder asks the hub for its agent registry, and no test
    reaches the network. The assertions compare and never print a bearer.
    """

    bare_hub_shell(monkeypatch, tmp_path, telemetry=False)
    saved = Path(huggingface_hub.constants.HF_TOKEN_PATH)
    saved.write_text("example-saved-token", encoding="utf-8")
    monkeypatch.setattr(
        huggingface_hub.constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False
    )
    hub.CLIENTS.clear()
    try:
        library_reads_the_file = (
            build_hf_headers().get("authorization") == "Bearer example-saved-token"
        )
        monkeypatch.setenv("HF_TOKEN", "example-environment-token")
        hub.configure_hub(NO_WAIT)
        anonymous = "authorization" not in hub.hub_client().headers
        hub.configure_hub(NO_WAIT, token="example-configured-token")
        sent = hub.hub_client().headers.get("authorization")
        configured = sent == "Bearer example-configured-token"
    finally:
        hub.configure_hub(Retry())
        hub.CLIENTS.clear()

    assert (library_reads_the_file, anonymous, configured) == (True, True, True)
    assert whole_file_server.asked == []


class EncodingServer(BaseHTTPRequestHandler):
    """A stand-in for a hub host that encodes what it serves: gzip when the request's Accept-Encoding admits it, or regardless when told so, plain otherwise, whole or by Range, every Accept-Encoding asked kept."""

    data: ClassVar[bytes] = b""
    encodes_regardless: ClassVar[bool] = False
    asked: ClassVar[list[str]] = []

    def do_GET(self) -> None:
        """The data, or the Range asked of it, gzip or plain by the request's Accept-Encoding or the switch."""

        accepted = self.headers.get("Accept-Encoding", "")
        type(self).asked.append(accepted)
        data = type(self).data
        asked_range = self.headers.get("Range")
        if asked_range is None:
            status, piece, content_range = 200, data, None
        else:
            start, end = (
                int(part) for part in asked_range.removeprefix("bytes=").split("-")
            )
            piece = data[start : end + 1]
            status, content_range = 206, f"bytes {start}-{end}/{len(data)}"
        encodes = type(self).encodes_regardless or "gzip" in accepted
        body = gzip.compress(piece) if encodes else piece
        self.send_response(status)
        if content_range is not None:
            self.send_header("Content-Range", content_range)
        if encodes:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        """Nothing on stderr."""

        del format, args


@pytest.fixture
def encoding_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[type[EncodingServer]]:
    """The encoding loopback with the hub endpoint and the resolve template pointed there for this process, under bare_hub_shell, and the process's client remade."""

    bare_hub_shell(monkeypatch, tmp_path)
    EncodingServer.data = b""
    EncodingServer.encodes_regardless = False
    EncodingServer.asked = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), EncodingServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(huggingface_hub.constants, "ENDPOINT", endpoint)
    monkeypatch.setattr(
        huggingface_hub.constants,
        "HUGGINGFACE_CO_URL_TEMPLATE",
        endpoint + "/{repo_id}/resolve/{revision}/{filename}",
    )
    hub.CLIENTS.clear()
    try:
        yield EncodingServer
    finally:
        hub.CLIENTS.clear()
        server.shutdown()


# A hand-written file as a hub host serves it, and its location on the stand-in.
ROWS = b'{"row": 1}\n{"row": 2}\n'
ROWS_LOCATION = "hf://datasets/example-org/example-set/rows.jsonl"


def test_a_file_the_hub_would_gzip_is_asked_plain_and_read_byte_for_byte(
    encoding_server: type[EncodingServer],
) -> None:
    """The survey's whole-file read and the range reader ask for identity and get the file's own bytes, hash and all, from a host that gzips under the client's default Accept-Encoding; the control shows that default brings the gzip bytes.

    Four sources stopped on `row 1 record: invalid UTF-8`: the hub's own host answers the default
    header with gzip, and iter_raw handed the encoded bytes on as the file.
    """

    encoding_server.data = ROWS
    control = httpx2.Client(headers={"accept-encoding": "gzip, deflate"})
    with control.stream("GET", hub.hub_url(ROWS_LOCATION)) as answer:
        under_default = b"".join(answer.iter_raw())
    encoding_server.asked = []

    data = read_bytes(reading(PINNED, ROWS_LOCATION), ROWS_LOCATION)
    first = hub.HubFile(ROWS_LOCATION).read(4)

    assert under_default[:2] == b"\x1f\x8b"
    assert data == ROWS
    assert hashlib.sha256(data).hexdigest() == hashlib.sha256(ROWS).hexdigest()
    assert first == ROWS[:4]
    assert set(encoding_server.asked) == {"identity"}


# Every function of hub.py that sends a request through the process's client, and what each is refused as when its answer arrives encoded: the hook's kind under the caller's place.
SITES = {
    "tree_page": "page 1: an encoded body",
    "revision_record": "an encoded body",
    "streamed": "an encoded body",
    "ranged": "an encoded range",
    "written_rest": "an encoded range",
    "fetched_raw": "an encoded body",
}


def read_site(site: str, tmp_path: Path) -> object:
    """One request through the named site against the loopback, in the form a reader of the hub makes it."""

    if site == "tree_page":
        return hub.hub_entries("hf://datasets/example-org/example-set")
    if site == "revision_record":
        return hub.commit_of(hub.located("hf://datasets/example-org/example-set@main"))
    if site == "streamed":
        return read_bytes(reading(PINNED, ROWS_LOCATION), ROWS_LOCATION)
    if site == "ranged":
        return hub.HubFile(ROWS_LOCATION)
    if site == "written_rest":
        copy = hub.Copy(
            tmp_path / "copy.jsonl",
            hub.hub_url(ROWS_LOCATION),
            HubCopy(oid="0" * 40, size=len(ROWS)),
        )
        copy.part.write_bytes(b"")
        hub.written_rest(copy, ROWS_LOCATION)
        return None

    return hub.fetched_whole(hub.hub_url(ROWS_LOCATION), ROWS_LOCATION)


def test_the_one_client_carries_the_encoding_hook_and_a_client_without_it_catches_nothing(
    encoding_server: type[EncodingServer],
) -> None:
    """Every client client_with builds, with or without a token, carries refuse_encoded as its response hook, so a request site added tomorrow is judged by construction; the controls show the hook is what judges.

    Without the hook the same encoded answer streams through with its gzip bytes; with the hook alone on
    a bare client it is refused before a byte is downloaded, as a body or, under a Range header, a range.
    """

    encoding_server.data = ROWS
    encoding_server.encodes_regardless = True
    url = hub.hub_url(ROWS_LOCATION)
    plain = {"accept-encoding": "identity"}
    anonymous = hub.client_with(None, "example-agent")
    with_token = hub.client_with("example-token", "example-agent")
    bare = httpx2.Client(headers=plain)
    hooked = httpx2.Client(
        headers=plain, event_hooks={"response": [hub.refuse_encoded]}
    )

    with bare.stream("GET", url) as unjudged:
        raw = b"".join(unjudged.iter_raw())
        passed_through = (unjudged.headers.get("content-encoding"), raw[:2])
    with pytest.raises(hub.EncodedError) as body:
        hooked.stream("GET", url).__enter__()
    with pytest.raises(hub.EncodedError) as piece:
        hooked.stream("GET", url, headers={"Range": "bytes=0-3"}).__enter__()

    assert anonymous.event_hooks["response"] == [hub.refuse_encoded]
    assert with_token.event_hooks["response"] == [hub.refuse_encoded]
    assert passed_through == ("gzip", b"\x1f\x8b")
    assert (body.value.location, body.value.kind) == (None, "an encoded body")
    assert (piece.value.location, piece.value.kind) == (None, "an encoded range")


@pytest.mark.parametrize("site", sorted(SITES), ids=sorted(SITES))
def test_an_answer_encoded_despite_identity_is_refused_by_kind_unread(
    site: str,
    encoding_server: type[EncodingServer],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A host that encodes against the identity asked is refused at each request site by the place and the kind, with no byte of the body downloaded when the client's hook judges the answer.

    The store keeps a file's own bytes, hashes them and reads ranges from them, and none of the three
    survives a transfer encoding; the line names the location and the kind, never a byte of the body.
    The two JSON sites once read the body through the client's get before a per-site check, so a
    malformed encoding surfaced as the client's own error instead of the refusal.
    """

    encoding_server.data = {
        "tree_page": b"[]",
        "revision_record": b'{"sha": "' + HUB_COMMIT.encode() + b'"}',
    }.get(site, ROWS)
    encoding_server.encodes_regardless = True
    judged: list[tuple[int, bool]] = []
    judging = hub.refuse_encoded

    def recording(response: httpx2.Response) -> None:
        judged.append((response.num_bytes_downloaded, response.is_stream_consumed))
        judging(response)

    monkeypatch.setattr(hub, "refuse_encoded", recording)

    with pytest.raises(OSError) as refused:
        read_site(site, tmp_path)

    message = str(refused.value)
    assert message.endswith(SITES[site])
    assert '"row"' not in message and HUB_COMMIT not in message
    assert "\x1f" not in message
    assert judged == [(0, False)]


def stand_in_archive(folder: Path) -> bytes:
    """A hand-written tar.gz of two small files under runs/, the shape an archived set ships in, as bytes."""

    path = folder / "runs.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name in ("a", "b"):
            data = json.dumps({"run": name}).encode("utf-8")
            info = tarfile.TarInfo(f"runs/{name}/result.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    return path.read_bytes()


def file_members(stream: IO[bytes]) -> list[str]:
    """The names of the archive's file members, the stream walked once as a tar reader does."""

    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        return [member.name for member in tar if member.isfile()]


def test_a_whole_file_get_and_an_archive_stream_charge_every_byte_fetched(
    whole_file_server: type[WholeFileServer], tmp_path: Path
) -> None:
    """Both download paths once reported zero bytes fetched while the range reader counted its own.

    The single GET of a JSON Lines file and the stream of an archive each charge the process's fetch
    count exactly what the server sent.
    """

    lines = rows_file(PINNED, "example-chats", tmp_path).read_bytes()
    whole_file_server.data = lines
    before = hub.hub_cost().fetched

    data = read_bytes(
        reading(PINNED, "hf://datasets/example-org/example-set/rows.jsonl"),
        "hf://datasets/example-org/example-set/rows.jsonl",
    )

    assert data == lines
    assert (
        hub.hub_cost().fetched - before == sum(whole_file_server.served) == len(lines)
    )

    archive = stand_in_archive(tmp_path)
    whole_file_server.data = archive
    whole_file_server.served = []
    before = hub.hub_cost().fetched

    names = reading(
        PINNED, "hf://datasets/example-org/example-set/runs.tar.gz"
    ).streamed("hf://datasets/example-org/example-set/runs.tar.gz", file_members)

    assert names == ["runs/a/result.json", "runs/b/result.json"]
    assert (
        hub.hub_cost().fetched - before == sum(whole_file_server.served) == len(archive)
    )

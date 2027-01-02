"""The hub beneath the readers: the process's client under one token and one retry policy, a file by HTTP range or whole as one GET stream, a folder's entries by the tree API, a repository's revision pinned to its commit, and the copies under the cache.

Beside the hub, the raw-file host a companion names: a GitHub repository's tree at a commit and
a file in it, each one anonymous GET under the same user agent, retry policy, cache root and
accounting, since the hub's token never goes to another host; every answer is verified whole,
the tree under its contract and a file against the tree's own hash, before it is published or
used. The one-publisher rule, every write under this package's cache in published, filled or
written_rest, is enforced by the shared write census under tests/.

Every byte is charged as it arrives.

Nothing here admits a location or words a failure by position: the boundary in declared.py does
both, and every reader reaches these primitives through it alone.
"""

import fcntl
import hashlib
import io
import math
import os
import posixpath
import re
import time
from collections.abc import Buffer, Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import count
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Protocol, Self
from urllib.parse import quote

import httpx2
from huggingface_hub import HfUri, constants, hf_hub_url, parse_hf_uri
from huggingface_hub.errors import HfUriError

from thirdviewbench.arguments import why
from thirdviewbench.contracts.code import RunCode, WheelCode
from thirdviewbench.contracts.refusal import HouseRefusal, RefusalError, refuse
from thirdviewbench.contracts.survey.hub import DiskFiles, HubCommit, HubCopy, Tree
from thirdviewbench.data.audit.call.retry import Retry
from thirdviewbench.data.survey.sources.holds import dict_hold, failed, hold
from thirdviewbench.readers.json_line import JsonLineError, loaded_json
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import is_file_at

# What a location on the hub starts with: hf://datasets/<owner>/<name>[@<revision>]/<path>, the hub library's own grammar.
HUB_PREFIX = "hf://"

# The revision a location names none of, as the hub's tree API wants it spelled.
DEFAULT_REVISION = "main"

# How the tree API is asked for a folder's entries: the folder alone or its whole subtree, each entry's size and no more.
TREE_QUERY = "recursive={recursive}&expand=false"

# How long one range request may take before it counts as a transport failure.
READ_TIMEOUT_SECONDS = 60.0

# What every hub request says it is, the program alone until a run names the code it ran under through
# configure_hub. build_hf_headers is not used: with telemetry on, its user agent asks the hub for its agent
# registry, outside the policy, the client and bytes_read, unless a copy under a day old, one in memory or
# offline mode spares it.
PROGRAM = "thirdviewbench"

# The statuses tried again beside the server's own 5xx: too many requests, and a request timeout.
RETRYABLE = frozenset({408, 429})

# The first of the server's own failures.
SERVER_ERRORS = 500


# How far down a failure's chain of causes the status is looked for.
CAUSE_DEPTH = 8

# The one response a range request may answer with: part of the file. A whole file is refused unread.
PARTIAL_CONTENT = 206

# A commit as the hub spells one, forty hex digits: a revision of this shape never moves, so it is read as itself and never resolved.
COMMIT = re.compile(r"[0-9a-f]{40}")

# Under the cache root, the hub's copies: hub/<kind>s/<repository>/<commit>/<path in the repository>, the commit the location's revision resolved to and never the ref name, which moves.
# The copies are the reader's own and not hf_hub_download's: every byte goes through the process's client under the one retry policy and the one token configure_hub was handed, and bytes_read counts it.
HUB_FOLDER = "hub"

# Beside a copy, under its name with this suffix: the sidecar, the listing's oid and size the copy was fetched under.
SIDECAR_SUFFIX = ".hub.json"

# Beside a copy, under its name with this suffix: the part a fill writes, renamed to the copy's name once whole.
PART_SUFFIX = ".part"

# Beside a copy, under its name with this suffix: the lock the process filling it holds while it writes the part.
LOCK_SUFFIX = ".lock"

# The raw-file host a companion names, beside the hub: a repository's tree at a commit is one GET of GitHub's API, recursive, and a file at a commit one GET of its raw host.
GITHUB_API = "https://api.github.com"
GITHUB_RAW = "https://raw.githubusercontent.com"
GITHUB_TREE_QUERY = "recursive=1"

# Under the cache root, beside HUB_FOLDER: github/<owner>/<name>/<commit>/<path> for a file, github/<owner>/<name>/<commit>.tree.json for the tree, each written once, since a file at a commit never changes.
GITHUB_FOLDER = "github"
TREE_SUFFIX = ".tree.json"

# The tree API's entry type that is a file, the one companion candidate, and git's mode for a symbolic link among the files: an entry the raw host serves as its target's path, never a file to read.
BLOB = "blob"
LINK_MODE = "120000"

# The one status a whole-file GET accepts, a partial answer among the others refused unread, and the encoding the raw-file host is asked for, so the raw bytes read are the bytes on the wire.
WHOLE_CONTENT = 200
IDENTITY = "identity"

# What a fetched answer is refused as: closed before its end or not the length its header promised, or a file whose bytes are not the listing's.
CUT = "cut"

# How an answer that arrives under a content encoding is refused, unread: the store keeps a file's own bytes, hashes them and reads
# ranges from them, and the tree and revision answers are parsed as sent, so every request asks for identity and an encoded answer is
# never decoded here, since a decoding would put bytes the hub never hashed under the file's name.
ENCODED_BODY = "an encoded body"
ENCODED_RANGE = "an encoded range"

# What a next link the hub answered must be before a request is built from it: a URL the client parses, with a host under a scheme it sends.
# The rest the client refuses before transport, outside the retry policy's and the survey's wording, with the link's text in its words.
SENT_SCHEMES = frozenset({"http", "https"})
OUTSIDE_URL_FORM = "a next link outside the URL form"
DIFFERS = "differs from the listing"


class HubError(OSError):
    """A failure of a hub request as this module words it, in two parts: the location it was for, None for a request that names none, and the failure's kind; a raw caller reads the two together, the boundary the kind alone."""

    def __init__(self, location: str | None, kind: str) -> None:
        """The message as `location: kind`, the kind alone with no location."""

        super().__init__(kind if location is None else f"{location}: {kind}")
        self.location = location
        self.kind = kind


class EncodedError(HubError):
    """An answer that arrived under a content encoding, refused by the client's response hook before a byte of its body was read, with no location yet: with_retries or tree_page adds the place."""

    def __init__(self, kind: str) -> None:
        """The kind alone, with no location yet."""

        super().__init__(None, kind)


class FormError(HouseRefusal, ValueError):
    """A location, a rule, a subset, a model's key or a companion outside the form a declaration takes, said by the kind alone or by its position among its kind and the kind; a ValueError, so a caller that catches one catches it."""


class HubDeniedError(HubError, PermissionError):
    """The hub refused the token or the right: a 401 or a 403."""


class HubMissingError(HubError, FileNotFoundError):
    """Nothing at the location: a 404."""


# The statuses refused at once, each as the error that says it: no token, no right, no such file. Below its
# classes, since it names them.
REFUSED: dict[int, type[HubError]] = {
    401: HubDeniedError,
    403: HubDeniedError,
    404: HubMissingError,
}


@dataclass
class HubAccess:
    """How this process talks to the hub: the retry policy, the cache root, the bearer token and the user agent, set once before any read, and what its reads cost so far."""

    retry: Retry = field(default_factory=Retry)
    cache: Path | None = None
    token: str | None = None
    user_agent: str = PROGRAM
    retried: int = 0
    fetched: int = 0
    cached: int = 0


# One per process. A worker process sets its own from the Work it was handed.
HUB = HubAccess()

# The trees verified in this process, by repository and commit: a tree at a commit never changes, so one answer serves every read of the process.
TREES: dict[tuple[str, str], Tree] = {}

dict_hold("hub trees", TREES)
# Fresh is nothing to do: the survey configures the hub itself before any read.
hold(
    "hub configuration",
    lambda: (HUB.retry, HUB.cache, HUB.token, HUB.user_agent),
    lambda found: configure_hub(*found),
    lambda: None,
)


def cost_restored(found: object) -> None:
    """The three counters set to `found`, a cost read by the hold."""

    HUB.retried, HUB.fetched, HUB.cached = found


# Fresh is zero, a worker's start: a one-worker survey's requests and bytes are charged in its funnel, never to the caller's account.
hold(
    "hub cost",
    lambda: (HUB.retried, HUB.fetched, HUB.cached),
    cost_restored,
    lambda: cost_restored((0, 0, 0)),
)


@dataclass(frozen=True)
class HubCost:
    """What hub access cost over a stretch of it: the requests tried again, the bytes fetched from the hub, and the bytes served from the cache's copies."""

    retried: int = 0
    fetched: int = 0
    cached: int = 0

    def __add__(self, other: Self) -> Self:
        """The two stretches together."""

        return type(self)(
            self.retried + other.retried,
            self.fetched + other.fetched,
            self.cached + other.cached,
        )

    def __sub__(self, before: Self) -> Self:
        """The stretch since `before`, an earlier reading of the same counters."""

        return type(self)(
            self.retried - before.retried,
            self.fetched - before.fetched,
            self.cached - before.cached,
        )


@dataclass(frozen=True)
class HubEntry:
    """One entry of a hub folder as the tree API lists it: its location in the reader's own spelling, whether it is a regular file, its oid, and a file's size in bytes."""

    location: str
    regular: bool
    oid: str
    size: int


class ChunkStream(io.RawIOBase):
    """A readable raw stream over the chunks a response yields, what gzip inflates and tarfile walks, each chunk charged to the process's fetch count as it arrives."""

    def __init__(self, chunks: Iterator[bytes]) -> None:
        """The stream over the chunks, nothing read yet."""

        self.chunks = chunks
        self.leftover = b""

    def readable(self) -> bool:
        """Always: the stream is read only."""

        return True

    def readinto(self, buffer: Buffer) -> int:
        """Fill the buffer from the next chunks, returning the bytes written, 0 at the end."""

        view = memoryview(buffer)
        while not self.leftover:
            self.leftover = next(self.chunks, b"")
            if not self.leftover:
                return 0

            charge_fetched(len(self.leftover))

        taken = min(len(view), len(self.leftover))
        view[:taken] = self.leftover[:taken]
        self.leftover = self.leftover[taken:]

        return taken


@dataclass(frozen=True)
class Copy:
    """A hub file's place under the cache: the whole file under its own name once a fill completed, and beside it the sidecar, the part a fill writes and the lock a fill holds.

    The URL is the resolve URL at the commit the file was listed at, so a fill and a resume fetch
    that commit and never the ref, and the record is what the listing says the file holds.
    """

    path: Path
    url: str
    expected: HubCopy

    @property
    def sidecar(self) -> Path:
        """The sidecar beside the copy."""

        return self.path.with_name(self.path.name + SIDECAR_SUFFIX)

    @property
    def part(self) -> Path:
        """The part a fill writes beside the copy."""

        return self.path.with_name(self.path.name + PART_SUFFIX)

    @property
    def lock(self) -> Path:
        """The lock file beside the copy."""

        return self.path.with_name(self.path.name + LOCK_SUFFIX)

    def recorded(self) -> HubCopy | None:
        """The sidecar's record, None when it is missing or malformed, which a fill then writes anew."""

        try:
            return HubCopy.model_validate_json(self.sidecar.read_bytes())
        except OSError, RefusalError:
            return None

    def is_complete(self) -> bool:
        """Whether the copy under its own name is trusted: its sidecar the listing's oid and size, and its own size the listing's."""

        return (
            self.recorded() == self.expected
            and size_of(self.path) == self.expected.size
        )

    def is_resumable(self) -> bool:
        """Whether the part can go on from where it stopped: its sidecar the listing's oid and size, and the part no longer than the file."""

        if self.recorded() != self.expected:
            return False

        have = size_of(self.part)

        return have is not None and have <= self.expected.size


def size_of(path: Path) -> int | None:
    """The size of the file at the path, None when there is none."""

    try:
        return path.stat().st_size
    except FileNotFoundError:
        return None


def agent_of(code: RunCode) -> str:
    """What every hub request of a run says it is: the program and the code it ran under as the run's records name it.

    An installed distribution's version or a clean clone's tree id; no second read of the install,
    so the reader's one boundary stays the only one.
    """

    if isinstance(code, WheelCode):
        return f"{PROGRAM}/{code.version}"

    return f"{PROGRAM}/{code.id}"


def configure_hub(
    retry: Retry,
    cache: Path | None = None,
    token: str | None = None,
    user_agent: str = PROGRAM,
) -> None:
    """Set what every hub request of this process runs under.

    The retry policy; the cache root its hub files are read from once filled, None to stream them
    by range and keep nothing; the bearer token its requests carry, None for an anonymous read;
    and the user agent, agent_of the run's code, the program alone outside a run.
    """

    HUB.retry = retry
    HUB.cache = cache
    HUB.token = token
    HUB.user_agent = user_agent


def hub_cost() -> HubCost:
    """What this process's hub access cost so far: the requests tried again, the bytes fetched from the hub, and the bytes served from the cache's copies.

    The bytes fetched count every range answer's body, the size probes and the fills included. The
    counts run on across groups, so a caller charges a group the difference across it.
    """

    return HubCost(HUB.retried, HUB.fetched, HUB.cached)


def charge_fetched(count: int) -> None:
    """Count `count` bytes fetched from the hub onto this process's total, so bytes_read has every byte.

    What HubFile does per range answer and per piece of a fill, and what a reader that fetches
    another way, a whole file in one GET or an archive stream, does for its bytes.
    """

    HUB.fetched += count


def hub_headers(token: str | None, user_agent: str) -> dict[str, str]:
    """The headers every hub request carries: the user agent, identity as the one content encoding accepted, and the token as the bearer when there is one.

    Identity, because the store keeps a file's own bytes, hashes them and reads ranges from them, and
    the tree and revision answers are parsed as sent: a transfer encoding would corrupt all three. The
    client's default asks for gzip, and the hub's own host answers it, so without this a file arrived
    encoded and iter_raw handed the encoded bytes on as the file; an answer encoded anyway is refused
    by refuse_encoded, the client's response hook. Nothing here asks the hub for anything, and no header builder of the library runs,
    so the token file its login saved stays unread. The token is placed in the header and never printed.
    """

    headers = {"user-agent": user_agent, "accept-encoding": IDENTITY}
    if token is not None:
        headers["authorization"] = f"Bearer {token}"

    return headers


def refuse_encoded(response: httpx2.Response) -> None:
    """The client's response hook: a successful answer that arrived under a content encoding is refused before a byte of its body is read, as a range under a Range header and as a body otherwise.

    One owner for every request site, those of tomorrow included: the hook runs on each answer of the
    client as its headers arrive, so no site can read or decode an encoded body first. A status that is
    no success is left to the caller's own wording, and a redirect hop is followed unjudged.

    Raises:
        EncodedError: the answer is encoded, by the kind alone; the caller adds the place.
    """

    if not response.is_success:
        return

    encoding = response.headers.get("content-encoding", IDENTITY).strip().lower()
    if encoding in ("", IDENTITY):
        return

    raise EncodedError(
        ENCODED_RANGE if "range" in response.request.headers else ENCODED_BODY
    )


# The HTTP clients of this process by token and user agent, one per pair, each its own connection pool: fresh inside a
# one-worker survey, the survey's own closed when the caller's go back.
CLIENTS: dict[tuple[str | None, str], httpx2.Client] = {}


def clients_restored(found: object) -> None:
    """The caller's clients back in CLIENTS, whatever the closes do; every client made since, the survey's own, closed first, and the closes that failed raised once the mapping is back, by holds.failed.

    Raises:
        ExceptionGroup: the ordinary failures of the closes that failed, after the mapping went back.
        BaseException: a stop raised by a close, itself, after the mapping went back, the ordinary failures as its cause.
    """

    kept = dict(found)
    failures: list[BaseException] = []
    try:
        for client in CLIENTS.values():
            if not any(client is held for held in kept.values()):
                try:
                    client.close()
                except BaseException as failure:  # noqa: BLE001
                    failures.append(failure)
    finally:
        CLIENTS.clear()
        CLIENTS.update(kept)
    failed("hub clients not closed", failures)


hold("hub clients", lambda: dict(CLIENTS), clients_restored, CLIENTS.clear)


def client_with(token: str | None, user_agent: str) -> httpx2.Client:
    """The HTTP client of this process for every hub request under the token and the user agent, one per pair and kept in CLIENTS, redirects to the hub's content store followed, hub_headers on each, refuse_encoded on each answer."""

    client = CLIENTS.get((token, user_agent))
    if client is None:
        client = CLIENTS[(token, user_agent)] = httpx2.Client(
            follow_redirects=True,
            timeout=READ_TIMEOUT_SECONDS,
            headers=hub_headers(token, user_agent),
            event_hooks={"response": [refuse_encoded]},
        )

    return client


def hub_client() -> httpx2.Client:
    """The process's client under the token and the user agent configure_hub set: what every reader's hub request goes through."""

    return client_with(HUB.token, HUB.user_agent)


def located(location: str) -> HfUri:
    """The location taken apart by the hub library's own grammar, no request made: the repository, its kind, the revision, decoded, and the path in it, empty for a repository's root.

    Raises:
        FormError: the location is no hub location, or names a bucket and no repository, each said by the kind alone.
    """

    # The grammar's own words repeat the location, a stored value: the refusal says the kind alone.
    try:
        place = parse_hf_uri(location)
    except HfUriError:
        refuse(FormError("not a hub location"))

    if not place.is_repo:
        raise FormError(f"not a repository on the hub: a {place.type} is not read here")

    return place


def spelled(place: HfUri, path: str) -> str:
    """The location of a path in the folder's repository and revision, rendered by the library's own grammar, so a revision with a slash in it comes back encoded as the grammar reads it and opens at the same resolve URL as a location written by hand."""

    return replace(place, path_in_repo=path).to_uri()


def hub_url(location: str) -> str:
    """The resolve URL of a hub file, by the library: what one GET of the whole file or a range of it asks for.

    Raises:
        ValueError: the location names no repository and file.
    """

    place = located(location)
    if not place.path_in_repo:
        raise ValueError("names no file in its repository")

    return hf_hub_url(
        place.id, place.path_in_repo, repo_type=place.type, revision=place.revision
    )


def status_of(error: BaseException) -> int | None:
    """The HTTP status behind a failure: the client's status error, or one chained under another error."""

    seen: BaseException | None = error
    for _ in range(CAUSE_DEPTH):
        if seen is None:
            return None

        if isinstance(seen, httpx2.HTTPStatusError):
            return seen.response.status_code

        seen = seen.__cause__ or seen.__context__

    return None


def seconds_of(header: str | None) -> float | None:
    """A Retry-After header as seconds: a finite number zero or more, else None, as for a date or nothing."""

    if header is None:
        return None

    try:
        value = float(header)
    except ValueError:
        return None

    if not math.isfinite(value) or value < 0:
        return None

    return value


def retry_after(error: BaseException) -> float | None:
    """The seconds the hub asked to wait, None when it sent none or sent a date."""

    seen: BaseException | None = error
    for _ in range(CAUSE_DEPTH):
        if seen is None:
            return None

        if isinstance(seen, httpx2.HTTPStatusError):
            return seconds_of(seen.response.headers.get("Retry-After"))

        seen = seen.__cause__ or seen.__context__

    return None


def retryable(error: BaseException) -> bool:
    """Whether the failure is one a later attempt may not meet: a retryable status, a server failure, or a transport failure."""

    status = status_of(error)
    if status is not None:
        return status in RETRYABLE or status >= SERVER_ERRORS

    return isinstance(error, httpx2.RequestError)


def said(error: BaseException) -> str:
    """What a failure is called in a line a user reads: its status, else its kind. Never its text, which carries the signed URL the hub redirected to."""

    status = status_of(error)
    if status is not None:
        return f"HTTP {status}"

    return type(error).__name__


def with_retries[T](call: Callable[[], T], location: str) -> T:
    """The call's result, tried again on a retryable failure up to the policy's retries, each after the hub's Retry-After or the policy's wait, both within the cap.

    A 401, 403 or 404 is refused at once as its own error naming the status. Any other failure past the
    retries is raised naming the location, the failure's status or kind, and the attempts made, never
    the URL.

    Raises:
        HubError: refused, an answer encoded, or failed past the retries.
        AssertionError: no attempt was made, which a retries count below zero alone allows.
    """

    retry = HUB.retry
    for attempt in range(1, retry.retries + 2):
        try:
            return call()
        except EncodedError as error:
            refuse(HubError(location, error.kind))
        except httpx2.HTTPError as error:
            status = status_of(error)
            if status in REFUSED:
                refuse(REFUSED[status](location, f"HTTP {status}"))

            if not retryable(error) or attempt > retry.retries:
                refuse(HubError(location, f"{said(error)} after {attempt} attempt(s)"))

            wait = retry.wait(attempt)
            asked = retry_after(error)
            if asked is not None:
                wait = min(asked, retry.cap)

            time.sleep(wait)
            HUB.retried += 1

    raise AssertionError("the loop returns or raises")


def tree_page(
    url: str, location: str, page: int
) -> tuple[list[dict[str, Any]], str | None]:
    """One page of the tree API: its entries, and the next page's URL from the Link header, None on the last.

    Streamed, so the status is judged and the client's hook judges the encoding before a byte of the
    body is read; the client's get would read and decode the body first.

    Raises:
        HubError: the page arrived encoded, by the folder and the page.
    """

    try:
        with hub_client().stream("GET", url, headers={}) as response:
            response.raise_for_status()
            response.read()
            following = response.links.get("next", {}).get("url")

            return response.json(), following
    except EncodedError as error:
        refuse(HubError(location, f"page {page}: {error.kind}"))


def admitted_link(url: str, location: str, page: int) -> str:
    """A next page's URL as the hub answered it, admitted before any request is built from it: the client parses it and it has a host under a scheme the client sends.

    The rest the client would refuse before transport as InvalidURL, no HTTPError, outside the retry
    policy's and the survey's wording, with the link's text, a value from the hub's answer, in its words.

    Raises:
        HubError: the link is outside the URL form, said by the page that carried it and never by its text.
    """

    try:
        parsed = httpx2.URL(url)
    except httpx2.InvalidURL:
        refuse(HubError(location, f"page {page}: {OUTSIDE_URL_FORM}"))

    if parsed.scheme not in SENT_SCHEMES or not parsed.host:
        raise HubError(location, f"page {page}: {OUTSIDE_URL_FORM}")

    return url


def oid_of(entry: dict[str, Any]) -> str:
    """A listed entry's content id as the tree API states it: for a file under LFS the object's oid, the content's SHA-256, else the git oid."""

    lfs = entry.get("lfs")
    if lfs is not None:
        return str(lfs["oid"])

    return str(entry["oid"])


def hub_entries(folder: str, recursive: bool = False) -> list[HubEntry]:
    """The entries under a hub folder, the direct ones or with `recursive` the whole subtree, through the process's own client under the policy, page by page: the one listing a reader may make, where the hub library's filesystem would wait on its own.

    Raises:
        ValueError: the folder is no hub location.
        OSError: the repository or folder is not there, the token is missing or refused, the hub failed past the retries, or a page's next link is outside the URL form.
    """

    place = located(folder)
    # The revision and each segment of the path quoted as the library quotes them, and no empty segment
    # for the repository's root.
    tree = f"{constants.ENDPOINT}/api/{place.type}s/{place.id}/tree/{quote(place.revision or DEFAULT_REVISION, safe='')}"
    if place.path_in_repo:
        tree = f"{tree}/{quote(place.path_in_repo, safe='/')}"

    query = TREE_QUERY.format(recursive="true" if recursive else "false")
    url = f"{tree}?{query}"
    entries = []
    for position in count(1):
        page, following = with_retries(
            partial(tree_page, url, folder, position), folder
        )
        entries.extend(
            HubEntry(
                location=spelled(place, entry["path"]),
                regular=entry["type"] == "file",
                oid=oid_of(entry),
                size=int(entry.get("size", 0)),
            )
            for entry in page
        )
        if following is None:
            break

        url = admitted_link(following, folder, position)

    return entries


def revision_record(url: str) -> dict[str, Any]:
    """The revision API's record at the URL: the commit the revision resolves to, among the repository's details.

    Streamed, as tree_page is, so the client's hook judges the encoding before the body is read.

    Raises:
        EncodedError: the record arrived encoded; with_retries adds the repository.
    """

    with hub_client().stream("GET", url, headers={}) as response:
        response.raise_for_status()
        response.read()

        return response.json()


def commit_of(repository: HfUri) -> str:
    """The commit the repository's revision resolves to: the revision itself when it is a commit, else the hub's revision API's answer under the policy, asked afresh at every call, since a ref moves and a memo would serve the commit from before the move.

    Raises:
        OSError: the repository or revision is not there, the token is missing or refused, the hub failed past the retries, or the answer names no commit.
    """

    revision = repository.revision or DEFAULT_REVISION
    if COMMIT.fullmatch(revision):
        return revision

    url = f"{constants.ENDPOINT}/api/{repository.type}s/{repository.id}/revision/{quote(revision, safe='')}"
    record = with_retries(partial(revision_record, url), repository.to_uri())
    commit = record.get("sha")
    if not isinstance(commit, str) or not commit:
        raise OSError(f"{repository.to_uri()}: no commit in the revision answer")

    return commit


# The files under each hub folder listed in this process, by the folder's location: a folder named at a commit never
# changes, so one listing serves every read of the process; fresh inside a one-worker survey, the caller's back after.
FOLDERS: dict[str, dict[str, HubEntry]] = {}

dict_hold("hub folders", FOLDERS)


def files_at(folder: str) -> dict[str, HubEntry]:
    """The files directly under a hub folder by location, listed once per process into FOLDERS, since the folder is named at a commit and never changes: what a copy under the cache is checked against, and where its oid and size come from."""

    files = FOLDERS.get(folder)
    if files is None:
        files = FOLDERS[folder] = {
            entry.location: entry for entry in hub_entries(folder) if entry.regular
        }

    return files


def at_commit(location: str) -> HfUri:
    """The location's place with its revision the commit it resolves to, by commit_of: no request for a location already at a commit.

    Raises:
        ValueError: the location is no hub location, or names a bucket and no repository.
        OSError: the revision cannot be resolved.
    """

    place = located(location)

    return replace(place, revision=commit_of(replace(place, path_in_repo="")))


def pinned_files(files: Sequence[str]) -> tuple[str, ...]:
    """The source's files as the plan carries them: under a cache each hub location at its commit, without one as given.

    Every registry location carries its commit already, so it passes through with no request made.
    A location by ref, which no source names, is resolved once per repository and ref, in a mapping
    scoped to this call and gone with it, so every file of a source is read at one commit however
    the ref moves, and nothing is remembered across surveys.
    """

    if HUB.cache is None:
        return tuple(files)

    commits: dict[HfUri, str] = {}
    pinned = []
    for location in files:
        if not location.startswith(HUB_PREFIX):
            pinned.append(location)
            continue

        place = located(location)
        repository = replace(place, path_in_repo="")
        if repository not in commits:
            commits[repository] = commit_of(repository)
        pinned.append(replace(place, revision=commits[repository]).to_uri())

    return tuple(pinned)


def revision_of(files: Sequence[str]) -> HubCommit | DiskFiles:
    """The upstream a source's files name, as funnel.json records it before a byte is read and with no request made: the one commit every hub location carries, or files on disk when none is on the hub.

    Raises:
        ValueError: a hub location names no commit, named by its place among the files, or the files mix the hub and the disk or name two commits.
    """

    revisions: set[str | None] = set()
    for place, location in enumerate(files, 1):
        if not location.startswith(HUB_PREFIX):
            revisions.add(None)
            continue

        revision = located(location).revision
        if revision is None or not COMMIT.fullmatch(revision):
            raise ValueError(
                f"the source's location {place} of {len(files)} is on the hub at no commit"
            )
        revisions.add(revision)

    if None in revisions and len(revisions) > 1:
        raise ValueError(
            f"the source's {len(files)} locations mix the hub and files on disk"
        )

    if len(revisions) != 1:
        raise ValueError(
            f"the source's {len(files)} locations are at {len(revisions)} commits, not one"
        )

    (revision,) = revisions
    if revision is None:
        return DiskFiles()

    return HubCommit(commit=revision)


def copy_of(root: Path, location: str) -> Copy:
    """Where the file's copy sits under the root, HUB_FOLDER/<kind>s/<repository>/<commit>/<path>, the resolve URL at that commit, and what the folder's listing at the commit says the file holds, so the key, the fetch and the check name one commit.

    Raises:
        ValueError: the location names no repository and file.
        FileNotFoundError: the listing at the commit has no such file, named by the location and the commit.
        OSError: the hub refused or failed past the retries.
    """

    place = at_commit(location)
    folder = spelled(place, posixpath.dirname(place.path_in_repo))
    entry = files_at(folder).get(place.to_uri())
    if entry is None:
        raise FileNotFoundError(
            f"{location}: no such file in the listing at {place.revision}"
        )

    path = (
        root
        / HUB_FOLDER
        / f"{place.type}s"
        / place.id
        / str(place.revision)
        / place.path_in_repo
    )
    url = hf_hub_url(
        place.id, place.path_in_repo, repo_type=place.type, revision=place.revision
    )

    return Copy(path, url, HubCopy(oid=entry.oid, size=entry.size))


def streamed[T](location: str, read: Callable[[IO[bytes]], T]) -> T:
    """The read's result over the whole file as one GET's body, a forward-only stream charged piece by piece as it arrives, the status checked and the encoding judged by the client's hook before a byte of the body is read.

    The stream is the wire's bytes, iter_raw, which is the file itself only because the client asked
    for identity and the hook holds the answer to it.

    Raises:
        httpx2.HTTPStatusError: a status that is no success.
        httpx2.TransportError: the stream broke; the caller's policy decides whether the whole pass is tried again.
        EncodedError: the body arrived encoded; with_retries adds the location.
    """

    with hub_client().stream("GET", hub_url(location), headers={}) as response:
        response.raise_for_status()

        return read(io.BufferedReader(ChunkStream(response.iter_raw())))


def partial_only(response: httpx2.Response) -> None:
    """Refuse an answer to a range request that is no part of the file: a status error as the client raises it, else the whole file, unread.

    Raises:
        httpx2.HTTPStatusError: a status that is no success.
        HubError: a success that is the whole file.
    """

    if response.status_code == PARTIAL_CONTENT:
        return

    response.raise_for_status()
    raise HubError(None, f"HTTP {response.status_code} to a range request")


def ranged(url: str, start: int, end: int) -> tuple[bytes, str]:
    """The bytes from start up to end by one range request, with the Content-Range the hub answered, the body read only once the answer is a plain part of the file.

    Each piece of the body is charged to the bytes fetched as it arrives, so a read that breaks mid-body
    and is tried again still counts every byte the hub sent, as the funnel promises.

    Raises:
        httpx2.HTTPStatusError: a status that is no success.
        OSError: a success that is the whole file, which is refused unread, or a part that arrived encoded, as EncodedError for with_retries to place.
    """

    with hub_client().stream(
        "GET", url, headers={"Range": f"bytes={start}-{end - 1}"}
    ) as response:
        partial_only(response)
        pieces = []
        for piece in response.iter_bytes():
            charge_fetched(len(piece))
            pieces.append(piece)

        return b"".join(pieces), response.headers.get("Content-Range", "")


def written_rest(copy: Copy, location: str) -> None:
    """Append the rest of the file to the part by one range request at the copy's commit, from the part's end to the listing's size, each piece charged to the bytes fetched as it arrives: a retry comes back here and goes on from the new end.

    Raises:
        httpx2.HTTPStatusError: a status that is no success.
        OSError: the whole file in answer, a part that arrived encoded (as EncodedError, for with_retries to place), or a write the disk refused, named with the location and the errno's words, never the part's path.
    """

    have = size_of(copy.part) or 0
    if have >= copy.expected.size:
        return

    with hub_client().stream(
        "GET", copy.url, headers={"Range": f"bytes={have}-{copy.expected.size - 1}"}
    ) as response:
        partial_only(response)
        try:
            with copy.part.open("ab") as sink:
                for piece in response.iter_bytes():
                    charge_fetched(len(piece))
                    sink.write(piece)
        except OSError as error:
            refuse(OSError(f"{location}: {why(error)}"))


def filled(copy: Copy, location: str) -> None:
    """Make the copy whole under its own name, or leave it when its sidecar and size already match the listing.

    The fetch runs under the lock, one process at a time with the others waiting on it, into the part,
    which goes on when its sidecar matches the listing and starts over otherwise, then the part is
    renamed into place, so no reader meets a part under the copy's name.

    Raises:
        OSError: the root cannot be written, named with the path, or is full, named with the location and the errno's words and the part kept, the hub refused or failed past the retries, or the part is not the listing's size once the fetch ended.
    """

    if copy.is_complete():
        return

    copy.path.parent.mkdir(parents=True, exist_ok=True)
    with copy.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if copy.is_complete():
            return

        if not copy.is_resumable():
            copy.path.unlink(missing_ok=True)
            copy.sidecar.write_text(copy.expected.model_dump_json(), encoding="utf-8")
            copy.part.write_bytes(b"")

        with_retries(partial(written_rest, copy, location), location)
        have = size_of(copy.part)
        if have != copy.expected.size:
            raise OSError(
                f"{copy.part}: {have} bytes where the listing says {copy.expected.size}"
            )

        copy.part.replace(copy.path)


class HubFile:
    """A hub file read through the process's client, each request under with_retries, so pyarrow sees whole bytes or an OSError.

    By HTTP range, or from its copy under the cache when one is set, filled whole at the first open.
    Nothing is listed for a range read.
    """

    def __init__(self, location: str) -> None:
        """The file at the location, its size from one range request, or its copy under the cache opened once filled."""

        self.location = location
        self.url = hub_url(location)
        self.copy: IO[bytes] | None = None
        if HUB.cache is None:
            self.size = with_retries(self.probed_size, location)
        else:
            copy = copy_of(HUB.cache, location)
            filled(copy, location)
            self.copy = copy.path.open("rb")
            self.size = copy.expected.size
        self.position = 0
        self.open = True

    def probed_size(self) -> int:
        """The file's size, from the Content-Range of a one-byte range request: the same request path as every read, under the same policy.

        Raises:
            HubError: the range answer carries no size.
        """

        _, content_range = ranged(self.url, 0, 1)
        total = content_range.rpartition("/")[2]
        if not total.isdigit():
            raise HubError(self.location, "no size in the range answer")

        return int(total)

    def read(self, size: int = -1) -> bytes:
        """The next `size` bytes, or the rest under -1.

        Raises:
            HubError: the bytes that came are not the count asked, by the location and the two counts.
        """

        end = self.size
        if size >= 0:
            end = min(self.size, self.position + size)
        if end <= self.position:
            return b""

        start = self.position
        if self.copy is None:
            data, _ = with_retries(lambda: ranged(self.url, start, end), self.location)
        else:
            self.copy.seek(start)
            data = self.copy.read(end - start)
            HUB.cached += len(data)
        if len(data) != end - start:
            raise HubError(
                self.location, f"{len(data)} bytes to a request for {end - start}"
            )

        self.position = end

        return data

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        """Move to the offset, from the start, the position or the end."""

        if whence == os.SEEK_SET:
            self.position = offset
        elif whence == os.SEEK_CUR:
            self.position += offset
        else:
            self.position = self.size + offset

        return self.position

    def tell(self) -> int:
        """The position."""

        return self.position

    def readable(self) -> bool:
        """True: a hub file is read."""

        return True

    def seekable(self) -> bool:
        """True: a hub file is read by range."""

        return True

    def writable(self) -> bool:
        """False: a hub file is never written here."""

        return False

    def flush(self) -> None:
        """Nothing to flush on a read-only file."""

    @property
    def closed(self) -> bool:
        """Whether the file is closed."""

        return not self.open

    def close(self) -> None:
        """Close the file, and the copy it read from when there was one. The client stays, it is the process's."""

        if self.copy is not None:
            self.copy.close()
        self.open = False

    def __enter__(self) -> Self:
        """The file itself, for a with block."""

        return self

    def __exit__(self, *exception: object) -> None:
        """The file closed at the block's end, whatever ended it."""

        self.close()


class Opened(Protocol):
    """What a reader asks of an opened data file, the hub's own or the disk's: bytes by read, a position by seek, a close, and a with block."""

    def read(self, size: int = -1, /) -> bytes:
        """Up to `size` bytes from the position, the rest for -1."""
        ...

    def seek(self, offset: int, whence: int = 0, /) -> int:
        """The position moved as io does, returned."""
        ...

    def close(self) -> None:
        """The file closed."""
        ...

    def __enter__(self) -> Self:
        """The file itself, for a with block."""
        ...

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> None:
        """The file closed at the block's end."""
        ...


def opened(location: str) -> Opened:
    """The parquet file's bytes: for an hf:// location by HTTP range over the hub, or from its copy under the cache when one is set, else from disk.

    Raises:
        OSError: the file is not there, the token is missing or refused, or the hub failed past the retries.
        ValueError: the location names no repository and file.
    """

    if not location.startswith(HUB_PREFIX):
        return Path(location).open("rb")

    return HubFile(location)


def github_location(repository: str, commit: str) -> str:
    """The repository at its commit, as a failure of the raw-file host names it: no path, so no slug."""

    return f"{repository}@{commit}"


def fetched_raw(url: str) -> tuple[bytes, int | None]:
    """One anonymous GET under the process's user agent, identity encoding asked, the raw bytes read whole and each piece charged as fetched, with the length Content-Length promised when the header is present: status 200 alone.

    Raises:
        httpx2.HTTPStatusError: a 4xx or 5xx status, for the retry policy to judge.
        HubError: any other status than 200, by its HTTP kind, a body that arrived encoded (as EncodedError, for with_retries to place), or a body closed before its end, as CUT; none is tried again.
    """

    client = client_with(None, HUB.user_agent)
    with client.stream("GET", url, headers={}) as response:
        response.raise_for_status()
        if response.status_code != WHOLE_CONTENT:
            raise HubError(None, f"HTTP {response.status_code}")

        pieces = []
        try:
            for piece in response.iter_raw():
                charge_fetched(len(piece))
                pieces.append(piece)
        except httpx2.RemoteProtocolError:
            refuse(HubError(None, CUT))

    promised = response.headers.get("Content-Length")

    return b"".join(pieces), int(promised) if promised and promised.isdigit() else None


def fetched_whole(url: str, location: str) -> tuple[bytes, int | None]:
    """The raw answer under the retry policy: fetched_raw's bytes and promised length, the whole GET tried again on a retryable failure.

    Raises:
        HubError: refused, failed past the retries, a status other than 200, or a body closed before its end.
    """

    return with_retries(partial(fetched_raw, url), location)


def served(copy: Path | None) -> bytes | None:
    """The copy's bytes, charged as served from the cache; None when there is no cache root or no copy."""

    if copy is None or not is_file_at(copy):
        return None

    data = copy.read_bytes()
    HUB.cached += len(data)

    return data


def published(copy: Path | None, data: bytes) -> None:
    """The one writer under the raw-file host's cache: the verified bytes into a part beside the copy under the lock, renamed into place whole; nothing without a cache root.

    Called after the parse, the contract and the hash check alone, so a refused answer leaves
    nothing on disk and the next read fetches again.
    """

    if copy is None:
        return

    copy.parent.mkdir(parents=True, exist_ok=True)
    with copy.with_name(copy.name + LOCK_SUFFIX).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        part = copy.with_name(copy.name + PART_SUFFIX)
        part.write_bytes(data)
        part.replace(copy)


def github_copy(repository: str, *tail: str) -> Path | None:
    """Where the repository's tree or one of its files sits under the cache root, github/<owner>/<name>/<tail>; None without a cache root."""

    if HUB.cache is None:
        return None

    return HUB.cache.joinpath(GITHUB_FOLDER, repository, *tail)


def tree_of(data: bytes, location: str) -> Tree:
    """The tree answer under its contract: JSON a reader can write back, then every field and entry by the contract, then not cut at the API's cap.

    Raises:
        HubError: no JSON in the answer, the answer outside the contract, said by the renderer's first line, place and kind, or the tree cut at the cap.
    """

    try:
        document = loaded_json(data)
    except JsonLineError:
        refuse(HubError(location, "no JSON in the tree answer"))

    try:
        tree = validated(document, Tree)
    except RefusalError as error:
        refuse(HubError(location, error.problems()[0]))

    if tree.truncated:
        raise HubError(location, "the tree is cut at the API's cap")

    return tree


def github_tree(repository: str, commit: str) -> Tree:
    """The repository's tree at the commit under its contract, once per process: from the copy under the cache or one recursive GET of the API, verified whole before it is published or used.

    The raw count against Content-Length when the header is present, then the JSON, then every
    field and entry by the contract, then the cap.

    Raises:
        HubError: the host refused or failed past the retries, the answer is cut, no JSON, outside the contract or cut at the API's cap, each by its kind.
    """

    key = (repository, commit)
    if key in TREES:
        return TREES[key]

    location = github_location(repository, commit)
    url = f"{GITHUB_API}/repos/{repository}/git/trees/{commit}?{GITHUB_TREE_QUERY}"
    copy = github_copy(repository, f"{commit}{TREE_SUFFIX}")
    data = served(copy)
    fetched = data is None
    if data is None:
        data, promised = fetched_whole(url, location)
        if promised is not None and promised != len(data):
            raise HubError(location, CUT)

    tree = tree_of(data, location)
    if fetched:
        published(copy, data)

    TREES[key] = tree

    return tree


def blob_sha(data: bytes) -> str:
    """The bytes' object id as git hashes a blob, SHA-1 over the word blob, the size, a NUL byte and the content: what the tree lists for a file, and what a fetched file is verified against."""

    header = f"blob {len(data)}".encode() + b"\0"

    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


def github_file(repository: str, commit: str, path: str, sha: str) -> bytes:
    """The file's bytes at the commit, from the copy under the cache or one GET of the raw host, verified against the listing's sha as git's blob hash before anything is kept or returned.

    The path's segments are encoded with the slashes kept, so a hash or a question mark in a
    name is no fragment or query.

    Raises:
        HubError: the host refused or failed past the retries, the answer is a status other than 200 or closed before its end, or the bytes differ from the listing, each by its kind.
    """

    location = github_location(repository, commit)
    url = f"{GITHUB_RAW}/{repository}/{commit}/{quote(path, safe='/')}"
    copy = github_copy(repository, commit, path)
    data = served(copy)
    fetched = data is None
    if data is None:
        data, _ = fetched_whole(url, location)

    if blob_sha(data) != sha:
        raise HubError(location, DIFFERS)

    if fetched:
        published(copy, data)

    return data

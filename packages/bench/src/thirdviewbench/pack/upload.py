"""The pack's upload action: `thirdviewbench pack upload --store DIR --repo NAME --token-env VAR --needles FILE [--kinds KINDS] [--dry-run]`, the store mirrored to the hub repository named in one commit and read back, and the parser.

The store is the repository's mirror, so the plan renames nothing: every file of the tier trees
under data/<tier> and of the run archives under runs/<tier>/<run_id> goes to the same path in
the repository --repo names, which takes every tier. The plan and the needle scan run first, the
plan module's and the needles module's, never a second copy here: an entry at the store's
boundary that is no folder of the layout, a tier missing, a file where a tier folder belongs, a
file outside the layout, a run archive short of a written file, or a needle met in a source's table
or source.yaml refuses the whole upload by place and kind, and nothing is sent. The scan's kinds
are the data action's: the identifier kinds and figure unless --kinds names others, provenance by
name alone.

The upload is the hub library's own commit API, one commit for every file, under the bearer token
held by the variable --token-env names, read from the environment and never from a file, the
library's saved login or HF_TOKEN, which the library is switched off from looking up on any path;
the token reaches the request headers and no line, record or report. Every request names the
program alone as its user agent, the storage upload's and the Xet transfer's included, and the
library's own lines, a server's warning header and a retried failure's words, reach no output. After
the commit the repository is read back at it: a planned file the commit left out, one a repository's
ignore rules covered, or one holding other bytes than the plan's, is a refusal by its place, the kind
and the commit, exit 1, and no report is written; the report, work/upload.report.json beside the
store, where the layout keeps the local workbench, follows a clean read-back alone and says what the
commit holds and never what was planned. --dry-run prints the plan, each file by its place (a
source's file by the source's position among the tier's sources, every other by its path under the
store), its size and its sha256, sends nothing and reads no variable. A hub refusal is said by the flag
and the answer's kind, the library's class and the status, never the server's words; hf_xet's refusal
of a write token comes as a bare ConnectionError, said by the flag and its kind alone.
"""

import argparse
import importlib
import logging
import re
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import NamedTuple

import httpx2
from huggingface_hub import CommitOperationAdd, HfApi, constants
from huggingface_hub import logging as hub_logging
from huggingface_hub.errors import HfHubHTTPError, HFValidationError
from huggingface_hub.hf_api import RepoFile
from huggingface_hub.utils import set_client_factory, validate_repo_id
from huggingface_hub.utils._http import default_client_factory

from thirdviewbench.arguments import (
    Commands,
    given_existing_folder,
    output_file,
    placed_at,
    token_of,
    variable_name,
)
from thirdviewbench.contracts.pack import (
    COMMIT_OID,
    CommitOid,
    UploadedFile,
    UploadedTier,
    UploadReport,
)
from thirdviewbench.contracts.refusal import CONVERSION_FAULTS, refuse
from thirdviewbench.contracts.root import TierName
from thirdviewbench.data.build.check.readers import one_line
from thirdviewbench.data.survey.sources.formats.hub import PROGRAM
from thirdviewbench.pack.data import add_needle_flags
from thirdviewbench.pack.needles import scanned, source_files
from thirdviewbench.pack.plan import (
    Planned,
    PlanRefusalError,
    failed,
    plan_line,
    planned_files,
    refused,
)
from thirdviewbench.pack.work import PackError
from thirdviewbench.readers.needles import NEEDLES, read_needles
from thirdviewbench.readers.refused import causes, why
from thirdviewbench.readers.refused import one_line as reason_line
from thirdviewbench.run.replay.store import store_record

# The report's place: the layout's local workbench beside the store, work/, and the file under it, the repository, the files as the commit holds them and the commit.
WORK_FOLDER = "work"
REPORT_FILE = "upload.report.json"
REPORT_PLACE = f"{WORK_FOLDER}/{REPORT_FILE} beside --store"

# The hub's repository kind the upload commits to.
REPOSITORY_KIND = "dataset"

# The subject of the hub commit, the tiers sent after it.
COMMIT_SUBJECT = "thirdviewbench upload"

# How --repo is refused when its text is outside the hub's id grammar, the text left out.
NO_REPOSITORY_ID = "is no repository id: owner/name of letters, digits, '-', '_' and '.', at most 96 characters"

# How a planned file is refused after the commit, by its place and the commit: left out of it, or holding other bytes than the plan's.
NOT_IN_COMMIT = "not in commit"
OTHER_BYTES = "not the planned bytes in commit"

# How the hub's answer is refused when its commit id is outside the contract's form, before any read-back or line carries it.
NO_COMMIT_ID = "the hub answered with no commit id of forty hex digits"

# Above every level the hub library logs at, so none of its lines reaches stderr while the command speaks for it.
SILENT = logging.CRITICAL + 1

# The library's progress-bar module, whose own binding of HF_HUB_DISABLE_PROGRESS_BARS its bars and its disable call read; reached by its module name, since the package attribute of that name is the tqdm class once the library's lazy export resolved it.
hub_bars = importlib.import_module("huggingface_hub.utils.tqdm")


class Sent(NamedTuple):
    """What the send returns: the hub's commit and each tier as the commit holds it."""

    commit: CommitOid
    tiers: list[UploadedTier]


def repository_id(text: str) -> str:
    """--repo: the hub dataset repository's id, owner/name or a bare name, under the hub library's own grammar; refused by kind alone, the text in no line.

    Raises:
        argparse.ArgumentTypeError: the text is outside the grammar.
    """

    try:
        validate_repo_id(text)
    except HFValidationError:
        refuse(argparse.ArgumentTypeError(NO_REPOSITORY_ID))

    return text


@contextmanager
def quiet_library() -> Generator[None]:
    """The hub library's own output held off stderr for the block, its level and its progress-bar switch restored after.

    Its loggers say a server's warning header and a retried failure's words, which the house says by
    kind alone through the final refusal, and its progress bars show the files' names. The bars'
    switch is the library's constant as its bar module binds it: HF_HUB_DISABLE_PROGRESS_BARS=0 in
    the environment would hold the bars open against the library's own disable call.
    """

    level = hub_logging.get_verbosity()
    bars = hub_bars.HF_HUB_DISABLE_PROGRESS_BARS
    hub_logging.set_verbosity(SILENT)
    hub_bars.HF_HUB_DISABLE_PROGRESS_BARS = True
    try:
        yield
    finally:
        hub_logging.set_verbosity(level)
        hub_bars.HF_HUB_DISABLE_PROGRESS_BARS = bars


def client_factory() -> httpx2.Client:
    """The library's default session with the program's user agent as its own: every session the library builds, the one it builds anew after a connection error included, so the storage upload names the program.

    The storage upload goes through the shared session with no headers of its own. The library's
    public entry takes any factory; its default sits in a private module and is wrapped rather than
    rebuilt, so a hook the library adds to its session tomorrow rides along.
    """

    client = default_client_factory()
    client.headers["user-agent"] = PROGRAM

    return client


def hub_client(token: str) -> HfApi:
    """The client the upload sends through: the flag's bearer and the program's user agent on every request the library makes, and no implicit credential or machine detail on any.

    The bearer and the agent sit in the client's token and in its headers alike, since the LFS
    batch, its verification and the Xet token refresh take the headers alone; the library's own
    switches turn off its implicit token lookup, HF_TOKEN and the saved login, and its telemetry,
    constants read from the environment at import with no per-client form; and every session the
    library builds comes from client_factory, the program's agent on it. hf_xet's content-store
    requests take the headers without the bearer, by the library's own hand.
    """

    constants.HF_HUB_DISABLE_TELEMETRY = True
    constants.HF_HUB_DISABLE_IMPLICIT_TOKEN = True
    set_client_factory(client_factory)
    headers = {"user-agent": PROGRAM, "authorization": f"Bearer {token}"}

    return HfApi(token=token, headers=headers)


def commit_of(client: HfApi, repository: str, plan: list[Planned]) -> CommitOid:
    """The commit holding every planned file, made through the library's own commit API, one commit for all: the hub's id of it.

    Raises:
        HfHubHTTPError: the hub refused a request.
        PackError: the hub's answer carries a commit id outside the contract's form.
        httpx2.RequestError: the hub could not be reached, or the connection broke.
    """

    operations = [
        CommitOperationAdd(path_in_repo=item.in_repository, path_or_fileobj=item.path)
        for item in plan
    ]
    tiers = ", ".join(dict.fromkeys(item.tier for item in plan))
    info = client.create_commit(
        repository,
        operations,
        commit_message=f"{COMMIT_SUBJECT}: {tiers}",
        repo_type=REPOSITORY_KIND,
    )
    if re.fullmatch(COMMIT_OID, info.oid) is None:
        raise PackError(NO_COMMIT_ID)

    return info.oid


def committed(
    client: HfApi, repository: str, commit: CommitOid, plan: list[Planned]
) -> dict[str, RepoFile]:
    """What the repository holds at the commit under the planned paths, the library's own reading, by path; a path the commit left out is absent.

    Raises:
        HfHubHTTPError: the hub refused the read-back.
    """

    entries = client.get_paths_info(
        repository,
        [item.in_repository for item in plan],
        revision=commit,
        repo_type=REPOSITORY_KIND,
    )

    return {entry.path: entry for entry in entries if isinstance(entry, RepoFile)}


def same_bytes(entry: RepoFile, item: Planned) -> bool:
    """Whether the committed entry is the planned bytes: an LFS file by its sha256 and size, a regular blob by its git blob id and size."""

    if entry.lfs is not None:
        return (entry.lfs.sha256, entry.lfs.size) == (item.sha256, item.size)

    return (entry.blob_id, entry.size) == (item.git_id, item.size)


def read_back(
    plan: list[Planned], entries: dict[str, RepoFile], commit: CommitOid
) -> tuple[list[UploadedTier], list[str]]:
    """Each planned tier as the commit holds it, its files in the plan's order, and the problems: a file left out of the commit, or holding other bytes than the plan's, by its place, the kind and the commit.

    A file is reported by the hub's size and, for an LFS file, the hub's sha256; a regular blob's
    sha256 is the plan's, which its matching blob id proves.
    """

    files: dict[TierName, list[UploadedFile]] = {}
    problems = []
    for item in plan:
        entry = entries.get(item.in_repository)
        if entry is None:
            problems.append(f"--repo: {item.place}: {NOT_IN_COMMIT} {commit}")
            continue

        if not same_bytes(entry, item):
            problems.append(f"--repo: {item.place}: {OTHER_BYTES} {commit}")
            continue

        sha256 = entry.lfs.sha256 if entry.lfs is not None else item.sha256
        files.setdefault(item.tier, []).append(
            UploadedFile(path=item.in_repository, size=entry.size, sha256=sha256)
        )
    tiers = [UploadedTier(tier=tier, files=held) for tier, held in files.items()]

    return tiers, problems


def hub_words(answer: HfHubHTTPError) -> str:
    """A hub refusal's kind as a line says it: the library's class and the status it answered with, never the server's words, which are composed over the request."""

    return f"{type(answer).__name__} (HTTP {answer.response.status_code})"


def chained_words(error: BaseException) -> str:
    """A wrapped failure's kind as a line says it: the first hub answer in its chain of causes, by the library's class and the status, else the error's own class; never a text of the chain."""

    for cause in causes(error):
        if isinstance(cause, HfHubHTTPError):
            return hub_words(cause)

    return type(error).__name__


def send(repository: str, token: str, plan: list[Planned]) -> Sent:
    """The plan sent as one commit and read back at it: the commit's id and each tier as the commit holds it.

    A hub refusal ends the run on one line, the flag and the answer's kind, exit 1; so does a
    connection error, hf_xet's refused write token among them, by its kind; a hub that cannot be
    reached, by the failure's class; a refused transfer the library wraps, the storage's PUT or its
    verification, by the hub answer's class and status read from the chain; a commit id outside
    its form, by the fixed words; a fault the library
    raises over a server's answer, the LFS batch's among them, by its class; an OS error by its kind;
    and a planned file the commit left out or holds other bytes of, one line per file under the
    flag, by the place, the kind and the commit.
    """

    try:
        with quiet_library():
            client = hub_client(token)
            commit = commit_of(client, repository, plan)
            entries = committed(client, repository, commit, plan)
    except HfHubHTTPError as answer:
        raise SystemExit(f"pack upload: --repo: {hub_words(answer)}") from answer
    except ConnectionError as transfer:
        raise SystemExit(f"pack upload: --repo: {why(transfer)}") from transfer
    except httpx2.RequestError as unreached:
        raise SystemExit(
            f"pack upload: --repo: {type(unreached).__name__}"
        ) from unreached
    except RuntimeError as wrapped:
        raise SystemExit(f"pack upload: --repo: {chained_words(wrapped)}") from wrapped
    except PackError as refusal:
        raise SystemExit(f"pack upload: --repo: {refusal}") from refusal
    except CONVERSION_FAULTS as fault:
        raise SystemExit(f"pack upload: --repo: {type(fault).__name__}") from fault
    except OSError as failure:
        failed("pack upload", failure)

    tiers, problems = read_back(plan, entries, commit)
    if problems:
        refused("pack upload", problems, f"in commit {commit} on {repository}")

    return Sent(commit, tiers)


def upload_report(
    repository: str, tiers: list[UploadedTier], commit: CommitOid
) -> UploadReport:
    """The report over the read-back: the tiers as the commit holds them, the commit, and this machine's clock in UTC to the second."""

    return UploadReport(
        repository=repository,
        tiers=tiers,
        commit=commit,
        uploaded_at=datetime.now(UTC).replace(microsecond=0).isoformat(),
    )


def run_upload(args: argparse.Namespace) -> None:
    """Mirror the store at args.store to args.repo, or print the plan under --dry-run: one line per file on stdout, then the dry run's close or the commit's line.

    The token is read first, so an unset or empty variable is the parser's usage error, exit 2,
    before any read; under --dry-run none is read and nothing is sent. Then the needle file, the
    plan and the scan, each refusing whole before any request. Exit 1 on a refusal, one line per
    problem, on a hub refusal, on an unreachable hub, on a commit that holds other than the plan,
    or on a failed read or write.
    """

    token = None
    if not args.dry_run:
        token = token_of(args.token_env, "--token-env", args.command)
    try:
        with placed_at(NEEDLES):
            needles = read_needles(args.needles, args.kinds)
        plan = planned_files(args.store)
        problems = scanned(plan, needles)
    except ValueError as refusal:
        refused("pack upload", [reason_line(refusal)], f"under {args.store.given}")
    except PlanRefusalError as refusal:
        refused("pack upload", refusal.problems, f"under {args.store.given}")
    except OSError as failure:
        failed("pack upload", failure)

    if problems:
        refused("pack upload", problems, f"under {args.store.given}")

    for item in plan:
        print(plan_line("pack upload", item))
    files = len(plan)
    total = sum(item.size for item in plan)
    if token is None:
        print(
            one_line(
                f"pack upload: dry run: {files} file(s), {total} byte(s) under {args.store.given} "
                f"would go to {args.repo}, no needle in {source_files(plan)} source file(s), nothing sent"
            )
        )
        return

    outcome = send(args.repo, token, plan)
    try:
        with placed_at(REPORT_PLACE):
            store_record(
                args.report,
                upload_report(args.repo, outcome.tiers, outcome.commit),
            )
    except OSError as failure:
        failed("pack upload", failure)

    print(
        one_line(
            f"pack upload: {files} file(s), {total} byte(s) under {args.store.given} sent to "
            f"{args.repo} as commit {outcome.commit}, the report at {REPORT_PLACE}"
        )
    )


def report_beside(args: argparse.Namespace, command: argparse.ArgumentParser) -> None:
    """The check after the parse for the report's place: work/upload.report.json beside the store, the layout's local workbench, under the output guard, so the report never lands where git would track it; refused by the flag and the guard's kind."""

    try:
        args.report = output_file(
            str(args.store.path.parent / WORK_FOLDER / REPORT_FILE)
        )
    except argparse.ArgumentTypeError as error:
        command.error(f"--store: {REPORT_PLACE}: {error}")


def add_pack_upload(actions: Commands) -> None:
    """The upload action of the pack branch: `thirdviewbench pack upload --store DIR --repo NAME --token-env VAR --needles FILE [--kinds KINDS] [--dry-run]`."""

    parser = actions.add_parser(
        "upload",
        help=(
            "the store mirrored to the private hub dataset repository named, every tier's files under data/ and every "
            "run archive under runs/ at their own paths, in one commit through the hub library's own commit API, "
            "read back at that commit, after the needle scan over every source; --dry-run prints the plan and sends nothing"
        ),
    )
    parser.add_argument(
        "--store",
        type=given_existing_folder,
        required=True,
        metavar="DIR",
        help=(
            "the store, the mirror of the hub dataset repository: data/<tier> under it for every tier and runs/<tier>/<run_id> "
            "for every archive, each file sent to its own path; the report goes to work/upload.report.json beside it"
        ),
    )
    parser.add_argument(
        "--repo",
        type=repository_id,
        required=True,
        metavar="NAME",
        help=(
            "the private hub dataset repository's id, owner/name, or a bare name under the token's own namespace, the "
            "library's grammar; it exists already and takes the token's writes; named in the lines and the "
            "report as given"
        ),
    )
    parser.add_argument(
        "--token-env",
        type=variable_name,
        required=True,
        metavar="VAR",
        help=(
            "the name of the environment variable holding the hub's write token, never the token itself: its "
            "value goes on the upload's requests and never on a command line, in a log, in the report or in an "
            "output; unset or empty, the command stops before any request; unread under --dry-run; the hub "
            "library's own saved login and HF_TOKEN are never consulted"
        ),
    )
    add_needle_flags(parser)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "print the plan, each file by its place (a source's file by the source's position, every other file "
            "by its path under the store), its size and its sha256, after the needle scan, "
            "and send nothing: no request, no report, the token's variable unread"
        ),
    )
    parser.after_parse.append(report_beside)
    parser.set_defaults(run=run_upload)

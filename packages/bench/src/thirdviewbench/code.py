"""The code this process runs under, read once at a run's start and again before its completion record, and the code paths themselves.

A clean clone reads as the tree id over its code paths, an installed distribution as its version
and content hash, and anything else is refused by kind, as is a clone with an uncommitted path
under the code paths. The code paths are the one list the layout test holds every tracked path to.
A survey's second side, the --sources-dir directory its source's module came from, reads the same
way over its one code path, itself. A command whose workers spawn from the tree on disk after its
start reads every side again before it writes its completion record and refuses a side that moved.
"""

import argparse
import importlib.metadata
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from pydantic import ValidationError

from thirdviewbench.arguments import why
from thirdviewbench.contracts.code import RunCode, TreeCode, WheelCode
from thirdviewbench.contracts.refusal import RefusalError, error_kind, refuse
from thirdviewbench.data.build.folder.hashes import folder_hash
from thirdviewbench.data.build.folder.listing import listing_of
from thirdviewbench.git import GitError, exit_kind, git, toplevel
from thirdviewbench.workers import ROOT

# The distribution's name, under which importlib.metadata finds an install, and the package folder, which a wheel's hash is over.
DISTRIBUTION = "thirdviewbench"
PACKAGE = Path(__file__).resolve().parent

# How a RECORD line of a file under the package folder starts: the path before the first comma.
PACKAGE_PREFIX = f"{DISTRIBUTION}/"

# The folder the interpreter writes bytecode into as it runs, left out of a wheel's hash.
BYTECODE_CACHE = "__pycache__"

# The paths whose content is the code a run runs under, from the repository's root, in the order
# the tree id hashes them: the package with its question sets, templates and pages and its project
# file, the workers and their package file, the repository's own tools, the two dependency sets
# with their locks, and the two files bun reads at every start, tsconfig.json for the jsx and module
# settings it applies to each worker's source, and bunfig.toml, read from the working directory,
# whose preload or loader would run inside a worker.
CODE_PATHS = (
    "packages/bench/src/thirdviewbench",
    "packages/bench/pyproject.toml",
    "packages/gateway/src",
    "packages/gateway/package.json",
    "scripts",
    "package.json",
    "bun.lock",
    "pyproject.toml",
    "uv.lock",
    "tsconfig.json",
    "bunfig.toml",
)

# Every other entry of the repository, none of it code a run runs under: the pages, the tests of
# each member and the repository's own, the bench's one-off converter, the site's empty shell, the
# gateway's test scope, the reader profiles, the hooks and the workflows, the runtime version pins
# an installer reads, and the configs of the checks, which no worker loads. The layout test holds
# every tracked path to one of the two lists, so a new entry is classified before it lands.
NOT_CODE = (
    ".bun-version",
    ".editorconfig",
    ".gitattributes",
    ".githooks",
    ".github",
    ".gitignore",
    ".gitleaks.toml",
    ".gitleaksignore",
    ".python-version",
    ".release-please-manifest.json",
    ".repo-platform.yml",
    ".typography-allow",
    ".typography-allow.local",
    ".yamllint",
    "AGENTS.md",
    "CLAUDE.md",
    "LICENSE.md",
    "README.md",
    "_typos.toml",
    "biome.json",
    "biome.local.jsonc",
    "knip.json",
    "packages/bench/scripts",
    "packages/bench/tests",
    "packages/bench/ty-baseline.json",
    "packages/gateway/bunfig.toml",
    "packages/gateway/tests",
    "packages/site",
    "profiles",
    "prompts",
    "release-please-config.json",
    "ruff.toml",
    "tests",
)

# The one code path of a --sources-dir directory: itself, resolved from inside it, so one tree reads as one id wherever it sits in its repository.
DIRECTORY_PATHS = ("./",)

# The sides of the code a command runs under, as a move refusal names them: the public tree, and for the survey the sources package the source's module came from.
PUBLIC_SIDE = "public"
SOURCES_SIDE = "sources"

# How git is asked what stands uncommitted under the code paths: every untracked file on a line of its own, whatever status.showUntrackedFiles says, and the index left unwritten.
STATUS = ("--no-optional-locks", "status", "--porcelain", "--untracked-files=all", "--")

# Why a folder that is no clean clone and no distribution is refused: no record can name it.
NEITHER = (
    "neither a clone nor an installed distribution: an unpacked archive or a source folder "
    "outside git, which no record can name"
)

# The place every refusal of the installed package names, and the one for metadata that names no version.
INSTALLED = "the installed package"
NO_VERSION = f"{INSTALLED}: no version in its metadata"


class CodeError(Exception):
    """Why the code cannot be pinned: the kind, a count at most, git's exit or an OS error's errno words; never a path from the operator's disk, a code path from the list aside."""


@contextmanager
def reading_the_package() -> Generator[None]:
    """The one boundary of every read of the installed package.

    An OSError inside, the discovery's, the RECORD's, the metadata's or the hash's, is raised
    again as a CodeError by its kind alone, a RECORD or a metadata file that is no UTF-8 as
    invalid UTF-8, and metadata the contract refuses by the problem's kind alone; never a path,
    a strerror or a value.
    """

    try:
        yield
    except OSError as error:
        refuse(CodeError(f"{INSTALLED}: {why(error)}"))
    except UnicodeDecodeError:
        refuse(CodeError(f"{INSTALLED}: invalid UTF-8"))
    except RefusalError as error:
        refuse(
            CodeError(
                f"{INSTALLED}: metadata outside the contract: {error_kind(error.error)}"
            )
        )
    except ValidationError as error:
        refuse(
            CodeError(
                f"{INSTALLED}: metadata outside the contract: {error_kind(error)}"
            )
        )


def owns_the_package(distribution: importlib.metadata.Distribution) -> bool:
    """Whether the distribution installed the package imported here.

    Its RECORD lists a file under the package folder, as a wheel's does and an editable install's
    does not, and that folder, resolved against the distribution's site, is PACKAGE, so a wheel on
    the import path beside a clone's own source owns nothing. RECORD is read as lines, each path
    before its first comma, so an empty or a malformed line is read past and never parsed.
    """

    record = distribution.read_text("RECORD") or ""
    if not any(line.startswith(PACKAGE_PREFIX) for line in record.splitlines()):
        return False

    return Path(str(distribution.locate_file(DISTRIBUTION))).resolve() == PACKAGE


def installed_distribution() -> importlib.metadata.Distribution | None:
    """The installed distribution that owns the package imported here, or None: no install, an editable install, or a wheel elsewhere on the import path than the package ran from."""

    for distribution in importlib.metadata.distributions(name=DISTRIBUTION):
        if owns_the_package(distribution):
            return distribution

    return None


def package_hash() -> str:
    """sha256 hex over the package folder as installed, every file in it but the bytecode caches.

    Raises:
        OSError: a folder under the package cannot be listed or a file in it cannot be read, the boundary's to say.
    """

    listing = listing_of(PACKAGE)
    files = [file for file in listing.files if BYTECODE_CACHE not in file.parts]

    return folder_hash(PACKAGE, files)


def version_in(distribution: importlib.metadata.Distribution) -> str | None:
    """The Version line of the distribution's metadata, None when the metadata names none or the library has none to give.

    A metadata file no reader may open is swallowed by the library's own read: 3.13 answers a
    message with no fields, and 3.15 raises its not-found error, a FileNotFoundError that
    carries no errno; both read as no version, never as the library's class name. Read with get,
    never by key: a missing Version is None on one interpreter and a KeyError on a later one.

    Raises:
        OSError: a read the system refused and the library did not swallow, the boundary's to word by its errno.
    """

    try:
        metadata = distribution.metadata
    except FileNotFoundError as error:
        if error.errno is not None:
            raise
        return None

    return metadata.get("Version")


def installed_code() -> WheelCode | None:
    """The installed distribution's code when one owns the package imported here, None when none does: its version and the hash over the package folder.

    Every read of the install, the discovery over the import path, the RECORD, the metadata and
    the hash, happens under reading_the_package(), and the distribution never leaves this block,
    so a read of it added later is written where it is in scope: inside the boundary.

    Raises:
        CodeError: a read the system refuses, by its kind; no version in the metadata; or metadata outside the contract, by the problem's kind.
    """

    with reading_the_package():
        distribution = installed_distribution()
        if distribution is None:
            return None

        version = version_in(distribution)
        if not version:
            raise CodeError(NO_VERSION)

        return WheelCode(version=version, hash=package_hash())


def uncommitted(folder: Path, paths: Sequence[str]) -> int:
    """How many paths stand uncommitted under `paths` of the clone `folder` sits in: a tracked edit or an untracked file, each one line of git's status, counted as bytes, so a name outside UTF-8 is counted and never decoded.

    Raises:
        CodeError: git could not give the status, said by its exit kind alone.
    """

    asked = git(folder, *STATUS, *paths, raw=True)
    if asked.returncode != 0:
        raise CodeError(f"the clone's status: {exit_kind(asked.returncode)}")

    return asked.stdout.count(b"\n")


def tree_id(folder: Path, paths: Sequence[str]) -> str:
    """sha256 hex over one line per path, in the list's order: the path, a space, its object id at HEAD, resolved from `folder`, and a newline; so a commit outside the paths leaves it as it is.

    Raises:
        CodeError: git could not give a path's object id, said by the path, a constant of a list, and git's exit kind.
    """

    digest = sha256()
    for path in paths:
        asked = git(folder, "rev-parse", f"HEAD:{path}")
        if asked.returncode != 0:
            raise CodeError(f"{path} at HEAD: {exit_kind(asked.returncode)}")

        digest.update(f"{path} {asked.stdout.strip()}\n".encode())

    return digest.hexdigest()


def clean_tree_code(folder: Path, paths: Sequence[str], under: str) -> TreeCode:
    """The tree code of `paths` under `folder`, once nothing stands uncommitted under them, `under` naming them in the refusal.

    Raises:
        CodeError: a tracked edit or an untracked file under a path, said by the kind and the count; or git could not answer.
    """

    count = uncommitted(folder, paths)
    if count:
        raise CodeError(
            f"dirty: {count} uncommitted path(s) {under}, a tracked edit or an "
            "untracked file; a run pins the code it ran under, so commit them or run from a "
            "clean clone"
        )

    return TreeCode(id=tree_id(folder, paths))


def tree_code() -> TreeCode:
    """The clone's tree code, once nothing stands uncommitted under its code paths.

    Raises:
        CodeError: a tracked edit or an untracked file under a code path, said by the kind and the count; or git could not answer.
    """

    return clean_tree_code(ROOT, CODE_PATHS, "under the code paths")


def directory_code(folder: Path, position: int) -> TreeCode:
    """A --sources-dir directory's tree code: the id over its one code path, itself, once nothing stands uncommitted under it.

    The directory is a clean clone or sits in one; the loader compiles its modules from their
    bytes and writes no bytecode cache under it.

    Raises:
        CodeError: the directory is outside git, git could not answer, or a tracked edit or an untracked file stands under it; said by the directory's position among the flags and the kind, never its path.
    """

    place = f"sources dir {position}"
    try:
        top = toplevel(folder)
    except GitError as error:
        refuse(CodeError(f"{place}: {exit_kind(error.returncode)}"))

    if top is None:
        raise CodeError(f"{place}: outside git, which no record can name")

    try:
        return clean_tree_code(folder, DIRECTORY_PATHS, "under the directory")
    except CodeError as error:
        refuse(CodeError(f"{place}: {error}"))


def refuse_moved(
    command: str, pinned: Mapping[str, RunCode], now: Mapping[str, RunCode]
) -> None:
    """Hold each side's code as read now to the one the command pinned at its start, in the pinned order, before the command writes its completion record.

    A worker spawned after the start imported the tree as it then stood, so a run under which a
    side moved mixed two versions, and its record is no evidence: the operator relaunches pinned.

    Raises:
        CodeError: the first side whose code differs, by the command and the side's name alone.
    """

    for side, code in pinned.items():
        if now[side] != code:
            raise CodeError(f"the code moved under the {command}: {side}")


def code_of() -> RunCode:
    """The code this process runs under: the installed distribution's when one owns the package imported here, else the clone's whose top is ROOT.

    Raises:
        CodeError: the clone is dirty, git could not answer, the installed package cannot be read or names no version, or ROOT is neither a clone's top nor a distribution.
    """

    installed = installed_code()
    if installed is not None:
        return installed

    try:
        top = toplevel(ROOT)
    except GitError as error:
        refuse(CodeError(f"the clone: {exit_kind(error.returncode)}"))

    if top is None or top.resolve() != ROOT.resolve():
        raise CodeError(NEITHER)

    return tree_code()


def pinned_code(command: argparse.ArgumentParser) -> RunCode:
    """The code read once at the run's start, before any call and before any file is written, or the command's usage error, exit 2, by the kind alone."""

    try:
        return code_of()
    except CodeError as error:
        command.error(f"{error}")

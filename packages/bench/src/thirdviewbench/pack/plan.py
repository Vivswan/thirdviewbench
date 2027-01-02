"""The upload's plan over the store: every file under store/data/<tier> the tier layout names and every file of a run archive under store/runs/<tier>/<run_id>, each by its place, its byte count and its two digests.

A file's place is what a line says of it: a source's file by the source's position among the
tier's sources and its path within the source folder, every other file by its path under the
store, which is its path in the repository and the transfer's alone; a source folder's name is
every row's source, a value, so no line carries it.

The store is the repository's mirror, so the plan renames nothing. A tier tree is listed by the
walk root check walks and held to root check's LAYOUT, the store's tables from its own registry;
a run archive holds the three files pack run writes for every run and score.yaml once scored. The
store's boundary is read first and refused alone, before any walk: every entry directly under the
store is the folder data/ or runs/, and every entry directly under those is a folder named as a
tier, anything else a problem by its place, by name where the name is the layout's and by position
otherwise, so a mistyped tier folder or a file where a folder belongs never drops an archive in
silence, and both commands hold the store to one rule. Then a tier folder missing under data/, a
file the layout does not name, a run archive short of a written file, or a store with no file to
send is a problem by place and kind, every problem of the walks gathered before the first file is
read, and the plan refuses whole. An absent table is absent from the plan. A listed name outside the store path's form is
said by its position among the tier's files, never by its text; every other listed name but a
source folder's is the tier's own structure, which a line carries. The plan reads the walk's
regular files and says nothing of links, by the owner's rule.
"""

import hashlib
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import IO, NamedTuple, NoReturn

from thirdviewbench.arguments import GivenFolder, placed_at
from thirdviewbench.contracts.pack import (
    ARCHIVE_FILES,
    DATA_FOLDER,
    RUN_ID,
    RUNS_FOLDER,
    SCORE_FILE,
    STORE_FOLDERS,
    STORE_PATH,
    StoreFolder,
    StorePath,
    StorePlace,
)
from thirdviewbench.contracts.root import TIER_NAMES, TierName
from thirdviewbench.contracts.sessions import Sha256
from thirdviewbench.contracts.store import SOURCES_FOLDER
from thirdviewbench.data.build.check.readers import one_line, pattern_of
from thirdviewbench.data.build.folder.listing import Listing, Relative, listing_of
from thirdviewbench.pack.run import NOT_A_FOLDER
from thirdviewbench.pack.work import MISSING
from thirdviewbench.readers.refused import os_words
from thirdviewbench.readers.unread import is_folder_at

# How a listed file is refused: outside the layout, or a name outside the store path's form, the last by its position among the tier's files.
NOT_IN_LAYOUT = "not in the layout"
OUTSIDE_FORM = "a name outside the store path's form"

# How an entry at the store's boundary is refused, by its position: directly under the store, anything but data/ and runs/; directly under either, anything not named as a tier.
NOT_A_STORE_FOLDER = "not a store folder, data or runs"
NOT_A_TIER_FOLDER = "not a tier folder"

# How a store with no file of the layout under it is refused: there is nothing to send.
NOTHING_TO_SEND = "holds no file of the layout"

# The files every written run archive holds: score.yaml alone is absent while the run is unscored.
WRITTEN_ARCHIVE = tuple(name for name in ARCHIVE_FILES if name != SCORE_FILE)

# The chunk a file's digests read it by.
CHUNK = 1 << 20

# The store path's form, the contract's own grammar, so a listed name is held to it before any line carries it.
STORE_FORM = re.compile(STORE_PATH)


class Planned(NamedTuple):
    """One file of the plan: its tier, the store folder and the path within the tier it was listed under, its path on disk, which no line names, its path under the store, its place, its size, its sha256 and its git blob id.

    The path under the store is the file's path in the repository, the transfer's alone; the
    place is what every line names the file by.
    """

    tier: TierName
    folder: StoreFolder
    relative: Relative
    path: Path
    in_repository: StorePath
    place: StorePlace
    size: int
    sha256: Sha256
    git_id: str


class Listed(NamedTuple):
    """One listed entry within the store path's form, before it is read: its tier, its store folder, its path within the tier, its path under the store, which the transfer takes, and its place, which a line carries."""

    tier: TierName
    folder: StoreFolder
    relative: Relative
    in_repository: StorePath
    place: StorePlace


@dataclass(frozen=True)
class Sources:
    """The source folders of one tier listing, in the listing's order: a line names a source by its position among them, never by its name."""

    folders: list[Relative]

    def position_of(self, relative: Relative) -> int | None:
        """The position, from one, of the source folder `relative` sits under; None for a file under no source folder."""

        for position, folder in enumerate(self.folders, 1):
            if relative != folder and relative.is_relative_to(folder):
                return position

        return None

    def within(self, relative: Relative, position: int) -> Relative:
        """The file's path within the source folder at `position`."""

        return Relative(relative.relative_to(self.folders[position - 1]))


class PlanRefusalError(Exception):
    """What the plan or the scan refuses, one line per place with its kind and nothing from a file."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def sources_of(listing: Listing) -> Sources:
    """The source folders of a tier listing, directly under its sources folder, in the listing's order."""

    return Sources(listing.folders_matching(f"{SOURCES_FOLDER}/*"))


def place_of(
    folder: StoreFolder, tier: TierName, relative: Relative, sources: Sources
) -> StorePlace:
    """The spelling a line gives a listed file: under a source folder, the source by its position among the tier's sources and the file by its path within the folder, so no line carries a source's name; elsewhere, the path under the store."""

    position = sources.position_of(relative)
    if folder == DATA_FOLDER and position is not None:
        within = sources.within(relative, position)

        return f"{folder}/{tier}/{SOURCES_FOLDER}: source {position} of {len(sources.folders)}: {within}"

    return (Path(folder) / tier / relative).as_posix()


def listed(
    folder: StoreFolder, tier: TierName, relative: Relative, sources: Sources
) -> Listed | None:
    """The listed entry with its path under the store, <folder>/<tier>/<relative>, and its place, once that path is within the store path's form; None for a name outside it, which a line says by position."""

    text = (Path(folder) / tier / relative).as_posix()
    if STORE_FORM.fullmatch(text) is None:
        return None

    return Listed(
        tier, folder, relative, text, place_of(folder, tier, relative, sources)
    )


def names_under(path: Path, place: str) -> list[str]:
    """The entry names directly under a folder, in name order, nothing followed.

    Raises:
        PlacedError: the folder cannot be listed, placed at `place`.
    """

    with placed_at(place):
        return sorted(entry.name for entry in path.iterdir())


def tier_problems(store: GivenFolder, folder: StoreFolder) -> list[str]:
    """One line per entry directly under <folder> that is no tier folder: a name outside the tier names by its position in name order, a tier name on no folder by its name.

    Raises:
        PlacedError: the folder cannot be listed or an entry probed, placed at the folder as given.
    """

    place = store.as_given(folder)
    problems = []
    for position, name in enumerate(names_under(store.path / folder, place), 1):
        if name not in TIER_NAMES:
            problems.append(f"--store: {folder}: entry {position}: {NOT_A_TIER_FOLDER}")
            continue

        tier = next(known for known in TIER_NAMES if known == name)
        with placed_at(store.as_given(f"{folder}/{tier}")):
            is_dir = is_folder_at(store.path / folder / tier)
        if not is_dir:
            problems.append(f"--store: {folder}/{tier}: {NOT_A_FOLDER}")

    return problems


def boundary_problems(store: GivenFolder) -> list[str]:
    """One line per entry at the store's boundary that is no folder of the layout: directly under the store, a name other than data or runs by its position in name order, or either name on no folder by its name; beneath them, tier_problems' lines.

    Raises:
        PlacedError: a folder cannot be listed or an entry probed, placed at the store as given or the folder under it.
    """

    problems = []
    for position, name in enumerate(names_under(store.path, store.given), 1):
        if name not in STORE_FOLDERS:
            problems.append(f"--store: entry {position}: {NOT_A_STORE_FOLDER}")
            continue

        folder = next(known for known in STORE_FOLDERS if known == name)
        with placed_at(store.as_given(folder)):
            is_dir = is_folder_at(store.path / folder)
        if not is_dir:
            problems.append(f"--store: {folder}: {NOT_A_FOLDER}")
            continue

        problems.extend(tier_problems(store, folder))

    return problems


def tier_listing(
    store: GivenFolder, folder: StoreFolder, tier: TierName
) -> tuple[Listing | None, str | None]:
    """The listing of <folder>/<tier> under the store, or why there is none: under data/, nothing there; a runs folder that is not there is neither, since a tier may have no run yet. Something there that is no folder was the boundary's to refuse.

    Raises:
        PlacedError: a probe or the walk failed, placed at the folder as given.
    """

    path = store.path / folder / tier
    with placed_at(store.as_given(f"{folder}/{tier}")):
        present = is_folder_at(path)
        listing = listing_of(path) if present else None
    if present:
        return listing, None

    if folder == DATA_FOLDER:
        return None, f"{folder}/{tier}: {MISSING}"

    return None, None


def in_archive(relative: Relative) -> bool:
    """Whether a file listed under runs/<tier> sits where a run archive's file does: <run_id>/<one of the archive's names>."""

    parts = relative.parts

    return (
        len(parts) == 2
        and RUN_ID.fullmatch(parts[0]) is not None
        and parts[1] in ARCHIVE_FILES
    )


def in_layout(folder: StoreFolder, relative: Relative) -> bool:
    """Whether a listed file is one the plan takes: under data/, one root check's layout names; under runs/, one of a run archive."""

    if folder == DATA_FOLDER:
        return pattern_of(relative) is not None

    return in_archive(relative)


def entry_problems(tier: TierName, folder: StoreFolder, listing: Listing) -> list[str]:
    """One line per file under <folder>/<tier> the plan cannot take: a name outside the store path's form by its position among the tier's files in path order, a file outside the layout by its place."""

    sources = sources_of(listing)
    problems = []
    for position, relative in enumerate(listing.files, 1):
        entry = listed(folder, tier, relative, sources)
        if entry is None:
            problems.append(f"{folder}/{tier}: entry {position}: {OUTSIDE_FORM}")
            continue

        if not in_layout(folder, relative):
            problems.append(f"{entry.place}: {NOT_IN_LAYOUT}")

    return problems


def kept_entries(tier: TierName, folder: StoreFolder, listing: Listing) -> list[Listed]:
    """The listed files under <folder>/<tier> the plan takes, in path order: every file within the store path's form that the layout names."""

    sources = sources_of(listing)
    kept = []
    for relative in listing.files:
        entry = listed(folder, tier, relative, sources)
        if entry is not None and in_layout(folder, relative):
            kept.append(entry)

    return kept


def unwritten_archives(tier: TierName, listing: Listing) -> list[str]:
    """One line per file a run archive under runs/<tier> lacks of the three pack run writes for every run, by its path under the store: a folder named as a run id holds its archive whole or is refused."""

    held = set(listing.files)
    problems = []
    for folder in listing.folders:
        if len(folder.parts) != 1 or RUN_ID.fullmatch(folder.name) is None:
            continue

        for file in WRITTEN_ARCHIVE:
            relative = Relative(folder / file)
            entry = listed(RUNS_FOLDER, tier, relative, Sources([]))
            if relative not in held and entry is not None:
                problems.append(f"{entry.place}: {MISSING}")

    return problems


def digests(handle: IO[bytes], size: int) -> tuple[str, str]:
    """The file's sha256 and its git blob id, in one pass over the open handle: the two identities the read-back names a committed file by, an LFS file by the first, a regular blob by the second.

    The blob id is git's, sha1 over `blob <size>`, a NUL and the bytes, what the library's own
    git_hash computes over bytes in memory; streamed here, since a table may not fit.
    """

    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    while chunk := handle.read(CHUNK):
        sha256.update(chunk)
        blob.update(chunk)

    return sha256.hexdigest(), blob.hexdigest()


def read_planned(store: GivenFolder, entry: Listed) -> Planned:
    """The listed file read once: its byte count and its two digests over one open handle, for the listing, the commit and the read-back.

    Raises:
        PlacedError: the file cannot be opened or read, placed at its place.
    """

    path = store.path / entry.folder / entry.tier / entry.relative
    with placed_at(entry.place), path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        sha256, git_id = digests(handle, size)

    return Planned(
        entry.tier,
        entry.folder,
        entry.relative,
        path,
        entry.in_repository,
        entry.place,
        size,
        sha256,
        git_id,
    )


def planned_files(
    store: GivenFolder, folders: tuple[StoreFolder, ...] = STORE_FOLDERS
) -> list[Planned]:
    """Every file of the plan in the commit's order: per tier, the tier tree's files in path order, then its run archives', each read once for its count and digests once the boundary is clean and the walks' problems gathered, nothing read past a refusal.

    Args:
        store: the store as given beside its path.
        folders: the store folders planned, both unless one is asked for.

    Raises:
        PlanRefusalError: an entry at the store's boundary that is no folder of the layout, a tier missing under data/, a file where a store or tier folder belongs, a file outside the layout, a name outside the store path's form,
            an archive short of a written file, or nothing to send; every problem by place and kind.
        PlacedError: a probe, a walk or a read under the store failed, placed.
    """

    boundary = boundary_problems(store)
    if boundary:
        raise PlanRefusalError(boundary)

    kept: list[Listed] = []
    problems: list[str] = []
    for tier in TIER_NAMES:
        for folder in folders:
            listing, problem = tier_listing(store, folder, tier)
            if problem is not None:
                problems.append(f"--store: {problem}")
            if listing is None:
                continue

            kept.extend(kept_entries(tier, folder, listing))
            problems.extend(entry_problems(tier, folder, listing))
            if folder == RUNS_FOLDER:
                problems.extend(unwritten_archives(tier, listing))

    if problems:
        raise PlanRefusalError(problems)

    if not kept:
        raise PlanRefusalError([f"--store: {NOTHING_TO_SEND}"])

    return [read_planned(store, item) for item in kept]


def plan_line(node: str, item: Planned) -> str:
    """One file's line under the action's name: its place, its byte count and its sha256."""

    return f"{node}: {item.place}: {item.size} byte(s), sha256 {item.sha256}"


def refused(node: str, problems: list[str], where: str) -> NoReturn:
    """End the action on what it refuses: one stderr line per problem under the action's name, the count last, a line break in a typed spelling folded to a space as root check folds it, exit 1."""

    for problem in problems:
        print(one_line(f"{node}: {problem}"), file=sys.stderr)
    print(one_line(f"{len(problems)} problem(s) {where}"), file=sys.stderr)

    raise SystemExit(1)


def failed(node: str, failure: OSError) -> NoReturn:
    """End the action on a failed read or write: one line, the place and the errno's kind, a line break in a typed spelling folded to a space, exit 1."""

    raise SystemExit(one_line(f"{node}: {os_words(failure)}")) from failure

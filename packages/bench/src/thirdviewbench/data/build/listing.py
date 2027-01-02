"""One walk of a folder, shared by the checker and the hasher so both see one tree: a folder the walk cannot list ends the walk, and a symlink is listed where it sits and never followed; and one read of a listed file, placed at its listing path."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import NewType

from thirdviewbench.arguments import placed_at
from thirdviewbench.readers.unread import is_link_at

# A path relative to the walked folder, as the listing names it: the operator's own tree, which a line names as a position and never resolves.
Relative = NewType("Relative", Path)

# A folder's or a file's name read off a Relative, its basename or stem: the operator's own tree, which a line names as a position.
Listed = NewType("Listed", str)


@dataclass(frozen=True)
class Listing:
    """What one walk found: the files, the folders, and the symlinks, each as its path relative to the walked folder, sorted by POSIX text."""

    files: list[Relative]
    folders: list[Relative]
    symlinks: list[Relative]

    def files_matching(self, pattern: str) -> list[Relative]:
        """The files the glob names."""

        return [relative for relative in self.files if relative.full_match(pattern)]

    def folders_matching(self, pattern: str) -> list[Relative]:
        """The folders the glob names."""

        return [relative for relative in self.folders if relative.full_match(pattern)]

    def under(self, prefix: Relative) -> Listing:
        """The listing with every name under the prefix and the prefix itself its first folder: a second walk named as a first's entries, in the same order."""

        return Listing(
            files=[Relative(prefix / relative) for relative in self.files],
            folders=[
                prefix,
                *(Relative(prefix / relative) for relative in self.folders),
            ],
            symlinks=[Relative(prefix / relative) for relative in self.symlinks],
        )


def refused(error: OSError) -> None:
    """A folder the walk cannot list ends the walk: an unreadable subtree must never read as empty."""

    raise error


def read_under(root: Path, relative: Relative) -> bytes:
    """The bytes of a listed file under the root, a read the system refuses placed at the file's listing path, never at the path the error names.

    Raises:
        PlacedError: the file cannot be read.
    """

    with placed_at(str(relative)):
        return (root / relative).read_bytes()


def sorted_relative(root: Path, paths: Iterable[Path]) -> list[Relative]:
    """The paths relative to the root, sorted by POSIX text."""

    return sorted(
        (Relative(path.relative_to(root)) for path in paths), key=Path.as_posix
    )


def listing_of(root: Path) -> Listing:
    """Every entry under the root, symlinks to folders included but never walked.

    Raises:
        OSError: a folder under the root cannot be listed.
    """

    found: list[tuple[Path, bool]] = []
    for folder, subfolders, names in root.walk(on_error=refused):
        found.extend((folder / name, True) for name in subfolders)
        found.extend((folder / name, False) for name in names)

    return Listing(
        files=sorted_relative(
            root,
            (
                path
                for path, is_folder in found
                if not is_folder and not is_link_at(path)
            ),
        ),
        folders=sorted_relative(
            root,
            (path for path, is_folder in found if is_folder and not is_link_at(path)),
        ),
        symlinks=sorted_relative(root, (path for path, _ in found if is_link_at(path))),
    )

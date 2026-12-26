"""One walk of a folder, shared by the checker and the hasher so both see one tree: a folder the walk cannot list ends the walk, and a symlink is listed where it sits and never followed."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Listing:
    """What one walk found: the files, the folders, and the symlinks, each as its path relative to the walked folder, sorted by POSIX text."""

    files: list[Path]
    folders: list[Path]
    symlinks: list[Path]

    def files_matching(self, pattern: str) -> list[Path]:
        """The files the glob names."""

        return [relative for relative in self.files if relative.full_match(pattern)]

    def folders_matching(self, pattern: str) -> list[Path]:
        """The folders the glob names."""

        return [relative for relative in self.folders if relative.full_match(pattern)]


def refused(error: OSError) -> None:
    """A folder the walk cannot list ends the walk: an unreadable subtree must never read as empty."""

    raise error


def sorted_relative(root: Path, paths: Iterable[Path]) -> list[Path]:
    """The paths relative to the root, sorted by POSIX text."""

    return sorted((path.relative_to(root) for path in paths), key=Path.as_posix)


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
                if not is_folder and not path.is_symlink()
            ),
        ),
        folders=sorted_relative(
            root,
            (path for path, is_folder in found if is_folder and not path.is_symlink()),
        ),
        symlinks=sorted_relative(
            root, (path for path, _ in found if path.is_symlink())
        ),
    )

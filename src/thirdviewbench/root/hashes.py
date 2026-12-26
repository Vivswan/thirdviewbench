"""The hashes a tier is named and pinned by, lowercase hex as hexdigest writes them.

A file's hash, for a pointer file or a profile, is sha256 over its bytes, what sha256sum prints. A session's
id is the first 12 hex digits of that hash, the name its file is stored under. A folder's hash, for the
calibration, is sha256 over its files in sorted relative-path order, each fed as its POSIX path, a NUL, its
byte length in decimal, a NUL, then its bytes, so no two folders feed the digest one stream.
"""

import hashlib
from collections.abc import Iterable
from pathlib import Path

from thirdviewbench.contracts.root import SESSION_ID_HEX


def file_hash(path: Path) -> str:
    """sha256 hex over the file's bytes, streamed."""

    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def session_id(path: Path) -> str:
    """The first SESSION_ID_HEX hex digits of sha256 over the file's bytes: the name a session is stored under."""

    return file_hash(path)[:SESSION_ID_HEX]


def folder_hash(folder: Path, files: Iterable[Path]) -> str:
    """sha256 hex over the given files of the folder in sorted relative-path order, path, NUL, length, NUL, bytes each.

    Args:
        folder: the folder hashed.
        files: its files as paths relative to it, from the one walk of the tier, so no second walk happens here.

    Raises:
        OSError: a file cannot be read.
    """

    digest = hashlib.sha256()
    for relative in sorted(files, key=Path.as_posix):
        path = folder / relative
        digest.update(f"{relative.as_posix()}\0{path.stat().st_size}\0".encode())
        with path.open("rb") as file:
            # file_digest streams the file in chunks into the digest it is handed, here the running one.
            hashlib.file_digest(file, lambda: digest)

    return digest.hexdigest()

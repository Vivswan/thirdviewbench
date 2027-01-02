"""The folder readers' shared half: a folder's files with their sizes or its folders alone, on the hub or on disk, and one file read whole, a .gz file inflated, each through the boundary handed in.

Each adapter that reads a set shipped as a folder of files cuts its own units over these.
"""

import gzip
import zlib
from typing import IO

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.data.survey.sources.declared import Boundary, MissingError
from thirdviewbench.data.survey.sources.records import category_of
from thirdviewbench.readers.json_text import json_value

# The suffix of a file read inflated.
GZIP = ".gz"


def folder_above(path: str, levels: int) -> str:
    """The folder `levels` above the path, cut at its slashes. A path class would fold the hub scheme's two slashes into one."""

    return path.rsplit("/", levels)[0]


def files_under(boundary: Boundary, location: str) -> list[tuple[str, int]]:
    """Every file under the folder with its size in bytes, in path order, each path in the folder's own scheme.

    Args:
        boundary: the boundary the listing and every admission go through.
        location: an hf://datasets/<repository>/<path> folder, or a folder on disk.

    Returns:
        (path, size) per file the declaration admits, subfolders walked whole.

    Raises:
        MissingError: the folder holds no file, said by the position the survey is at and the kind.
        OSError: the folder is not there, on disk or on the hub, or the hub refused or failed past the retries, each said by the position the survey is at and the kind.
    """

    files = [
        (entry.location, entry.size)
        for entry in boundary.entries_under(location, recursive=True)
        if entry.regular
    ]
    if not files:
        raise MissingError("no files under it", boundary.where)

    return [(path, size) for path, size in files if boundary.admits(path, is_file=True)]


def folders_under(boundary: Boundary, location: str) -> list[str]:
    """Every folder directly under the folder, in path order, each in the folder's own scheme: one listing of the folder itself, never of its subtree.

    Args:
        boundary: the boundary the listing and every admission go through.
        location: an hf://datasets/<repository>/<path> folder, or a folder on disk.

    Returns:
        The folders' paths, the ones the declaration's skip rules admit.

    Raises:
        MissingError: the folder holds no folder, said by the position the survey is at and the kind.
        OSError: the folder is not there, on disk or on the hub, or the hub refused or failed past the retries, each said by the position the survey is at and the kind.
    """

    folders = [
        entry.location
        for entry in boundary.entries_under(location)
        if not entry.regular
    ]
    if not folders:
        raise MissingError("no folder under it", boundary.where)

    return [folder for folder in folders if boundary.admits(folder, is_file=False)]


def whole(file: IO[bytes]) -> bytes:
    """The stream read to its end."""

    return file.read()


def read_bytes(boundary: Boundary, path: str) -> bytes:
    """The file's bytes, whole, inflated when the path ends in .gz, through the boundary: one GET on the hub under the process's retry policy, one read on disk.

    Raises:
        OSError: the file is not there, the declaration leaves it out, the token is refused, or the hub failed past the retries, each said by the position the survey is at and the kind, never the path.
        ValueError: the file is not the gzip its name says, said by the position the survey is at and the reader's own category.
    """

    data = boundary.streamed(path, whole)
    if not path.endswith(GZIP):
        return data

    try:
        return gzip.decompress(data)
    except (OSError, EOFError, zlib.error) as error:
        refuse(ValueError(boundary.worded(category_of(error))))


def read_json(boundary: Boundary, path: str) -> object:
    """The file's one JSON value through the loader, the file inflated first when it ends in .gz.

    Raises:
        ValueError: the file is no JSON under the loader's bounds, not UTF-8, or not the gzip its name says, said by the position the survey is at and the kind.
    """

    data = read_bytes(boundary, path)
    try:
        return json_value(data.decode("utf-8"))
    except ValueError as error:
        refuse(ValueError(boundary.worded(category_of(error))))

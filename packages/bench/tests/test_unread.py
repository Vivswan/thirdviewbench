"""The seam every probe of a path reads through: found_at() and its readers say a stat the system refused by the errno's words alone, and read ENOENT and ENOTDIR as nothing there.

No path in the error's text, args, repr, chain or a traceback; the filename stays an attribute,
for a handler that names a place by the path's given spelling.
"""

import errno
import os
import traceback
from collections.abc import Callable
from pathlib import Path

import pytest

from thirdviewbench.readers.refused import StatRefusedError, os_words, why
from thirdviewbench.readers.unread import (
    found_at,
    is_file_at,
    is_folder_at,
    is_link_at,
    is_there,
    stat_of,
)

# A path a planted OS error names in its strerror and filename, as a library fills them: the shape no text may carry.
PLANTED = "/planted-stat/zzToken414.part"

# The readers over found_at, each a predicate over a path.
READERS: list[Callable[[Path], bool]] = [is_there, is_folder_at, is_file_at, is_link_at]


def denying(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Path.stat raising a PermissionError with the planted path in its strerror and filename for the file `name` alone."""

    stat = Path.stat

    def denied(path: Path, **kwargs: bool) -> os.stat_result:
        if path.name == name:
            raise PermissionError(
                errno.EACCES, f"Permission denied at {PLANTED}", PLANTED
            )
        return stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)


def refused_texts(error: BaseException) -> list[str]:
    """Every text the error renders to: str, repr, its args and the formatted traceback with its chain."""

    return [
        str(error),
        repr(error),
        str(error.args),
        "".join(traceback.format_exception(error)),
    ]


def test_a_link_loop_is_refused_by_the_errnos_words_with_no_path_in_any_text(
    tmp_path: Path,
) -> None:
    """A symlink to itself ends found_at and every reader that follows links in StatRefusedError saying ELOOP's words, the path in none of its texts and no cause chained.

    The filename stays on the error for a handler that names a place by its given spelling.
    is_link_at reads the link itself and says True. pathlib read a loop as nothing there.
    """

    loop = tmp_path / "loop"
    loop.symlink_to("loop")

    with pytest.raises(StatRefusedError) as refused:
        found_at(loop)

    assert str(refused.value) == os.strerror(errno.ELOOP)
    assert (why(refused.value), os_words(refused.value)) == (str(refused.value),) * 2
    assert refused.value.filename == str(loop) and refused.value.__cause__ is None
    assert all(str(tmp_path) not in text for text in refused_texts(refused.value))
    assert is_link_at(loop) is True
    for reader in (is_there, is_folder_at, is_file_at):
        with pytest.raises(StatRefusedError, match=f"^{os.strerror(errno.ELOOP)}$"):
            reader(loop)


def test_a_denied_stat_is_refused_by_the_errnos_words_never_by_the_systems_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stat the system denies, its strerror and filename carrying a planted path as a library fills them, ends in StatRefusedError saying EACCES's words alone, the planted path in none of its texts."""

    denying(monkeypatch, "denied.jsonl")
    file = tmp_path / "denied.jsonl"

    with pytest.raises(StatRefusedError) as refused:
        is_file_at(file)

    assert str(refused.value) == os.strerror(errno.EACCES)
    assert all("zzToken414" not in text for text in refused_texts(refused.value))
    assert (refused.value.errno, refused.value.filename) == (errno.EACCES, PLANTED)


def test_a_name_past_the_name_limit_is_refused_by_the_errnos_words_never_the_path(
    tmp_path: Path,
) -> None:
    """A name past the system's name limit, 255 bytes on Linux and macOS alike, ends found_at in ENAMETOOLONG's words, the path in none of its texts: pathlib read it as nothing there.

    A resolved path past the path limit answers the same errno, and is not laid down here: a tree
    past the limit is one neither pytest nor the scratch root's sweep can remove, and one left by
    a run once ended every later run on the machine at its start.
    """

    long = tmp_path / ("n" * 256)

    with pytest.raises(StatRefusedError) as refused:
        is_folder_at(long)

    assert str(refused.value) == os.strerror(errno.ENAMETOOLONG)
    assert all(str(tmp_path) not in text for text in refused_texts(refused.value))
    assert list(tmp_path.iterdir()) == []


def test_nothing_there_reads_as_absence_and_a_folder_a_file_and_a_link_as_themselves(
    tmp_path: Path,
) -> None:
    """ENOENT and ENOTDIR are nothing there, None from found_at and False from every reader; a folder, a file and a link read as what they are, the link followed by all but is_link_at."""

    (tmp_path / "file").write_bytes(b"")
    (tmp_path / "link").symlink_to("file")
    absent = [tmp_path / "nothing", tmp_path / "file" / "under"]

    assert [found_at(path) for path in absent] == [None, None]
    assert [reader(path) for path in absent for reader in READERS] == [False] * 8
    assert [reader(tmp_path) for reader in READERS] == [True, True, False, False]
    assert [reader(tmp_path / "file") for reader in READERS] == [
        True,
        False,
        True,
        False,
    ]
    assert [reader(tmp_path / "link") for reader in READERS] == [
        True,
        False,
        True,
        True,
    ]
    assert stat_of(tmp_path / "nothing") is None


def test_a_refused_stat_with_no_errno_keeps_the_errors_class_as_its_kind_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stat refused by an error carrying no errno is said by that error's class, PermissionError, in the seam's text and through why() and os_words() alike: the seam's error carries the kind it worded."""

    stat = Path.stat

    def refusing(path: Path, **kwargs: bool) -> os.stat_result:
        if path.name == "bare":
            raise PermissionError(f"planted at {PLANTED}")
        return stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", refusing)

    with pytest.raises(StatRefusedError) as refused:
        is_there(tmp_path / "bare")

    assert (str(refused.value), why(refused.value), os_words(refused.value)) == (
        "PermissionError",
    ) * 3
    assert all("zzToken414" not in text for text in refused_texts(refused.value))


def test_a_kind_attribute_on_a_foreign_error_is_never_trusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error a library raises with an attribute named `kind`, a planted file name in it, is worded by its errno all the same, by why() and through the seam.

    The words a StatRefusedError carries are read from that class alone, never from a foreign
    attribute.
    """

    stat = Path.stat

    def refusing(path: Path, **kwargs: bool) -> os.stat_result:
        if path.name == "foreign":
            error = PermissionError(errno.EACCES, "Permission denied", str(path))
            error.kind = f"{PLANTED}/zzSavedProject"
            raise error
        return stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", refusing)
    foreign = PermissionError(errno.EACCES, "Permission denied", "/planted")
    foreign.kind = "/listed/zzSavedProject"

    with pytest.raises(StatRefusedError) as refused:
        is_there(tmp_path / "foreign")

    assert (why(foreign), os_words(foreign)) == ("Permission denied",) * 2
    assert str(refused.value) == "Permission denied"
    assert all("zzSavedProject" not in text for text in refused_texts(refused.value))

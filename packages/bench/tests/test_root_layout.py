"""thirdviewbench root check over the hand-written tiers, the walk and the layout: a fifth session row, base under baselines, symlinks, a folder the walk cannot list, the error callback, a tier beside the root, a root that is no folder.

The problems are test_root_problems.py's and the passing tiers and hashes test_root_tiers.py's.
"""

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from helpers.root import (
    BASE,
    SESSIONS,
    SIMILAR,
    SOURCE,
    SUBAGENT,
    TASK,
    clean_lines,
    message,
    placed,
    run,
    scratch_tiers,
    session_row,
    with_sessions,
)

# A fifth session a case stores beside the committed four.
FIFTH = session_row(
    "example-source",
    [message("user", "hi"), message("assistant", "hello")],
    "session-0005",
    "example-model",
    4,
)


def test_a_fifth_session_row_passes_the_check_and_is_counted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A session row written beside the committed ones, its id its content's, reads as the fifth: the check counts it in the layout's and the sessions' lines and names nothing."""

    root = scratch_tiers(tmp_path) / "public"
    with_sessions([TASK, SUBAGENT, SIMILAR, FIFTH])(root)
    expected = [
        line.replace("sessions 4", "sessions 5").replace("4 session(s)", "5 session(s)")
        for line in clean_lines(root)
    ]

    assert run([str(root)], capsys) == (0, expected, [])


def test_a_folder_where_the_base_file_would_be_is_refused_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder named base.yaml is no file the layout lists, so it passed over silently and the siblings resolved standalone; it is refused by name, and its siblings stay unresolved as under a refused base."""

    root = scratch_tiers(tmp_path) / "public"
    placed(root, BASE).unlink()
    placed(root, BASE).mkdir()

    code, _, err = run([str(root)], capsys)

    assert (code, err) == (
        1,
        [
            f"layout: {BASE}: a folder where the base file would be",
            f"1 problem(s) under {root}",
        ],
    )


def test_a_folder_named_base_under_baselines_is_refused_without_its_siblings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder named base.yaml under baselines/ once put the folder among the refused, so baselines/neutral read as unresolved for nothing: the folder is refused by name, and the files beside it stand alone as ever."""

    root = scratch_tiers(tmp_path) / "public"
    placed(root, Path("profiles/baselines/base.yaml")).mkdir()

    code, _, err = run([str(root)], capsys)

    assert (code, err) == (
        1,
        [
            "layout: profiles/baselines/base.yaml: a folder where the base file would be",
            f"1 problem(s) under {root}",
        ],
    )


def test_every_symlink_is_a_layout_problem_and_none_is_followed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A symlinked folder holding a malformed file, a link to the sessions file, and a link to nothing are each named, and nothing behind a link is read."""

    root = scratch_tiers(tmp_path) / "public"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "stray.yaml").write_bytes(b"a: b: c\n")
    (root / "extra").symlink_to(elsewhere)
    source = root / SOURCE
    (source / "link.parquet").symlink_to(root / SESSIONS)
    (source / "broken.parquet").symlink_to(source / "missing.parquet")

    assert run([str(root)], capsys) == (
        1,
        clean_lines(root),
        [
            "layout: extra: a symlink, which a tier never holds",
            f"layout: {SOURCE}/broken.parquet: a symlink, which a tier never holds",
            f"layout: {SOURCE}/link.parquet: a symlink, which a tier never holds",
            f"3 problem(s) under {root}",
        ],
    )


def test_a_walk_whose_error_callback_fires_ends_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same guard where the test runs as root: the callback the walk gets raises what it is given, so a listing error can never be swallowed into an empty tree."""

    data = scratch_tiers(tmp_path)
    personal = data / "personal"
    walk = Path.walk

    def walk_refusing_personal(
        self: Path,
        *args: object,
        on_error: Callable[[OSError], object] | None = None,
        **kwargs: object,
    ) -> Iterator[tuple[Path, list[str], list[str]]]:
        if self == personal and on_error is not None:
            on_error(
                PermissionError(13, "Permission denied", str(personal / "sources"))
            )

        return walk(self, *args, on_error=on_error, **kwargs)

    monkeypatch.setattr(Path, "walk", walk_refusing_personal)

    code, _, err = run([str(data / "public")], capsys)

    assert (code, err) == (
        1,
        [f"root check: tier 2 of 2 beside {data / 'public'}: Permission denied"],
    )


def test_a_tier_beside_the_root_that_cannot_be_walked_is_said_by_its_position_never_its_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tiers beside the root are found under its resolved parent, and one the walk could not list was named by the OS error's path, a folder name the operator never typed.

    The line is the tier's position among the siblings, the root as given and the kind.
    """

    data = scratch_tiers(tmp_path)
    planted = data / "planted-sibling"
    planted.mkdir()
    walk = Path.walk

    def walk_refusing_planted(
        self: Path,
        *args: object,
        on_error: Callable[[OSError], object] | None = None,
        **kwargs: object,
    ) -> Iterator[tuple[Path, list[str], list[str]]]:
        if self == planted and on_error is not None:
            on_error(PermissionError(13, "Permission denied", str(planted / "sources")))

        return walk(self, *args, on_error=on_error, **kwargs)

    monkeypatch.setattr(Path, "walk", walk_refusing_planted)

    code, _, err = run([str(data / "public")], capsys)

    assert (code, err) == (
        1,
        [f"root check: tier 3 of 3 beside {data / 'public'}: Permission denied"],
    )
    assert "planted-sibling" not in err[0]


def test_a_root_that_is_no_folder_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing tier is refused at the command line with exit 2, before any check reads as empty and passes."""

    code, _, err = run([str(tmp_path / "nothing")], capsys)

    assert code == 2
    assert err[-1].endswith("argument root: not a folder")

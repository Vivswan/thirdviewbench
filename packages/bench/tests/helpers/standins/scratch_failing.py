"""A stand-in run by tests/test_scratch.py as its own pytest process with a temp dir of its own.

It leaves a marker straight under the run's root, as a spawned worker would through TMPDIR, and
one of its tests fails, so the control sees whether the root is gone once the run ends.
"""

import tempfile
from pathlib import Path

import pytest


def test_the_marker_is_under_the_root(tmp_path: Path) -> None:
    marker = Path(tempfile.gettempdir()) / "worker-left"
    marker.write_text("")
    (tmp_path / "a").write_text("")

    assert marker.exists()


def test_fails_so_the_run_ends_with_a_failure() -> None:
    pytest.fail("the run ends with a failure")

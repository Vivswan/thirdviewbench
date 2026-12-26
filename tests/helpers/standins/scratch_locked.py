"""A stand-in run by tests/test_scratch.py as its own pytest process: it leaves a folder no one may read straight under the run's root, as a test killed right after a chmod(0) would, and passes."""

import tempfile
from pathlib import Path


def test_leaves_a_locked_folder_under_the_root() -> None:
    locked = Path(tempfile.gettempdir()) / "locked"
    locked.mkdir()
    (locked / "inside").write_text("")
    locked.chmod(0)

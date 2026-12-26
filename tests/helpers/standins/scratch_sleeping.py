"""A stand-in run by tests/test_scratch.py as its own pytest process with a temp dir of its own.

It leaves a marker straight under the run's root and then sleeps, so the control can end the run
with a signal while the root is in use and see whether it is gone afterwards.
"""

import tempfile
import time
from pathlib import Path


def test_sleeps_with_a_marker_under_the_root() -> None:
    (Path(tempfile.gettempdir()) / "worker-left").write_text("")
    time.sleep(30)

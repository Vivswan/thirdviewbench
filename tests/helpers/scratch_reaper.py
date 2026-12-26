"""Removes a test run's scratch root once the run's process is gone, however it went: a killed run runs nothing.

The conftest starts this in a session of its own with the run's pid and the root, and stops it when
the root is released in the run itself; it polls the pid and leaves once the root is removed.
"""

import sys
import time
from pathlib import Path

from scratch_common import alive, pid_of, remove_tree


def main() -> None:
    pid = pid_of(sys.argv[1]) if len(sys.argv) == 3 else None
    if pid is None:
        print("usage: scratch_reaper.py <pid> <root>", file=sys.stderr)
        raise SystemExit(2)
    root = Path(sys.argv[2])
    while alive(pid):
        time.sleep(0.2)
    remove_tree(root)


if __name__ == "__main__":
    main()

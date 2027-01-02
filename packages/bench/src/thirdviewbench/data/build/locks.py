"""The lock a folder's own descriptor carries: flock, exclusive, held while a block runs, so two runs over one folder take turns and the second reads the first's result.

No lock file is left in a tier for the layout check or git to meet, and closing the descriptor releases the lock.
"""

import fcntl
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from thirdviewbench.arguments import placed_at


@contextmanager
def locked(folder: Path, place: str) -> Generator[None]:
    """An exclusive lock on the folder while the block runs. The caller picks the folder, a build its tier's data folder, a fill its source folder, and names its place as a line may say it.

    Raises:
        PlacedError: the folder cannot be opened, said at `place`.
    """

    with placed_at(place):
        descriptor = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)

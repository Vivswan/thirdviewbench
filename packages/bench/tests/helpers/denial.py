"""The denials a test plants that the kernel enforces for root too, so a pin runs in CI's container as it runs on a laptop.

A mode bit denies nothing to root: a pin that chmods a file to 000 passes vacuously or skips
there. The shapes here deny every user: the process's descriptor limit at zero, so every open and
every listing fails with EMFILE while a stat still answers; and, for a path, a self-referential
symlink (ELOOP), a path through a regular file (ENOTDIR) or a name over the system's length
(ENAMETOOLONG), which the callers build in place.
"""

import os
import resource
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

# The system's open as the module found it, what every planted open delegates to, so two plantings in one test never stack: the later one alone decides.
OPENED = os.open


@contextmanager
def no_descriptor_left() -> Generator[None]:
    """The process's soft descriptor limit at zero while the block runs, the hard limit kept, so every open fails and a walk's first scandir is refused by the system, for root too; the limit put back after.

    Zero, not a count of the open descriptors: a descriptor inherited at a high number leaves
    lower numbers free, and a count would admit one more open.
    """

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def opens_denied(
    monkeypatch: pytest.MonkeyPatch, denial: Callable[[Path], OSError | None]
) -> None:
    """Every os.open from now on raises what `denial` returns for its path, the tune readers' own open among them (an input is opened through os.open and judged before it is read); a path `denial` answers None for opens through the system's own open.

    A read through Path.read_bytes or Path.open never reaches os.open, so a probe of such a read
    plants its error on those instead. A second planting in the same test replaces the first:
    the delegate is the system's open, never an earlier planting.
    """

    def failing(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        error = denial(Path(os.fsdecode(path)))
        if error is not None:
            raise error

        return OPENED(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", failing)

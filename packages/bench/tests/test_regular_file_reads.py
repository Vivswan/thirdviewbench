"""A writerless FIFO in a library reader's place is refused at once, by place and kind, never waited on.

The tune loop's record door opens its input non-blocking and judges the descriptor before the
read; the units, records, counts, question set and hash readers opened their files plainly, and a
FIFO with no writer held each open for ever. One shared reader now serves them all, and the alarm
bounds a regression to five seconds.
"""

import os
import signal
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from thirdviewbench.contracts.questions import QuestionSet
from thirdviewbench.data.audit.records.records import read_lines
from thirdviewbench.data.audit.report import run_beside
from thirdviewbench.data.audit.walk.units import read_units
from thirdviewbench.data.tune.util import given_path, sha256_at
from thirdviewbench.readers.question_sets import read_set


@contextmanager
def bounded(seconds: int) -> Generator[None]:
    """Fail the block after `seconds`: a reader that opens the FIFO plainly waits on it for ever."""

    def expired(_signum: int, _frame: object) -> None:
        raise TimeoutError("the read waited on the FIFO")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


# Each library reader with the file it reads: the FIFO takes that file's place, and the refusal names the file alone.
READERS: list[tuple[str, str, Callable[[Path], object]]] = [
    ("the units file", "units.jsonl", read_units),
    ("the records file", "records.jsonl", read_lines),
    (
        "the counts beside the records",
        "counts.json",
        lambda fifo: run_beside(fifo.with_name("records.jsonl")),
    ),
    ("the question set", "set.yaml", lambda fifo: read_set(fifo, QuestionSet)),
    (
        "the hash of a given file",
        "units.jsonl",
        lambda fifo: sha256_at(given_path(fifo)),
    ),
]


@pytest.mark.parametrize(
    ("name", "reader"),
    [(name, reader) for _, name, reader in READERS],
    ids=[label for label, _, _ in READERS],
)
def test_a_writerless_fifo_in_a_readers_place_is_refused_by_place_and_kind_at_once(
    tmp_path: Path, name: str, reader: Callable[[Path], object]
) -> None:
    """Each reader refuses the FIFO as `<file>: not a regular file` within the alarm, the file by its place and never the folder it sits in."""

    folder = tmp_path / "a-folder-the-line-never-names"
    folder.mkdir()
    fifo = folder / name
    os.mkfifo(fifo)

    with bounded(5), pytest.raises(ValueError) as refused:
        reader(fifo)

    assert str(refused.value) == f"{name}: not a regular file"

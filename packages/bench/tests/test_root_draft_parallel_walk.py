"""Root draft --picks reads a source's row groups --workers at a time, the records in the serial walk's order.

The hub's answers are the wait of a pass over a large source, so the groups are read on a
thread pool --workers wide, each group whole, handed on group by group in the walk's order: the
records at four workers are the bytes at one, a group the reader fails or refuses is said once by
its position and kind, the others still yield, and no line names a path. The walk writes nothing to
stderr itself: every line comes out as a notice, in order, for the consuming thread to say.
"""

import errno
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TextIO

import pytest
from helpers.audit import RETRY
from helpers.picks import (
    HAYSTACK_1,
    HAYSTACK_2,
    SOURCE,
    UPSTREAM_1,
    UPSTREAM_2,
    picks_input,
    picks_options,
    regrouped,
    rows_path,
    surveyed,
)
from helpers.root_draft import records_of

from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.data.audit.call.parallel import say
from thirdviewbench.data.audit.call.retry import Notice
from thirdviewbench.data.audit.call.tokens import counter_of
from thirdviewbench.data.build.draft.input import (
    Picks,
    RefusedSession,
    Session,
    pick_sessions,
    read_picks,
)
from thirdviewbench.data.build.draft.options import Options
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import parquet
from thirdviewbench.data.survey.sources.records import Reader, Row, RowGroup, Source
from thirdviewbench.readers.refused import why

# The column the staged rows carry their source id in, which the talking adapter speaks of.
UPSTREAM_COLUMN = "trajectory_id"

# The one worker of the serial walk, and the four of a pooled one.
ONE = 1
FOUR = 4

# How long a stand-in read of one group takes, the hub's answer time stood in for.
DELAY = 0.2

# The planted words of a failing reader, which no line may carry.
PLANTED = "planted-path"

# What a talking adapter says while it shapes a row, on whichever thread shapes it: a field of the row, a stored value, beside the planted words.
SPOKEN = "adapter: {source_id} " + PLANTED

# What the walk says of one shaped row's words, by the group's position and the count alone.
HELD = "picks: location 1 of 1: row group {index}: 1 notice line(s) of the adapter kept out of the log"

# A reader's rows callable, as the registry's Reader holds one.
type Rows = Callable[[Boundary, RowGroup, Sequence[str], int | None], Iterator[Row]]

# What the walk hands out.
type Handed = Session | RefusedSession | Notice


def reading(source: Source, rows: Rows) -> Source:
    """The source with its rows read through `rows` in place of the parquet reader's, its groups as before."""

    return replace(source, reader=Reader(groups=parquet.READER.groups, rows=rows))


def talking(source: Source) -> Source:
    """The source with an adapter that says SPOKEN, the row's source id in it, as it shapes each row, as an adapter's own line comes: while the row is read, not while the reader reads."""

    run_of = source.run_of

    def spoken(row: Row) -> Run:
        say(SPOKEN.format(source_id=row[UPSTREAM_COLUMN]))
        return run_of(row)

    return replace(source, run_of=spoken)


def picks_over(tmp_path: Path, source: Source) -> Picks:
    """The picks input over the pinned survey under tmp_path and the source given, read whole."""

    folder, _ = surveyed(tmp_path)

    return read_picks(picks_input(tmp_path, folder, source))


def walked(picks: Picks, workers: int) -> list[Handed]:
    """Every session, refusal and notice the walk hands out under `workers`, in its order."""

    return list(
        pick_sessions(picks, RETRY, (), counter_of("words", 1), set(), workers=workers)
    )


def said(handed: Sequence[Handed]) -> list[str]:
    """The lines the walk handed on as notices, in its order."""

    return [h.said for h in handed if isinstance(h, Notice)]


def outline(handed: Sequence[Handed]) -> list[tuple[str, str, str]]:
    """What the walk handed out besides its notices, each as its kind, its source id and its reason, a session's blank."""

    return [
        ("session", h.run.source_id, "")
        if isinstance(h, Session)
        else ("refused", h.source_id, h.reason)
        for h in handed
        if not isinstance(h, Notice)
    ]


class Recording:
    """A stream standing where stderr was, every write beginning `picks: ` recorded with its thread and all of them passed through: beneath the walk's routing, so what it sees is what reaches stderr."""

    def __init__(self, stream: TextIO, threads: set[str]) -> None:
        self.stream = stream
        self.threads = threads

    def write(self, text: str) -> int:
        if text.startswith("picks: "):
            self.threads.add(threading.current_thread().name)
        return self.stream.write(text)

    def flush(self) -> None:
        self.stream.flush()


@dataclass
class Clocked:
    """The parquet reader's rows behind DELAY per group, the reads open at once counted while they wait: the hub's answer time stood in for, so the overlap of the reads can be read off the peak."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    open: int = 0
    peak: int = 0

    def rows(
        self,
        boundary: Boundary,
        group: RowGroup,
        columns: Sequence[str],
        limit: int | None,
    ) -> Iterator[Row]:
        """The group's rows after the delay, the open count raised through it."""

        with self.lock:
            self.open += 1
            self.peak = max(self.peak, self.open)
        try:
            time.sleep(DELAY)
        finally:
            with self.lock:
                self.open -= 1

        return parquet.READER.rows(boundary, group, columns, limit)


def failing_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The parquet reader's rows, except that group 1 fails as the system would, with the planted words for strerror, and group 3 is refused as a reader refuses, with the planted words."""

    if group.index == 1:
        raise OSError(errno.EIO, PLANTED)

    if group.index == 3:
        raise ValueError(PLANTED)

    return parquet.READER.rows(boundary, group, columns, limit)


def noisy_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The parquet reader's rows with a notice naming the location said on stderr first, as an adapter says one, on whichever thread reads the group."""

    print(f"notice: reading {group.location} under {PLANTED}", file=sys.stderr)

    return parquet.READER.rows(boundary, group, columns, limit)


def noisy_lines_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The parquet reader's rows with a notice naming the location written as lines, through writelines, as an adapter may write one: the same hold takes it."""

    sys.stderr.writelines([f"notice: reading {group.location} under {PLANTED}\n"])

    return parquet.READER.rows(boundary, group, columns, limit)


# The lines the failing reader's walk hands on, in the groups' order, the talking adapter's between them.
FAILED_LINE = f"picks: location 1 of 1: row group 1: {why(OSError(errno.EIO, PLANTED))}"
REFUSED_LINE = "picks: location 1 of 1: row group 3: refused by the reader"


def test_the_records_at_four_workers_are_the_bytes_at_one_over_a_source_of_several_row_groups(
    tmp_path: Path,
) -> None:
    """Two --sessions-only runs over the same six-group source, one at --workers 1 and one at --workers 4, write the same bytes, the four picks in the rows' order in both.

    The pool hands each group on in the walk's order, so the writer sees what the serial walk
    hands it.
    """

    outs = []
    for workers in (ONE, FOUR):
        folder = tmp_path / f"workers-{workers}"
        folder.mkdir()
        out = folder / "records.jsonl"
        given = picks_options(folder, out, sessions_only=True, workers=workers)
        assert regrouped(rows_path(given.picks.sources[SOURCE])) == 6
        draft(given)
        outs.append(out)

    serial, pooled = outs
    assert [r.source_id for r in records_of(serial)] == [
        HAYSTACK_1,
        UPSTREAM_1,
        HAYSTACK_2,
        UPSTREAM_2,
    ]
    assert pooled.read_bytes() == serial.read_bytes()


def test_a_group_the_reader_fails_or_refuses_is_said_once_by_position_and_kind_and_the_others_yield(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under four workers as under one: group 1's failure is a notice once by its position and the errno's words, group 3's refusal once by its position and kind, the haystack picks in the other groups yield, and the two trajectory picks end not found.

    The walk writes nothing to stderr itself; the planted strerror and no path reach a notice.
    """

    _, source = surveyed(tmp_path / "staged")
    assert regrouped(rows_path(source)) == 6
    picks = picks_over(tmp_path, reading(source, failing_rows))

    serial = walked(picks, ONE)
    pooled = walked(picks, FOUR)

    assert capsys.readouterr().err == ""
    assert outline(serial) == [
        ("session", HAYSTACK_1, ""),
        ("session", HAYSTACK_2, ""),
        ("refused", UPSTREAM_1, "not found at the revision"),
        ("refused", UPSTREAM_2, "not found at the revision"),
    ]
    assert pooled == serial
    assert said(pooled).count(FAILED_LINE) == 1
    assert said(pooled).count(REFUSED_LINE) == 1
    assert PLANTED not in "\n".join(said(pooled))
    assert str(tmp_path) not in "\n".join(said(pooled))


def test_four_workers_overlap_the_reads_of_eight_groups_and_one_worker_reads_them_in_turn(
    tmp_path: Path,
) -> None:
    """Over an entry of eight groups each a DELAY long: four workers hold four reads open at once and finish in under half the serial time, one worker never more than one; both hand out the same sessions.

    The pool is --workers wide and runs no further ahead than --workers groups, so the reads
    open at once never pass the bound.
    """

    _, source = surveyed(tmp_path / "staged")
    assert regrouped(rows_path(source), copies=2) == 8

    elapsed = {}
    peaks = {}
    handed = {}
    for workers in (ONE, FOUR):
        clocked = Clocked()
        picks = picks_over(
            tmp_path / f"workers-{workers}", reading(source, clocked.rows)
        )
        started = time.monotonic()
        handed[workers] = walked(picks, workers)
        elapsed[workers] = time.monotonic() - started
        peaks[workers] = clocked.peak

    assert peaks == {ONE: 1, FOUR: 4}
    assert elapsed[ONE] >= 8 * DELAY
    assert elapsed[FOUR] < elapsed[ONE] / 2
    assert outline(handed[FOUR]) == outline(handed[ONE])
    assert [h.run.source_id for h in handed[ONE] if isinstance(h, Session)] == [
        HAYSTACK_1,
        UPSTREAM_1,
        HAYSTACK_2,
        UPSTREAM_2,
    ]


def test_a_notice_a_pool_thread_says_is_held_and_handed_on_by_the_groups_position_and_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reader's notice said on a pool thread is held in that thread's own hold and handed on as a notice by the group's position and count in the walk's order, the location in it reaching no line.

    The same notices as under one worker, and nothing on stderr.
    """

    _, source = surveyed(tmp_path / "staged")
    assert regrouped(rows_path(source)) == 6
    picks = picks_over(tmp_path, reading(source, noisy_rows))

    serial = walked(picks, ONE)
    pooled = walked(picks, FOUR)

    assert capsys.readouterr().err == ""
    assert said(pooled) == said(serial)
    assert said(pooled) == [
        f"picks: location 1 of 1: row group {index}: 1 notice line(s) of the adapter kept out of the log"
        for index in range(6)
    ]
    assert PLANTED not in "\n".join(said(pooled))


def test_a_line_an_adapter_says_while_a_row_is_shaped_is_held_and_counted_by_the_groups_position(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A line an adapter says while a row is shaped is held like a reader's notice and said by the group's position and count, in the group's turn under four workers exactly as under one, between the groups' own refusal lines.

    The row's field in it reaches no notice and nothing reaches stderr. Before, the adapter's
    words went verbatim into a notice, a stored value in the log.
    """

    _, source = surveyed(tmp_path / "staged")
    assert regrouped(rows_path(source)) == 6
    picks = picks_over(tmp_path, reading(talking(source), failing_rows))

    serial = walked(picks, ONE)
    pooled = walked(picks, FOUR)

    assert capsys.readouterr().err == ""
    assert said(pooled) == said(serial)
    assert said(pooled) == [
        HELD.format(index=0),
        FAILED_LINE,
        HELD.format(index=2),
        REFUSED_LINE,
        HELD.format(index=4),
        HELD.format(index=5),
    ]
    assert PLANTED not in "\n".join(said(pooled))
    assert "run-00" not in "\n".join(said(pooled))


@pytest.mark.parametrize("sessions_only", [True, False])
def test_the_run_hands_workers_to_the_walk_under_sessions_only_and_under_drafting(
    tmp_path: Path, sessions_only: bool
) -> None:
    """A run at --workers 4 reads the groups four at once on both paths, the picks written as a session line alone and the picks drafted: the one flag bounds the walk's reads beside the drafting calls."""

    out = tmp_path / "records.jsonl"
    given: Options = picks_options(
        tmp_path, out, sessions_only=sessions_only, workers=FOUR
    )
    source = given.picks.sources[SOURCE]
    assert regrouped(rows_path(source)) == 6
    clocked = Clocked()
    given = replace(
        given,
        picks=replace(given.picks, sources={SOURCE: reading(source, clocked.rows)}),
    )

    draft(given)

    assert clocked.peak == 4
    assert len(records_of(out)) == 4


@pytest.mark.parametrize("workers", [ONE, FOUR])
def test_every_line_of_the_walk_reaches_stderr_from_the_consuming_thread_under_the_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """Through a drafting run, every `picks:` line reaches stderr from the main thread, the consumer, under one worker as under four.

    The walk hands its lines on as notices and writes none itself, whichever pass walks: under
    the picks input the census pass on the main thread, the one read of the source; a walk that
    feeds a flight runs on the flight's walk thread, which this rule keeps silent.

    Before, the walk thread wrote the writing pass's refusal line straight to stderr beside the
    consumer's lines, a torn line away from the flight's rule that one thread says every line.
    """

    threads: set[str] = set()
    monkeypatch.setattr(sys, "stderr", Recording(sys.stderr, threads))
    out = tmp_path / "records.jsonl"
    given: Options = picks_options(tmp_path, out, workers=workers)
    source = given.picks.sources[SOURCE]
    assert regrouped(rows_path(source)) == 6
    given = replace(
        given,
        picks=replace(given.picks, sources={SOURCE: reading(source, failing_rows)}),
    )

    draft(given)

    assert threads == {threading.main_thread().name}
    assert len(records_of(out)) == 2


def test_a_notice_written_as_lines_on_a_pool_thread_is_held_like_one_written_as_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A notice an adapter writes with writelines on a pool thread is held in the thread's hold as a written one is, handed on by the group's position and count, the location reaching no line and nothing on stderr.

    Before, writelines reached the stream beneath the routing through the delegation of the rest
    of the stream's surface, and a pool thread's notice went straight out with its path.
    """

    _, source = surveyed(tmp_path / "staged")
    assert regrouped(rows_path(source)) == 6
    picks = picks_over(tmp_path, reading(source, noisy_lines_rows))

    handed = walked(picks, FOUR)

    assert capsys.readouterr().err == ""
    assert PLANTED not in "\n".join(said(handed))
    assert (
        sum(
            "1 notice line(s) of the adapter kept out of the log" in line
            for line in said(handed)
        )
        == 6
    )

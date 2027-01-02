"""The drafting pipeline over a survey's picks, the records file's write path: the part beside the output, a failure of any kind at any write site, a stop at any instruction from the mint onward, and a stale part swept by the next writer.

A short write or copy and a readback the system refuses are here too. The run itself is
test_root_draft_picks_run.py's and a resume over changed picks test_root_draft_picks_resume.py's.
"""

import argparse
import contextlib
import ctypes
import dataclasses
import dis
import errno
import inspect
import io
import json
import os
import resource
import secrets
import stat
import sys
import traceback
from collections.abc import Callable, Generator
from dataclasses import dataclass, replace
from pathlib import Path
from types import CodeType, FrameType
from typing import IO

import pytest
from helpers.picks import MAX_CALLS, picks_options
from helpers.root_draft import FORBIDDEN_SCRIPTS, options, records_of
from helpers.root_draft_picks import (
    SHARED_SESSION_MODELS,
    leaderboard_rows,
    surveyed_shared_session,
)

from thirdviewbench.arguments import GivenFile
from thirdviewbench.contracts.survey.shortlist import ShortlistCaps
from thirdviewbench.data.build.draft import candidates as draft_candidates
from thirdviewbench.data.build.draft import census as draft_census
from thirdviewbench.data.build.draft import cli as draft_cli
from thirdviewbench.data.build.draft import run as draft_run
from thirdviewbench.data.build.draft import writer as draft_writer
from thirdviewbench.data.build.draft.input import PicksInput
from thirdviewbench.data.build.draft.options import Options
from thirdviewbench.data.build.draft.records import Report
from thirdviewbench.data.build.draft.run import draft, plan
from thirdviewbench.data.build.draft.writer import report_path
from thirdviewbench.data.survey.sources.records import Row
from thirdviewbench.readers.refused import os_words


def closed(descriptor: int) -> bool:
    """Whether the process no longer holds the descriptor open."""

    try:
        os.fstat(descriptor)
    except OSError as error:
        return error.errno == errno.EBADF
    return False


def long_spoken(row: Row, words: int) -> Row:
    """The row with an assistant message `words` words long before its final message, so its session's bytes grow by about as many."""

    trajectory = json.loads(str(row["trajectory"]))
    events = list(trajectory["events"])
    last = next(i for i, e in enumerate(events) if e["type"] == "final_message")
    spoken = {
        "seq": last,
        "type": "assistant_message",
        "content": " ".join(["spoken"] * words),
    }
    events = [*events[:last], spoken, *events[last:]]

    return {**row, "trajectory": json.dumps({**trajectory, "events": events})}


@contextlib.contextmanager
def file_size_limit(limit: int) -> Generator[None]:
    """The process's file size limit lowered to `limit` bytes for the block, a write past it refused by the system for root too, and raised back after."""

    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


# Two rows of a model neither tier table lists, long-spoken, which stay haystack picks under either precedence: the lines a resume keeps when the precedence switches.
# They are large enough that a file size limit at their size leaves every other write of the run room.
UNRANKED_LONG = [
    {"repo": "example-org/alpha", "words": 10, "canonical_model": "example-model-z"},
    {"repo": "example-org/beta", "words": 10, "canonical_model": "example-model-z"},
]


def rows_with_long_kept_lines() -> list[dict[str, object]]:
    """The shared-session rows and, after them, the two unranked rows speaking at length, each its own length so their sessions differ."""

    rows = leaderboard_rows([*SHARED_SESSION_MODELS[:2], *UNRANKED_LONG])

    return [*rows[:2], *(long_spoken(row, 4000 + i) for i, row in enumerate(rows[2:]))]


def resumed_under_a_file_size_limit(
    tmp_path: Path, past_the_kept_lines: int
) -> tuple[bytes, Report]:
    """A run under one trajectory and three haystack picks, then the precedence switched and the file resumed under the file size limit set `past_the_kept_lines` bytes past the kept lines' size, negative for short of it.

    Returns the records file as the first run left it, and the report beside it after the
    refusal.

    The first run writes three lines, the second shared-session row refused as the first's
    messages; the switch flips the first row's list, so its line is dropped and the two long
    haystack lines kept, and its haystack line is the first write after the kept lines, where
    the limit lands.
    """

    rows = rows_with_long_kept_lines()
    caps = ShortlistCaps(trajectories=1, haystack=3)
    by_a = surveyed_shared_session(tmp_path, "a-first", rows, "example-model-a", caps)
    by_b = surveyed_shared_session(tmp_path, "b-first", rows, "example-model-b", caps)
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=by_a, max_calls=MAX_CALLS))
    before = out.read_bytes()
    long_lines = [line for line in before.split(b"\n") if b"example-model-z" in line]
    kept = sum(len(line) + 1 for line in long_lines)
    second = options(out, paths=(), picks=by_b, max_calls=MAX_CALLS)

    # The candidates log is written before a session's line, so a limit past the kept lines may land on it first.
    with (
        file_size_limit(kept + past_the_kept_lines),
        pytest.raises(
            OSError, match=r"^records(\.candidates)?\.jsonl: File too large$"
        ),
    ):
        draft(second)

    assert len(long_lines) == 2
    assert out.read_bytes() == before
    assert not (tmp_path / "records.jsonl.part").exists()
    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert beside.picks is not None
    assert (
        beside.picks.trajectories.lines,
        beside.picks.haystack.lines,
    ) == lines_by_kind(out)

    return before, beside


def lines_by_kind(out: Path) -> tuple[int, int]:
    """The records file's lines as the writer's records, parsed whole, counted with a trajectory and without."""

    records = records_of(out)

    return (
        sum(1 for record in records if record.trajectory is not None),
        sum(1 for record in records if record.trajectory is None),
    )


# Four rows for the write path's pins: a model-a row and a model-b row of their own content, and two unranked rows.
# Three of them are long-spoken, so every kept line dwarfs the report and a file size limit at a kept line's size leaves the run's other writes room.
WRITE_PATH_ROWS = [
    {"repo": "example-org/alpha", "words": 12, "canonical_model": "example-model-a"},
    {"repo": "example-org/beta", "words": 11, "canonical_model": "example-model-b"},
    *UNRANKED_LONG,
]


# Where a failure lands on the one write path, by the scenario and the step the seam names: a resume that drafts, at a new line's write, the sync, the move into place, or the readback after it; a resume with nothing to draft, at the kept lines' copy.
WRITE_SITES = {
    "append": ("resume", "append"),
    "sync": ("resume", "sync"),
    "promotion": ("resume", "replace"),
    "readback": ("resume", "readback"),
    "empty selection": ("empty", "copy"),
}


# The failure kinds injected at a site beside the control that injects none: a file size limit where a write follows, a short read and a count short of the lines written at the readback.
WRITE_KINDS = ("none", "OSError", "RLIMIT_FSIZE", "KeyboardInterrupt")


READBACK_KINDS = ("none", "OSError", "ShortRead", "ShortCount", "KeyboardInterrupt")


# What a readback's refusal says, by kind, under the file's own name.
SAID = {
    "ShortRead": r"^records\.jsonl: changed under the read$",
    "ShortCount": r"^records\.jsonl: the lines read back are not the lines written$",
}


CASES = [
    (site, kind)
    for site, (_, step) in WRITE_SITES.items()
    for kind in (READBACK_KINDS if step == "readback" else WRITE_KINDS)
]


def write_path_rows() -> list[dict[str, object]]:
    """The four rows, the model-a and the two unranked rows speaking at length, each its own length."""

    rows = leaderboard_rows(WRITE_PATH_ROWS)

    return [
        long_spoken(rows[0], 4002),
        rows[1],
        long_spoken(rows[2], 4000),
        long_spoken(rows[3], 4001),
    ]


def surveyed_write_path(
    tmp_path: Path, scenario: str
) -> tuple[PicksInput, PicksInput, int]:
    """The two surveys of a write-path pin over the four rows, the first under one trajectory and three haystack picks.

    For `resume`, the second is under the opposite precedence, four lines after; for `empty`,
    under one trajectory pick alone, one line after.
    """

    rows = write_path_rows()
    caps = ShortlistCaps(trajectories=1, haystack=3)
    first = surveyed_shared_session(tmp_path, "first", rows, "example-model-a", caps)
    if scenario == "resume":
        return (
            first,
            surveyed_shared_session(tmp_path, "second", rows, "example-model-b", caps),
            4,
        )

    one = ShortlistCaps(trajectories=1, haystack=0)

    return (
        first,
        surveyed_shared_session(tmp_path, "second", rows, "example-model-a", one),
        1,
    )


def short_reads() -> Callable[[IO[bytes]], bytes]:
    """A read primitive whose first read of a file hands back its first complete line alone and whose next read says the file ended: a short read that ends at a line's end, which a whole read never takes for the end."""

    served: list[int] = []

    def read(file: IO[bytes]) -> bytes:
        whole = file.read()
        if served:
            return b""

        served.append(1)
        first, _, _ = whole.partition(b"\n")

        return first + b"\n"

    return read


def one_line_fewer(
    count: Callable[[GivenFile, draft_writer.Reader], tuple[int, int]],
) -> Callable[[GivenFile, draft_writer.Reader], tuple[int, int]]:
    """A readback that counts one line fewer than the file holds, so the count the write kept and the count read back differ over a whole file."""

    def counted(out: GivenFile, whole: draft_writer.Reader) -> tuple[int, int]:
        trajectories, haystack = count(out, whole)
        return trajectories, haystack - 1

    return counted


def minted_descriptors(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The descriptors of the parts minted from here on, so a pin holds each one closed after the run on every path."""

    minted: list[int] = []
    mint = draft_writer.minted

    def recorded(out: Path) -> IO[bytes]:
        file = mint(out)
        minted.append(file.fileno())
        return file

    monkeypatch.setattr(draft_writer, "minted", recorded)
    return minted


def injecting(
    step: str,
    kind: str,
    fired: list[str],
    hard: int,
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> Callable[[str, draft_writer.RecordsWrite], None]:
    """The seam's stand-in for one pin: at `step`, once, the failure of `kind`, a refused write, an interrupt, or a file size limit a short write runs into; nothing for the control.

    The limit sits thirty-two bytes short of the kept lines at the copy and past the part
    elsewhere; the short read hands the readback the file's first complete line and then the end.
    """

    def inject(at: str, write: draft_writer.RecordsWrite) -> None:
        if at != step or fired or kind == "none":
            return

        fired.append(at)
        if kind == "OSError":
            raise OSError(errno.EIO, "planted")
        if kind == "KeyboardInterrupt":
            raise KeyboardInterrupt
        if kind == "ShortRead":
            assert monkeypatch is not None
            monkeypatch.setattr(draft_writer, "read_chunk", short_reads())
            return
        if kind == "ShortCount":
            assert monkeypatch is not None
            monkeypatch.setattr(
                draft_writer,
                "counted_lines",
                one_line_fewer(draft_writer.counted_lines),
            )
            return
        if at == "copy":
            size = sum(len(line) + 1 for line in write.kept) - 32
        else:
            size = write.part.stat().st_size + 32
        resource.setrlimit(resource.RLIMIT_FSIZE, (size, hard))

    return inject


@pytest.mark.parametrize(("site", "kind"), CASES, ids=[f"{s}-{k}" for s, k in CASES])
def test_a_failure_of_any_kind_at_any_write_site_leaves_the_file_as_it_was_or_complete_and_the_report_reads_it_back(
    site: str, kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One write path, one seam: a failure of any kind at any site leaves the records file exactly as it was or complete, parseable whole, the part gone, and the report's lines read back from the file.

    The kinds: the system's refusal, a short write under a file size limit, an interrupt. The
    sites: a new line's write, the sync, the move into place, the readback after it, the kept
    lines' copy of a resume with nothing to draft. The sync and the move come at the first
    session's end, so a limit set there lands on the next session's write, which is cut back:
    the file then holds the kept lines and the sessions that ended, the third state beside as
    it was and complete; a readback that fails, by refusal, a short read, a count short of the
    lines written or an interrupt, leaves the file complete and the report saying so with no
    counts. Every descriptor minted for the part is closed after the run on every path.

    The control injects nothing and writes the lines the resume means to: four when it drafts,
    one when the caps leave one pick.
    """

    scenario, step = WRITE_SITES[site]
    first, second, lines_after = surveyed_write_path(tmp_path, scenario)
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    before = out.read_bytes()
    assert before.count(b"\n") == 4
    fired: list[str] = []
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    monkeypatch.setattr(
        draft_writer, "fault_point", injecting(step, kind, fired, hard, monkeypatch)
    )
    raised: type[BaseException] | None = {
        "none": None,
        "OSError": OSError,
        "KeyboardInterrupt": KeyboardInterrupt,
        "ShortRead": ValueError,
        "ShortCount": ValueError,
        "RLIMIT_FSIZE": OSError,
    }[kind]
    minted = minted_descriptors(monkeypatch)
    second_run = options(out, paths=(), picks=second, max_calls=MAX_CALLS)
    try:
        if raised is None:
            draft(second_run)
        else:
            with pytest.raises(raised, match=SAID.get(kind)):
                draft(second_run)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))

    monkeypatch.undo()
    # A refusal or an interrupt at the copy fires before the part is minted; every other case mints one.
    assert len(minted) == (
        0 if step == "copy" and kind in ("OSError", "KeyboardInterrupt") else 1
    )
    assert all(closed(descriptor) for descriptor in minted)
    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    counted = lines_by_kind(out)
    assert not list(tmp_path.glob(".records.jsonl.*.part"))
    assert beside.picks is not None
    assert (fired == [step]) == (kind != "none")
    if beside.picks.unread is not None:
        assert (step, beside.interrupted, sum(counted)) == (
            "readback",
            True,
            lines_after,
        )
        assert (beside.picks.trajectories.lines, beside.picks.haystack.lines) == (
            None,
            None,
        )
        return

    assert (beside.picks.trajectories.lines, beside.picks.haystack.lines) == counted
    complete = sum(counted) == lines_after and not beside.interrupted
    # The third state: the kept lines and every session that ended before the failure, the cut line taken back.
    retained = before.count(b"\n") - beside.picks.redone
    ended = retained + len(beside.kept) + len(beside.stacked)
    partial = beside.interrupted and 0 < sum(counted) == ended < lines_after
    assert out.read_bytes() == before or complete or partial
    if raised is None:
        assert complete


def test_a_sibling_named_like_a_part_survives_a_failed_and_a_whole_write_and_out_refuses_the_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The part is a name the system mints beside the records file, and the write removes that name alone: a sibling of any other shape survives a write refused before the part was opened and a write that completes.

    The siblings take the fixed shape of before and a dot-first name without the part suffix;
    nothing else is left behind, and --out refuses the part's shapes.
    """

    first, second, lines_after = surveyed_write_path(tmp_path, "resume")
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    siblings = {
        tmp_path / "records.jsonl.part": b"a user's own output, named like a part\n",
        tmp_path / ".records.jsonl.notes": b"another, dot first and no part suffix\n",
    }
    for path, content in siblings.items():
        path.write_bytes(content)
    fired: list[str] = []
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    monkeypatch.setattr(
        draft_writer, "fault_point", injecting("copy", "OSError", fired, hard)
    )
    second_run = options(out, paths=(), picks=second, max_calls=MAX_CALLS)

    with pytest.raises(OSError, match=r"^records.jsonl: Input/output error$"):
        draft(second_run)
    monkeypatch.setattr(
        draft_writer, "fault_point", injecting("copy", "none", [], hard)
    )
    draft(second_run)

    del soft
    assert {path: path.read_bytes() for path in siblings} == siblings
    assert sum(lines_by_kind(out)) == lines_after
    assert sorted(p.name for p in tmp_path.glob("*.part")) == ["records.jsonl.part"]
    for shape in ("records.jsonl.part", ".records.jsonl.abc123.part"):
        with pytest.raises(
            argparse.ArgumentTypeError,
            match=r"^names a part file, the one a write mints",
        ):
            draft_cli.records_file(str(tmp_path / shape))


def grown_reads(out: Path) -> Callable[[IO[bytes]], bytes]:
    """A read primitive under which the records file grows by one line after the open's fstat and before the first read, so the bytes read run past the size the open saw."""

    grown: list[int] = []

    def read(file: IO[bytes]) -> bytes:
        if not grown:
            grown.append(1)
            with out.open("ab") as sink:
                sink.write(GROWTH)

        return file.read(draft_writer.READ_CHUNK)

    return read


# The line the records file grows by under a read, no record of the run's.
GROWTH = b'{"grown": true}\n'


@pytest.mark.parametrize("change", ["ShortRead", "Grown"])
def test_a_resume_whose_file_changes_under_the_read_is_refused_before_any_write_and_the_report_says_so(
    change: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read is whole at a zero-byte read alone and its bytes must be the size the open saw: a resume whose first read hands back one complete line, or whose file grows under the read, is refused by place and kind before any write.

    The records file is untouched and no part is left; the report beside it says the refused
    run: interrupted, the read's kind, the picks' counts with no lines, nothing selected or
    sent, the settings of the refused run.
    """

    out = tmp_path / "records.jsonl"
    first = picks_options(tmp_path, out)
    draft(first)
    before = out.read_bytes()
    whole = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    reads = short_reads() if change == "ShortRead" else grown_reads(out)
    monkeypatch.setattr(draft_writer, "read_chunk", reads)

    with pytest.raises(ValueError, match=r"^records.jsonl: changed under the read$"):
        draft(replace(first, scripts=FORBIDDEN_SCRIPTS, limit=1))

    monkeypatch.undo()
    assert out.read_bytes() == before + (GROWTH if change == "Grown" else b"")
    assert before.count(b"\n") == 4
    assert not list(tmp_path.glob(".records.jsonl.*.part"))
    refused = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert refused.picks is not None and whole.picks is not None
    assert (refused.interrupted, refused.picks.unread) == (
        True,
        "records.jsonl: changed under the read",
    )
    assert (refused.picks.trajectories.lines, refused.picks.haystack.lines) == (
        None,
        None,
    )
    assert (refused.picks.trajectories.picks, refused.picks.haystack.picks) == (
        whole.picks.trajectories.picks,
        whole.picks.haystack.picks,
    )
    assert (refused.sessions, refused.selected, refused.measured.models) == (0, [], {})
    assert refused.settings.limit == 1
    assert refused.settings.model_dump(exclude={"limit"}) == whole.settings.model_dump(
        exclude={"limit"}
    )


def test_an_unrelated_descriptor_opened_after_the_part_closes_stays_open_through_a_failed_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The part's handle forgets its descriptor when the part closes, so a replacement that fails after the close never closes a descriptor the system has since handed to another file: a pipe opened at the replacement's seam is open after the run."""

    first, second, _ = surveyed_write_path(tmp_path, "resume")
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    opened: list[int] = []

    def failing_replace(at: str, write: draft_writer.RecordsWrite) -> None:
        del write
        if at == "replace":
            opened.extend(os.pipe())
            raise OSError(errno.EIO, "planted")

    monkeypatch.setattr(draft_writer, "fault_point", failing_replace)
    try:
        with pytest.raises(OSError):
            draft(options(out, paths=(), picks=second, max_calls=MAX_CALLS))
        monkeypatch.undo()
        assert len(opened) == 2
        assert [closed(descriptor) for descriptor in opened] == [False, False]
    finally:
        for descriptor in opened:
            with contextlib.suppress(OSError):
                os.close(descriptor)


# What the report's unread says of a read refused at the count before the first write, by the failure injected there: the reader's own sentence, the system's words.
# A file cut mid-line is no refusal since the torn tail is cut back, which the promotion module pins.
COUNT_REFUSALS = {
    "ShortRead": "records.jsonl: changed under the read",
    "EIO": f"records.jsonl: {os.strerror(errno.EIO)}",
}


@pytest.mark.parametrize("kind", list(COUNT_REFUSALS))
def test_a_read_refused_at_the_count_before_the_first_write_writes_the_unread_report_and_says_the_end_line(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every read of the records file in a draft passes one entry: the count before the first write, refused by a short read or the system's refusal, writes the unread report, says the end line and refuses, the file as found, no part left."""

    first, second, _ = surveyed_write_path(tmp_path, "resume")
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    whole = out.read_bytes()
    count = draft_writer.counted_lines
    injected: list[str] = []

    def counting(given: GivenFile, reader: draft_writer.Reader) -> tuple[int, int]:
        if not injected:
            injected.append(kind)
            if kind == "ShortRead":
                monkeypatch.setattr(draft_writer, "read_chunk", short_reads())
            else:
                raise OSError(errno.EIO, "planted")

        return count(given, reader)

    monkeypatch.setattr(draft_run, "counted_lines", counting)

    monkeypatch.setattr(draft_writer, "counted_lines", counting)
    capsys.readouterr()
    with pytest.raises(OSError if kind == "EIO" else ValueError):
        draft(options(out, paths=(), picks=second, max_calls=MAX_CALLS))

    monkeypatch.undo()
    said = capsys.readouterr().err
    refused = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert injected == [kind]
    assert refused.picks is not None
    assert refused.interrupted is True
    assert (refused.picks.trajectories.lines, refused.picks.haystack.lines) == (
        None,
        None,
    )
    assert refused.picks.unread is not None
    assert refused.picks.unread.startswith(COUNT_REFUSALS[kind])
    assert draft_writer.picks_lines(refused.picks)[0] in said
    assert out.read_bytes() == whole
    assert not list(tmp_path.glob(".records.jsonl.*.part"))


@pytest.mark.parametrize("depth", ["at the count", "inside the read"])
def test_an_os_error_at_any_depth_of_a_read_is_said_by_place_and_errno_words_alone(
    depth: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One boundary for every read: an OS error from any depth inside the entry is said by the records file's listing name and the errno's words.

    The report, stderr and the command's line carry them, and the placed error stands with no
    cause and no context, so the error's own text and the path it names appear nowhere, the
    chained traceback included; the probe's own error carries both, the control.
    """

    first, second, _ = surveyed_write_path(tmp_path, "resume")
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    planted_text = "planted strerror text"
    planted_path = str(out.resolve())
    raised: list[OSError] = []

    def refusing(*_: object) -> bytes:
        raised.append(OSError(errno.EIO, planted_text, planted_path))
        raise raised[-1]

    name = "counted_lines" if depth == "at the count" else "read_chunk"
    # The count before the write is run.py's call and the readback writer.py's; the chunk read is writer.py's alone.
    for module in (
        (draft_run, draft_writer) if name == "counted_lines" else (draft_writer,)
    ):
        monkeypatch.setattr(module, name, refusing)
    capsys.readouterr()
    with pytest.raises(OSError) as caught:
        draft(options(out, paths=(), picks=second, max_calls=MAX_CALLS))

    monkeypatch.undo()
    said = capsys.readouterr().err
    words = f"records.jsonl: {os.strerror(errno.EIO)}"
    beside = report_path(out).read_text(encoding="utf-8")
    refused = Report.model_validate_json(beside)
    assert refused.picks is not None
    assert (refused.interrupted, refused.picks.unread) == (True, words)
    assert os_words(caught.value) == words
    assert draft_writer.picks_lines(refused.picks)[0] in said
    everything_said = said + beside + "".join(traceback.format_exception(caught.value))
    assert planted_text not in everything_said
    assert planted_path not in everything_said
    assert (caught.value.__cause__, caught.value.__context__) == (None, None)
    raw = str(raised[0])
    assert planted_text in raw
    assert planted_path in raw


def open_descriptors() -> frozenset[int]:
    """The descriptors the process holds open: the kernel's listing where it has one, else every number up to the soft limit asked by fstat."""

    listing = Path("/proc/self/fd")
    if listing.is_dir():
        return frozenset(int(entry.name) for entry in listing.iterdir())

    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)

    return frozenset(fd for fd in range(soft) if not closed(fd))


def handled_exception_set(exception: BaseException | None) -> None:
    """The thread's handled exception, what sys.exception() answers, set to `exception`, None clearing it, through the interpreter's own setter.

    A stop at PUSH_EXC_INFO or POP_EXCEPT of an except block, instructions no exception-table
    entry covers, unwinds with the block's exception left as the thread's handled one, and every
    later raise on the worker chains onto it, a later test's refusal among them (CPython 3.14 and
    3.15 alike). The setter acts on the caller's exception state: called from a generator, a
    context manager's yield among them, it would set the generator's own and leave the thread's.
    """

    setter = ctypes.pythonapi.PyErr_SetHandledException
    setter.restype = None
    if exception is None:
        setter.argtypes = [ctypes.c_void_p]
        setter(None)
    else:
        setter.argtypes = [ctypes.py_object]
        setter(exception)


class Stop:
    """A trace that raises KeyboardInterrupt the first time `code` reaches the instruction at `offset`, as an interrupt delivered there would; no other frame is traced.

    On exit the thread's handled exception is as it was on entry, whatever instruction the stop
    landed on, put back by a plain method rather than a generator's finally, which could not
    reach it.
    """

    def __init__(self, code: CodeType, offset: int) -> None:
        self.code = code
        self.offset = offset
        self.fired: list[bool] = []
        self.handled: BaseException | None = None

    def trace(self, frame: FrameType, event: str, arg: object) -> object:
        """The trace: the frame of `code` traced by opcode, the stop at `offset` once."""

        del arg
        if event == "call":
            if frame.f_code is not self.code:
                return None
            frame.f_trace_opcodes = True
            frame.f_trace = self.trace
            return self.trace
        if event == "opcode" and not self.fired and frame.f_lasti == self.offset:
            self.fired.append(True)
            raise KeyboardInterrupt
        return self.trace

    def __enter__(self) -> list[bool]:
        self.handled = sys.exception()
        sys.settrace(self.trace)
        return self.fired

    def __exit__(self, *released: object) -> None:
        del released
        sys.settrace(None)
        handled_exception_set(self.handled)


def stopping_at(code: CodeType, offset: int) -> Stop:
    """The stop at `offset` of `code`, as a context manager yielding the list the stop appends True to."""

    return Stop(code, offset)


def stop_codes() -> dict[str, CodeType]:
    """The code the interpreter runs from the mint onward: the records write's entry and the mint itself."""

    return {
        "RecordsWrite.__enter__": draft_writer.RecordsWrite.__enter__.__code__,
        "minted": draft_writer.minted.__code__,
    }


def stops() -> list[tuple[str, int]]:
    """Every instruction offset a stop can land on from the mint's call onward: the entry's from the call that mints, and all of the mint's."""

    found = []
    for name, code in stop_codes().items():
        instructions = list(dis.get_instructions(code))
        first = 0
        if name == "RecordsWrite.__enter__":
            minting = next(
                index
                for index, instruction in enumerate(instructions)
                if instruction.opname.startswith("LOAD")
                and "minted" in instruction.argrepr
            )
            first = next(
                index
                for index in range(minting, len(instructions))
                if instructions[index].opname.startswith("CALL")
            )
        found.extend((name, instruction.offset) for instruction in instructions[first:])

    return found


STOPS = stops()


def attempt(given: Options, held: frozenset[int]) -> tuple[str, frozenset[int]]:
    """How the draft ended, interrupted, refused by the system or complete, with the descriptors beyond `held` measured inside the handler, while the exception and its traceback are alive and a retry would run."""

    try:
        draft(given)
    except KeyboardInterrupt:
        return "interrupted", open_descriptors() - held
    except OSError:
        return "refused", open_descriptors() - held

    return "complete", frozenset()


# The paths through the entry from the mint onward, each reaching instructions the others do not.
PATHS = (
    # The rewrite as it runs.
    "normal",
    # A stale part the sweep removes and says.
    "stale part",
    # The first minted name taken by a symlink the sweep leaves, so the mint retries.
    "collision",
    # The system refuses the exclusive open itself, so the mint's handler matches nothing.
    "mint refused",
    # The file size limit breaks the copy, so the entry's handler runs on the system's refusal.
    "broken copy",
    # An interrupt at the copy, so the entry's handler runs on an interrupt.
    "interrupted copy",
    # No output yet, so the mode's stat finds nothing.
    "no output",
    # A mode the system refuses, so the mode's suppression matches nothing.
    "mode refused",
)


PART_TOKEN_LENGTH = 8


@contextlib.contextmanager
def along(path: str, folder: Path, out: Path) -> Generator[None]:
    """The scene arranged for one path of PATHS around a run, and put back after it, whatever the run did."""

    taken = folder / f".records.jsonl.{'a' * PART_TOKEN_LENGTH}.part"
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    with pytest.MonkeyPatch.context() as patched:
        try:
            if path == "stale part":
                (folder / ".records.jsonl.stale001.part").write_bytes(b"half a line")
            if path == "collision":
                taken.symlink_to("nowhere")
                choice = secrets.choice
                served: list[int] = []

                def taking(alphabet: str) -> str:
                    served.append(1)
                    return "a" if len(served) <= PART_TOKEN_LENGTH else choice(alphabet)

                patched.setattr(secrets, "choice", taking)
            if path == "mint refused":
                opening = Path.open

                def refused_open(
                    self: Path, mode: str = "r", *rest: object, **named: object
                ) -> IO[bytes]:
                    if mode == "xb":
                        raise OSError(errno.EIO, "planted")
                    return opening(self, mode, *rest, **named)

                patched.setattr(Path, "open", refused_open)
            if path in ("broken copy", "interrupted copy"):
                kind = "RLIMIT_FSIZE" if path == "broken copy" else "KeyboardInterrupt"
                patched.setattr(
                    draft_writer, "fault_point", injecting("copy", kind, [], hard)
                )
            if path == "no output":
                out.unlink()
                report_path(out).unlink()
            if path == "mode refused":

                def refusing(descriptor: int, mode: int) -> None:
                    del descriptor, mode
                    raise PermissionError(errno.EPERM, "planted")

                patched.setattr(os, "fchmod", refusing)
            yield
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
            taken.unlink(missing_ok=True)


def reached_offsets(
    codes: dict[str, CodeType], run: Callable[[], None]
) -> dict[str, set[int]]:
    """The instruction offsets of each code object a run executes, by the code's name."""

    by_code = {code: name for name, code in codes.items()}
    reached: dict[str, set[int]] = {name: set() for name in codes}

    def trace(frame: FrameType, event: str, arg: object) -> object:
        del arg
        if event == "call":
            if frame.f_code not in by_code:
                return None
            frame.f_trace_opcodes = True
            frame.f_trace = trace
            return trace
        if event == "opcode":
            reached[by_code[frame.f_code]].add(frame.f_lasti)
        return trace

    sys.settrace(trace)
    try:
        run()
    finally:
        sys.settrace(None)

    return reached


@dataclass(frozen=True)
class StopScene:
    """One output under the empty scenario, drafted once for every stop: its folder, the output, the second survey, the output's and the report's bytes as the first run left them, and the path of PATHS that first reaches each offset of each code."""

    folder: Path
    out: Path
    second: PicksInput
    records: bytes
    report: bytes
    reached: dict[str, dict[int, str]]

    def reset(self) -> None:
        """The output and its report as the first run left them, every part gone."""

        self.out.write_bytes(self.records)
        report_path(self.out).write_bytes(self.report)
        for part in self.folder.glob(".records.jsonl.*.part"):
            part.unlink()


@pytest.fixture(scope="module")
def stop_scene(tmp_path_factory: pytest.TempPathFactory) -> StopScene:
    """The scene of the stop pin, drafted once: the first run's output under the empty scenario, the second survey that rewrites it to one line, and each path of PATHS run once under a recording trace, so every offset knows the path that reaches it."""

    folder = tmp_path_factory.mktemp("stops")
    first, second, _ = surveyed_write_path(folder, "empty")
    out = folder / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    scene = StopScene(
        folder, out, second, out.read_bytes(), report_path(out).read_bytes(), {}
    )
    given = options(out, paths=(), picks=second, max_calls=MAX_CALLS)
    reached: dict[str, dict[int, str]] = {name: {} for name in stop_codes()}
    for path in PATHS:
        scene.reset()
        with along(path, folder, out):
            offsets = reached_offsets(stop_codes(), lambda: attempt(given, frozenset()))
        for name, found in offsets.items():
            for offset in found:
                reached[name].setdefault(offset, path)

    return dataclasses.replace(scene, reached=reached)


@pytest.mark.parametrize(("where", "offset"), STOPS, ids=[f"{w}@{o}" for w, o in STOPS])
def test_a_stop_at_any_instruction_from_the_mint_onward_leaves_no_descriptor_and_no_part_the_next_writer_keeps(
    where: str, offset: int, stop_scene: StopScene
) -> None:
    """From the mint's call to the end of the entry, and through the mint, a stop at any instruction leaves nothing the process keeps or the next writer inherits.

    The stop lands on the path of PATHS that reaches the offset, and the case is skipped by
    name where no path does, a dead instruction: no descriptor while the caller handles the
    exception, none once it is released, no part once the next writer has entered, the output as
    it was or complete; a new instruction tomorrow needs no new case, since the writer stores the
    file the open returned by the next instruction and the name is reclaimed by the sweep.
    """

    code = stop_codes()[where]
    path = stop_scene.reached[where].get(offset)
    if path is None:
        opname = next(
            i.opname for i in dis.get_instructions(code) if i.offset == offset
        )
        pytest.skip(f"no path reaches {where} at offset {offset}, {opname}")

    stop_scene.reset()
    out, folder = stop_scene.out, stop_scene.folder
    given = options(out, paths=(), picks=stop_scene.second, max_calls=MAX_CALLS)
    held = open_descriptors()
    with along(path, folder, out), stopping_at(code, offset) as fired:
        ended, inside = attempt(given, held)

    assert (fired, ended) == ([True], "interrupted"), path
    assert inside == frozenset(), path
    assert open_descriptors() == held, path
    if path == "no output":
        assert not out.exists() or lines_by_kind(out) == (1, 0), path
    else:
        assert sum(lines_by_kind(out)) in (4, 1), path
    draft(given)
    assert open_descriptors() == held, path
    assert not list(folder.glob(".records.jsonl.*.part")), path
    assert lines_by_kind(out) == (1, 0), path


def test_a_stop_inside_a_handlers_cleanup_leaves_the_thread_no_handled_exception() -> (
    None
):
    """A stop at a handled except block's PUSH_EXC_INFO or POP_EXCEPT would leave the block's exception as the thread's handled one; the stop puts back what it found.

    No exception-table entry covers those two instructions, so the unwinding leaves the handled
    exception set and a later refusal on the worker would chain onto it. The handler's own
    POP_EXCEPT and the one of its cleanup block are both stopped at; the
    cleanup block's is reached only when the handler body raises, a dead instruction here, and
    counts for nothing.
    """

    def handling() -> None:
        try:
            raise FileExistsError(errno.EEXIST, "planted")
        except FileExistsError:
            pass

    cleanup = [
        instruction
        for instruction in dis.get_instructions(handling)
        if instruction.opname in ("PUSH_EXC_INFO", "POP_EXCEPT")
    ]
    assert {instruction.opname for instruction in cleanup} == {
        "PUSH_EXC_INFO",
        "POP_EXCEPT",
    }
    reached = []
    for instruction in cleanup:
        with stopping_at(handling.__code__, instruction.offset) as fired:
            try:
                handling()
            except KeyboardInterrupt:
                pass

        if not fired:
            continue

        reached.append(instruction.opname)
        assert sys.exception() is None, instruction.opname
        with pytest.raises(ValueError) as later:
            raise ValueError("later")
        assert later.value.__context__ is None, instruction.opname

    assert reached == ["PUSH_EXC_INFO", "POP_EXCEPT"]


def test_a_part_left_by_a_killed_run_is_gone_after_the_next_writers_entry_and_the_output_untouched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A part a killed run left beside the output is reclaimed by the next writer's entry before it mints, said by count alone, and the output is untouched by it.

    One writer per output at a time: a second concurrent writer on one output was never
    supported, so every part of the reserved shape beside the output is the writer's own.
    """

    first, second, _ = surveyed_write_path(tmp_path, "empty")
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    whole = out.read_bytes()
    left = tmp_path / ".records.jsonl.k1lled00.part"
    left.write_bytes(b"half a line")
    capsys.readouterr()
    draft(options(out, paths=(), picks=second, max_calls=MAX_CALLS))

    said = capsys.readouterr().err
    assert "records: 1 stale part file(s) of an earlier run removed" in said
    assert not left.exists()
    assert not list(tmp_path.glob(".records.jsonl.*.part"))
    assert lines_by_kind(out) == (1, 0)
    assert out.read_bytes() != whole and whole.count(b"\n") == 4


class FailingClose(io.BufferedWriter):
    """A part file whose close closes and then fails, the system's refusal after the descriptor is gone: the raw part the writer minted, wrapped."""

    def close(self) -> None:
        super().close()
        raise OSError(errno.EIO, "planted")


def test_a_rewrite_keeps_the_outputs_mode(tmp_path: Path) -> None:
    """The part takes the output's own mode before it takes its place, so a rewrite never widens or narrows what the operator set on the file; a new output takes the process's umask."""

    first, second, _ = surveyed_write_path(tmp_path, "empty")
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    out.chmod(0o640)

    draft(options(out, paths=(), picks=second, max_calls=MAX_CALLS))

    assert stat.S_IMODE(out.stat().st_mode) == 0o640
    assert lines_by_kind(out) == (1, 0)


def test_a_close_the_system_refuses_after_the_descriptor_is_gone_still_removes_the_part_and_is_placed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A close that closes and then fails, the system's refusal after the descriptor is gone, leaves no part and the output holding every session that ended, the report saying the run did not end whole.

    The refusal is said by the records file's place and the errno's words.
    """

    first, second, lines_after = surveyed_write_path(tmp_path, "resume")
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    mint = draft_writer.minted

    monkeypatch.setattr(draft_writer, "minted", lambda path: FailingClose(mint(path)))
    with pytest.raises(OSError) as caught:
        draft(options(out, paths=(), picks=second, max_calls=MAX_CALLS))

    monkeypatch.undo()
    assert os_words(caught.value) == f"records.jsonl: {os.strerror(errno.EIO)}"
    assert not list(tmp_path.glob(".records.jsonl.*.part"))
    assert sum(lines_by_kind(out)) == lines_after
    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert beside.interrupted is True


def test_the_raw_reader_of_the_records_file_is_reachable_through_the_one_entry_alone() -> (
    None
):
    """A new read site cannot reach the records file but through the entry: the raw reader is a closure of the entry, no attribute of the module, and every reader of the file takes it as a parameter with no default."""

    assert not hasattr(draft_writer, "whole_bytes")
    assert any(
        isinstance(constant, CodeType) and constant.co_name == "whole"
        for constant in draft_writer.read_or_refused.__code__.co_consts
    )
    for reader in (
        draft_writer.existing,
        draft_writer.counted_lines,
        draft_census.records_read,
        draft_writer.read_back,
    ):
        parameter = inspect.signature(reader).parameters["whole"]
        assert parameter.default is inspect.Parameter.empty


def test_a_dry_run_whose_read_is_refused_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dry run reads through the same entry in the mode that writes nothing: a refused read refuses bare, the report beside the file byte-identical."""

    out = tmp_path / "records.jsonl"
    first = picks_options(tmp_path, out)
    draft(first)
    beside = report_path(out).read_bytes()
    monkeypatch.setattr(draft_writer, "read_chunk", short_reads())

    with pytest.raises(ValueError, match=r"^records.jsonl: changed under the read$"):
        plan(replace(first, scripts=FORBIDDEN_SCRIPTS))

    monkeypatch.undo()
    assert report_path(out).read_bytes() == beside


def test_a_bracketed_output_name_finds_its_own_part_and_sweeps_its_own_stale_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The reserved shape is matched by structure, never by a pattern: an output named with brackets sweeps its own stale part, writes through its own part, and leaves none behind."""

    first, second, lines_after = surveyed_write_path(tmp_path, "resume")
    out = tmp_path / "records[1].jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    stale = tmp_path / ".records[1].jsonl.abcdefgh.part"
    stale.write_bytes(b"left behind\n")
    capsys.readouterr()

    draft(options(out, paths=(), picks=second, max_calls=MAX_CALLS))

    assert (stale.exists(), sum(lines_by_kind(out))) == (False, lines_after)
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".part")] == []
    assert (
        "records: 1 stale part file(s) of an earlier run removed"
        in capsys.readouterr().err
    )


def test_a_sibling_outputs_part_under_a_longer_name_is_never_touched(
    tmp_path: Path,
) -> None:
    """A sibling output whose name begins with this one's, its part open while this write runs, keeps its part: the sweep holds the output's name by equality and the token by its class and length, so the longer name's part is no match."""

    first, second, lines_after = surveyed_write_path(tmp_path, "resume")
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    siblings_part = tmp_path / ".records.jsonl.extra.abcdefgh.part"
    with siblings_part.open("wb") as held_open:
        held_open.write(b"a sibling's write in flight\n")
        held_open.flush()

        draft(options(out, paths=(), picks=second, max_calls=MAX_CALLS))

        assert siblings_part.read_bytes() == b"a sibling's write in flight\n"
    assert sum(lines_by_kind(out)) == lines_after
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.endswith(".part")) == [
        ".records.jsonl.extra.abcdefgh.part"
    ]


def test_a_stale_part_of_the_reserved_shape_is_swept_by_the_next_write_and_said_by_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A part an interrupted run left, in the shape the writer reserves and --out refuses, its token of the minted class and length, is the writer's own: the next write removes it first and says how many, never a name; any other shape is untouched."""

    first, second, lines_after = surveyed_write_path(tmp_path, "resume")
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    stale = tmp_path / ".records.jsonl.stale001.part"
    stale.write_bytes(b"left behind\n")
    sibling = tmp_path / "records.jsonl.part"
    sibling.write_bytes(b"a user's own\n")
    capsys.readouterr()

    draft(options(out, paths=(), picks=second, max_calls=MAX_CALLS))

    err = capsys.readouterr().err
    assert (stale.exists(), sibling.read_bytes()) == (False, b"a user's own\n")
    assert sum(lines_by_kind(out)) == lines_after
    assert "records: 1 stale part file(s) of an earlier run removed" in err
    assert "stale001" not in err


def test_a_readback_the_system_refuses_after_the_write_is_the_runs_refusal_and_the_report_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report on disk never claims counts it did not read back: a one-shot refusal of the readback after a whole write is the run's refusal by place and kind.

    The file is complete, and the report says interrupted with the readback's kind and no line
    counts.
    """

    first, second, lines_after = surveyed_write_path(tmp_path, "resume")
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    monkeypatch.setattr(
        draft_writer, "fault_point", injecting("readback", "OSError", [], hard)
    )

    with pytest.raises(OSError, match=r"^records.jsonl: Input/output error$"):
        draft(options(out, paths=(), picks=second, max_calls=MAX_CALLS))

    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert sum(lines_by_kind(out)) == lines_after
    assert beside.picks is not None
    assert (beside.interrupted, beside.picks.unread) == (
        True,
        "records.jsonl: Input/output error",
    )
    assert (beside.picks.trajectories.lines, beside.picks.haystack.lines) == (
        None,
        None,
    )
    assert not list(tmp_path.glob(".records.jsonl.*.part"))
    assert "picks: trajectories: unread line(s)," in capsys.readouterr().err


def test_a_short_write_of_a_new_line_breaks_the_part_which_is_never_promoted(
    tmp_path: Path,
) -> None:
    """The promotion happens only after the part is written whole: a file size limit thirty-two bytes past the kept lines cuts the new line's write short, and the part is removed unpromoted.

    The records file stays byte for byte, and the report says the run did not end whole.
    """

    before, beside = resumed_under_a_file_size_limit(tmp_path, 32)

    assert (beside.interrupted, beside.kept, beside.stacked) == (True, [], [])
    assert before.count(b"\n") == 3


def test_a_short_copy_of_the_kept_lines_removes_the_part_and_keeps_the_file(
    tmp_path: Path,
) -> None:
    """The part's path is fixed before any byte is written: a file size limit thirty-two bytes short of the kept lines cuts their copy short, and the part is removed.

    The records file stays byte for byte, and the report says what the file holds, nothing of
    this run kept.
    """

    before, beside = resumed_under_a_file_size_limit(tmp_path, -32)

    assert (beside.interrupted, beside.kept, beside.stacked) == (True, [], [])
    assert before.count(b"\n") == 3


def test_a_candidates_refusal_before_the_first_session_ends_leaves_the_file_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The system refusing the FIRST session's candidates write ends a resume that drops lines before any session ended: the file stays byte for byte as it was, the part is gone, the report says the run did not end whole.

    Before the fix the exception left the block with an intact part, and finish() moved the
    rewrite into place, replacing the four records with the two retained lines.
    """

    first, second, _ = surveyed_write_path(tmp_path, "resume")
    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(), picks=first, max_calls=MAX_CALLS))
    before = out.read_bytes()
    assert before.count(b"\n") == 4

    def refusing(sink: object, text: str) -> None:
        del sink, text
        raise OSError(errno.ENOSPC, "planted")

    monkeypatch.setattr(draft_candidates.CandidatesWrite, "write", refusing)

    with pytest.raises(OSError):
        draft(options(out, paths=(), picks=second, max_calls=MAX_CALLS))

    assert out.read_bytes() == before
    assert not list(tmp_path.glob(".records.jsonl.*.part"))
    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert (beside.interrupted, beside.kept) == (True, [])

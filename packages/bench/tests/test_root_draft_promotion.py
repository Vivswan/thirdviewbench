"""The kept line reaches the records file as its session ends: the part is promoted at the first end, later lines append to the file itself, each synced, so a kill loses nothing that ended and a rerun drafts the rest alone."""

import errno
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from helpers.root_draft import (
    LOG_A,
    LOG_B,
    SESSION_B,
    UPSTREAM_A,
    UPSTREAM_B,
    UPSTREAM_C,
    log_of,
    options,
    query_request,
    records_of,
    scripted,
)

from thirdviewbench.data.build.draft import candidates as draft_candidates
from thirdviewbench.data.build.draft import writer as draft_writer
from thirdviewbench.data.build.draft.candidates import candidates_path
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.build.draft.writer import report_path
from thirdviewbench.workers import PACKAGE

# Scripted replies too weak to keep, which drop the session as under the standard.
WEAK = {"json": {"queries": ["weak one", "weak two"], "full_detail": "weak all"}}

# The tests folder, which a child interpreter puts first on its path to reach the helpers.
TESTS = PACKAGE / "tests"

# A hold long enough to outlive the test: the child sleeps on it until it is killed.
HOLD_SECONDS = 3600

# The child run, as one script: the helpers' options over the paths handed in, one session at a time, a real clock so the hold is a real sleep.
CHILD = """
import sys
from pathlib import Path
from helpers.root_draft import options
from thirdviewbench.data.audit.call.retry import Clock
from thirdviewbench.data.build.draft.run import draft

out, *paths = sys.argv[1:]
draft(options(Path(out), paths=tuple(Path(p) for p in paths), clock=Clock()))
"""


def child(
    out: Path, paths: tuple[Path, ...], env: dict[str, str]
) -> subprocess.Popen[bytes]:
    """A draft run in a child interpreter over `paths`, the stand-ins' environment handed in."""

    # The helpers first, then the caller's own path, so a run against another source tree reaches it too.
    path = os.pathsep.join(part for part in (str(TESTS), env.get("PYTHONPATH")) if part)

    return subprocess.Popen(
        [sys.executable, "-c", CHILD, str(out), *(str(path) for path in paths)],
        cwd=str(TESTS),
        env={**env, "PYTHONPATH": path},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def ended_on_disk(out: Path) -> set[str]:
    """The sessions whose records are on disk now, by source id, the state the kill is taken at; none for no file."""

    if not out.exists():
        return set()

    return {record.source_id for record in records_of(out)}


def held(ledger: Path) -> bool:
    """Whether the child reached the held request, b's first queries request, which the stand-in records before it holds."""

    if not ledger.exists():
        return False

    return any(
        json.loads(line)["id"] == query_request(SESSION_B, "a")
        for line in ledger.read_text(encoding="utf-8").splitlines()
    )


def test_a_run_killed_mid_flight_keeps_every_session_that_ended_and_a_rerun_drafts_the_rest_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three logs one session at a time, walked a, c, b: a and c end, then b sleeps on a held call, which pauses the run; the process is killed by its pid once two lines are on disk.

    Before the fix the part was promoted once at the run's end, so the kill lost both kept
    lines and the rerun paid for a and c again; now the file holds a (the first end, the part
    moved into place) and c (appended to the file itself), and the rerun sends requests for b
    alone.
    """

    out = tmp_path / "records.jsonl"
    third = tmp_path / "third"
    third.mkdir()
    (third / "three.jsonl").write_text(log_of(UPSTREAM_C, 1), encoding="utf-8")
    paths = (LOG_A, third / "three.jsonl", LOG_B)
    counts = scripted(
        tmp_path,
        monkeypatch,
        {query_request(SESSION_B, "a"): {"hold": HOLD_SECONDS}},
    )
    ledger = counts / "drafts.jsonl"

    process = child(out, paths, dict(os.environ))
    try:
        deadline = time.monotonic() + 120
        while not (held(ledger) and ended_on_disk(out) == {UPSTREAM_A, UPSTREAM_C}):
            if process.poll() is not None:
                raise AssertionError("the child ended before a and c ended and b held")
            if time.monotonic() > deadline:
                raise AssertionError("a and c never ended with b held")
            time.sleep(0.1)
    finally:
        # The child sleeps on its hold until killed, on every path out of the wait.
        if process.poll() is None:
            os.kill(process.pid, signal.SIGKILL)
        process.wait(timeout=30)

    kept_before = ended_on_disk(out)
    asked_before = len(ledger.read_text(encoding="utf-8").splitlines())
    again = draft(options(out, paths=paths))

    assert kept_before == {UPSTREAM_A, UPSTREAM_C}
    assert (again.done, again.selected, again.kept) == (2, [UPSTREAM_B], [UPSTREAM_B])
    appended = ledger.read_text(encoding="utf-8").splitlines()[asked_before:]
    assert {json.loads(line)["id"].split(":")[0] for line in appended} == {SESSION_B}
    assert {record.source_id for record in records_of(out)} == {
        UPSTREAM_A,
        UPSTREAM_B,
        UPSTREAM_C,
    }
    assert not list(tmp_path.glob(".records.jsonl.*.part"))


# A line a kill left without its newline, as the writer meets it: its count is what the run says it cut back.
TORN_LINE = b'{"source": {"name": "reader"}, "source_id": "torn'


def test_a_torn_last_line_of_a_killed_run_is_cut_back_and_said_by_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A kill between the write calls of one line leaves a prefix with no newline: the next run's writer cuts it back to the last complete line, says the bytes cut, and drafts the torn session again, the complete line standing."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    draft(options(out, paths=(LOG_A,)))
    whole = out.read_bytes()
    out.write_bytes(whole + TORN_LINE)

    report = draft(options(out, paths=(LOG_A, LOG_B)))

    assert (
        f"records: a torn last line of a killed run, {len(TORN_LINE)} byte(s), cut back"
        in capsys.readouterr().err
    )
    assert (report.done, report.kept) == (1, [UPSTREAM_B])
    assert out.read_bytes().startswith(whole) and out.read_bytes().endswith(b"\n")
    assert len(records_of(out)) == 2
    assert report_path(out).exists()


def weak_session(session: str) -> dict[str, object]:
    """Scripted replies that drop the session as under the standard."""

    return {
        query_request(session, drafter, round_number): WEAK
        for round_number in (0, 1)
        for drafter in "abc"
    }


def test_a_refused_candidates_write_of_a_session_without_a_line_erases_no_ended_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Logs a, c, b walked one at a time, b dropped as too thin and the system refusing b's candidates write: the records file keeps a and c.

    Before the fix the refusal rolled the records file back to the previous line's start,
    erasing c, a session that had ended, which the rerun then paid for again.
    """

    out = tmp_path / "records.jsonl"
    third = tmp_path / "third"
    third.mkdir()
    (third / "three.jsonl").write_text(log_of(UPSTREAM_C, 1), encoding="utf-8")
    scripted(tmp_path, monkeypatch, weak_session(SESSION_B))
    write = draft_candidates.CandidatesWrite.write

    def refusing(self: draft_candidates.CandidatesWrite, text: str) -> None:
        if SESSION_B in text:
            raise OSError(errno.ENOSPC, "planted")
        write(self, text)

    monkeypatch.setattr(draft_candidates.CandidatesWrite, "write", refusing)

    with pytest.raises(OSError):
        draft(options(out, paths=(LOG_A, third / "three.jsonl", LOG_B)))

    assert {record.source_id for record in records_of(out)} == {
        UPSTREAM_A,
        UPSTREAM_C,
    }
    assert not list(tmp_path.glob(".records.jsonl.*.part"))


def test_a_sessions_candidates_are_written_before_its_records_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each kept session's candidates reach the log before its line reaches the records file, so a kill between the two leaves a session the resume drafts again, never a line whose candidates the log lacks.

    Before the fix the line was written and promoted first.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    order: list[str] = []
    candidates_write = draft_candidates.CandidatesWrite.write
    records_write = draft_writer.RecordsWrite.write

    def noting_candidates(self: draft_candidates.CandidatesWrite, text: str) -> None:
        order.append("candidates")
        candidates_write(self, text)

    def noting_records(self: draft_writer.RecordsWrite, *args: object) -> None:
        order.append("records")
        records_write(self, *args)

    monkeypatch.setattr(draft_candidates.CandidatesWrite, "write", noting_candidates)
    monkeypatch.setattr(draft_writer.RecordsWrite, "write", noting_records)

    report = draft(options(out, paths=(LOG_A, LOG_B)))

    assert report.kept == [UPSTREAM_A, UPSTREAM_B]
    assert order == ["candidates", "records", "candidates", "records"]
    assert candidates_path(out).exists()


def test_a_torn_last_line_is_cut_back_on_a_rerun_that_selects_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A rerun with every session done still enters the one write path when the file ends in a torn line, so the tail is cut back and said rather than left for every later run to meet.

    Before the fix the run returned before the writer when nothing was selected.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    draft(options(out, paths=(LOG_A,)))
    whole = out.read_bytes()
    out.write_bytes(whole + TORN_LINE)

    report = draft(options(out, paths=(LOG_A,)))

    assert (
        f"records: a torn last line of a killed run, {len(TORN_LINE)} byte(s), cut back"
        in capsys.readouterr().err
    )
    assert (report.done, report.selected, report.kept) == (1, [], [])
    assert out.read_bytes() == whole
    assert [record.source_id for record in records_of(out)] == [UPSTREAM_A]

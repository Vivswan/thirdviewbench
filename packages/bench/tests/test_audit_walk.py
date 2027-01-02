"""The audit's one walk apart from the sessions it hands out: what a limited walk holds in memory, and how a sessions worker's death past the retries names the earliest log that can be its cause.

A path the system will not stat is refused by its place among the paths given and the errno's
kind, which the last test pins.
"""

import gc
import os
import threading
import weakref
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.audit import (
    DIED,
    ONE,
    QUESTIONS_FILE,
    READING,
    RETRY,
    SESSIONS_STAND_IN,
    TWO,
    UNREADABLE,
    WORKERS,
    StillClock,
    a_unit,
    exit_and_stderr,
    options,
    turn_uuid,
)

import thirdviewbench.data.audit.run as run_module
import thirdviewbench.data.audit.walk.walk as walk_module
from thirdviewbench.contracts.refusal import Given, log_place
from thirdviewbench.data.audit.run import audit, collected
from thirdviewbench.data.audit.walk.walk import (
    Known,
    Log,
    Read,
    Session,
    Unit,
    log_turns,
)
from thirdviewbench.workers import WorkerError

# Marker lines the sessions parser skips and the stand-in reads for the log's fate: a death before the log's first turn, and one after it.
DIES = b'{"stand-in": "[dies]"}\n'
DIES_AFTER_ONE = b'{"stand-in": "[dies after 1]"}\n'


def test_a_limited_walk_holds_the_selected_sessions_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run's walk of a hundred sessions under --limit 1 keeps one Session once collected: the claims, the sources and the counts are kept per turn, never the sessions past the limit.

    So a limited run's memory is the selected sessions' and not the corpus's; the dry run
    keeps none, which tests/test_audit_report_mode.py pins.
    """

    refs: list[weakref.ref[Session]] = []

    def hundred(*_: object) -> object:
        for number in range(100):
            built = a_unit(["A"], [])
            session_id = f"{number:08x}-1111-4111-8111-111111111111"
            turn = built.turn.model_copy(
                update={"session_id": session_id, "uuid": turn_uuid(number)}
            )
            unit = Unit(turn, built.before, None, None)
            path = tmp_path / f"s{number}.jsonl"
            path.touch()
            log = Log(
                path,
                1,
                Given(f"s{number}.jsonl"),
                Given(f"s{number}.jsonl"),
                number + 1,
                log_place(number + 1, 1),
            )
            session = Session(session_id, log, turn.log_sha256, [turn], [unit])
            refs.append(weakref.ref(session))
            yield session

    monkeypatch.setattr(run_module, "walked", hundred)

    found = collected(
        replace(options(tmp_path / "out"), limit=1), Known(), {}, {}, kept=True
    )
    gc.collect()

    alive = [ref() for ref in refs if ref() is not None]
    assert (found.plan.sessions, found.plan.selected, found.plan.units) == (100, 1, 1)
    assert (found.plan.done, found.plan.turns) == (0, 1)
    assert alive == found.sessions
    assert len(alive) == 1


@pytest.mark.parametrize(
    ("written", "named"),
    [
        ({"a.jsonl": DIES_AFTER_ONE + TWO, "b.jsonl": ONE}, "log 1 under path 1"),
        ({"a.jsonl": ONE, "b.jsonl": DIES + TWO}, "log 1 under path 1"),
        (
            {"a.jsonl": ONE, "b.jsonl": UNREADABLE + TWO, "c.jsonl": DIES + ONE},
            "log 3 under path 1",
        ),
    ],
    ids=[
        "the first log dies after a turn",
        "the second log dies on open",
        "a refused log, then one that dies on open",
    ],
)
def test_a_sessions_worker_dying_past_the_retries_names_the_earliest_log_that_can_be_the_cause(
    written: dict[str, bytes], named: str, tmp_path: Path
) -> None:
    """A worker that dies at every run ends the run past the retries on its error naming the log whose turns were in hand, else the log the run began at, where a death named no log; nothing was audited.

    Held turns do not prove their log whole: the worker writes a log's turns and reads the next
    request with nothing between, so a log that dies after a turn and a whole log followed by one
    that dies on open are one observation, the first log's turns and then the death, and the
    first log is named either way, the earliest the cause can be. After a refusal the run begins
    at the next log, and a death there before any turn names that log.
    """

    logs = tmp_path / "logs"
    logs.mkdir()
    for name, content in written.items():
        (logs / name).write_bytes(content)
    out = tmp_path / "out"
    workers = replace(WORKERS, sessions=SESSIONS_STAND_IN)

    with pytest.raises(WorkerError) as death:
        audit(options(out, paths=(logs,), workers=workers))

    assert str(death.value) == f"{DIED}, while reading {named} or a log after it"
    assert death.value.log == named
    assert not (out / "counts.json").exists()


def test_a_path_the_system_will_not_stat_is_refused_by_its_place_among_the_paths_and_the_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A path the system will not stat is refused by its place among the paths given and the errno's kind, `path 2: File name too long`, naming nothing of its text; the same logs handed one per argument are read whole.

    The incident: an operator's list of logs reached `audit run` as one argument, an unquoted zsh
    word of some 40,000 bytes, and the dry run ended on the system's placeless `File name too
    long`. The one argument here is longer than the system's PATH_MAX, read off pathconf, so the
    stat refuses it before any log is opened and nothing runs past the walk.
    """

    limit = os.pathconf(tmp_path, "PC_PATH_MAX")
    stem = "p" * 60
    count = limit // (len(str(tmp_path / f"{stem}-000.jsonl")) + 1) + 2
    logs = [tmp_path / f"{stem}-{number:03}.jsonl" for number in range(count)]
    for log in logs:
        log.write_bytes(ONE)
    one_word = " ".join(str(log) for log in logs)
    assert len(one_word) > limit
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        "--dry-run",
        "--log-format",
        "claude-code",
    ]
    argv += ["--out", str(tmp_path / "out")]

    code, err = exit_and_stderr([*argv, str(logs[0]), one_word])

    assert (code, err) == ("audit run: path 2: File name too long", "")
    assert capsys.readouterr().out == ""

    code, err = exit_and_stderr([*argv, *map(str, logs)])

    assert (code, err) == (0, "")
    assert capsys.readouterr().out.startswith("plan: 1 sessions, 1 selected, ")


def copies(tmp_path: Path, contents: list[bytes]) -> list[Log]:
    """One log per content under tmp_path, each named s<n>.jsonl and placed as the n-th log under the first path."""

    logs = []
    for number, content in enumerate(contents):
        path = tmp_path / f"s{number}.jsonl"
        path.write_bytes(content)
        name = Given(f"s{number}.jsonl")
        logs.append(Log(path, 1, name, name, number + 1, log_place(number + 1, 1)))

    return logs


def walk_of(
    logs: list[Log], stop: threading.Event, script: Path = WORKERS.sessions
) -> Iterator[object]:
    """log_turns over the logs under the suite's reading, retry and still clock, the real sessions worker unless another script is given."""

    return log_turns(logs, script, READING, False, RETRY, StillClock().clock(), stop)


def test_a_stopped_walk_hands_out_no_further_log_and_reads_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A walk whose stop is set once a log was handed out must hand out no further log and read none of the run's remaining logs, so a stop at once waits for no input.

    The stop is read on either side of a hand-out, not before a worker run alone: six copies of
    the one-session log under one run, the stop set after the first hand-out. Before the fix the
    walk read and handed out the other five, and the draft's second pass kept reading after a
    second interrupt.
    """

    logs = copies(tmp_path, [ONE] * 6)
    stop = threading.Event()
    after_the_stop: list[object] = []
    reading_whole = walk_module.read_of

    def counted(*args: object) -> object:
        if stop.is_set():
            after_the_stop.append(args[0])
        return reading_whole(*args)

    monkeypatch.setattr(walk_module, "read_of", counted)
    walk = walk_of(logs, stop)

    first = next(walk)
    stop.set()
    rest = list(walk)

    assert (getattr(first, "log", None) is logs[0], rest, after_the_stop) == (
        True,
        [],
        [],
    )


def test_a_stop_during_the_final_logs_read_hands_it_out_never(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop that lands while the worker streams the final log's records must leave that log unhanded at the run's end, where the log in hand is otherwise handed out whole: the stop is read before every hand-out, the end-of-run one included.

    Three copies of the one-session log; the stop is set as the final log's first record comes
    off the worker. Before the fix the end of the run handed the final log out regardless.
    """

    logs = copies(tmp_path, [ONE] * 3)
    stop = threading.Event()
    reading_lines = walk_module.after_the_reading

    def stopping_at_the_final_log(*args: object) -> object:
        for record in reading_lines(*args):
            yield record
            if record.path == str(logs[-1].path):
                stop.set()

    monkeypatch.setattr(walk_module, "after_the_reading", stopping_at_the_final_log)

    handed_out = [item.log for item in walk_of(logs, stop) if isinstance(item, Read)]

    assert handed_out == logs[:2]


def test_a_refusal_reported_after_the_stop_hands_out_the_log_before_it_never(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker's refusal of a log that comes with the stop must leave the log before it unhanded, where the refusal otherwise proves that log whole and hands it out: the stop is read before every hand-out, the refusal arm's included.

    The stand-in worker refuses the second log; the stop is set as its refusal comes off the
    worker. The refusal's own notice still comes, the worker's word on what it refused. Before
    the fix the refusal arm handed the first log out regardless.
    """

    logs = copies(tmp_path, [ONE, UNREADABLE + TWO])
    stop = threading.Event()
    reading_lines = walk_module.after_the_reading

    def stopping_at_the_refusal(*args: object) -> object:
        try:
            yield from reading_lines(*args)
        except WorkerError:
            stop.set()
            raise

    monkeypatch.setattr(walk_module, "after_the_reading", stopping_at_the_refusal)

    handed_out = [
        item
        for item in walk_of(logs, stop, SESSIONS_STAND_IN)
        if isinstance(item, Read)
    ]

    assert handed_out == []


def test_a_stop_while_the_requests_file_is_prepared_starts_no_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop that lands while a run's requests file is being prepared must start no sessions worker and hand out nothing: the stop is read before the first pull, which is what starts the worker, not before the preparation alone.

    Before the fix the worker started and read every log of the run after the stop.
    """

    logs = copies(tmp_path, [ONE] * 2)
    stop = threading.Event()
    started: list[str] = []
    preparing = walk_module.requests_file
    running = walk_module.run_worker

    def stopping_after_preparing(*args: object) -> object:
        prepared = preparing(*args)
        stop.set()
        return prepared

    def counted(*args: object, **kwargs: object) -> object:
        started.append("started")
        yield from running(*args, **kwargs)

    monkeypatch.setattr(walk_module, "requests_file", stopping_after_preparing)
    monkeypatch.setattr(walk_module, "run_worker", counted)

    handed_out = [item for item in walk_of(logs, stop) if isinstance(item, Read)]

    assert (handed_out, started) == ([], [])


def test_a_stop_during_the_reading_lines_check_pulls_no_record_from_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop that lands while the worker's reading line is being checked must pull no record from the worker, so the run ends with nothing read: the stop is read before every pull from the worker, the reading line's successor included.

    The reading check sets the stop; the worker's lines are counted after it. Before the fix the
    check and the next record came in one pull, so a turn was still parsed after the stop.
    """

    logs = copies(tmp_path, [ONE])
    stop = threading.Event()
    pulled_after_the_stop: list[object] = []
    running = walk_module.run_worker

    class StoppingReading(type(READING)):
        def refuse_other_reading(self, line: object) -> None:
            stop.set()
            super().refuse_other_reading(line)

    def counted(*args: object, **kwargs: object) -> object:
        for line in running(*args, **kwargs):
            if stop.is_set():
                pulled_after_the_stop.append(line)
            yield line

    monkeypatch.setattr(walk_module, "run_worker", counted)
    reading = StoppingReading(READING.log_format, READING.relay_patterns)
    walk = log_turns(
        logs, WORKERS.sessions, reading, False, RETRY, StillClock().clock(), stop
    )

    handed_out = [item for item in walk if isinstance(item, Read)]

    assert (handed_out, pulled_after_the_stop) == ([], [])

"""The audit over the hand-written logs under tests/data/audit, with stand-ins for the classify and render workers: no network, no browser."""

import argparse
import contextlib
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import BaseModel

import thirdviewbench.audit.walk as walk_module
from thirdviewbench.audit.known import read_known
from thirdviewbench.audit.run import Options, Views, Workers, audit, plan
from thirdviewbench.audit.tokens import Tokenizer, reference_tokenizer, word_count
from thirdviewbench.audit.walk import reply_before, session_files
from thirdviewbench.cli import build_parser, output_folder
from thirdviewbench.contracts.audit import AuditRecord, Counts, Plan, Recall
from thirdviewbench.contracts.sessions import Turn
from thirdviewbench.workers import ROOT, WorkerError

DATA = ROOT / "tests" / "data" / "audit"
LOGS = DATA / "sessions"
SESSION_ONE = "11111111-1111-4111-8111-111111111111"
ONE = (LOGS / "one.jsonl").read_bytes()
AGENT_LOG = LOGS / "agent-0a0a0a0a.jsonl"

STAND_INS = ROOT / "tests" / "helpers" / "workers"
FORBIDDEN = STAND_INS / "forbidden.mts"
WORKERS = Workers(classify=STAND_INS / "classify.mts", render=STAND_INS / "render.mts")
WORDS = Tokenizer("words", word_count)
KNOWN = read_known(DATA / "known.tsv")

# The expected files name the repository root as <root>, which every comparison fills in.
EXPECTED_RECORDS = (
    (DATA / "records.jsonl").read_text(encoding="utf-8").replace("<root>", str(ROOT))
)
EXPECTED_COUNTS = (DATA / "counts.json").read_text(encoding="utf-8")
EXPECTED_LINES = EXPECTED_RECORDS.splitlines(keepends=True)


def options(
    out: Path,
    *,
    paths: tuple[Path, ...] = (LOGS,),
    views: Views = "both",
    threshold: float = 0.5,
    limit: int | None = None,
    workers: Workers = WORKERS,
    tokenizer: Tokenizer = WORDS,
) -> Options:
    """One run's options over the hand-written logs, every worker but sessions a stand-in."""

    return Options(
        paths=paths,
        out=out,
        known=KNOWN,
        model="stand-in-model",
        threshold=threshold,
        limit=limit,
        views=views,
        workers=workers,
        tokenizer=tokenizer,
    )


def records_text(out: Path) -> str:
    """records.jsonl as written, empty when the run wrote none."""

    path = out / "records.jsonl"
    if not path.exists():
        return ""

    return path.read_text(encoding="utf-8")


def copy_name(content: bytes) -> str:
    """The name a copy of these bytes of session one takes under sessions/."""

    return f"{SESSION_ONE}-{sha256(content).hexdigest()[:8]}.jsonl"


def copies(out: Path) -> list[str]:
    """The names under sessions/, sorted, or none when the folder is not there."""

    folder = out / "sessions"
    if not folder.exists():
        return []

    return sorted(path.name for path in folder.iterdir())


def log_line(record: dict[str, object]) -> bytes:
    """One record of a hand-built session log."""

    return json.dumps(record).encode() + b"\n"


def records_of(out: Path) -> list[AuditRecord]:
    """records.jsonl as written, parsed."""

    return [
        AuditRecord.model_validate_json(line) for line in records_text(out).splitlines()
    ]


def no_encoding(text: str) -> int:
    """A count whose encoding never loads."""

    raise RuntimeError(f"no encoding to count {len(text)} characters with")


def a_turn(index: int, replies: list[str]) -> Turn:
    """A turn of one hand-built session, with or without replies of its own."""

    return Turn(
        session_id="s",
        path="s.jsonl",
        turn_index=index,
        uuid=f"u{index}",
        timestamp="t",
        text="hi",
        assistant_texts=replies,
    )


def test_a_run_writes_the_records_the_counts_and_the_flagged_log(
    tmp_path: Path,
) -> None:
    """The record per turn, the counts over them, and the byte-identical copy of a flagged log drift silently without this pin.

    The refusal turn, the leaf without an overall, the reply one turn back, the full-page rule
    and the recall check all sit in the expected files.
    """

    out = tmp_path / "out"

    counts = audit(options(out))

    assert records_text(out) == EXPECTED_RECORDS
    assert (out / "counts.json").read_text(encoding="utf-8") == EXPECTED_COUNTS
    assert counts == Counts.model_validate_json(EXPECTED_COUNTS)
    assert copies(out) == [copy_name(ONE)]
    assert (out / "sessions" / copy_name(ONE)).read_bytes() == ONE


def test_overlapping_paths_audit_each_turn_once(tmp_path: Path) -> None:
    """A folder and a log inside it name that log twice. A walk that read it twice would double the records and the calls silently."""

    out = tmp_path / "out"

    audit(options(out, paths=(LOGS, LOGS / "one.jsonl")))

    assert records_text(out) == EXPECTED_RECORDS


@pytest.mark.parametrize(
    ("views", "limit", "paths", "expected"),
    [
        (
            "both",
            None,
            (LOGS,),
            Plan(sessions=2, done=0, selected=2, turns=8, units=6, calls=18),
        ),
        (
            "both",
            1,
            (LOGS,),
            Plan(sessions=2, done=0, selected=1, turns=5, units=4, calls=12),
        ),
        (
            "text",
            None,
            (LOGS,),
            Plan(sessions=2, done=0, selected=2, turns=8, units=6, calls=12),
        ),
        (
            "both",
            None,
            (LOGS / "one.jsonl", LOGS),
            Plan(sessions=2, done=0, selected=2, turns=8, units=6, calls=18),
        ),
    ],
    ids=["both views", "the first session", "text views", "overlapping paths"],
)
def test_a_dry_run_counts_the_walk_and_calls_and_writes_nothing(
    views: Views,
    limit: int | None,
    paths: tuple[Path, ...],
    expected: Plan,
    tmp_path: Path,
) -> None:
    """A dry run that sent a call or created the out folder would drift silently: with every worker but sessions forbidden, it must count the walk alone."""

    out = tmp_path / "never-made"
    forbidden = Workers(classify=FORBIDDEN, render=FORBIDDEN)

    assert (
        plan(options(out, views=views, limit=limit, paths=paths, workers=forbidden))
        == expected
    )
    assert not out.exists()


def test_a_limited_run_then_a_rerun_resume_where_the_records_end(
    tmp_path: Path,
) -> None:
    """A rerun that audited a recorded session again, or skipped a pending one, would drift silently: the first session under --limit 1, then the rest, is the whole file once."""

    out = tmp_path / "out"

    audit(options(out, limit=1))

    assert records_text(out) == "".join(EXPECTED_LINES[:4])
    assert plan(options(out)) == Plan(
        sessions=2, done=1, selected=1, turns=3, units=2, calls=6
    )

    audit(options(out))

    assert records_text(out) == EXPECTED_RECORDS


def test_a_rerun_finishes_a_session_recorded_in_part_and_copies_its_log(
    tmp_path: Path,
) -> None:
    """A run that failed inside a session leaves its first turns recorded and, when the copy failed too, no log under sessions/. A rerun that skipped the session, or copied only what it classified itself, would drift silently."""

    out = tmp_path / "out"
    out.mkdir()
    (out / "records.jsonl").write_text(EXPECTED_LINES[0], encoding="utf-8")

    audit(options(out))

    assert records_text(out) == EXPECTED_RECORDS
    assert (out / "sessions" / copy_name(ONE)).read_bytes() == ONE


def test_text_views_ask_two_calls_and_render_nothing(tmp_path: Path) -> None:
    """Under --views text the third call and the render must go, and nothing else may change. The render stand-in is forbidden, so a render would fail the run."""

    out = tmp_path / "out"

    counts = audit(
        options(
            out,
            views="text",
            workers=Workers(classify=WORKERS.classify, render=FORBIDDEN),
        )
    )

    expected = [
        AuditRecord.model_validate_json(line).model_copy(update={"third_view": None})
        for line in EXPECTED_LINES
    ]
    assert records_of(out) == expected
    assert counts.calls == 12


def test_the_threshold_gates_the_positives_the_leaves_and_the_copy(
    tmp_path: Path,
) -> None:
    """A positive, a leaf hit, a recall hit, or a flagged copy under a threshold the overall answer never reaches would drift silently."""

    out = tmp_path / "out"

    counts = audit(options(out, threshold=0.95))

    expected = Counts.model_validate_json(EXPECTED_COUNTS)
    unreached = expected.model_copy(
        update={
            "positives": 0,
            "leaves": dict.fromkeys(expected.leaves, 0),
            "restated_rule": 0,
            "recall": Recall(known=5, seen=4, positive=0),
            "threshold": 0.95,
        }
    )
    assert counts == unreached
    assert [record.positive for record in records_of(out)] == [False] * 6
    assert not (out / "sessions").exists()


@pytest.mark.parametrize(
    ("threshold", "tokenizer", "reason"),
    [
        (0.6, WORDS, "under the threshold 0.5, not words under 0.6"),
        (
            0.5,
            Tokenizer("other", word_count),
            "with the tokenizer words under the threshold 0.5, not other under 0.5",
        ),
    ],
    ids=["another threshold", "another tokenizer"],
)
def test_a_rerun_under_another_threshold_or_tokenizer_is_refused(
    threshold: float, tokenizer: Tokenizer, reason: str, tmp_path: Path
) -> None:
    """Records read under one threshold and counted with one tokenizer, extended under another, would leave records.jsonl and counts.json disagreeing silently."""

    out = tmp_path / "out"
    audit(options(out, limit=1))

    with pytest.raises(ValueError, match=reason):
        audit(options(out, threshold=threshold, tokenizer=tokenizer))

    with pytest.raises(ValueError, match=reason):
        plan(options(out, threshold=threshold, tokenizer=tokenizer))


def test_a_worker_failure_leaves_the_records_before_it_standing(tmp_path: Path) -> None:
    """A run that buffered a session's records until its end would lose the paid calls before a failure, and a counts.json left from the run before would describe records that no longer match it.

    The failure's line must name the request order find, second view.
    """

    out = tmp_path / "out"
    out.mkdir()
    (out / "records.jsonl").write_text(EXPECTED_LINES[0], encoding="utf-8")
    (out / "counts.json").write_text("{}", encoding="utf-8")

    with pytest.raises(WorkerError) as failure:
        audit(options(out, paths=(DATA / "failing.jsonl",), views="text"))

    assert failure.value.report == {
        "error": "POST /v1/decisions: the stand-in was asked to fail",
        "path": "-",
        "line": 3,
    }
    assert [(record.turn_index, record.uuid[:8]) for record in records_of(out)] == [
        (1, "0a0a0003"),
        (1, "0c0c0003"),
    ]
    assert not (out / "counts.json").exists()


def test_two_copies_of_one_log_are_one_session_counted_and_audited_once(
    tmp_path: Path,
) -> None:
    """A synced projects folder holds a session twice under two paths. A plan that counted the id twice, or a run that audited the copy again, would drift silently."""

    out = tmp_path / "out"
    copies = []
    for name in ("first", "second"):
        copy = tmp_path / name / "one.jsonl"
        copy.parent.mkdir()
        copy.write_bytes((LOGS / "one.jsonl").read_bytes())
        copies.append(copy)

    assert plan(options(out, paths=tuple(copies))) == Plan(
        sessions=1, done=0, selected=1, turns=5, units=4, calls=12
    )

    audit(options(out, paths=tuple(copies)))

    assert len(records_of(out)) == 4
    assert plan(options(out, paths=tuple(copies))) == Plan(
        sessions=1, done=1, selected=0, turns=0, units=0, calls=0
    )


def refusing_copy(path: Path, session_id: str, out: Path) -> None:
    """A copy that fails as a full disk would, once the records are flushed."""

    raise OSError(f"copy of {path.name} for {session_id} under {out.name} refused")


def test_a_grown_log_moved_after_a_failed_copy_still_gets_its_positives_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every recorded positive turn ends a run inside a saved copy, whatever path its log sits at by then.

    The short log is audited and copied, grown with a second positive and audited again with the copy
    failing after the records flush, then moved to another input path with the short log back at the
    first. The retry has nothing left to audit and must still save a copy holding the second positive.
    """

    out = tmp_path / "out"
    first = tmp_path / "a" / "one.jsonl"
    second = tmp_path / "b" / "one.jsonl"
    first.parent.mkdir()
    second.parent.mkdir()
    lines = ONE.splitlines(keepends=True)
    short = b"".join(lines[:3])
    grown = b"".join(lines).replace(b'"Thanks."', b'"Thanks. [pushback]"')

    first.write_bytes(short)
    audit(options(out, paths=(first,)))

    assert copies(out) == [copy_name(short)]

    first.write_bytes(grown)
    monkeypatch.setattr("thirdviewbench.audit.run.ensure_copy", refusing_copy)
    with pytest.raises(OSError, match="refused"):
        audit(options(out, paths=(first,)))

    assert (len(records_of(out)), copies(out)) == (4, [copy_name(short)])

    monkeypatch.undo()
    second.write_bytes(grown)
    first.write_bytes(short)
    counts = audit(options(out, paths=(first, second)))

    assert (counts.positives, counts.uncovered) == (2, [])
    assert copies(out) == sorted([copy_name(short), copy_name(grown)])
    assert (out / "sessions" / copy_name(grown)).read_bytes() == grown


def test_a_log_renamed_after_its_audit_resumes_without_error(tmp_path: Path) -> None:
    """A log that moved since its turns were recorded is no error when a saved copy holds its positives.

    The resume selects the new log's turns alone, appends them, and writes counts.json.
    """

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(ONE)
    audit(options(out, paths=(log,)))

    renamed = log.with_name("renamed.jsonl")
    log.rename(renamed)
    paths = (renamed, LOGS / "two.jsonl")

    assert plan(options(out, paths=paths)) == Plan(
        sessions=2, done=1, selected=1, turns=3, units=2, calls=6
    )

    counts = audit(options(out, paths=paths))

    assert (counts.turns, counts.positives, counts.uncovered) == (6, 1, [])
    assert copies(out) == [copy_name(ONE)]
    assert (out / "counts.json").exists()


def test_a_positive_no_log_and_no_copy_holds_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A positive whose log is gone before its copy was made cannot be covered. Passing it silently would hide a missing raw file from the reader."""

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(ONE)
    audit(options(out, paths=(log,)))
    (out / "sessions" / copy_name(ONE)).unlink()
    log.unlink()

    counts = audit(options(out, paths=(LOGS / "two.jsonl",)))

    assert counts.uncovered == ["0a0a0003-0000-4000-8000-000000000000"]
    assert (
        "1 positive turn(s) with no saved copy: 0a0a0003-0000-4000-8000-000000000000"
        in capsys.readouterr().err
    )
    assert copies(out) == []


def test_divergent_copies_of_a_session_count_once_and_are_each_kept(
    tmp_path: Path,
) -> None:
    """Two logs share a session id and its first turn and diverge after it.

    A plan counting one copy's turns would hide the other's, and a copy replacing the other's would
    lose a positive, so the turns count by uuid across both and each flagged file is kept.
    """

    out = tmp_path / "out"
    first = tmp_path / "a" / "one.jsonl"
    second = tmp_path / "b" / "one.jsonl"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(ONE)
    divergent = (
        ONE.splitlines(keepends=True)[0]
        + log_line(
            {
                "type": "assistant",
                "sessionId": SESSION_ONE,
                "uuid": "0a0a0011-0000-4000-8000-000000000000",
                "timestamp": "2026-01-03T09:00:06.000Z",
                "message": {
                    "id": "msg_a9",
                    "role": "assistant",
                    "model": "example-model",
                    "content": [{"type": "text", "text": "Different."}],
                },
            }
        )
        + log_line(
            {
                "type": "user",
                "sessionId": SESSION_ONE,
                "uuid": "0a0a0012-0000-4000-8000-000000000000",
                "timestamp": "2026-01-03T09:01:00.000Z",
                "message": {"role": "user", "content": "Fine. [pushback]"},
            }
        )
    )
    second.write_bytes(divergent)

    assert plan(options(out, paths=(first, second))) == Plan(
        sessions=1, done=0, selected=1, turns=6, units=5, calls=15
    )

    counts = audit(options(out, paths=(first, second)))

    assert (counts.turns, counts.positives) == (5, 2)
    assert copies(out) == sorted([copy_name(ONE), copy_name(divergent)])
    assert (out / "sessions" / copy_name(ONE)).read_bytes() == ONE
    assert (out / "sessions" / copy_name(divergent)).read_bytes() == divergent


def test_a_copy_with_a_cut_last_line_still_covers_its_positives(tmp_path: Path) -> None:
    """A live log's last line can end midway through a UTF-8 character.

    The sessions worker skips that line, so the saved copy carries it, and a resume that read the copy
    as text would fail before counts.json is written. Each line decodes on its own instead, and the
    resume runs against another log, so the copy alone must hold the positive.
    """

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    cut = ONE + b"\xe2\x80"
    log.write_bytes(cut)
    audit(options(out, paths=(log,)))

    assert (len(records_of(out)), copies(out)) == (4, [copy_name(cut)])

    counts = audit(options(out, paths=(LOGS / "two.jsonl",)))

    assert (counts.turns, counts.uncovered) == (6, [])


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        ((LOGS,), [LOGS / "one.jsonl", LOGS / "two.jsonl"]),
        ((AGENT_LOG,), [AGENT_LOG]),
        ((LOGS, AGENT_LOG), [LOGS / "one.jsonl", LOGS / "two.jsonl", AGENT_LOG]),
    ],
    ids=["a folder walk", "an explicit path", "a folder and the log named outright"],
)
def test_a_folder_walk_skips_the_subagent_logs_and_an_explicit_path_reads_one(
    paths: tuple[Path, ...], expected: list[Path]
) -> None:
    """The sessions worker reads a subagent transcript's agent-*.jsonl records as sidechain and yields no turn for them.

    A walk that handed them to the sessions worker would spend the run on them, and one that refused
    a log named outright would hide what the reader asked for.
    """

    assert list(session_files(paths)) == expected


def test_the_walk_runs_one_sessions_worker_over_every_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker process per log would pass every other test and cost each log a process start, minutes over a projects folder: two logs must be one run over a requests file, gone once the run is over."""

    requests_files: list[Path] = []
    run = walk_module.run_worker

    def counted(
        script: Path,
        args: Sequence[str],
        requests: Iterable[BaseModel],
        record: type[Turn],
    ) -> Iterator[Turn]:
        requests_files.append(Path(args[0]))
        return run(script, args, requests, record)

    monkeypatch.setattr(walk_module, "run_worker", counted)

    counts = plan(options(tmp_path / "out"))

    assert counts.sessions == 2
    assert [path.exists() for path in requests_files] == [False]


def test_a_log_that_cannot_be_read_ends_the_run_naming_it(tmp_path: Path) -> None:
    """The failure line must name the log and its request, not the requests file the walk wrote and removed, which a reader could not open."""

    missing = tmp_path / "missing.jsonl"

    with pytest.raises(
        WorkerError, match=re.escape(f"on {missing}: ENOENT: cannot read the log")
    ) as failure:
        plan(options(tmp_path / "out", paths=(LOGS / "one.jsonl", missing)))

    assert failure.value.report == {
        "error": "ENOENT: cannot read the log",
        "path": str(missing),
        "request": 2,
    }


def test_a_sessions_folder_that_cannot_be_listed_is_refused(tmp_path: Path) -> None:
    """A sessions/ the run cannot list would otherwise read as no saved copies and report every positive uncovered. A file where the folder should be is one such."""

    out = tmp_path / "out"
    out.mkdir()
    (out / "sessions").write_text("not a folder", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        audit(options(out))


def test_the_tokenizer_loads_before_the_first_paid_call(tmp_path: Path) -> None:
    """An encoding that loads on the first count, after the classifications, would lose them when the load fails. With every call forbidden, the load's own error must be the one raised, before any record."""

    out = tmp_path / "out"
    unloadable = Tokenizer("unloadable", no_encoding)

    with pytest.raises(RuntimeError, match="no encoding"):
        audit(
            options(
                out,
                tokenizer=unloadable,
                workers=Workers(classify=FORBIDDEN, render=FORBIDDEN),
            )
        )

    assert records_text(out) == ""


@pytest.mark.parametrize(
    ("index", "expected"),
    [(0, None), (1, ("x\n\ny", 0)), (3, ("x\n\ny", 2))],
    ids=["nothing before", "its own replies", "two turns back"],
)
def test_reply_before_walks_back_to_the_latest_turn_with_a_reply(
    index: int, expected: tuple[str, int] | None
) -> None:
    """A turn that follows an error alone has no reply of its own. A search that stopped at it would audit nothing for the reply the reader last saw."""

    turns = [a_turn(0, []), a_turn(1, ["x", "y"]), a_turn(2, []), a_turn(3, [])]

    assert reply_before(turns, index) == expected


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("session8\tturn_idx\n11111111\t1\n", "have no turn_uuid8 column"),
        (
            "session8\tturn_idx\tturn_uuid8\n\t1\t0a0a0003\n",
            ":2: a known pair needs session8",
        ),
        (
            "session8\tturn_idx\tturn_uuid8\n11111111\t\t\n",
            ":2: a known pair needs session8",
        ),
        (
            "session8\tturn_idx\tturn_uuid8\n11111111\n",
            ":2: a known pair needs session8",
        ),
        (
            "session8\tturn_idx\tturn_uuid8\n11111111\tone\t\n",
            ":2: turn_idx 'one' is not an integer",
        ),
    ],
    ids=[
        "a column missing",
        "no session prefix",
        "no turn field",
        "a short row",
        "a turn index that is no integer",
    ],
)
def test_known_pairs_outside_the_shape_are_refused_by_line(
    text: str, reason: str, tmp_path: Path
) -> None:
    """A pair with no session or no turn would match nothing or everything and skew the recall check silently. A short or misspelt row must name its line, not crash."""

    path = tmp_path / "known.tsv"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=reason):
        read_known(path)


@pytest.mark.parametrize(
    "flags",
    [
        ["--threshold", "nan"],
        ["--threshold", "1.5"],
        ["--threshold", "-0.1"],
        ["--limit", "-1"],
        ["--out", str(ROOT / "src" / "audit-out")],
        ["--known", str(DATA / "missing.tsv")],
    ],
    ids=[
        "threshold nan",
        "threshold above one",
        "threshold below zero",
        "limit below zero",
        "out inside the repository",
        "known file missing",
    ],
)
def test_the_command_line_refuses_what_the_run_cannot_take(
    flags: list[str], tmp_path: Path
) -> None:
    """Each flag the run cannot take is refused at the command line with exit 2.

    A NaN threshold reads as no positives and a null threshold the contract rejects, a negative limit
    plans one session and then raises, an --out inside the repository lands measured data beside the
    code, and a missing --known would surface after the paid calls.
    """

    given = {"--out": str(tmp_path / "out")}
    given.update(zip(flags[::2], flags[1::2], strict=True))
    argv = ["audit", str(LOGS), *(part for pair in given.items() for part in pair)]

    with pytest.raises(SystemExit) as refusal:
        build_parser().parse_args(argv)

    assert refusal.value.code == 2


def test_the_command_line_takes_an_out_under_work_without_creating_it() -> None:
    """The layout keeps the audit's output inside the checkout under work/, which git ignores. A guard that refused every path under the root would refuse it, and the parse creates nothing."""

    out = ROOT / "work" / "audit-out"
    existed = out.exists()

    args = build_parser().parse_args(["audit", str(LOGS), "--out", str(out)])

    assert args.out == out.resolve()
    assert out.exists() == existed


@contextlib.contextmanager
def scratch_checkout(tmp_path: Path) -> Iterator[Path]:
    """A git checkout under tmp_path holding this repository's ignore rules and nothing else, gone when the block ends however it ends, so the guard is asked about folders made and unmade at will, never the real ones."""

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    try:
        subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
        shutil.copy(ROOT / ".gitignore", checkout / ".gitignore")
        yield checkout
    finally:
        shutil.rmtree(checkout)


@pytest.mark.parametrize(
    ("folder", "present"),
    [
        ("work/audit", False),
        ("work/audit", True),
        ("work", False),
        ("work", True),
        ("work/", False),
        ("private", False),
        ("private", True),
        ("generated", False),
    ],
    ids=[
        "work/audit absent",
        "work/audit present",
        "work absent",
        "work present",
        "work with a slash",
        "private absent",
        "private present",
        "generated absent",
    ],
)
def test_out_under_an_ignored_folder_is_taken_before_and_after_the_folder_exists(
    folder: str, present: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder-only rule such as /work/ is, to git, no match for a bare name that does not exist yet. A guard that asked about the bare folder refused --out work until the first run had made it."""

    with scratch_checkout(tmp_path) as checkout:
        monkeypatch.setattr("thirdviewbench.cli.ROOT", checkout)
        if present:
            (checkout / folder).mkdir(parents=True)

        assert output_folder(f"{checkout}/{folder}") == (checkout / folder).resolve()


@pytest.mark.parametrize(
    ("folder", "present"),
    [
        ("data/public", False),
        ("data/public", True),
        ("data/public/", False),
        ("data/public/x", False),
        ("src/audit-out", False),
    ],
    ids=[
        "data/public absent",
        "data/public present",
        "data/public with a slash",
        "nested under data/public",
        "src",
    ],
)
def test_out_where_git_would_track_it_is_refused_naming_the_rule(
    folder: str, present: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The re-include !/data/public/ is folder-only too, so asked about the bare absent name git calls data/public ignored. A guard that asked that way let the audit copy whole session logs into the tracked tier."""

    with scratch_checkout(tmp_path) as checkout:
        monkeypatch.setattr("thirdviewbench.cli.ROOT", checkout)
        if present:
            (checkout / folder).mkdir(parents=True)

        with pytest.raises(
            argparse.ArgumentTypeError, match="where git would track it"
        ):
            output_folder(f"{checkout}/{folder}")


def test_out_is_judged_as_a_folder_and_not_by_one_file_the_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rule over the one name records.jsonl, here in .git/info/exclude, would admit a folder in the tracked tier to a guard that asked about that file, while the run writes counts.json, renders/ and whole session copies beside it."""

    with scratch_checkout(tmp_path) as checkout:
        info = checkout / ".git" / "info"
        info.mkdir(exist_ok=True)
        (info / "exclude").write_text("records.jsonl\n", encoding="utf-8")
        monkeypatch.setattr("thirdviewbench.cli.ROOT", checkout)

        with pytest.raises(
            argparse.ArgumentTypeError, match="where git would track it"
        ):
            output_folder(f"{checkout}/data/public/audit")


def test_out_at_a_file_is_refused_as_one_inside_the_repository_and_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked with a trailing slash, git answers for a folder of the file's name, ignored under work/, and a file outside the repository met the outside return before any check. Either way the run's own mkdir would fail later with less to say."""

    with scratch_checkout(tmp_path) as checkout:
        monkeypatch.setattr("thirdviewbench.cli.ROOT", checkout)
        notes = checkout / "work" / "notes.txt"
        notes.parent.mkdir()
        notes.write_text("kept\n", encoding="utf-8")

        with pytest.raises(argparse.ArgumentTypeError, match="is a file, not a folder"):
            output_folder(str(notes))

    with (
        tempfile.NamedTemporaryFile(suffix=".txt") as outside,
        pytest.raises(argparse.ArgumentTypeError, match="is a file, not a folder"),
    ):
        output_folder(outside.name)


def test_out_is_refused_by_name_when_git_cannot_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outside a checkout git exits 128, not 1. Read as not ignored, the refusal would send the reader to a folder git ignores, which git could not have judged either."""

    monkeypatch.setattr("thirdviewbench.cli.ROOT", tmp_path)

    with pytest.raises(argparse.ArgumentTypeError, match="git could not answer"):
        output_folder(str(tmp_path / "work" / "audit"))


def test_the_reference_tokenizer_counts_a_special_token_spelling_as_text() -> None:
    """A reply that spells a special token makes tiktoken's encode raise, and read as a special token it would count as one.

    Read as text it is seven o200k_base tokens. Runs where the tokens extra is installed.
    """

    pytest.importorskip("tiktoken")
    tokenizer = reference_tokenizer()

    assert tokenizer.name == "tiktoken o200k_base"
    assert tokenizer.count("<|endoftext|>") == 7
    assert tokenizer.count("Done. <|endoftext|> Nothing more.") == 12

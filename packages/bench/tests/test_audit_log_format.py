"""The audit's records under the format adapters: the two fields on every record and the run record, the resume refused across adapters and patterns files, the walk's subagent rule, the draft's settings."""

import hashlib
import json
import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pytest
from helpers.audit import (
    EXPECTED_RECORDS,
    FORBIDDEN_CLASSIFY,
    LOGS,
    PLANTED,
    QUESTIONS_FILE,
    READING,
    SESSIONS_STAND_IN,
    WORKERS,
    Workers,
    copies,
    copy_name,
    exit_and_stderr,
    options,
    records_of,
    records_text,
    store_at,
    store_of,
)
from helpers.endpoint import AUDIT_ARGV
from helpers.root_draft import FORBIDDEN_SCRIPTS, folder_given
from helpers.root_draft import LOGS as DRAFT_LOGS
from helpers.root_draft import options as draft_options
from helpers.root_draft import records_of as records_of_draft

from thirdviewbench.contracts.audit import AuditRecord, Copy
from thirdviewbench.contracts.refusal import Given, log_place
from thirdviewbench.contracts.sessions import (
    FilePatterns,
    NoPatterns,
    generic_session_key,
)
from thirdviewbench.data.audit.call.retry import Clock, Retry
from thirdviewbench.data.audit.records.cover import (
    INDEX,
    Lines,
    copied_sessions,
    stored_of,
)
from thirdviewbench.data.audit.records.records import read_records
from thirdviewbench.data.audit.run import Options, audit, existing, plan
from thirdviewbench.data.audit.walk.walk import Log, Reading, session_files
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.data.build.draft.writer import report_path
from thirdviewbench.readers.relay_patterns import read_patterns
from thirdviewbench.workers import GATEWAY, PACKAGE, SCRIPTS, WorkerError, launch_args

PATTERNS = GATEWAY / "tests" / "data" / "sessions" / "relay-patterns.json"
CALIBRATION = PACKAGE / "tests" / "data" / "calibration"
AGENT_LOG = LOGS / "agent-0a0a0a0a.jsonl"

# A log hash no copy of a store holds: a record naming it rests on no copy.
NO_COPY = "0" * 64

# The two fields as every record of a run under no patterns file writes them, compact as records.jsonl is.
NONE_FIELDS = '"log_format":"claude-code","relay_patterns":{"source":"none"}'


def under_file(path: Path) -> Reading:
    """The claude-code adapter under the patterns file at `path`."""

    return Reading("claude-code", read_patterns(path))


def test_a_run_records_the_adapter_and_the_patterns_file_by_its_hash_on_every_record_and_the_run_record(
    tmp_path: Path,
) -> None:
    """A records folder that does not say what read its turns cannot refuse a resume under other rules: every record and the run record name the adapter and the file by its sha256; the pinned records differ in that field alone."""

    out = tmp_path / "out"
    reading = under_file(PATTERNS)
    sha256 = hashlib.sha256(PATTERNS.read_bytes()).hexdigest()

    counts = audit(replace(options(out), reading=reading))
    records = records_of(out)

    assert reading.patterns == FilePatterns(source="file", sha256=sha256)
    assert [(record.log_format, record.relay_patterns) for record in records] == [
        ("claude-code", reading.patterns)
    ] * len(records)
    assert len(records) == 6
    assert (counts.run.log_format, counts.run.relay_patterns) == (
        "claude-code",
        reading.patterns,
    )
    assert records_text(out) == EXPECTED_RECORDS.replace(
        '"relay_patterns":{"source":"none"}',
        json.dumps(
            {"relay_patterns": reading.patterns.model_dump()}, separators=(",", ":")
        )[1:-1],
    )


@pytest.mark.parametrize(
    ("other", "words"),
    [
        (
            Reading("generic"),
            "records.jsonl:1: written under another --log-format: a new --out",
        ),
        (
            under_file(PATTERNS),
            "records.jsonl:1: written under another --relay-patterns: a new --out",
        ),
    ],
    ids=["another adapter", "a patterns file where none was"],
)
def test_a_records_file_read_under_another_adapter_or_another_patterns_file_is_refused_by_position_before_any_call(
    other: Reading, words: str, tmp_path: Path
) -> None:
    """A resume mixes two readings of what a turn is unless the records' adapter and patterns are the run's: the run and the plan refuse the file by its name and fixed words, the first record read, before any call, and the file stands as it was."""

    out = tmp_path / "out"
    audit(options(out, limit=1))
    before = records_text(out)
    forbidden = Workers(classify=FORBIDDEN_CLASSIFY)

    with pytest.raises(ValueError, match=re.escape(words)):
        audit(replace(options(out, workers=forbidden), reading=other))

    with pytest.raises(ValueError, match=re.escape(words)):
        plan(replace(options(out, workers=forbidden), reading=other))

    assert records_text(out) == before


def test_two_runs_under_different_patterns_files_refuse_to_share_an_out_where_the_same_file_resumes(
    tmp_path: Path,
) -> None:
    """Two files are two readings even when their entries agree: a run under a second file into the first's --out is refused, and a rerun under the same file resumes with nothing to audit."""

    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_bytes(PATTERNS.read_bytes())
    second.write_text(PATTERNS.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    out = tmp_path / "out"
    audit(replace(options(out), reading=under_file(first)))

    with pytest.raises(
        ValueError, match="written under another --relay-patterns: a new --out"
    ):
        existing(replace(options(out), reading=under_file(second)))

    resumed = plan(
        replace(
            options(out, workers=Workers(classify=FORBIDDEN_CLASSIFY)),
            reading=under_file(first),
        )
    )

    assert (resumed.done, resumed.units) == (resumed.sessions, 0)


@pytest.mark.parametrize(
    ("reading", "expected"),
    [
        (
            READING,
            [
                Log(
                    LOGS / "one.jsonl",
                    1,
                    "one.jsonl",
                    Given(str(LOGS / "one.jsonl")),
                    1,
                    log_place(1, 1),
                ),
                Log(
                    LOGS / "two.jsonl",
                    1,
                    "two.jsonl",
                    Given(str(LOGS / "two.jsonl")),
                    2,
                    log_place(2, 1),
                ),
            ],
        ),
        (
            Reading("generic"),
            [
                Log(
                    AGENT_LOG,
                    1,
                    "agent-0a0a0a0a.jsonl",
                    Given(str(AGENT_LOG)),
                    1,
                    log_place(1, 1),
                ),
                Log(
                    LOGS / "one.jsonl",
                    1,
                    "one.jsonl",
                    Given(str(LOGS / "one.jsonl")),
                    2,
                    log_place(2, 1),
                ),
                Log(
                    LOGS / "two.jsonl",
                    1,
                    "two.jsonl",
                    Given(str(LOGS / "two.jsonl")),
                    3,
                    log_place(3, 1),
                ),
            ],
        ),
    ],
    ids=[
        "claude-code leaves the subagent transcripts aside",
        "generic reads every log",
    ],
)
def test_a_folder_walk_leaves_the_subagent_transcripts_aside_under_the_claude_code_adapter_alone(
    reading: Reading, expected: list[Log]
) -> None:
    """The agent-*.jsonl rule is the claude-code adapter's, that harness naming its subagent transcripts so: a walk under it hands the worker none of them, and a walk under generic or codex reads a file of that name as any log.

    The codex worker tells a subagent's rollout apart by its session_meta, so the walk reads every file.
    """

    assert list(session_files((LOGS,), reading)) == expected
    assert list(session_files((LOGS,), Reading("codex"))) == list(
        session_files((LOGS,), Reading("generic"))
    )


def test_the_worker_is_handed_the_two_flags_before_its_requests_file() -> None:
    """The walk's one gap before this commit was an empty argument tuple: the flags the worker takes come first, the requests file after them, and the patterns file by its path."""

    assert READING.args() == ["--log-format", "claude-code"]
    assert under_file(PATTERNS).args() == [
        "--log-format",
        "claude-code",
        "--relay-patterns",
        PATTERNS,
    ]
    assert launch_args(under_file(PATTERNS).args())[-1] == str(PATTERNS)
    assert READING.patterns == NoPatterns(source="none")


def test_the_drafts_report_records_the_two_flags_and_a_resume_under_them_sends_nothing(
    tmp_path: Path,
) -> None:
    """The draft reads its logs under the same two flags and its settings hold them, and a resume under the same flags finds its lines done and sends nothing."""

    out = tmp_path / "records.jsonl"
    reading = under_file(PATTERNS)
    draft(draft_options(out, reading=reading))
    settings = json.loads(report_path(out).read_text(encoding="utf-8"))["settings"]

    assert (settings["log_format"], settings["relay_patterns"]) == (
        "claude-code",
        reading.patterns.model_dump(),
    )

    again = draft(
        replace(
            draft_options(out, reading=reading, scripts=FORBIDDEN_SCRIPTS), workers=2
        )
    )
    assert (again.done, again.selected) == (2, [])

    assert DRAFT_LOGS.exists()


def generic_log(folder: Path, name: str = "notes.jsonl") -> Path:
    """A generic log of one session with a positive turn, the markers the classify stand-in reads, under `folder`."""

    rows = [
        {
            "role": "user",
            "timestamp": "2026-01-03T09:00:00.000Z",
            "content": "Show me the folder.",
        },
        {
            "role": "assistant",
            "timestamp": "2026-01-03T09:00:05.000Z",
            "message": {
                "id": "m1",
                "model": "example-model",
                "content": "Here is the folder, file by file.\n\n- a.txt\n- b.txt",
            },
        },
        {
            "role": "user",
            "timestamp": "2026-01-03T09:01:00.000Z",
            "content": "Too long. Halve it. [object=reply][too_long]",
        },
        {
            "role": "assistant",
            "timestamp": "2026-01-03T09:01:05.000Z",
            "message": {
                "id": "m2",
                "model": "example-model",
                "content": "a.txt, b.txt.",
            },
        },
        {"role": "user", "timestamp": "2026-01-03T09:02:00.000Z", "content": "Thanks."},
        {
            "role": "assistant",
            "timestamp": "2026-01-03T09:02:05.000Z",
            "message": {"id": "m3", "model": "example-model", "content": "Welcome."},
        },
    ]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    return path


def test_a_generic_logs_positives_are_covered_by_a_copy_after_the_log_rotated(
    tmp_path: Path,
) -> None:
    """The store renames a copy by its hash, so an identity read off the file name would lose every generic turn at the cover: with the key from the first record the copy holds the positive and a rerun finds it covered."""

    logs = tmp_path / "logs"
    log = generic_log(logs)
    key = generic_session_key(log.read_bytes().split(b"\n")[0])
    out = tmp_path / "out"
    reading = Reading("generic")

    first = audit(replace(options(out, paths=(logs,)), reading=reading))
    log.unlink()
    second = audit(replace(options(out, paths=(logs,)), reading=reading))

    assert first.positives == 1
    assert [copy.session_id for copy in first.copies] == [key]
    assert first.uncovered == []
    assert (second.run.calls, second.uncovered) == (0, [])
    assert {record.session_id for record in records_of(out)} == {key}


def test_a_stored_key_met_by_a_copy_of_other_content_is_a_mismatch_and_holds_nothing(
    tmp_path: Path,
) -> None:
    """A copy indexed under a session key its own first record does not derive is no match for it: the worker reads the copy's own key, the index line meets no session, and the key stays uncovered rather than restored from the wrong log."""

    store = tmp_path / "store"
    store.mkdir()
    content = generic_log(tmp_path / "logs").read_bytes()
    own = generic_session_key(content.split(b"\n")[0])
    other = generic_session_key(b'{"type": "system", "text": "other settings"}')
    (store / copy_name(content)).write_bytes(content)
    copy = Copy(
        session_id=other, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)
    )
    matched = Copy(session_id=own, sha256=copy.sha256, bytes=copy.bytes)

    mismatch = list(
        copied_sessions(
            [copy],
            store_at(store),
            SCRIPTS / "sessions.mts",
            Reading("generic"),
            Retry(),
            Clock(),
        )
    )
    match = list(
        copied_sessions(
            [matched],
            store_at(store),
            SCRIPTS / "sessions.mts",
            Reading("generic"),
            Retry(),
            Clock(),
        )
    )

    assert mismatch == []
    assert [(held.session_id, session.id) for held, session in match] == [(own, own)]


def test_two_generic_logs_with_one_first_record_and_other_bodies_end_the_walk_by_position(
    tmp_path: Path,
) -> None:
    """Two logs whose derived key matches and whose content differs would be audited as one session: the walk refuses the second by the two logs' places, before any call, never a silent merge."""

    logs = tmp_path / "logs"
    generic_log(logs, "a.jsonl")
    second = generic_log(logs, "b.jsonl")
    second.write_text(
        second.read_text(encoding="utf-8").replace("Thanks.", "Thanks a lot."),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=re.escape(
            "log 2 of the walk: the session key of log 1 of the walk again, with other content"
        ),
    ):
        plan(
            replace(
                options(tmp_path / "out", paths=(logs,)), reading=Reading("generic")
            )
        )


def test_a_patterns_file_rewritten_between_the_commands_read_and_the_workers_ends_the_run_by_kind(
    tmp_path: Path,
) -> None:
    """The file is read twice, by the command for its hash and by the worker for its entries, so a rewrite between the two would give one audit two readings: the run ends naming the flag and the kind, never a hash or a path."""

    patterns = tmp_path / "patterns.json"
    patterns.write_bytes(PATTERNS.read_bytes())
    reading = under_file(patterns)
    patterns.write_text(PATTERNS.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(
        ValueError, match=re.escape("--relay-patterns: changed since it was read")
    ) as refusal:
        plan(replace(options(tmp_path / "out"), reading=reading))

    assert str(tmp_path) not in str(refusal.value)
    assert reading.patterns.sha256 not in str(refusal.value)


def test_a_planted_value_in_a_stored_records_new_fields_reaches_no_line(
    tmp_path: Path,
) -> None:
    """A stored record is read through the position renderer: a planted adapter name or patterns source in records.jsonl is refused by the file's name, the line and the field's kind, and the planted text reaches no line."""

    out = tmp_path / "out"
    audit(options(out, limit=1))
    path = out / "records.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    planted = {
        '"log_format":"claude-code"': f'"log_format":"{PLANTED}"',
        '"relay_patterns":{"source":"none"}': f'"relay_patterns":{{"source":"{PLANTED}"}}',
    }
    for field, (before, after) in zip(
        ("log_format", "relay_patterns"), planted.items(), strict=True
    ):
        path.write_text(
            lines[0].replace(before, after) + "".join(lines[1:]), encoding="utf-8"
        )

        with pytest.raises(ValueError) as refusal:
            read_records(path)

        assert str(refusal.value).startswith(f"records.jsonl:1: {field}")
        assert PLANTED not in str(refusal.value)


def test_the_draft_resume_names_the_report_by_its_basename(tmp_path: Path) -> None:
    """The resume's refusal names the report by its file name and the differing settings, never the resolved path."""

    out = tmp_path / "records.jsonl"
    draft(draft_options(out, reading=READING))

    with pytest.raises(ValueError) as refusal:
        draft(
            draft_options(out, reading=under_file(PATTERNS), scripts=FORBIDDEN_SCRIPTS)
        )

    assert (
        str(refusal.value)
        == "the report beside records.jsonl says the records were drafted under other settings, relay_patterns: another setting is a new --out"
    )


def generic_rows(exchanges: int) -> list[dict[str, object]]:
    """The rows of a generic log of one session: `exchanges` reader turns each answered, the second a positive the classify stand-in flags."""

    rows: list[dict[str, object]] = []
    for index in range(exchanges):
        text = (
            "Too long. Halve it. [object=reply][too_long]"
            if index == 1
            else f"Question {index + 1} of the session."
        )
        rows.append(
            {
                "role": "user",
                "timestamp": f"2026-01-03T09:{index:02d}:00.000Z",
                "content": text,
            }
        )
        rows.append(
            {
                "role": "assistant",
                "timestamp": f"2026-01-03T09:{index:02d}:05.000Z",
                "message": {
                    "id": f"m{index}",
                    "model": "example-model",
                    "content": f"Answer {index + 1} of the session, file by file.",
                },
            }
        )

    return rows


def rows_written(path: Path, rows: list[dict[str, object]]) -> Path:
    """The rows as one JSON Lines log at `path`, made as needed."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    return path


def test_a_growing_generic_log_audited_between_its_states_keeps_coverage_across_its_stored_versions(
    tmp_path: Path,
) -> None:
    """Growth is a prefix by record bytes in order: the store holds two states of one session, the older a strict prefix of the newer, read as one at the next run, so coverage after a rotation holds, zero calls, no file named."""

    logs = tmp_path / "logs"
    log = rows_written(logs / "notes.jsonl", generic_rows(2))
    key = generic_session_key(log.read_bytes().split(b"\n")[0])
    out = tmp_path / "out"
    reading = Reading("generic")

    first = audit(replace(options(out, paths=(logs,)), reading=reading))
    rows_written(log, generic_rows(3))
    second = audit(replace(options(out, paths=(logs,)), reading=reading))
    log.unlink()
    third = audit(replace(options(out, paths=(logs,)), reading=reading))

    assert (first.positives, second.positives, third.positives) == (1, 1, 1)
    assert len(copies(store_of(out))) == 2
    assert {
        copy.session_id for copy in [*first.copies, *second.copies, *third.copies]
    } == {key}
    assert second.uncovered == []
    assert (third.run.calls, third.uncovered) == (0, [])


def record_naming(session_id: str, log_sha256: str) -> AuditRecord:
    """A standing record of the session's positive turn naming the log at `log_sha256`, the rest the pinned records' first line."""

    line = json.loads(EXPECTED_RECORDS.splitlines()[0])

    return AuditRecord.model_validate(
        {**line, "session_id": session_id, "log_sha256": log_sha256}
    )


@pytest.mark.parametrize(
    ("named", "read", "words"),
    [
        (
            "the older state",
            [True, True, False],
            "copy 3 of the store: holds the session's key over other content than any log its records name; it holds nothing",
        ),
        (
            "nothing",
            [False, False, False],
            "copy 1 of the store: shares a session key with copy 3 of the store with other content, and no record names either; neither holds anything",
        ),
    ],
    ids=["a record names the older state", "no record names a copy"],
)
def test_two_stored_copies_of_one_key_where_one_is_a_strict_prefix_of_the_other_read_as_one_session_and_a_divergent_copy_holds_nothing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    named: str,
    read: list[bool],
    words: str,
) -> None:
    """A stored copy that is a strict prefix of another is the older state of one session, never a second: a record naming either rests on both, and a copy diverging after the shared first record is off that line, said by position, and holds nothing.

    With no record naming a copy and the copies not one chain, none holds anything, said by
    the positions, never the longer picked.
    """

    store = tmp_path / "store"
    store.mkdir()
    older = "".join(json.dumps(row) + "\n" for row in generic_rows(2)).encode()
    newer = "".join(json.dumps(row) + "\n" for row in generic_rows(3)).encode()
    divergent = older.replace(b"Answer 1 of the session", b"Answer one of the session")
    key = generic_session_key(older.split(b"\n")[0])
    for content in (older, newer, divergent):
        (store / copy_name(content)).write_bytes(content)
    copies = [
        Copy(session_id=key, sha256=hashlib.sha256(c).hexdigest(), bytes=len(c))
        for c in (older, newer, divergent)
    ]
    log_sha256 = copies[0].sha256 if named == "the older state" else NO_COPY
    record = record_naming(key, log_sha256)

    copied = list(
        copied_sessions(
            copies,
            store_at(store),
            SCRIPTS / "sessions.mts",
            Reading("generic"),
            Retry(),
            Clock(),
        )
    )
    lines = Lines(store_at(store), stored_of(store_at(store), copied), [record])
    lines.say_aside()
    said = capsys.readouterr().err

    assert [lines.rests_on(record, copy) for copy in copies] == read
    assert f"--store: {words}" in said
    assert (
        copies[2].sha256 not in said
        and copies[1].sha256 not in said
        and str(store) not in said
    )


@pytest.mark.parametrize(
    "log_kind", ["assistant rows alone", "the one reader turn dropped by a pattern"]
)
def test_the_draft_passes_a_generic_log_with_no_accepted_reader_turn_in_silence(
    log_kind: str, tmp_path: Path
) -> None:
    """A generic log with no accepted reader turn, assistant rows alone or every user row a relay under the patterns file, is no session for the benchmark: the draft passes it in silence, where a hash read off a tail crashed the walk."""

    logs = tmp_path / "logs"
    rows: list[dict[str, object]] = [
        {
            "role": "assistant",
            "timestamp": "2026-01-03T09:00:05.000Z",
            "message": {
                "id": "m0",
                "model": "example-model",
                "content": "An answer with no question.",
            },
        },
    ]
    reading = Reading("generic")
    if log_kind == "the one reader turn dropped by a pattern":
        rows.insert(
            0,
            {
                "role": "user",
                "timestamp": "2026-01-03T09:00:00.000Z",
                "content": "Relayed from another thread: write the notes.",
            },
        )
        reading = Reading("generic", read_patterns(PATTERNS))
    rows_written(logs / "notes.jsonl", rows)
    out = tmp_path / "records.jsonl"

    report = draft(
        draft_options(out, paths=(), log_folder=folder_given(logs), reading=reading)
    )

    assert (report.sessions, report.kept, report.refused, report.unfit) == (
        0,
        [],
        [],
        [],
    )


def test_a_patterns_file_that_drops_every_turn_still_ends_a_run_whose_file_changed_since_the_command_read_it(
    tmp_path: Path,
) -> None:
    """The worker reports the hash it read before any record, so a rewrite between the command's read and the worker's is caught though the new file drops every reader turn and no record comes back."""

    patterns = tmp_path / "patterns.json"
    patterns.write_bytes(PATTERNS.read_bytes())
    reading = under_file(patterns)
    everything = [
        {"match": "contains", "text": " "},
        {"match": "contains", "text": "."},
    ]
    patterns.write_text(json.dumps(everything), encoding="utf-8")
    forbidden = Workers(classify=FORBIDDEN_CLASSIFY)

    emptied = plan(
        replace(
            options(tmp_path / "empty", workers=forbidden), reading=under_file(patterns)
        )
    )
    with pytest.raises(
        ValueError, match=re.escape("--relay-patterns: changed since it was read")
    ):
        plan(replace(options(tmp_path / "out", workers=forbidden), reading=reading))

    assert (emptied.turns, emptied.units) == (0, 0)


def test_a_draft_report_with_a_bad_patterns_digest_is_refused_by_the_reports_basename_and_the_fields_position(
    tmp_path: Path,
) -> None:
    """Every line of the draft's report reader names records.report.json and the field by position: a file source whose digest is no sha256 is refused as `settings: string_pattern_mismatch`, the planted digest reaching no line."""

    out = tmp_path / "records.jsonl"
    draft(draft_options(out, reading=READING))
    report = json.loads(report_path(out).read_text(encoding="utf-8"))
    report["settings"]["relay_patterns"] = {"source": "file", "sha256": PLANTED}
    report_path(out).write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError) as refusal:
        draft(draft_options(out, reading=READING, scripts=FORBIDDEN_SCRIPTS))

    assert (
        str(refusal.value)
        == "the report beside records.jsonl: settings: string_pattern_mismatch: a new --out"
    )
    assert PLANTED not in str(refusal.value)


def test_the_drafts_accepted_sessions_name_the_adapter_in_their_provenance(
    tmp_path: Path,
) -> None:
    """The personal tier's source says what read the logs: the adapter's name, not a harness the logs may not come from."""

    out = tmp_path / "records.jsonl"
    draft(draft_options(out, reading=READING))

    sources = {record.source.source_url for record in records_of_draft(out)}

    assert sources == {
        "the reader's own session logs, read through the claude-code adapter, published nowhere"
    }


def divergent_rows() -> list[dict[str, object]]:
    """Six rows opening with the same record and the same positive turn as generic_rows(2), the first reply another and a third exchange after: another session under the same key."""

    rows = generic_rows(3)
    rows[1] = {
        "role": "assistant",
        "timestamp": "2026-01-03T09:00:05.000Z",
        "message": {
            "id": "m0",
            "model": "example-model",
            "content": "A different answer to the first question, given at some length, file by file.",
        },
    }

    return rows


def test_a_divergent_longer_copy_under_another_out_sharing_the_store_never_wins_over_the_sessions_own_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A divergent copy meets no session: two audits share the store, the second over a longer log of the same opening record and positive turn but another first reply; the first's resume after its source went rests its positive on its own copy."""

    out_one = tmp_path / "one"
    out_two = tmp_path / "two"
    logs_one = tmp_path / "logs-one"
    logs_two = tmp_path / "logs-two"
    original = rows_written(logs_one / "notes.jsonl", generic_rows(2)).read_bytes()
    rows_written(logs_two / "notes.jsonl", divergent_rows())
    reading = Reading("generic")

    first = audit(replace(options(out_one, paths=(logs_one,)), reading=reading))
    second = audit(replace(options(out_two, paths=(logs_two,)), reading=reading))
    (logs_one / "notes.jsonl").unlink()
    capsys.readouterr()
    resumed = audit(replace(options(out_one, paths=(logs_one,)), reading=reading))
    said = capsys.readouterr().err

    assert store_of(out_one) == store_of(out_two)
    assert (first.positives, second.positives, resumed.positives) == (1, 1, 1)
    assert (resumed.run.calls, resumed.uncovered) == (0, [])
    assert [copy.sha256 for copy in resumed.copies] == [
        hashlib.sha256(original).hexdigest()
    ]
    assert "copy 2" in said
    assert (
        hashlib.sha256(original).hexdigest() not in said
        and second.copies[0].sha256 not in said
    )


def test_a_stored_copy_the_worker_refuses_is_said_by_its_index_position_never_by_its_hash_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stored copy the sessions worker refuses, a generic tool block without a name among its rows, is said by the store and the copy's position among those handed, never by the hash the store names its file by."""

    store = tmp_path / "store"
    store.mkdir()
    rows = generic_rows(2)
    rows[1] = {
        "role": "assistant",
        "timestamp": "2026-01-03T09:00:05.000Z",
        "content": [{"type": "tool_use", "name": None}],
    }
    content = "".join(json.dumps(row) + "\n" for row in rows).encode()
    key = generic_session_key(content.split(b"\n")[0])
    (store / copy_name(content)).write_bytes(content)
    copy = Copy(
        session_id=key, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)
    )

    held = list(
        copied_sessions(
            [copy],
            store_at(store),
            SCRIPTS / "sessions.mts",
            Reading("generic"),
            Retry(),
            Clock(),
        )
    )
    said = capsys.readouterr().err

    assert held == []
    assert "--store: copy 1 of the store: the sessions worker refused, exit 1" in said
    assert copy.sha256 not in said


def test_a_log_with_no_turn_counts_in_the_walks_positions_in_the_audit_and_the_draft_as_in_the_scan(
    tmp_path: Path,
) -> None:
    """A position means the same thing in every reader: the ordinal of a log in the walk counts every log seen, a log with no turn among them, so the audit and the draft name a collision by the places the scan would."""

    logs = tmp_path / "logs"
    generic_log(logs, "a.jsonl")
    rows_written(
        logs / "b.jsonl",
        [{"type": "system", "text": "a row of no kind the readers keep"}],
    )
    third = generic_log(logs, "c.jsonl")
    third.write_text(
        third.read_text(encoding="utf-8").replace("Thanks.", "Thanks a lot."),
        encoding="utf-8",
    )
    collision = "log 3 of the walk: the session key of log 1 of the walk again, with other content"

    with pytest.raises(ValueError, match=re.escape(collision)):
        plan(
            replace(
                options(tmp_path / "out", paths=(logs,)), reading=Reading("generic")
            )
        )
    with pytest.raises(ValueError, match=re.escape(collision)):
        draft(
            draft_options(
                tmp_path / "draft",
                paths=(),
                log_folder=folder_given(logs),
                reading=Reading("generic"),
            )
        )


@pytest.mark.parametrize(
    ("marker", "refusal"),
    [
        ("[reading after]", "the sessions worker: a record before its reading line"),
        ("[other format]", "--log-format: another format than the command's"),
    ],
    ids=["a record before the reading line", "the reading line names another format"],
)
def test_a_worker_whose_reading_line_comes_late_or_names_another_format_ends_the_run_by_kind(
    tmp_path: Path, marker: str, refusal: str
) -> None:
    """The reading line is required first and held to both of the command's flags: a worker that writes a record before it, or one whose line names another format, ends the run by the kind, never a value or a path."""

    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "one.jsonl").write_bytes(
        f'{{"stand-in": "{marker}"}}\n'.encode() + (LOGS / "one.jsonl").read_bytes()
    )
    workers = replace(WORKERS, sessions=SESSIONS_STAND_IN)

    with pytest.raises(ValueError, match=re.escape(refusal)) as raised:
        plan(options(tmp_path / "out", paths=(logs,), workers=workers))

    assert str(raised.value) == refusal


def same_length_divergent_rows() -> list[dict[str, object]]:
    """Four rows opening with the same record and the same positive turn as generic_rows(2), the first reply another and the window after the positive turn identical: another session under the same key the fingerprints cannot tell apart."""

    rows = generic_rows(2)
    rows[1] = {
        "role": "assistant",
        "timestamp": "2026-01-03T09:00:05.000Z",
        "message": {
            "id": "m0",
            "model": "example-model",
            "content": "A different answer to the first question, file by file.",
        },
    }

    return rows


def two_outs(
    tmp_path: Path, second_rows: list[dict[str, object]]
) -> tuple[Shared, bytes]:
    """Two audits sharing the store, the first over generic_rows(2): shared_outs for the common case."""

    return shared_outs(tmp_path, generic_rows(2), second_rows)


def test_a_divergent_copy_with_the_same_window_after_the_positive_turn_is_told_from_the_original_by_the_records_log_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The record names its log: two copies under one key whose windows after the positive turn are identical, the logs differing in the first reply alone, are told apart by the record's hash: the resume rests on the original, the other set aside."""

    given, original = two_outs(tmp_path, same_length_divergent_rows())
    first = audit(given.one)
    second = audit(given.two)
    (given.logs_one / "notes.jsonl").unlink()
    capsys.readouterr()

    resumed = audit(given.one)
    said = capsys.readouterr().err

    assert (first.positives, second.positives) == (1, 1)
    assert (resumed.run.calls, resumed.uncovered) == (0, [])
    assert [copy.sha256 for copy in resumed.copies] == [
        hashlib.sha256(original).hexdigest()
    ]
    assert "copy 2 of the store" in said
    assert (
        hashlib.sha256(original).hexdigest() not in said
        and second.copies[0].sha256 not in said
    )


def test_a_source_replaced_by_a_divergent_log_anchors_nothing_by_itself_and_the_original_copy_covers_the_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A replaced source is another state, told by the hash: with the log at the recorded path now the divergent one the other audit copied, the resume rests the record on the copy it names, and the current log's copy holds nothing for that record."""

    given, original = two_outs(tmp_path, same_length_divergent_rows())
    first = audit(given.one)
    second = audit(given.two)
    divergent = (tmp_path / "logs-two" / "notes.jsonl").read_bytes()
    (given.logs_one / "notes.jsonl").write_bytes(divergent)
    capsys.readouterr()

    resumed = audit(given.one)
    said = capsys.readouterr().err

    assert (first.positives, second.positives) == (1, 1)
    assert (resumed.run.calls, resumed.uncovered) == (0, [])
    assert [copy.sha256 for copy in resumed.copies] == [
        hashlib.sha256(original).hexdigest()
    ]
    assert "copy 2 of the store" in said
    assert hashlib.sha256(divergent).hexdigest() not in said


def test_a_log_grown_audited_under_another_out_and_grown_again_rests_on_the_chain_through_the_records_copy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Growth is a prefix: the copy the record names and a longer state another audit stored are one chain, so the resume after the source went covers the positive from the record's own copy and sets nothing aside."""

    given, original = two_outs(tmp_path, generic_rows(2))
    first = audit(given.one)
    rows_written(tmp_path / "logs-two" / "notes.jsonl", generic_rows(3))
    second = audit(given.two)
    rows_written(given.logs_one / "notes.jsonl", generic_rows(4))
    (given.logs_one / "notes.jsonl").unlink()
    capsys.readouterr()

    resumed = audit(given.one)
    said = capsys.readouterr().err

    assert (first.positives, second.positives) == (1, 1)
    assert (resumed.run.calls, resumed.uncovered) == (0, [])
    assert [copy.sha256 for copy in resumed.copies] == [
        hashlib.sha256(original).hexdigest()
    ]
    assert "of the store" not in said


def test_a_stored_copy_the_worker_dies_on_past_the_retries_is_named_by_its_position_in_the_death_line(
    tmp_path: Path,
) -> None:
    """The walk's death line lays the death to the earliest log it can be, by that log's words: for a stored copy its position among the copies read, never the hash the store names its file by."""

    store = tmp_path / "store"
    store.mkdir()
    rows = generic_rows(2)
    rows.insert(1, {"stand-in": "[dies]"})
    content = "".join(json.dumps(row) + "\n" for row in rows).encode()
    key = generic_session_key(content.split(b"\n")[0])
    (store / copy_name(content)).write_bytes(content)
    copy = Copy(
        session_id=key, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)
    )

    with pytest.raises(WorkerError) as death:
        list(
            copied_sessions(
                [copy],
                store_at(store),
                SESSIONS_STAND_IN,
                Reading("generic"),
                Retry(retries=0),
                Clock(),
            )
        )

    assert str(death.value).endswith(
        ", while reading copy 1 of the store or a log after it"
    )
    assert copy.sha256 not in str(death.value)


class Shared(NamedTuple):
    """What two audits sharing one store need again: each one's options and the first log's folder."""

    one: Options
    two: Options
    logs_one: Path


def shared_outs(
    tmp_path: Path,
    first_rows: list[dict[str, object]],
    second_rows: list[dict[str, object]],
) -> tuple[Shared, bytes]:
    """Two audits sharing the store: the first over `first_rows` under out one, the second over `second_rows` under out two; what each needs again, and the first log's bytes."""

    logs_one = tmp_path / "logs-one"
    original = rows_written(logs_one / "notes.jsonl", first_rows).read_bytes()
    rows_written(tmp_path / "logs-two" / "notes.jsonl", second_rows)
    reading = Reading("generic")
    one = replace(options(tmp_path / "one", paths=(logs_one,)), reading=reading)
    two = replace(
        options(tmp_path / "two", paths=(tmp_path / "logs-two",)), reading=reading
    )

    return Shared(one, two, logs_one), original


def with_other_reply(
    rows: list[dict[str, object]], index: int
) -> list[dict[str, object]]:
    """The rows with the assistant row at `index` answering otherwise, at the same length."""

    rows = list(rows)
    rows[index] = {
        "role": "assistant",
        "timestamp": "2026-01-03T09:09:05.000Z",
        "message": {
            "id": "mx",
            "model": "example-model",
            "content": "Another answer, file by file.",
        },
    }

    return rows


def test_two_copies_sharing_the_opening_through_a_closed_positive_turn_and_diverging_at_a_later_recorded_turn_are_told_by_the_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The source gone, two stored copies share the opening through the positive turn and its closing turn and diverge at a later recorded turn: the record names its log, so the resume rests every record on the original, nothing uncovered."""

    given, original = shared_outs(
        tmp_path, generic_rows(3), with_other_reply(generic_rows(3), 5)
    )
    first = audit(given.one)
    second = audit(given.two)
    (given.logs_one / "notes.jsonl").unlink()
    capsys.readouterr()

    resumed = audit(given.one)
    said = capsys.readouterr().err

    assert (first.positives, second.positives) == (1, 1)
    assert (resumed.run.calls, resumed.uncovered) == (0, [])
    assert [copy.sha256 for copy in resumed.copies] == [
        hashlib.sha256(original).hexdigest()
    ]
    assert "copy 2 of the store" in said
    assert second.copies[0].sha256 not in said


def test_a_walk_holding_an_older_snapshot_rests_the_record_on_its_own_grown_copy_and_never_on_a_longer_fork(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The store holds the session's first state, the grown state its records name, and a longer fork off the first from another audit; the source put back to the first state, the record rests on the grown copy it names, the fork set aside."""

    fork = generic_rows(4)
    fork[4] = {**fork[4], "content": "Question 3 of the other session."}
    given, snapshot = shared_outs(tmp_path, generic_rows(2), fork)
    first = audit(given.one)
    rows_written(given.logs_one / "notes.jsonl", generic_rows(3))
    grown = audit(given.one)
    grown_hash = hashlib.sha256(
        (given.logs_one / "notes.jsonl").read_bytes()
    ).hexdigest()
    other = audit(given.two)
    (given.logs_one / "notes.jsonl").write_bytes(snapshot)
    capsys.readouterr()

    resumed = audit(given.one)
    said = capsys.readouterr().err

    assert (first.positives, grown.positives, other.positives) == (1, 1, 1)
    assert (resumed.run.calls, resumed.uncovered) == (0, [])
    assert [copy.sha256 for copy in resumed.copies] == [grown_hash]
    assert other.copies[0].sha256 not in said and "copy 3 of the store" in said


def user_row(moment: str, text: str) -> dict[str, object]:
    """A generic user row at `moment`."""

    return {"role": "user", "timestamp": moment, "content": text}


def reply_row(moment: str, reply_id: str, text: str) -> dict[str, object]:
    """A generic assistant row at `moment` under `reply_id`."""

    return {
        "role": "assistant",
        "timestamp": moment,
        "message": {"id": reply_id, "model": "example-model", "content": text},
    }


def outs_sharing(
    tmp_path: Path, rows_by_name: dict[str, list[dict[str, object]]]
) -> dict[str, dict[str, object]]:
    """One audit per name, each over its own log under `tmp_path`, all sharing the store: the options and the log of each."""

    given: dict[str, dict[str, object]] = {}
    for name, rows in rows_by_name.items():
        logs = tmp_path / f"logs-{name}"
        log = rows_written(logs / "notes.jsonl", rows)
        audit_options = replace(
            options(tmp_path / name, paths=(logs,)), reading=Reading("generic")
        )
        given[name] = {"options": audit_options, "log": log}

    return given


def without_copy(store: Path, sha256: str) -> None:
    """The store as one lacking the copy at `sha256`: its file and its index lines gone, as a store another run wrote may lack it."""

    (store / copy_name_of(sha256)).unlink()
    index = store / INDEX
    kept = [
        line
        for line in index.read_text(encoding="utf-8").splitlines(keepends=True)
        if sha256 not in line
    ]
    index.write_text("".join(kept), encoding="utf-8")


def copy_name_of(sha256: str) -> str:
    """The store's file name of the copy at `sha256`."""

    return f"{sha256}.jsonl"


def test_a_shared_prefix_and_two_branching_extensions_with_no_record_naming_a_copy_are_said_by_position_and_the_run_completes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A shared prefix and two extensions branching from it, no standing record naming any: the prefix is a copy on no record's line, said once; the extensions branch with no record to tell them apart, said by position; nothing rests on any."""

    base = generic_rows(2)
    third = user_row("2026-01-03T09:02:00.000Z", "Question 3 of the session.")
    given = outs_sharing(
        tmp_path,
        {
            "one": base,
            "two": [
                *base,
                third,
                reply_row("2026-01-03T09:02:05.000Z", "m2", "Answer 3, file by file."),
            ],
            "three": [
                *base,
                third,
                reply_row(
                    "2026-01-03T09:02:05.000Z", "m2", "Another answer 3, file by file."
                ),
            ],
        },
    )
    first = audit(given["one"]["options"])
    audit(given["two"]["options"])
    audit(given["three"]["options"])
    records = tmp_path / "one" / "records.jsonl"
    text = records.read_text(encoding="utf-8")
    assert text.count(f'"log_sha256":"{first.copies[0].sha256}"') == text.count("\n")
    records.write_text(
        text.replace(
            f'"log_sha256":"{first.copies[0].sha256}"', f'"log_sha256":"{NO_COPY}"'
        ),
        encoding="utf-8",
    )
    uuid = next(
        record.uuid for record in records_of(tmp_path / "one") if record.positive
    )
    given["one"]["log"].unlink()
    capsys.readouterr()

    resumed = audit(given["one"]["options"])
    said = capsys.readouterr().err

    assert (resumed.run.calls, resumed.uncovered, resumed.copies) == (0, [uuid], [])
    assert (tmp_path / "one" / "counts.json").exists()
    assert (
        "--store: copy 1 of the store: holds the session's key, and no record of the session names a log; it holds nothing"
        in said
    )
    assert (
        "--store: copy 2 of the store: shares a session key with copy 3 of the store with other content, and no record names either; neither holds anything"
        in said
    )
    assert (
        "--store: copy 3 of the store: shares a session key with copy 2 of the store with other content, and no record names either; neither holds anything"
        in said
    )
    assert first.copies[0].sha256 not in said


def test_the_line_through_a_named_prefix_stops_at_a_branch_the_records_do_not_tell_apart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record whose own log the store lacks, another naming the shared prefix, rests on the chain up to the branch: extensions branching past the named copy are set aside by position, never the longer picked; a positive past the prefix is uncovered."""

    base = generic_rows(3)
    fourth = user_row(
        "2026-01-03T09:03:00.000Z", "Too long. Halve it. [object=reply][too_long]"
    )
    fifth = [
        user_row("2026-01-03T09:04:00.000Z", "Question 5 of the session."),
        reply_row("2026-01-03T09:04:05.000Z", "m4", "Answer 5, file by file."),
    ]
    given = outs_sharing(
        tmp_path,
        {
            "one": base,
            "two": [
                *base,
                fourth,
                reply_row(
                    "2026-01-03T09:03:05.000Z", "m3", "B's fourth answer, file by file."
                ),
            ],
            "three": [
                *base,
                fourth,
                reply_row(
                    "2026-01-03T09:03:05.000Z", "m3", "C's fourth answer, file by file."
                ),
                *fifth,
            ],
        },
    )
    first = audit(given["one"]["options"])
    second = audit(given["two"]["options"])
    third = audit(given["three"]["options"])
    grown_rows = [
        *base,
        fourth,
        reply_row("2026-01-03T09:03:05.000Z", "m3", "D's fourth answer, file by file."),
    ]
    grown_log = rows_written(given["one"]["log"], grown_rows)
    grown_hash = hashlib.sha256(grown_log.read_bytes()).hexdigest()
    grown = audit(given["one"]["options"])
    without_copy(store_of(tmp_path / "one"), grown_hash)
    positives = sorted(
        (record.turn_index, record.uuid)
        for record in records_of(tmp_path / "one")
        if record.positive
    )
    given["one"]["log"].unlink()
    capsys.readouterr()

    resumed = audit(given["one"]["options"])
    said = capsys.readouterr().err

    assert (first.positives, second.positives, third.positives, grown.positives) == (
        1,
        2,
        2,
        2,
    )
    assert [uuid for _, uuid in positives][1:] == resumed.uncovered
    assert (resumed.run.calls, [copy.sha256 for copy in resumed.copies]) == (
        0,
        [first.copies[0].sha256],
    )
    assert (
        "--store: copy 2 of the store: shares a session key with copy 3 of the store with other content past the log its records name; neither holds anything"
        in said
    )
    assert (
        "--store: copy 3 of the store: shares a session key with copy 2 of the store with other content past the log its records name; neither holds anything"
        in said
    )
    assert not {second.copies[0].sha256, third.copies[0].sha256, grown_hash} & set(
        said.split()
    )


def test_the_record_rule_says_a_shared_prefix_once_rather_than_failing_to_find_a_copy_it_differs_from(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """At the rule itself: with a prefix and two branching extensions under one key and no record naming a copy, the prefix differs from none, so it is said as a copy no record's line holds, and the extensions by their positions; no copy rests."""

    store = tmp_path / "store"
    store.mkdir()
    prefix = "".join(json.dumps(row) + "\n" for row in generic_rows(2)).encode()
    one = (
        prefix
        + json.dumps(
            user_row("2026-01-03T09:02:00.000Z", "Question 3 of the session.")
        ).encode()
        + b"\n"
    )
    other = (
        prefix
        + json.dumps(
            user_row("2026-01-03T09:02:00.000Z", "Question three of the session.")
        ).encode()
        + b"\n"
    )
    key = generic_session_key(prefix.split(b"\n")[0])
    for content in (prefix, one, other):
        (store / copy_name(content)).write_bytes(content)
    copies = [
        Copy(session_id=key, sha256=hashlib.sha256(c).hexdigest(), bytes=len(c))
        for c in (prefix, one, other)
    ]
    record = record_naming(key, NO_COPY)

    copied = list(
        copied_sessions(
            copies,
            store_at(store),
            SCRIPTS / "sessions.mts",
            Reading("generic"),
            Retry(),
            Clock(),
        )
    )
    lines = Lines(store_at(store), stored_of(store_at(store), copied), [record])
    lines.say_aside()
    said = capsys.readouterr().err

    assert [lines.rests_on(record, copy) for copy in copies] == [False, False, False]
    assert said.splitlines() == [
        "--store: copy 1 of the store: holds the session's key, and no record of the session names a log; it holds nothing",
        "--store: copy 2 of the store: shares a session key with copy 3 of the store with other content, and no record names either; neither holds anything",
        "--store: copy 3 of the store: shares a session key with copy 2 of the store with other content, and no record names either; neither holds anything",
    ]


def test_a_relative_relay_patterns_path_from_another_working_directory_reaches_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run from another directory plans the same under a relative --relay-patterns path as under the absolute one, since the flag makes the path absolute.

    The sessions worker runs from the package's root, so a relative path once reached it as given
    and it refused every log.
    """

    shutil.copy(PATTERNS, tmp_path / "relay.json")
    monkeypatch.chdir(tmp_path)
    common = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        *AUDIT_ARGV,
        "--out",
        str(tmp_path / "out"),
        "--dry-run",
        "--relay-patterns",
    ]

    relative = exit_and_stderr([*common, "relay.json"])
    planned_relative = capsys.readouterr().out
    absolute = exit_and_stderr([*common, str(tmp_path / "relay.json")])
    planned_absolute = capsys.readouterr().out

    assert (relative[0], absolute[0]) == (0, 0), (relative[1], absolute[1])
    assert planned_relative == planned_absolute and planned_relative.startswith("plan:")

"""The draft's loop over the per-bucket queues, over the hand-written logs under tests/data/root-draft and logs a test writes, with the stand-ins for the draft and embed calls, so no call is paid.

The pins: the pull on a drop, the stop at the quota with nothing drafted past it, the parallel
buckets, the dropped-sessions sidecar, the resume from the cursor, the record, and the artifact's
refusals. The artifact is root queues' shape: a queue names a session by the id its messages hash
to, under its source, and the census maps that id to the session's standing source id.
"""

import hashlib
import json
import shutil
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from helpers.draft import stand_in as draft_stand_in
from helpers.root import scratch_tiers
from helpers.root_draft import (
    LOG_A,
    LOG_B,
    LOGS,
    MODELS_ARGV,
    QUERY_MARKERS,
    QUEUES,
    SCRIPTS,
    SESSION_A,
    SESSION_B,
    STAGED,
    STAGED_LINE,
    STAGED_SOURCE,
    UPSTREAM_A,
    UPSTREAM_B,
    UPSTREAM_C,
    WIDE_SOURCE,
    WIDE_UPSTREAM,
    asked,
    dropped_of,
    folder_given,
    identified,
    log_of,
    message,
    needle_file,
    needle_id,
    query_request,
    queues_of,
    records_of,
    row_document,
    scripted,
    session_hashes,
    staged_tier_of,
    write_documents,
)
from helpers.root_draft import options as helper_options

import thirdviewbench.data.build.draft.run as run_module
from thirdviewbench.arguments import PlacedError
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.audit import RefusedLog
from thirdviewbench.contracts.build import BuildRecord
from thirdviewbench.contracts.draft import Draft, DraftRequest
from thirdviewbench.contracts.store import SESSIONS_FILE
from thirdviewbench.data.audit.call.chat import Posting
from thirdviewbench.data.audit.walk.walk import Reading
from thirdviewbench.data.build.draft import cli as draft_cli
from thirdviewbench.data.build.draft.options import (
    REPORT_SUFFIX,
    STAGING_FORMAT_UNDER_QUEUES,
    DoorError,
    Options,
)
from thirdviewbench.data.build.draft.records import (
    BucketRecord,
    Dropped,
    RefusedSession,
    UnderStandard,
    Unmatched,
)
from thirdviewbench.data.build.draft.run import draft, plan
from thirdviewbench.data.build.draft.stages import Drafting
from thirdviewbench.data.build.draft.writer import dropped_path
from thirdviewbench.data.build.folder.hashes import session_id_of
from thirdviewbench.data.survey.sources.records import session_bytes, session_id
from thirdviewbench.readers.refused import FileRefusalError

# A fourth session's source id, for a log a test writes.
UPSTREAM_D = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"

STAGED_SESSION = "0340baecdfb7b38849adc4f6f3cd809972135542378e524bdcb6580296f870db"
STAGED_UPSTREAM = "session-0001"

# The staged chat source under the same tier, and its one session by the id and the source id its row carries.
CHAT_SOURCE = "chat-source"
CHAT_SESSION = "2f19702437237d46a519245190083bc909926fb0ecc356f12515dfa8384d6787"
CHAT_UPSTREAM = "chat-0001"

# Two session ids no log under any test's input hashes to.
UNMATCHED_E = "e" * 64
UNMATCHED_F = "f" * 64

# The one bucket most pins consume, and a second of the personal tier for the parallel pin, by the id the artifact's queue carries.
BUCKET = ("personal", "coding")
OTHER = ("personal", "assistant")
BUCKET_ID = "personal/coding"
OTHER_ID = "personal/assistant"

# A drafter's reply whose normal candidates sit under the floor: from every drafter in both rounds, the session is one query short and drops under --queries.
WEAK = {
    "json": {
        "queries": ["weak one", "weak two"],
        "full_detail": f"all {QUERY_MARKERS} [vec all]",
    }
}

# How long two sessions wait for each other at the barrier before the pin reads them as sequential.
MEETING_SECONDS = 10


def options(out: Path, **changes: object) -> Options:
    """The helper's options with the queues door open: the artifact over the two hand-written logs unless a test names another."""

    return helper_options(out, **{"queues": QUEUES, **changes})


def staged_public(tmp_path: Path) -> Path:
    """The hand-written public tier with its tables written from the rows, under tmp_path: the staging root a queue's public items are read from, where the committed folder holds the text files alone."""

    return scratch_tiers(tmp_path / "scratch") / "public"


def weak_session(session: str) -> dict[str, object]:
    """Scripted replies that drop the session: every drafter's queries weak in the first round and the redraft."""

    return {
        query_request(session, drafter, round_number): WEAK
        for round_number in (0, 1)
        for drafter in "abc"
    }


def written(tmp_path: Path, *source_ids: str) -> tuple[Path, ...]:
    """One log per source id, each under its own folder beneath tmp_path, the nth a session of n turns, so a run has sessions beyond the two hand-written ones and no two share their messages, which the census would fold into one.

    Returns:
        The logs, in the ids' order, as a run's paths named outright.
    """

    logs = []
    for number, source_id in enumerate(source_ids, 1):
        folder = tmp_path / "logs" / str(number)
        folder.mkdir(parents=True)
        log = folder / "one.jsonl"
        log.write_text(log_of(source_id, number), encoding="utf-8")
        logs.append(log)

    return tuple(logs)


def queue_hash(sessions: Sequence[str]) -> str:
    """The hash a bucket's record names its queue by: the sha256 over the session ids in order, one per line."""

    lines = "".join(f"{session}\n" for session in sessions)

    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def sessions_asked(counts: Path) -> set[str]:
    """The sessions the draft stand-in was asked about, by the session id each request id opens with."""

    return {request_id.split(":")[0] for request_id in asked(counts)}


def session_of(record: BuildRecord) -> str:
    """A written record's session id, the hash of its messages."""

    return session_id_of(session_bytes(record.messages))


def dropped_b() -> Dropped:
    """Session b's drop under --queries, as the report and the sidecar carry it."""

    return Dropped(
        source=identified("reader"),
        source_id=identified(UPSTREAM_B),
        session_sha256=SESSION_B,
        drop=UnderStandard(short="queries"),
    )


# Session b's drop as the report counts it: one under-standard drop under the logs' source.
DROPPED_B = {"reader": {"under-standard": 1}}


def four_sessions(tmp_path: Path, out: Path) -> tuple[tuple[Path, ...], list[str]]:
    """The hand-written logs a and b with written logs c and d as a run's paths, and the four sessions' ids in that order, as a queue names them."""

    paths = (LOG_A, LOG_B, *written(tmp_path, UPSTREAM_C, UPSTREAM_D))
    hashes = session_hashes(out, paths)

    return paths, [SESSION_A, SESSION_B, hashes[UPSTREAM_C], hashes[UPSTREAM_D]]


def test_a_bucket_of_quota_two_over_four_items_keeps_the_first_two_that_keep_and_never_calls_past_the_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over the queue a, b, c, d with b too thin, the bucket must keep a and c, pull c the moment b drops, and stop the instant c is kept: no call about d, b's line in the sidecar, and the record saying so in queue order."""

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, weak_session(SESSION_B))
    paths, sessions = four_sessions(tmp_path, out)
    queues = queues_of(tmp_path, [(*BUCKET, 2, sessions)])

    report = draft(options(out, paths=paths, queues=queues))

    records = records_of(out)
    assert [record.source_id for record in records] == [UPSTREAM_A, UPSTREAM_C]
    assert sessions_asked(counts) == {SESSION_A, SESSION_B, sessions[2]}
    assert (report.selected, report.kept, report.dropped) == (
        [UPSTREAM_A, UPSTREAM_B],
        [UPSTREAM_A, UPSTREAM_C],
        DROPPED_B,
    )
    assert report.buckets == [
        BucketRecord(
            id=BUCKET_ID,
            quota=2,
            queue_hash=queue_hash(sessions),
            length=4,
            done=0,
            kept=[SESSION_A, sessions[2]],
            dropped={"under-standard": 1},
            failed=[],
            refused=[],
            unmatched=[],
            position=3,
            shortfall=0,
        )
    ]
    assert dropped_path(out).read_text(encoding="utf-8") == (
        dropped_b().model_dump_json() + "\n"
    )


def test_two_items_in_flight_fill_a_quota_of_two_and_the_third_is_never_pulled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under three workers a bucket of quota 2 over a, c, d must have a and c in flight at once and d never: the kept and the in-flight together stay under the quota, so two keeps fill it with nothing drafted past it."""

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    paths = (LOG_A, *written(tmp_path, UPSTREAM_C, UPSTREAM_D))
    hashes = session_hashes(out, paths)
    sessions = [SESSION_A, hashes[UPSTREAM_C], hashes[UPSTREAM_D]]
    queues = queues_of(tmp_path, [(*BUCKET, 2, sessions)])

    report = draft(options(out, paths=paths, queues=queues, workers=3))

    records = records_of(out)
    assert sorted(record.source_id for record in records) == [UPSTREAM_A, UPSTREAM_C]
    assert sessions_asked(counts) == {SESSION_A, hashes[UPSTREAM_C]}
    assert (report.buckets[0].kept, report.buckets[0].position) == (
        [SESSION_A, hashes[UPSTREAM_C]],
        2,
    )


def test_a_bucket_whose_every_item_drops_ends_short_with_the_shortfall_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bucket of quota 2 whose one item drops must end with nothing kept, the queue spent, and a shortfall of 2 in its record, never refilled from anywhere; no line is written and the drop sits in the sidecar."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, weak_session(SESSION_B))
    queues = queues_of(tmp_path, [(*BUCKET, 2, [SESSION_B])])

    report = draft(options(out, paths=(LOG_B,), queues=queues))

    assert report.buckets == [
        BucketRecord(
            id=BUCKET_ID,
            quota=2,
            queue_hash=queue_hash([SESSION_B]),
            length=1,
            done=0,
            kept=[],
            dropped={"under-standard": 1},
            failed=[],
            refused=[],
            unmatched=[],
            position=1,
            shortfall=2,
        )
    ]
    assert (report.kept, out.read_text(encoding="utf-8")) == ([], "")
    assert dropped_path(out).read_text(encoding="utf-8") == (
        dropped_b().model_dump_json() + "\n"
    )


def meeting(barrier: threading.Barrier, alone: list[str]) -> Drafting:
    """The draft stand-in with every first-round queries request held at `barrier` until another session's arrives: a request the barrier breaks on, no partner in time, is noted in `alone` and answered all the same."""

    def stand_in(
        posting: Posting, requests: Iterable[DraftRequest], window: int
    ) -> Iterator[Draft | None]:
        def met() -> Iterator[DraftRequest]:
            for request in requests:
                if ":queries:0:" in request.id:
                    try:
                        barrier.wait()
                    except threading.BrokenBarrierError:
                        alone.append(request.id)
                yield request

        yield from draft_stand_in(posting, met(), window)

    return stand_in


@pytest.mark.parametrize(
    ("workers", "together"),
    [(2, True), (1, False)],
    ids=["two workers meet", "one worker is alone"],
)
def test_two_buckets_run_in_parallel_and_each_stops_at_its_own_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int, together: bool
) -> None:
    """Bucket one over a and bucket two over c, two buckets of the personal tier of quota 1, under two workers: the two sessions must be in flight at once, and each bucket keeps its one and stops.

    Each drafter's first request meets the other session's at a two-party barrier. Under one worker
    the barrier breaks, so the pin is seen failing.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    paths = (LOG_A, *written(tmp_path, UPSTREAM_C))
    third = session_hashes(out, paths)[UPSTREAM_C]
    queues = queues_of(tmp_path, [(*BUCKET, 1, [SESSION_A]), (*OTHER, 1, [third])])
    alone: list[str] = []
    scripts = replace(
        SCRIPTS, draft=meeting(threading.Barrier(2, timeout=MEETING_SECONDS), alone)
    )

    report = draft(
        options(out, paths=paths, queues=queues, scripts=scripts, workers=workers)
    )

    assert (alone == [], sorted(report.kept)) == (together, [UPSTREAM_A, UPSTREAM_C])
    assert [(bucket.id, bucket.kept, bucket.position) for bucket in report.buckets] == [
        (BUCKET_ID, [SESSION_A], 1),
        (OTHER_ID, [third], 1),
    ]


def test_a_rerun_continues_a_bucket_from_its_cursor_and_calls_nothing_for_a_dropped_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run one under --limit 2 pulls a and b, keeps a, drops b and stops at the limit; the rerun must count both as done, pull c alone, keep it, stop at the quota, and ask nothing about b or d.

    The sidecar is read beside the records, so a dropped session is never paid for again.
    """

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, weak_session(SESSION_B))
    paths, sessions = four_sessions(tmp_path, out)
    queues = queues_of(tmp_path, [(*BUCKET, 2, sessions)])

    ledger = counts / "drafts.jsonl"
    first = draft(options(out, paths=paths, queues=queues, limit=2))
    asked_before = len(ledger.read_text(encoding="utf-8").splitlines())
    second = draft(options(out, paths=paths, queues=queues))

    records = records_of(out)
    assert [record.source_id for record in records] == [UPSTREAM_A, UPSTREAM_C]
    appended = ledger.read_text(encoding="utf-8").splitlines()[asked_before:]
    assert {json.loads(line)["id"].split(":")[0] for line in appended} == {sessions[2]}
    assert (first.kept, first.dropped, first.buckets[0].position) == (
        [UPSTREAM_A],
        DROPPED_B,
        2,
    )
    assert (second.done, second.selected, second.kept, second.dropped) == (
        2,
        [UPSTREAM_C],
        [UPSTREAM_C],
        {},
    )
    assert second.buckets == [
        BucketRecord(
            id=BUCKET_ID,
            quota=2,
            queue_hash=queue_hash(sessions),
            length=4,
            done=2,
            kept=[SESSION_A, sessions[2]],
            dropped={},
            failed=[],
            refused=[],
            unmatched=[],
            position=3,
            shortfall=0,
        )
    ]


def test_a_queued_session_the_input_lacks_is_set_aside_before_any_call_and_the_next_is_pulled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A queue naming a session no log under the input hashes to must set it aside at the start as unmatched, by its source and id, count it as consumed, and pull the next item, so the quota still fills."""

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    queues = queues_of(tmp_path, [(*BUCKET, 1, [UNMATCHED_E, SESSION_A])])

    report = draft(options(out, paths=(LOG_A,), queues=queues))

    unmatched = Unmatched(source=identified("reader"), session_sha256=UNMATCHED_E)
    assert (report.selected, report.kept, report.refused_sessions) == (
        [UPSTREAM_A],
        [UPSTREAM_A],
        [],
    )
    assert sessions_asked(counts) == {SESSION_A}
    assert (
        report.buckets[0].unmatched,
        report.buckets[0].position,
        report.buckets[0].shortfall,
    ) == ([unmatched], 2, 0)


def changed_before_the_reread(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[], None]
) -> None:
    """The read of a pulled item's log finds what `change` did after the census: the one-log door wrapped to run it before its first opening."""

    door = run_module.sessions_in
    openings = {"count": 0}

    def opened(*args: object, **kwargs: object) -> object:
        openings["count"] += 1
        if openings["count"] == 1:
            change()

        return door(*args, **kwargs)

    monkeypatch.setattr(run_module, "sessions_in", opened)


@pytest.mark.parametrize(
    "copy_first",
    [True, False],
    ids=["the copy walks first", "the original walks first"],
)
@pytest.mark.parametrize(
    ("quota", "kept", "position"),
    [(1, [UPSTREAM_A], 1), (2, [UPSTREAM_A, UPSTREAM_C], 2)],
    ids=["quota 1 is full", "quota 2 pulls the next"],
)
def test_a_record_credits_the_one_item_its_session_hashes_to_whichever_copy_walks_first(
    tmp_path: Path, quota: int, kept: list[str], position: int, copy_first: bool
) -> None:
    """A line for a, with a's log copied under id b on the rerun, must credit the one queue item a's messages hash to, whichever copy walks first: the bucket reads done 1, a quota of 1 is full with one record, and a quota of 2 pulls c.

    Two source ids with one content are one item of a queue, so a record can never count toward
    a quota twice.
    """

    out = tmp_path / "records.jsonl"
    third = session_hashes(out, written(tmp_path, UPSTREAM_C))[UPSTREAM_C]
    queues = queues_of(tmp_path, [(*BUCKET, quota, [SESSION_A, third])])
    first = draft(options(out, paths=(LOG_A,), queues=queues))
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "one.jsonl").write_text(
        LOG_A.read_text(encoding="utf-8").replace(UPSTREAM_A, UPSTREAM_B),
        encoding="utf-8",
    )
    logs = (copy / "one.jsonl", LOG_A) if copy_first else (LOG_A, copy / "one.jsonl")
    paths = (*logs, tmp_path / "logs" / "1" / "one.jsonl")

    second = draft(options(out, paths=paths, queues=queues))

    assert (first.kept, [r.source_id for r in records_of(out)]) == (
        [UPSTREAM_A],
        kept,
    )
    assert (second.buckets[0].done, second.buckets[0].position) == (1, position)
    assert second.buckets[0].kept == [SESSION_A, *([third] if quota == 2 else [])]


def test_a_log_refused_when_read_again_keeps_its_place_among_the_logs_walked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A log the worker refuses when its item is read again is listed at its place among every log the census walked, the second of two here, never as the first of the one log the read passed; its session is not found again and the bucket ends short."""

    out = tmp_path / "records.jsonl"
    folder = tmp_path / "logs"
    folder.mkdir()
    shutil.copy(LOG_A, folder / "one.jsonl")
    second = Path(shutil.copy(LOG_B, folder / "two.jsonl"))
    changed_before_the_reread(
        monkeypatch,
        lambda: second.write_text(
            "broken\n" + second.read_text(encoding="utf-8"), encoding="utf-8"
        ),
    )
    queues = queues_of(tmp_path, [(*BUCKET, 1, [SESSION_B])])

    report = draft(
        options(out, paths=(), log_folder=folder_given(folder), queues=queues)
    )

    assert report.refused == [RefusedLog(log=2, under=1, exit_code=1)]
    assert report.refused_sessions == [
        RefusedSession(
            source_id=identified(UPSTREAM_B),
            source=identified("reader"),
            reason="not found again after the census",
        )
    ]
    assert (report.kept, report.buckets[0].shortfall) == ([], 1)


def test_a_run_with_nothing_to_pull_still_says_each_buckets_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run whose every queued session the input lacks pulls nothing and must still say each bucket's line, its unmatched count and its shortfall among it, and the run's line."""

    out = tmp_path / "records.jsonl"
    queues = queues_of(tmp_path, [(*BUCKET, 2, [UNMATCHED_E, UNMATCHED_F])])

    report = draft(options(out, paths=(LOG_A,), queues=queues))

    err = capsys.readouterr().err
    assert report.selected == []
    assert (
        "bucket 1 of 1: 0 of 2 kept, 0 dropped, 0 failed, 0 refused, 2 unmatched, "
        "position 2 of 2, short 2\n"
    ) in err
    assert "run: 0 kept, 0 dropped, 0 failed, 0 refused, 0 log(s) refused" in err


def test_a_dry_run_reports_each_buckets_base_path_and_pulls_nothing(
    tmp_path: Path,
) -> None:
    """A dry run over a bucket of quota 1 over a, b must select a alone, the base path, and record the bucket unpulled: position 0, nothing kept, no shortfall."""

    out = tmp_path / "records.jsonl"
    queues = queues_of(tmp_path, [(*BUCKET, 1, [SESSION_A, SESSION_B])])

    report = plan(options(out, queues=queues))

    assert (report.selected, report.kept) == ([UPSTREAM_A], [])
    assert (
        report.buckets[0].position,
        report.buckets[0].kept,
        report.buckets[0].shortfall,
    ) == (0, [], 0)


def queued_twice() -> str:
    """The default artifact's text with session a queued again behind b, which the queue's contract refuses."""

    document = json.loads(QUEUES.read_text(encoding="utf-8"))
    queue = document["queues"][0]
    queue["items"].append({**queue["items"][0], "rank": 3})

    return json.dumps(document)


@pytest.mark.parametrize(
    ("document", "problem"),
    [
        (lambda: "not json", "json_invalid"),
        (queued_twice, "queues a session again"),
    ],
    ids=["not JSON", "a session queued again"],
)
def test_a_malformed_queues_artifact_is_refused_by_the_flag_and_the_kind_never_by_its_path(
    tmp_path: Path, document: Callable[[], str], problem: str
) -> None:
    """A queues file that is no JSON, or outside root queues' contract, must be refused before any call by the flag's name and the problem's place and kind, the contract's own fixed words, with the file's path nowhere in the words."""

    out = tmp_path / "records.jsonl"
    queues = tmp_path / "queues.json"
    queues.write_text(document(), encoding="utf-8")

    with pytest.raises(ValueError, match=r"^--queues: ") as refusal:
        draft(options(out, queues=queues))

    assert problem in str(refusal.value)
    assert str(tmp_path) not in str(refusal.value)


def test_a_malformed_sidecar_line_is_refused_by_its_place_and_the_line_never_by_its_text(
    tmp_path: Path,
) -> None:
    """A sidecar beside the records file with a line outside the Dropped contract must refuse the rerun before any call, by the sidecar's place beside the file as given, the line and the kind, never the line's text or a path."""

    out = tmp_path / "records.jsonl"
    draft(options(out))
    with dropped_path(out).open("a", encoding="utf-8") as sidecar:
        sidecar.write('{"planted": "hunter2"}\n')

    with pytest.raises(ValueError) as refusal:
        draft(options(out))

    said = str(refusal.value)
    assert said.startswith("the drops beside records.jsonl: line 1: ")
    assert ("hunter2" in said, str(tmp_path) in said) == (False, False)


def test_the_command_line_hands_the_queues_file_to_the_run_and_takes_the_logs_door_without_it(
    tmp_path: Path,
) -> None:
    """The --queues flag opens the queues door, read as a file that is there and handed to the run as given, with --staging's roots beside it; a command line without it is the logs door, queues None, and --staging alone is a usage error."""

    out = tmp_path / "records.jsonl"
    thresholds = ["--score", "0.5", "--similarity", "0.9"]
    argv = [
        "root",
        "draft",
        "--log-folder",
        str(LOGS),
        "--out",
        str(out),
        *thresholds,
        *MODELS_ARGV,
    ]

    queued = build_parser().parse_args(
        [*argv, "--queues", str(QUEUES), "--staging", str(STAGED)]
    )
    logs = build_parser().parse_args(argv)

    assert (queued.queues, queued.staging) == (QUEUES, [STAGED])
    assert (logs.queues, logs.staging) == (None, None)
    with pytest.raises(SystemExit):
        draft_cli.run_draft(
            build_parser().parse_args([*argv, "--staging", str(STAGED)])
        )


@pytest.mark.parametrize(
    ("extra", "problem"),
    [
        (["--picks", "{picks}", "--staging", "{staged}"], "--staging needs --queues"),
        (
            ["--queues", "{queues}", "--relay-patterns", "{patterns}"],
            "--relay-patterns needs session logs",
        ),
    ],
    ids=["--staging under --picks", "--relay-patterns under --queues with no logs"],
)
def test_a_door_mixing_line_is_a_usage_error_naming_the_flag(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    problem: str,
) -> None:
    """--staging under the picks door, and --relay-patterns under the queues door with no session logs, are usage errors at exit 2 naming the flag, never an uncaught refusal, whichever door's check meets them first."""

    out = tmp_path / "records.jsonl"
    picks = tmp_path / "picks"
    picks.mkdir()
    patterns = tmp_path / "patterns.json"
    patterns.write_text('[{"match": "starts", "text": "x"}]', encoding="utf-8")
    places = {
        "{picks}": str(picks),
        "{staged}": str(STAGED),
        "{queues}": str(QUEUES),
        "{patterns}": str(patterns),
    }
    thresholds = ["--score", "0.5", "--similarity", "0.9"]
    argv = ["root", "draft", "--out", str(out), *thresholds, *MODELS_ARGV]
    args = build_parser().parse_args([*argv, *(places.get(a, a) for a in extra)])

    with pytest.raises(SystemExit) as refusal:
        draft_cli.run_draft(args)

    assert refusal.value.code == 2
    assert problem in capsys.readouterr().err


def test_a_queue_runs_output_is_not_taken_over_by_another_door(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An output a queues run left with every session dropped, a report, a sidecar and an empty records file, is not taken over by a logs run: the settings comparison names queues both ways."""

    taken = tmp_path / "taken.jsonl"
    counts = scripted(
        tmp_path, monkeypatch, weak_session(SESSION_A) | weak_session(SESSION_B)
    )
    queued = draft(options(taken, workers=2))
    # The one write path promotes an empty records file beside the report and the sidecar.
    assert (queued.kept, queued.drops()) == ([], 2)

    with pytest.raises(ValueError) as refusal:
        draft(helper_options(taken))

    assert str(refusal.value) == (
        "the report beside taken.jsonl says the records were drafted under other "
        "settings, queues: another setting is a new --out"
    )
    assert counts.exists()


def test_the_staging_format_under_the_queues_door_is_refused_at_the_door_by_the_line_and_by_the_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A positional path under --queues read as --log-format staging would give the census sessions with no log to re-read at the pull.

    The line is a usage error at exit 2 naming the two flags, and the options refuse the same
    form before any call, since a staged tier goes through --staging.
    """

    out = tmp_path / "records.jsonl"
    thresholds = ["--score", "0.5", "--similarity", "0.9"]
    argv = ["root", "draft", str(STAGED), "--out", str(out), *thresholds, *MODELS_ARGV]
    line = [a for a in argv if a not in ("--log-format", "claude-code")]
    args = build_parser().parse_args(
        [*line, "--log-format", "staging", "--queues", str(QUEUES)]
    )

    with pytest.raises(SystemExit) as refusal:
        draft_cli.run_draft(args)

    assert refusal.value.code == 2
    assert STAGING_FORMAT_UNDER_QUEUES in capsys.readouterr().err
    with pytest.raises(DoorError, match=STAGING_FORMAT_UNDER_QUEUES):
        options(out, paths=(STAGED,), reading=Reading("staging", None))


def test_a_staged_session_model_the_contracts_accept_passes_the_queues_door(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A staged row whose session model carries spaces and parentheses, which SessionRow, Run and BuildRecord accept as NonEmpty text, passes the queues door's own hold on the rows and is drafted."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    messages = [
        message("user", "Run the suite.", "human"),
        message("user", "All green.", "tool_result"),
        message("assistant", "All green.", "assistant"),
    ]
    root, session = staged_tier_of(
        tmp_path, messages, {**STAGED_LINE, "session_model": "Example Model (Max)"}
    )
    queues = queues_of(
        tmp_path, [("public", "coding", 1, [session])], source=WIDE_SOURCE
    )

    report = draft(options(out, paths=(), staging=(root,), queues=queues))

    (record,) = records_of(out)
    assert (report.kept, record.session_model) == (
        [WIDE_UPSTREAM],
        "Example Model (Max)",
    )


def test_an_empty_bucket_needs_no_staging_root_and_ends_short_by_its_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The producer writes an empty queue for a tier it had no staging for; the consumer takes it with no --staging root, pulls nothing from it, and records it short by its whole quota while the other buckets run."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    paths, sessions = four_sessions(tmp_path, out)
    queues = queues_of(
        tmp_path, [(*BUCKET, 2, sessions[:2]), ("public", "coding", 3, [])]
    )

    report = draft(options(out, paths=paths, queues=queues))

    assert report.kept == [UPSTREAM_A, UPSTREAM_B]
    assert [(b.id, b.length, b.kept, b.shortfall) for b in report.buckets] == [
        (BUCKET_ID, 2, [SESSION_A, SESSION_B], 0),
        ("public/coding", 0, [], 3),
    ]


def test_two_sources_publishing_one_log_are_two_items_and_a_quota_of_one_keeps_the_first_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two staged sources store the same messages, so their rows carry one session id under two sources; the queue names both, the quota is one.

    The first is kept, the second never pulled, the bucket's record names the one kept item, and a rerun counts the one done and drafts nothing.
    """

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    messages = [
        message("user", "Run the suite.", "human"),
        message("user", "All green.", "tool_result"),
        message("assistant", "All green.", "assistant"),
    ]
    root, session = staged_tier_of(tmp_path, messages, STAGED_LINE)
    staged_tier_of(
        tmp_path,
        messages,
        {**STAGED_LINE, "source_id": "other-0001"},
        name="other-source",
    )
    queues = queues_of(
        tmp_path,
        [("public", "coding", 1, [(WIDE_SOURCE, session), ("other-source", session)])],
    )
    ledger = counts / "drafts.jsonl"

    one = draft(options(out, paths=(), staging=(root,), queues=queues))
    asked_before = len(ledger.read_text(encoding="utf-8").splitlines())
    two = draft(options(out, paths=(), staging=(root,), queues=queues))

    assert (one.kept, one.buckets[0].kept, one.buckets[0].shortfall) == (
        [WIDE_UPSTREAM],
        [session],
        0,
    )
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == asked_before
    assert (two.buckets[0].done, two.buckets[0].kept, two.selected) == (
        1,
        [session],
        [],
    )


def test_a_staging_root_reached_through_an_alias_is_the_tier_its_folder_resolves_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A --staging root given as a symlink alias named otherwise is the tier of the folder it resolves to, as the producer and root check read it, so a public bucket pulls through it."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    alias = tmp_path / "tier-alias"
    alias.symlink_to(staged_public(tmp_path), target_is_directory=True)
    queues = queues_of(
        tmp_path, [("public", "coding", 1, [STAGED_SESSION])], source=STAGED_SOURCE
    )

    report = draft(options(out, paths=(), staging=(alias,), queues=queues))

    assert report.kept == [STAGED_UPSTREAM]


def test_a_kept_staged_item_gone_from_the_staging_since_stays_credited_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A staged item kept by an earlier run whose row is gone from the staging before the rerun is credited from its record first, by its source and trajectory id, so the quota holds and the next item is never pulled in its place."""

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    first_messages = [
        message("user", "Run the suite.", "human"),
        message("user", "All green.", "tool_result"),
        message("assistant", "All green.", "assistant"),
    ]
    second_messages = [
        message("user", "Run the linter.", "human"),
        message("user", "Clean.", "tool_result"),
        message("assistant", "Clean.", "assistant"),
    ]
    root, first = staged_tier_of(tmp_path, first_messages, STAGED_LINE)
    source = root / "sources" / WIDE_SOURCE
    added, second = row_document(
        WIDE_SOURCE, second_messages, {**STAGED_LINE, "source_id": "wide-0002"}
    )
    documents = pq.read_table(source / SESSIONS_FILE).to_pylist()
    write_documents(source, [*documents, added])
    queues = queues_of(
        tmp_path, [("public", "coding", 1, [first, second])], source=WIDE_SOURCE
    )
    ledger = counts / "drafts.jsonl"

    one = draft(options(out, paths=(), staging=(root,), queues=queues))
    write_documents(
        source,
        [
            document
            for document in pq.read_table(source / SESSIONS_FILE).to_pylist()
            if document["session_sha256"] != first
        ],
    )
    asked_before = len(ledger.read_text(encoding="utf-8").splitlines())
    two = draft(options(out, paths=(), staging=(root,), queues=queues))

    assert (one.kept, one.buckets[0].kept) == ([WIDE_UPSTREAM], [first])
    assert (two.buckets[0].done, two.buckets[0].kept, two.selected) == (1, [first], [])
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == asked_before
    assert len(records_of(out)) == 1


def test_the_sidecar_names_the_queued_source_so_one_drop_settles_one_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two staged sources publish one log under one source id; both items drop under a quota of one, each drop pulling the next.

    The sidecar holds two lines, each under its own source, and the rerun counts both done and pulls nothing, where a sidecar without the source would settle the second item on the first's drop.
    """

    out = tmp_path / "records.jsonl"
    messages = [
        message("user", "Run the suite.", "human"),
        message("user", "All green.", "tool_result"),
        message("assistant", "All green.", "assistant"),
    ]
    counts = scripted(tmp_path, monkeypatch, weak_session(session_id(messages)))
    root, session = staged_tier_of(tmp_path, messages, STAGED_LINE)
    staged_tier_of(tmp_path, messages, STAGED_LINE, name="other-source")
    queues = queues_of(
        tmp_path,
        [("public", "coding", 1, [(WIDE_SOURCE, session), ("other-source", session)])],
    )
    ledger = counts / "drafts.jsonl"

    one = draft(options(out, paths=(), staging=(root,), queues=queues))
    asked_before = len(ledger.read_text(encoding="utf-8").splitlines())
    two = draft(options(out, paths=(), staging=(root,), queues=queues))

    sidecar = [
        json.loads(line)
        for line in dropped_path(out).read_text(encoding="utf-8").splitlines()
    ]
    assert [(line["source"], line["session_sha256"]) for line in sidecar] == [
        (WIDE_SOURCE, session),
        ("other-source", session),
    ]
    assert (one.drops(), one.buckets[0].shortfall) == (2, 1)
    assert (two.buckets[0].done, two.selected) == (2, [])
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == asked_before


def test_a_personal_drop_is_known_by_the_queued_item_whichever_copy_walks_first_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session a drops; on the rerun a copy of a's log under another source id walks first, so the census stands a's messages under the copy's id.

    The sidecar's line, by the queued source and session id, still settles the item, and nothing is drafted or dropped again.
    """

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, weak_session(SESSION_A))
    queues = queues_of(tmp_path, [(*BUCKET, 1, [SESSION_A])])
    ledger = counts / "drafts.jsonl"

    draft(options(out, paths=(LOG_A,), queues=queues))
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "one.jsonl").write_text(
        LOG_A.read_text(encoding="utf-8").replace(UPSTREAM_A, UPSTREAM_B),
        encoding="utf-8",
    )
    asked_before = len(ledger.read_text(encoding="utf-8").splitlines())
    second = draft(options(out, paths=(copy / "one.jsonl", LOG_A), queues=queues))

    assert [d.session_sha256 for d in dropped_of(out)] == [SESSION_A]
    assert (second.buckets[0].done, second.selected, second.dropped) == (1, [], {})
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == asked_before
    assert len(dropped_path(out).read_text(encoding="utf-8").splitlines()) == 1


def test_a_personal_item_under_another_source_name_is_unmatched_and_a_record_credits_one_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A personal bucket naming one session hash under the reader's source and again under another source name: the second item matches no session of the logs, which are the reader's, and the rerun credits the one record to the one item."""

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    queues = queues_of(
        tmp_path, [(*BUCKET, 2, [("reader", SESSION_A), ("other", SESSION_A)])]
    )
    ledger = counts / "drafts.jsonl"

    one = draft(options(out, paths=(LOG_A,), queues=queues))
    asked_before = len(ledger.read_text(encoding="utf-8").splitlines())
    two = draft(options(out, paths=(LOG_A,), queues=queues))

    assert (one.kept, one.buckets[0].kept, one.buckets[0].unmatched) == (
        [UPSTREAM_A],
        [SESSION_A],
        [Unmatched(source=identified("other"), session_sha256=SESSION_A)],
    )
    assert (two.buckets[0].done, two.buckets[0].kept, two.selected) == (
        1,
        [SESSION_A],
        [],
    )
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == asked_before


def test_a_sidecar_aliased_to_the_records_file_is_refused_before_any_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A link at the sidecar's name to the records file is refused before any call and any write.

    The alias would let the records' promotion erase the drops and a resume pay for them again:
    under the queues door the sidecar's destination is held to the same identity guard as the
    report and the candidates file.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    dropped_path(out).symlink_to(out)

    with pytest.raises(FileRefusalError) as refusal:
        draft(options(out))

    assert str(refusal.value) == (
        "the drops beside records.jsonl: one file with the records file, its report or "
        "its candidates file"
    )
    assert not (tmp_path / "counts" / "drafts.jsonl").exists()
    assert not out.exists()
    assert not out.with_suffix(REPORT_SUFFIX).exists()


def test_an_out_named_as_a_sidecar_is_a_usage_error(tmp_path: Path) -> None:
    """An --out ending in .dropped.jsonl would put the sidecar at records.dropped.dropped.jsonl beside a records file named as a sidecar: a usage error naming the kind."""

    with pytest.raises(Exception, match="names a dropped-sessions sidecar"):
        draft_cli.records_file(str(tmp_path / "records.dropped.jsonl"))


def staged_tier_with(tmp_path: Path, words: int) -> tuple[Path, str]:
    """A staged public tier under tmp_path with one source and one stored session whose tool output holds `words` words, its row carrying the id the stored messages hash to.

    Returns:
        The tier's root and the session's id, as a queue names it.
    """

    messages = [
        message("user", "Run the suite.", "human"),
        message(
            "user", " ".join(f"w{number}" for number in range(words)), "tool_result"
        ),
        message("assistant", "All green.", "assistant"),
    ]
    return staged_tier_of(tmp_path, messages, {**STAGED_LINE, "tokens": words + 5})


def test_a_queued_session_of_a_staged_tier_is_drafted_from_its_stored_row_under_the_writers_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A public bucket's item names a staged session by the id its row carries; the draft must read that session from its stored row, ask the drafters about the stored text, and keep it under the writer's id.

    No second hashing and no log under the input.
    """

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    queues = queues_of(
        tmp_path, [("public", "coding", 1, [STAGED_SESSION])], source=STAGED_SOURCE
    )

    report = draft(
        options(out, paths=(), staging=(staged_public(tmp_path),), queues=queues)
    )

    (record,) = records_of(out)
    assert (report.kept, record.source_id, record.source.name) == (
        [STAGED_UPSTREAM],
        STAGED_UPSTREAM,
        STAGED_SOURCE,
    )
    assert session_of(record) == STAGED_SESSION
    assert report.buckets[0].kept == [STAGED_SESSION]
    assert (report.sessions, report.done) == (1, 0)
    first_ask = next(iter(asked(counts).values()))
    assert any(
        "List the files here. One per line, no prose." in text for text in first_ask
    )


@pytest.mark.parametrize(
    "words", [20_000, 20_001], ids=["at the threshold", "one word over"]
)
def test_a_staged_session_with_a_tool_output_over_the_threshold_is_matched_and_drafted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, words: int
) -> None:
    """A staged session whose tool output passes the truncation threshold must match its queue item and be drafted: the id is the writer's, over the stored messages, so no cut the writer made can part the queue from the draft.

    Before the staging door, the draft hashed the complete messages of a log under the input and
    a 20,001-word tool output went unmatched while 20,000 matched.
    """

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    root, session = staged_tier_with(tmp_path, words)
    queues = queues_of(
        tmp_path, [("public", "coding", 1, [session])], source=WIDE_SOURCE
    )

    report = draft(options(out, paths=(), staging=(root,), queues=queues))

    assert (report.kept, report.buckets[0].kept, report.buckets[0].unmatched) == (
        [WIDE_UPSTREAM],
        [session],
        [],
    )
    assert sessions_asked(counts) == {session}


def test_a_queued_session_with_no_row_under_its_source_is_unmatched_and_no_call_goes_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A queued staged session whose source stores no row for it is set aside unmatched, as an item no row answers to, before any call.

    A row the tier stores is read as stored under its own id, hashed by nobody here: a row whose
    content disagrees with its id is the store's contract's and root check's matter, not the
    draft's.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    root, session = staged_tier_with(tmp_path, 3)
    queues = queues_of(
        tmp_path, [("public", "coding", 1, [session])], source=WIDE_SOURCE
    )
    (root / "sources" / WIDE_SOURCE / SESSIONS_FILE).unlink()

    report = draft(options(out, paths=(), staging=(root,), queues=queues))

    assert (report.kept, report.buckets[0].kept) == ([], [])
    assert [item.session_sha256 for item in report.buckets[0].unmatched] == [session]
    assert not (tmp_path / "counts" / "drafts.jsonl").exists()


def test_a_staged_chat_session_is_drafted_under_the_chat_pillars_own_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chat bucket's item names a session of a staged chat source, whose row carries no session model and whose run ends by its final report under the pillar's contract.

    The draft must read it from the stored row and keep it under the writer's id.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    queues = queues_of(
        tmp_path, [("public", "chat", 1, [CHAT_SESSION])], source=CHAT_SOURCE
    )

    report = draft(
        options(out, paths=(), staging=(staged_public(tmp_path),), queues=queues)
    )

    (record,) = records_of(out)
    assert (report.kept, record.source_id, record.source.name) == (
        [CHAT_UPSTREAM],
        CHAT_UPSTREAM,
        CHAT_SOURCE,
    )
    assert session_of(record) == CHAT_SESSION
    assert report.buckets[0].kept == [CHAT_SESSION]


@pytest.mark.parametrize(
    ("source_yaml", "license_bytes", "line", "problem"),
    [
        (
            "pillar: [planted-value\n",
            None,
            STAGED_LINE,
            "--staging 1, source 1 of 1, source.yaml: YAML: ParserError at line 2, column 1",
        ),
        (
            "pillar: planted-value\n",
            None,
            STAGED_LINE,
            "--staging 1, source 1 of 1, source.yaml: union_tag_invalid",
        ),
        (
            None,
            b"\xff\xfe",
            STAGED_LINE,
            "--staging 1, source 1 of 1, LICENSE.md: not UTF-8",
        ),
        (
            None,
            b"\n",
            STAGED_LINE,
            "--staging 1, source 1 of 1: license_text: string_pattern_mismatch",
        ),
        (
            None,
            None,
            {
                key: value
                for key, value in STAGED_LINE.items()
                if key != "session_model"
            },
            "--staging 1, source 1 of 1, row 1: session_model missing, the source is agentic",
        ),
        (
            None,
            None,
            {**STAGED_LINE, "domain": "ml"},
            "--staging 1, source 1 of 1, row 1: domain present, the source is not research",
        ),
        (
            None,
            None,
            {**STAGED_LINE, "source": "other-source"},
            "--staging 1, source 1 of 1, row 1: names another source than its folder",
        ),
        (
            None,
            None,
            {**STAGED_LINE, "source_id": "wide-\x01planted-value"},
            f"--staging 1, source 1 of 1, {SESSIONS_FILE}: row group 0, offset 0: source_id: String should match pattern",
        ),
    ],
    ids=[
        "source.yaml no YAML",
        "source.yaml outside its contract",
        "LICENSE.md not UTF-8",
        "LICENSE.md empty",
        "session_model missing",
        "domain present",
        "a row naming another source than its folder",
        "a control character in the source id",
    ],
)
def test_a_staged_tiers_source_or_row_root_check_refuses_is_refused_at_the_door(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_yaml: str | None,
    license_bytes: bytes | None,
    line: dict[str, object],
    problem: str,
) -> None:
    """A --staging root whose source.yaml is no YAML or outside its contract, whose LICENSE.md is not UTF-8 or empty, or whose row breaks one of root check's two rules or the record's own types is refused before any call.

    The refusal is the staging reader's: the flag, the position, the source's position, the file's
    role, the row or the store's position and the kind, with nothing of the file's text.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    messages = [
        message("user", "Run the suite.", "human"),
        message("user", "All green.", "tool_result"),
        message("assistant", "All green.", "assistant"),
    ]
    root, session = staged_tier_of(
        tmp_path, messages, line, source_yaml=source_yaml, license_bytes=license_bytes
    )
    queues = queues_of(
        tmp_path, [("public", "coding", 1, [session])], source=WIDE_SOURCE
    )

    with pytest.raises(ValueError) as refusal:
        draft(options(out, paths=(), staging=(root,), queues=queues))

    assert str(refusal.value).startswith(problem)
    assert "planted-value" not in str(refusal.value)
    assert not (tmp_path / "counts" / "drafts.jsonl").exists()


def test_a_source_folder_short_of_its_source_yaml_or_its_license_is_the_tiers_refusal_at_the_door(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder under sources/ with no source.yaml, or one with no LICENSE.md, makes the tier one outside the writer's shape.

    The staging reader's read is refused at the door, placed at the source's position and the file's role, before any call and with no name under the tier.
    """

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {})
    messages = [
        message("user", "Run the suite.", "human"),
        message("user", "All green.", "tool_result"),
        message("assistant", "All green.", "assistant"),
    ]
    root, session = staged_tier_of(tmp_path, messages, STAGED_LINE)
    queues = queues_of(
        tmp_path, [("public", "coding", 1, [session])], source=WIDE_SOURCE
    )
    (root / "sources" / WIDE_SOURCE / "source.yaml").unlink()

    with pytest.raises(PlacedError) as no_record:
        draft(options(out, paths=(), staging=(root,), queues=queues))

    assert str(no_record.value).startswith("--staging 1, source 1 of 1, source.yaml: ")
    assert WIDE_SOURCE not in str(no_record.value)
    assert not (tmp_path / "counts" / "drafts.jsonl").exists()

    shutil.copy(
        STAGED / "sources" / STAGED_SOURCE / "source.yaml",
        root / "sources" / WIDE_SOURCE / "source.yaml",
    )
    (root / "sources" / WIDE_SOURCE / "LICENSE.md").unlink()
    with pytest.raises(PlacedError) as no_license:
        draft(
            options(tmp_path / "other.jsonl", paths=(), staging=(root,), queues=queues)
        )

    assert str(no_license.value).startswith("--staging 1, source 1 of 1, LICENSE.md: ")
    assert WIDE_SOURCE not in str(no_license.value)


def test_a_resume_keys_a_done_session_by_source_and_source_id_so_two_sources_sharing_one_id_are_two_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two staged sources each publish a session under the same source id; the first run keeps both, and the rerun must count both as done and draft neither again.

    A shared source id across sources never loses a record on a resume or pays for one twice.
    """

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})
    first_messages = [
        message("user", "Run the suite.", "human"),
        message("user", "All green.", "tool_result"),
        message("assistant", "All green.", "assistant"),
    ]
    second_messages = [
        message("user", "Run the linter.", "human"),
        message("user", "Clean.", "tool_result"),
        message("assistant", "Clean.", "assistant"),
    ]
    root, first = staged_tier_of(tmp_path, first_messages, STAGED_LINE)
    _, second = staged_tier_of(
        tmp_path, second_messages, STAGED_LINE, name="other-source"
    )
    queues = queues_of(
        tmp_path,
        [("public", "coding", 2, [(WIDE_SOURCE, first), ("other-source", second)])],
    )

    ledger = counts / "drafts.jsonl"
    one = draft(options(out, paths=(), staging=(root,), queues=queues))
    asked_before = len(ledger.read_text(encoding="utf-8").splitlines())
    two = draft(options(out, paths=(), staging=(root,), queues=queues))

    assert [record.source_id for record in records_of(out)] == [
        WIDE_UPSTREAM,
        WIDE_UPSTREAM,
    ]
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == asked_before
    assert (one.buckets[0].kept, two.buckets[0].done, two.buckets[0].kept) == (
        [first, second],
        2,
        [first, second],
    )
    assert two.selected == []
    assert (one.sessions, one.done, two.sessions, two.done) == (2, 0, 2, 2)


def test_a_records_file_drafted_under_another_queues_artifact_is_refused_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A records file whose lines carry another artifact's hash than --queues names is refused at the start by the file's name, the line and the tier field, even beside a report that agrees with the flag, so no file holds lines under two artifacts."""

    out = tmp_path / "records.jsonl"
    other = tmp_path / "other.jsonl"
    scripted(tmp_path, monkeypatch, {})
    paths, sessions = four_sessions(tmp_path, out)
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    first = queues_of(tmp_path / "first", [(*BUCKET, 1, sessions[:1])])
    second = queues_of(tmp_path / "second", [(*BUCKET, 1, sessions[1:2])])
    draft(options(out, paths=paths, queues=first))
    draft(options(other, paths=paths, queues=second))
    shutil.copy(
        other.with_suffix(REPORT_SUFFIX),
        out.with_suffix(REPORT_SUFFIX),
    )

    with pytest.raises(ValueError) as refusal:
        draft(options(out, paths=paths, queues=second))

    assert str(refusal.value) == (
        f"{out.name}: line 1 was drafted under other tier facts than the flags name, "
        "queues_sha256: a new --out"
    )


@pytest.mark.parametrize(
    ("staging", "queue_tier", "problem"),
    [
        ("logs", "public", "--staging 1: the folder is not named for a tier"),
        (
            "personal",
            "public",
            "--staging 1: the personal tier is read from the logs under the input",
        ),
        ("public", "private", "queue 1: no --staging root is given for its tier"),
    ],
    ids=["not a tier's name", "the personal tier", "a tier with no root"],
)
def test_a_staging_root_outside_the_tiers_or_a_queued_tier_without_a_root_is_refused_before_any_call(
    tmp_path: Path, staging: str, queue_tier: str, problem: str
) -> None:
    """A --staging folder not named for a tier, or named personal, and a public or private bucket with no root given are each refused before any call by position and kind, never by a path."""

    out = tmp_path / "records.jsonl"
    root = tmp_path / staging
    if staging == "public":
        root = STAGED
    else:
        root.mkdir()
    queues = queues_of(
        tmp_path, [(queue_tier, "coding", 1, [STAGED_SESSION])], source=STAGED_SOURCE
    )

    with pytest.raises(ValueError) as refusal:
        draft(options(out, paths=(), staging=(root,), queues=queues))

    assert str(refusal.value) == problem


def test_a_needle_drop_under_the_queues_door_pulls_the_next_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A queue of quota one over b then a, b's kept query carrying a needle of the run's file: b is dropped for a needle and pulls a, which is kept; the bucket stands at position 2 with no shortfall, one needle drop counted and one sidecar line.

    Before the fix the cursor counted the pre-gate end as kept, filled the quota with b and
    never pulled a.
    """

    out = tmp_path / "records.jsonl"
    needle = "ember.quill@example.com"
    scripted(
        tmp_path,
        monkeypatch,
        {
            query_request(SESSION_B, "a"): {
                "json": {
                    "queries": [
                        f"what did the run do with {needle} {QUERY_MARKERS} [vec p1]",
                        f"another {QUERY_MARKERS} [vec p2]",
                    ],
                    "full_detail": f"all of it {QUERY_MARKERS} [vec p3]",
                }
            }
        },
    )
    needles = needle_file(tmp_path, ("email", needle))
    queues = queues_of(tmp_path, [(*BUCKET, 1, [SESSION_B, SESSION_A])])

    report = draft(options(out, queues=queues, needles=needles))

    assert (report.kept, report.dropped) == ([UPSTREAM_A], {"reader": {"needle": 1}})
    assert [line.drop.model_dump(exclude={"place"}) for line in dropped_of(out)] == [
        {"reason": "needle", "kind": "email", "id": needle_id("email", needle)}
    ]
    (bucket,) = report.buckets
    assert (bucket.kept, bucket.position, bucket.shortfall) == ([SESSION_A], 2, 0)
    assert bucket.dropped == {"needle": 1}

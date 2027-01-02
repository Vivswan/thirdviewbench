"""The audit's lines and records for a worker's failure: what a worker's death, timeout or refusal, or a reply the worker could not use, leaves on the operator's screen and in counts.json, beside the run that goes on as before.

Pinned: the notice before a rerun, the notice after a worker's last answer, the failed-turn line
and its record, a session's failure line, the audit's refusal and the refused log's line and
record name the worker, the kind and the exit code and never the worker's stderr or failure line,
which may quote a reply; a turn lost to a reply the worker could not use is said and listed by the
failure's kind, the status beside it; and the run around them is unchanged: the same waits, the
same calls, the same records. The walk's failure line is the drafting pipeline's, pinned in its
own module.
"""

import io
import json
from collections.abc import Callable
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.audit import (
    EXPECTED_COUNTS,
    EXPECTED_LINES,
    LOGS,
    ONE,
    PLANTED,
    QUESTIONS_FILE,
    QUOTED,
    SESSION_ONE,
    SESSIONS_STAND_IN,
    TWO,
    UNREADABLE,
    WORKERS,
    a_unit,
    carrying,
    options,
    quoting,
    records_of,
)
from helpers.endpoint import AUDIT_ARGV

import thirdviewbench.data.audit.cli as cli_module
import thirdviewbench.data.audit.walk.walk as walk_module
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.audit import (
    Counts,
    FailedTurn,
    RefusedLog,
    RouteFailure,
)
from thirdviewbench.contracts.classify import Classification, Failure
from thirdviewbench.contracts.refusal import Place, RefusalError
from thirdviewbench.data.audit.run import Options, audit, plan, reason_of, turn_of
from thirdviewbench.workers import WorkerError

# A worker's failure line naming no request, the planted reply quoted: the worker's own failure, which no rerun mends.
OWN_FAILURE = json.dumps({"error": QUOTED, "path": "-", "kind": "refused"})

# A worker's failure line for a timeout on its first request, the planted reply quoted: a death to the run, which runs the worker again.
TIMEOUT_LINE = json.dumps({"error": QUOTED, "path": "-", "kind": "timeout", "line": 1})

# The first turn of session one as the expected run records it, the one the planted failures lose.
LOST_UUID = "0a0a0003-0000-4000-8000-000000000000"

# That turn's calls in the normal run: its find call's first request and its block request.
LOST_CALLS = 2

# One reply the worker could not use per kind, as its record's failure names it, each with how the failed-turn line says the kind.
UNUSABLE = [
    (
        Failure(
            kind="status",
            status=404,
            retry_after=None,
            message="the route answered with an HTTP status",
        ),
        "status 404",
    ),
    (
        Failure(
            kind="not_json",
            status=None,
            retry_after=None,
            message="the reply is not JSON",
        ),
        "not_json",
    ),
    (
        Failure(
            kind="outside_schema",
            status=None,
            retry_after=None,
            message="the reply is outside its schema",
        ),
        "outside_schema",
    ),
    (
        Failure(
            kind="empty_content",
            status=None,
            retry_after=None,
            message="the reply has no text",
        ),
        "empty_content",
    ),
]


def uuids(out: Path) -> list[str]:
    """The records written under out, by the first eight of each uuid, as the expected lines are compared."""

    return [record.uuid[:8] for record in records_of(out)]


def expected_uuids() -> list[str]:
    """The uuids of the expected records, as the normal run writes them."""

    return [json.loads(line)["uuid"][:8] for line in EXPECTED_LINES]


def said(err: str, opening: str) -> list[str]:
    """The stderr lines that open with `opening`, in order."""

    return [line for line in err.splitlines() if line.startswith(opening)]


@pytest.mark.parametrize(
    ("raised", "words"),
    [
        (
            lambda options: WorkerError(options.workers.sessions, 2, PLANTED),
            "sessions.mts died, exit 2",
        ),
        (
            lambda options: WorkerError(options.workers.sessions, 3, PLANTED).reading(
                Place("log 1 under path 1")
            ),
            "sessions.mts died, exit 3, while reading log 1 under path 1 or a log after it",
        ),
    ],
    ids=["a usage exit of the walk", "the sessions worker dead past the retries"],
)
def test_the_audits_refusal_names_the_worker_the_kind_and_the_exit_code_never_its_stderr(
    raised: Callable[[Options], WorkerError],
    words: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The audit command's refusal on the worker's error the run ends on printed the error whole, the worker's stderr in it.

    It names the worker, the kind and the exit code, for the sessions worker's death the earliest
    log it can be laid to as well, and the exit stays a message exit, status 1.
    """

    def refusing(options: Options) -> Counts:
        raise raised(options)

    monkeypatch.setattr(cli_module, "audit", refusing)
    argv = [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        *AUDIT_ARGV,
        "--out",
        str(tmp_path / "out"),
    ]

    with pytest.raises(SystemExit) as refusal:
        args = build_parser().parse_args(argv)
        args.run(args)

    assert refusal.value.code == f"audit run: {words}"


def test_a_log_the_worker_refuses_is_said_and_listed_by_its_name_and_the_exit_code_never_the_workers_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refused log's line and its record in counts.json carried the worker's failure line, which may quote the log.

    Each names the log, the worker and its exit code, nothing under out carries the worker's
    words, the dry run says the same line, and the logs beside it are audited as before.
    """

    quoting(monkeypatch, walk_module, "sessions.mts")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "a.jsonl").write_bytes(ONE)
    (logs / "b.jsonl").write_bytes(UNREADABLE)
    (logs / "c.jsonl").write_bytes(TWO)
    out = tmp_path / "out"
    workers = replace(WORKERS, sessions=SESSIONS_STAND_IN)
    line = "log 2 under path 1: the sessions worker refused, exit 1"

    captured = io.StringIO()
    with redirect_stderr(captured):
        counts = audit(options(out, paths=(logs,), workers=workers))
    err = captured.getvalue()
    dry = io.StringIO()
    with redirect_stderr(dry):
        plan(options(out, paths=(logs,), workers=workers))

    assert (PLANTED in err, carrying(out, PLANTED), said(err, "log ")) == (
        False,
        [],
        [line],
    )
    assert (PLANTED in dry.getvalue(), dry.getvalue().splitlines()) == (False, [line])
    assert counts.run.refused == [RefusedLog(log=2, under=1, exit_code=1)]
    assert (counts.sessions, counts.turns, counts.run.failed, uuids(out)) == (
        2,
        6,
        [],
        expected_uuids(),
    )


@pytest.mark.parametrize(
    ("failure", "by_kind"), UNUSABLE, ids=[failure.kind for failure, _ in UNUSABLE]
)
def test_a_turn_lost_to_a_reply_the_worker_could_not_use_is_said_and_listed_by_the_failures_kind(
    failure: Failure, by_kind: str
) -> None:
    """Every reply the worker could not use read alike on the failed-turn line and in counts.json, "classify refused, exit 1", so a run folder could not tell a route problem from a model habit.

    The turn is lost with the worker's failure carried whole: the line names the call, the kind
    with the status beside it, and the worker's words, and counts.json keeps the same, read back
    as written.
    """

    record = Classification(
        requested_model="m",
        model=None,
        backend="chat",
        calibrated=False,
        input_tokens=None,
        output_tokens=None,
        attempts=1,
        failure=failure,
        hold=None,
        answers={},
    )

    audited = turn_of(a_unit(["x"]), [record], [], options(Path("out")))
    failed = audited.result
    assert isinstance(failed, FailedTurn)
    counts = Counts.model_validate_json(EXPECTED_COUNTS)
    counts = counts.model_copy(
        update={"run": counts.run.model_copy(update={"failed": [failed]})}
    )
    written = counts.model_dump_json()

    assert (failed.failures, failed.attempts, reason_of(failed.failures[0])) == (
        [RouteFailure(kind="route", failure=failure)],
        1,
        f"{by_kind}, {failure.words}",
    )
    assert json.loads(written)["run"]["failed"][0]["failures"] == [
        {"kind": "route", "failure": failure.model_dump()}
    ]
    assert Counts.model_validate_json(written) == counts


def test_a_counts_file_carrying_a_workers_words_is_refused_by_place_and_one_carrying_none_is_taken_unchanged() -> (
    None
):
    """A counts.json written before the records named the worker, the kind and the exit code carries the worker's words in a failed turn's failure and in a refused log; one written before a route failure carried its kind holds a status and an error alone.

    The reader refuses it, naming each place, and takes one carrying none of them byte for byte.
    """

    old = json.loads(EXPECTED_COUNTS)
    old["run"]["failed"] = [
        {
            "session_id": SESSION_ONE,
            "path": "one.jsonl",
            "turn_index": 1,
            "uuid": LOST_UUID,
            "attempts": 0,
            "failures": [
                {
                    "kind": "worker",
                    "failure": "death",
                    "error": f"classify.mts exited 3: {PLANTED}",
                    "run": 1,
                },
                {
                    "kind": "route",
                    "status": 404,
                    "error": f"HTTP 404 {PLANTED}",
                },
            ],
            "voided": [],
        }
    ]
    old["run"]["refused"] = [{"log": 2, "under": 1, "error": PLANTED}]

    with pytest.raises(RefusalError) as refusal:
        Counts.model_validate_json(json.dumps(old))

    places = [
        ".".join(map(str, error["loc"])) for error in refusal.value.error.errors()
    ]
    assert places == [
        "run.failed.0.failures.0.worker.exit_code",
        "run.failed.0.failures.0.worker.error",
        "run.failed.0.failures.1.route.failure",
        "run.failed.0.failures.1.route.status",
        "run.failed.0.failures.1.route.error",
        "run.refused.0.exit_code",
        "run.refused.0.error",
    ]
    assert PLANTED not in str(refusal.value)
    taken = Counts.model_validate_json(EXPECTED_COUNTS)
    assert taken.model_dump_json(indent=2) + "\n" == EXPECTED_COUNTS

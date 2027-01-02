"""The worker runner: against a worker that echoes its requests, and against the real sessions worker."""

import json
import threading
import time
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

import pytest
from helpers.audit import PLANTED
from pydantic import BaseModel, ConfigDict, RootModel

from thirdviewbench.contracts.audit import WorkerFailureKind
from thirdviewbench.contracts.failure_line import FailureLine
from thirdviewbench.contracts.refusal import Place
from thirdviewbench.contracts.sessions import (
    READER_RULE,
    ApiErrorSkipped,
    NoPatterns,
    ReadingLine,
    SessionsRecord,
    SessionsRequest,
    TextBlock,
    Turn,
)
from thirdviewbench.data.audit.call.retry import fatal
from thirdviewbench.workers import SCRIPTS, WorkerError, WorkerShapeError, run_worker

ROOT = Path(__file__).parent.parent
ECHO = ROOT / "tests" / "helpers" / "workers" / "echo.mts"
LOG = ROOT / "tests" / "data" / "audit" / "sessions" / "one.jsonl"
LOG_SHA256 = sha256(LOG.read_bytes()).hexdigest()
SESSION = "11111111-1111-4111-8111-111111111111"

# Far past a pipe's usual buffer, so a runner that read stdout before stderr would hang on a worker blocked writing this.
LONG_LINE = 100_000

# The AI's texts of LOG, which the spans below name.
FOLDER = "Here is the folder, file by file.\n\n- a.txt\n- b.txt"
FILES = "a.txt, b.txt."
DONE = "Done. [refuse]"

# The reader turns of LOG as the sessions worker reads them, each with its span before and after: the API error before "Try again." sits as a marker in both spans around it, so that turn has no text of its own.
TURNS: list[tuple[int, int, str, str, list[str | None], list[str | None]]] = [
    (0, 1, "09:00", "Show me the folder.", [], [FOLDER]),
    (1, 3, "09:01", "Too long. Halve it. [object=reply][too_long]", [FOLDER], [FILES]),
    (2, 5, "09:02", "Thanks.", [FILES], [None]),
    (3, 7, "09:03", "Try again.", [None], [DONE]),
    (4, 9, "09:04", "Ok.", [DONE], []),
]


class Line(RootModel[dict[str, object]]):
    """One request line of the echo worker, written as given."""


class Odd(RootModel[list[str]]):
    """One request line that is no object, which the echo worker writes back where its record wants an object."""


class Echo(BaseModel):
    """What the echo worker writes back per request."""

    model_config = ConfigDict(extra="forbid")

    line: int
    request: dict[str, object]


class Ending(BaseModel):
    """How a run of the runner ended: the records before the end, and the error when there was one."""

    model_config = ConfigDict(extra="forbid")

    records: list[Echo]
    code: int | None
    report: FailureLine | None
    message: str | None


def ended(requests: list[dict[str, object]]) -> Ending:
    """Run the echo worker over the requests and gather the whole outcome."""

    records: list[Echo] = []
    try:
        records.extend(
            run_worker(ECHO, [], [Line(request) for request in requests], Echo)
        )
    except WorkerError as error:
        return Ending(
            records=records, code=error.code, report=error.report, message=str(error)
        )

    return Ending(records=records, code=None, report=None, message=None)


def echo(line: int, name: str) -> Echo:
    """The record the echo worker writes for the request named `name` on `line`."""

    return Echo(line=line, request={"name": name})


def failed(line: int, padding: str = "") -> FailureLine:
    """The stderr line the echo worker writes when asked to fail on `line`, its error padded when asked."""

    return FailureLine(
        error=f"asked to fail{padding}", path="-", kind="refused", line=line
    )


def span(texts: list[str | None]) -> list[TextBlock | ApiErrorSkipped]:
    """A span's items: a text block per text, the API error's marker for None."""

    return [
        TextBlock(kind="text", text=text)
        if text is not None
        else ApiErrorSkipped(kind="api_error")
        for text in texts
    ]


def turn(
    index: int,
    number: int,
    clock: str,
    text: str,
    before: list[str | None],
    after: list[str | None],
) -> Turn:
    """One expected turn of LOG."""

    return Turn(
        session_id=SESSION,
        path=str(LOG),
        log_sha256=LOG_SHA256,
        turn_index=index,
        uuid=f"0a0a{number:04d}-0000-4000-8000-000000000000",
        timestamp=f"2026-01-03T{clock}:00.000Z",
        text=text,
        kind="human",
        ai_before=span(before),
        ai_after=span(after),
        reader_rule=READER_RULE,
        log_format="claude-code",
        relay_patterns=NoPatterns(source="none"),
    )


@pytest.mark.parametrize(
    ("requests", "expected"),
    [
        (
            [{"name": "a"}, {"name": "b"}, {"name": "c"}],
            Ending(
                records=[echo(1, "a"), echo(2, "b"), echo(3, "c")],
                code=None,
                report=None,
                message=None,
            ),
        ),
        (
            [{"name": "a"}, {"name": "b"}, {"fail": True}, {"name": "d"}],
            Ending(
                records=[echo(1, "a"), echo(2, "b")],
                code=1,
                report=failed(3),
                message="echo.mts refused, exit 1",
            ),
        ),
        (
            [{"name": "a"}, {"fail": True, "pad": LONG_LINE}],
            Ending(
                records=[echo(1, "a")],
                code=1,
                report=failed(2, "x" * LONG_LINE),
                message="echo.mts refused, exit 1",
            ),
        ),
        (
            [{"name": "a"}, {"quit": True}],
            Ending(
                records=[echo(1, "a")],
                code=0,
                report=None,
                message="echo.mts died, exit 0",
            ),
        ),
        (
            [{"usage": True}],
            Ending(
                records=[],
                code=2,
                report=None,
                message="echo.mts died, exit 2",
            ),
        ),
        (
            [{"name": "a"}, {"cut": True}],
            Ending(
                records=[echo(1, "a")],
                code=-9,
                report=None,
                message="echo.mts died, exit -9",
            ),
        ),
    ],
    ids=[
        "every request answered in order",
        "a failure mid-stream",
        "a failure line past the pipe buffer",
        "an exit before the answer",
        "a usage refusal",
        "a line cut by a kill inside a character",
    ],
)
def test_the_runner_hands_back_every_record_before_the_worker_ends(
    requests: list[dict[str, object]], expected: Ending
) -> None:
    """A runner that buffered, reordered, or dropped the records written before a failure, or that stalled on a long error line, would drift silently under a happy-path test alone.

    A worker killed inside a record's line leaves half a line on stdout: read as a record it fails
    the contract and ends the run with no rerun, where the death itself gets one. Killed inside a
    character, it leaves a line a reader that decoded before it read the framing would end the run
    on the same way.
    """

    assert ended(requests) == expected


@pytest.mark.parametrize(
    ("code", "stderr", "expected"),
    [
        (1, '{"error": "e", "path": "-", "kind": "refused", "line": 1}', "refusal"),
        (
            1,
            '{"error": "e", "path": "-", "kind": "timeout", "text_hash": "h"}',
            "timeout",
        ),
        (1, '{"error": "e", "path": "-", "kind": "timeout"}', None),
        (1, '{"error": "e", "path": "-", "kind": "refused"}', None),
        (3, "a crash trace", "death"),
        (-9, "", "death"),
        (2, "usage: a flag", None),
    ],
    ids=[
        "a refusal on a request",
        "a timeout on a request",
        "a timeout naming no request",
        "a refusal naming no request",
        "a crash with a trace",
        "a kill with nothing said",
        "a usage exit",
    ],
)
def test_a_worker_exit_is_read_in_one_place_for_whether_it_ends_the_run_and_how_it_failed(
    code: int, stderr: str, expected: WorkerFailureKind | None
) -> None:
    """A timeout naming no request is the worker's own failure, which ends the run: a reader that called it a timeout would promise a run again that never comes.

    Every worker's exit goes through fatal() and WorkerError.failure, so the walk and a session's
    work cannot read one line two ways.
    """

    error = WorkerError(ECHO, code, stderr)

    assert (None if fatal(error) else error.failure) == expected


@pytest.mark.parametrize(
    ("code", "stderr", "log", "message"),
    [
        (3, PLANTED, None, "echo.mts died, exit 3"),
        (
            3,
            PLANTED,
            "a.jsonl",
            "echo.mts died, exit 3, while reading a.jsonl or a log after it",
        ),
        (
            1,
            json.dumps({"error": PLANTED, "path": "-", "kind": "refused", "line": 1}),
            None,
            "echo.mts refused, exit 1",
        ),
        (
            1,
            json.dumps({"error": PLANTED, "path": "a", "kind": "timeout", "line": 1}),
            None,
            "echo.mts timed out, exit 1",
        ),
    ],
    ids=["a crash trace", "a death laid to a log", "a refusal", "a timeout"],
)
def test_a_worker_errors_message_names_the_script_the_kind_the_exit_code_and_the_log_never_its_stderr(
    code: int, stderr: str, log: Place | None, message: str
) -> None:
    """A worker's stderr may quote a reply, and the error's message carried it into every line, record and refusal that printed the error.

    The message names the script, how it failed, its exit code and the earliest log a death is
    laid to, and the stderr stays on its attribute alone.
    """

    error = WorkerError(ECHO, code, stderr)
    if log is not None:
        error = error.reading(log)

    assert (str(error), error.stderr) == (message, stderr)


def test_a_whole_line_that_is_not_utf8_is_refused_naming_the_line() -> None:
    """A whole line holding a byte that is no UTF-8 is a worker outside its shape, which ends the run naming the line, where a line cut inside a character is the worker's death and gets a run again.

    A runner that read every undecodable line as a death would run a broken worker again and again.
    """

    with pytest.raises(UnicodeDecodeError) as refused:
        list(run_worker(ECHO, [], [Line({"malformed": True})], Echo))

    assert refused.value.__notes__ == ["stdout line 1 of echo.mts"]


def test_a_failure_line_carrying_a_lone_surrogate_is_read_with_the_character_replaced() -> (
    None
):
    """A session id spelt as a lone surrogate escape in a log reaches the worker's failure line in its words, and json.loads keeps the surrogate, which no UTF-8 sink takes.

    The line is healed where it is read, so the report kept on the error is a string any sink
    takes; the message carries none of its words.
    """

    line = (
        '{"error": "turn 0 of session \\ud800: bad", "path": "\\udfff.jsonl", '
        '"kind": "refused", "request": 1}'
    )

    error = WorkerError(ECHO, 1, line)

    assert str(error) == "echo.mts refused, exit 1"
    assert error.report == FailureLine(
        error="turn 0 of session \ufffd: bad",
        path="\ufffd.jsonl",
        kind="refused",
        request=1,
    )


@pytest.mark.parametrize(
    ("line", "words"),
    [
        (
            json.dumps({"error": PLANTED, "path": "-", "line": 1}),
            "echo.mts wrote a failure line outside its contract: kind: missing",
        ),
        (
            json.dumps({"error": PLANTED, "path": "-", "kind": "slow", "line": 1}),
            "echo.mts wrote a failure line outside its contract: kind: literal_error",
        ),
    ],
    ids=["no kind", "a kind outside the two"],
)
def test_a_failure_line_outside_its_shape_is_refused_by_the_place_and_the_kind_never_its_words(
    line: str, words: str
) -> None:
    """A worker whose failure line drops the kind, or names one outside the two, would be read as a refusal or as a crash, each with a path of its own, and pydantic's own refusal quoted the line, a reply it may carry included.

    The line is refused instead, naming the script, what it lacks by its place and the kind,
    nothing of its words, which the commands print as they are.
    """

    with pytest.raises(WorkerShapeError) as refused:
        WorkerError(ECHO, 1, line)

    assert str(refused.value) == words


def test_a_record_outside_the_workers_contract_is_refused_by_the_script_the_number_the_place_and_the_kind_never_its_text() -> (
    None
):
    """A stdout line outside its contract was refused by pydantic's own error, which quoted the line, the reply it may carry included, into every command's error line.

    The echo worker writes a request that is no object back where its record wants one, a planted
    sentence in it: the refusal names the script, the record's number, the place and the kind
    alone, and ends the run.
    """

    with pytest.raises(WorkerShapeError) as refused:
        list(run_worker(ECHO, [], [Odd([PLANTED])], Echo))

    assert (
        str(refused.value)
        == "echo.mts wrote record 1 outside its contract: request: dict_type"
    )


def test_the_real_sessions_worker_answers_through_the_runner_in_the_turn_contract(
    tmp_path: Path,
) -> None:
    """The runner's decoding and the Turn contract drift apart from what packages/gateway/src/sessions.mts writes without this cross-check.

    The worker is fed as the walk feeds it, a requests file in place of the lock step, since one log
    answers with many turns.
    """

    requests = tmp_path / "requests.jsonl"
    requests.write_text(
        SessionsRequest(path=str(LOG)).model_dump_json() + "\n", encoding="utf-8"
    )

    reading, *turns = [
        line.root
        for line in run_worker(
            SCRIPTS / "sessions.mts",
            ["--log-format", "claude-code", str(requests)],
            [],
            SessionsRecord,
        )
    ]

    assert reading == ReadingLine(
        kind="reading",
        reader_rule=READER_RULE,
        log_format="claude-code",
        relay_patterns=NoPatterns(source="none"),
    )
    assert turns == [turn(*row) for row in TURNS]


def test_a_worker_that_leaves_while_a_request_is_written_keeps_the_records_it_wrote() -> (
    None
):
    """A worker that refuses and exits while requests are still being written hands back every record it wrote.

    Under a window of four the echo worker answers request one and refuses request two while the
    source takes its time over request three, and record one stands before the error. A broken pipe
    that drained stdout unread would drop that record, under-count its attempts and send its group
    again.
    """

    def slowly() -> Iterator[Line]:
        yield Line({"name": "a"})
        yield Line({"fail": True})
        time.sleep(0.3)
        yield Line({"name": "c"})

    records: list[Echo] = []
    with pytest.raises(WorkerError) as failure:
        records.extend(run_worker(ECHO, [], slowly(), Echo, window=4))

    assert records == [Echo(line=1, request={"name": "a"})]
    assert failure.value.report is not None
    assert (failure.value.code, failure.value.report.line) == (1, 2)


@pytest.mark.parametrize(
    "window", [2, 4], ids=["under a window of two", "under a window of four"]
)
def test_requests_and_answers_larger_than_a_pipe_pass_under_a_window(
    window: int,
) -> None:
    """Four requests of a hundred thousand characters, echoed back as large, come back whole under a window.

    The runner reads the worker's stdout while a request is still being written. A write that
    blocked until the request was through would wait on a worker blocked writing its answer into a
    full pipe, each on the other, and embed's answers are that large.
    """

    text = "x" * 100_000
    requests = [Line({"name": str(index), "text": text}) for index in range(4)]
    echoed: list[Echo] = []

    def run() -> None:
        echoed.extend(run_worker(ECHO, [], requests, Echo, window=window))

    # On its own thread with a bound, so a runner that blocks fails the test instead of hanging the run.
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(30)

    assert not worker.is_alive()
    assert [(record.line, record.request["name"]) for record in echoed] == [
        (1, "0"),
        (2, "1"),
        (3, "2"),
        (4, "3"),
    ]
    assert all(record.request["text"] == text for record in echoed)

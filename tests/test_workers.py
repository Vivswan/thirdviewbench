"""The worker runner: against a worker that echoes its requests, and against the real sessions worker."""

from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, RootModel

from thirdviewbench.contracts.sessions import SessionsRequest, Turn
from thirdviewbench.workers import SCRIPTS, WorkerError, run_worker

ROOT = Path(__file__).parent.parent
ECHO = ROOT / "tests" / "helpers" / "workers" / "echo.mts"
LOG = ROOT / "tests" / "data" / "audit" / "sessions" / "one.jsonl"
SESSION = "11111111-1111-4111-8111-111111111111"

# Far past a pipe's usual buffer, so a runner that read stdout before stderr would hang on a worker blocked writing this.
LONG_LINE = 100_000

# The human turns of LOG as the sessions worker reads them. The API error before "Try again." leaves it no reply of its own.
TURNS = [
    (0, 1, "09:00", "Show me the folder.", []),
    (
        1,
        3,
        "09:01",
        "Too long. Halve it. [pushback][too_long]",
        ["Here is the folder, file by file.\n\n- a.txt\n- b.txt"],
    ),
    (2, 5, "09:02", "Thanks.", ["a.txt, b.txt."]),
    (3, 7, "09:03", "Try again.", []),
    (4, 9, "09:04", "Ok.", ["Done. [refuse]"]),
]


class Line(RootModel[dict[str, object]]):
    """One request line of the echo worker, written as given."""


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
    report: dict[str, object] | None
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


def failed(line: int, padding: str = "") -> dict[str, object]:
    """The stderr line the echo worker writes when asked to fail on `line`."""

    return {"error": "asked to fail", "path": "-", "line": line, "padding": padding}


def turn(index: int, number: int, clock: str, text: str, replies: list[str]) -> Turn:
    """One expected turn of LOG."""

    return Turn(
        session_id=SESSION,
        path=str(LOG),
        turn_index=index,
        uuid=f"0a0a{number:04d}-0000-4000-8000-000000000000",
        timestamp=f"2026-01-03T{clock}:00.000Z",
        text=text,
        assistant_texts=replies,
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
                message="echo.mts exited 1: asked to fail",
            ),
        ),
        (
            [{"name": "a"}, {"fail": True, "pad": LONG_LINE}],
            Ending(
                records=[echo(1, "a")],
                code=1,
                report=failed(2, "x" * LONG_LINE),
                message="echo.mts exited 1: asked to fail",
            ),
        ),
        (
            [{"name": "a"}, {"quit": True}],
            Ending(
                records=[echo(1, "a")],
                code=0,
                report=None,
                message="echo.mts exited 0: request 2 left unanswered",
            ),
        ),
        (
            [{"usage": True}],
            Ending(
                records=[],
                code=2,
                report=None,
                message="echo.mts exited 2: usage: the echo worker was asked for its usage block\n  bun echo.mts",
            ),
        ),
    ],
    ids=[
        "every request answered in order",
        "a failure mid-stream",
        "a failure line past the pipe buffer",
        "an exit before the answer",
        "a usage refusal",
    ],
)
def test_the_runner_hands_back_every_record_before_the_worker_ends(
    requests: list[dict[str, object]], expected: Ending
) -> None:
    """A runner that buffered, reordered, or dropped the records written before a failure, or that stalled on a long error line, would drift silently under a happy-path test alone."""

    assert ended(requests) == expected


def test_the_real_sessions_worker_answers_through_the_runner_in_the_turn_contract(
    tmp_path: Path,
) -> None:
    """The runner's decoding and the Turn contract drift apart from what scripts/sessions.mts writes without this cross-check. The worker is fed as the walk feeds it, a requests file in place of the lock step, since one log answers with many turns."""

    requests = tmp_path / "requests.jsonl"
    requests.write_text(
        SessionsRequest(path=str(LOG)).model_dump_json() + "\n", encoding="utf-8"
    )

    turns = list(run_worker(SCRIPTS / "sessions.mts", [str(requests)], [], Turn))

    assert turns == [turn(*row) for row in TURNS]

"""One bun worker run as a subprocess: request lines in, the records of its contract out, its stderr line as the error."""

import contextlib
import json
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import IO

from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"

# How each worker's failure line names the request it failed on: classify, draft and embed their line, sessions its request, render the reply's text_hash. A line naming none failed before or outside any request.
REQUEST_KEYS = ("line", "request", "text_hash")


class WorkerError(Exception):
    """A worker exited non-zero, or exited before answering a request.

    Attributes:
        script: the worker's script.
        code: its exit code.
        stderr: everything it wrote to stderr.
        report: the fields of the one JSON line a worker writes on failure (error, path, and what else it adds), None when stderr holds anything else.
    """

    def __init__(
        self, script: Path, code: int, stderr: str, unanswered: int | None = None
    ) -> None:
        self.script = script
        self.code = code
        self.stderr = stderr
        self.report = report_of(stderr)

        reason = stderr.strip()
        if self.report is not None:
            reason = str(self.report["error"])
        if reason == "" and unanswered is not None:
            reason = f"request {unanswered} left unanswered"

        where = ""
        if self.report is not None and self.report.get("path") not in (None, "-"):
            where = f" on {self.report['path']}"

        super().__init__(f"{script.name} exited {code}{where}: {reason}")

    @property
    def on_request(self) -> bool:
        """Whether the worker's failure line names the request it failed on, which a rerun of the others can get past. A line naming none is the worker's own failure."""

        if self.report is None:
            return False

        return any(self.report.get(key) is not None for key in REQUEST_KEYS)


def report_of(stderr: str) -> dict[str, object] | None:
    """The stderr text as the one JSON object a worker writes on failure, None for anything else (a usage block, a crash trace)."""

    try:
        parsed = json.loads(stderr)
    except ValueError:
        return None

    if not isinstance(parsed, dict) or "error" not in parsed:
        return None

    return parsed


def parsed[Record: BaseModel](
    line: str, record: type[Record], script: Path, number: int
) -> Record:
    """The stdout line as a record of the worker's contract. A line outside it is refused with the line named."""

    try:
        return record.model_validate_json(line)
    except ValidationError as error:
        error.add_note(f"stdout line {number} of {script.name}")
        raise


def exchanged(process: subprocess.Popen[str], request: BaseModel) -> str | None:
    """Write one request line and read the worker's answer line, None when the worker left before answering."""

    try:
        process.stdin.write(request.model_dump_json() + "\n")
        process.stdin.flush()
    except BrokenPipeError:
        return None

    line = process.stdout.readline()
    if line == "":
        return None

    return line


def ended(process: subprocess.Popen[str]) -> int:
    """Let a worker that stopped answering run out: stdin closed, stdout drained, and its exit code."""

    with contextlib.suppress(BrokenPipeError):
        process.stdin.close()

    process.stdout.read()
    return process.wait()


def text_of(stderr: IO[bytes]) -> str:
    """Everything the worker wrote to its stderr file, read back from the start."""

    stderr.seek(0)
    return stderr.read().decode("utf-8", errors="replace")


def run_worker[Record: BaseModel](
    script: Path,
    args: Sequence[str],
    requests: Iterable[BaseModel],
    record: type[Record],
) -> Iterator[Record]:
    """Run `bun <script> <args>` and read back one record per request.

    Each request goes to the worker's stdin as one JSON line, and its record is read before the next
    request is pulled from `requests`, so a lazy source sees each answer as it comes. Once the requests
    are spent, stdin is closed and whatever the worker still writes is read back too. The worker's
    stderr goes to an unnamed temporary file, not a pipe, so an error line of any length cannot stall it
    while this side waits on stdout.

    Args:
        script: the worker's .mts file, the five of this repository under SCRIPTS.
        args: the command line after the script.
        requests: the request lines, each a model of the worker's request contract, or none for a worker that reads its input from `args`.
        record: the worker's record contract, which every stdout line is parsed by.

    Yields:
        One record per stdout line, in the worker's order.

    Raises:
        WorkerError: the worker exited non-zero, or before answering a request, with every record yielded before it standing.
        ValidationError: a stdout line is outside the record contract.
    """

    command = ["bun", str(script), *args]
    with (
        tempfile.TemporaryFile() as stderr,
        # encoding pins the worker pipes to UTF-8 whatever the locale. The marked rule is about a Python older
        # than 3.6, under this project's floor of 3.13.
        subprocess.Popen(  # nosemgrep: python.lang.compatibility.python36.python36-compatibility-Popen2
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            encoding="utf-8",
        ) as process,
    ):
        number = 0
        for request in requests:
            number += 1
            line = exchanged(process, request)
            if line is None:
                code = ended(process)
                raise WorkerError(script, code, text_of(stderr), unanswered=number)

            yield parsed(line, record, script, number)

        process.stdin.close()
        for line in process.stdout:
            number += 1
            yield parsed(line, record, script, number)

        code = process.wait()
        failure = text_of(stderr)

    if code != 0:
        raise WorkerError(script, code, failure)

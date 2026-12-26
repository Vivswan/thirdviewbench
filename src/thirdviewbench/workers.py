"""One bun worker run as a subprocess: request lines in, the records of its contract out, its stderr line as the error."""

import contextlib
import json
import re
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import IO

from pydantic import BaseModel, ValidationError

from thirdviewbench.contracts.failure_line import FailureLine

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"

# A lone surrogate: JSON's escape can spell one, json.loads keeps it, and no UTF-8 sink takes it.
LONE_SURROGATE = re.compile("[\ud800-\udfff]")


class WorkerError(Exception):
    """A worker exited non-zero, or ended its stdout before or inside an answer. `silence` is what the runner saw, the reason when the worker's stderr says nothing.

    Attributes:
        script: the worker's script.
        code: its exit code.
        stderr: everything it wrote to stderr.
        report: the worker's failure line, None when stderr holds anything else.
    """

    def __init__(
        self, script: Path, code: int, stderr: str, silence: str | None = None
    ) -> None:
        self.script = script
        self.code = code
        self.stderr = stderr
        self.report = report_of(stderr)

        reason = stderr.strip()
        if self.report is not None:
            reason = self.report.error
        if reason == "" and silence is not None:
            reason = silence

        where = ""
        if self.report is not None and self.report.path != "-":
            where = f" on {self.report.path}"

        super().__init__(f"{script.name} exited {code}{where}: {reason}")

    @property
    def on_request(self) -> bool:
        """Whether the worker's failure line names the request it failed on, which a rerun of the others can get past. A line naming none, or no line at all, is the worker's own failure."""

        return self.report is not None and self.report.on_request


def well_formed(value: object) -> object:
    """The value with every lone surrogate in a string replaced by U+FFFD, so the line's words can be written to counts.json and stderr. json.loads pairs a high and a low escape into one character, so any surrogate left is lone."""

    if isinstance(value, str):
        return LONE_SURROGATE.sub("\N{REPLACEMENT CHARACTER}", value)

    return value


def report_of(stderr: str) -> FailureLine | None:
    """The stderr text as the worker's failure line, None for anything else (a usage block, a crash trace).

    Raises:
        ValidationError: the text is a JSON object with an error key outside the FailureLine contract, a worker outside its shape.
    """

    try:
        parsed = json.loads(stderr)
    except ValueError:
        return None

    if not isinstance(parsed, dict) or "error" not in parsed:
        return None

    return FailureLine.model_validate(
        {key: well_formed(value) for key, value in parsed.items()}
    )


def parsed[Record: BaseModel](
    line: bytes, record: type[Record], script: Path, number: int
) -> Record:
    """The stdout line, framed whole, as a record of the worker's contract. A line outside it, or not UTF-8, is refused with the line named."""

    try:
        return record.model_validate_json(line.decode("utf-8"))
    except (UnicodeDecodeError, ValidationError) as error:
        error.add_note(f"stdout line {number} of {script.name}")
        raise


def exchanged(process: subprocess.Popen[bytes], request: BaseModel) -> bytes | None:
    """Write one request line and read the worker's answer line, None when the worker left before answering or inside its answer, a line stdout ended before its newline."""

    try:
        process.stdin.write(request.model_dump_json().encode("utf-8") + b"\n")
        process.stdin.flush()
    except BrokenPipeError:
        return None

    line = process.stdout.readline()
    if not line.endswith(b"\n"):
        return None

    return line


def ended(process: subprocess.Popen[bytes]) -> int:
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
        WorkerError: the worker exited non-zero, or ended its stdout before or inside an answer, with every record yielded before it standing.
        ValidationError: a stdout line is outside the record contract, or the failure line is outside FailureLine.
        UnicodeDecodeError: a stdout line framed whole is not UTF-8.
    """

    command = ["bun", str(script), *args]
    with (
        tempfile.TemporaryFile() as stderr,
        # The pipes carry bytes: a line's framing is read before its decoding, since a worker killed inside a
        # character leaves a line no strict decoder takes.
        subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
        ) as process,
    ):
        number = 0
        for request in requests:
            number += 1
            line = exchanged(process, request)
            if line is None:
                code = ended(process)
                silence = f"request {number} left unanswered"
                raise WorkerError(script, code, text_of(stderr), silence)

            yield parsed(line, record, script, number)

        process.stdin.close()
        cut = False
        for line in process.stdout:
            if not line.endswith(b"\n"):
                cut = True
                break

            number += 1
            yield parsed(line, record, script, number)

        code = process.wait()
        failure = text_of(stderr)

    # A line stdout ended inside is the worker's death, not a record: the worker writes a record whole or not at all.
    if cut:
        silence = f"stdout ended inside record {number + 1}"
        raise WorkerError(script, code, failure, silence)

    if code != 0:
        raise WorkerError(script, code, failure)

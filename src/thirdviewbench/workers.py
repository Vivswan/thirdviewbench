"""One bun worker run as a subprocess: request lines in, the records of its contract out, its stderr line as the error."""

import contextlib
import json
import os
import re
import select
import subprocess
import tempfile
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import IO

from pydantic import BaseModel, ValidationError

from thirdviewbench.contracts.failure_line import FailureLine

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"

# A lone surrogate: JSON's escape can spell one, json.loads keeps it, and no UTF-8 sink takes it.
LONE_SURROGATE = re.compile("[\ud800-\udfff]")

# How much of the worker's stdout one read takes at most.
CHUNK = 65536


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


class Lines:
    """The worker's stdout read in chunks and split into lines, so a line the worker has already written is known to be there without blocking, and read before anything else is sent.

    Attributes:
        stream: the worker's stdout, unbuffered, read here alone.
        rest: the bytes read past the last newline.
        lines: the whole lines read and not yet handed out, each with its newline.
        ended: whether the stream reached its end.
    """

    def __init__(self, stream: IO[bytes]) -> None:
        self.stream = stream
        self.rest = bytearray()
        self.lines: deque[bytes] = deque()
        self.ended = False

    def ready(self) -> bool:
        """Whether a line is in hand or the worker has written something not yet read. A readline then blocks only for the rest of a line written in more than one chunk, which the worker is in the middle of writing."""

        if self.lines:
            return True

        return not self.ended and select.select([self.stream], [], [], 0)[0] != []

    def fill(self) -> None:
        """Read what the worker has written, one chunk, into the lines in hand, the stream's end noted."""

        chunk = self.stream.read(CHUNK)
        if not chunk:
            self.ended = True
            return

        self.rest += chunk
        *whole, rest = self.rest.split(b"\n")
        self.lines.extend(bytes(line) + b"\n" for line in whole)
        self.rest = bytearray(rest)

    def readline(self) -> bytes:
        """The next line with its newline, the bytes stdout ended inside of when it ended inside a line, or nothing once it ended clean."""

        while not self.lines and not self.ended:
            self.fill()

        if self.lines:
            return self.lines.popleft()

        cut = bytes(self.rest)
        self.rest.clear()
        return cut


def written(process: subprocess.Popen[bytes], request: BaseModel, lines: Lines) -> bool:
    """Write one request line, the worker's stdout read into `lines` meanwhile, so a request and an answer each larger than a pipe cannot block each other. False when the worker left and the pipe is broken."""

    stdin = process.stdin
    data = memoryview(request.model_dump_json().encode("utf-8") + b"\n")
    while data:
        reading = [] if lines.ended else [process.stdout]
        readable, writable, _ = select.select(reading, [stdin], [])
        if readable:
            lines.fill()
        if not writable:
            continue

        try:
            count = stdin.write(data[:CHUNK])
        except BrokenPipeError:
            return False

        data = data[count or 0 :]

    return True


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
    window: int = 1,
) -> Iterator[Record]:
    """Run `bun <script> <args>` and read back one record per request.

    Each request goes to the worker's stdin as one JSON line, up to `window` of them ahead of their
    records, and the records come back in the requests' order. A record the worker has already
    written is read before the next request is pulled from `requests`, so a lazy source sees each
    answer as it comes, and the next request is pulled only while fewer than `window` are
    unanswered. A request is written while whatever the worker answers meanwhile is read, so a
    request and an answer each larger than a pipe cannot block each other. A source that has
    nothing now is asked again after each answer while any is outstanding, since an answer may put
    a request back, and stdin is closed only once it has nothing and nothing is outstanding,
    whatever the worker still writes read back too. A worker that leaves while a request is being
    written has what it wrote before read back first. The worker's stderr goes to an unnamed
    temporary file, not a pipe, so an error line of any length cannot stall it while this side
    waits on stdout.

    Args:
        script: the worker's .mts file, the five of this repository under SCRIPTS.
        args: the command line after the script.
        requests: the request lines, each a model of the worker's request contract, or none for a worker that reads its input from `args`; an iterator may yield again after a StopIteration.
        record: the worker's record contract, which every stdout line is parsed by.
        window: how many requests may be unanswered at once, the worker's own --window.

    Yields:
        One record per stdout line, in the worker's order.

    Raises:
        WorkerError: the worker exited non-zero, or ended its stdout before or inside an answer, with every record yielded before it standing.
        ValidationError: a stdout line is outside the record contract, or the failure line is outside FailureLine.
        UnicodeDecodeError: a stdout line framed whole is not UTF-8.
        ValueError: `window` is below one.
    """

    if window < 1:
        raise ValueError(f"a window is one request or more, not {window}")

    command = ["bun", str(script), *args]
    with (
        tempfile.TemporaryFile() as stderr,
        # The pipes carry bytes: a line's framing is read before its decoding, since a worker killed inside a
        # character leaves a line no strict decoder takes. stdout is unbuffered, so Lines alone holds what was read.
        subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            bufsize=0,
        ) as process,
    ):
        # stdin takes what the pipe has room for at each turn, so a large request is written between reads of stdout.
        os.set_blocking(process.stdin.fileno(), False)
        lines = Lines(process.stdout)
        source = iter(requests)
        sent = 0
        answered = 0
        broken = False
        while True:
            # What the worker has written already is read first, so an answer waits on no further request.
            outstanding = answered < sent
            reading = outstanding and (
                broken or lines.ready() or sent - answered >= window
            )
            request = None if reading or broken else next(source, None)
            if request is not None:
                sent += 1
                if not written(process, request, lines):
                    # The worker left: what it wrote before stands, read back before its exit is reported.
                    broken = True
                    with contextlib.suppress(BrokenPipeError):
                        process.stdin.close()

                continue

            if not outstanding:
                break

            line = lines.readline()
            if not line.endswith(b"\n"):
                code = ended(process)
                silence = f"request {answered + 1} left unanswered"
                raise WorkerError(script, code, text_of(stderr), silence)

            answered += 1
            yield parsed(line, record, script, answered)

        with contextlib.suppress(BrokenPipeError):
            process.stdin.close()

        cut = False
        line = lines.readline()
        while line:
            if not line.endswith(b"\n"):
                cut = True
                break

            answered += 1
            yield parsed(line, record, script, answered)
            line = lines.readline()

        code = process.wait()
        failure = text_of(stderr)

    # A line stdout ended inside is the worker's death, not a record: the worker writes a record whole or not at all.
    if cut:
        silence = f"stdout ended inside record {answered + 1}"
        raise WorkerError(script, code, failure, silence)

    if code != 0:
        raise WorkerError(script, code, failure)

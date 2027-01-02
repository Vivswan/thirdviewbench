"""One bun worker run as a subprocess: request lines in, the records of its contract out, its stderr line as the error."""

import contextlib
import os
import re
import select
import subprocess
import tempfile
import threading
from collections import deque
from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Literal, get_args

from pydantic import BaseModel

from thirdviewbench.contracts.audit import WorkerFailureKind
from thirdviewbench.contracts.emit import leftover, sources, stale
from thirdviewbench.contracts.failure_line import FailureLine
from thirdviewbench.contracts.refusal import (
    HouseRefusal,
    Place,
    RefusalError,
    refuse,
    stored_detail,
)
from thirdviewbench.readers.json_line import JsonLineError, loaded_json
from thirdviewbench.readers.json_text import json_value
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import is_there

# The repository's root, which every worker runs from, and the bench member's, packages/bench, the parent of src/ and tests/.
ROOT = Path(__file__).resolve().parents[4]
PACKAGE = Path(__file__).resolve().parents[2]

# The gateway member: its src/ holds the two worker scripts, its generated/ the schema modules they import, which the contracts emit and the tests point elsewhere.
GATEWAY = ROOT / "packages" / "gateway"
SCRIPTS = GATEWAY / "src"
GENERATED = GATEWAY / "generated"

# A lone surrogate: JSON's escape can spell one, json.loads keeps it, and no UTF-8 sink takes it.
LONE_SURROGATE = re.compile("[\ud800-\udfff]")

# How much of the worker's stdout one read takes at most.
CHUNK = 65536

# How a worker failed, as every line and record says it, by the kind its exit said.
HOW: dict[WorkerFailureKind, str] = {
    "death": "died",
    "timeout": "timed out",
    "refusal": "refused",
}

# bun's switch against its automatic load of a .env from the working directory, so the variable --api-key-env names is read from the environment alone.
NO_ENV_FILE = "--no-env-file"


# The APIs a group's models answer on, as --api names them: chat completions, the default, or the Responses API.
type Api = Literal["chat", "responses"]

# The two names, for argparse's choices.
API_NAMES: tuple[str, ...] = get_args(Api.__value__)


@dataclass(frozen=True)
class Endpoint:
    """Where a call posts, as the group's flags name it. The key's value is read nowhere here: the client reads the named variable from the environment when it is built.

    Attributes:
        base_url: the endpoint's base URL, used as given with its path kept.
        api_key_env: the name of the environment variable holding the bearer token.
        headers_env: the name of the variable holding the extra request headers as a JSON object, None for none.
        api: the API the group's models answer on, chat completions unless --api says responses.
    """

    base_url: str
    api_key_env: str
    headers_env: str | None = None
    api: Api = "chat"


# The endpoint groups of one command line by name, in the order their --endpoint flags opened them.
type Endpoints = Mapping[str, Endpoint]


@dataclass(frozen=True)
class GroupedModel:
    """A model as every model flag names one, NAME:model: the endpoint group its calls go through, and the id that group's endpoint knows.

    Attributes:
        endpoint: the group's name, as --endpoint gave it, which every record names in place of a URL.
        id: the model's id after the first colon, as the endpoint knows it, colons of its own kept.
    """

    endpoint: str
    id: str

    def __str__(self) -> str:
        """The model as the operator gave it, NAME:model."""

        return f"{self.endpoint}:{self.id}"


def refuse_ungrouped(endpoints: Endpoints, models: Iterable[GroupedModel]) -> None:
    """Refuse a model naming a group `endpoints` lacks: the parser's rule, said once more where a run's options are built in code.

    Raises:
        ValueError: a model's group is not among the endpoints, named by the model and the group.
    """

    for model in models:
        if model.endpoint not in endpoints:
            raise ValueError(
                f"{model} names the endpoint group {model.endpoint}, which no --endpoint opened"
            )


def from_root(path: Path) -> Path:
    """The path as the repository names it, from ROOT, or as given when it sits outside."""

    if path.is_relative_to(ROOT):
        return path.relative_to(ROOT)

    return path


class StaleGeneratedError(Exception):
    """A module under `folder`, the generated/ in use, is missing or behind the contracts, or left by an earlier emitter for a contract since retired, so a worker started now would read a shape or a word the contracts no longer write.

    The folder is named whole when no module of it is there; the leftovers are counted, never
    named, their names being the folder's listing.

    Attributes:
        behind: the modules missing or differing, in the emitter's order.
        left: how many modules of retired contracts the folder holds.
    """

    def __init__(self, behind: Sequence[Path], left: int, folder: Path) -> None:
        self.behind = behind
        self.left = left

        names = [str(from_root(path)) for path in behind]
        folder_gone = len(behind) == len(sources()) and not any(
            is_there(path) for path in behind
        )
        if folder_gone:
            names = [f"{from_root(folder)}/"]
        if left == 1:
            names.append("1 module of a retired contract")
        elif left:
            names.append(f"{left} modules of retired contracts")
        modules = (1 if folder_gone else len(behind)) + left
        verb = "is" if modules == 1 else "are"

        super().__init__(
            f"{', '.join(names)} {verb} missing or behind packages/bench/src/thirdviewbench/contracts: "
            "run bun run bootstrap, then rerun"
        )


class WorkerShapeError(ValueError):
    """A worker outside its shape, which no rerun mends: a stdout record or its failure line outside its contract, said by the script, what it wrote and the first problem's place and kind, never the text, which may quote a reply."""

    def __init__(self, script: Path, what: str, detail: str) -> None:
        super().__init__(f"{script.name} wrote {what} outside its contract: {detail}")


class ProtocolError(HouseRefusal, ValueError):
    """A worker outside the run's protocol, which no rerun mends: an answer past the records asked, or a held record with no hold to wait on, said by the script and the kind; a ValueError, so a caller that catches one catches it."""


def exit_words(worker: str, failure: WorkerFailureKind, code: int) -> str:
    """How `worker` left, as every line and record says it: the worker, the kind and its exit code, never its stderr, which may quote a reply."""

    return f"{worker} {HOW[failure]}, exit {code}"


class WorkerError(Exception):
    """A worker exited non-zero, or ended its stdout before or inside an answer.

    Its message names the script, how it failed and its exit code, and for a death the earliest
    log it can be laid to. What the worker wrote, which may quote a reply, stays on `stderr`
    alone and reaches no line, record or report through the message.

    Attributes:
        script: the worker's script.
        code: its exit code.
        stderr: everything it wrote to stderr, never in the message.
        silence: what the runner saw when the worker's stderr said nothing: a request left unanswered, or stdout ended inside a record.
        report: the worker's failure line, None when stderr holds anything else.
        log: the place of the earliest log the death can be laid to, a position and never a name, given by the caller for a death with no line.
    """

    def __init__(
        self,
        script: Path,
        code: int,
        stderr: str,
        silence: str | None = None,
        log: Place | None = None,
    ) -> None:
        self.script = script
        self.code = code
        self.stderr = stderr
        self.silence = silence
        self.log = log
        self.report = report_of(stderr, script)

        words = exit_words(script.name, self.failure, code)
        if log is not None and self.report is None:
            words = f"{words}, while reading {log} or a log after it"
        super().__init__(words)

    @property
    def failure(self) -> WorkerFailureKind:
        """How the worker failed, as its exit said: a death wrote no failure line, a timeout or a refusal named its kind."""

        if self.report is None:
            return "death"

        if self.report.kind == "timeout":
            return "timeout"

        return "refusal"

    def reading(self, log: Place) -> WorkerError:
        """The same failure naming `log`, the place of the earliest log the caller can lay the death to, for a death that wrote no line to name one; a place and never a str, so no name or given path can reach the death line."""

        return WorkerError(self.script, self.code, self.stderr, self.silence, log)

    @property
    def on_request(self) -> bool:
        """Whether the worker's failure line names the request it failed on, which a rerun of the others can get past. A line naming none, or no line at all, is the worker's own failure."""

        return self.report is not None and self.report.on_request


def generated_current() -> None:
    """Refuse before any worker starts while a module under GENERATED is missing or differs from what the contracts emit now, or was left there by a contract since retired.

    Every command that starts a worker calls this first, so a stale generated/ is one line naming
    the file, never a worker crashing on a field it cannot find.

    Raises:
        StaleGeneratedError: a module is missing or behind, every such module named, or left, the leftovers counted.
        PlacedError: a module cannot be read or the folder cannot be listed, placed by the generated folder's name and the module's, the package's own text, with the errno's kind, as the comparison raises it.
        OSError: the comparison failed naming no file, passed as it is.
    """

    behind = stale(GENERATED)
    left = leftover(GENERATED)

    if behind or left:
        raise StaleGeneratedError(behind, len(left), GENERATED)


def well_formed(value: object) -> object:
    """The value with every lone surrogate in a string replaced by U+FFFD, so the failure line kept on the error is a string any UTF-8 sink takes, though no line or record carries its words.

    json.loads pairs a high and a low escape into one character, so any surrogate left is lone.
    """

    if isinstance(value, str):
        return LONE_SURROGATE.sub("\N{REPLACEMENT CHARACTER}", value)

    return value


def report_of(stderr: str, script: Path) -> FailureLine | None:
    """The stderr text as the failure line of `script`, None for anything else (a usage block, a crash trace).

    Raises:
        WorkerShapeError: the text is a JSON object with an error key outside the FailureLine contract, a worker outside its shape, said by the first problem's place and kind.
    """

    try:
        parsed = json_value(stderr)
    except ValueError:
        return None

    if not isinstance(parsed, dict) or "error" not in parsed:
        return None

    document = {key: well_formed(value) for key, value in parsed.items()}
    try:
        return validated(document, FailureLine)
    except RefusalError as error:
        refuse(WorkerShapeError(script, "a failure line", stored_detail(error)))


def parsed[Record: BaseModel](
    line: bytes, record: type[Record], script: Path, number: int
) -> Record:
    """The stdout line, framed whole, as record number `number` of the worker's contract.

    Raises:
        WorkerShapeError: the line is no JSON or outside the contract, said by the script, the record's number and the first problem's place and kind, never the line's text.
        UnicodeDecodeError: the line is not UTF-8, named in a note.
    """

    try:
        text = line.decode("utf-8")
    except UnicodeDecodeError as error:
        error.add_note(f"stdout line {number} of {script.name}")
        raise

    try:
        return validated(loaded_json(text), record)
    except JsonLineError as error:
        refuse(WorkerShapeError(script, f"record {number}", str(error)))
    except RefusalError as error:
        refuse(WorkerShapeError(script, f"record {number}", stored_detail(error)))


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


def pipes_of(process: subprocess.Popen[bytes]) -> tuple[IO[bytes], IO[bytes]]:
    """The worker's stdin and stdout, both pipes by run_worker's own Popen call, which types each as optional since a caller may ask for none."""

    stdin, stdout = process.stdin, process.stdout
    if stdin is None or stdout is None:
        raise RuntimeError("the worker was started without its pipes")

    return stdin, stdout


def written(stdin: IO[bytes], request: BaseModel, lines: Lines) -> bool:
    """Write one request line, the worker's stdout read into `lines` meanwhile, so a request and an answer each larger than a pipe cannot block each other. False when the worker left and the pipe is broken."""

    data = memoryview(request.model_dump_json().encode("utf-8") + b"\n")
    while data:
        reading = [] if lines.ended else [lines.stream]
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


def ended(process: subprocess.Popen[bytes], stdin: IO[bytes], stdout: IO[bytes]) -> int:
    """Let a worker that stopped answering run out: stdin closed, stdout drained, and its exit code."""

    with contextlib.suppress(BrokenPipeError):
        stdin.close()

    stdout.read()
    return process.wait()


def text_of(stderr: IO[bytes]) -> str:
    """Everything the worker wrote to its stderr file, read back from the start."""

    stderr.seek(0)
    return stderr.read().decode("utf-8", errors="replace")


# The workers alive now, for the stop that ends a run at once: a worker runs in a session of its own, where the terminal's interrupt never reaches it, so the run's own end must.
LIVE: set[subprocess.Popen[bytes]] = set()
LIVE_LOCK = threading.Lock()

# Set under LIVE_LOCK once the live workers are being ended: a worker registering after that is ended at its start, since a thread of the run may still start one after the ending took its snapshot.
ENDING = threading.Event()

# How long a terminated worker gets to leave before it is killed.
TERMINATION_SECONDS = 5.0


@contextlib.contextmanager
def live_worker(
    command: Sequence[str], stderr: IO[bytes]
) -> Generator[subprocess.Popen[bytes]]:
    """The worker started over `command` and counted among the live ones while the block runs: stdin and stdout pipes of bytes, stderr the file given, unbuffered, run from ROOT, and leading a session of its own.

    The pipes carry bytes: a line's framing is read before its decoding, since a worker killed
    inside a character leaves a line no strict decoder takes; stdout is unbuffered, so Lines alone
    holds what was read. The worker runs from ROOT, since bun loads bunfig.toml from its working
    directory: the pinned tree's file, never the caller's; every path a request names is absolute.
    Its own session keeps a terminal's interrupt off it, so the command drains or ends the worker
    itself. On the way out the pipes close and the worker is waited for. An exception leaving the
    block, a stop or the reader's leaving among them, ends a worker still running first, since
    nothing reads it past the block and one held in a read of its own would hold the wait. One
    that left is dropped from the live ones; one a stop left running stays listed for
    ended_at_once. A worker starting while the live ones are being ended is ended at its start,
    under the one lock the registration and the ending's snapshot share, so none slips between
    them; its reader meets its death as any worker's.
    """

    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=stderr,
        bufsize=0,
        start_new_session=True,
    )
    with LIVE_LOCK:
        LIVE.add(process)
        late = ENDING.is_set()
    if late:
        ended_worker(process)
    try:
        with process:
            try:
                yield process
            except BaseException:
                if process.poll() is None:
                    ended_worker(process)
                raise
    finally:
        if process.poll() is not None:
            with LIVE_LOCK:
                LIVE.discard(process)


def ended_worker(process: subprocess.Popen[bytes]) -> None:
    """Terminate the worker and wait for it, killing one that stays past TERMINATION_SECONDS; one that left already is only reaped."""

    process.terminate()
    try:
        process.wait(timeout=TERMINATION_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def ended_at_once() -> None:
    """Terminate every live worker, wait for it, killing one that stays past TERMINATION_SECONDS, and drop it from the live ones, every worker starting from here on ended at its start: the stop convention's end at once, for good.

    The run leaves without its calls in flight, and a worker in its own session would otherwise
    run on. A worker that left on its own between its block's exit and this call is dropped the
    same way, its terminate a no-op; a second call finds nothing. The command calls this once,
    on its way out; a caller that goes on after the end, the flight's wait for its walk, takes
    the ending block instead.
    """

    with LIVE_LOCK:
        ENDING.set()
        live = list(LIVE)
    for process in live:
        ended_worker(process)
    with LIVE_LOCK:
        LIVE.difference_update(live)


@contextlib.contextmanager
def ending() -> Generator[None]:
    """The end at once for the block's length: the live workers ended as the block opens, a worker starting inside it ended at its start, and one starting after it running as before.

    The flight holds it while it waits for its walk thread, which may be starting a worker as
    the stop lands; a process that goes on past the block, a test's, starts workers again.
    """

    ended_at_once()
    try:
        yield
    finally:
        with LIVE_LOCK:
            ENDING.clear()


def launch_args(args: Sequence[str | Path]) -> list[str]:
    """A worker's command line after its script: every Path made absolute against this process's working directory, no link followed, every str as given.

    The worker runs from ROOT, so a relative path reaching it as given would be read against the
    package's root and not the caller's directory; a caller hands a path as a Path, and this one
    place makes it absolute.
    """

    return [str(arg.absolute()) if isinstance(arg, Path) else arg for arg in args]


def run_worker[Record: BaseModel](
    script: Path,
    args: Sequence[str | Path],
    requests: Iterable[BaseModel],
    record: type[Record],
    window: int = 1,
) -> Generator[Record]:
    """Run `bun --no-env-file <script> <args>` from ROOT and read back one record per request.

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
    waits on stdout. bun runs without its automatic .env load, so a worker's key comes from the
    environment this process hands it and never from a file in the working directory.

    Args:
        script: the worker's .mts file, the two of this repository under SCRIPTS, sessions and render.
        args: the command line after the script, a path among it as a Path, which launch_args makes absolute.
        requests: the request lines, each a model of the worker's request contract, or none for a worker that reads its input from `args`; an iterator may yield again after a StopIteration.
        record: the worker's record contract, which every stdout line is parsed by.
        window: how many requests may be unanswered at once, the worker's own --window.

    Yields:
        One record per stdout line, in the worker's order.

    Raises:
        WorkerError: the worker exited non-zero, or ended its stdout before or inside an answer, with every record yielded before it standing.
        WorkerShapeError: a stdout line is no JSON or outside the record contract, or the failure line is outside FailureLine, said by the script, the line and the first problem's place and kind.
        UnicodeDecodeError: a stdout line framed whole is not UTF-8.
        ValueError: `window` is below one.
    """

    if window < 1:
        raise ValueError(f"a window is one request or more, not {window}")

    command = ["bun", NO_ENV_FILE, str(script), *launch_args(args)]
    with tempfile.TemporaryFile() as stderr, live_worker(command, stderr) as process:
        # stdin takes what the pipe has room for at each turn, so a large request is written between reads of stdout.
        stdin, stdout = pipes_of(process)
        os.set_blocking(stdin.fileno(), False)
        lines = Lines(stdout)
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
                if not written(stdin, request, lines):
                    # The worker left: what it wrote before stands, read back before its exit is reported.
                    broken = True
                    with contextlib.suppress(BrokenPipeError):
                        stdin.close()

                continue

            if not outstanding:
                break

            line = lines.readline()
            if not line.endswith(b"\n"):
                code = ended(process, stdin, stdout)
                silence = f"request {answered + 1} left unanswered"
                raise WorkerError(script, code, text_of(stderr), silence)

            answered += 1
            yield parsed(line, record, script, answered)

        with contextlib.suppress(BrokenPipeError):
            stdin.close()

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

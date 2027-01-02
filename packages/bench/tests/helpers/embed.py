"""A stand-in for the embed call in the Python tests: no network, one record per request with one vector per text, each read off its text.

The stand-in takes the posting as the call does and reads nothing through its endpoint. A vector
is four floats of unit norm from the text's sha256, so one text always gets one vector and the
same text the same one; two unmarked texts can land anywhere, near each other included, so a
test that reads pairs says what it wants:
  [same]        the vector is (1, 0, 0, 0), so two texts carrying it are duplicates
  [near]        the vector is (0.8, 0.6, 0, 0), a cosine of 0.8 with [same]
  [wide]        the vector has five floats, not four
  [vec <name>]  a unit vector of 32 signed floats from the name's sha256, so texts naming one
                vector are one point and texts naming different ones stand apart, which the
                drafting pipeline's de-dupe reads; its tests name every candidate's vector this way
A request is answered, failed or held whole, as the route answers it, so a marker on any one of
its texts decides for the request:
  [fail] [embed fail]     the request fails every attempt: a failed record on a 503, attempts
                the posting's retries + 1; the second spelling the classify stand-in, which
                reads the same text ahead of this one, does not answer
  [embed status <n>]      a failed record on the status, attempts 1
  [hold]        the route holds the request: a held record with its reset instant
  [no usage]    the vectors as built with no usage reported: input_tokens None
  [extra vector]          one vector more than the texts, the first's again, a record outside
                what the fill takes
  [delay <ms>] [slow]     the answer takes <ms> milliseconds, or a short random time
  [mark <n>] [after <n>]  the arrival marked under $STAND_IN_COUNTS/<n>, an answer waiting for
                it, so a test holds a request in flight and releases it
  [signal <name>]         the stop signal named sent to this process from a callback of the
                loop, before the wait, so the fill's handler raises on the loop's own stack
thread_left() beside it is the stand-in with a non-daemon thread left blocked for good, for
the pin of a stop's exit waiting on no thread; child_left() the stand-in with a child process
left running, for the pin of a stop's exit leaving no child; asleep() a call that marks its
arrival and sleeps past every bound, for the pin of the stop tests' dump of a child still
running at its bound.
input_tokens is the texts' word count together, attempts 1 unless a text says otherwise;
$STAND_IN_REQUESTED_MODEL stands on every record's requested_model in place of the model asked;
one line per request received and per record answered goes to $STAND_IN_COUNTS/traffic.jsonl.
"""

import asyncio
import math
import os
import re
import signal
import subprocess
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from functools import partial
from hashlib import sha256

from helpers.classify import (
    MARK_MARKER,
    after_arrival,
    delayed,
    marks_folder,
    now,
    traffic,
)

from thirdviewbench.contracts.classify import Failure, Hold
from thirdviewbench.contracts.embed import Embedding, EmbedRequest
from thirdviewbench.data.audit.call.chat import Posting, in_windows

WIDTH = 4
NAMED_WIDTH = 32
SAME = [1.0, 0.0, 0.0, 0.0]
NEAR = [0.8, 0.6, 0.0, 0.0]
WIDE = [0.0, 0.0, 0.0, 0.0, 1.0]
HOLD_SECONDS = 2000
VECTOR_MARKER = re.compile(r"\[vec (?P<name>[^\]]+)\]")
STATUS_MARKER = re.compile(r"\[embed status (?P<status>\d{3})\]")
SIGNAL_MARKER = re.compile(r"\[signal (?P<name>SIG[A-Z]+)\]")
STATUS_WORDS = "the route answered with an HTTP status"

# The children child_left() started, held so nothing of this process ends or reaps them before its exit.
LEFT: list[subprocess.Popen[bytes]] = []


def unit(raw: Sequence[float]) -> list[float]:
    """The vector scaled to length one."""

    norm = math.hypot(*raw)

    return [value / norm for value in raw]


def named_vector(name: str) -> list[float]:
    """The named vector: 32 bytes of the name's sha256, centred on zero, scaled to length one."""

    digest = sha256(f"vec:{name}".encode()).digest()

    return unit([byte - 127.5 for byte in digest[:NAMED_WIDTH]])


def vector_of(text: str) -> list[float]:
    """Four unit-norm floats from the text's hash, or the vector a marker names."""

    if "[same]" in text:
        return SAME

    if "[near]" in text:
        return NEAR

    if "[wide]" in text:
        return WIDE

    named = VECTOR_MARKER.search(text)
    if named is not None:
        return named_vector(named.group("name"))

    digest = sha256(text.encode("utf-8")).digest()

    return unit([digest[index] / 255 + 0.01 for index in range(WIDTH)])


def word_count(texts: Sequence[str]) -> int:
    """The words of every text together, as the route counts a request's prompt tokens over its whole input."""

    return sum(len(text.split()) for text in texts)


def status_failure(status: int) -> Failure:
    """A failure on the status, as the call records one."""

    return Failure(kind="status", status=status, retry_after=None, message=STATUS_WORDS)


def unanswered_record(
    request: EmbedRequest,
    model: str,
    attempts: int,
    failure: Failure | None,
    hold: Hold | None,
) -> Embedding:
    """A failed or held record, as the call writes one."""

    return Embedding(
        id=request.id,
        requested_model=model,
        vectors=[],
        input_tokens=None,
        attempts=attempts,
        failure=failure,
        hold=hold,
    )


def record_of(request: EmbedRequest, text: str, posting: Posting) -> Embedding:
    """The record for one request by the markers in its texts, joined as `text`."""

    model = os.environ.get("STAND_IN_REQUESTED_MODEL", request.model or posting.model)
    if "[fail]" in text or "[embed fail]" in text:
        attempts = posting.retry.retries + 1
        return unanswered_record(request, model, attempts, status_failure(503), None)

    status = STATUS_MARKER.search(text)
    if status is not None:
        failure = status_failure(int(status.group("status")))
        return unanswered_record(request, model, 1, failure, None)

    if "[hold]" in text:
        hold = Hold(reset_at=now() + HOLD_SECONDS)
        return unanswered_record(request, model, 1, None, hold)

    vectors = [vector_of(item) for item in request.texts]
    if "[extra vector]" in text:
        vectors.append(vectors[0])

    return Embedding(
        id=request.id,
        requested_model=model,
        vectors=vectors,
        input_tokens=None if "[no usage]" in text else word_count(request.texts),
        attempts=1,
        failure=None,
        hold=None,
    )


async def answered(request: EmbedRequest, _line: int, posting: Posting) -> Embedding:
    """The record for one request, after the mark, the wait and the delay its texts ask for, its receipt and its answer on the traffic lines."""

    traffic("received", worker="embed")
    text = "\n".join(request.texts)
    mark = MARK_MARKER.search(text)
    if mark is not None:
        (marks_folder() / mark.group("name")).write_text("", encoding="utf-8")
    signalled = SIGNAL_MARKER.search(text)
    if signalled is not None:
        loop = asyncio.get_running_loop()
        loop.call_soon(os.kill, os.getpid(), signal.Signals[signalled.group("name")])
    await after_arrival(text)
    await delayed(text)
    record = record_of(request, text, posting)
    traffic("answered", record.attempts, record.hold is not None, worker="embed")

    return record


def stand_in(
    posting: Posting, requests: Iterable[EmbedRequest], window: int
) -> Iterator[Embedding | None]:
    """The embed stand-in: every request answered by its markers, up to `window` at once."""

    yield from in_windows(requests, partial(answered, posting=posting), window)


def thread_left(
    posting: Posting, requests: Iterable[EmbedRequest], window: int
) -> Iterator[Embedding | None]:
    """The stand-in with a thread the call leaves behind for good, so a stop's exit is pinned to wait on no thread.

    A non-daemon thread blocked on an event nothing sets, started before the first request: the
    shape a client's transport or a library's pool leaves behind.
    """

    threading.Thread(target=threading.Event().wait, name="left-behind").start()

    yield from stand_in(posting, requests, window)


def child_left(
    posting: Posting, requests: Iterable[EmbedRequest], window: int
) -> Iterator[Embedding | None]:
    """The stand-in with a child process the call leaves behind, so a stop's exit is pinned to leave no child.

    A sleep started before the first request, ended and waited for by nothing of the call's,
    its handle kept on LEFT so no reap of this process's own reaches it, its streams the null
    device so it holds no pipe of the command's: the shape of a helper process a held call
    started.
    """

    LEFT.append(
        subprocess.Popen(
            ["sleep", str(HOLD_SECONDS)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    )

    yield from stand_in(posting, requests, window)


def asleep(
    _posting: Posting, _requests: Iterable[EmbedRequest], _window: int
) -> Iterator[Embedding | None]:
    """A stand-in for an embed call whose process must be found where it stands: the arrival marked under $STAND_IN_COUNTS/arrived, then a sleep past every bound of the stop tests, on the main thread, answering nothing."""

    (marks_folder() / "arrived").write_text("", encoding="utf-8")
    time.sleep(HOLD_SECONDS)

    yield from ()


def forbidden(
    posting: Posting, _requests: Iterable[EmbedRequest], window: int
) -> Iterator[Embedding | None]:
    """A stand-in for an embed call a run must not make: the first run fails the test, so a test sees the call that should not have happened."""

    raise AssertionError(
        f"an embed call was made where none may be: {posting.model} under a window of {window}"
    )

"""A stand-in for the classify call in the Python tests: no network, the answers read off the state's texts, joined, but the ai_after span and the context lines, shown and not judged.

The stand-in takes the posting as the call does and reads nothing through its endpoint. Markers:
  [<name>]             that yes-or-no question answers 0.9, every other one 0.1, each question by its
                       readable name: the production set's wiring, or the JSON table at $STAND_IN_NAMES
  [<name>=<class>]     that choice question chooses the class at 0.9, 0.1 to the rest, else its last
                       class, and a class not offered is a failed record of kind outside_schema, as the
                       call writes one
  [refuse]             every question is refused
  [retried]            attempts 2, answered on the second try; under zero retries, one attempt per
                       send, the first request carrying this text is a 429 and the next is answered,
                       read before a hold marker so a 429 then a hold is sayable, the bare marker
                       counting as x1 there; [retried x<k>] for the first k alone
  [<status>]           a 4xx or 5xx, never a block number: a failed record of kind status, after every
                       attempt for a retried one (429, 408, 5xx), attempts --retries + 1, at once for
                       any other, attempts 1. [<status> x<k>] for the first k requests that carry this
                       text, the count under $STAND_IN_COUNTS per marker and text; [retry-after <s>]
                       beside a status: the failure carries the route's Retry-After of <s> seconds;
                       [<status> blocks] for the find call's block request alone, the one asking b0
  [hold <s> x<k>]      the first k requests carrying this text are held: a held record whose reset is
                       <s> s past the clock, then answered
  [slow] [delay <ms>]  the answer takes a short random time, or <ms> milliseconds
  [mark <n>] [after <n>]  the arrival marked under $STAND_IN_COUNTS/<n>, an answer waiting for it
A hold marker is read before a status marker. Up to the window's requests run at once. Under
$STAND_IN_COUNTS: each request as read to requests.jsonl, the peak in flight to peak, one figure
per run, and one line per request received and per record answered to traffic.jsonl, as the bun
stand-ins write theirs, so a test counts what the stand-ins saw against what the run recorded.
The clock is the wall clock, or STAND_IN_NOW in seconds.
"""

import asyncio
import json
import os
import random
import re
import time
from collections.abc import Iterable, Iterator
from functools import partial
from hashlib import sha256
from pathlib import Path

from thirdviewbench.contracts.classify import (
    ChoiceQuestion,
    Classification,
    ClassifyPrompts,
    ClassifyRequest,
    Failure,
    Hold,
    PredicateQuestion,
)
from thirdviewbench.data.audit.call.chat import Posting, in_windows

YES = 0.9
NO = 0.1
IMAGE_TOKENS = 1000
STATUS_MARKER = re.compile(
    r"\[(?P<status>[45]\d\d)(?P<blocks> blocks)?(?: x(?P<count>\d+))?\]"
)
HOLD_MARKER = re.compile(r"\[hold (?P<seconds>\d+) x(?P<count>\d+)\]")
RETRIED_MARKER = re.compile(r"\[retried(?: x(?P<count>\d+))?\]")
RETRY_AFTER_MARKER = re.compile(r"\[retry-after (?P<seconds>\d+(?:\.\d+)?)\]")
DELAY_MARKER = re.compile(r"\[delay (?P<ms>\d+)\]")
MARK_MARKER = re.compile(r"\[mark (?P<name>[a-z-]+)\]")
AFTER_MARKER = re.compile(r"\[after (?P<name>[a-z-]+)\]")
SLOW_MS = 20
ARRIVAL_POLL = 0.01
ARRIVAL_BOUND = 60.0
RETRIED_STATUSES = frozenset({408, 429})

# How the find window marks a reader turn shown for the setting alone, which no marker is read from.
CONTEXT = "[context, not judged]"

# The readable names the markers use, by the names on the wire: the production set's wiring.
PRODUCTION_NAMES = {
    "q1": "object",
    "q2": "too_long",
    "q3": "said_twice",
    "q4": "wrong_device",
    "q5": "too_dense",
    "q6": "in_pieces",
    "q7": "point_last",
    "q8": "hard_words",
    "q9": "unmarked_guess",
    "q10": "many_questions",
    "q11": "restated_rule",
    "q12": "fixed_after",
    "q13": "fix_ai",
}
BLOCK_WIRE = re.compile(r"b(?P<number>\d+)")

# The words a class not offered fails with: the call's own, which name the question and not the class.
OUTSIDE_SCHEMA = "the reply is outside its schema"


def counts_folder() -> Path | None:
    """The folder the stand-in keeps its counts under, None when the test set none."""

    folder = os.environ.get("STAND_IN_COUNTS")

    return None if folder is None else Path(folder)


def among_the_first(marker: str, text: str, limit: int) -> bool:
    """Whether this request is among the first `limit` to carry `marker` in `text`, counted across the runs of one test in a file of its own under $STAND_IN_COUNTS."""

    folder = counts_folder()
    if folder is None:
        raise RuntimeError(
            "a x<k> marker needs STAND_IN_COUNTS, a folder for the counts"
        )

    key = sha256(f"{marker}\n{text}".encode()).hexdigest()[:16]
    file = folder / key
    seen = int(file.read_text(encoding="utf-8")) if file.exists() else 0
    if seen >= limit:
        return False

    file.write_text(str(seen + 1), encoding="utf-8")
    return True


def firing(marker: re.Pattern[str], text: str) -> re.Match[str] | None:
    """The marker's match when it fires for this request, else None: a bare marker fires every time, one with a count only for the first k requests carrying it."""

    match = marker.search(text)
    if match is None:
        return None

    count = match.groupdict().get("count")
    if count is None or among_the_first(match.group(0), text, int(count)):
        return match

    return None


def retried_fires(text: str, retries: int) -> bool:
    """Whether the retried marker fires for this request: as firing() reads it, except that under zero retries a bare marker counts as x1, firing for the first request carrying the text alone.

    The 429 it answers there makes the stage send the request again, so a bare marker firing
    every time would answer 429 to every re-send and never reach a hold marker behind it.
    """

    match = RETRIED_MARKER.search(text)
    if match is None:
        return False

    count = match.group("count")
    if count is None and retries == 0:
        return among_the_first(match.group(0), text, 1)

    return count is None or among_the_first(match.group(0), text, int(count))


def readable_names() -> dict[str, str]:
    """The readable names by wire name: the JSON table at $STAND_IN_NAMES, else the production set's."""

    names = os.environ.get("STAND_IN_NAMES")
    if names is None:
        return PRODUCTION_NAMES

    table: dict[str, str] = json.loads(Path(names).read_text(encoding="utf-8"))
    return table


def marked_text(state: dict[str, str]) -> str:
    """The state's texts the markers are read off: every value but the ai_after span, and every line but the context lines."""

    return "\n".join(
        line
        for name, value in state.items()
        if name != "ai_after"
        for line in value.split("\n")
        if not line.startswith(CONTEXT)
    )


def marker_name(question: ChoiceQuestion | PredicateQuestion) -> str:
    """The name a question's marker uses: the readable name of a find question, target_<n> or target_span for a block question, the wire name itself otherwise."""

    readable = readable_names().get(question.name)
    if readable is not None:
        return readable

    block = BLOCK_WIRE.fullmatch(question.name)
    if block is None:
        return question.name

    number = block.group("number")
    return "target_span" if number == "0" else f"target_{number}"


def asked_class(name: str, text: str) -> str | None:
    """The class a choice question's marker names in `text`, None without one."""

    match = re.search(rf"\[{re.escape(name)}=(?P<cls>[^\]]+)\]", text)

    return None if match is None else match.group("cls")


def unoffered_class(request: ClassifyRequest, text: str) -> str | None:
    """The words for the first choice question whose marker names a class not offered, None when every class asked is offered."""

    for question in request.questions:
        if not isinstance(question, ChoiceQuestion):
            continue

        asked = asked_class(marker_name(question), text)
        if asked is not None and all(
            choice.value != asked for choice in question.choices
        ):
            return OUTSIDE_SCHEMA

    return None


def answer_of(
    question: ChoiceQuestion | PredicateQuestion, text: str
) -> dict[str, object]:
    """One answer by the markers in `text`: a refusal, the probability of yes, or the class asked with its probabilities."""

    if "[refuse]" in text:
        return {"type": "refusal"}

    name = marker_name(question)
    if isinstance(question, PredicateQuestion):
        probability = YES if f"[{name}]" in text else NO
        return {"type": "predicate", "probability": probability, "confidence": None}

    classes = [choice.value for choice in question.choices]
    choice = asked_class(name, text) or classes[-1]
    probabilities = {cls: YES if cls == choice else NO for cls in classes}
    return {
        "type": "choice",
        "choice": choice,
        "probabilities": probabilities,
        "confidence": None,
    }


def attempts_of(fired: bool, retries: int) -> int:
    """The calls the state says this request took: 2 under a retried marker that fired when the retries allow one, else 1."""

    return 2 if fired and retries > 0 else 1


def traffic(
    event: str, attempts: int = 0, held: bool = False, worker: str = "classify"
) -> None:
    """One line of a stand-in's traffic under $STAND_IN_COUNTS/traffic.jsonl, nothing when the folder is unset: a request received, or a record answered with its attempts and whether it is held, under the stand-in's name."""

    folder = counts_folder()
    if folder is None:
        return

    line = {"worker": worker, "event": event, "attempts": attempts, "held": held}
    with (folder / "traffic.jsonl").open("a", encoding="utf-8") as lines:
        lines.write(json.dumps(line) + "\n")


def hold_of(text: str) -> int | None:
    """The seconds the state asks the route to hold this request for, or None."""

    match = firing(HOLD_MARKER, text)

    return None if match is None else int(match.group("seconds"))


def status_of(text: str, request: ClassifyRequest) -> int | None:
    """The status the state asks the route to answer with for this request, or None: a marker for the block request alone leaves any other request answered."""

    match = firing(STATUS_MARKER, text)
    if match is None:
        return None

    asks_blocks = any(question.name == "b0" for question in request.questions)
    if match.group("blocks") is not None and not asks_blocks:
        return None

    return int(match.group("status"))


def retried(status: int) -> bool:
    """Whether the call's policy retries `status`."""

    return status >= 500 or status in RETRIED_STATUSES


def now() -> float:
    """The stand-in's clock in seconds since the epoch: STAND_IN_NOW when the test set it, so a reset instant is pinned, else the wall clock."""

    fixed = os.environ.get("STAND_IN_NOW")

    return time.time() if fixed is None else float(fixed)


def unanswered_record(
    attempts: int, model: str, failure: Failure | None, hold: Hold | None
) -> Classification:
    """The record of a request that answered nothing: the failure or the hold, with no model, tokens or answers."""

    return Classification(
        requested_model=model,
        model=None,
        backend="chat",
        calibrated=False,
        input_tokens=None,
        output_tokens=None,
        attempts=attempts,
        failure=failure,
        hold=hold,
        answers={},
    )


def status_failure(status: int, text: str) -> Failure:
    """The failure of a status the route answered with, in the call's words, the status figure in its field, and the Retry-After the text's marker asks for in seconds, None without one."""

    asked = RETRY_AFTER_MARKER.search(text)

    return Failure(
        kind="status",
        status=status,
        retry_after=None if asked is None else float(asked.group("seconds")),
        message="the route answered with an HTTP status",
    )


def record_of(
    request: ClassifyRequest, text: str, attempts: int, model: str
) -> Classification:
    """The answered record by the markers in `text`: the stand-in's model, a token count by the text and the images, and one answer per question."""

    return Classification.model_validate(
        {
            "requested_model": model,
            "model": f"{model}-stand-in",
            "backend": "chat",
            "calibrated": False,
            "input_tokens": len(text) + IMAGE_TOKENS * len(request.images),
            "output_tokens": len(request.questions),
            "attempts": attempts,
            "failure": None,
            "hold": None,
            "answers": {
                question.name: answer_of(question, text)
                for question in request.questions
            },
        }
    )


def record_for(
    request: ClassifyRequest,
    text: str,
    held: int | None,
    retried_once: bool,
    fired: bool,
    posting: Posting,
) -> Classification:
    """The record the markers in `text` ask for: `held` the seconds of its hold when one fired, `retried_once` the 429 of a retried marker under zero retries, `fired` whether that marker fired at all."""

    model = posting.model
    retries = posting.retry.retries
    status = None
    if retried_once:
        status = 429
    elif held is None:
        status = status_of(text, request)
    attempts = attempts_of(fired, retries)
    if held is not None:
        hold = Hold(reset_at=now() + held)
        return unanswered_record(attempts, model, None, hold)

    if status is not None:
        spent = retries + 1 if retried(status) else 1
        return unanswered_record(spent, model, status_failure(status, text), None)

    unoffered = unoffered_class(request, text)
    if unoffered is not None:
        failure = Failure(
            kind="outside_schema", status=None, retry_after=None, message=unoffered
        )
        return unanswered_record(attempts, model, failure, None)

    return record_of(request, text, attempts, model)


def marks_folder() -> Path:
    """The marks' folder, which a mark or after marker needs."""

    folder = counts_folder()
    if folder is None:
        raise RuntimeError(
            "a mark or after marker needs STAND_IN_COUNTS, a folder for the marks"
        )

    return folder


async def arrived(name: str) -> None:
    """Wait for the mark `name` under the marks folder, up to the bound."""

    file = marks_folder() / name
    deadline = time.monotonic() + ARRIVAL_BOUND
    while not file.exists() and time.monotonic() < deadline:
        await asyncio.sleep(ARRIVAL_POLL)


async def after_arrival(text: str) -> None:
    """Wait for the arrival the state names, when it names one, up to the bound."""

    after = AFTER_MARKER.search(text)
    if after is not None:
        await arrived(after.group("name"))


async def delayed(text: str) -> None:
    """The wait the state asks for before the answer: a fixed delay, or a short random one."""

    delay = DELAY_MARKER.search(text)
    if delay is not None:
        await asyncio.sleep(int(delay.group("ms")) / 1000)
    elif "[slow]" in text:
        await asyncio.sleep(random.randint(1, SLOW_MS) / 1000)


class Flight:
    """The requests in flight at once in one run, and the most at once."""

    def __init__(self) -> None:
        self.in_flight = 0
        self.peak = 0

    async def answered(
        self, request: ClassifyRequest, _line: int, posting: Posting
    ) -> Classification:
        """The record for one request, after the wait the state asks for."""

        traffic("received")
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            folder = counts_folder()
            if folder is not None:
                with (folder / "requests.jsonl").open("a", encoding="utf-8") as ledger:
                    ledger.write(request.model_dump_json() + "\n")

            text = marked_text(request.state)
            mark = MARK_MARKER.search(text)
            if mark is not None:
                (marks_folder() / mark.group("name")).write_text("", encoding="utf-8")

            # Read once per request, in this order: a counted marker fires for the record written, not for each builder tried.
            # Under zero retries a firing retried marker is the 429 before everything else, the next request the answer.
            fired = retried_fires(text, posting.retry.retries)
            retried_once = fired and posting.retry.retries == 0
            held = None if retried_once else hold_of(text)
            await after_arrival(text)
            await delayed(text)
            record = record_for(request, text, held, retried_once, fired, posting)
            traffic("answered", record.attempts, record.hold is not None)
            return record
        finally:
            self.in_flight -= 1


def stand_in(
    posting: Posting,
    _texts: ClassifyPrompts,
    requests: Iterable[ClassifyRequest],
    window: int,
) -> Iterator[Classification]:
    """The classify stand-in: every request answered by its markers, up to `window` at once, the peak in flight written under $STAND_IN_COUNTS when the run ends."""

    flight = Flight()
    yield from in_windows(requests, partial(flight.answered, posting=posting), window)

    folder = counts_folder()
    if folder is not None:
        with (folder / "peak").open("a", encoding="utf-8") as peaks:
            peaks.write(f"{flight.peak}\n")


def forbidden(
    posting: Posting,
    _texts: ClassifyPrompts,
    _requests: Iterable[ClassifyRequest],
    window: int,
) -> Iterator[Classification]:
    """A stand-in for a classify call a run must not make: the first run fails the test, so a test sees the call that should not have happened."""

    raise AssertionError(
        f"a classify call was made where none may be: {posting.model} under a window of {window}"
    )

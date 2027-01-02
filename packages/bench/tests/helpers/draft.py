"""A stand-in for the draft call in the Python tests: no network, the replies scripted or built from the request.

The stand-in takes the posting as the call does and reads nothing through its endpoint. Every
reply's text goes through the call's own reading, so a text that is not JSON or is outside the
request's schema is the shape failure the call records, with the text's byte count and opening.
$STAND_IN_DRAFTS names a JSON file keyed by request id, each value one of:
  {"json": <value>}        the reply, as JSON text and parsed
  {"text": "<text>"}       the reply's text as the model wrote it: JSON under the schema answers,
                           an empty, non-JSON or off-schema text is the shape failure
  {"status": <code>}       a failed record after --retries + 1 attempts, kind status; "times"
                           beside it answers the status the first k asks alone, counted under
                           $STAND_IN_COUNTS, and builds the reply after; "retry_after" beside
                           it is the seconds the failure carries as the route's ask
  {"hold": <seconds>}      a held record whose reset is <seconds> past the clock, the first
                           time the id is asked, counted under $STAND_IN_COUNTS; answered as
                           built after; "attempts" beside it is the calls the hold came after,
                           one unless said
  {"usage": false}         the reply as built, with no usage reported: both token counts null;
                           "input" or "output" reports that count alone, the other null
  {"outside": true}        the call refuses the request, the route having answered outside its
                           shape, as RefusedRequestError says it
A request without an entry gets a reply built from its schema: `candidates` queries and the
full-detail one for a queries schema, `candidates` facts for a facts schema, each text naming the
model, the request id and its place, every text carrying the markers a scorer's reply answers
yes to and the vector marker the embed stand-in reads, named by the id and the place, so built
candidates stand apart; for a scores schema, one entry per candidate id the ask lists, read off the
candidate's text: [<name>] answers that question 0.9 and every other one 0.1, [refuse] puts null
under every question, the scorer declining that candidate alone. Under $STAND_IN_COUNTS every request's id and the texts of its messages go
to drafts.jsonl, so a test reads what the pipeline asked. input_tokens is the messages' characters,
output_tokens the reply's. The clock is the wall clock, or STAND_IN_NOW in seconds since the epoch.
"""

import json
import os
import re
from collections.abc import Iterable, Iterator
from functools import partial
from pathlib import Path

from helpers.classify import arrived, counts_folder, marks_folder, now, traffic

from thirdviewbench.contracts.classify import Hold
from thirdviewbench.contracts.draft import Draft, DraftFailure, DraftRequest
from thirdviewbench.data.audit.call.chat import (
    Posting,
    Reply,
    UnusableReplyError,
    in_windows,
)
from thirdviewbench.data.build.draft.draft import (
    OUTSIDE_SHAPE,
    RefusedRequestError,
    answered_record,
    read,
)

QUERY_MARKERS = "[grounded] [specific] [no_leakage]"
FACT_MARKERS = "[true_in_log] [necessary] [specific]"
NOT_A_NAME = re.compile(r"[^a-z0-9]", re.IGNORECASE)
YES = 0.9
NO = 0.1

# Where the scorer's ask lists its candidates and where the list ends, as the shipped scorer file lays them out: the candidate lines sit between the kind's heading line and the reply line.
NUMBERED_TO = "\n\nReply with JSON alone: "


def suffix() -> str:
    """The text appended to every built candidate, a marker the scoring and embedding stand-ins then read on each one: $STAND_IN_CANDIDATE_SUFFIX after a space, empty when unset."""

    named = os.environ.get("STAND_IN_CANDIDATE_SUFFIX")

    return "" if named is None else f" {named}"


def scripted() -> dict[str, dict[str, object]]:
    """The scripted replies by request id, none without $STAND_IN_DRAFTS."""

    file = os.environ.get("STAND_IN_DRAFTS")
    if file is None:
        return {}

    replies: dict[str, dict[str, object]] = json.loads(
        Path(file).read_text(encoding="utf-8")
    )
    return replies


def count_of(schema: dict[str, object], key: str) -> int:
    """The count a schema's list under `key` asks for, its minItems, one without."""

    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return 1

    listed = properties.get(key)
    if not isinstance(listed, dict):
        return 1

    count = listed.get("minItems", 1)
    assert isinstance(count, int)
    return count


def candidates_asked(request: DraftRequest) -> list[str]:
    """The candidate texts a scorer's ask lists, one per line under the kind's heading, the last paragraph before the reply words."""

    content = request.messages[-1].content
    listed = content.rsplit(NUMBERED_TO, 1)[0].rsplit("\n\n", 1)[1]

    return [line.split(": ", 1)[1] for line in listed.split("\n")[1:]]


def entry_of(text: str, names: list[str]) -> dict[str, float | None]:
    """One scorer's entry for a candidate by the markers in its text: null under every question name under [refuse], else the probability of yes per name."""

    if "[refuse]" in text:
        return dict.fromkeys(names)

    return {name: YES if f"[{name}]" in text else NO for name in names}


def built(request: DraftRequest, model: str) -> dict[str, object]:
    """The reply built from the request: queries and the full-detail one, or facts, each text distinct and marked, the suffix the test set on each; or the scores of the candidates asked, one entry each."""

    tail = suffix()
    schema = request.reply_schema or {}
    required = schema.get("required") or []
    if "1" in required:
        names = list(schema["properties"]["1"]["properties"])
        return {
            str(number): entry_of(text, names)
            for number, text in enumerate(candidates_asked(request), 1)
        }

    if "facts" in required:
        count = count_of(schema, "facts")
        return {
            "facts": [
                f"{model} fact {i} for {request.id} {FACT_MARKERS} [vec {request.id}:f{i}]{tail}"
                for i in range(1, count + 1)
            ]
        }

    count = count_of(schema, "queries")
    return {
        "queries": [
            f"{model} query {i} for {request.id} {QUERY_MARKERS} [vec {request.id}:q{i}]{tail}"
            for i in range(1, count + 1)
        ],
        "full_detail": f"{model} full detail for {request.id} {QUERY_MARKERS} [vec {request.id}:full]{tail}",
    }


def unanswered_record(
    request: DraftRequest,
    model: str,
    attempts: int,
    failure: DraftFailure | None,
    hold: Hold | None,
) -> Draft:
    """A failed or held record, as the call writes one."""

    return Draft(
        id=request.id,
        requested_model=model,
        reasoning=request.reasoning,
        model=None,
        text="",
        parsed=None,
        input_tokens=None,
        output_tokens=None,
        attempts=attempts,
        failure=failure,
        hold=hold,
    )


def asked_within(request_id: str, key: str, limit: object) -> bool:
    """Whether this ask of the id is among the first `limit` under `key`, counted in a file of its own under $STAND_IN_COUNTS; every ask when `limit` is None."""

    if limit is None:
        return True

    assert isinstance(limit, int)
    folder = counts_folder()
    if folder is None:
        raise RuntimeError(
            "a counted script needs STAND_IN_COUNTS, a folder for the counts"
        )

    file = folder / f"{key}-{NOT_A_NAME.sub('_', request_id)}"
    seen = int(file.read_text(encoding="utf-8")) if file.exists() else 0
    if seen >= limit:
        return False

    file.write_text(str(seen + 1), encoding="utf-8")
    return True


def holding(request_id: str) -> bool:
    """Whether the id is held this time: the first ask under $STAND_IN_COUNTS, never again."""

    return asked_within(request_id, "hold", 1)


def tokens_of(
    request: DraftRequest, text: str, script: dict[str, object]
) -> tuple[int | None, int | None]:
    """The token counts a built reply reports: the messages' characters in and the text's out, one side alone when the script names it, or none when it says the reply carries no usage."""

    usage = script.get("usage", True)
    input_count = sum(len(message.content) for message in request.messages)
    input_tokens = input_count if usage in (True, "input") else None
    output_tokens = len(text) if usage in (True, "output") else None

    return input_tokens, output_tokens


def record_of(request: DraftRequest, line: int, posting: Posting) -> Draft:
    """The record for one request: scripted when the file names its id, built otherwise, the reply's text read as the call reads one, so a reply outside its schema is the shape failure the call records, with the text's figures.

    Raises:
        RefusedRequestError: the script says the route answered outside its shape for this request, or the text is past the loader's bounds, which the call refuses the same way.
    """

    model = request.model or posting.model
    script = scripted().get(request.id, {})
    if script.get("outside"):
        raise RefusedRequestError(request, line, OUTSIDE_SHAPE)

    status = script.get("status")
    if status is not None and asked_within(request.id, "status", script.get("times")):
        assert isinstance(status, int)
        asked = script.get("retry_after")
        assert asked is None or isinstance(asked, int | float)
        spent = DraftFailure(
            kind="status",
            status=status,
            retry_after=asked,
            message="the route answered with an HTTP status",
            reply_bytes=None,
            opening=None,
        )
        return unanswered_record(request, model, posting.retry.retries + 1, spent, None)

    held = script.get("hold")
    if held is not None and holding(request.id):
        assert isinstance(held, int | float)
        attempts = script.get("attempts", 1)
        assert isinstance(attempts, int)
        hold = Hold(reset_at=now() + held)
        return unanswered_record(request, model, attempts, None, hold)

    if "text" in script:
        text = script["text"]
        assert isinstance(text, str)
    else:
        reply = script["json"] if "json" in script else built(request, model)
        text = json.dumps(reply, separators=(",", ":"))

    input_tokens, output_tokens = tokens_of(request, text, script)
    replied = Reply(f"{model}-stand-in", text, None, input_tokens, output_tokens)
    try:
        got = read(replied, request)
    except UnusableReplyError as unusable:
        raise RefusedRequestError(request, line, unusable.words) from None

    if isinstance(got, DraftFailure):
        return unanswered_record(request, model, 1, got, None)

    _, parsed = got
    return answered_record(request, model, replied, text, parsed, 1)


async def answered(request: DraftRequest, line: int, posting: Posting) -> Draft:
    """The record for the request at `line`, the request's id and texts kept under $STAND_IN_COUNTS when a test reads what was asked, and its receipt and its answer on the traffic lines."""

    traffic("received", worker="draft")
    folder = counts_folder()
    if folder is not None:
        asked = {
            "id": request.id,
            "messages": [message.content for message in request.messages],
        }
        with (folder / "drafts.jsonl").open("a", encoding="utf-8") as ledger:
            ledger.write(json.dumps(asked) + "\n")

    script = scripted().get(request.id, {})
    mark = script.get("mark")
    if mark is not None:
        assert isinstance(mark, str)
        (marks_folder() / mark).write_text("", encoding="utf-8")
    after = script.get("after")
    if after is not None:
        assert isinstance(after, str)
        await arrived(after)

    record = record_of(request, line, posting)
    traffic("answered", record.attempts, record.hold is not None, worker="draft")
    return record


def stand_in(
    posting: Posting, requests: Iterable[DraftRequest], window: int
) -> Iterator[Draft | None]:
    """The draft stand-in: every request answered as scripted or built, up to `window` at once."""

    yield from in_windows(requests, partial(answered, posting=posting), window)


def forbidden(
    posting: Posting, _requests: Iterable[DraftRequest], window: int
) -> Iterator[Draft | None]:
    """A stand-in for a draft call a run must not make: the first run fails the test, so a test sees the call that should not have happened."""

    raise AssertionError(
        f"a draft call was made where none may be: {posting.model} under a window of {window}"
    )

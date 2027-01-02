"""The audit's unit with the AI's work on both sides of the reader turn.

The window the find call sees, numbered through both spans with the tool, error and context
markers and every marker between the last text and the turn, a queued prompt as a unit of its
own, the record's answer union, block counts and after-span fingerprint through the stand-in
worker, a find request the route fails ending the turn there, a block request of any size sent
and a 400 the route answers it with ending the turn there, and the one rule for a recorded turn
met again: audited again when the log's window strictly extends the record's, kept against a
stale copy, its earlier record voided when the re-audit fails.
"""

import json
import shutil
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.audit import (
    EXPECTED_LINES,
    LOGS,
    ONE,
    READING,
    RETRY,
    SESSION_ONE,
    WORKERS,
    StillClock,
    a_turn,
    copies,
    copy_name,
    options,
    records_of,
    records_text,
    store_of,
    turn_uuid,
)
from helpers.code import CODE
from helpers.contracts import place_among

from thirdviewbench.contracts.audit import (
    AfterSpan,
    AnswerReason,
    AuditRecord,
    Call,
    CallReason,
    Chosen,
    FailedTurn,
    RouteFailure,
    SupersededTurn,
    Voided,
)
from thirdviewbench.contracts.classify import Failure
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.sessions import (
    ApiErrorSkipped,
    TextBlock,
    ToolCalls,
)
from thirdviewbench.contracts.survey.run import ToolCall
from thirdviewbench.data.audit.call.retry import Clock
from thirdviewbench.data.audit.records.cover import Store, covers
from thirdviewbench.data.audit.records.records import (
    after_span,
    read_lines,
    read_records,
    standing_records,
)
from thirdviewbench.data.audit.report import SetRun, report_of, run_beside
from thirdviewbench.data.audit.run import (
    Workers,
    audit,
    existing,
    plan,
    window_of,
)
from thirdviewbench.data.audit.walk.units import read_units
from thirdviewbench.data.audit.walk.walk import (
    Known,
    Session,
    Step,
    Unit,
    extends,
    fingerprint,
    units_of,
    walk,
)

SESSION = "55555555-5555-4555-8555-555555555555"
FIRST_BLOCK = "Here is the tree."
SECOND_BLOCK = "Two files sit under it."
FIX_BLOCK = "Trimmed to the files."
WHOLE_REPLY = f"{FIRST_BLOCK}\n\n{SECOND_BLOCK}"

# The markers of a pushback on the second block, fixed in the block after the turn, which the stand-in answers.
PUSHBACK = "[object=reply][too_long][target_2][fixed_after=yes][fix_ai=3]"

# The find call's answers the stand-in gives that turn, by the record's names: the chosen classes at 0.9, the leaves asked about at 0.9, every other at 0.1.
LEAF_NAMES = [
    "too_long",
    "said_twice",
    "wrong_device",
    "too_dense",
    "in_pieces",
    "point_last",
    "hard_words",
    "unmarked_guess",
    "many_questions",
]

# The find call's first request, which every turn answers: the object, the leaves, the rule and the fixed-after question.
FIRST_REQUEST = ["object", *LEAF_NAMES, "restated_rule", "fixed_after"]

# The find call's answers to a turn the stand-in reads as none: the object's last class and the fixed-after question's at 0.9, every leaf at 0.1.
NONE_ANSWERS = {
    "object": Chosen(
        choice="none", probabilities={"reply": 0.1, "artifact": 0.1, "none": 0.9}
    ),
    **dict.fromkeys(LEAF_NAMES, 0.1),
    "restated_rule": 0.1,
    "fixed_after": Chosen(
        choice="n-a",
        probabilities={"yes": 0.1, "partial": 0.1, "ack": 0.1, "no": 0.1, "n-a": 0.9},
    ),
}

# The window's marker for a reply the API failed on, and its context prefix.
API_ERROR = "[API error: a reply was skipped here]"
CONTEXT = "[context, not judged]"

# The first log's lines, and the log cut after its first reply: the pushback turn with nothing after it yet.
LINES = ONE.splitlines(keepends=True)
SHORT = b"".join(LINES[:3])
PUSHBACK_UUID = "0a0a0003-0000-4000-8000-000000000000"

# The short log with the pushback turn's block request failing, which its copies grow from.
SHORT_FAILING = SHORT.replace(
    b"[object=reply][too_long]", b"[object=reply][too_long][500 blocks]"
)


def text(written: str) -> TextBlock:
    """A text block of a span."""

    return TextBlock(kind="text", text=written)


def tools(*names: str) -> ToolCalls:
    """The tools called between two texts, each a call with no arguments: the window names a call alone, so none is needed here."""

    return ToolCalls(
        kind="tools", calls=[ToolCall(name=name, arguments=None) for name in names]
    )


def uuid_of(number: int) -> str:
    """The uuid of the session's record `number`."""

    return f"0e0e{number:04x}-0000-4000-8000-000000000000"


def user(
    number: int, minute: int, content: object, **more: object
) -> dict[str, object]:
    """A user record of the session."""

    return {
        "type": "user",
        "sessionId": SESSION,
        "uuid": uuid_of(number),
        "timestamp": f"2026-01-06T09:{minute:02d}:00.000Z",
        "message": {"role": "user", "content": content},
        **more,
    }


def assistant(
    number: int, message: str, content: list[dict[str, object]]
) -> dict[str, object]:
    """An assistant record of the session under the message id `message`, its timestamp counting the seconds from the hour."""

    return {
        "type": "assistant",
        "sessionId": SESSION,
        "uuid": uuid_of(number),
        "timestamp": f"2026-01-06T09:{number // 60:02d}:{number % 60:02d}.000Z",
        "message": {
            "id": message,
            "role": "assistant",
            "model": "example-model",
            "content": content,
        },
    }


def queued(number: int, minute: int, prompt: str) -> dict[str, object]:
    """A prompt the reader queued while the assistant worked, as the log carries it."""

    return {
        "type": "attachment",
        "sessionId": SESSION,
        "uuid": uuid_of(number),
        "timestamp": f"2026-01-06T09:{minute:02d}:00.000Z",
        "isSidechain": False,
        "attachment": {
            "type": "queued_command",
            "commandMode": "prompt",
            "prompt": prompt,
        },
    }


def written(tmp_path: Path, records: list[dict[str, object]]) -> Path:
    """The records as a log under tmp_path."""

    log = tmp_path / "logs" / "blocks.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )

    return log


def blocks_log(
    tmp_path: Path,
    turn: str = f"Too long. Just the files. {PUSHBACK}",
    second: str = SECOND_BLOCK,
) -> Path:
    """A log of one session: a reader turn, a reply of two blocks around a tool call, the second `second`, the reader turn `turn`, a fix of one block after a tool call, and the reader's thanks answered once more."""

    return written(
        tmp_path,
        [
            user(1, 0, "Show me the tree."),
            assistant(2, "msg_b1", [{"type": "text", "text": FIRST_BLOCK}]),
            assistant(
                3,
                "msg_b2",
                [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}],
            ),
            assistant(4, "msg_b3", [{"type": "text", "text": second}]),
            user(5, 1, turn),
            assistant(
                6,
                "msg_b4",
                [{"type": "tool_use", "id": "t2", "name": "Edit", "input": {}}],
            ),
            assistant(7, "msg_b5", [{"type": "text", "text": FIX_BLOCK}]),
            user(8, 2, "Thanks."),
            assistant(9, "msg_b6", [{"type": "text", "text": "Welcome."}]),
        ],
    )


def many_blocks(
    tmp_path: Path, before: int, after: int | None, turn: str = "Too long."
) -> Path:
    """A log of one session: a reader turn, `before` blocks of one text each, the reader's pushback `turn`, and when `after` is given that many blocks more and the reader's thanks."""

    records = [
        user(1, 0, "Show me the tree."),
        *(
            assistant(2 + i, f"msg_m{i}", [{"type": "text", "text": f"Block {i + 1}."}])
            for i in range(before)
        ),
        user(2 + before, 1, turn),
    ]
    if after is not None:
        records.extend(
            assistant(
                3 + before + i, f"msg_n{i}", [{"type": "text", "text": "Redone."}]
            )
            for i in range(after)
        )
        records.append(user(3 + before + after, 2, "Thanks."))

    return written(tmp_path, records)


def a_unit(after: list[TextBlock | ToolCalls | ApiErrorSkipped]) -> Unit:
    """A hand-built unit: two blocks before the turn around three tool calls and an API error, `after` the span after it, a reader turn on each side."""

    turn = a_turn(2, ["x"]).model_copy(update={"text": "Too long.", "ai_after": after})
    before = [
        text("A"),
        tools("Read", "Edit", "Bash"),
        text("B"),
        ApiErrorSkipped(kind="api_error"),
    ]

    return Unit(turn, before, "Earlier words.", "Later words.")


def two_copies(tmp_path: Path, first: bytes, second: bytes) -> Path:
    """A folder of two copies of the first log's session, walked in this order."""

    folder = tmp_path / "logs"
    folder.mkdir(parents=True)
    (folder / "a.jsonl").write_bytes(first)
    (folder / "b.jsonl").write_bytes(second)

    return folder


def first_turn(out: Path) -> AuditRecord:
    """The standing record of the first log's pushback turn."""

    (record,) = [r for r in read_records(out / "records.jsonl") if r.turn_index == 1]

    return record


def test_the_window_numbers_the_blocks_through_both_spans_and_marks_the_tools_the_error_and_the_context() -> (
    None
):
    """The find call reads the span before the turn numbered from 1, the turn, and the span after it numbered on, with the markers in their places.

    The tool calls are one line each, an API error a marker where it sat, and the reader turns
    around the spans context lines the call is told not to judge.

    A unit without a reader turn before its span or after its turn shows no context line, and a
    turn the AI never answered shows the span after it as none.
    """

    unit = a_unit([tools("Edit"), text("C")])
    bare = Unit(unit.turn.model_copy(update={"ai_after": []}), unit.before, None, None)

    assert window_of(unit) == {
        "earlier_reader_turn": f"{CONTEXT} Earlier words.",
        "ai_before": f"[1] A\n\n[3 tool calls: Read, Edit, Bash]\n\n[2] B\n\n{API_ERROR}",
        "reader_turn": "Too long.",
        "ai_after": "[tool: Edit]\n\n[3] C",
        "next_reader_turn": f"{CONTEXT} Later words.",
    }
    assert window_of(bare) == {
        "ai_before": window_of(unit)["ai_before"],
        "reader_turn": "Too long.",
        "ai_after": "[none]",
    }


def test_the_markers_between_the_last_text_and_the_turn_stay_in_the_window_right_before_it_and_the_reply_is_the_earlier_text() -> (
    None
):
    """A turn whose own span holds markers alone keeps them: the window shows the earlier text span, then each reader turn walked past as context with the AI's markers after it, so the markers stand right before the turn and none is lost.

    The unit's reply stays the earlier text span, under the reply_turns_back rule. The first
    log's third turn, after an API error alone, is the case through the real sessions worker;
    two marker-only turns walked past are the case by hand.
    """

    walked = walk(
        (LOGS / "one.jsonl",),
        WORKERS.sessions,
        READING,
        Known(),
        None,
        RETRY,
        Clock(),
        threading.Event(),
    )
    (session,) = [handed for handed in walked if isinstance(handed, Session)]
    unit = next(unit for unit in session.units if unit.turn.turn_index == 3)
    turns = [
        a_turn(0, []),
        a_turn(1, ["x"]),
        a_turn(2, []).model_copy(update={"ai_before": [tools("Edit")]}),
        a_turn(3, []).model_copy(
            update={"ai_before": [ApiErrorSkipped(kind="api_error")]}
        ),
    ]
    (by_hand,), kept = units_of(turns, {}, {}, {turn_uuid(3)})

    assert window_of(unit) == {
        "earlier_reader_turn": f"{CONTEXT} Too long. Halve it. [object=reply][too_long]",
        "ai_before": f"[1] a.txt, b.txt.\n\n{CONTEXT} Thanks.\n\n{API_ERROR}",
        "reader_turn": "Try again.",
        "ai_after": "[2] Done. [refuse]",
        "next_reader_turn": f"{CONTEXT} Ok.",
    }
    assert (unit.turns_back, unit.reply) == (1, "a.txt, b.txt.")
    assert by_hand.between == [
        Step("hi", [tools("Edit")]),
        Step("hi", [ApiErrorSkipped(kind="api_error")]),
    ]
    assert window_of(by_hand)["ai_before"] == (
        f"[1] x\n\n{CONTEXT} hi\n\n[tool: Edit]\n\n{CONTEXT} hi\n\n{API_ERROR}"
    )
    assert (by_hand.turns_back, by_hand.reply, by_hand.prompt, kept) == (
        2,
        "x",
        "hi",
        [],
    )


def test_the_record_holds_the_answer_union_and_the_block_counts_and_the_counts_the_classes(
    tmp_path: Path,
) -> None:
    """Through the stand-in, a pushback turn's record carries every answer under its readable name, its two requests merged, its block counts and the after-span hash.

    The object chosen, the leaves, the fixed-after class, a yes-or-no per block and the span, and
    the fix block, with positive from the object alone. The thanks turn carries the object as
    none, one request, and every first-request answer with no block answer.

    The counts carry the object classes and the fixed-after classes over every record, the
    thanks turn's n-a among them, and the calls count both find requests.
    """

    out = tmp_path / "out"
    log = blocks_log(tmp_path)

    counts = audit(options(out, paths=(log,), clock=StillClock()))

    pushback, thanks = records_of(out)
    expected = {
        "object": Chosen(
            choice="reply", probabilities={"reply": 0.9, "artifact": 0.1, "none": 0.1}
        ),
        **{name: 0.9 if name == "too_long" else 0.1 for name in LEAF_NAMES},
        "restated_rule": 0.1,
        "fixed_after": Chosen(
            choice="yes",
            probabilities={
                "yes": 0.9,
                "partial": 0.1,
                "ack": 0.1,
                "no": 0.1,
                "n-a": 0.1,
            },
        ),
        "target_span": 0.1,
        "target_1": 0.1,
        "target_2": 0.9,
        "fix_ai": Chosen(choice="3", probabilities={"3": 0.9, "none": 0.1}),
    }
    assert pushback.find.answers == expected
    assert (pushback.find.requests, pushback.blocks_before, pushback.blocks_after) == (
        2,
        2,
        1,
    )
    assert pushback.positive is True
    assert thanks.find.answers == NONE_ANSWERS
    # The thanks turn is the session's last reader turn: the AI's work after it to the log's end is its window, open.
    assert (
        thanks.find.requests,
        thanks.blocks_before,
        thanks.blocks_after,
        thanks.positive,
    ) == (
        1,
        1,
        1,
        False,
    )
    assert (pushback.after_closed, thanks.after_closed) == (True, False)
    assert thanks.after_hash == fingerprint([text("Welcome.")], None).after_hash
    assert (counts.choices, counts.calls, counts.positives) == (
        {
            "object": {"reply": 1, "artifact": 0, "none": 1},
            "fixed_after": {"yes": 1, "partial": 0, "ack": 0, "no": 0, "n-a": 1},
        },
        3,
        1,
    )


def test_the_record_refuses_a_find_call_the_audit_never_makes() -> None:
    """The contract holds the record to what the audit produces.

    The block answers whole or not at all, the whole-span question, one per block before the
    turn and the fix question when a block follows, each of its question's shape and classes
    with a probability in [0, 1], two find requests exactly when the block answers are held, an
    attempt per request at least, and a sha256 for the after-span hash.
    The first request's questions are the set's, which the record does not know: an answer under
    any other name passes there, and the run record beside the records names the set.
    """

    pushback = AuditRecord.model_validate_json(EXPECTED_LINES[0]).model_dump()
    thanks = AuditRecord.model_validate_json(EXPECTED_LINES[1]).model_dump()

    def refused(record: dict[str, object], **find: object) -> str:
        changed = {**record, "find": {**record["find"], **find}}
        with pytest.raises(RefusalError) as refusal:
            AuditRecord.model_validate(changed)

        return str(refusal.value)

    answers = pushback["find"]["answers"]
    none = thanks["find"]["answers"]

    # Each rule's listed sentence names the validator that fired; the line carries no answer's name.
    assert (
        refused(pushback, answers={k: v for k, v in answers.items() if k != "fix_ai"})
        == f"find.answers: {AnswerReason.NOT_THE_TURNS}"
    )
    assert (
        refused(pushback, answers={**answers, "target_2": 0.1})
        == f"find.answers: {AnswerReason.NOT_THE_TURNS}"
    )
    assert (
        refused(thanks, answers={**none, "target_span": 0.1}, requests=2, attempts=2)
        == f"find.answers: {AnswerReason.NOT_THE_TURNS}"
    )
    assert (
        refused(pushback, answers={**answers, "target_span": answers["object"]})
        == f"find.answers {place_among(answers, 'target_span')}: {AnswerReason.CLASS_FOR_YES_OR_NO}"
    )
    assert (
        refused(pushback, answers={**answers, "fix_ai": 0.9})
        == f"find.answers {place_among(answers, 'fix_ai')}: {AnswerReason.PROBABILITY_FOR_CHOICE}"
    )
    assert (
        refused(
            pushback,
            answers={
                **answers,
                "fix_ai": {"choice": "3", "probabilities": {"3": 0.9, "none": 0.1}},
            },
        )
        == f"find.answers {place_among(answers, 'fix_ai')}: {AnswerReason.OTHER_CLASSES}"
    )
    assert (
        refused(thanks, requests=2, attempts=2)
        == f"find.requests: {AnswerReason.REQUESTS_BY_BLOCKS}"
    )
    assert (
        refused(pushback, requests=1, attempts=1)
        == f"find.requests: {AnswerReason.REQUESTS_BY_BLOCKS}"
    )
    assert refused(pushback, attempts=1) == f"find: {CallReason.FEWER_ATTEMPTS}"
    assert "after_hash" in refused({**pushback, "after_hash": "xyz"})
    assert "less than or equal to 1" in refused(
        pushback, answers={**answers, "too_long": 1.5}
    )
    passing = AuditRecord.model_validate(
        {**thanks, "find": {**thanks["find"], "answers": {**none, "too_terse": 0.4}}}
    )
    assert passing.find.answers["too_terse"] == 0.4
    with pytest.raises(RefusalError) as refusal:
        Call.model_validate({**pushback["find"], "requests": 3})
    assert refusal.value.kinds() == [("value_error", CallReason.FEWER_ATTEMPTS)]


def test_a_turn_whose_find_request_the_route_fails_ends_there_while_the_other_turn_runs_whole(
    tmp_path: Path,
) -> None:
    """A find request the route fails past the retries ends the turn there: it is listed as failed with the attempts so far and no block request goes for it, while the session's other turn runs whole.

    The run makes no wait and lists the route failure alone, and the calls are the other turn's
    one.
    """

    out = tmp_path / "out"
    log = blocks_log(tmp_path, "Too long. Just the files. [500]")
    clock = StillClock()

    counts = audit(options(out, paths=(log,), clock=clock))

    (thanks,) = records_of(out)
    assert thanks.uuid == uuid_of(8)
    assert counts.run.failed == [
        FailedTurn(
            session_id=SESSION,
            path=str(log),
            turn_index=1,
            uuid=uuid_of(5),
            attempts=3,
            failures=[
                RouteFailure(
                    kind="route",
                    failure=Failure(
                        kind="status",
                        status=500,
                        retry_after=None,
                        message="the route answered with an HTTP status",
                    ),
                )
            ],
            voided=[],
        )
    ]
    assert (counts.run.calls, counts.run.attempts, clock.waits) == (1, 4, [])


def test_a_block_request_of_any_size_is_sent_and_a_400_the_route_answers_it_with_ends_the_turn_there_by_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The audit caps no request of its own: a block request of 401 questions and a fix question of 256 classes are sent and recorded, and a request the route cannot take fails at the route, its 400 read like any status, by the kind alone.

    The span before the turn holds 399 blocks and the span after one, so the block request asks
    401; the twin with 255 blocks after offers 256 classes; the dry run counts each as any unit.
    The span before stays under 400 blocks since the stand-in reads a bracketed block number of
    400 or more as a status marker. The same unit answered a 400 at its block request alone is a
    failed turn of two attempts, its line naming the turn, the session and the status and nothing
    of the route's reply, while one with the reply class below the block gate is recorded, the
    block request never needed.
    """

    reply_out = tmp_path / "reply"
    reply_log = many_blocks(tmp_path / "a", 399, 1, "Too long. [object=reply]")
    refused_out = tmp_path / "refused"
    refused_log = many_blocks(
        tmp_path / "b", 399, 1, "Too long. [object=reply] [400 blocks]"
    )
    none_out = tmp_path / "none"
    none_log = many_blocks(tmp_path / "c", 399, 1)
    after_out = tmp_path / "after"
    after_log = many_blocks(tmp_path / "d", 1, 255, "Too long. [object=reply]")

    planned = plan(options(reply_out, paths=(reply_log,)))
    recorded = audit(options(reply_out, paths=(reply_log,), clock=StillClock()))
    refused = audit(options(refused_out, paths=(refused_log,), clock=StillClock()))
    answered = audit(options(none_out, paths=(none_log,), clock=StillClock()))
    after = audit(options(after_out, paths=(after_log,), clock=StillClock()))

    assert (planned.units, planned.calls) == (2, 2)
    pushback, thanks = records_of(reply_out)
    assert (
        pushback.uuid,
        pushback.find.requests,
        pushback.blocks_before,
        pushback.blocks_after,
    ) == (uuid_of(401), 2, 399, 1)
    assert (thanks.uuid, thanks.find.requests) == (uuid_of(403), 1)
    assert (recorded.run.failed, recorded.run.calls, recorded.turns) == ([], 3, 2)
    assert refused.run.failed == [
        FailedTurn(
            session_id=SESSION,
            path=str(refused_log),
            turn_index=1,
            uuid=uuid_of(401),
            attempts=2,
            failures=[
                RouteFailure(
                    kind="route",
                    failure=Failure(
                        kind="status",
                        status=400,
                        retry_after=None,
                        message="the route answered with an HTTP status",
                    ),
                )
            ],
            voided=[],
        )
    ]
    assert (refused.run.calls, refused.run.attempts, refused.turns) == (2, 3, 1)
    failed_line = f"turn 1 of session {SESSION[:8]} failed, status 400, HTTP 400"
    assert [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("turn ")
    ] == [failed_line]
    none_record, _ = records_of(none_out)
    assert (
        none_record.blocks_before,
        none_record.find.requests,
        none_record.positive,
    ) == (399, 1, False)
    assert answered.run.failed == []
    fixed, thanks = records_of(after_out)
    assert (fixed.uuid, fixed.find.requests, fixed.blocks_after) == (uuid_of(3), 2, 255)
    assert (thanks.uuid, thanks.blocks_before, thanks.blocks_after) == (
        uuid_of(259),
        255,
        0,
    )
    assert (after.run.failed, after.run.calls) == ([], 3)


def test_a_grown_log_audits_again_the_turn_whose_window_it_extends_and_lists_it_as_superseded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One rule for a recorded turn met again: audited again when the log's window after it strictly extends the record's; the new record stands, the earlier one is superseded and listed, the grown log copied.

    The first log cut after its first reply records the pushback turn with an open, empty window.
    Grown whole, the same turn is audited again with its follow-up and the fix question, listed as
    superseded in the counts and on stderr, the records file keeps both lines with the longer
    window standing, and sessions/ gains the grown log beside the short copy, since the short copy
    lacks the window the new record was scored on. The unchanged log then audits nothing. The
    fingerprint tells two windows of one block count apart by their markers and by the next turn.
    """

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(SHORT)
    run = options(out, paths=(log,), clock=StillClock())

    first = audit(run)

    (short,) = records_of(out)
    assert (short.turn_index, short.blocks_after, short.after_closed) == (1, 0, False)
    assert (first.run.superseded, "fix_ai" in short.find.answers) == ([], False)
    assert copies(store_of(out)) == [copy_name(SHORT)]

    log.write_bytes(ONE)
    again = audit(run)

    records = read_records(out / "records.jsonl")
    grown = first_turn(out)
    assert (len(records_text(out).splitlines()), len(records), again.turns) == (5, 4, 4)
    assert (grown.blocks_after, grown.after_closed, grown.find.answers["fix_ai"]) == (
        1,
        True,
        Chosen(choice="none", probabilities={"2": 0.1, "none": 0.9}),
    )
    assert again.run.superseded == [
        SupersededTurn(
            session_id=SESSION_ONE,
            path=str(log),
            turn_index=1,
            uuid=PUSHBACK_UUID,
            recorded=AfterSpan(
                blocks_after=0, after_closed=False, after_hash=short.after_hash
            ),
            current=AfterSpan(
                blocks_after=1, after_closed=True, after_hash=grown.after_hash
            ),
        )
    ]
    assert copies(store_of(out)) == sorted([copy_name(SHORT), copy_name(ONE)])
    err = capsys.readouterr().err
    assert (
        "turn 1 of session 11111111 superseded: the window after it is 1 block(s), "
        "closed where its record had 0 block(s), open"
    ) in err
    assert err.splitlines()[-1].endswith(
        "0 turn(s) failed, 1 superseded, 0 log(s) refused, 0 hold(s)"
    )

    assert plan(options(out, paths=(log,))).units == 0
    third = audit(run)

    assert (third.run.superseded, third.run.calls) == ([], 0)
    assert len(records_text(out).splitlines()) == 5
    assert len(standing_records(existing(run))) == 4

    empty = fingerprint([], None)
    assert empty == fingerprint([], None)
    assert empty.after_hash != fingerprint([tools("Edit")], None).after_hash
    assert empty.after_hash != fingerprint([], "Thanks.").after_hash
    assert (extends(fingerprint([], "Thanks."), empty), extends(empty, empty)) == (
        True,
        False,
    )
    assert extends(fingerprint([text("a")], None), fingerprint([], "Thanks.")) is False


def test_a_last_turn_carries_the_ai_work_after_it_as_an_open_window_that_the_next_reader_turn_closes(
    tmp_path: Path,
) -> None:
    """The session's last reader turn carries the AI's work to the log's end as its window, open: the find call sees the trailing blocks and the fix question offers them.

    When the log grows by the reader's next turn the same blocks are closed, which strictly
    extends the window, so the turn is audited again once and a rerun audits nothing. The
    fingerprint tells the open window with k blocks from the closed one with the same k, the
    closed one extends the open one and not the reverse, and a saved copy covers a record's open
    window when its own is the same or the closed one.
    """

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(b"".join(LINES[:4]))
    run = options(out, paths=(log,), clock=StillClock())
    walked = walk(
        (log,),
        WORKERS.sessions,
        READING,
        Known(),
        None,
        RETRY,
        Clock(),
        threading.Event(),
    )
    (session,) = [handed for handed in walked if isinstance(handed, Session)]
    (unit,) = session.units

    first = audit(run)
    (open_record,) = records_of(out)
    log.write_bytes(ONE)
    again = audit(run)
    third = audit(run)

    assert window_of(unit)["ai_after"] == "[2] a.txt, b.txt."
    assert "next_reader_turn" not in window_of(unit)
    assert (open_record.blocks_after, open_record.after_closed) == (1, False)
    assert open_record.find.answers["fix_ai"] == Chosen(
        choice="none", probabilities={"2": 0.1, "none": 0.9}
    )
    assert (first.run.calls, first.positives) == (2, 1)
    closed = first_turn(out)
    assert (closed.blocks_after, closed.after_closed) == (1, True)
    assert [
        (s.recorded.blocks_after, s.recorded.after_closed) for s in again.run.superseded
    ] == [(1, False)]
    assert (len(read_records(out / "records.jsonl")), again.turns) == (4, 4)
    assert (third.run.superseded, third.run.calls) == ([], 0)
    assert plan(options(out, paths=(log,))).units == 0

    open_window = fingerprint([text("a.txt, b.txt.")], None)
    closed_window = fingerprint([text("a.txt, b.txt.")], "Thanks.")
    assert open_window != closed_window
    assert (
        extends(closed_window, open_window),
        extends(open_window, closed_window),
    ) == (
        True,
        False,
    )
    assert extends(open_window, fingerprint([], None)) is True
    assert (
        covers([open_window], open_window),
        covers([closed_window], open_window),
    ) == (
        True,
        True,
    )
    assert covers([open_window], closed_window) is False


def test_a_reader_turn_appended_right_after_the_last_turn_closes_its_window_and_audits_it_again(
    tmp_path: Path,
) -> None:
    """A reader turn appended right after the previously last turn, with no AI work between, changes that turn's window: the context line is gained, so the turn is audited again, where a fingerprint over the empty span alone would have skipped it."""

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(SHORT)
    run = options(out, paths=(log,), clock=StillClock())

    audit(run)
    (short,) = records_of(out)
    log.write_bytes(b"".join([*LINES[:3], LINES[4]]))
    again = audit(run)

    records = read_records(out / "records.jsonl")
    closed = first_turn(out)
    (thanks,) = [r for r in records if r.turn_index == 2]
    assert (len(records), closed.blocks_after, closed.after_closed) == (2, 0, True)
    assert again.run.superseded == [
        SupersededTurn(
            session_id=SESSION_ONE,
            path=str(log),
            turn_index=1,
            uuid=PUSHBACK_UUID,
            recorded=AfterSpan(
                blocks_after=0, after_closed=False, after_hash=short.after_hash
            ),
            current=AfterSpan(
                blocks_after=0, after_closed=True, after_hash=closed.after_hash
            ),
        )
    ]
    assert (thanks.reply_turns_back, thanks.blocks_before, again.run.calls) == (1, 1, 3)


@pytest.mark.parametrize(
    "order", ["stale first", "grown first", "stale first, in flight together"]
)
def test_two_copies_of_a_session_converge_on_the_grown_one_in_one_run_and_a_rerun_audits_nothing(
    order: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stale copy and a grown copy of one session under the paths converge on the grown record in one run, in either walk order and with both in flight, and a rerun over the unchanged copies audits nothing.

    Stale first, the grown copy's window strictly extends the stale claim and its record supersedes
    the stale record; grown first, the stale copy's window does not extend the claim and is kept
    out with a notice; with both in flight the longer window stands whichever lands last, the
    stale record superseded or dropped. Before this rule the two copies re-audited each other on
    every rerun, two lines more each time.
    """

    out = tmp_path / "out"
    stale_first = order.startswith("stale first")
    folder = (
        two_copies(tmp_path, SHORT, ONE)
        if stale_first
        else two_copies(tmp_path, ONE, SHORT)
    )
    run = options(out, paths=(folder,), clock=StillClock())
    if order.endswith("together"):
        run = replace(run, parallel=2, parallel_cap=2)
    else:
        run = replace(run, parallel_cap=1)

    counts = audit(run)

    records = read_records(out / "records.jsonl")
    grown = first_turn(out)
    lines = len(records_text(out).splitlines())
    err = capsys.readouterr().err
    assert (len(records), grown.blocks_after, grown.after_closed) == (4, 1, True)
    assert "fix_ai" in grown.find.answers
    # In flight together the two copies land in either order: the stale record written first and superseded, or dropped after the grown one.
    if order.endswith("together"):
        assert (lines, len(counts.run.superseded)) in {(4, 0), (5, 1)}
    else:
        assert (lines, len(counts.run.superseded)) == (
            (5, 1) if stale_first else (4, 0)
        )
    # Both copies hold the positive turn, so both stand in the store as they are, the stale one too.
    assert copies(store_of(out)) == sorted([copy_name(SHORT), copy_name(ONE)])
    assert (
        "turn 1 of session 11111111 kept: the log's window after it (0 block(s), open) "
        "does not extend the one standing (1 block(s), closed)" in err
    ) is not stale_first

    rerun = audit(run)

    assert (rerun.run.superseded, rerun.run.calls, rerun.run.failed) == ([], 0, [])
    assert len(records_text(out).splitlines()) == lines
    assert read_records(out / "records.jsonl") == records
    assert plan(options(out, paths=(folder,))).units == 0


def test_a_failed_re_audit_voids_the_earlier_record_so_the_turn_is_failed_and_the_report_shows_it_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A re-audit that fails voids the record it was to supersede: the turn is a failed turn, not a positive scored on a window the log no longer holds, and the audit report shows its unit missing until a rerun records it.

    The short log records the pushback turn positive. Grown, with the route failing the turn's
    block request alone, the first request answered: the run lists the turn as failed with
    four attempts and the record it voided, appends the voiding line, and the counts hold three
    turns and no positive. A rerun with the route answering records the turn fresh, nothing
    superseded, and copies the grown log, which the standing record's window needs though the
    short copy holds the turn's uuid.
    """

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(SHORT)
    run = options(out, paths=(log,), clock=StillClock())
    units_file = tmp_path / "units.jsonl"
    units_file.write_text(
        json.dumps(
            {
                "session": SESSION_ONE,
                "uuid": PUSHBACK_UUID,
                "label": "positive",
                "leaves": ["too_long"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    first = audit(run)
    (short,) = records_of(out)
    log.write_bytes(
        ONE.replace(
            b"[object=reply][too_long]", b"[object=reply][too_long][500 blocks]"
        )
    )
    again = audit(run)

    lines = records_text(out).splitlines()
    records = read_records(out / "records.jsonl")
    report = report_of(
        [
            SetRun(
                "records",
                1,
                records,
                read_units(units_file),
                run_beside(out / "records.jsonl"),
            )
        ]
    )
    err = capsys.readouterr().err
    assert (first.positives, short.positive) == (1, True)
    assert again.run.failed == [
        FailedTurn(
            session_id=SESSION_ONE,
            path=str(log),
            turn_index=1,
            uuid=PUSHBACK_UUID,
            attempts=4,
            failures=[
                RouteFailure(
                    kind="route",
                    failure=Failure(
                        kind="status",
                        status=500,
                        retry_after=None,
                        message="the route answered with an HTTP status",
                    ),
                )
            ],
            voided=[
                AfterSpan(
                    blocks_after=0, after_closed=False, after_hash=short.after_hash
                )
            ],
        )
    ]
    assert (again.run.superseded, again.turns, again.positives) == ([], 3, 0)
    assert (len(lines), json.loads(lines[1])["kind"]) == (5, "voided")
    assert [record.turn_index for record in records] == [2, 3, 4]
    assert [(unit.session, unit.uuid) for unit in report.sets[0].missing] == [
        (SESSION_ONE, PUSHBACK_UUID)
    ]
    assert (
        "turn 1 of session 11111111 voided: its 1 record(s) of shorter windows no longer "
        "stand"
    ) in err

    assert copies(store_of(out)) == [copy_name(SHORT)]
    log.write_bytes(ONE)
    third = audit(run)

    assert (third.run.failed, third.run.superseded, third.positives) == ([], [], 1)
    assert (first_turn(out).blocks_after, len(records_text(out).splitlines())) == (1, 6)
    # The fresh record supersedes nothing, and the short copy holds its uuid: the window decides the copy.
    assert (copies(store_of(out)), third.uncovered) == (
        sorted([copy_name(SHORT), copy_name(ONE)]),
        [],
    )


def refusing_copy(store: Store, *_: object) -> None:
    """A copy that fails as a full disk would, once the records are flushed."""

    raise OSError(f"copy into {store.given} refused")


def test_a_grown_record_whose_copy_failed_is_copied_by_the_rerun_that_audits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rerun with nothing to audit still covers a standing positive whose window no saved copy holds: the grown record flushed, its copy failed, and the short copy holds the uuid alone, so the rerun copies the grown log by its window."""

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(SHORT)
    run = options(out, paths=(log,), clock=StillClock())

    audit(run)
    log.write_bytes(ONE)
    monkeypatch.setattr(
        "thirdviewbench.data.audit.records.cover.publish", refusing_copy
    )
    with pytest.raises(OSError, match="refused"):
        audit(run)
    monkeypatch.undo()

    assert (first_turn(out).blocks_after, copies(store_of(out))) == (
        1,
        [copy_name(SHORT)],
    )

    third = audit(run)

    assert (third.run.superseded, third.run.calls, third.uncovered) == ([], 0, [])
    assert copies(store_of(out)) == sorted([copy_name(SHORT), copy_name(ONE)])


def test_a_stale_copy_landing_after_the_grown_copy_failed_its_audit_never_stands_whatever_the_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stale copy and a grown copy in flight together, the grown copy's block request failing while the stale copy still answers: the stale record lands after the failure and is dropped, and the run ends as the serial run does.

    Serially the stale record is written first and voided. The outcome of a turn follows the
    windows, never the order the copies finish in: a failed audit of a longer window retires a
    record of a shorter one, written before or landing after.
    """

    stale = SHORT.replace(
        b"[object=reply][too_long]", b"[object=reply][too_long][delay 200]"
    )
    grown = ONE.replace(
        b"[object=reply][too_long]", b"[object=reply][too_long][500 blocks]"
    )
    serial_folder = two_copies(tmp_path / "serial", stale, grown)
    parallel_folder = two_copies(tmp_path / "parallel", stale, grown)
    units_file = tmp_path / "units.jsonl"
    units_file.write_text(
        json.dumps(
            {
                "session": SESSION_ONE,
                "uuid": PUSHBACK_UUID,
                "label": "positive",
                "leaves": ["too_long"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    units = read_units(units_file)

    serial = audit(
        replace(
            options(tmp_path / "s", paths=(serial_folder,), clock=StillClock()),
            parallel_cap=1,
        )
    )
    serial_err = capsys.readouterr().err
    parallel = audit(
        replace(
            options(
                tmp_path / "p",
                paths=(parallel_folder,),
                clock=StillClock(),
            ),
            parallel=2,
            parallel_cap=2,
        )
    )
    parallel_err = capsys.readouterr().err

    serial_records = read_records(tmp_path / "s" / "records.jsonl")
    parallel_records = read_records(tmp_path / "p" / "records.jsonl")
    assert [record.turn_index for record in serial_records] == [2, 3, 4]
    assert [r.model_dump(exclude={"path"}) for r in parallel_records] == [
        r.model_dump(exclude={"path"}) for r in serial_records
    ]
    assert (serial.positives, serial.turns, len(serial.run.failed)) == (0, 3, 1)
    assert (parallel.positives, parallel.turns, len(parallel.run.failed)) == (0, 3, 1)
    assert serial.run.failed[0].voided != []
    assert (parallel.run.failed[0].voided, parallel.run.failed[0].attempts) == ([], 4)
    assert "turn 1 of session 11111111 voided" in serial_err
    assert (
        "turn 1 of session 11111111 dropped: a longer window after it landed"
        in parallel_err
    )
    assert [
        json.loads(line)["kind"] for line in records_text(tmp_path / "s").splitlines()
    ][:2] == [
        "record",
        "voided",
    ]
    assert "voided" not in records_text(tmp_path / "p")
    for folder in ("s", "p"):
        records_file = tmp_path / folder / "records.jsonl"
        run = SetRun(
            "records", 1, read_records(records_file), units, run_beside(records_file)
        )
        assert [u.uuid for u in report_of([run]).sets[0].missing] == [PUSHBACK_UUID]


@pytest.mark.parametrize("attempt", range(3))
def test_a_shorter_windows_late_failure_never_voids_a_longer_record_that_landed_before_it(
    attempt: int, tmp_path: Path
) -> None:
    """After a recorded open window, two divergent copies of the turn: one closes it at once and fails its delayed block request, the other closes it after one AI block and succeeds; serially and in parallel the longer record stands.

    Before this rule the late failure voided by the claim it took at the start, and its voiding
    line retired the longer record that had landed since. Run three times, since the parallel
    order is the machine's.
    """

    prior = tmp_path / "prior" / "one.jsonl"
    prior.parent.mkdir()
    prior.write_bytes(SHORT)
    short_closed = SHORT.replace(
        b"[object=reply][too_long]", b"[object=reply][too_long][delay 200][500 blocks]"
    )
    folder = two_copies(tmp_path, short_closed + LINES[4], ONE)
    outs = {
        "serial": replace(
            options(tmp_path / "serial", paths=(prior,), clock=StillClock()),
            parallel_cap=1,
        ),
        "parallel": options(tmp_path / "parallel", paths=(prior,), clock=StillClock()),
    }
    for run in outs.values():
        audit(run)
    serial = audit(replace(outs["serial"], paths=(folder,)))
    parallel = audit(
        replace(outs["parallel"], paths=(folder,), parallel=2, parallel_cap=2)
    )

    standing = {name: first_turn(tmp_path / name) for name in outs}
    assert attempt >= 0
    assert (standing["serial"].blocks_after, standing["serial"].after_closed) == (
        1,
        True,
    )
    assert standing["parallel"].model_dump(exclude={"path"}) == standing[
        "serial"
    ].model_dump(exclude={"path"})
    assert (serial.positives, serial.turns, len(serial.run.failed)) == (1, 4, 1)
    assert (parallel.positives, parallel.turns, len(parallel.run.failed)) == (1, 4, 1)
    assert sorted(
        u.uuid for u in read_records(tmp_path / "parallel" / "records.jsonl")
    ) == sorted(u.uuid for u in read_records(tmp_path / "serial" / "records.jsonl"))


def test_a_marker_appended_after_the_last_text_moves_the_hash_alone_so_nothing_is_audited_again_and_the_grown_log_covers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tool call appended after the last text of an open window changes the fingerprint's hash and not its size: no re-audit is due, the turn is kept with a notice, and the grown log covers the open record once the earlier copy is gone.

    The blocks the record was scored on are there, so the size decides the coverage.
    """

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    log.write_bytes(SHORT)
    run = options(out, paths=(log,), clock=StillClock())
    tool_call = json.dumps(
        assistant(
            9, "msg_t1", [{"type": "tool_use", "id": "t9", "name": "Read", "input": {}}]
        )
        | {"sessionId": SESSION_ONE, "uuid": "0a0a0099-0000-4000-8000-000000000000"}
    ).encode()

    audit(run)
    (short,) = records_of(out)
    shutil.rmtree(store_of(out))
    log.write_bytes(SHORT + tool_call + b"\n")
    again = audit(run)

    err = capsys.readouterr().err
    grown = fingerprint([tools("Read")], None)
    assert (again.run.calls, again.run.superseded, again.uncovered) == (0, [], [])
    assert (grown.blocks_after, grown.after_closed) == (0, False)
    assert grown.after_hash != short.after_hash
    assert (
        "turn 1 of session 11111111 kept: the log's window after it (0 block(s), open)"
        in err
    )
    assert copies(store_of(out)) == [copy_name(SHORT + tool_call + b"\n")]
    assert covers([grown], fingerprint([], None)) is True
    assert covers([fingerprint([], None)], fingerprint([text("a")], None)) is False


@pytest.mark.parametrize("failing_first", [True, False], ids=["fail first", "ok first"])
def test_two_incomparable_windows_after_a_recorded_open_one_leave_the_succeeding_record_standing_in_either_order(
    failing_first: bool, tmp_path: Path
) -> None:
    """After a recorded open window, one copy closes it with no block and fails late, another adds a block and stays open and succeeds: neither window extends the other, so the succeeding record stands in either landing order.

    Serially and in parallel, the failure voids nothing it does not extend.
    """

    prior = tmp_path / "prior" / "one.jsonl"
    prior.parent.mkdir()
    prior.write_bytes(SHORT)
    closed_failing = (
        SHORT.replace(
            b"[object=reply][too_long]",
            b"[object=reply][too_long][delay 200][500 blocks]",
        )
        + LINES[4]
    )
    open_longer = SHORT + LINES[3]
    copies_in_order = (
        (closed_failing, open_longer)
        if failing_first
        else (open_longer, closed_failing)
    )
    folder = two_copies(tmp_path, *copies_in_order)
    runs = {
        "serial": replace(
            options(tmp_path / "serial", paths=(prior,), clock=StillClock()),
            parallel_cap=1,
        ),
        "parallel": options(tmp_path / "parallel", paths=(prior,), clock=StillClock()),
    }
    for run in runs.values():
        audit(run)

    serial = audit(replace(runs["serial"], paths=(folder,)))
    parallel = audit(
        replace(runs["parallel"], paths=(folder,), parallel=2, parallel_cap=2)
    )

    for name, counts in (("serial", serial), ("parallel", parallel)):
        standing = first_turn(tmp_path / name)
        assert (standing.blocks_after, standing.after_closed, standing.positive) == (
            1,
            False,
            True,
        )
        assert (counts.positives, len(counts.run.failed)) == (1, 1)
        assert counts.run.failed[0].voided in ([], [fingerprint([], None)])


@pytest.mark.parametrize("order", ["closed first", "open first"])
def test_a_failure_retires_exactly_the_records_its_window_extends_in_either_order(
    order: str, tmp_path: Path
) -> None:
    """After a recorded open window, three copies: one closes it and succeeds, one adds a block, stays open and succeeds, one adds two blocks, stays open and fails; the failure retires the two records its window strictly extends; the closed one stands.

    In either order of the successes, serially and in parallel. Before this rule the voiding line
    retired every record of the turn, and the tally remembered the latest success alone, so the
    standing record depended on the order.
    """

    prior = tmp_path / "prior" / "one.jsonl"
    prior.parent.mkdir()
    prior.write_bytes(SHORT)
    more = json.dumps(
        assistant(98, "msg_x8", [{"type": "text", "text": "More."}])
        | {"sessionId": SESSION_ONE, "uuid": "0a0a0098-0000-4000-8000-000000000000"}
    ).encode()
    closed = SHORT + LINES[4]
    open_one = SHORT + LINES[3]
    failing = (
        SHORT.replace(
            b"[object=reply][too_long]", b"[object=reply][too_long][500 blocks]"
        )
        + LINES[3]
        + more
        + b"\n"
    )
    successes = (closed, open_one) if order == "closed first" else (open_one, closed)
    folder = tmp_path / "logs"
    folder.mkdir()
    for name, content in zip(("a", "b", "c"), (*successes, failing), strict=True):
        (folder / f"{name}.jsonl").write_bytes(content)
    runs = {
        "serial": replace(
            options(tmp_path / "serial", paths=(prior,), clock=StillClock()),
            parallel_cap=1,
        ),
        "parallel": options(tmp_path / "parallel", paths=(prior,), clock=StillClock()),
    }
    for run in runs.values():
        audit(run)

    serial = audit(replace(runs["serial"], paths=(folder,)))
    parallel = audit(
        replace(runs["parallel"], paths=(folder,), parallel=2, parallel_cap=2)
    )

    for name, counts in (("serial", serial), ("parallel", parallel)):
        standing = first_turn(tmp_path / name)
        assert (standing.blocks_after, standing.after_closed, standing.positive) == (
            0,
            True,
            True,
        )
        (failure,) = counts.run.failed
        assert (counts.positives, failure.attempts) == (1, 4)
        assert all(not window.after_closed for window in failure.voided)
        assert all(extends(fingerprint([], None), w) is False for w in failure.voided)
    assert [(w.blocks_after, w.after_closed) for w in serial.run.failed[0].voided] == [
        (0, False),
        (1, False),
    ]


def test_two_copies_apart_by_a_trailing_marker_alone_are_one_unit(
    tmp_path: Path,
) -> None:
    """Two copies of a grown log that differ by a tool call after the last text hold windows of one size: the second is covered by the first's claim, so the plan counts one unit and the run makes the find call once.

    A claim compared by hash made it twice.
    """

    prior = tmp_path / "prior" / "one.jsonl"
    prior.parent.mkdir()
    prior.write_bytes(SHORT)
    tool_call = json.dumps(
        assistant(
            97,
            "msg_t7",
            [{"type": "tool_use", "id": "t7", "name": "Read", "input": {}}],
        )
        | {"sessionId": SESSION_ONE, "uuid": "0a0a0097-0000-4000-8000-000000000000"}
    ).encode()
    folder = two_copies(
        tmp_path, SHORT + LINES[3], SHORT + LINES[3] + tool_call + b"\n"
    )
    out = tmp_path / "out"
    audit(options(out, paths=(prior,), clock=StillClock()))

    planned = plan(options(out, paths=(folder,)))
    counts = audit(options(out, paths=(folder,), clock=StillClock()))

    assert (planned.units, counts.run.calls, len(counts.run.superseded)) == (1, 2, 1)
    assert (first_turn(out).blocks_after, first_turn(out).after_closed) == (1, False)


def test_the_saved_copies_are_read_for_a_positive_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose standing records hold no positive reads no copy, though the store holds some; one with a positive reads them through the index."""

    def refusing_scan(*args: object) -> list[object]:
        raise AssertionError(f"the saved copies were read for no positive: {args[:1]}")

    out = tmp_path / "out"
    audit(options(out, paths=(LOGS / "one.jsonl",), clock=StillClock()))
    assert copies(store_of(out)) == [copy_name(ONE)]
    monkeypatch.setattr(
        "thirdviewbench.data.audit.records.cover.held_copies", refusing_scan
    )

    with pytest.raises(AssertionError, match="read for no positive"):
        audit(options(out, paths=(LOGS / "one.jsonl",), clock=StillClock()))
    none_out = tmp_path / "none"
    counts = audit(options(none_out, paths=(LOGS / "two.jsonl",), clock=StillClock()))

    assert (counts.positives, counts.copies, copies(store_of(out))) == (
        0,
        [],
        [copy_name(ONE)],
    )


def test_a_failed_first_audit_of_a_short_copy_supersedes_nothing_when_the_grown_copy_records_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A short copy first and its grown copy second, the route failing the first request alone: the short audit fails and the grown audit records the turn, listed as failed and not as superseded, since a claim that failed is no record to supersede."""

    counts_folder = tmp_path / "counts"
    counts_folder.mkdir()
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts_folder))
    short = SHORT.replace(
        b"[object=reply][too_long]", b"[object=reply][too_long][500 x1]"
    )
    grown = ONE.replace(
        b"[object=reply][too_long]", b"[object=reply][too_long][500 x1]"
    )
    folder = two_copies(tmp_path, short, grown)
    out = tmp_path / "out"

    counts = audit(options(out, paths=(folder,), clock=StillClock()))

    assert [(f.path, f.attempts, f.voided) for f in counts.run.failed] == [
        (str(folder / "a.jsonl"), 3, [])
    ]
    assert counts.run.superseded == []
    assert (
        first_turn(out).blocks_after,
        first_turn(out).positive,
        counts.positives,
    ) == (
        1,
        True,
        1,
    )
    assert len(records_text(out).splitlines()) == 4


def test_a_turn_is_positive_by_the_reply_class_probability_at_the_threshold_whatever_class_was_chosen(
    tmp_path: Path,
) -> None:
    """Under --threshold 0.1 every turn is positive, the artifact and the none chosen included, since the reply class holds 0.1 under either; under 0.5 the reply chosen alone is, and alone has its block request.

    The class chosen counts for nothing, where the argmax once made the none and the artifact
    negative at any threshold.
    """

    log = written(
        tmp_path,
        [
            user(1, 0, "Show me the tree."),
            assistant(2, "msg_z1", [{"type": "text", "text": FIRST_BLOCK}]),
            user(3, 1, "The file is too long. [object=artifact]"),
            assistant(4, "msg_z2", [{"type": "text", "text": SECOND_BLOCK}]),
            user(5, 2, "Now the tests. [object=none]"),
            assistant(6, "msg_z3", [{"type": "text", "text": FIX_BLOCK}]),
            user(7, 3, "Too long. [object=reply]"),
        ],
    )

    low = audit(
        options(
            tmp_path / "low",
            paths=(log,),
            threshold=0.1,
            clock=StillClock(),
        )
    )
    high = audit(options(tmp_path / "high", paths=(log,), clock=StillClock()))

    chosen = {"reply": 1, "artifact": 1, "none": 1}
    assert [r.positive for r in records_of(tmp_path / "low")] == [True, True, True]
    assert [r.positive for r in records_of(tmp_path / "high")] == [False, False, True]
    assert (low.positives, low.choices["object"]) == (3, chosen)
    assert (high.positives, high.choices["object"]) == (1, chosen)
    assert [r.find.requests for r in records_of(tmp_path / "low")] == [1, 1, 2]


def test_a_refused_object_is_a_refusal_and_a_class_the_question_never_offered_loses_the_turn_as_its_failed_record(
    tmp_path: Path,
) -> None:
    """A find call the route refuses records every first-request answer as None and nothing more, the turn not positive.

    A choice of a block number the question never offered is the block request's failed record
    of kind outside_schema, naming the question, which loses the turn with that failure listed,
    where the offered number passes.
    """

    refused_out = tmp_path / "refused"
    unlisted_out = tmp_path / "unlisted"
    refused_log = blocks_log(tmp_path, "Too long. [refuse]")

    audit(options(refused_out, paths=(refused_log,), clock=StillClock()))
    refused, _ = records_of(refused_out)

    unlisted_log = blocks_log(
        tmp_path, f"Too long. {PUSHBACK.replace('[fix_ai=3]', '[fix_ai=9]')}"
    )
    counts = audit(options(unlisted_out, paths=(unlisted_log,), clock=StillClock()))

    assert (refused.find.answers, refused.positive, refused.find.requests) == (
        dict.fromkeys(FIRST_REQUEST),
        False,
        1,
    )
    assert [record.uuid[:8] for record in records_of(unlisted_out)] == ["0e0e0008"]
    assert [turn.failures for turn in counts.run.failed] == [
        [
            RouteFailure(
                kind="route",
                failure=Failure(
                    kind="outside_schema",
                    status=None,
                    retry_after=None,
                    message="the reply is outside its schema",
                ),
            )
        ]
    ]


def test_a_prompt_the_reader_queued_is_a_unit_of_its_own_and_a_pushback_there_is_scored(
    tmp_path: Path,
) -> None:
    """A pushback the reader typed while the assistant worked, logged as a queued prompt, is audited as a turn: the span before it is the text before it, the span after it the text after, and the object question makes it positive."""

    out = tmp_path / "out"
    log = written(
        tmp_path,
        [
            user(1, 0, "Show me the tree."),
            assistant(2, "msg_b1", [{"type": "text", "text": FIRST_BLOCK}]),
            queued(3, 1, "Too long. [object=reply][too_long]"),
            assistant(4, "msg_b2", [{"type": "text", "text": FIX_BLOCK}]),
            user(5, 2, "Thanks."),
        ],
    )

    counts = audit(options(out, paths=(log,), clock=StillClock()))

    queued_turn, thanks = records_of(out)
    assert (queued_turn.uuid[:8], queued_turn.turn_index, queued_turn.positive) == (
        "0e0e0003",
        1,
        True,
    )
    assert (queued_turn.blocks_before, queued_turn.blocks_after) == (1, 1)
    assert (thanks.turn_index, thanks.positive, counts.positives) == (2, False, 1)


def test_a_log_of_relays_and_tool_results_alone_yields_no_turn_and_no_unit(
    tmp_path: Path,
) -> None:
    """The reader rule's control: a log whose user records are a relay, a tool result and a prompt the harness queued as meta holds no reader turn, so the plan finds no unit and no session with a turn."""

    log = written(
        tmp_path,
        [
            assistant(1, "msg_b1", [{"type": "text", "text": FIRST_BLOCK}]),
            user(2, 0, "Another Claude session sent a message:\nThe plan is approved."),
            user(
                3, 1, [{"type": "tool_result", "tool_use_id": "t1", "content": "four"}]
            ),
            assistant(4, "msg_b2", [{"type": "text", "text": SECOND_BLOCK}]),
            {
                **queued(5, 2, "Shorter."),
                "attachment": {
                    "type": "queued_command",
                    "commandMode": "prompt",
                    "prompt": "Shorter.",
                    "isMeta": True,
                },
            },
        ],
    )

    planned = plan(options(tmp_path / "out", paths=(log,), workers=Workers()))

    assert (planned.sessions, planned.turns, planned.units, planned.calls) == (
        0,
        0,
        0,
        0,
    )


def test_a_failure_voids_every_earlier_window_it_extends_so_a_superseded_positive_never_returns(
    tmp_path: Path,
) -> None:
    """Three runs of one log: the short log records the pushback turn positive on an open window of no block, the grown log supersedes it on an open window of one block, and the log closed after that block fails at the block request, voiding both.

    So nothing stands for the turn: one failure, no positive, the unit missing.

    The retirement of a record by a longer landing is the retired record's own, so voiding the
    record that retired it brings nothing back: read over the two records alone with a voiding
    line naming the later one, nothing stands either.
    """

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    run = options(out, paths=(log,), clock=StillClock())
    units_file = tmp_path / "units.jsonl"
    units_file.write_text(
        json.dumps(
            {
                "session": SESSION_ONE,
                "uuid": PUSHBACK_UUID,
                "label": "positive",
                "leaves": ["too_long"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    log.write_bytes(SHORT)
    first = audit(run)
    short = after_span(first_turn(out))
    log.write_bytes(SHORT + LINES[3])
    second = audit(run)
    grown = after_span(first_turn(out))
    two_records = read_lines(out / "records.jsonl")
    log.write_bytes(
        (SHORT + LINES[3] + LINES[4]).replace(
            b"[object=reply][too_long]", b"[object=reply][too_long][500 blocks]"
        )
    )
    third = audit(run)
    kinds = [json.loads(line)["kind"] for line in records_text(out).splitlines()]
    records = read_records(out / "records.jsonl")
    report = report_of(
        [
            SetRun(
                "records",
                1,
                records,
                read_units(units_file),
                run_beside(out / "records.jsonl"),
            )
        ]
    )

    assert (first.positives, second.positives, len(second.run.superseded)) == (1, 1, 1)
    assert (short.blocks_after, grown.blocks_after, grown.after_closed) == (0, 1, False)
    assert (third.positives, len(third.run.failed), third.run.superseded) == (0, 1, [])
    assert third.run.failed[0].voided == [short, grown]
    assert kinds.count("voided") == 1
    assert 1 not in [record.turn_index for record in records]
    assert [(unit.session, unit.uuid) for unit in report.sets[0].missing] == [
        (SESSION_ONE, PUSHBACK_UUID)
    ]
    voiding_the_later = Voided(
        kind="voided",
        session_id=SESSION_ONE,
        path=str(log),
        turn_index=1,
        uuid=PUSHBACK_UUID,
        questions_sha256=third.run.questions_sha256,
        prompts_sha256=third.run.prompts_sha256,
        retired=[grown],
        code=CODE,
    )
    assert [after_span(r) for r in standing_records(two_records)] == [grown]
    assert standing_records([*two_records, voiding_the_later]) == []


def test_a_rerun_of_a_failed_re_audit_voids_nothing_once_the_turns_records_are_all_retired(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three runs of one log: the short log records the pushback turn, the grown log fails its block request and voids that record, and a rerun of the grown log fails again with nothing to void: no second voiding line, no window on the failure.

    No record of the turn stands after the second run or the third. A failure voids among the
    file's records that no voiding line retired, so a window one named is never named again.
    """

    out = tmp_path / "out"
    log = tmp_path / "logs" / "one.jsonl"
    log.parent.mkdir()
    run = options(out, paths=(log,), clock=StillClock())
    log.write_bytes(SHORT)
    first = audit(run)
    (short,) = records_of(out)
    log.write_bytes(
        (SHORT + LINES[3]).replace(
            b"[object=reply][too_long]", b"[object=reply][too_long][500 blocks]"
        )
    )
    second = audit(run)
    second_kinds = [json.loads(line)["kind"] for line in records_text(out).splitlines()]
    second_err = capsys.readouterr().err
    third = audit(run)
    third_kinds = [json.loads(line)["kind"] for line in records_text(out).splitlines()]
    third_err = capsys.readouterr().err

    assert (first.turns, short.blocks_after, short.after_closed) == (1, 0, False)
    assert [f.voided for f in second.run.failed] == [[after_span(short)]]
    assert second_kinds == ["record", "voided"]
    assert "turn 1 of session 11111111 voided: its 1 record(s)" in second_err
    assert [f.voided for f in third.run.failed] == [[]]
    assert third_kinds == ["record", "voided"]
    assert "voided" not in third_err
    assert (second.turns, third.turns, read_records(out / "records.jsonl")) == (
        0,
        0,
        [],
    )


@pytest.mark.parametrize(
    ("prior", "copies", "failing"),
    [
        (
            SHORT,
            {
                "a.jsonl": SHORT_FAILING + LINES[3],
                "b.jsonl": SHORT_FAILING + LINES[3] + LINES[4],
            },
            ["a.jsonl", "b.jsonl"],
        ),
        (
            None,
            {
                "a.jsonl": SHORT,
                "b.jsonl": SHORT_FAILING + LINES[3],
                "c.jsonl": SHORT_FAILING + LINES[4],
            },
            ["b.jsonl", "c.jsonl"],
        ),
    ],
    ids=[
        "the record from an earlier run, two growing copies failing",
        "the record written this run by a first copy, an open and a closed copy failing",
    ],
)
def test_two_failures_of_one_turn_in_one_run_void_its_record_once(
    prior: bytes | None,
    copies: dict[str, bytes],
    failing: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two copies of a turn with a record of an open window of no block fail in one run, each extending it: the first failure voids the record, the second voids nothing, so the file holds one voiding line and the second failure lists no window.

    Serially, in walk order, with the record from an earlier run or written this run by a copy
    before them. A failure takes the windows it voids out of what a later failure of the run can
    void, recorded before or written this run alike, and stderr says the retirement once. A
    copy's closing reader turn, a unit of its own, records as any.
    """

    folder = tmp_path / "logs"
    folder.mkdir()
    for name, content in copies.items():
        (folder / name).write_bytes(content)
    out = tmp_path / "out"
    run = replace(options(out, paths=(folder,), clock=StillClock()), parallel_cap=1)
    if prior is not None:
        before = tmp_path / "prior" / "one.jsonl"
        before.parent.mkdir()
        before.write_bytes(prior)
        audit(replace(run, paths=(before,)))
        capsys.readouterr()

    counts = audit(run)

    kinds = [json.loads(line)["kind"] for line in records_text(out).splitlines()]
    err = capsys.readouterr().err
    open_none = fingerprint([], None)
    assert [(Path(f.path).name, f.voided) for f in counts.run.failed] == [
        (failing[0], [open_none]),
        (failing[1], []),
    ]
    assert kinds == ["record", "voided", "record"]
    assert err.count("turn 1 of session 11111111 voided:") == 1
    assert (
        counts.turns,
        [r.turn_index for r in read_records(out / "records.jsonl")],
    ) == (
        1,
        [2],
    )


def test_a_copy_covered_by_any_claimed_window_audits_nothing_whatever_came_between(
    tmp_path: Path,
) -> None:
    """Three copies in one walk: A, open with one block after the pushback turn, B, closed with none, neither extending the other, and C, A byte for byte: C is covered by A's claim, so the run makes A's and B's requests alone and B's record stands.

    A claims its window and B, audited too, claims its own.

    A claim table keeping the latest window alone let C past A's claim: two requests more, and
    C's record over B's.
    """

    open_one = SHORT + LINES[3]
    closed_none = SHORT + LINES[4]
    two = two_copies(tmp_path / "two", open_one, closed_none)
    three = two_copies(tmp_path / "three", open_one, closed_none)
    (three / "c.jsonl").write_bytes(open_one)

    counts = {}
    for name, folder in (("two", two), ("three", three)):
        counts[name] = audit(
            replace(
                options(
                    tmp_path / f"{name}-out",
                    paths=(folder,),
                    clock=StillClock(),
                ),
                parallel_cap=1,
            )
        )

    standing = {name: first_turn(tmp_path / f"{name}-out") for name in counts}
    assert counts["three"].run.calls == counts["two"].run.calls == 5
    assert counts["three"].turns == counts["two"].turns == 2
    assert [
        (s.blocks_after, s.after_closed, Path(s.path).name) for s in standing.values()
    ] == [(0, True, "b.jsonl")] * 2
    assert plan(replace(options(tmp_path / "p", paths=(three,)))).units == (
        plan(replace(options(tmp_path / "q", paths=(two,)))).units
    )

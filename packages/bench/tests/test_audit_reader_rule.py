"""The audit over a hand-written log with a relay and an unflagged API error between two reader turns, and the records file held to one reader rule."""

import json
import re
from pathlib import Path

import pytest
from helpers.audit import FORBIDDEN_CLASSIFY, options, records_of

from thirdviewbench.contracts.audit import Plan
from thirdviewbench.contracts.sessions import READER_RULE
from thirdviewbench.data.audit.run import Workers, audit, plan

SESSION = "7a7a7a7a-7a7a-47a7-87a7-7a7a7a7a7a7a"

# The two replies the one unit joins, the relay and the unflagged API error between them no reply.
FIRST_REPLY = "The summary is in notes.md."
SECOND_REPLY = "Noted the approval."

# A reader rule no worker writes, for the records aged below, and the refusal it meets: the file's name and fixed words, never the rule stored or the path.
OLD_RULE = "2000-01-01.1"

# The rule that shipped before the current one, which a stored record may carry: refused the same way, since the worker's turns moved under the bump.
PREVIOUS_RULE = "2026-12-28.1"
RULE_FIELD = f'"reader_rule":"{READER_RULE}"'
AGED_REASON = "records.jsonl:4: written under another reader rule: a new --out"


def user(number: int, minute: int, second: int, text: str) -> dict[str, object]:
    """A user record of the session, numbered and timed."""

    return {
        "type": "user",
        "sessionId": SESSION,
        "uuid": f"0d0d{number:04x}-0000-4000-8000-000000000000",
        "timestamp": f"2026-01-05T09:{minute:02d}:{second:02d}.000Z",
        "message": {"role": "user", "content": text},
    }


def assistant(number: int, second: int, text: str) -> dict[str, object]:
    """An assistant record of the session, numbered and timed, under no flag."""

    return {
        "type": "assistant",
        "sessionId": SESSION,
        "uuid": f"0d0d{number:04x}-0000-4000-8000-000000000000",
        "timestamp": f"2026-01-05T09:00:{second:02d}.000Z",
        "message": {
            "id": f"msg_r{number}",
            "role": "assistant",
            "model": "example-model",
            "content": [{"type": "text", "text": text}],
        },
    }


def relay_log(tmp_path: Path) -> Path:
    """The log under tmp_path: a reader turn, its reply, a teammate's message relayed into a user record, a reply to it, an API error no flag marks, and the reader's next turn."""

    records = (
        user(1, 0, 0, "Where is the summary?"),
        assistant(2, 5, FIRST_REPLY),
        user(
            3,
            0,
            10,
            "Another Claude session sent a message:\n"
            '<teammate-message teammate_id="planner">The plan is approved.</teammate-message>',
        ),
        assistant(4, 15, SECOND_REPLY),
        assistant(5, 20, "API Error: 529 overloaded"),
        user(6, 1, 0, "Shorten the summary."),
    )
    log = tmp_path / "logs" / "relay.jsonl"
    log.parent.mkdir()
    log.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    return log


def last_record_with(text: str, field: str) -> str:
    """The records with the last one's reader rule field, comma and all, replaced by `field`, and the first ones as written, so a check that reads the first record alone would pass it."""

    lines = text.rstrip("\n").split("\n")
    assert lines[-1].count(f"{RULE_FIELD},") == 1
    lines[-1] = lines[-1].replace(f"{RULE_FIELD},", field)

    return "\n".join(lines) + "\n"


def test_a_relay_and_an_unflagged_api_error_between_two_reader_turns_are_no_turn_and_no_reply(
    tmp_path: Path,
) -> None:
    """A teammate's message the orchestrator relayed into a user record is no turn of the reader's, and an API error the record does not flag is no reply: one unit over the second turn, its reply the two replies joined in order.

    The reply's length under the test tokenizer pins what the classifier's window held, and the
    record carries the reader rule the worker wrote.
    """

    log = relay_log(tmp_path)
    out = tmp_path / "out"

    planned = plan(options(out, paths=(log,)))
    counts = audit(options(out, paths=(log,)))
    (record,) = records_of(out)

    assert planned == Plan(
        sessions=1,
        done=0,
        selected=1,
        turns=2,
        units=1,
        grown=0,
        growth=0,
        gaps=1,
        calls=1,
    )
    assert counts.calls == 1
    assert (
        record.turn_index,
        record.uuid,
        record.reply_tokens,
        record.reply_turns_back,
        record.reader_rule,
    ) == (1, "0d0d0006-0000-4000-8000-000000000000", 8, 0, READER_RULE)
    assert record.reply_tokens == len(f"{FIRST_REPLY} {SECOND_REPLY}".split())


@pytest.mark.parametrize(
    ("field", "refusal", "reason", "dry_run_reads"),
    [
        (f'"reader_rule":"{OLD_RULE}",', ValueError, AGED_REASON, True),
        (f'"reader_rule":"{PREVIOUS_RULE}",', ValueError, AGED_REASON, True),
        ("", ValueError, "records.jsonl:4: reader_rule: Field required", False),
    ],
    ids=[
        "the last record under an old rule, the first current",
        "the last record under the rule that shipped before this one",
        "the last record without the field",
    ],
)
def test_a_records_file_under_another_reader_rule_or_without_one_is_refused_before_any_call(
    field: str,
    refusal: type[Exception],
    reason: str,
    dry_run_reads: bool,
    tmp_path: Path,
) -> None:
    """A run resumes by skipping the turns records.jsonl holds, so a run under a new reader rule into an old --out would mix two readings of what a turn is.

    The run refuses the file by name with both rules before any call, read from every record, so a
    file whose first record is current and whose last is aged is refused; the dry run, the report
    mode, reads a record under any rule that shipped and counts what a run would do, so it passes
    the aged file; a record without the field is refused on the read by both, by the file's name,
    the line, the place and the kind.
    """

    out = tmp_path / "out"
    audit(options(out, limit=1))
    path = out / "records.jsonl"
    aged = last_record_with(path.read_text(encoding="utf-8"), field)
    path.write_text(aged, encoding="utf-8")
    forbidden = Workers(classify=FORBIDDEN_CLASSIFY)
    expected = re.escape(reason.format(path=path))

    with pytest.raises(refusal, match=expected):
        audit(options(out, workers=forbidden))

    if dry_run_reads:
        assert plan(options(out, workers=forbidden)).grown == 0
    else:
        with pytest.raises(refusal, match=expected):
            plan(options(out, workers=forbidden))

    assert path.read_text(encoding="utf-8") == aged

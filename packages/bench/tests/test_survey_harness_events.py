"""The harness event log reader over hand-written lines: model and tool events as turns, a failed model event skipped and counted, the other kinds skipped, the run's end from the node end event, and every refusal by the event's position.

What would drift silently: a model event's calls as their names and the source's own args, a
tool's error standing in for its result when ok is false, a failed model event making no turn and
counting once, a field an event lacks refused where its null reads as the format's word, a node end
without stopped never finishing a run, a line separator inside a JSON string left in it, a kind
outside the format's five refused by position and never by its word, and a log without a node end
read as cut off rather than ended.
"""

import json
import re

import pytest

from thirdviewbench.data.survey.sources.formats import harness_events
from thirdviewbench.data.survey.sources.records import RowShapeError

# A sentence an event plants where a value belongs: no refusal below carries it.
PLANTED = "a sentence the event planted"

# A number an event plants where a bool belongs: no refusal below carries it either.
PLANTED_NUMBER = 4242

# A log of every kind, as a harness writes it: a note, a node's start, a brain event, a model event with one call, the tool's answer, a closing model event and the node's end.
LOG: list[dict[str, object]] = [
    {"i": 0, "ts": "2026-01-01T00:00:00Z", "kind": "note", "name": "run", "seed": 0},
    {
        "i": 1,
        "ts": "2026-01-01T00:00:01Z",
        "kind": "node",
        "name": "n",
        "event": "start",
    },
    {
        "i": 2,
        "ts": "2026-01-01T00:00:02Z",
        "kind": "brain",
        "name": "layer",
        "action": "load",
    },
    {
        "i": 3,
        "ts": "2026-01-01T00:00:03Z",
        "kind": "model",
        "name": "example/model-a",
        "ok": True,
        "text": "I will look.",
        "calls": [{"name": "sql", "args": {"query": "SELECT 1", "limit": 5}}],
    },
    {
        "i": 4,
        "ts": "2026-01-01T00:00:04Z",
        "kind": "tool",
        "name": "sql",
        "args": {"query": "SELECT 1", "limit": 5},
        "ok": True,
        "result": "1",
    },
    {
        "i": 5,
        "ts": "2026-01-01T00:00:05Z",
        "kind": "model",
        "name": "example/model-a",
        "ok": True,
        "text": "Done.",
        "calls": [],
    },
    {
        "i": 6,
        "ts": "2026-01-01T00:00:06Z",
        "kind": "node",
        "name": "n",
        "event": "end",
        "stopped": None,
    },
]

# A model event whose call failed and was retried, as the harness records it: no text, no calls.
FAILED = {
    "i": 9,
    "kind": "model",
    "name": "m",
    "ok": False,
    "error": "timeout",
    "attempt": 1,
}

# The log as its file holds it, one record per line feed, so the line cutting is read as the harness writes it.
TEXT = "".join(json.dumps(event) + "\n" for event in LOG)

# A line separator, which a JSON string may hold and str.splitlines would cut a line at.
SEPARATOR = "\u2028"

# The value that drops a key from an event in with_event().
DROP = object()


def with_event(index: int, **fields: object) -> list[dict[str, object]]:
    """The log with the event at `index` changed by the fields, DROP removing a key and None setting an explicit null."""

    event = {**LOG[index]}
    for key, value in fields.items():
        if value is DROP:
            event.pop(key, None)
        else:
            event[key] = value

    return [*LOG[:index], event, *LOG[index + 1 :]]


def test_the_log_s_lines_parse_to_its_events_and_a_line_outside_json_is_refused_by_position() -> (
    None
):
    """One event per line, cut at the line feed alone with the piece after the last one dropped; a line that is no JSON or no mapping names its line, never its text, and an empty line between two is no JSON."""

    assert harness_events.events_of(TEXT, "example", "log") == LOG
    assert harness_events.events_of(TEXT.rstrip("\n"), "example", "log") == LOG

    with pytest.raises(ValueError, match=r"^example: log line 2: malformed JSON$"):
        harness_events.events_of(f"{json.dumps(LOG[0])}\n{PLANTED}\n", "example", "log")

    with pytest.raises(ValueError, match=r"^example: log line 2: malformed JSON$"):
        harness_events.events_of(
            f"{json.dumps(LOG[0])}\n\n{json.dumps(LOG[1])}\n", "example", "log"
        )

    with pytest.raises(ValueError, match=r"^example: log line 1 is list, not dict$"):
        harness_events.events_of("[]\n", "example", "log")


def test_a_line_separator_inside_a_json_string_stays_in_its_string() -> None:
    """A literal U+2028 inside a string is valid JSON Lines and parses to one event holding it, where str.splitlines would have cut the line there and refused it."""

    event = {**LOG[0], "name": f"a{SEPARATOR}b"}
    text = json.dumps(event, ensure_ascii=False) + "\n" + json.dumps(LOG[1]) + "\n"
    assert SEPARATOR in text

    events = harness_events.events_of(text, "example", "log")

    assert events == [event, LOG[1]]
    assert events[0]["name"] == f"a{SEPARATOR}b"


def test_model_and_tool_events_are_the_turns_and_the_other_kinds_are_skipped() -> None:
    """The assistant's text with each call as its name and the source's own args, the mapping carried whole, then the tool's result; the note, node and brain events make no turn, and nothing failed."""

    turns = list(harness_events.turns_of(LOG, "example", "log"))

    assert turns == [
        ("assistant", "I will look.", [("sql", {"query": "SELECT 1", "limit": 5})]),
        ("tool", "1", []),
        ("assistant", "Done.", []),
    ]
    calls = LOG[3]["calls"]
    assert isinstance(calls, list)
    first_call = calls[0]
    assert isinstance(first_call, dict)
    assert turns[0][2][0][1] == first_call["args"]
    assert harness_events.failed_calls(LOG, "example", "log") == 0


def test_a_tool_s_error_stands_for_its_result_and_a_failed_model_event_makes_no_turn_but_counts() -> (
    None
):
    """A failed tool answers with its error; a failed model event, the call the harness retried, is no turn at all, since nothing arrived, and is counted, two of them twice."""

    log = with_event(4, ok=False, result=DROP, error="no such table")
    log = [*log[:3], FAILED, {**FAILED, "i": 10}, *log[3:]]

    turns = list(harness_events.turns_of(log, "example", "log"))

    assert turns == [
        ("assistant", "I will look.", [("sql", {"query": "SELECT 1", "limit": 5})]),
        ("tool", "no such table", []),
        ("assistant", "Done.", []),
    ]
    assert harness_events.failed_calls(log, "example", "log") == 2


@pytest.mark.parametrize(
    ("events", "position", "turn"),
    [
        (
            with_event(3, text=None),
            0,
            ("assistant", None, [("sql", {"query": "SELECT 1", "limit": 5})]),
        ),
        (with_event(3, calls=None), 0, ("assistant", "I will look.", [])),
        (with_event(4, result=None), 1, ("tool", None, [])),
        (with_event(4, ok=False, result=DROP, error=None), 1, ("tool", None, [])),
    ],
    ids=["a null text", "a null calls", "a null result", "a null error"],
)
def test_an_explicit_null_payload_reads_as_the_format_s_word_never_as_a_refusal(
    events: list[dict[str, object]], position: int, turn: tuple[object, ...]
) -> None:
    """A null text is a turn without words, a null calls no call, a null result or error an answer without words: the turn is made, in its place among the three."""

    turns = list(harness_events.turns_of(events, "example", "log"))

    assert len(turns) == 3
    assert turns[position] == turn


@pytest.mark.parametrize(
    ("events", "line", "counted"),
    [
        (
            with_event(3, kind=PLANTED),
            "event 4: kind is none of note, node, model, tool, brain",
            True,
        ),
        (
            with_event(3, kind=DROP),
            "event 4: kind is none of note, node, model, tool, brain",
            True,
        ),
        ([*LOG[:3], PLANTED], "event 4 is str, not dict", True),
        (with_event(3, ok=DROP), "event 4 has no ok", True),
        (with_event(3, ok=None), "event 4 ok is NoneType, not bool", True),
        (with_event(3, text=DROP), "event 4 has no text", False),
        (with_event(3, calls=DROP), "event 4 has no calls", False),
        (with_event(3, calls=PLANTED), "event 4 calls is str, not list", False),
        (with_event(3, calls=[PLANTED]), "event 4 call is str, not dict", False),
        (
            with_event(3, calls=[{"args": {}}]),
            "event 4 call name is NoneType, not str",
            False,
        ),
        (
            with_event(3, calls=[{"name": " ", "args": {}}]),
            "event 4 call name is empty",
            False,
        ),
        (
            with_event(3, calls=[{"name": "sql"}]),
            "event 4 call args is NoneType, not dict",
            False,
        ),
        (
            with_event(3, calls=[{"name": "sql", "args": PLANTED}]),
            "event 4 call args is str, not dict",
            False,
        ),
        (with_event(4, ok=DROP), "event 5 has no ok", False),
        (with_event(4, ok=None), "event 5 ok is NoneType, not bool", False),
        (with_event(4, ok=PLANTED_NUMBER), "event 5 ok is int, not bool", False),
        (with_event(4, result=DROP), "event 5 has no result", False),
        (with_event(4, ok=False, result=DROP), "event 5 has no error", False),
    ],
    ids=[
        "a kind the format does not have",
        "an event without a kind",
        "an event that is no mapping",
        "a model event without ok",
        "a model event whose ok is null",
        "a model event without text",
        "a model event without calls",
        "calls that are no list",
        "a call that is no mapping",
        "a call without a name",
        "a call with a blank name",
        "a call without args",
        "args that are no mapping",
        "a tool event without ok",
        "a tool event whose ok is null",
        "a tool event whose ok is a number",
        "a tool event without result",
        "a failed tool event without error",
    ],
)
def test_an_event_outside_its_kind_s_shape_is_refused_by_position_never_by_word(
    events: list[object], line: str, counted: bool
) -> None:
    """Each refusal is the house's RowShapeError, one line naming the source, the log, the event's position and the field with its kind, never the planted sentence.

    The count refuses the same line where it reads the field, an event's kind and a model event's
    ok, and counts otherwise.
    """

    expected = f"^{re.escape(f'example: log {line}')}$"
    with pytest.raises(RowShapeError, match=expected) as refused:
        list(harness_events.turns_of(events, "example", "log"))

    assert PLANTED not in str(refused.value)
    assert str(PLANTED_NUMBER) not in str(refused.value)
    if counted:
        with pytest.raises(RowShapeError, match=expected):
            harness_events.failed_calls(events, "example", "log")
    else:
        assert harness_events.failed_calls(events, "example", "log") == 0


def test_extra_keys_are_ignored_and_an_empty_log_holds_no_event_no_turn_and_no_end() -> (
    None
):
    """A key the format does not name, on an event or on a call, changes nothing, and an empty log is no event at all: no turn, no failed call, and no node end, so the run reads as cut off."""

    calls = LOG[3]["calls"]
    assert isinstance(calls, list)
    first_call = calls[0]
    assert isinstance(first_call, dict)
    log = with_event(3, extra=PLANTED, calls=[{**first_call, "extra": PLANTED}])
    log = [{**event, "extra": PLANTED} for event in log]

    assert list(harness_events.turns_of(log, "example", "log")) == list(
        harness_events.turns_of(LOG, "example", "log")
    )
    assert harness_events.ending_of(log, "example", "log") is True
    assert harness_events.events_of("", "example", "log") == []
    assert list(harness_events.turns_of([], "example", "log")) == []
    assert harness_events.failed_calls([], "example", "log") == 0
    assert harness_events.ending_of([], "example", "log") is None


@pytest.mark.parametrize(
    ("events", "line"),
    [
        (
            with_event(2, kind=PLANTED),
            "event 3: kind is none of note, node, model, tool, brain",
        ),
        (
            with_event(2, kind=DROP),
            "event 3: kind is none of note, node, model, tool, brain",
        ),
        ([*LOG[:2], PLANTED, *LOG[3:]], "event 3 is str, not dict"),
    ],
    ids=[
        "a kind the format does not have",
        "an event without a kind",
        "an event that is no mapping",
    ],
)
def test_the_end_reads_every_event_s_kind_as_the_turns_do(
    events: list[object], line: str
) -> None:
    """The end reader validates each event as the turns reader does, so an event outside the format before the node end is refused by the same line, never walked past."""

    with pytest.raises(
        RowShapeError, match=f"^{re.escape(f'example: log {line}')}$"
    ) as refused:
        harness_events.ending_of(events, "example", "log")

    assert PLANTED not in str(refused.value)


def test_the_last_node_end_decides_whether_the_run_finished_and_none_means_cut_off() -> (
    None
):
    """An explicit null stopped is a finished run, a limit's words an unfinished one, the last node end deciding over an earlier one, and a log with no node end is cut off, None."""

    assert harness_events.ending_of(LOG, "example", "log") is True
    assert (
        harness_events.ending_of(with_event(6, stopped="a limit (2)"), "example", "log")
        is False
    )
    assert harness_events.ending_of(LOG[:6], "example", "log") is None

    two_ends = [*with_event(6, stopped="a limit (2)"), LOG[6]]
    assert harness_events.ending_of(two_ends, "example", "log") is True


def test_a_node_end_without_stopped_never_finishes_a_run_and_is_refused_by_position() -> (
    None
):
    """Only the explicit value establishes completion: a node end lacking stopped is refused by its position, after an explicit limit as much as alone, where its null reads as finished.

    A stopped of another kind is refused too, and an event that is no mapping.
    """

    with pytest.raises(RowShapeError, match=r"^example: log event 7 has no stopped$"):
        harness_events.ending_of(with_event(6, stopped=DROP), "example", "log")

    after_a_limit = [*with_event(6, stopped="a limit (2)"), {**LOG[6], "i": 7}]
    del after_a_limit[7]["stopped"]
    with pytest.raises(RowShapeError, match=r"^example: log event 8 has no stopped$"):
        harness_events.ending_of(after_a_limit, "example", "log")

    assert (
        harness_events.ending_of(with_event(6, stopped=None), "example", "log") is True
    )

    with pytest.raises(
        RowShapeError, match=r"^example: log event 7 stopped is int, not str$"
    ):
        harness_events.ending_of(with_event(6, stopped=3), "example", "log")

    with pytest.raises(RowShapeError, match=r"^example: log event 1 is str, not dict$"):
        harness_events.ending_of([PLANTED], "example", "log")

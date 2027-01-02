"""The Gemini CLI to ATIF v2 converter over the two hand-written logs: each shape converts to its expected document byte for byte, every line names a position and never an input, and a refused file is skipped and counted under exit 1.

The moved reader's own tests come along: both shapes read as turns, and every refusal names the
position and the kind, never the value.

What would drift silently: a document whose records, ids or step order leave the spec's shape, a
record written past its contract or refused by it under a line that carries the value, a document
the bench's own reader will not read back, a think block or a planted value reaching a document or
a line, an input's name or path reaching
stdout or stderr, a refused file converted or a converted file counted as skipped, a same-named
input in another folder overwriting an output, and in the reader a run of assistant chunks read as
many replies, a tool_result's error standing for an absent output, or a refusal carrying the value,
the id or the role it refused.
"""

import json
import re
import shutil
import subprocess
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from conftest import loaded

from thirdviewbench.data.survey.sources.formats.atif import (
    document_in,
    root_of,
    turns_of,
)
from thirdviewbench.data.survey.sources.records import RowShapeError

# The script, loaded by its path for the reader's own tests, and run as the command names it for the converter's.
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gemini_cli_to_atif.py"
converter = loaded("gemini_cli_to_atif", SCRIPT)

# The two logs, hand-written in the shapes the CLI writes: the stream-json output of one headless run, and one session's chat recording; and the document each converts to.
LOGS = Path(__file__).parent / "data" / "gemini-cli"
STREAM_LOG = LOGS / "complete.jsonl"
RECORDING_LOG = LOGS / "transcript.json"
EXPECTED = LOGS / "expected"
STREAM = STREAM_LOG.read_text(encoding="utf-8")
RECORDING = RECORDING_LOG.read_text(encoding="utf-8")

# The lines one converted log gives: four steps, the user's opener and three of the agent's, then the count.
CONVERTED = "1: 4 steps\n1 written, 0 skipped\n"

# The source and the file a refusal names, as the reader's own tests hand them.
SOURCE = "example-source"
WHERE = "row 1 log"

# What a record plants where a value belongs: no refusal, record, document or line below carries it.
PLANTED = "/example/planted-text"

# The stream's records, parsed once, for the cases that change one; and the recording's document.
EVENTS = [json.loads(line) for line in STREAM.splitlines()]
DOCUMENT = json.loads(RECORDING)

# The two calls as both logs write them, the arguments token for token.
LS = (
    "run_shell_command",
    {"command": "ls -1 /example/project", "description": "List the project folder"},
)
READ = ("read_file", {"file_path": "/example/project/missing.txt"})

# The turns the stream reads into, and the recording's, whose opener joins its two parts and whose error result is rendered from a mapping.
TURNS = [
    ("user", "List the files under /example/project and count them.", []),
    ("assistant", "I will list the folder first.", [LS]),
    ("tool", "README.md\nmain.py\n", []),
    ("assistant", "", [READ]),
    ("tool", "type=FileNotFound, message=the file was not found", []),
    ("assistant", "Two files: README.md and main.py.", []),
]
RECORDED_TURNS = [
    ("user", "List the files under /example/project\nand count them.", []),
    ("assistant", "I will list the folder first.", [LS]),
    ("tool", "README.md\nmain.py\n", []),
    ("assistant", "", [READ]),
    ("tool", "error=the file was not found", []),
    ("assistant", "Two files: README.md and main.py.", []),
]
STARTED = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)

# Two stamps datetime.fromisoformat reads naive, so the reader takes them and the trajectory record's contract refuses the start time: an instant with no offset, and a date alone.
NO_OFFSET = "2026-01-01T09:00:00"
DATE_ALONE = "2026-01-01"

# The line a skipped input gets when its start time carries no time zone: the record's line in the document, the field and the kind.
NAIVE_START = "1: file record 3: trajectory.start_time: carries no time zone\n"

# The value that drops a key in changed().
DROP = object()


def changed(record: dict[str, object], **fields: object) -> dict[str, object]:
    """The record with the fields changed, DROP removing a key and None setting an explicit null."""

    out = {**record}
    for key, value in fields.items():
        if value is DROP:
            out.pop(key, None)
        else:
            out[key] = value

    return out


def stream_text(*events: object) -> str:
    """The records as the CLI prints them, one JSON value per line, the log ending in a newline."""

    return "".join(json.dumps(event) + "\n" for event in events)


def with_event(index: int, **fields: object) -> str:
    """The stream with the record at `index` changed by the fields."""

    return stream_text(
        *EVENTS[:index], changed(EVENTS[index], **fields), *EVENTS[index + 1 :]
    )


def broken_event(index: int, **fields: object) -> str:
    """The stream with the record at `index` broken by the fields, the planted value in the field where its shape lets it stand there and under an extra key beside it otherwise, so every refusal case holds it."""

    return with_event(index, tag=PLANTED, **fields)


def with_messages(*messages: object, **document: object) -> str:
    """A recording of the messages given, under the base document's own fields or `document`'s alone."""

    return json.dumps({**(document or DOCUMENT), "messages": list(messages)})


def with_message(index: int, **fields: object) -> str:
    """The recording with the message at `index` changed by the fields."""

    messages = [*DOCUMENT["messages"]]
    messages[index] = changed(messages[index], **fields)

    return with_messages(*messages)


def broken_message(index: int, **fields: object) -> str:
    """The recording with the message at `index` broken by the fields, the planted value under an extra key beside them."""

    return with_message(index, tag=PLANTED, **fields)


def with_call(index: int, **fields: object) -> str:
    """The recording with the one call of the message at `index` changed by the fields, the planted value under an extra key beside them."""

    call = DOCUMENT["messages"][index]["toolCalls"][0]

    return with_message(index, toolCalls=[changed(call, tag=PLANTED, **fields)])


def refused(read: Callable[[], object], line: str, text: str) -> None:
    """The read refuses with one RowShapeError line naming the source, the file and the place, and neither the refusal nor its traceback carries the planted value, which the positive control finds in the input."""

    assert PLANTED in text

    expected = f"^{re.escape(f'{SOURCE}: {WHERE} {line}')}$"
    with pytest.raises(RowShapeError, match=expected) as caught:
        read()

    printed = "".join(traceback.format_exception(caught.value))
    assert PLANTED not in printed


def run(*arguments: str | Path) -> subprocess.CompletedProcess[str]:
    """The script run as the command names it, over the arguments, its lines captured."""

    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, arguments)],
        capture_output=True,
        text=True,
        check=False,
    )


def documents_under(folder: Path) -> list[str]:
    """Every file under the output folder, by its relative path, sorted."""

    return sorted(
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file()
    )


@pytest.mark.parametrize(
    ("log", "expected", "turns"),
    [
        (STREAM_LOG, EXPECTED / "complete.atif.jsonl", TURNS),
        (RECORDING_LOG, EXPECTED / "transcript.atif.jsonl", RECORDED_TURNS),
    ],
    ids=["the stream", "the recording"],
)
def test_each_shape_converts_to_its_expected_document_byte_for_byte(
    log: Path, expected: Path, turns: list[object], tmp_path: Path
) -> None:
    """A file given alone is input 1 under its own folder: the document under the output folder, the input's name with .atif.jsonl in place of its suffix, equals the hand-written expectation, with the step line then the count line on stdout.

    stderr is empty and the exit 0. The records are meta, session, trajectory and four steps in
    the spec's order, the think block the recording holds reaches no record, and the bench's own
    reader of the format reads the document back into the turns the log read as.
    """

    ran = run(log, tmp_path)
    out = tmp_path / f"{log.stem}.atif.jsonl"
    written = out.read_text(encoding="utf-8")

    assert (ran.returncode, ran.stdout, ran.stderr) == (0, CONVERTED, "")
    assert out.read_bytes() == expected.read_bytes()
    assert [json.loads(line)["type"] for line in written.splitlines()] == [
        "meta",
        "session",
        "trajectory",
        *["step"] * 4,
    ]
    assert ("kept to the model" in log.read_text(encoding="utf-8")) == (
        log == RECORDING_LOG
    )
    assert "kept to the model" not in written
    document = document_in(out.read_bytes(), SOURCE, WHERE)
    assert list(turns_of(root_of(document, SOURCE, WHERE), SOURCE, WHERE)) == turns


def test_a_folder_converts_each_file_at_its_relative_path_and_skips_a_refused_file_by_position_and_kind(
    tmp_path: Path,
) -> None:
    """Three files under three run folders, the second broken with the planted value: the two good ones are written at their relative paths, so the two transcript.json never collide, and the broken one is one stderr line by position and kind.

    The broken one has no output, the positions are the sorted listing's, the count line says
    2 written, 1 skipped, the exit is 1, and the planted value, the inputs' names and the
    folders' paths stand in no line.
    """

    inputs = tmp_path / "in"
    out = tmp_path / "out"
    for number in ("1", "2", "3"):
        (inputs / "runs" / number).mkdir(parents=True)
    shutil.copy(RECORDING_LOG, inputs / "runs" / "1" / "transcript.json")
    broken = inputs / "runs" / "2" / "transcript.json"
    broken.write_text(broken_message(1, content=DROP), encoding="utf-8")
    shutil.copy(STREAM_LOG, inputs / "runs" / "3" / "complete.jsonl")

    ran = run(inputs, out)
    lines = ran.stdout + ran.stderr

    assert ran.returncode == 1
    assert ran.stdout == "1: 4 steps\n3: 4 steps\n2 written, 1 skipped\n"
    assert ran.stderr == "2: file message 2 has no content\n"
    assert documents_under(out) == [
        "runs/1/transcript.atif.jsonl",
        "runs/3/complete.atif.jsonl",
    ]
    assert (out / "runs" / "1" / "transcript.atif.jsonl").read_bytes() == (
        EXPECTED / "transcript.atif.jsonl"
    ).read_bytes()
    assert (out / "runs" / "3" / "complete.atif.jsonl").read_bytes() == (
        EXPECTED / "complete.atif.jsonl"
    ).read_bytes()
    assert PLANTED in broken.read_text(encoding="utf-8")
    assert PLANTED not in lines
    assert "transcript" not in lines
    assert "complete" not in lines
    assert str(tmp_path) not in lines


@pytest.mark.parametrize(
    ("name", "text", "stamp"),
    [
        ("naive.jsonl", with_event(0, timestamp=NO_OFFSET), NO_OFFSET),
        ("naive.json", json.dumps({**DOCUMENT, "startTime": DATE_ALONE}), DATE_ALONE),
    ],
    ids=[
        "a stream whose first stamp has no offset",
        "a recording started on a date alone",
    ],
)
def test_a_start_time_with_no_time_zone_is_skipped_by_the_record_the_contract_refuses_never_by_the_stamp(
    name: str, text: str, stamp: str, tmp_path: Path
) -> None:
    """The reader takes the stamp, naive, and the trajectory record's contract refuses the start time written from it: one stderr line by the record's line in the document, the field and the kind, the stamp in no line, nothing written, exit 1.

    The positive control finds the stamp in the input.
    """

    log = tmp_path / "in" / name
    log.parent.mkdir()
    log.write_text(text, encoding="utf-8")

    ran = run(log, tmp_path / "out")

    assert stamp in text
    assert (ran.returncode, ran.stdout, ran.stderr) == (
        1,
        "0 written, 1 skipped\n",
        NAIVE_START,
    )
    assert not (tmp_path / "out").exists()


def test_a_tool_result_answering_an_answered_call_is_skipped_by_turn_and_two_inputs_sharing_one_output_end_the_run_unwritten(
    tmp_path: Path,
) -> None:
    """A stream whose second tool_result answers the call the first answered has a tool turn with no open call: skipped by the turn's position and the kind, the planted output in no line, nothing written, exit 1.

    An a.json beside an a.jsonl would write one output: the run ends on their positions before
    any is written, exit 2.
    """

    inputs = tmp_path / "in"
    inputs.mkdir()
    twice = changed(EVENTS[4], output=PLANTED)
    (inputs / "twice.jsonl").write_text(
        stream_text(*EVENTS[:5], twice, *EVENTS[5:]), encoding="utf-8"
    )

    ran = run(inputs / "twice.jsonl", tmp_path / "out")

    assert (ran.returncode, ran.stdout) == (1, "0 written, 1 skipped\n")
    assert ran.stderr == "1: file turn 4: a tool result answers no open call\n"
    assert PLANTED not in ran.stdout + ran.stderr
    assert not (tmp_path / "out").exists()

    shared = tmp_path / "shared"
    shared.mkdir()
    shutil.copy(RECORDING_LOG, shared / "a.json")
    shutil.copy(STREAM_LOG, shared / "a.jsonl")

    ran = run(shared, tmp_path / "out")

    assert (ran.returncode, ran.stdout) == (2, "")
    assert ran.stderr == "inputs 1 and 2 share one output\n"
    assert not (tmp_path / "out").exists()


def test_a_stream_with_no_known_record_is_skipped_and_counted_while_an_unknown_record_inside_a_known_stream_is_passed_over(
    tmp_path: Path,
) -> None:
    """A stream whose records are all of unfamiliar types, and an empty file, each hold no record the reader knows: skipped by position as `no known record in the stream`, counted, the planted type in no line, nothing written, exit 1.

    The known stream with one unfamiliar record inside it converts as before, its four steps
    those of the expected document, so the pass-over of a lone unknown record holds.
    """

    inputs = tmp_path / "in"
    inputs.mkdir()
    unknown = {
        "type": PLANTED,
        "timestamp": "2026-01-01T09:00:00.000Z",
        "note": PLANTED,
    }
    (inputs / "a.jsonl").write_text(stream_text(unknown, unknown), encoding="utf-8")
    (inputs / "b.jsonl").write_text("", encoding="utf-8")
    (inputs / "c.jsonl").write_text(
        stream_text(*EVENTS[:8], unknown, *EVENTS[8:]), encoding="utf-8"
    )
    out = tmp_path / "out"

    ran = run(inputs, out)
    expected = (EXPECTED / "complete.atif.jsonl").read_text(encoding="utf-8")
    written = (out / "c.atif.jsonl").read_text(encoding="utf-8")

    assert (ran.returncode, ran.stdout) == (1, "3: 4 steps\n1 written, 2 skipped\n")
    assert ran.stderr == (
        "1: no known record in the stream\n2: no known record in the stream\n"
    )
    assert PLANTED not in ran.stdout + ran.stderr
    assert documents_under(out) == ["c.atif.jsonl"]
    assert [json.loads(line)["step"] for line in written.splitlines()[3:]] == [
        json.loads(line)["step"] for line in expected.splitlines()[3:]
    ]
    assert PLANTED not in written


def test_a_known_result_record_counts_as_recognised_whichever_side_of_an_unfamiliar_record_it_stands(
    tmp_path: Path,
) -> None:
    """A stream of a success result then an unfamiliar record, and one of the unfamiliar record then the result, each hold one record the reader knows: both convert to a zero-step document, the first not ended and the second ended, exit 0.

    The reader's own count says the same: one known record in each order, two for an init and a
    result, none for unfamiliar records alone.
    """

    inputs = tmp_path / "in"
    inputs.mkdir()
    unknown = {"type": PLANTED, "timestamp": "2026-01-01T09:00:08.000Z"}
    init = {"type": "init", "timestamp": "2026-01-01T08:59:59.000Z", "model": PLANTED}
    before = stream_text(EVENTS[10], unknown)
    after = stream_text(unknown, EVENTS[10])
    (inputs / "d.jsonl").write_text(before, encoding="utf-8")
    (inputs / "e.jsonl").write_text(after, encoding="utf-8")
    out = tmp_path / "out"

    ran = run(inputs, out)
    trajectories = [
        json.loads((out / name).read_text(encoding="utf-8").splitlines()[2])
        for name in ("d.atif.jsonl", "e.atif.jsonl")
    ]

    assert (ran.returncode, ran.stderr) == (0, "")
    assert ran.stdout == "1: 0 steps\n2: 0 steps\n2 written, 0 skipped\n"
    assert [t["trajectory"].get("status") for t in trajectories] == [None, "completed"]
    assert [t["trajectory"]["step_count"] for t in trajectories] == [0, 0]
    assert PLANTED not in ran.stdout + ran.stderr
    assert [
        converter.stream_session(text, SOURCE, WHERE).known
        for text in (
            before,
            after,
            stream_text(init, EVENTS[10]),
            stream_text(unknown, unknown),
        )
    ] == [1, 1, 2, 0]


def test_no_arguments_or_an_input_that_is_neither_file_nor_folder_is_a_usage_error_naming_no_path(
    tmp_path: Path,
) -> None:
    """No arguments and a missing input each end on the usage line with exit 2, nothing written, and the missing input's path, the planted value, in no line."""

    bare = run()

    assert (bare.returncode, bare.stdout) == (2, "")
    assert bare.stderr == f"{converter.USAGE_LINE}\n"

    missing = run(tmp_path / PLANTED.lstrip("/"), tmp_path / "out")

    assert (missing.returncode, missing.stdout) == (2, "")
    assert missing.stderr == (
        f"{converter.USAGE_LINE}: the input is neither a file nor a folder\n"
    )
    assert "planted" not in missing.stderr
    assert not (tmp_path / "out").exists()


def test_the_stream_reads_as_turns_with_the_delta_runs_joined_and_every_error_a_counted_fact() -> (
    None
):
    """The user's line is the opener, two runs of assistant chunks are two replies as written, a tool_use rides on the reply before it, a tool_result's output or its rendered error is the tool's words, and the log ended on its result line.

    The error record and the failed result count under their names, and the error record's
    words reach no turn, no fact and no problem.
    """

    session = converter.stream_session(STREAM, SOURCE, WHERE)

    assert session.turns == TURNS
    assert session.turns[1][2][0][1] == EVENTS[3]["parameters"]
    assert (session.problems, session.facts, session.ended) == (
        (),
        {"tool result status error": 1, "harness error event": 1},
        True,
    )
    assert (session.started, session.model) == (STARTED, None)
    assert "transient" not in repr(session)


@pytest.mark.parametrize(
    ("text", "line"),
    [
        (broken_event(1, type=DROP, content=PLANTED), "line 2 has no type"),
        (broken_event(1, type=7, content=PLANTED), "line 2 type is int, not str"),
        (broken_event(1, timestamp=DROP, content=PLANTED), "line 2 has no timestamp"),
        (with_event(1, timestamp=PLANTED), "line 2 timestamp is no RFC 3339 instant"),
        (
            broken_event(1, timestamp=None, content=PLANTED),
            "line 2 timestamp is NoneType, not str",
        ),
        (with_event(1, content={"text": PLANTED}), "line 2 content is dict, not str"),
        (broken_event(1, content=DROP), "line 2 has no content"),
        (with_event(1, role=PLANTED), "line 2: role is none of user, assistant"),
        (broken_event(1, role=DROP), "line 2 has no role"),
        (with_event(1, delta=PLANTED), "line 2 delta is str, not bool"),
        (
            with_event(4, tool_id=PLANTED),
            "line 5: tool_result answers no earlier tool_use",
        ),
        (broken_event(4, tool_id=DROP), "line 5 has no tool_id"),
        (broken_event(4, tool_id=" "), "line 5 tool_id is empty"),
        (broken_event(4, status=DROP), "line 5 has no status"),
        (broken_event(4, status=None), "line 5 status is NoneType, not str"),
        (with_event(4, output=[PLANTED]), "line 5 output is list, not str"),
        (with_event(6, error=PLANTED), "line 7 error is str, not dict"),
        (broken_event(3, tool_name=" "), "line 4 tool_name is empty"),
        (broken_event(3, tool_name=DROP), "line 4 has no tool_name"),
        (with_event(3, parameters=PLANTED), "line 4 parameters is str, not dict"),
        (broken_event(3, parameters=DROP), "line 4 has no parameters"),
        (broken_event(10, status=DROP), "line 11 has no status"),
        (stream_text(EVENTS[0], [PLANTED]), "line 2 is list, not dict"),
        (f"{stream_text(EVENTS[0])}{PLANTED}\n", "line 2 is not JSON"),
        (
            f"{stream_text(changed(EVENTS[0], content=PLANTED))}\n{stream_text(EVENTS[1])}",
            "line 2 is not JSON",
        ),
    ],
    ids=[
        "a record without a type",
        "a type that is no text",
        "a record without a timestamp",
        "a timestamp that names no instant",
        "a null timestamp",
        "a content that is no text",
        "a message without content",
        "a role outside the two",
        "a message without a role",
        "a delta that is no boolean",
        "a tool_result answering no tool_use",
        "a tool_result without a tool_id",
        "a blank tool_id",
        "a tool_result without a status",
        "a null status",
        "an output that is no text",
        "an error that is no mapping",
        "a blank tool_name",
        "a tool_use without a tool_name",
        "parameters that are no mapping",
        "a tool_use without parameters",
        "a result without a status",
        "a line that is no mapping",
        "a line that is no JSON",
        "a blank line",
    ],
)
def test_a_stream_record_outside_the_shape_is_refused_by_line_and_kind_never_by_value(
    text: str, line: str
) -> None:
    """Each refusal is one line naming the source, the file, the line's position and the field with its kind: the planted value, the id and the role's text stand in no refusal and no traceback, and the positive control finds the value in the input."""

    refused(lambda: converter.stream_session(text, SOURCE, WHERE), line, text)


def test_the_recording_reads_as_turns_with_each_call_s_result_after_its_reply() -> None:
    """A user message's parts join on a newline, a gemini message is the assistant's text with its calls and then one tool turn per call that carries a result, a mapping result rendered; the last turn, a reply without a call, ends the run.

    The failed call counts its fact, the thoughts reach no turn, the start is the document's
    startTime, and the model is the one two of the three gemini messages name.
    """

    session = converter.recording_session(RECORDING, SOURCE, WHERE)

    assert session.turns == RECORDED_TURNS
    assert session.turns[1][2][0][1] == DOCUMENT["messages"][1]["toolCalls"][0]["args"]
    assert (session.problems, session.facts, session.ended) == (
        (),
        {"tool result status error": 1},
        True,
    )
    assert (session.started, session.model) == (STARTED, "example-model-pro")
    assert "kept to the model" not in repr(session)


@pytest.mark.parametrize(
    ("text", "line"),
    [
        (with_message(1, type=PLANTED), "message 2: type is none of user, gemini"),
        (broken_message(1, type=DROP), "message 2 has no type"),
        (with_message(0, content=PLANTED), "message 1 content is str, not list"),
        (broken_message(0, content=DROP), "message 1 has no content"),
        (
            with_message(0, content=[PLANTED]),
            "message 1 content part 1 is str, not dict",
        ),
        (
            with_message(0, content=[{"text": [PLANTED]}]),
            "message 1 content part 1 text is list, not str",
        ),
        (
            with_message(1, content=[{"text": PLANTED}]),
            "message 2 content is list, not str",
        ),
        (broken_message(1, content=DROP), "message 2 has no content"),
        (with_message(1, model=[PLANTED]), "message 2 model is list, not str"),
        (with_message(1, toolCalls=PLANTED), "message 2 toolCalls is str, not list"),
        (
            with_message(1, toolCalls=[PLANTED]),
            "message 2 tool call 1 is str, not dict",
        ),
        (with_call(1, name=DROP), "message 2 tool call 1 has no name"),
        (with_call(1, name=" "), "message 2 tool call 1 name is empty"),
        (with_call(1, args=DROP), "message 2 tool call 1 has no args"),
        (with_call(1, args=PLANTED), "message 2 tool call 1 args is str, not dict"),
        (
            with_call(1, result=[PLANTED]),
            "message 2 tool call 1 result is list, not str or dict",
        ),
        (
            with_call(1, result=None),
            "message 2 tool call 1 result is NoneType, not str or dict",
        ),
        (with_call(1, status=7), "message 2 tool call 1 status is int, not str"),
        (with_messages(PLANTED), "message 1 is str, not dict"),
        (json.dumps({**DOCUMENT, "messages": PLANTED}), "messages is str, not list"),
        (json.dumps({"sessionId": PLANTED}), "has no messages"),
        (
            json.dumps({**DOCUMENT, "startTime": PLANTED}),
            "startTime is no RFC 3339 instant",
        ),
        (json.dumps([PLANTED]), "is list, not dict"),
        (f"{{{PLANTED}", "is not JSON"),
    ],
    ids=[
        "a type outside the two",
        "a message without a type",
        "a user content that is no list",
        "a user message without content",
        "a part that is no mapping",
        "a part's text that is no text",
        "a gemini content that is no text",
        "a gemini message without content",
        "a model that is no text",
        "toolCalls that are no list",
        "a call that is no mapping",
        "a call without a name",
        "a blank name",
        "a call without args",
        "args that are no mapping",
        "a result that is a list",
        "a null result",
        "a status that is no text",
        "a message that is no mapping",
        "messages that are no list",
        "a document without messages",
        "a startTime that names no instant",
        "a document that is no mapping",
        "a document that is no JSON",
    ],
)
def test_a_recording_message_outside_the_shape_is_refused_by_message_and_kind_never_by_value(
    text: str, line: str
) -> None:
    """Each refusal is one line naming the source, the file, the message's position and the field with its kind: the planted value, the id and the type's text stand in no refusal and no traceback, and the positive control finds the value in the input."""

    refused(lambda: converter.recording_session(text, SOURCE, WHERE), line, text)

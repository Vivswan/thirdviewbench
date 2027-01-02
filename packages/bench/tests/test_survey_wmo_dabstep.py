"""The wmo-dabstep adapter over its hand-written tree: one row per trace, the run's record off its first chat span, the stored answer as the rebuilt closing turn with its placement noted, the registry's skip rules, and every refusal by the row's position.

What would drift silently: the two traces interleave in the file, so a reader cutting it by line
would split them; the model, the reward, the run id and the final answer sit as JSON text in one
attribute, so a trace whose record is missing, no JSON or of another kind, a run id holding no
task id, a chat span asking another model than the record's and a span outside the encoding are
each one line naming the row's position, never a trace id, the tree's path or a word the file
planted; the answer is the closing assistant turn, rebuilt and never a recorded one, with the
three placements counted; the two files beside the span file that the registry declares skipped
are never opened, and funnel.json records the rules.
"""

import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.survey import PINNED, Span, spans_of

from thirdviewbench.contracts.survey.declared import Declared, FolderEntry
from thirdviewbench.contracts.survey.run import Run, ToolCall
from thirdviewbench.data.survey.rules.rules import UNREAD_KIND
from thirdviewbench.data.survey.run import survey, works_of
from thirdviewbench.data.survey.sources.data import wmo_dabstep as dabstep
from thirdviewbench.data.survey.sources.declared import (
    FOLDER_OPENED,
    OUTSIDE_DECLARED,
    Boundary,
)
from thirdviewbench.data.survey.sources.formats import hub, otel_genai
from thirdviewbench.data.survey.sources.records import (
    RowShapeError,
    declared,
    rendered_call,
)
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.data.survey.worker.worker import read_group
from thirdviewbench.testing import (
    OUTPUTS,
    location_of,
    options_of,
    reading,
    summaries_in,
)

# A change to the staged file's spans, applied before the read.
type Change = Callable[[list[Span]], None]

# A sentence a span plants where a value belongs: no refusal below carries it.
PLANTED = "a sentence the file planted"

# A path a span plants where a value belongs, the leak class exactly: no refusal below carries it either.
PLANTED_PATH = "/home/user/planted/trace.jsonl"

# The four traces of the hand-written tree, 32-hex figures as OTLP writes them, in order of first appearance; the second's spans the refusal cases break, and no line names any.
FIRST = "00000000000000000000000000000001"
BROKEN = "00000000000000000000000000000002"
THIRD = "00000000000000000000000000000003"
FOURTH = "00000000000000000000000000000004"

# The placement of each trace's stored answer against its trace: equal to the last tool output, absent, inside a tool output, nowhere.
PLACEMENTS = ("last_tool_output", None, "in_a_tool_output", "nowhere")

# The value that drops a key in the changes below.
DROP = object()

# The two files of the hand-written tree under the prefixes the registry skips, one each: a JSON document with no span in it and a CSV, so a read of either by the span reader fails loudly.
SKIPPED = ("models/dabstep/index/meta.json", "datafiles/payments.csv")


def spans_in(location: Path) -> list[Span]:
    """The staged file's spans in file order."""

    text = (location / dabstep.TRACES).read_text(encoding="utf-8")

    # Cut at the line feed alone: str.splitlines would cut a JSON string at a literal U+2028 inside it.
    return [json.loads(line) for line in text.split("\n") if line]


def changed(location: Path, change: Change) -> None:
    """The staged file rewritten with the change applied to its spans."""

    spans = spans_in(location)
    change(spans)
    (location / dabstep.TRACES).write_text(
        "".join(json.dumps(span) + "\n" for span in spans), encoding="utf-8"
    )


def broken_span(spans: list[Span], index: int) -> Span:
    """The broken trace's span at the index, in file order."""

    return [span for span in spans if span["traceId"] == BROKEN][index]


def with_attribute(index: int, key: str, value: object = DROP) -> Change:
    """A change that sets the broken trace's span `index` attribute `key` to the string `value`, or drops it under DROP."""

    def change(spans: list[Span]) -> None:
        span = broken_span(spans, index)
        attributes = span["attributes"]
        assert isinstance(attributes, list)
        entries = [entry for entry in attributes if entry["key"] != key]
        if value is not DROP:
            entries.append({"key": key, "value": {"stringValue": value}})
        span["attributes"] = entries

    return change


def with_entry(index: int, position: int, entry: object) -> Change:
    """A change that puts `entry` at `position` among the broken trace's span `index` attributes, counted from one, appended past the last."""

    def change(spans: list[Span]) -> None:
        entries = broken_span(spans, index)["attributes"]
        assert isinstance(entries, list)
        entries[position - 1 : position] = [entry]

    return change


def with_record(key: str, value: object = DROP) -> Change:
    """A change that sets `key` of the broken trace's record to `value`, or drops it under DROP, the record written back as JSON text into its attribute."""

    def change(spans: list[Span]) -> None:
        attributes = broken_span(spans, 0)["attributes"]
        assert isinstance(attributes, list)
        for entry in attributes:
            if entry["key"] != dabstep.METADATA:
                continue

            record = json.loads(entry["value"]["stringValue"])
            if value is DROP:
                record.pop(key, None)
            else:
                record[key] = value
            entry["value"]["stringValue"] = json.dumps(record)

    return change


def with_field(index: int, key: str, value: object) -> Change:
    """A change that sets the broken trace's span `index` field `key` to `value`."""

    def change(spans: list[Span]) -> None:
        broken_span(spans, index)[key] = value

    return change


def read_whole(location: Path, boundary: Boundary | None = None) -> list[Run]:
    """Every run of the tree at the location, through the adapter's reader and run_of as a survey calls them, through the boundary given, else one over the tree with nothing declared."""

    if boundary is None:
        boundary = reading(PINNED, folders=[str(location)])
    columns = otel_genai.COLUMNS

    return [
        dabstep.run_of(row)
        for group in dabstep.groups_of(boundary, str(location), columns)
        for row in otel_genai.trace_rows(boundary, group, columns, None)
    ]


def test_the_tree_reads_one_run_per_trace_with_the_record_off_the_first_chat_span(
    tmp_path: Path,
) -> None:
    """Four traces interleaved in one file are four rows in order of first appearance, each its trace id, its position and its spans in order of start.

    The model, the reward and the task id come off the first chat span's record, the task id found
    inside the run id with or without a suffix, and a final answer in the record marks the run
    ended and closes it with the stored text as a rebuilt assistant turn with no call, its
    placement against the trace noted; a record without one is not ended and gains no turn. Each
    read turn is of its role's own kind, the prompt human and a tool span's answer a tool_result,
    and a call carries the arguments object the span holds, never a rendering. The file is one unit
    holding all four, its bytes the file's; a limit of zero reads nothing.
    """

    location = location_of(PINNED, "wmo-dabstep", tmp_path)
    columns = otel_genai.COLUMNS

    groups = dabstep.groups_of(
        reading(PINNED, folders=[str(location)]), str(location), columns
    )
    rows = [
        row
        for group in groups
        for row in otel_genai.trace_rows(
            reading(PINNED, group.location), group, columns, None
        )
    ]
    runs = [dabstep.run_of(row) for row in rows]

    assert [(group.index, group.rows, group.bytes) for group in groups] == [
        (0, 4, (location / dabstep.TRACES).stat().st_size)
    ]
    assert [(row["trace"], row["position"], len(spans_of(row))) for row in rows] == [
        (FIRST, 1, 4),
        (BROKEN, 2, 2),
        (THIRD, 3, 2),
        (FOURTH, 4, 2),
    ]
    assert (
        list(
            otel_genai.trace_rows(
                reading(PINNED, groups[0].location), groups[0], columns, 0
            )
        )
        == []
    )
    first, second, third, fourth = runs
    assert (first.source_id, first.session_model, first.task) == (
        FIRST,
        "example-model-a",
        "dab-train-1",
    )
    assert (first.resolved, first.ended, first.problems) == (True, True, ())
    assert (second.source_id, second.session_model, second.task) == (
        BROKEN,
        "example-model-b",
        "dab-train-2",
    )
    assert (second.resolved, second.ended, second.problems) == (False, False, ())
    assert [
        (m.role, m.kind, m.provenance, [rendered_call(c) for c in m.tool_calls])
        for m in first.messages
    ] == [
        ("user", "human", "recorded", []),
        (
            "assistant",
            "assistant",
            "recorded",
            ["bash(command=head -n 3 payments.csv)"],
        ),
        ("tool", "tool_result", "recorded", []),
        (
            "assistant",
            "assistant",
            "recorded",
            ["bash(command=python3 count_refused.py --month 2024-03)"],
        ),
        ("tool", "tool_result", "recorded", []),
        ("assistant", "assistant", "rebuilt", []),
    ]
    assert first.messages[1].tool_calls == [
        ToolCall(name="bash", arguments={"command": "head -n 3 payments.csv"})
    ]
    assert (first.messages[4].text, first.messages[5].text) == ("42", "42")
    assert [run.answer_placement for run in runs] == list(PLACEMENTS)
    assert [
        (run.source_id, run.ended, run.resolved, len(run.messages)) for run in runs
    ] == [
        (FIRST, True, True, 6),
        (BROKEN, False, False, 3),
        (THIRD, True, True, 4),
        (FOURTH, True, False, 4),
    ]
    assert (third.messages[-1].text, fourth.messages[-1].text) == (
        "17",
        "Not Applicable",
    )
    assert {m.provenance for run in (third, fourth) for m in run.messages[:-1]} == {
        "recorded"
    }
    assert [
        (m.role, m.kind, [rendered_call(c) for c in m.tool_calls])
        for m in second.messages
    ] == [
        ("user", "human", []),
        ("assistant", "assistant", ["bash(command=cat fees.json | head -n 20)"]),
        ("tool", "tool_result", []),
    ]
    assert second.messages[2].text == "cat: fees.json: No such file or directory"
    assert (first.task_kind, first.language, first.verifiable, first.repository) == (
        "data analysis",
        "unknown",
        True,
        None,
    )


@pytest.mark.parametrize(
    ("reward", "resolved"),
    [(1.0, True), (1, True), (0.0, False), (0.5, False)],
    ids=["one point zero", "one", "zero", "a half"],
)
def test_the_record_s_reward_decides_resolved(
    reward: float, resolved: bool, tmp_path: Path
) -> None:
    """Resolved is the reward being the full reward, as a float or a whole number."""

    location = location_of(PINNED, "wmo-dabstep", tmp_path)
    changed(location, with_record(dabstep.FINAL_ANSWER, "an answer"))
    changed(location, with_record(dabstep.REWARD, reward))

    assert [run.resolved for run in read_whole(location)] == [
        True,
        resolved,
        True,
        False,
    ]


@pytest.mark.parametrize(
    ("run_id", "task"),
    [
        ("dab-train-12-example-run-1", "dab-train-12"),
        ("dab-test-3", "dab-test-3"),
        ("example-dab-test-3-run-2", "dab-test-3"),
    ],
    ids=["a train id with a suffix", "a bare test id", "a test id inside a longer id"],
)
def test_the_task_is_the_task_id_found_inside_the_run_id(
    run_id: str, task: str, tmp_path: Path
) -> None:
    """Reruns of one task share its id inside their run ids, so the task is that id wherever it sits, train or test."""

    location = location_of(PINNED, "wmo-dabstep", tmp_path)
    changed(location, with_record(dabstep.RUN_ID, run_id))

    assert [run.task for run in read_whole(location)][:2] == ["dab-train-1", task]


@pytest.mark.parametrize(
    ("answer", "placement"),
    [
        ("cat: fees.json: No such file or directory", "last_tool_output"),
        ("fees.json", "in_a_tool_output"),
        ("5411", "nowhere"),
    ],
    ids=["the last output whole", "inside the output", "nowhere"],
)
def test_a_final_answer_closes_the_run_as_a_rebuilt_assistant_turn_with_its_placement(
    answer: str, placement: str, tmp_path: Path
) -> None:
    """A record holding a final answer string is a run that ended by its own step, closed by that text as an assistant turn carrying the rebuilt word and no call.

    The placement notes whether the text equals the last tool output, sits inside one, or is
    nowhere in the trace; an empty answer is refused among the refusal cases, never a turn.
    """

    location = location_of(PINNED, "wmo-dabstep", tmp_path)
    changed(location, with_record(dabstep.FINAL_ANSWER, answer))

    run = read_whole(location)[1]
    closing = run.messages[-1]

    assert (run.ended, run.answer_placement, len(run.messages)) == (True, placement, 4)
    assert (closing.role, closing.kind, closing.provenance, closing.text) == (
        "assistant",
        "assistant",
        "rebuilt",
        answer,
    )
    assert closing.tool_calls == []
    assert {m.provenance for m in run.messages[:-1]} == {"recorded"}


def test_a_record_without_a_final_answer_and_without_credit_is_unfinished_and_gains_no_turn(
    tmp_path: Path,
) -> None:
    """The run's end marker is the key's presence: a record with a zero reward and no answer is a run that did not end by its own step, keeps its last tool result as its last turn and notes no placement, as the second hand-written trace shows.

    Credit without an answer is contradictory and refused among the refusal cases.
    """

    location = location_of(PINNED, "wmo-dabstep", tmp_path)

    run = read_whole(location)[1]

    assert (run.ended, run.answer_placement, len(run.messages)) == (False, None, 3)
    assert (run.messages[-1].role, run.messages[-1].provenance) == ("tool", "recorded")


@pytest.mark.parametrize(
    "name",
    ["example-org/example-model-a", "example-model-a:latest", "us.example.model-4.7"],
    ids=["org and name", "name and tag", "dotted name"],
)
def test_a_model_name_in_the_hub_s_form_is_the_session_model(
    name: str, tmp_path: Path
) -> None:
    """A model name as the hub writes one, org/name, name:tag or a dotted name, written in the record and on the chat span alike, is the run's session model as given."""

    location = location_of(PINNED, "wmo-dabstep", tmp_path)
    changed(location, with_record(dabstep.MODEL, name))
    changed(location, with_attribute(0, otel_genai.REQUEST_MODEL, name))

    assert read_whole(location)[1].session_model == name


@pytest.mark.parametrize(
    "path",
    [
        "/opt/example/models/sample",
        "models\\sample",
        "../models/sample",
        "C:\\models\\sample",
        "C:example.gguf",
        "d:example.bin",
        "example model",
        "x",
    ],
    ids=[
        "an absolute path",
        "a backslash path",
        "a dot-dot path",
        "a drive-absolute path",
        "a drive-relative path",
        "a lower-case drive-relative path",
        "a name with whitespace",
        "a one-character name",
    ],
)
def test_a_path_as_the_model_is_refused_by_the_span_and_never_published(
    path: str, tmp_path: Path
) -> None:
    """A path written as the model in the record and on every chat span, which the equality check alone would pass through to the published session model, is refused by the span's position and kind, the value absent from the line.

    A drive-relative path, one letter and a colon, is no name:tag, since every hub name is two
    characters or more.
    """

    location = location_of(PINNED, "wmo-dabstep", tmp_path)
    changed(location, with_record(dabstep.MODEL, path))
    changed(location, with_attribute(0, otel_genai.REQUEST_MODEL, path))

    with pytest.raises(RowShapeError) as refused:
        read_whole(location)

    assert str(refused.value) == "wmo-dabstep: row 2 span 1: model is no model name"
    assert path not in str(refused.value)


@pytest.mark.parametrize(
    "path",
    ["C:\\models\\sample", "C:example.gguf"],
    ids=["a drive-absolute path", "a drive-relative path"],
)
def test_a_drive_path_as_the_model_is_the_row_s_problem_through_the_survey_and_reaches_no_output(
    path: str, tmp_path: Path
) -> None:
    """Through the survey a drive path as the model, absolute or relative, is the row's: an empty run at its position whose one problem names the span and the kind, no session model on it, the three traces beside it surveyed as before.

    The path is in none of the six outputs, in its JSON spelling either. The positive control for
    the outputs' silence is the other traces' model names in them.
    """

    options = options_of(PINNED, "wmo-dabstep", tmp_path)
    location = Path(options.source.entries[0].path)
    changed(location, with_record(dabstep.MODEL, path))
    changed(location, with_attribute(0, otel_genai.REQUEST_MODEL, path))

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    (unread,) = [s for s in summaries if s.source_id == "group 0 row 1"]
    assert (funnel.runs_in, funnel.after["complete"]) == (4, 3)
    assert funnel.problems == {"row 2 span 1: model is no model name": 1}
    assert (unread.turns, unread.task_kind, unread.session_model, unread.problems) == (
        0,
        UNREAD_KIND,
        None,
        ("row 2 span 1: model is no model name",),
    )
    assert [s.source_id for s in summaries if s is not unread] == [
        FIRST,
        THIRD,
        FOURTH,
    ]
    written = "".join(
        (options.out / name).read_text(encoding="utf-8") for name in OUTPUTS
    )
    assert {s.session_model for s in summaries} == {
        None,
        "example-model-a",
        "example-model-b",
    }
    assert "example-model-b" in written
    assert path not in written
    assert json.dumps(path)[1:-1] not in written
    assert BROKEN not in written


@pytest.mark.parametrize(
    ("change", "line"),
    [
        (
            with_attribute(0, dabstep.METADATA),
            "row 2: the first chat span has no wmh.trace.metadata",
        ),
        (
            with_attribute(0, dabstep.METADATA, PLANTED),
            "row 2 wmh.trace.metadata: malformed JSON",
        ),
        (
            with_attribute(0, dabstep.METADATA, "[1]"),
            "row 2 wmh.trace.metadata is list, not dict",
        ),
        (with_record(dabstep.MODEL), "row 2 has no model"),
        (with_record(dabstep.MODEL, None), "row 2 has no model"),
        (with_record(dabstep.MODEL, " "), "row 2 has an empty model"),
        (with_record(dabstep.MODEL, 7), "row 2: model is int, not str"),
        (with_record(dabstep.REWARD), "row 2 has no reward"),
        (with_record(dabstep.REWARD, None), "row 2 has no reward"),
        (with_record(dabstep.REWARD, "1.0"), "row 2 reward is str, not a number"),
        (with_record(dabstep.REWARD, True), "row 2 reward is bool, not a number"),
        (with_record(dabstep.REWARD, 1.0), "row 2: a reward without a final answer"),
        (with_record(dabstep.REWARD, 0.5), "row 2: a reward without a final answer"),
        (with_record(dabstep.FINAL_ANSWER, ""), "row 2: final_answer is empty"),
        (with_record(dabstep.RUN_ID), "row 2 has no task_id"),
        (with_record(dabstep.RUN_ID, None), "row 2 has no task_id"),
        (with_record(dabstep.RUN_ID, PLANTED), "row 2: task_id names no task"),
        (with_record(dabstep.RUN_ID, PLANTED_PATH), "row 2: task_id names no task"),
        (
            with_record(dabstep.FINAL_ANSWER, None),
            "row 2 final_answer is NoneType, not str",
        ),
        (
            with_record(dabstep.FINAL_ANSWER, 42),
            "row 2 final_answer is int, not str",
        ),
        (
            with_attribute(0, otel_genai.REQUEST_MODEL, "example-model-c"),
            "row 2 span 1: request model differs from the run's model",
        ),
        (
            with_attribute(0, otel_genai.REQUEST_MODEL, PLANTED),
            "row 2 span 1: model is no model name",
        ),
        (
            with_attribute(0, otel_genai.REQUEST_MODEL),
            "row 2 span 1 has no gen_ai.request.model",
        ),
        (
            with_record(dabstep.MODEL, "example-model-c"),
            "row 2 span 1: request model differs from the run's model",
        ),
        (
            with_attribute(0, otel_genai.OPERATION, PLANTED),
            "row 2 span 1: operation is none of chat, execute_tool",
        ),
        (
            with_attribute(0, otel_genai.OPERATION, otel_genai.EXECUTE_TOOL),
            "row 2 has no chat span",
        ),
        (
            with_attribute(0, otel_genai.TOOL_ARGUMENTS),
            "row 2 span 1: a tool call without arguments",
        ),
        (
            with_attribute(1, otel_genai.TOOL_MESSAGE),
            "row 2 span 2: an execute_tool span without a tool message",
        ),
        (
            with_field(0, "attributes", PLANTED),
            "row 2 span 1 attributes is str, not list",
        ),
        (
            with_entry(
                0, 2, {"key": "gen_ai.request.model", "value": {"intValue": "3"}}
            ),
            "row 2 span 1 attribute 2 holds no stringValue",
        ),
        (
            with_entry(
                0, 7, {"key": otel_genai.TOOL_NAME, "value": {"stringValue": "bash"}}
            ),
            "row 2 span 1 attribute 7 repeats a key",
        ),
    ],
    ids=[
        "a first chat span without the record",
        "a record that is no JSON",
        "a record of another kind",
        "a record without a model",
        "a record with a null model",
        "a record with a blank model",
        "a model of another kind",
        "a record without a reward",
        "a record with a null reward",
        "a reward spelled as text",
        "a reward that is a flag",
        "the full reward and no final answer",
        "a partial reward and no final answer",
        "an empty final answer",
        "a record without a run id",
        "a record with a null run id",
        "a run id holding no task id",
        "a run id that is a planted path",
        "a null final answer",
        "a final answer of another kind",
        "a chat span asking another model",
        "a chat span asking a model that is no name",
        "a chat span asking no model",
        "a record naming a model no chat span asked",
        "a span of another operation",
        "a trace without a chat span",
        "a tool call without arguments",
        "a tool span without a message",
        "attributes that are no list",
        "an attribute holding no string",
        "an attribute repeating a key",
    ],
)
def test_a_trace_outside_its_shape_is_refused_by_the_row_s_position_never_by_id_path_or_word(
    change: Change, line: str, tmp_path: Path
) -> None:
    """Each refusal is one line naming the source, the row's position and the field or span with its kind, carrying neither the trace id, nor the tree's path, nor the sentence or the path the file planted.

    An absent record field and a null one are refused alike.
    """

    location = location_of(PINNED, "wmo-dabstep", tmp_path)
    changed(location, change)

    with pytest.raises(
        ValueError, match=f"^{re.escape(f'wmo-dabstep: {line}')}$"
    ) as refused:
        read_whole(location)

    said = str(refused.value)
    assert PLANTED not in said
    assert PLANTED_PATH not in said
    assert BROKEN not in said
    assert str(location) not in said


def test_a_line_that_is_no_span_is_refused_by_its_number_alone_before_any_trace_is_read(
    tmp_path: Path,
) -> None:
    """The plan reads every line to group the traces, so a line that is no JSON ends the plan as the house shape class, naming the line's number, never the file, a stored value, the parser's words nor the line's text, before a row exists to name."""

    location = location_of(PINNED, "wmo-dabstep", tmp_path)
    path = location / dabstep.TRACES
    lines = path.read_text(encoding="utf-8").split("\n")
    lines[1] = PLANTED
    path.write_text("\n".join(lines), encoding="utf-8")

    with pytest.raises(RowShapeError) as refused:
        dabstep.groups_of(
            reading(PINNED, folders=[str(location)]), str(location), otel_genai.COLUMNS
        )

    assert str(refused.value) == "line 2: malformed JSON"
    assert str(path) not in str(refused.value)


def test_the_skip_rules_name_the_two_prefixes_and_the_read_opens_the_span_file_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under the registry's declaration neither file beneath models/ or datafiles/ is admitted and the span file is; the whole read opens the span file and nothing else, the two decoys staged beside it untouched."""

    location = location_of(PINNED, "wmo-dabstep", tmp_path)
    source = replace(SOURCES[dabstep.NAME], entries=(FolderEntry(path=str(location)),))
    opened: list[str] = []
    original = Boundary.opened

    def recording(self: Boundary, path: str) -> object:
        opened.append(path)
        return original(self, path)

    monkeypatch.setattr(Boundary, "opened", recording)

    boundary = Boundary.of(source)
    admitted = [
        boundary.admits(f"{location}/{name}", True)
        for name in (*SKIPPED, dabstep.TRACES)
    ]
    runs = read_whole(location, boundary)

    assert all((location / name).is_file() for name in SKIPPED)
    assert admitted == [False, False, True]
    assert [run.source_id for run in runs] == [FIRST, BROKEN, THIRD, FOURTH]
    assert set(opened) == {f"{location}/{dabstep.TRACES}"}


def test_a_declaration_skipping_the_span_file_is_refused_at_the_boundary(
    tmp_path: Path,
) -> None:
    """The reader opens the span file through the declaration's door, as every reader does: a registry skipping the one file it reads is refused by the kind alone, the file never opened and never named."""

    location = location_of(PINNED, "wmo-dabstep", tmp_path)
    source = declared(
        replace(SOURCES[dabstep.NAME], entries=(FolderEntry(path=str(location)),)),
        skip_files=(dabstep.TRACES,),
    )

    with pytest.raises(OSError) as refused:
        dabstep.groups_of(Boundary.of(source), str(location), otel_genai.COLUMNS)

    assert str(refused.value) == OUTSIDE_DECLARED
    assert str(location) not in str(refused.value)


def test_a_ticket_flipped_to_a_folder_is_refused_when_the_reader_opens_the_span_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kind a worker admits its ticket as holds for every read of the path.

    The span file's ticket with its kind flipped to a folder is re-admitted as one under the
    folder entry, and the reader's open of the same path as a file is then refused by the row's
    position and the kind, the file never opened; the plan's own ticket reads the four traces.
    """

    options = options_of(PINNED, "wmo-dabstep", tmp_path)
    (work,) = works_of(options, ())[0]
    opened: list[str] = []
    original = hub.opened

    def recording(location: str) -> object:
        opened.append(location)
        return original(location)

    monkeypatch.setattr(hub, "opened", recording)

    assert work.ticket.regular is True
    with pytest.raises(OSError) as refused:
        read_group(replace(work, ticket=replace(work.ticket, regular=False)))

    assert str(refused.value) == f"group 0 row 0: {FOLDER_OPENED}"
    assert opened == []
    assert [s.source_id for s in read_group(work).summaries] == [
        FIRST,
        BROKEN,
        THIRD,
        FOURTH,
    ]
    assert opened == [work.ticket.path]


def test_the_survey_records_the_skip_rules_the_placement_counts_and_keeps_the_closed_runs(
    tmp_path: Path,
) -> None:
    """funnel.json carries the registry's declaration as the provenance of what was read, the two prefixes skipped, and the three placement counts over the runs an answer closed.

    The complete filter keeps those three runs, since each ends on a non-blank assistant report
    with no call.
    """

    options = options_of(PINNED, "wmo-dabstep", tmp_path)

    funnel = survey(options)

    assert funnel.declared == Declared(
        subsets=[], field_filters={}, skip_files=["models/", "datafiles/"], model=None
    )
    assert (funnel.runs_in, funnel.registry) == (4, "public")
    assert funnel.answer_placements == {
        "last_tool_output": 1,
        "in_a_tool_output": 1,
        "nowhere": 1,
    }
    assert funnel.after["complete"] == 3

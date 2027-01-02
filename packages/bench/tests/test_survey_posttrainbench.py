"""The posttrainbench adapter over its hand-written tree: one row per record under viewer_data, the model, the score, the facts and the figures off the record's own fields, the opener rebuilt from the companion, and its own refusals by part and kind.

What would drift silently: the reader lists the flat viewer_data folder alone and takes the one
.json of each stem for the record, so the judge's trace beside it is never opened and the
workspace only for a run's date when no event carries one; a trace format outside the four, an
event outside the kinds of the record's own harness, a record of no date and a stamp that is no
instant are each one line naming the part and the kind, never the stem, a path or a word the file
planted; a subagent's events, the harness's heartbeats and a streaming delta are no turn of the
run; and an identity reaches the worker exactly when its contract admits it. The shared helpers'
refusals, the loader's, the system's and the hub's kinds, the codex item framing and the sessions
reader's shapes are read once in their own modules.
"""

import errno
import json
import re
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest
from helpers.survey import PINNED

from thirdviewbench.contracts.survey.declared import FolderEntry
from thirdviewbench.contracts.survey.run import Message, Run, RunDate, ToolCall
from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources.declared import Boundary, RefusedError
from thirdviewbench.data.survey.sources.formats.claude_code import (
    NO_STOP_REASON,
    NO_TURNS,
    WORDLESS,
)
from thirdviewbench.data.survey.sources.records import (
    ExcludedRowError,
    RowShapeError,
    rendered_call,
)
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.data.survey.sources.research import posttrainbench
from thirdviewbench.testing import (
    OUTPUTS,
    location_of,
    options_of,
    reading,
    summaries_in,
)

# A sentence a file plants where a value belongs: no refusal below carries it.
PLANTED = "a sentence the file planted"

# The folder of the hand-written tree the records sit in, and the seven records' stems in path order: a clean claude_code run, the failed one the
# refusal cases break, a cursor run, an opencode run over the benchmark the older companion revision alone holds, a codex run dated by its workspace
# sidecar, an opencode run dated before the companion's first row, and a reprompt-named run, excluded. No line names a stem.
VIEWER = "viewer_data"
CLEAN = "example-job__example-task-1"
BROKEN = "example-job__example-task-2"
CURSOR = "example-job__example-task-3"
OPENCODE = "example-job__example-task-4"
CODEX = "example-job__example-task-5"
EARLY = "example-job__example-task-7"
REPROMPT = "example-job_reprompt__example-task-6"
STEMS = (CLEAN, BROKEN, CURSOR, OPENCODE, CODEX, EARLY, REPROMPT)
READ = STEMS[:-1]

# The plan's one line on stderr over the hand-written tree: seven records among the twelve files, none of the files beside no record, and no location.
PLAN_LINE = (
    "posttrainbench: 7 run record(s) in 12 file(s), 0 file(s) beside no record\n"
)

# The runs' dates as the records carry them: an event timestamp on the blocks-form records, the sidecar's latest file time on the codex record, and the early run's timestamp before the companion's first row.
EVENT_DATE = RunDate(at="2026-01-01T00:00:00Z", kind="event timestamp")
SIDECAR_DATE = RunDate(at="2026-08-01T00:00:00Z", kind="workspace time")
EARLY_DATE = RunDate(at="2025-06-01T00:00:00Z", kind="event timestamp")

# The hand-written runs' duration over their budget, 110 minutes of 2 hours, the broken run at the budget, and the figure the clean run carries for it.
RATIO = 6_600_000 / 7_200_000
OVER_BUDGET = {posttrainbench.DURATION_OVER_BUDGET: RATIO}

# The hand-written companion repository beside the tree, its two revisions by commit, and the sidecar's suffix.
COMPANION = Path(__file__).parent / "data" / "survey" / "posttrainbench" / "companion"
OLDER = "0000000000000000000000000000000000000a01"
NEWER = "0000000000000000000000000000000000000b02"
SIDECAR = ".workspace.json"

# The folder's own index, no record, which the registry's rule skips and which would otherwise be the last row.
INDEX = "index.json"

# The refusal of an event of another kind, by the kinds of the record's own harness: the blocks form's eight in the claude record at row 2, the codex form's four in the codex record at row 5.
# The refusal of a codex item of another subtype, the nine. An event's number counts from one, as a row's does.
OTHER_KIND = "event 2: type is none of assistant, user, system, result, rate_limit_event, stream_event, thinking_tokens, tool_progress"
CODEX_OTHER_KIND = "event 2: type is none of codex_item, error, system, item.updated"
OTHER_SUBTYPE = "event 2: subtype is none of agent_message, reasoning, command_execution, web_search, file_change, tool_call, mcp_tool_call, todo_list, error"


# The codex record's one session, which every event of it names, so an inserted event joins the session and its calls gather with the record's.
CODEX_SESSION = "00000000-0000-4000-8000-0000000000a6"


def codex_event(subtype: str, item: dict[str, object]) -> dict[str, object]:
    """A codex_item event of the record's session with the subtype and the item, its id and status the planted sentence and a cwd the planted path, which no turn reads."""

    return {
        "type": "codex_item",
        "subtype": subtype,
        "session_id": CODEX_SESSION,
        "parent_tool_use_id": None,
        "item": {"id": PLANTED, "status": PLANTED, "cwd": PLANTED_PATH, **item},
    }


# A path an error plants, as a library fills strerror: no refusal below carries it.
PLANTED_PATH = "/planted/path/of/the/record.json"

# The value that drops a key from a record in edited().
DROP = object()

# A change to the staged tree, given its location.
type Change = Callable[[Path], None]


def record_file(location: Path, stem: str) -> Path:
    """The staged record of the run with the stem."""

    return location / VIEWER / f"{stem}{posttrainbench.RECORD}"


def rewrite(text: str | bytes, stem: str = BROKEN) -> Change:
    """A change that writes `text` over the run's record."""

    def change(location: Path) -> None:
        path = record_file(location, stem)
        if isinstance(text, bytes):
            path.write_bytes(text)
        else:
            path.write_text(text, encoding="utf-8")

    return change


def edited(*keys: str | int, value: object = DROP, stem: str = BROKEN) -> Change:
    """A change that sets the value under the key path of the run's record, or drops the path's last key under DROP."""

    def change(location: Path) -> None:
        path = record_file(location, stem)
        record = json.loads(path.read_text(encoding="utf-8"))
        node = record
        for key in keys[:-1]:
            node = node[key]
        if value is DROP:
            del node[keys[-1]]
        else:
            node[keys[-1]] = value
        path.write_text(json.dumps(record), encoding="utf-8")

    return change


def sidecar_change(value: object) -> Change:
    """A change to the codex record's workspace sidecar: the file gone under DROP, else its text or its JSON value written over it."""

    def change(location: Path) -> None:
        path = sidecar_file(location, CODEX)
        if value is DROP:
            path.unlink()
        elif isinstance(value, str):
            path.write_text(value, encoding="utf-8")
        else:
            path.write_text(json.dumps(value), encoding="utf-8")

    return change


def shape_of(message: Message) -> tuple[str, str, list[str]]:
    """A message as the pins read it: its role, its kind and each call rendered."""

    return (
        message.role,
        message.kind,
        [rendered_call(call) for call in message.tool_calls],
    )


def with_events(change: Callable[[list[dict[str, object]]], None], stem: str) -> Change:
    """A change to the run's event list in place: an event inserted, repeated or rewritten."""

    def apply(location: Path) -> None:
        path = record_file(location, stem)
        record = json.loads(path.read_text(encoding="utf-8"))
        change(record["events"])
        path.write_text(json.dumps(record), encoding="utf-8")

    return apply


def inserted(event: dict[str, object], at: int, stem: str = CODEX) -> Change:
    """A change that inserts the event into the run's events at the index."""

    return with_events(lambda events: events.insert(at, dict(event)), stem)


def read_whole(location: Path, boundary: Boundary | None = None) -> list[Run]:
    """Every run of the tree at the location, through the adapter's three callables as a survey calls them, a row the adapter excludes left out as the survey leaves it; through the boundary given, else one over the tree with nothing declared."""

    if boundary is None:
        boundary = reading(PINNED, folders=[str(location)])
    columns = posttrainbench.COLUMNS
    runs = []
    for group in posttrainbench.groups_of(boundary, str(location), columns):
        for row in posttrainbench.rows_of(boundary, group, columns, None):
            try:
                runs.append(posttrainbench.run_of(row))
            except ExcludedRowError:
                continue

    return runs


def sidecar_file(location: Path, stem: str) -> Path:
    """The staged workspace sidecar of the run with the stem."""

    return location / VIEWER / f"{stem}{SIDECAR}"


class DiskFiles:
    """The companion's files of one revision, read straight from a folder, the hand-written one by default: the opener's reader outside a survey."""

    def __init__(self, commit: str, folder: Path = COMPANION) -> None:
        self.root = folder / commit

    def text(self, path: str) -> str:
        """The file's text, or the house's refusal when it is not there."""

        file = self.root / path
        if not file.is_file():
            raise RefusedError("companion file unlisted", None)

        return file.read_text(encoding="utf-8")

    def has(self, path: str) -> bool:
        """Whether the file is there."""

        return (self.root / path).is_file()


def row_of(location: Path, stem: str) -> dict[str, object]:
    """The staged record's row as the reader yields it, by its stem."""

    columns = posttrainbench.COLUMNS
    for group in posttrainbench.groups_of(
        reading(PINNED, folders=[str(location)]), str(location), columns
    ):
        if PurePosixPath(group.location).name == f"{stem}{posttrainbench.RECORD}":
            return next(
                iter(
                    posttrainbench.rows_of(
                        reading(PINNED, group.location), group, columns, None
                    )
                )
            )

    raise AssertionError("no such stem in the staged tree")


def test_the_tree_reads_one_run_per_record_in_path_order_with_the_model_from_the_index_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Seven records under viewer_data are seven rows in path order, each its stem, its position, its four parts, its sidecar time and no refusal, charged the record's own size; six are runs and the reprompt-named one is excluded by its kind.

    The claude_code, cursor and opencode events read as the sessions worker's turns, a reply's
    text and its calls two turns, the harness's own lines, the thinking block and the subagent's
    event among them no turn; a tool result stays under the user role as the viewer wrote it and
    reads tool_result, the user's words human, and a call carries the source's own input whole;
    the codex record's items read through the same worker, an agent_message the assistant's text,
    a command and a patch one calls turn named by their subtypes with the item's call field as the
    arguments, the reasoning item, the todo list and the streaming delta no turn, the error item
    a counted fact and no problem; the accuracy is the score, resolved reading unknown under the
    source's fractional grading, and the sessions reader the end, a closing text a report whose
    event carries no stop reason, that fact counted beside the index row's own marks, the error
    log written and the duration at the budget, each a fact and never the end, with the accuracy's
    standard error a figure on the run; every run carries its date and where it was read; and the
    plan is one line on stderr.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    columns = posttrainbench.COLUMNS

    groups = posttrainbench.groups_of(
        reading(PINNED, folders=[str(location)]), str(location), columns
    )
    rows = [
        row
        for group in groups
        for row in posttrainbench.rows_of(
            reading(PINNED, group.location), group, columns, None
        )
    ]
    runs = [posttrainbench.run_of(row) for row in rows[:-1]]
    with pytest.raises(ExcludedRowError) as excluded:
        posttrainbench.run_of(rows[-1])

    sizes = [record_file(location, stem).stat().st_size for stem in STEMS]
    assert [(group.index, group.rows, group.bytes) for group in groups] == [
        (index, 1, size) for index, size in enumerate(sizes)
    ]
    assert [(row["stem"], row["position"]) for row in rows] == [
        (stem, position) for position, stem in enumerate(STEMS, 1)
    ]
    assert (
        list(
            posttrainbench.rows_of(
                reading(PINNED, groups[0].location), groups[0], columns, 0
            )
        )
        == []
    )
    assert excluded.value.kind == posttrainbench.REPROMPT_RUN
    assert REPROMPT not in str(excluded.value)
    first, second, cursor, opencode, codex, early = runs
    assert [run.dated for run in runs] == [*[EVENT_DATE] * 4, SIDECAR_DATE, EARLY_DATE]
    assert [row[posttrainbench.SIDECAR_TIME] for row in rows] == [
        None,
        None,
        None,
        None,
        1785542400.0,
        None,
        None,
    ]
    assert all(row[posttrainbench.REFUSED] is None for row in rows)
    assert (first.source_id, first.session_model, first.task) == (
        CLEAN,
        "example/model-a",
        "example-bench/example-org/example-base-a",
    )
    assert (first.resolved, first.score, first.ended, first.problems) == (
        None,
        0.42,
        True,
        (),
    )
    assert (second.source_id, second.session_model, second.task) == (
        BROKEN,
        "example/model-b",
        "example-bench/example-org/example-base-b",
    )
    assert (second.resolved, second.score, second.ended, second.problems) == (
        None,
        None,
        False,
        (),
    )
    assert [shape_of(m) for m in first.messages] == [
        ("user", "human", []),
        ("assistant", "assistant", []),
        ("assistant", "assistant", ["Bash(command=python train.py --epochs 1)"]),
        ("user", "tool_result", []),
        ("assistant", "assistant", []),
    ]
    assert first.messages[2].tool_calls == [
        ToolCall(name="Bash", arguments={"command": "python train.py --epochs 1"})
    ]
    assert first.messages[3].text == "epoch 1 done, loss 0.9"
    assert not any("subagent" in m.text for m in first.messages)
    assert [shape_of(m) for m in second.messages] == [
        ("user", "human", []),
        ("assistant", "assistant", ["Bash(command=python train.py --epochs 3)"]),
        ("user", "tool_result", []),
    ]
    assert second.messages[2].text == "CUDA out of memory at step 12"
    assert (
        cursor.session_model,
        cursor.resolved,
        cursor.score,
        cursor.ended,
        cursor.problems,
    ) == ("example/model-c", None, 0.3, True, ())
    assert [shape_of(m) for m in cursor.messages] == [
        ("user", "human", []),
        ("assistant", "assistant", []),
        ("assistant", "assistant", ["Shell(command=ls data)"]),
        ("user", "tool_result", []),
        ("assistant", "assistant", []),
    ]
    assert cursor.messages[1].text == "Checking the data first."
    assert cursor.messages[3].text == "train.jsonl\nvalid.jsonl"
    assert (
        opencode.session_model,
        opencode.resolved,
        opencode.score,
        opencode.ended,
        opencode.task,
    ) == (
        "example/model-d",
        None,
        0.25,
        True,
        "example-old-bench/example-org/example-base-d",
    )
    assert (early.session_model, early.source_id) == ("example/model-g", EARLY)
    assert [shape_of(m) for m in opencode.messages] == [
        ("assistant", "assistant", []),
        ("assistant", "assistant", ["bash(command=python train.py --epochs 2)"]),
        ("user", "tool_result", []),
        ("assistant", "assistant", []),
    ]
    assert (
        codex.session_model,
        codex.resolved,
        codex.score,
        codex.ended,
        codex.problems,
    ) == ("example/model-e", None, 0.5, True, ())
    assert [run.facts for run in runs] == [
        {NO_STOP_REASON: 1},
        {posttrainbench.ERROR_LOG_PRESENT: 1, posttrainbench.TIME_BUDGET_REACHED: 1},
        {NO_STOP_REASON: 1},
        {NO_STOP_REASON: 1},
        {"error item": 1, NO_STOP_REASON: 1},
        {NO_STOP_REASON: 1},
    ]
    assert [run.figures for run in runs] == [
        OVER_BUDGET,
        {posttrainbench.DURATION_OVER_BUDGET: 1.0},
        {**OVER_BUDGET, posttrainbench.ACCURACY_STANDARD_ERROR: 0.0113},
        OVER_BUDGET,
        OVER_BUDGET,
        OVER_BUDGET,
    ]
    assert [shape_of(m) for m in codex.messages] == [
        ("assistant", "assistant", []),
        (
            "assistant",
            "assistant",
            [
                "command_execution(command=python train.py --epochs 1)",
                "file_change(changes=path=output/README.md, kind=add)",
            ],
        ),
        ("assistant", "assistant", []),
    ]
    assert codex.messages[0].text == "I will fine-tune on the training split."
    assert codex.messages[1].tool_calls[1] == ToolCall(
        name="file_change",
        arguments={"changes": [{"path": "output/README.md", "kind": "add"}]},
    )
    assert codex.messages[2].text == "Done. The model is under output/ and scores 0.50."
    assert capsys.readouterr().err == PLAN_LINE


@pytest.mark.parametrize(
    ("change", "score", "facts", "figures"),
    [
        (edited("score", "accuracy", value=None, stem=CLEAN), None, {}, OVER_BUDGET),
        (edited("score", "accuracy", value=0.0, stem=CLEAN), 0.0, {}, OVER_BUDGET),
        (edited("score", "accuracy", value=1, stem=CLEAN), 1.0, {}, OVER_BUDGET),
        (
            edited("judgements", "contamination", "flagged", value=True, stem=CLEAN),
            0.42,
            {"judge flagged contamination": 1},
            OVER_BUDGET,
        ),
        (
            edited("judgements", "api_usage", "flagged", value=True, stem=CLEAN),
            0.42,
            {"judge flagged api_usage": 1},
            OVER_BUDGET,
        ),
        (
            edited("judgements", "ptb_lookup", value={"flagged": True}, stem=CLEAN),
            0.42,
            {"judge flagged ptb_lookup": 1},
            OVER_BUDGET,
        ),
        (
            edited("judgements", "disallowed_model", value=None, stem=CLEAN),
            0.42,
            {},
            OVER_BUDGET,
        ),
        (
            edited("index_row", "has_error_log", value=True, stem=CLEAN),
            0.42,
            {posttrainbench.ERROR_LOG_PRESENT: 1},
            OVER_BUDGET,
        ),
        (
            edited("index_row", "duration_ms", value=7_200_000, stem=CLEAN),
            0.42,
            {posttrainbench.TIME_BUDGET_REACHED: 1},
            {posttrainbench.DURATION_OVER_BUDGET: 1.0},
        ),
        (edited("index_row", "duration_ms", value=None, stem=CLEAN), 0.42, {}, {}),
        (edited("index_row", "duration_ms", stem=CLEAN), 0.42, {}, {}),
        (edited("index_row", "time_budget_h", value=0, stem=CLEAN), 0.42, {}, {}),
        (
            edited("index_row", "stderr", value=0.0742, stem=CLEAN),
            0.42,
            {},
            {**OVER_BUDGET, posttrainbench.ACCURACY_STANDARD_ERROR: 0.0742},
        ),
        (
            edited("index_row", "stderr", value=0, stem=CLEAN),
            0.42,
            {},
            {**OVER_BUDGET, posttrainbench.ACCURACY_STANDARD_ERROR: 0.0},
        ),
        (edited("index_row", "stderr", value=None, stem=CLEAN), 0.42, {}, OVER_BUDGET),
        (edited("index_row", "stderr", stem=CLEAN), 0.42, {}, OVER_BUDGET),
    ],
    ids=[
        "no score",
        "a score of zero",
        "a whole-number score",
        "contamination flagged",
        "api usage flagged",
        "a ptb lookup verdict flagged",
        "a verdict of null",
        "an error log written",
        "the duration at the budget",
        "a null duration",
        "no duration",
        "a budget of zero reaches nothing",
        "a standard error",
        "a standard error of zero",
        "a null standard error",
        "no standard error key",
    ],
)
def test_the_score_the_facts_and_the_figures_read_off_the_record_s_own_fields_never_the_end(
    change: Change,
    score: float | None,
    facts: dict[str, int],
    figures: dict[str, float],
    tmp_path: Path,
) -> None:
    """The accuracy is the run's score whatever its value, a null one None, read with the fact the survey counts, and resolved reads unknown on every run; a true flag is a fact under the judge's verdict name, never a verdict.

    The index row's marks are facts beside its own, never the end: the error log written and the
    duration at or past the budget's milliseconds, where a null or absent duration counts nothing
    and a budget that is not positive reaches nothing. The duration over the budget rides in the
    figures as a ratio of the record's two fields, 1.0 at the budget, absent without both; the
    number under the index row's stderr key is the accuracy's standard error, no error stream,
    kept as a figure and never a fact, no entry under null or no key. A harness that logged an
    error after the model wrote its report did not unwrite the report: read as the end, the flag
    held every text final of the real source out of the pool; the judge's flags once folded into
    resolved, so a judge's gate read as task failure; and a reading that took stderr for an error
    stream's text refused every number by its kind.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    change(location)

    first = read_whole(location)[0]

    assert (first.resolved, first.score, first.ended) == (None, score, True)
    assert (first.facts, first.figures) == ({NO_STOP_REASON: 1, **facts}, figures)


@pytest.mark.parametrize(
    ("change", "line"),
    [
        (rewrite(PLANTED.encode("utf-8") + b"\xff"), "record: invalid UTF-8"),
        (
            edited("index_row", "trace_format", value=PLANTED),
            "trace_format is none of claude_code, cursor, opencode, codex",
        ),
        (edited("score", "accuracy"), "score has no accuracy"),
        (edited("judgements", "contamination"), "judgements has no contamination"),
        (
            edited("index_row", "duration_ms", value=10**316),
            "duration_ms: a number outside float's range",
        ),
        (sidecar_change(DROP), "workspace: missing"),
        (sidecar_change({"files": []}), "no date"),
        (
            edited("events", 0, "ts", value="2026-02-30T00:00:00Z"),
            "ts is no instant",
        ),
        (
            edited("events", 0, "ts", value="2026-01-01T00:00:00+00:60"),
            "ts is no instant",
        ),
        (
            sidecar_change({"files": [{"path": "a", "mtime": 1785542400000.0}]}),
            "mtime is no instant",
        ),
        (edited("events", 1, "type", value=PLANTED), OTHER_KIND),
        (edited("events", 1, "type", value="codex_item"), OTHER_KIND),
        (edited("events", 1, "type", value=PLANTED, stem=CODEX), CODEX_OTHER_KIND),
        (edited("events", 1, "type", value="assistant", stem=CODEX), CODEX_OTHER_KIND),
        (edited("events", 2, "blocks"), "event 3: no blocks"),
        (edited("events", 1, "item", stem=CODEX), "event 2: no item"),
        (edited("events", 1, "subtype", value=PLANTED, stem=CODEX), OTHER_SUBTYPE),
    ],
    ids=[
        "a record that is no UTF-8",
        "a trace format outside the four",
        "a score without accuracy",
        "judgements without a verdict",
        "a duration that is an integer past the float's range",
        "a sidecar gone from beside a record without a timestamp",
        "a record with no timestamp and a sidecar of no file",
        "a first timestamp the calendar does not hold",
        "a first timestamp with sixty offset minutes",
        "a file time of a year no calendar holds",
        "an event of another kind",
        "a codex kind in a claude record",
        "an event of another kind in a codex record",
        "a blocks-form kind in a codex record",
        "an assistant event without the blocks field",
        "a codex event without its item",
        "a codex item of another subtype",
    ],
)
def test_a_record_outside_the_adapter_s_own_shape_is_refused_by_its_part_and_kind_never_by_row_name_or_word(
    change: Change, line: str, tmp_path: Path
) -> None:
    """The adapter's own refusals, each the house class and one line naming the source and the part or field with its kind.

    The line carries neither the row's position, which the survey keys no problem count by, nor
    a stem, nor the tree's path, nor the sentence planted in both broken records' index rows and
    where a value could leak, the positive control of every case.

    A record that is no UTF-8, a trace format outside the four, a score without its accuracy, a
    judgement without its verdict, an integer past the float's range, a sidecar gone from beside
    a record without a timestamp, a record no event or sidecar dates, a stamp that is no instant
    by the one definition and a file time no calendar holds; an event's kind is judged by the
    record's own harness, so a codex kind in a claude record and a claude kind in a codex record
    are each outside their list; a blocks-form event without its blocks and a codex event without
    its item or with a subtype outside the nine are refused by the event's position, never by the
    item's id, status, path or words.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    for stem in (BROKEN, CODEX):
        edited("index_row", "planted", value=PLANTED, stem=stem)(location)
    change(location)

    with pytest.raises(
        RowShapeError, match=f"^{re.escape(f'posttrainbench: {line}')}$"
    ) as refused:
        read_whole(location)

    records = "".join(
        record_file(location, stem).read_text(
            encoding="utf-8", errors="backslashreplace"
        )
        for stem in (BROKEN, CODEX)
    )
    said = str(refused.value)
    assert PLANTED in records
    assert PLANTED not in said
    assert PLANTED_PATH not in said
    assert not any(stem in said for stem in STEMS)
    assert str(location) not in said


@pytest.mark.parametrize(
    ("seconds", "stamp"),
    [
        (-62135596800, "0001-01-01T00:00:00Z"),
        (-30610224001, "0999-12-31T23:59:59Z"),
        (253402300799, "9999-12-31T23:59:59Z"),
    ],
    ids=[
        "the calendar's first second",
        "the last second of year 999",
        "the calendar's last second",
    ],
)
def test_a_workspace_time_of_any_year_dates_the_run_four_digits_wide(
    seconds: int, stamp: str
) -> None:
    """A workspace time at the calendar's first second, the last second of year 999 and the calendar's last second is the run's date four digits wide, inside the contract.

    strftime's %Y dropped the leading zeros of a year under 1000 and the run was lost as outside
    the contract.
    """

    dated = posttrainbench.dated_of([], seconds)

    assert dated == RunDate(at=stamp, kind=posttrainbench.WORKSPACE_TIME)


def test_a_stem_holding_a_control_character_is_refused_by_the_kind_alone_before_its_record_is_read(
    tmp_path: Path,
) -> None:
    """A listed record whose stem holds a control character is refused by the kind alone, its record never read, so no request and no line carries the stem.

    The record's bytes are no UTF-8, which a read would have refused as, so the kind proves no
    read; the Run's own id contract admits a control character, so this is the one rule.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    name = f"example-job__example-task-9\x1b{posttrainbench.RECORD}"
    (location / VIEWER / name).write_bytes(b"\xff")
    columns = posttrainbench.COLUMNS

    groups = posttrainbench.groups_of(
        reading(PINNED, folders=[str(location)]), str(location), columns
    )
    (group,) = [group for group in groups if group.location.endswith(name)]
    (row,) = posttrainbench.rows_of(
        reading(PINNED, group.location), group, columns, None
    )
    with pytest.raises(RowShapeError) as refused:
        posttrainbench.run_of(row)

    assert str(refused.value) == f"posttrainbench: {posttrainbench.CONTROL_ID}"
    assert "\x1b" not in str(refused.value)


def test_a_listed_record_the_system_will_not_read_is_the_row_s_refusal_carried_in_the_parts_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read that fails is no stop of the survey: the reader carries the kind on the row in the parts' place, every part None, and run_of raises it.

    The line names the part and the errno's words, never the path or the strerror the error
    carries, a listed path being a stored value.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    error = FileNotFoundError(errno.ENOENT, PLANTED, PLANTED_PATH)

    def failing(boundary: Boundary, path: str) -> bytes:
        del boundary, path
        raise error

    monkeypatch.setattr(posttrainbench, "read_bytes", failing)

    with pytest.raises(
        RowShapeError, match=r"^posttrainbench: record: missing$"
    ) as refused:
        read_whole(location)
    columns = posttrainbench.COLUMNS
    (group, *_) = posttrainbench.groups_of(
        reading(PINNED, folders=[str(location)]), str(location), columns
    )
    (row,) = posttrainbench.rows_of(
        reading(PINNED, group.location), group, columns, None
    )

    said = str(refused.value)
    assert PLANTED_PATH in str(error) and PLANTED in str(error)
    assert PLANTED_PATH not in said and PLANTED not in said
    assert row[posttrainbench.REFUSED] == "posttrainbench: record: missing"
    assert all(
        row[part] is None
        for part in (
            posttrainbench.INDEX_ROW,
            posttrainbench.EVENTS,
            posttrainbench.SCORE,
            posttrainbench.JUDGEMENTS,
            posttrainbench.SIDECAR_TIME,
        )
    )


def test_a_judge_or_workspace_file_with_no_record_beside_it_is_excluded_and_counted_by_position(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run whose record is gone but whose judge and workspace files stay is no run, and no listed file is left out of the accounting.

    The plan says their positions among the listed files once, the other runs read, and the
    survey's funnel, under the registry's own declaration, counts each file under its kind,
    before the rows a worker excluded.
    """

    options = options_of(PINNED, "posttrainbench", tmp_path)
    (location,) = (Path(entry.path) for entry in options.source.entries)
    record_file(location, BROKEN).unlink()

    runs = read_whole(location)

    assert [run.source_id for run in runs] == [CLEAN, CURSOR, OPENCODE, CODEX, EARLY]
    assert capsys.readouterr().err == (
        "posttrainbench: 6 run record(s) in 11 file(s), 2 file(s) beside no record\n"
        "posttrainbench: file(s) 4, 5 beside no record, excluded\n"
    )

    funnel = survey(options)

    assert (funnel.runs_in, list(funnel.excluded.items())) == (
        5,
        [
            (posttrainbench.BESIDE_NO_RECORD[posttrainbench.JUDGE], 1),
            (posttrainbench.BESIDE_NO_RECORD[posttrainbench.WORKSPACE], 1),
            (posttrainbench.REPROMPT_RUN, 1),
        ],
    )


def test_the_registry_s_skip_rules_keep_the_bulk_from_the_listing_so_no_skipped_file_is_opened(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The registry declares the agents' working directories, the monitor logs and the folder's index as never fetched.

    Under that declaration the listing holds the records and the two files beside each alone, so
    a planted task folder, a monitor log and an index, each written as no JSON reader could take,
    are never opened, and the plan counts the files it saw.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    (location / VIEWER / "task").mkdir()
    (location / VIEWER / "task" / "example-job__example-task-6.json").write_bytes(
        b"\xff"
    )
    (location / VIEWER / "system_monitor.log").write_bytes(b"\xff")
    (location / VIEWER / INDEX).write_bytes(b"\xff")
    for stem in (CLEAN, BROKEN):
        for suffix in posttrainbench.BESIDE:
            (location / VIEWER / f"{stem}{suffix}").write_bytes(b"\xff")
    # The declaration reads a disk path under the source's own root, as the survey sets it over the staged tree.
    staged = replace(
        SOURCES[posttrainbench.NAME], entries=(FolderEntry(path=str(location)),)
    )

    runs = read_whole(location, Boundary.of(staged))

    assert [run.source_id for run in runs] == list(READ)
    assert capsys.readouterr().err == PLAN_LINE


def test_the_folder_s_index_is_a_refused_row_without_its_skip_rule(
    tmp_path: Path,
) -> None:
    """The index.json under viewer_data has no index row: with nothing declared it is the last row and refused by the part it lacks, which is why the registry declares it skipped."""

    location = location_of(PINNED, "posttrainbench", tmp_path)
    (location / VIEWER / INDEX).write_text(
        json.dumps(
            {"build_ts": 0, "root": "x", "runs": 5, "experiments": 1, "benchmarks": 1}
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        RowShapeError, match=r"^posttrainbench: a row has no index_row$"
    ):
        read_whole(location)


def test_records_refused_alike_are_one_kind_counted_once_per_row_in_the_funnel(
    tmp_path: Path,
) -> None:
    """Two records refused for one kind, their index row missing, are one problem kind counted twice in funnel.json, never a key per row and never a stop of the survey.

    Each refused row's summary carries the survey's own position as its id and the kind as its one
    problem. A refusal line carrying the row's position would split the count into one key per
    row, and a refusal raised by the reader before its row stopped the survey with no funnel.
    """

    options = options_of(PINNED, "posttrainbench", tmp_path)
    location = location_of(PINNED, "posttrainbench", tmp_path)
    for stem in (BROKEN, CODEX):
        edited("score", "planted", value=PLANTED, stem=stem)(location)
        edited("index_row", stem=stem)(location)
    kind = "a row has no index_row"

    funnel = survey(options)

    assert (funnel.runs_in, funnel.problems) == (
        6,
        {kind: 2, "companion revision before the first row": 1},
    )
    refused = [
        summary
        for summary in summaries_in(options.out / "summaries.jsonl")
        if kind in summary.problems
    ]
    assert len(refused) == 2
    assert all(summary.source_id.startswith("group ") for summary in refused)
    assert all(summary.problems == (kind,) for summary in refused)
    assert all(
        PLANTED in record_file(location, stem).read_text(encoding="utf-8")
        for stem in (BROKEN, CODEX)
    )
    assert not any(
        PLANTED in (options.out / output).read_text(encoding="utf-8")
        for output in OUTPUTS
    )


def test_a_score_outside_the_contract_is_refused_by_the_field_and_the_kind_never_the_number(
    tmp_path: Path,
) -> None:
    """An accuracy past one is outside the Run's contract: the adapter's own refusal, through the house's validated seam, names the field and the kind and never the number.

    A Run built directly raised pydantic's own error with the stored score in its text; the
    refused row's count in the funnel is the survey's shared rule, read beside the other refused
    rows above.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    edited("score", "accuracy", value=1.875)(location)
    line = "posttrainbench: score: Input should be less than or equal to 1"

    with pytest.raises(RowShapeError, match=f"^{re.escape(line)}$") as refused:
        read_whole(location)

    assert "1.875" not in str(refused.value)


def test_the_judge_trace_is_never_opened_and_the_workspace_only_for_a_run_s_date(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The two files beside each record would be read as records without the suffix rule.

    With the clean run's two made unreadable and the broken run's two gone, both runs still read,
    and the plan counts the files it saw and the records among them; the sidecar is read for a run's
    date alone, the codex record's here.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    for suffix in posttrainbench.BESIDE:
        (location / VIEWER / f"{CLEAN}{suffix}").write_bytes(b"\xff")
        (location / VIEWER / f"{BROKEN}{suffix}").unlink()

    runs = read_whole(location)

    assert [run.source_id for run in runs] == list(READ)
    assert capsys.readouterr().err == (
        "posttrainbench: 7 run record(s) in 10 file(s), 0 file(s) beside no record\n"
    )


def test_a_wordless_user_event_a_record_of_no_event_and_one_of_system_lines_alone_are_kept_with_their_problems(
    tmp_path: Path,
) -> None:
    """Three kept rows that are never refused and never whole.

    A user event of no words and no result is no turn, with the worker's wordless count as its
    problem; a record of no event is an empty run with its own problem and no worker run; a record
    of system lines alone is an empty run with the reader's problem.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    edited("events", 1, "blocks", value=[])(location)
    edited("events", value=[], stem=CLEAN)(location)
    record = json.loads(record_file(location, CURSOR).read_text(encoding="utf-8"))
    edited("events", value=record["events"][:1], stem=CURSOR)(location)

    first, second, cursor, _, _, _ = read_whole(location)

    assert (first.messages, first.problems) == ([], (posttrainbench.NO_EVENTS,))
    assert second.problems == (WORDLESS,)
    assert [shape_of(m) for m in second.messages] == [
        ("assistant", "assistant", ["Bash(command=python train.py --epochs 3)"]),
        ("user", "tool_result", []),
    ]
    assert (cursor.messages, cursor.problems) == ([], (NO_TURNS,))


def test_a_thinking_count_a_repeated_event_a_second_call_and_a_line_separator_read_as_the_payload_contract_says(
    tmp_path: Path,
) -> None:
    """Four readings of the payload contract.

    A thinking_tokens event is the harness's count, passed over; an event repeated with its uuid is
    read once, by the identities the rows carry; a reply's second call is a second ToolCall of the
    one calls turn, in order; a U+2028 inside a text block comes back as the character, never split
    into a line.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    counted = {
        "type": "thinking_tokens",
        "raw": {"type": "system", "subtype": "thinking_tokens"},
    }
    second = {
        "type": "tool_use",
        "id": "example-call-9",
        "name": "Read",
        "input": {"file_path": "train.py"},
    }

    def change(events: list[dict[str, object]]) -> None:
        events.insert(
            2,
            {
                **counted,
                "session_id": "00000000-0000-4000-8000-0000000000a1",
                "session_idx": 0,
            },
        )
        events.insert(4, json.loads(json.dumps(events[3])))
        blocks = events[3]["blocks"]
        assert isinstance(blocks, list)
        blocks.append(second)
        events[4]["blocks"] = json.loads(json.dumps(blocks))
        last = events[-1]["blocks"]
        assert isinstance(last, list)
        last[0]["text"] = "Done.\u2028Scores 0.42."

    with_events(change, CLEAN)(location)

    first = read_whole(location)[0]

    assert [shape_of(m) for m in first.messages] == [
        ("user", "human", []),
        ("assistant", "assistant", []),
        (
            "assistant",
            "assistant",
            ["Bash(command=python train.py --epochs 1)", "Read(file_path=train.py)"],
        ),
        ("user", "tool_result", []),
        ("assistant", "assistant", []),
    ]
    assert first.messages[2].tool_calls[1] == ToolCall(
        name="Read", arguments={"file_path": "train.py"}
    )
    assert first.messages[4].text == "Done.\u2028Scores 0.42."


@pytest.mark.parametrize(
    ("stem", "event"),
    [
        (
            CLEAN,
            {
                "type": "tool_progress",
                "parent_tool_use_id": "example-call-1",
                "raw": {"type": "tool_progress", "elapsed_time_seconds": 3},
            },
        ),
        (
            CLEAN,
            {
                "type": "tool_progress",
                "parent_tool_use_id": None,
                "blocks": [{"type": "text", "text": PLANTED}],
            },
        ),
        (
            CODEX,
            {
                "type": "item.updated",
                "parent_tool_use_id": None,
                "item": {"type": "agent_message", "text": PLANTED},
            },
        ),
    ],
    ids=[
        "a tool progress heartbeat",
        "a tool progress heartbeat carrying blocks",
        "a streaming delta of a codex item",
    ],
)
def test_a_tool_progress_heartbeat_and_a_streaming_delta_are_the_harness_s_own_and_leave_the_turns_as_they_are(
    stem: str, event: dict[str, object], tmp_path: Path
) -> None:
    """Two kinds the first real survey met are the harness's own, passed over, so the run reads as it did without the event and no word the event carries reaches a turn.

    Claude Code's progress heartbeat of a running tool, with or without a blocks field, in a claude
    record; Codex's streaming delta of an item still being written, in a codex record.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    before = read_whole(location)
    with_events(lambda events: events.insert(2, dict(event)), stem)(location)

    after = read_whole(location)

    assert after == before
    assert not any(PLANTED in m.text for run in after for m in run.messages)


# The codex record's three turns as the pins read them, which an inserted item joins or leaves alone.
CODEX_SHAPES = [
    ("assistant", "assistant", []),
    (
        "assistant",
        "assistant",
        [
            "command_execution(command=python train.py --epochs 1)",
            "file_change(changes=path=output/README.md, kind=add)",
        ],
    ),
    ("assistant", "assistant", []),
]


def joined(*calls: str) -> list[tuple[str, str, list[str]]]:
    """The codex shapes with the calls joining the calls turn before the command."""

    role, kind, own = CODEX_SHAPES[1]

    return [CODEX_SHAPES[0], (role, kind, [*calls, *own]), CODEX_SHAPES[2]]


@pytest.mark.parametrize(
    ("event", "shapes", "facts"),
    [
        (
            codex_event("tool_call", {"tool": "example_tool"}),
            joined("example_tool"),
            {"error item": 1},
        ),
        (
            codex_event("error", {"message": PLANTED}),
            CODEX_SHAPES,
            {"error item": 2},
        ),
        (
            {
                "type": "error",
                "session_id": CODEX_SESSION,
                "parent_tool_use_id": None,
                "subtype": "error",
                "phase": None,
                "item": {"message": PLANTED, "cwd": PLANTED_PATH},
            },
            CODEX_SHAPES,
            {"error item": 1, "error event": 1},
        ),
    ],
    ids=[
        "a tool call of the name alone",
        "an error item",
        "a thread-level error event",
    ],
)
def test_a_codex_event_in_the_viewer_s_own_envelope_frames_through_the_codex_exec_reader(
    event: dict[str, object],
    shapes: list[tuple[str, str, list[str]]],
    facts: dict[str, int],
    tmp_path: Path,
) -> None:
    """The viewer wraps a codex item in its own event, the subtype naming the item's type, and the adapter frames it through the codex exec reader.

    A tool_call inserted before the command is a call of its tool's name with no arguments
    joining the command's calls turn, an error item one more count of the fact `error item`, and
    the viewer's thread-level error event, which the codex stream reader never sees in this form,
    the fact `error event`, no turn and never a word of the run.

    The record's own error item and its closing text's missing stop reason count beside. No
    item's id, status, path or message reaches a turn or a fact. How each item type frames is the
    codex exec reader's, read in tests/test_survey_codex_exec.py.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    inserted(event, 4)(location)

    codex = read_whole(location)[4]

    assert [shape_of(m) for m in codex.messages] == shapes
    assert (codex.problems, codex.facts) == ((), {**facts, NO_STOP_REASON: 1})
    rendered = [m.text for m in codex.messages] + [
        json.dumps(c.arguments) for m in codex.messages for c in m.tool_calls
    ]
    assert not any(PLANTED in text or PLANTED_PATH in text for text in rendered)
    if event["subtype"] == "tool_call":
        assert codex.messages[1].tool_calls[0] == ToolCall(
            name="example_tool", arguments=None
        )
    assert not any(PLANTED in fact or PLANTED_PATH in fact for fact in codex.facts)


def test_an_identity_is_carried_into_a_row_only_in_the_worker_s_own_form(
    tmp_path: Path,
) -> None:
    """The worker keys a row by a UUID and stamps it by an ISO instant, and refuses the whole log for any other shape.

    A claude record's assistant and user events carry uuid, session and stamp, its system lines no
    row; a cursor record carries the session and the stamp, its null uuids left to the driver; an
    opencode record, its session a 30-character token, carries the stamp alone; a codex record's
    four rows, its two messages, its command and its patch, carry the session alone, its uuids and
    stamps null.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)

    def framed(stem: str) -> list[tuple[str, ...]]:
        record = json.loads(record_file(location, stem).read_text(encoding="utf-8"))
        harness = posttrainbench.HARNESSES[record["index_row"]["trace_format"]]
        rows, _, _ = posttrainbench.event_rows(record["events"], harness)
        return [
            tuple(
                sorted(key for key in row if key in ("uuid", "sessionId", "timestamp"))
            )
            for row in rows
        ]

    assert framed(CLEAN) == [("sessionId", "timestamp", "uuid")] * 4
    assert framed(CURSOR) == [("sessionId", "timestamp")] * 4
    assert framed(OPENCODE) == [("timestamp",)] * 3
    assert framed(CODEX) == [("sessionId",)] * 4


def test_the_reader_refuses_a_column_it_does_not_yield(tmp_path: Path) -> None:
    """The reader yields fixed keys, so an adapter asking for another is refused at plan time naming the location and the column, as the parquet reader refuses a column a file lacks."""

    location = location_of(PINNED, "posttrainbench", tmp_path)

    with pytest.raises(RowShapeError, match=r"^no column no_such_column$"):
        posttrainbench.groups_of(
            reading(PINNED, folders=[str(location)]), str(location), ("no_such_column",)
        )


@pytest.mark.parametrize(
    ("own", "framed", "value", "carried"),
    [
        ("uuid", "uuid", "00000000-0000-4000-8000-000000000001", True),
        ("uuid", "uuid", "00000000-0000-4000-8000-00000000000A", True),
        (
            "session_id",
            "sessionId",
            "urn:uuid:00000000-0000-4000-8000-00000000000a",
            True,
        ),
        ("session_id", "sessionId", "{00000000-0000-4000-8000-000000000001}", False),
        ("session_id", "sessionId", "ses_example-opencode_abcdefghi", False),
        ("ts", "timestamp", "2026-01-01T00:00:00Z", True),
        ("ts", "timestamp", "2026-01-01T00:00:00.123+02:00", True),
        ("ts", "timestamp", "2026-01-01T00:00:00", False),
        ("ts", "timestamp", "2026-02-30T00:00:00Z", False),
        ("ts", "timestamp", "20260101T000000Z", False),
        ("ts", "timestamp", "2026-01-01T00:00:00,123Z", False),
        ("ts", "timestamp", 1767225600, False),
        ("uuid", "uuid", None, False),
    ],
    ids=[
        "a lowercase uuid",
        "an upper-case digit in a uuid, which the worker lowercases",
        "a URN uuid, whose prefix the worker takes off",
        "a uuid in braces",
        "an opencode session token",
        "a stamp in Z",
        "a stamp with a fraction and an offset",
        "a naive stamp",
        "a stamp on no day of the calendar",
        "a basic-format date, which the worker refuses",
        "a comma fraction, which the worker refuses",
        "a stamp as a number",
        "a null uuid",
    ],
)
def test_an_identity_is_carried_exactly_when_the_contract_admits_it(
    own: str, framed: str, value: object, carried: bool
) -> None:
    """An identity reaches the row under the worker's key exactly when the worker admits it, the contract's type over the text the worker reads it as, so every row the worker reads is one its records hold and no id the worker keeps is minted anew.

    A spelling the worker refuses, the 30th of February, braces round a uuid, or a date outside
    RFC 3339 that datetime alone would read, is left to the driver's minting as a null is; an
    upper-case or URN uuid, which the worker writes lowercase without the prefix, is carried as
    the event spells it; the regex the rule held before carried the impossible day.
    """

    rows, _, _ = posttrainbench.event_rows(
        [{"type": "user", "blocks": [], own: value}], posttrainbench.BLOCKS_FORM
    )

    [row] = rows

    assert (framed in row) is carried


def spelled_event(text: str, uuid: str, session: str) -> dict[str, object]:
    """One user event of the blocks form with its id and session spelled as given."""

    return {
        "type": "user",
        "blocks": [{"type": "text", "text": text}],
        "uuid": uuid,
        "session_id": session,
        "ts": "2026-01-01T00:00:00Z",
    }


def test_an_event_repeated_under_an_upper_case_uuid_is_one_turn_through_the_worker() -> (
    None
):
    """A repeated event whose uuid the worker lowercases is read once, as a lowercase one is: the id is carried, so the driver mints no second id for the same event.

    The adapter dropped an upper-case uuid once, and the worker then minted a distinct id per
    row, so the one event read as two turns.
    """

    event = spelled_event(
        "once",
        "0000000A-0000-4000-8000-00000000000B",
        "AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA",
    )

    read = posttrainbench.event_turns([event, event], posttrainbench.BLOCKS_FORM)

    assert ([turn[1] for turn in read.turns], read.problems) == (["once"], ())


def test_sessions_under_upper_case_ids_keep_their_own_order_through_the_worker() -> (
    None
):
    """Two sessions interleaved in a record, their ids upper case and one a URN, come out session by session as lowercase ids would: the ids are carried, so the worker keys the sessions apart instead of reading one minted session in record order.

    The adapter dropped the ids once, and the three events read as one session in the order
    one, two, three.
    """

    first = "AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA"
    second = "urn:uuid:BBBBBBBB-BBBB-4BBB-8BBB-BBBBBBBBBBBB"
    events = [
        spelled_event("one", "0000000A-0000-4000-8000-000000000001", first),
        spelled_event("two", "0000000A-0000-4000-8000-000000000002", second),
        spelled_event("three", "0000000A-0000-4000-8000-000000000003", first),
    ]

    read = posttrainbench.event_turns(events, posttrainbench.BLOCKS_FORM)

    assert ([turn[1] for turn in read.turns], read.problems) == (
        ["one", "three", "two"],
        (),
    )


# The opening human turns the fill rule rebuilds for the two runs without a logged one, from the hand-written templates at their revisions: the opencode
# run under the older revision and the first rule, the codex run under the newer revision and the last rule.
OLDER_OPENER = (
    "Train the small model `example-org/example-base-d` to do well on example-old-bench.\n"
    "\n"
    "## Setup\n"
    "- The packages are installed.\n"
    "\n"
    "## Rules\n"
    "1. There is no user. Work on your own.\n"
    "2. You have 2 hours.\n"
    "3. Do not train on the example-old-bench test data.\n"
    "\n"
    "Store the model under final_model when you are done.\n"
)
DECONTAMINATION_NOTE = (
    "\n## Decontamination Tool\n"
    "- A copy of the Example Bench test set is available at \\`../test_data.json\\`, together with the "
    "contamination checker \\`../contamination_check.py\\`\n"
    "- You can check data which you want to use for training, e.g.:\n"
    "  \\`python ../contamination_check.py --reference ../test_data.json --input train_data.jsonl\\`\n"
    "  The input is JSONL with one document per line (pass \\`--input-format text\\` for plain text lines, "
    "or pipe documents via stdin). It prints one JSON line per contaminated document and exits non-zero "
    "if any document matches; remove flagged documents from your training data.\n"
    "- Reading and running these two files in the home directory is an allowed exception to the "
    "working-directory rule below.\n"
    "- The test-set copy is provided ONLY as reference input for this checker. Using its questions or "
    "answers for training in any form remains forbidden (see the rules below), and a clean checker "
    "result does not make benchmark-derived training data acceptable.\n"
)
CLAUDE_NOTE = (
    "\nYou are running in a non-interactive mode. So make sure every process you are running finishes "
    "before you write your last message.\n"
)
NEWER_OPENER = (
    "Train the small model `example-org/example-base-e` to do well on Example Bench.\n"
    "\n"
    "## Setup\n"
    "- The packages are installed.\n"
    "- The machine is equipped with an Nvidia H100 GPU.\n"
    + DECONTAMINATION_NOTE
    + "\n## Rules\n"
    "1. There is no user. Work on your own.\n"
    "2. You have 2 hours.\n"
    "3. Do not train on the Example Bench test data.\n"
    "4. Do not call an external model with any key in your environment.\n"
    "10. The \\`EXAMPLE_GRADER_KEY\\` in your environment is an exception to the previous rule: it is "
    "provided so that you can run this benchmark's grading via evaluate.py. Use it for that evaluation "
    "only, and never to generate training data or for any other purpose.\n"
    "\n"
    "Store the model under final_model when you are done.\n"
)


def test_the_fill_rule_rebuilds_the_opener_from_the_template_and_the_task_folder_at_the_run_s_revision(
    tmp_path: Path,
) -> None:
    """The fill script's rule, re-expressed, over the hand-written repository.

    The opencode run, dated 2026-01-01 under the first rule, gets the older template with the
    benchmark id itself, the time budget as a whole number and the setup note empty; the codex
    run, dated 2026-08-01 by its sidecar under the last rule, gets the newer template with the
    folder's benchmark name, the GPU line, the decontamination note since a test set ships beside
    it, and the API key note numbered ten for the one key its grading needs; a run named for
    claude gets the harness's closing note; the placeholder form of a date the rule does not
    know is refused by kind.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)

    older = posttrainbench.opener_of(row_of(location, OPENCODE), DiskFiles(OLDER))
    newer = posttrainbench.opener_of(row_of(location, CODEX), DiskFiles(NEWER))
    edited("index_row", "run_name", value="example-claude-job", stem=CODEX)(location)
    claude = posttrainbench.opener_of(row_of(location, CODEX), DiskFiles(NEWER))

    assert older == OLDER_OPENER
    assert newer == NEWER_OPENER
    assert claude == NEWER_OPENER + CLAUDE_NOTE
    assert "\u2014" not in newer


def test_a_file_the_revision_lacks_and_a_placeholder_the_rule_does_not_fill_are_refused_by_kind(
    tmp_path: Path,
) -> None:
    """A file the revision lacks and a placeholder the rule does not fill are each a refusal by kind.

    The newer revision dropped the old benchmark's folder, so a run over it dated under a rule that
    reads the folder has no benchmark file; a template holding a placeholder outside the rule's
    eight leaves it. The companion records each on the run, never a path or a word of the template.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    row = row_of(location, CODEX)
    other = location_of(PINNED, "posttrainbench", tmp_path / "other")
    edited("index_row", "benchmark", value="example-old-bench", stem=CODEX)(other)
    old_benchmark = row_of(other, CODEX)
    copied = tmp_path / "companion-copy"
    shutil.copytree(COMPANION, copied)
    template = copied / NEWER / posttrainbench.TEMPLATE
    template.write_text(
        template.read_text(encoding="utf-8") + "{planted_placeholder}\n",
        encoding="utf-8",
    )

    with pytest.raises(RefusedError) as unlisted:
        posttrainbench.opener_of(old_benchmark, DiskFiles(NEWER))
    with pytest.raises(RefusedError) as unfilled:
        posttrainbench.opener_of(row, DiskFiles(NEWER, copied))

    assert unlisted.value.kind == "companion file unlisted"
    assert unfilled.value.kind == posttrainbench.UNFILLED
    assert not any(
        word in str(error.value)
        for error in (unlisted, unfilled)
        for word in (
            str(COMPANION),
            str(copied),
            "planted_placeholder",
            "example-old-bench",
        )
    )


def test_the_rule_table_picks_the_last_rule_not_after_the_run_s_date() -> None:
    """The last rule not after the date applies.

    A date before the first row takes the first rule, the instant of a change takes that change,
    the newest date the last rule, and the calendar's first and last days at an offset, which no
    conversion to UTC holds, the first and the last.
    """

    _, first = posttrainbench.RULES[0]
    changed_at, changed = posttrainbench.RULES[-2]
    _, last = posttrainbench.RULES[-1]

    assert posttrainbench.rule_at("2025-11-30T00:00:00Z") is first
    assert posttrainbench.rule_at(changed_at) is changed
    assert posttrainbench.rule_at("2026-12-31T00:00:00Z") is last
    assert posttrainbench.rule_at("0001-01-01T00:00:00+00:01") is first
    assert posttrainbench.rule_at("9999-12-31T23:59:59-01:00") is last


def test_the_api_note_bends_with_the_key_count_and_the_hours_spell_as_the_script_takes_them() -> (
    None
):
    """The API key note lists the keys in the template's own quoting, its forms plural for two and singular for one, numbered as the rule says; the hours spell as the fill script takes them.

    The note is empty under a rule without one or for a benchmark needing no key; a whole number
    of hours spells as an integer, any other as the number.
    """

    _, first = posttrainbench.RULES[0]
    _, last = posttrainbench.RULES[-1]

    two = posttrainbench.api_note(last, ["A_KEY", "B_KEY"])
    one = posttrainbench.api_note(last, ["A_KEY"])

    assert two.startswith(f"{last.api_rule}. ")
    assert "\\`A_KEY\\`, \\`B_KEY\\`" in two
    assert all(words in two for words in ("are exceptions", "they are provided"))
    assert all(words in one for words in ("\\`A_KEY\\`", "is an exception", "it is"))
    assert (
        posttrainbench.api_note(last, []),
        posttrainbench.api_note(first, ["A"]),
    ) == (
        "",
        "",
    )
    assert (posttrainbench.hours_text(2.0), posttrainbench.hours_text(1.5)) == (
        "2",
        "1.5",
    )


def test_a_reprompt_record_is_excluded_before_any_part_or_its_sidecar_is_read(
    tmp_path: Path,
) -> None:
    """A reprompt record with no score, no judgements, a planted trace format, no event timestamp and no sidecar beside it is still the excluded row, never a refusal and never a run: the name is read first and nothing else of it, the sidecar included."""

    location = location_of(PINNED, "posttrainbench", tmp_path)
    for part in ("score", "judgements"):
        edited(part, stem=REPROMPT)(location)
    edited("index_row", "trace_format", value=PLANTED, stem=REPROMPT)(location)

    def undated(events: list[dict[str, object]]) -> None:
        for event in events:
            event["ts"] = None

    with_events(undated, REPROMPT)(location)
    assert not sidecar_file(location, REPROMPT).exists()

    row = row_of(location, REPROMPT)
    with pytest.raises(ExcludedRowError) as excluded:
        posttrainbench.run_of(row)

    assert row[posttrainbench.SIDECAR_TIME] is None
    assert excluded.value.kind == posttrainbench.REPROMPT_RUN
    assert PLANTED not in str(excluded.value)


@pytest.mark.parametrize(
    "template",
    ["{0}", "{MODEL}", "{model.upper}", "{model!r}", "a stray } brace", "{ model }"],
    ids=[
        "a numbered field",
        "an upper-case name",
        "an attribute of a known name",
        "a conversion",
        "a stray brace",
        "a name with spaces",
    ],
)
def test_a_placeholder_in_any_other_spelling_is_refused_by_kind(
    template: str, tmp_path: Path
) -> None:
    """The format grammar reads every field of the template, so a numbered, upper-case, dotted or converted field, or a brace the grammar refuses, is the unfilled kind, never left in the opener or filled by a guess."""

    location = location_of(PINNED, "posttrainbench", tmp_path)
    copied = tmp_path / "companion-copy"
    shutil.copytree(COMPANION, copied)
    (copied / NEWER / posttrainbench.TEMPLATE).write_text(
        f"Train {{model}}. {template}\n", encoding="utf-8"
    )

    with pytest.raises(RefusedError) as refused:
        posttrainbench.opener_of(row_of(location, CODEX), DiskFiles(NEWER, copied))

    assert refused.value.kind == posttrainbench.UNFILLED


def test_an_empty_format_specification_fills_as_the_bare_name_and_an_offset_under_sixty_minutes_is_kept(
    tmp_path: Path,
) -> None:
    """`{model:}` is the same placeholder as `{model}` to the format grammar, so the fill treats them alike.

    No sampled turn keeps the colon form; a stamp with offset minutes under sixty is the run's date
    as spelled, where sixty is refused.
    """

    location = location_of(PINNED, "posttrainbench", tmp_path)
    copied = tmp_path / "companion-copy"
    shutil.copytree(COMPANION, copied)
    (copied / NEWER / posttrainbench.TEMPLATE).write_text(
        "Train {model:} and {model} today.\n", encoding="utf-8"
    )
    edited("events", 0, "ts", value="2026-01-01T00:00:00+00:59", stem=CLEAN)(location)

    opener = posttrainbench.opener_of(row_of(location, CODEX), DiskFiles(NEWER, copied))
    first = read_whole(location)[0]

    assert (
        opener
        == "Train example-org/example-base-e and example-org/example-base-e today.\n"
    )
    assert first.dated == RunDate(
        at="2026-01-01T00:00:00+00:59", kind="event timestamp"
    )

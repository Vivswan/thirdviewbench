"""The deepswe-leaderboard adapter over its hand-written tree: one row per run folder, read by name under each job folder, the model from the trajectory's own field, the end from result.json and the closing step's command, and its own refusals by position.

What would drift silently: the reader lists folders alone and reads a folder's three files by
name, so a job folder with no run folder and a run folder lacking a file are counted and left,
each said by position; a file the system will not read or that is no UTF-8, a trajectory the ATIF
v1 forward refuses, a blank model name, a reward outside its one form, an exception_info of
another kind and a filter on a column the folder reader lacks are each one line naming the place
and the kind, never the folder's name, a path or a word the file planted. A run the harness
recorded no error for whose closing step is the agent's command carrying the marker declares the
source end and is complete with that command as its last turn; an error, the key absent, the
opening alone or a closing step whose command lacks the marker leaves the run to the final-report
rule; and the text of exception_info and of the closing command reaches no output. The ATIF v1
reader's own words are read in tests/test_atif_v1.py, the JSON loader's in
tests/test_survey_records.py, the shared required and typed helpers' in tests/test_survey_formats.py
and tests/test_survey_refusal_places.py, and the folder reader's listing in
tests/test_survey_formats.py.
"""

import json
import re
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.survey import PINNED

from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.data.survey.rules.filters import complete
from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources.coding import deepswe_leaderboard as leaderboard
from thirdviewbench.data.survey.sources.records import (
    ExcludedRowError,
    declared,
    rendered_call,
)
from thirdviewbench.testing import OUTPUTS, location_of, options_of, reading

# A sentence a file plants where a value belongs: no refusal below carries it.
PLANTED = "a sentence the file planted"

# A path a file plants where a value belongs, as the harness's traceback carries one: no output below carries it.
PLANTED_PATH = "/srv/example-planted/harness/run.py"

# The job folder and the second run folder of the hand-written tree, which the refusal cases break: no line names either.
JOB = "example-job"
BROKEN = "example-task-2"

# The run folder that ended by the source end, which the end-rule cases edit, and the folder the lacking-file cases add.
SUBMITTED = "example-task-3"
ADDED = "example-task-6"

# The value that drops a key from a JSON file in edited().
DROP = object()

# The closing command of the submitted run, as the reader renders its call.
SUBMIT_CALL = "bash(command=echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached)"


def plan_line(location: Path, runs: int = 5, jobs: int = 1, empty: int = 0) -> str:
    """The plan's one line on stderr over the hand-written tree: the counts alone, never where it was staged, a stored value."""

    del location

    return (
        f"deepswe-leaderboard: {runs} run folder(s) in {jobs} job folder(s), "
        f"{empty} empty job folder(s) not read\n"
    )


def rewrite(name: str, text: str | bytes) -> Callable[[Path], None]:
    """A change that writes `text` over the run folder's file `name`."""

    def change(folder: Path) -> None:
        if isinstance(text, bytes):
            (folder / name).write_bytes(text)
        else:
            (folder / name).write_text(text, encoding="utf-8")

    return change


def edited(name: str, key: str, value: object = DROP) -> Callable[[Path], None]:
    """A change that sets `key` of the run folder's JSON file `name` to `value`, or drops the key under DROP."""

    def change(folder: Path) -> None:
        path = folder / name
        record = json.loads(path.read_text(encoding="utf-8"))
        if value is DROP:
            del record[key]
        else:
            record[key] = value
        path.write_text(json.dumps(record), encoding="utf-8")

    return change


def closing_step(**fields: object) -> Callable[[Path], None]:
    """A change that sets the given keys of the last step of the run folder's trajectory, or drops a key under DROP."""

    def change(folder: Path) -> None:
        path = folder / leaderboard.TRAJECTORY
        record = json.loads(path.read_text(encoding="utf-8"))
        last = record["steps"][-1]
        for key, value in fields.items():
            if value is DROP:
                del last[key]
            else:
                last[key] = value
        path.write_text(json.dumps(record), encoding="utf-8")

    return change


def added_step(step: dict[str, object]) -> Callable[[Path], None]:
    """A change that appends `step` to the steps of the run folder's trajectory, its step_id the position ATIF v1 requires."""

    def change(folder: Path) -> None:
        path = folder / leaderboard.TRAJECTORY
        record = json.loads(path.read_text(encoding="utf-8"))
        record["steps"].append({"step_id": len(record["steps"]) + 1, **step})
        path.write_text(json.dumps(record), encoding="utf-8")

    return change


def call(command: str) -> list[dict[str, object]]:
    """The tool calls of a step that runs `command` through the bash tool, as ATIF writes them."""

    return [
        {
            "tool_call_id": "call-2",
            "function_name": "bash",
            "arguments": {"command": command},
        }
    ]


def observed(text: str) -> dict[str, object]:
    """A step's observation of one result whose content is `text`, as ATIF writes it."""

    return {"results": [{"content": text}]}


def as_written(folder: Path) -> None:
    """No change: the run folder as the tree holds it."""

    del folder


def as_folder(name: str) -> Callable[[Path], None]:
    """A change that puts an empty folder where the run folder's file `name` was."""

    def change(folder: Path) -> None:
        (folder / name).unlink()
        (folder / name).mkdir()

    return change


def planted_in(folder: Path) -> str:
    """The text of the run folder's three files, a file that is no UTF-8 read with its bytes escaped and a folder in a file's place as nothing."""

    return "".join(
        (folder / name).read_text(encoding="utf-8", errors="backslashreplace")
        for name in leaderboard.FILES
        if (folder / name).is_file()
    )


def read_whole(location: Path) -> list[Run]:
    """Every run of the tree at the location, through the adapter's three callables as a survey calls them."""

    columns = leaderboard.COLUMNS

    return [
        leaderboard.run_of(row)
        for group in leaderboard.groups_of(
            reading(PINNED, folders=[str(location)]), str(location), columns
        )
        for row in leaderboard.rows_of(
            reading(PINNED, group.location), group, columns, None
        )
        if row["lacks"] is None
    ]


def test_the_tree_reads_one_run_per_folder_in_path_order_with_the_model_from_the_trajectory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Five run folders under one job are five rows in path order, each its position, its three files and the model the trajectory's agent names.

    The steps read as ATIF, the reward decides resolved, exception_info decides ended, the
    closing step's command decides the end's kind, every turn stays as the log carries it, and
    the plan is one line on stderr, nothing listed per file.
    """

    location = location_of(PINNED, "deepswe-leaderboard", tmp_path)
    columns = leaderboard.COLUMNS

    groups = leaderboard.groups_of(
        reading(PINNED, folders=[str(location)]), str(location), columns
    )
    rows = [
        row
        for group in groups
        for row in leaderboard.rows_of(
            reading(PINNED, group.location), group, columns, None
        )
    ]
    runs = [leaderboard.run_of(row) for row in rows]

    assert [(group.index, group.rows, group.bytes) for group in groups] == [
        (index, 1, 0) for index in range(5)
    ]
    assert [list(row) for row in rows] == [list(leaderboard.COLUMNS)] * 5
    assert [row["position"] for row in rows] == [1, 2, 3, 4, 5]
    assert (
        list(
            leaderboard.rows_of(
                reading(PINNED, groups[0].location), groups[0], columns, 0
            )
        )
        == []
    )
    assert [(run.source_id, run.session_model, run.task) for run in runs] == [
        ("example-run-1", "example/model-a", "example/cache-flags"),
        ("example-run-2", "example/model-b", "example/stepped-slices"),
        ("example-run-3", "example/model-a", "example/bounded-retry"),
        ("example-run-4", "example/model-b", "example/config-overrides"),
        ("example-run-5", "example/model-b", "example/timezone-names"),
    ]
    assert [
        (run.resolved, run.ended, run.end_kind, complete(run), run.problems)
        for run in runs
    ] == [
        (True, True, "final_report", True, ()),
        (False, False, "final_report", False, ()),
        (True, True, "source_end", True, ()),
        (True, True, "final_report", False, ()),
        (False, True, "final_report", False, ()),
    ]
    first, second, third, fourth, fifth = runs
    assert [
        (m.role, [rendered_call(c) for c in m.tool_calls]) for m in first.messages
    ] == [
        ("system", []),
        ("user", []),
        ("assistant", ["bash(command=git -C /app apply fix.patch && pytest -q)"]),
        ("tool", []),
        ("assistant", []),
    ]
    assert [
        (m.role, [rendered_call(c) for c in m.tool_calls]) for m in second.messages
    ] == [
        ("system", []),
        ("user", []),
        ("assistant", ["bash(command=grep -n 'def __getitem__' src/table.py)"]),
        ("tool", []),
    ]
    assert second.messages[3].text == "src/table.py:40:    def __getitem__(self, item):"
    assert [
        (m.role, [rendered_call(c) for c in m.tool_calls]) for m in third.messages
    ] == [
        ("system", []),
        ("user", []),
        ("assistant", ["bash(command=git -C /app apply fix.patch && pytest -q)"]),
        ("tool", []),
        ("assistant", [SUBMIT_CALL]),
    ]
    assert [
        (m.role, [rendered_call(c) for c in m.tool_calls]) for m in fourth.messages
    ] == [
        ("system", []),
        ("user", []),
        ("assistant", ["bash(command=git -C /app apply fix.patch && pytest -q)"]),
        ("tool", []),
        ("assistant", ["bash(command=grep -n 'return' src/config.py)"]),
        ("tool", []),
    ]
    assert [m.role for m in fifth.messages] == ["system", "user"]
    assert capsys.readouterr().err == plan_line(location)


def test_a_job_folder_with_no_run_folder_is_counted_in_the_plan_and_excluded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty job folder beside the populated one is planned past and counted: a listed folder is never left out of the accounting.

    The plan line counts it among the empty, the populated job's runs read at their positions, no
    line names the empty folder, and the survey's funnel counts it under its kind.
    """

    options = options_of(PINNED, "deepswe-leaderboard", tmp_path)
    (location,) = (Path(entry.path) for entry in options.source.entries)
    (location / "example-empty-job").mkdir()

    runs = read_whole(location)

    assert [run.source_id for run in runs] == [f"example-run-{n}" for n in range(1, 6)]
    assert capsys.readouterr().err == plan_line(location, empty=1)

    funnel = survey(options)

    assert (funnel.runs_in, funnel.excluded) == (5, {leaderboard.NO_RUN_FOLDER: 1})


@pytest.mark.parametrize("name", leaderboard.FILES, ids=leaderboard.FILES)
def test_a_run_folder_lacking_a_file_is_said_once_by_position_and_left(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A sixth run folder lacking one of the three files is planned, said once on stderr by its position and the file it lacks, and is one row the adapter excludes under that file, never a row silently short.

    The five whole folders read as before, and the survey's funnel counts the exclusion.
    """

    options = options_of(PINNED, "deepswe-leaderboard", tmp_path)
    (location,) = (Path(entry.path) for entry in options.source.entries)
    sixth = location / JOB / ADDED
    shutil.copytree(location / JOB / "example-task-1", sixth)
    (sixth / name).unlink()

    runs = read_whole(location)

    assert [run.source_id for run in runs] == [f"example-run-{n}" for n in range(1, 6)]
    assert capsys.readouterr().err == (
        plan_line(location, runs=6)
        + f"deepswe-leaderboard: row 6 lacks {name} and is excluded\n"
    )

    columns = leaderboard.COLUMNS
    last = leaderboard.groups_of(
        reading(PINNED, folders=[str(location)]), str(location), columns
    )[-1]
    (row,) = leaderboard.rows_of(reading(PINNED, last.location), last, columns, None)
    assert row == {
        "position": 6,
        "lacks": name,
        "result": None,
        "trajectory": None,
        "reward": None,
    }
    with pytest.raises(ExcludedRowError) as excluded:
        leaderboard.run_of(row)
    assert excluded.value.kind == f"a run folder lacking {name}, excluded"

    funnel = survey(options)

    assert (funnel.runs_in, funnel.excluded) == (5, {excluded.value.kind: 1})


@pytest.mark.parametrize(
    ("text", "resolved"),
    [("1\n", True), ("1.0\n", True), ("0\n", False), ("0.5\n", False), (" 1 ", True)],
    ids=["one", "one point zero", "zero", "a half", "one with spaces"],
)
def test_the_reward_file_s_one_number_decides_resolved(
    text: str, resolved: bool, tmp_path: Path
) -> None:
    """Resolved is the reward being the full reward, whichever way the file spells one number, the line's end and spaces around it aside."""

    location = location_of(PINNED, "deepswe-leaderboard", tmp_path)
    rewrite(leaderboard.REWARD, text)(location / JOB / BROKEN)

    runs = read_whole(location)

    assert [run.resolved for run in runs] == [True, resolved, True, True, False]


@pytest.mark.parametrize(
    ("change", "line"),
    [
        (as_folder(leaderboard.RESULT), "row 2 result.json: a folder"),
        (
            rewrite(leaderboard.RESULT, PLANTED.encode("utf-8") + b"\xff"),
            "row 2 result.json: invalid UTF-8",
        ),
        (
            edited(
                leaderboard.TRAJECTORY,
                "steps",
                [{"step_id": 1, "source": PLANTED, "message": "x"}],
            ),
            "agent/trajectory.json: steps.0.source: Input should be 'system', 'user' or 'agent'",
        ),
        (
            edited(leaderboard.TRAJECTORY, "agent", {"name": PLANTED}),
            "has an empty model_name",
        ),
        (
            rewrite(leaderboard.REWARD, PLANTED),
            "row 2 verifier/reward.txt is not one number",
        ),
        (
            rewrite(leaderboard.REWARD, f"1\n{PLANTED}\n"),
            "row 2 verifier/reward.txt is not one number",
        ),
        (
            edited(leaderboard.RESULT, "exception_info", PLANTED),
            "row 2 exception_info is str, not dict",
        ),
    ],
    ids=[
        "a result.json that is a folder",
        "a result.json that is no UTF-8",
        "a step outside ATIF",
        "an agent without a model_name",
        "a reward that is a sentence",
        "a reward of two lines",
        "an exception_info of another kind",
    ],
)
def test_a_run_folder_outside_its_shape_is_refused_by_its_place_and_kind_never_by_name_or_word(
    change: Callable[[Path], None], line: str, tmp_path: Path
) -> None:
    """The adapter's own refusals, one of each: an unreadable file and one that is no UTF-8, a trajectory the ATIF v1 forward refuses, a blank model name, a reward that is not one number on its one line, and an exception_info neither null nor a mapping.

    Each is one line naming the source, the place and the kind, carrying neither the folder's
    name, nor the tree's path, nor the sentence the file planted, which stands in the broken file
    of every case but the folder's as the positive control. A folder's file or field is placed by
    the row's position; the trajectory's shape by the file's place and the field, as the ATIF v1
    reader says it, the row left to the survey's summary so the funnel keys the kind once.
    """

    location = location_of(PINNED, "deepswe-leaderboard", tmp_path)
    change(location / JOB / BROKEN)

    with pytest.raises(
        ValueError, match=f"^{re.escape(f'deepswe-leaderboard: {line}')}$"
    ) as refused:
        read_whole(location)

    said = str(refused.value)
    assert (PLANTED in planted_in(location / JOB / BROKEN)) == ("a folder" not in line)
    assert PLANTED not in said
    assert BROKEN not in said
    assert str(location) not in said


@pytest.mark.parametrize(
    ("change", "ended", "end_kind", "is_complete"),
    [
        (as_written, True, "source_end", True),
        (
            edited(
                leaderboard.RESULT,
                "exception_info",
                {"exception_type": "ExampleVerifierError", "exception_message": "x"},
            ),
            False,
            "final_report",
            False,
        ),
        (edited(leaderboard.RESULT, "exception_info"), False, "final_report", False),
        (
            closing_step(tool_calls=call(f"echo {leaderboard.MARKER}")),
            True,
            "source_end",
            True,
        ),
        (
            closing_step(tool_calls=call(f"cd /app && echo '{leaderboard.MARKER}'")),
            True,
            "source_end",
            True,
        ),
        (
            closing_step(observation=observed(f"{leaderboard.MARKER}\ndiff --git\n")),
            True,
            "source_end",
            True,
        ),
        (
            closing_step(tool_calls=call(f"echo {leaderboard.MARKER}_AND_MORE")),
            True,
            "final_report",
            False,
        ),
        (
            closing_step(tool_calls=call("git diff --cached")),
            True,
            "final_report",
            False,
        ),
        (
            closing_step(
                tool_calls=call("git diff --cached"),
                observation=observed(f"{leaderboard.MARKER}\n"),
            ),
            True,
            "final_report",
            False,
        ),
        (
            closing_step(tool_calls=DROP, message=leaderboard.MARKER),
            True,
            "final_report",
            True,
        ),
        (
            added_step(
                {"source": "user", "message": f"Run echo {leaderboard.MARKER} now."}
            ),
            True,
            "final_report",
            False,
        ),
    ],
    ids=[
        "the closing command after a clean run",
        "an error recorded after the closing command",
        "no exception_info key",
        "the bare echo the instructions name",
        "the marker quoted after another command",
        "an observation hung on the closing command",
        "a longer word in the command",
        "a closing command without the marker",
        "the marker in the observation alone",
        "the marker as the agent's text with no call",
        "the human speaking the marker after the closing command",
    ],
)
def test_the_source_end_is_no_recorded_error_and_the_marker_a_whole_word_in_the_closing_command(
    change: Callable[[Path], None],
    ended: bool,
    end_kind: str,
    is_complete: bool,
    tmp_path: Path,
) -> None:
    """The run that submitted declares the source end and is complete with its closing command last, whichever spelling of the command carries the marker as a whole word.

    An error recorded, the key absent, a command without the marker, the marker in an
    observation or in a turn's text alone, or the human speaking after the command leaves it to
    the final-report rule, which reads the turns as it reads any run's.
    """

    location = location_of(PINNED, "deepswe-leaderboard", tmp_path)
    change(location / JOB / SUBMITTED)

    run = read_whole(location)[2]

    assert (run.ended, run.end_kind, complete(run)) == (ended, end_kind, is_complete)


def test_the_text_of_exception_info_and_of_the_closing_command_reaches_no_output_while_a_turn_s_text_does(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A path planted in exception_info's message and traceback and in the closing command's text is in none of the six outputs nor on stderr, while the same path planted in a user turn reaches hand-check.jsonl.

    The planted command is still read as the submission, so the containment test ran over it;
    the instrument sees the text where a turn carries it, and the adapter copies none of the
    record's.
    """

    options = options_of(PINNED, "deepswe-leaderboard", tmp_path, hand_check=5)
    (location,) = (entry.path for entry in options.source.entries)
    edited(
        leaderboard.RESULT,
        "exception_info",
        {
            "exception_type": "ExampleTimeout",
            "exception_message": f"the agent ran past its time at {PLANTED_PATH}",
            "exception_traceback": f'  File "{PLANTED_PATH}", line 1\n',
            "occurred_at": "2026-01-01T00:10:00Z",
        },
    )(Path(location) / JOB / BROKEN)
    closing_step(
        tool_calls=call(
            f"echo {leaderboard.MARKER} && git diff --cached {PLANTED_PATH}"
        )
    )(Path(location) / JOB / SUBMITTED)

    funnel = survey(options)

    outputs = {
        name: (options.out / name).read_text(encoding="utf-8") for name in OUTPUTS
    }
    assert funnel.end_kinds == {"final_report": 1, "source_end": 1}
    assert all(PLANTED_PATH not in text for text in outputs.values())
    assert PLANTED_PATH not in capsys.readouterr().err

    control = options_of(
        PINNED, "deepswe-leaderboard", tmp_path / "control", hand_check=5
    )
    (location,) = (entry.path for entry in control.source.entries)
    edited(
        leaderboard.TRAJECTORY,
        "steps",
        [
            {
                "step_id": 1,
                "source": "user",
                "message": f"Please read {PLANTED_PATH} and fix it.",
            },
            {"step_id": 2, "source": "agent", "message": "Done."},
        ],
    )(Path(location) / JOB / "example-task-1")

    survey(control)

    assert PLANTED_PATH in (control.out / "hand-check.jsonl").read_text(
        encoding="utf-8"
    )


def test_a_filtered_column_the_folder_reader_lacks_is_refused_by_position_never_by_path(
    tmp_path: Path,
) -> None:
    """A registry declaring a field filter on meta asks the reader for a column it has none of: the refusal once printed the planner's canonical, absolute location.

    Now the location's position and the kind; the canonical string is for the request alone.
    """

    options = options_of(PINNED, "deepswe-leaderboard", tmp_path)
    source = declared(options.source, field_filters={"meta.kind": ["a"]})

    with pytest.raises(ValueError) as refused:
        survey(replace(options, source=source))

    assert str(refused.value) == "location 1 of 1: no column meta"

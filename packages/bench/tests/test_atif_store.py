"""The ATIF store the survey writes and the ATIF v2.0 reader it round-trips through.

The pinned documents and index per source, the mapping table, the hash naming, the planted value's
places, the reader's ordering rules, and verbatim's own document read and matched; the upstream v1
reader at deepswe-leaderboard's boundary is tests/test_atif_v1.py's.
"""

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.code import CODE
from helpers.survey import DATA, PINNED, SURVEYED
from pydantic import TypeAdapter, ValidationError

from thirdviewbench.contracts.atif import (
    NAMESPACE,
    SCHEMA_VERSION,
    ActionSlot,
    BenchWriter,
    CompanionRead,
    FieldRead,
    IndexLine,
    RepositoryOpened,
    SiblingOpened,
    TrajectorySlot,
    TurnLabels,
    VerbatimWriter,
    Writer,
)
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.survey.run import Message, Run, ToolCall, TruncatedText
from thirdviewbench.data.survey.atif_store import (
    FOLDER,
    INDEX,
    NOT_IN_SLOT,
    SUFFIX,
    document_text,
    records_of,
    run_in,
    steps_of,
    write_document,
)
from thirdviewbench.data.survey.run import survey, works_of
from thirdviewbench.data.survey.sources.companion import Waiting, with_companion
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import atif
from thirdviewbench.data.survey.sources.loader import attached
from thirdviewbench.data.survey.sources.records import (
    ExcludedRowError,
    RowShapeError,
    declared_on,
    domained,
    session_id,
    turns_of,
)
from thirdviewbench.data.survey.worker import (
    at_rows,
    read_row,
    scrubbed_run,
    unread_run,
)
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.testing import (
    entry_of,
    options_of,
    rows_file,
    rows_of,
    summaries_in,
)
from thirdviewbench.workers import PACKAGE

SOURCE = "example"

# The companion read a run opened from a repository companion at the all-zero commit records, the opener alone.
REPOSITORY_READ = CompanionRead(
    opener=RepositoryOpened(kind="repository", commit="0" * 40), field=None
)

# A path-shaped value planted in a run's text and id: content in the document, never a name or a line.
PLANTED = "/secret/user/path/traj-42"

# verbatim's own document over the hand-written four-row session beside it, and the version that wrote it, as the sibling note names it.
VERBATIM = PACKAGE / "tests" / "data" / "atif" / "verbatim-claude-code"
VERBATIM_VERSION = "0.0.1-main.155.20261230.g52332a2"

# The four turns of that session, as the hand-written rows say them.
SESSION_TURNS = [
    ("user", "Rename the config loader.", []),
    (
        "assistant",
        "Reading it first.",
        [("Read", {"file_path": "/example/workspace/src/config.ts"})],
    ),
    ("tool", "export function loadConfig() {}", []),
    ("assistant", "The loader lives in src/config.ts; renaming it next.", []),
]

HEADER = {
    "type": "meta",
    "meta": {"schema_version": SCHEMA_VERSION, "document_type": "trajectories"},
}


def trajectory(trajectory_id: str = "t", **fields: object) -> dict[str, object]:
    """A trajectory record with the one required field and the fields given."""

    return {
        "type": "trajectory",
        "trajectory_id": trajectory_id,
        "trajectory": {"agent": {"name": "example-agent"}, **fields},
    }


def step(
    step_id: int, source: str = "user", trajectory_id: str = "t", **fields: object
) -> dict[str, object]:
    """A step record of the trajectory with the fields given."""

    return {
        "type": "step",
        "trajectory_id": trajectory_id,
        "step": {"step_id": step_id, "source": source, **fields},
    }


def delta(trajectory_id: str, parent: str, first: int) -> dict[str, object]:
    """A trajectory record that excludes its parent's steps and starts at the first step given."""

    return trajectory(
        trajectory_id,
        parent_trajectory_id=parent,
        parent_steps_excluded=True,
        first_step_id=first,
    )


def previewing(
    fields: dict[str, object], trajectory_id: str = "t"
) -> dict[str, object]:
    """A header whose preview names one trajectory with the fields given."""

    preview = {
        "type": "trajectory",
        "trajectory_id": trajectory_id,
        "trajectory": fields,
    }

    return {
        **HEADER,
        "meta": {**HEADER["meta"], "manifest": {"trajectories": [preview]}},
    }


def text(words: str) -> list[dict[str, object]]:
    """One text part."""

    return [{"type": "text", "text": words}]


def message(
    role: str,
    text: str,
    kind: str,
    calls: list[ToolCall] | None = None,
    provenance: str = "recorded",
) -> Message:
    """One message with its labels, recorded unless said otherwise."""

    return Message(
        role=role,
        text=text,
        tool_calls=calls or [],
        kind=kind,
        provenance=provenance,
    )


def example_run(messages: list[Message], **fields: object) -> Run:
    """A coding run over the messages, every other field an example value, the fields given replaced."""

    return Run(
        **{
            "source": SOURCE,
            "source_id": "example-run-1",
            "pillar": "coding",
            "session_model": "example/model",
            "repository": "example/repo",
            "task": "example-task",
            "task_kind": "feature",
            "language": "python",
            "verifiable": True,
            "resolved": True,
            "ended": True,
            "end_kind": "final_report",
            "messages": messages,
            **fields,
        }
    )


def files_in(folder: Path) -> dict[str, str]:
    """Every file under the folder by name, as text."""

    return {
        path.name: path.read_text(encoding="utf-8") for path in sorted(folder.iterdir())
    }


def read_back(document: bytes, where: str = "document") -> atif.ReadTrajectory:
    """The document's root trajectory through the bench's reader."""

    return atif.root_of(atif.document_in(document, SOURCE, where), SOURCE, where)


def shapes(messages: list[Message]) -> list[tuple[str, str, list[ToolCall], str]]:
    """Each message's role, text, calls and kind: what a round trip keeps."""

    return [(m.role, m.text, m.tool_calls, m.kind) for m in messages]


def runs_in(source: str, folder: Path) -> list[Run]:
    """The runs a survey of the source writes, in its order, as the worker makes them: the filter, the exclusions, the domain, a refused row as its empty run, the scrub."""

    options = options_of(PINNED, source, folder)
    works, _ = works_of(options, ())
    runs = []
    for work in works:
        attached_source = attached(work.source)
        boundary = Boundary.of(attached_source)
        group = boundary.admitted(work.ticket, "primary")
        columns = boundary.columns_with_filters(attached_source.columns)
        rows = iter(attached_source.reader.rows(boundary, group, columns, work.limit))
        for where, row in at_rows(boundary, rows, group.index):
            if boundary.refusing_filter(row) is not None:
                continue

            try:
                read, _ = read_row(row, attached_source, boundary, {})
                raw = domained(read, attached_source, where)
            except ExcludedRowError:
                continue
            except ValueError as error:
                raw = declared_on(
                    unread_run(attached_source, where, error), attached_source
                )
            else:
                opened = with_companion(raw, row, attached_source, boundary, where)
                if isinstance(opened, Waiting):
                    pytest.fail(
                        "a sibling companion needs the pass's index, which this helper has not"
                    )
                raw, _ = opened
            runs.append(scrubbed_run(raw, work.scaffold, work.listed, where)[0])

    return runs


@pytest.mark.parametrize("source", SURVEYED, ids=SURVEYED)
def test_the_store_is_pinned_and_every_document_reads_back_as_its_run(
    source: str, tmp_path: Path
) -> None:
    """The seventh output drifts silently without this pin: the store's files and index byte for byte, and each document read back by the bench's own reader as the run it came from.

    The index runs 1..N in the summaries' order under the summaries' ids and the registry's
    source name, the slot under the adapter's; each document's turns
    (roles, texts, calls, kinds) are the scrubbed run's, its slot the run's facts under the
    bench's writer, and the writer keeps to the spec's shape: an action marker per action on an
    agent step, no executor on any action, a type on an observation alone, the model at the
    trajectory's agent and on no step.
    """

    (tmp_path / "survey").mkdir()
    (tmp_path / "again").mkdir()
    options = options_of(PINNED, source, tmp_path / "survey")
    survey(options)
    store = options.out / FOLDER

    assert files_in(store) == files_in(DATA / source / FOLDER)
    index = [
        IndexLine.model_validate_json(line)
        for line in (store / INDEX).read_text(encoding="utf-8").splitlines()
    ]
    runs = runs_in(source, tmp_path / "again")
    assert [line.position for line in index] == list(range(1, len(runs) + 1))
    assert [line.raw_session_sha256 for line in index] == [
        summary.raw_session_sha256
        for summary in summaries_in(options.out / "summaries.jsonl")
    ]
    for line, run in zip(index, runs, strict=True):
        root = read_back((store / f"{line.hash}{SUFFIX}").read_bytes())
        messages = turns_of(atif.turns_of(root, SOURCE, "document"), run.pillar, SOURCE)
        assert shapes(messages) == shapes(run.messages)
        assert (
            root.record.trajectory_id
            == line.raw_session_sha256
            == session_id(run.messages)
        )
        slot = atif.trajectory_slot(root, SOURCE, "document")
        assert slot is not None
        assert slot.writer == BenchWriter(code=CODE)
        assert slot.model_dump(exclude={"writer", "companion"}) == run.model_dump(
            exclude=NOT_IN_SLOT
        )
        assert (line.source_id, line.source, line.pillar) == (
            run.source_id,
            source,
            run.pillar,
        )
        body = root.record.trajectory
        assert body.agent.name == run.source
        assert (
            None if body.agent.model is None else body.agent.model.name
        ) == run.session_model
        for each in root.steps:
            actions = each.actions or []
            assert sum(
                1 for part in each.content or [] if part.type == "action"
            ) == len(actions)
            assert each.model is None
            assert all(action.executor is None for action in actions)
            assert all(
                (action.type is None) == (action.name != "observation")
                for action in actions
            )


def test_the_mapping_table_holds_for_every_turn_shape_and_reads_back_exactly() -> None:
    """One hand-written run with every shape the table names must come back as itself.

    A system turn, a rebuilt opener, an assistant turn with a bare-string call, a call with no
    arguments and an object call, results under the tool and the user role, a result past the
    calls, an assistant turn without text, and a rebuilt closing answer.
    """

    run = example_run(
        [
            message("system", "be brief", "system"),
            message("user", "fix it", "human", provenance="rebuilt"),
            message(
                "assistant",
                "looking",
                "assistant",
                [
                    ToolCall(name="bash", arguments="ls -a"),
                    ToolCall(name="read", arguments=None),
                    ToolCall(name="edit", arguments={"path": "a", "n": None}),
                ],
            ),
            message("tool", "a b", "tool_result"),
            message("user", "file a", "tool_result"),
            message("tool", "", "tool_result"),
            message("tool", "an extra observation", "tool_result"),
            message("assistant", "", "assistant"),
            message("assistant", "done", "assistant", provenance="rebuilt"),
        ],
        answer_placement="nowhere",
        dated={"at": "2026-01-01T00:00:00Z", "kind": "event timestamp"},
        facts={"retries": 2},
        figures={"reward": 0.5},
        problems=("message without content",),
    )

    steps = steps_of(run.messages)

    slot = {
        NAMESPACE: {"role": "assistant", "kind": "assistant", "provenance": "recorded"}
    }
    assert steps[0] == {
        "step_id": 1,
        "source": "system",
        "content": text("be brief"),
        "extensions": {
            NAMESPACE: {"role": "system", "kind": "system", "provenance": "recorded"}
        },
    }
    assert steps[1] == {
        "step_id": 2,
        "source": "user",
        "content": text("fix it"),
        "extensions": {
            NAMESPACE: {"role": "user", "kind": "human", "provenance": "rebuilt"}
        },
    }
    assert steps[2] == {
        "step_id": 3,
        "source": "agent",
        "content": [
            *text("looking"),
            *({"type": "action", "action_id": f"3-{n}"} for n in (1, 2, 3)),
            {"type": "action", "action_id": "3-obs-1"},
        ],
        "actions": [
            {
                "action_id": "3-1",
                "name": "bash",
                "output": text("a b"),
                "extensions": {
                    NAMESPACE: {
                        "arguments": "ls -a",
                        "result": {
                            "role": "tool",
                            "kind": "tool_result",
                            "provenance": "recorded",
                        },
                    }
                },
            },
            {
                "action_id": "3-2",
                "name": "read",
                "output": text("file a"),
                "extensions": {
                    NAMESPACE: {
                        "result": {
                            "role": "user",
                            "kind": "tool_result",
                            "provenance": "recorded",
                        }
                    }
                },
            },
            {
                "action_id": "3-3",
                "name": "edit",
                "arguments": {"path": "a", "n": None},
                "output": text(""),
                "extensions": {
                    NAMESPACE: {
                        "result": {
                            "role": "tool",
                            "kind": "tool_result",
                            "provenance": "recorded",
                        }
                    }
                },
            },
            {
                "action_id": "3-obs-1",
                "type": "internal",
                "name": "observation",
                "output": text("an extra observation"),
                "extensions": {
                    NAMESPACE: {
                        "result": {
                            "role": "tool",
                            "kind": "tool_result",
                            "provenance": "recorded",
                        }
                    }
                },
            },
        ],
        "extensions": slot,
    }
    assert steps[3] == {"step_id": 4, "source": "agent", "extensions": slot}
    assert steps[4] == {
        "step_id": 5,
        "source": "agent",
        "content": text("done"),
        "extensions": {
            NAMESPACE: {
                "role": "assistant",
                "kind": "assistant",
                "provenance": "rebuilt",
            }
        },
    }

    records = records_of(run, CODE, REPOSITORY_READ)
    root = read_back(document_text(records).encode("utf-8"))
    assert shapes(
        turns_of(atif.turns_of(root, SOURCE, "d"), "coding", SOURCE)
    ) == shapes(run.messages)
    assert root.record.trajectory.status == "completed"
    assert (
        root.record.trajectory.step_count,
        root.record.trajectory.first_step_id,
    ) == (5, 1)
    slot_read = atif.trajectory_slot(root, SOURCE, "d")
    assert slot_read is not None
    assert slot_read.companion == REPOSITORY_READ
    assert slot_read.dated == run.dated
    assert (slot_read.facts, slot_read.figures, slot_read.problems) == (
        run.facts,
        run.figures,
        run.problems,
    )
    assert slot_read.answer_placement == "nowhere"
    assert atif.step_model(root) == "example/model"


def test_a_result_with_no_agent_step_before_it_rides_an_agent_step_of_its_own() -> None:
    """The one shape the round trip does not keep, pinned as the table says it.

    A tool result before any assistant turn, or after a human turn, gets an agent step with no
    text and no labels, which reads back as an assistant turn without text before the tool turn.
    """

    run = example_run(
        [
            message("user", "go", "human"),
            message("tool", "an orphan", "tool_result"),
            message("assistant", "done", "assistant"),
        ]
    )

    steps = steps_of(run.messages)

    assert steps[1] == {
        "step_id": 2,
        "source": "agent",
        "content": [{"type": "action", "action_id": "2-obs-1"}],
        "actions": [
            {
                "action_id": "2-obs-1",
                "type": "internal",
                "name": "observation",
                "output": text("an orphan"),
                "extensions": {
                    NAMESPACE: {
                        "result": {
                            "role": "tool",
                            "kind": "tool_result",
                            "provenance": "recorded",
                        }
                    }
                },
            }
        ],
    }
    root = read_back(document_text(records_of(run, CODE, None)).encode("utf-8"))
    assert [
        (m.role, m.text, m.kind)
        for m in turns_of(atif.turns_of(root, SOURCE, "d"), "coding", SOURCE)
    ] == [
        ("user", "go", "human"),
        ("assistant", "", "assistant"),
        ("tool", "an orphan", "tool_result"),
        ("assistant", "done", "assistant"),
    ]


def test_a_document_with_a_cut_tool_output_reads_back_as_its_run_whole() -> None:
    """A tool output the build cut, stored as the form's three fields in a data part, comes back through run_in as the same TruncatedText on the same turn, so the run read from the store hashes as the survey hashed it.

    Before, the store's reader joined the output's text parts alone, so a cut output read back as
    an empty text and the session id moved.
    """

    part = TruncatedText(
        kind="truncated", head="line 1\n", tail="line 9\n", dropped_tokens=7
    )
    run = example_run(
        [
            message("user", "go", "human"),
            message(
                "assistant",
                "",
                "assistant",
                [ToolCall(name="bash", arguments={"c": "ls"})],
            ),
            Message(
                role="tool",
                text=part,
                tool_calls=[],
                kind="tool_result",
                provenance="recorded",
            ),
            message("assistant", "done", "assistant"),
        ]
    )

    back = run_in(
        document_text(records_of(run, CODE, None)).encode("utf-8"), SOURCE, "document"
    )

    assert back.messages == run.messages
    assert back.messages[2].text == part
    assert session_id(back.messages) == session_id(run.messages)
    assert back.model_dump(exclude={"messages"}) == run.model_dump(exclude={"messages"})


def test_a_run_of_no_turns_is_a_document_of_no_steps() -> None:
    """A refused row stands as an empty run, which is a trajectory with no step, no first_step_id and no status, its problem in the slot."""

    run = example_run([], ended=False, problems=("a refusal's kind",), resolved=None)

    root = read_back(document_text(records_of(run, CODE, None)).encode("utf-8"))

    assert root.steps == []
    body = root.record.trajectory
    assert (body.step_count, body.first_step_id, body.status) == (0, None, None)
    slot = atif.trajectory_slot(root, SOURCE, "d")
    assert slot is not None
    assert slot.problems == ("a refusal's kind",)
    assert list(atif.turns_of(root, SOURCE, "d")) == []


def test_a_document_is_named_by_its_content_so_one_content_is_one_file(
    tmp_path: Path,
) -> None:
    """The same run written twice is one file under one sha256 name; a run that differs in one stored fact is another file; the stem is the index's hash."""

    run = example_run([message("user", "go", "human")])

    first = write_document(tmp_path, run, CODE, None)
    again = write_document(tmp_path, run, CODE, None)
    other = write_document(
        tmp_path, run.model_copy(update={"source_id": "example-run-2"}), CODE, None
    )

    assert first == again != other
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        f"{digest}{SUFFIX}" for digest in (first, other)
    )
    assert re.fullmatch(r"[0-9a-f]{64}", first)
    assert not list(tmp_path.glob("*.part"))


def test_a_planted_value_is_in_the_document_and_in_no_name_or_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The document is the record and the names and lines are not: a path-shaped value in a run's text, and its relative form as the id (the id's rule admits no absolute path), reach its document and no file name, index key or printed line."""

    planted_id = PLANTED.removeprefix("/")
    run = example_run(
        [message("user", f"see {PLANTED}", "human")],
        source_id=planted_id,
        task=PLANTED,
    )
    digest = write_document(tmp_path, run, CODE, None)
    document = (tmp_path / f"{digest}{SUFFIX}").read_text(encoding="utf-8")
    assert PLANTED in document and f'"{planted_id}"' in document
    assert planted_id not in digest

    base = rows_of(PINNED, "example-issues")[0]
    events = json.loads(str(base["trajectory"]))
    for event in events["events"]:
        if event["type"] == "prompt":
            event["messages"][-1]["content"] += f" see {PLANTED}"
    rows = [{**base, "trajectory": json.dumps(events)}]
    (tmp_path / "survey").mkdir()
    options = options_of(PINNED, "example-issues", tmp_path / "survey")
    options = replace(
        options,
        source=replace(
            options.source,
            entries=(
                entry_of(
                    str(rows_file(PINNED, "example-issues", tmp_path / "survey", rows))
                ),
            ),
        ),
    )

    survey(options)

    printed = capsys.readouterr()
    assert PLANTED not in printed.out + printed.err
    store = options.out / FOLDER
    assert all(PLANTED not in path.name for path in store.iterdir())
    (line,) = [
        IndexLine.model_validate_json(text)
        for text in (store / INDEX).read_text(encoding="utf-8").splitlines()
    ]
    assert PLANTED not in line.hash + line.raw_session_sha256 + line.source
    assert PLANTED in (store / f"{line.hash}{SUFFIX}").read_text(encoding="utf-8")


def test_the_writer_is_one_of_two_declared_forms_and_never_blank() -> None:
    """Who wrote a document is the bench under its code id or verbatim at its exact npm version.

    Both forms build; a blank, a bare word or a version outside semver.org's grammar is refused;
    a slot without a writer is refused; and every Run fact but the messages and the companion
    path has its field in the slot.
    """

    adapter = TypeAdapter(Writer)

    assert adapter.validate_python(
        {"kind": "bench", "code": CODE.model_dump()}
    ) == BenchWriter(code=CODE)
    assert adapter.validate_python(
        {"kind": "verbatim", "version": VERBATIM_VERSION}
    ) == VerbatimWriter(version=VERBATIM_VERSION)
    for bad in (
        {"kind": "verbatim", "version": " "},
        {"kind": "verbatim", "version": "next"},
        {"kind": "verbatim", "version": "01.2.3"},
        {"kind": "verbatim", "version": "1.2.3-alpha..1"},
        {"kind": "verbatim", "version": "1.2.3-01"},
        {"kind": "verbatim"},
        {"kind": "bench"},
        {},
        None,
        {"kind": "bench", "code": {"kind": "unrecorded"}},
    ):
        with pytest.raises(ValidationError):
            adapter.validate_python(bad)

    facts = example_run([]).model_dump(exclude=NOT_IN_SLOT)
    with pytest.raises(RefusalError, match="writer"):
        TrajectorySlot.model_validate({**facts, "companion": None})
    assert set(Run.model_fields) - NOT_IN_SLOT <= set(TrajectorySlot.model_fields)
    assert TrajectorySlot.model_validate(
        {
            **facts,
            "companion": None,
            "writer": {"kind": "verbatim", "version": VERBATIM_VERSION},
        }
    ).writer == VerbatimWriter(version=VERBATIM_VERSION)


@pytest.mark.parametrize(
    ("records", "refusal"),
    [
        ([], "example: d has no line"),
        (
            [{"schema_version": "ATIF-v1.8", "agent": {"name": "a"}, "steps": []}],
            f"example: d line 1 declares a schema_version other than {SCHEMA_VERSION}",
        ),
        (
            [
                {
                    "type": "step",
                    "trajectory_id": "t",
                    "step": {"step_id": 1, "source": "user"},
                }
            ],
            "example: d line 1 is not a meta record",
        ),
        (
            [
                {
                    "type": "meta",
                    "meta": {
                        "schema_version": SCHEMA_VERSION,
                        "document_type": "events",
                    },
                }
            ],
            "example: d line 1 declares a document type other than trajectories",
        ),
        (
            [HEADER, {"type": "event", "event": {}}],
            "example: d line 2 is an event record in a trajectories document",
        ),
        ([HEADER, HEADER], "example: d line 2: a second meta record"),
        ([HEADER, {"type": 7}], "example: d line 2 has no record type"),
        ([HEADER, step(1)], "example: d line 2: a step before its trajectory record"),
        (
            [HEADER, trajectory(), trajectory()],
            "example: d line 3: a trajectory id twice",
        ),
        (
            [HEADER, trajectory(), step(2)],
            "example: d line 3: a step out of the contiguous ascending order",
        ),
        (
            [
                HEADER,
                trajectory(),
                step(1),
                step(2),
                delta("child", "t", 3),
                step(3, trajectory_id="child"),
                step(5, trajectory_id="child"),
            ],
            "example: d line 7: a step out of the contiguous ascending order",
        ),
        (
            [
                HEADER,
                {**trajectory(), "session_id": "s"},
                {"type": "session", "session_id": "s", "session": {}},
            ],
            "example: d line 3: a session record after a trajectory carrying its id",
        ),
        (
            [
                HEADER,
                {**trajectory(), "session_id": "s"},
                {**step(1), "session_id": "other"},
            ],
            "example: d line 3: a step under another session than its trajectory's",
        ),
        (
            [HEADER, trajectory(step_count=2), step(1)],
            "example: d trajectory 1: a step_count other than its steps' count",
        ),
        (
            [
                HEADER,
                trajectory(),
                step(1, "agent", actions=[{"action_id": "c", "name": "x"}]),
                step(2, "agent", actions=[{"action_id": "c", "name": "y"}]),
            ],
            "example: d trajectory 1: an action id twice",
        ),
        ([HEADER, {"type": []}], "example: d line 2 has no record type"),
        (
            [HEADER, delta("child", "t", 2), trajectory()],
            "example: d line 2: a delta trajectory before its parent record",
        ),
        (
            [
                HEADER,
                trajectory(),
                step(1),
                delta("child", "t", 4),
                step(4, trajectory_id="child"),
            ],
            "example: d trajectory 2: an inherited step the parent chain does not supply",
        ),
        (
            [HEADER, trajectory(first_step_id=5)],
            "example: d line 2: a first step id other than 1 with no step excluded",
        ),
        (
            [previewing({"step_count": 2}), trajectory(step_count=1), step(1)],
            "example: d header trajectory preview 1: a step_count other than its body record's",
        ),
        (
            [previewing({}, "u"), trajectory()],
            "example: d header trajectory preview 1: a preview of a trajectory the body does not hold",
        ),
        (
            [
                {
                    **HEADER,
                    "meta": {
                        **HEADER["meta"],
                        "manifest": {
                            "sessions": [
                                {
                                    "type": "session",
                                    "session_id": "s",
                                    "session": {"title": "a"},
                                }
                            ]
                        },
                    },
                },
                {"type": "session", "session_id": "s", "session": {"title": "b"}},
            ],
            "example: d header session preview 1: a title other than its body record's",
        ),
    ],
    ids=[
        "no line",
        "a v1 document by its version",
        "a header that is no meta record",
        "an events document",
        "an event record",
        "a second header",
        "a record type that is no text",
        "a step before its trajectory",
        "a trajectory id twice",
        "a step out of order",
        "a step out of order past the first step id",
        "a session after its trajectory",
        "a step under another session",
        "a step count against the steps",
        "an action id twice in a trajectory",
        "a record type that is a list",
        "a delta trajectory before its parent",
        "an inherited gap",
        "a first step past 1 with no step excluded",
        "a preview against its body",
        "a preview of no body trajectory",
        "a session preview against its body",
    ],
)
def test_a_document_outside_the_ordering_rules_is_refused_by_place_and_kind(
    records: list[object], refusal: str
) -> None:
    """Each rule of the spec's record ordering, and the header's version and type, refuses by the line and the kind, never a value."""

    with pytest.raises(RowShapeError, match=f"^{re.escape(refusal)}$"):
        atif.document_of(records, SOURCE, "d")


def test_a_record_outside_its_contract_and_a_slot_outside_its_model_are_refused_by_place() -> (
    None
):
    """A stray key on a step, a content part carrying another type's payload, and a bench slot missing a label each refuse naming the line and the field, never the value planted beside them."""

    cases: list[tuple[list[object], str]] = [
        (
            [
                HEADER,
                trajectory(),
                {**step(1), "step": {"step_id": 1, "source": "user", "stray": PLANTED}},
            ],
            "line 3",
        ),
        (
            [
                HEADER,
                trajectory(),
                step(1, content=[{"type": "text", "action_id": PLANTED}]),
            ],
            "line 3",
        ),
        (
            [
                HEADER,
                trajectory(),
                step(1, extensions={NAMESPACE: {"role": "user", "kind": "human"}}),
            ],
            f"step 1 {NAMESPACE}",
        ),
        (
            [
                HEADER,
                trajectory(
                    extensions={
                        NAMESPACE: {
                            "writer": {"kind": "bench", "code": CODE.model_dump()}
                        }
                    }
                ),
            ],
            f"trajectory {NAMESPACE}",
        ),
    ]
    for records, place in cases:
        with pytest.raises(
            RowShapeError, match=f"^example: d {re.escape(place)}"
        ) as raised:
            document = atif.document_of(records, SOURCE, "d")
            root = atif.root_of(document, SOURCE, "d")
            list(atif.turns_of(root, SOURCE, "d"))
            atif.trajectory_slot(root, SOURCE, "d")
        assert PLANTED not in str(raised.value)


def test_an_unknown_record_type_is_skipped_and_the_root_is_the_one_trajectory_without_a_parent() -> (
    None
):
    """The spec has a reader skip a record of a type it does not list; the bench reads the root trajectory alone, and a document with none or two is refused by their count."""

    extra = {"type": "annotation-of-tomorrow", "data": {}}
    document = atif.document_of(
        [HEADER, extra, trajectory(), step(1, content=text("hi")), extra], SOURCE, "d"
    )
    assert [t.record.trajectory_id for t in document.trajectories] == ["t"]
    assert list(atif.turns_of(atif.root_of(document, SOURCE, "d"), SOURCE, "d")) == [
        ("user", "hi", [])
    ]

    child = trajectory("child", parent_trajectory_id="t")
    assert (
        atif.root_of(
            atif.document_of([HEADER, trajectory(), child], SOURCE, "d"), SOURCE, "d"
        ).record.trajectory_id
        == "t"
    )
    with pytest.raises(
        RowShapeError, match=r"^example: d has 0 root trajectories, not one$"
    ):
        atif.root_of(atif.document_of([HEADER, child], SOURCE, "d"), SOURCE, "d")
    with pytest.raises(
        RowShapeError, match=r"^example: d has 2 root trajectories, not one$"
    ):
        atif.root_of(
            atif.document_of([HEADER, trajectory(), trajectory("u")], SOURCE, "d"),
            SOURCE,
            "d",
        )


def test_the_reader_takes_what_the_spec_has_it_take() -> None:
    """A header field the contract does not know is dropped, a preview that agrees reads, a delta trajectory whose parent supplies its inherited steps reads, and an action's empty output is a tool turn without text where an omitted output is none."""

    header = previewing({"step_count": 1, "agent": {"name": "example-agent"}})
    header["meta"]["tomorrow"] = {"x": 1}
    actions = [
        {"action_id": "a", "name": "x", "output": []},
        {"action_id": "b", "name": "y"},
    ]
    records = [
        header,
        trajectory(step_count=1),
        step(1, "agent", content=text("go"), actions=actions),
        delta("child", "t", 2),
        step(2, trajectory_id="child", content=text("more")),
    ]

    document = atif.document_of(records, SOURCE, "d")

    assert document.meta.document_type == "trajectories"
    assert [t.record.trajectory_id for t in document.trajectories] == ["t", "child"]
    root = atif.root_of(document, SOURCE, "d")
    assert list(atif.turns_of(root, SOURCE, "d")) == [
        ("assistant", "go", [("x", None), ("y", None)]),
        ("tool", "", []),
    ]


@pytest.mark.parametrize(
    ("record", "field"),
    [
        (
            step(
                1,
                "agent",
                actions=[
                    {
                        "action_id": "a",
                        "name": "x",
                        "approval": {"decision": "maybe", "authority": "user"},
                    }
                ],
            ),
            "decision",
        ),
        (step(1, event_ids=[""]), "event_ids"),
        (step(1, "agent", metrics={"cache_read_tokens": 1}), "cache_read_tokens"),
        (
            step(1, content=[{"type": "image", "source": {"media_type": "image/png"}}]),
            "digest",
        ),
        (step(1, modified_fields={"content": {}}), "truncation"),
        (step(1, "agent", metrics={"cost_usd": "1.5"}), "cost_usd"),
        (
            step(1, "agent", actions=[{"action_id": "a", "name": "x", "errored": 1}]),
            "errored",
        ),
        (step(1, "agent", metrics={"prompt_token_ids": [True]}), "prompt_token_ids"),
        (
            step(
                1, "agent", actions=[{"action_id": "a", "name": "x", "errored": None}]
            ),
            "errored",
        ),
        (
            step(1, "agent", actions=[{"action_id": "a", "name": "x", "output": None}]),
            "output",
        ),
        (step(1, event_ids=None), "event_ids"),
        (step(1, "agent", metrics={"cost_usd": None}), "cost_usd"),
        (step(1, "agent", model={"reasoning_effort": None}), "reasoning_effort"),
    ],
    ids=[
        "an approval decision outside the three",
        "an empty event id",
        "a cache count without its input count",
        "an image with neither digest nor uri",
        "a modification of nothing",
        "an amount in quotes",
        "a flag as a number",
        "a token id as a flag",
        "a null where a flag may be omitted",
        "a null where an output may be omitted",
        "a null where event ids may be omitted",
        "a null where an amount may be omitted",
        "a null where an effort may be omitted",
    ],
)
def test_the_contract_refuses_what_the_published_schema_refuses(
    record: dict[str, object], field: str
) -> None:
    """The published schema's composed rules hold in the contract too: an enum, a minLength on list items, dependentRequired, anyOf, minProperties, the strict JSON types, and no null where an optional property may be omitted.

    Each record fails the published schema, the builder's one-time control, and the contract
    refuses it by the field's place.
    """

    with pytest.raises(
        RowShapeError, match=f"^example: d line 3: .*{re.escape(field)}"
    ):
        atif.document_of([HEADER, trajectory(), record], SOURCE, "d")


def test_a_v1_document_as_bytes_is_refused_by_its_version_in_both_spellings() -> None:
    """A v1 trajectory.json, minified on one line or pretty-printed over many, reaches the reader outside the declaring source and is refused at line 1 by its declared version, never by its text."""

    v1 = {
        "schema_version": "ATIF-v1.8",
        "session_id": PLANTED,
        "agent": {"name": PLANTED},
        "steps": [{"step_id": 1, "source": "user", "message": PLANTED}],
    }

    for data in (
        json.dumps(v1).encode("utf-8"),
        json.dumps(v1, indent=2).encode("utf-8"),
    ):
        with pytest.raises(
            RowShapeError,
            match=rf"^example: d line 1 declares a schema_version other than {SCHEMA_VERSION}$",
        ):
            atif.document_in(data, SOURCE, "d")

    with pytest.raises(RowShapeError, match=r"^example: d line 2: json_invalid$"):
        atif.document_in(
            json.dumps(HEADER).encode("utf-8") + b"\n{not json\n", SOURCE, "d"
        )


def test_verbatims_own_document_reads_as_the_session_and_the_writer_agrees_on_the_parts_both_write() -> (
    None
):
    """The document verbatim wrote over the hand-written four-row Claude Code session reads back as the session's four turns, and the bench's writer over the same four turns writes the same steps on every part both write.

    Both write: each step's source, its text parts, an action marker per action, and each
    action's name, arguments and output text; the trajectory's session model, root lineage, step
    count and first step id. Both write the status and differ: running for verbatim, completed
    for the bench, whose run ended by its own step. By design verbatim alone writes: the ids (its
    native call ids, the session id), the times, the stop reasons, the metrics, the agent's version, the
    environment, the session record, the header's create time and preview, the model again on
    each agent step, and its own namespace; the agent's name is the harness for verbatim and the
    source for the bench; the bench alone writes its slot under fyi.thirdviewbench.
    """

    assert VERBATIM_VERSION in (VERBATIM / "written-by.txt").read_text(encoding="utf-8")
    theirs = read_back((VERBATIM / "run.atif.jsonl").read_bytes(), "verbatim")
    assert list(atif.turns_of(theirs, SOURCE, "verbatim")) == SESSION_TURNS
    assert atif.step_model(theirs) == "claude-sonnet-4-5"
    assert atif.trajectory_slot(theirs, SOURCE, "verbatim") is None

    run = example_run(
        [
            message("user", "Rename the config loader.", "human"),
            message(
                "assistant",
                "Reading it first.",
                "assistant",
                [
                    ToolCall(
                        name="Read",
                        arguments={"file_path": "/example/workspace/src/config.ts"},
                    )
                ],
            ),
            message("user", "export function loadConfig() {}", "tool_result"),
            message(
                "assistant",
                "The loader lives in src/config.ts; renaming it next.",
                "assistant",
            ),
        ],
        session_model="claude-sonnet-4-5",
    )
    ours = read_back(document_text(records_of(run, CODE, None)).encode("utf-8"))

    def shared(trajectory: atif.ReadTrajectory) -> object:
        body = trajectory.record.trajectory
        return (
            None if body.agent.model is None else body.agent.model.name,
            body.ancestor_trajectory_ids,
            body.trajectory_depth,
            body.step_count,
            body.first_step_id,
            [
                (
                    each.source,
                    [part.text for part in each.content or [] if part.type == "text"],
                    sum(1 for part in each.content or [] if part.type == "action"),
                    [
                        (
                            action.name,
                            action.arguments,
                            [part.text for part in action.output or []],
                        )
                        for action in each.actions or []
                    ],
                )
                for each in trajectory.steps
            ],
        )

    assert shared(ours) == shared(theirs)
    assert shapes(
        turns_of(atif.turns_of(ours, SOURCE, "ours"), "coding", SOURCE)
    ) == shapes(run.messages)


def test_the_bench_slot_models_round_trip_their_json_and_leave_out_what_is_absent() -> (
    None
):
    """The labels and the action slot write what they hold and nothing for None, so a document carries no null the spec would read as a zero; the trajectory slot writes its nulls, the run's own unknowns."""

    assert TurnLabels(
        role="user", kind="tool_result", provenance="recorded"
    ).model_dump(mode="json") == {
        "role": "user",
        "kind": "tool_result",
        "provenance": "recorded",
    }
    assert ActionSlot().model_dump(mode="json") == {}
    assert ActionSlot(arguments="ls").model_dump(mode="json") == {"arguments": "ls"}
    slot = TrajectorySlot(
        writer=BenchWriter(code=CODE),
        companion=None,
        **example_run([], resolved=None, session_model=None).model_dump(
            exclude=NOT_IN_SLOT
        ),
    )
    dumped = slot.model_dump(mode="json")
    assert (
        dumped["resolved"],
        dumped["session_model"],
        dumped["companion"],
        dumped["problems"],
    ) == (None, None, None, [])
    assert TrajectorySlot.model_validate(dumped) == slot


def test_a_cut_tool_result_rides_as_one_data_part_with_the_stored_forms_fields_and_reads_back_as_itself() -> (
    None
):
    """A tool result the build cut is one data part on its action's output, the stored form's kind, head, tail and dropped_tokens as they are.

    No marker and no join of the two ends enters the document, and the bench's reader takes it
    back under the action's slot.

    A document without the slot keeps a data part as data, so a foreign document's data is never
    read as a cut, and a slotted data part outside the form is refused by its place and kind.
    """

    part = TruncatedText(
        kind="truncated", head="line 1\n", tail="line 9\n", dropped_tokens=7
    )
    run = example_run(
        [
            message("user", "go", "human"),
            message(
                "assistant",
                "",
                "assistant",
                [ToolCall(name="bash", arguments={"c": "ls"})],
            ),
            Message(
                role="tool",
                text=part,
                tool_calls=[],
                kind="tool_result",
                provenance="recorded",
            ),
            message("assistant", "done", "assistant"),
        ]
    )

    steps = steps_of(run.messages)
    document = document_text(records_of(run, CODE, None))
    root = read_back(document.encode("utf-8"))

    assert steps[1]["actions"][0]["output"] == [
        {
            "type": "data",
            "data": {
                "kind": "truncated",
                "head": "line 1\n",
                "tail": "line 9\n",
                "dropped_tokens": 7,
            },
        }
    ]
    assert "tokens dropped" not in document
    assert shapes(
        list(turns_of(atif.turns_of(root, SOURCE, "d"), "coding", SOURCE))
    ) == shapes(run.messages)

    foreign = [
        HEADER,
        trajectory("t"),
        step(
            1,
            "agent",
            actions=[
                {
                    "action_id": "a",
                    "name": "bash",
                    "output": [{"type": "data", "data": part.model_dump()}],
                }
            ],
            content=[{"type": "action", "action_id": "a"}],
        ),
    ]
    data = "".join(json.dumps(record) + "\n" for record in foreign).encode("utf-8")
    assert [
        (m.role, m.text)
        for m in turns_of(atif.turns_of(read_back(data), SOURCE, "d"), "coding", SOURCE)
    ] == [("assistant", ""), ("tool", "")]

    slotted_wrong = json.loads(document.splitlines()[3])
    slotted_wrong["step"]["actions"][0]["output"] = [
        {"type": "data", "data": {"kind": "truncated", "head": PLANTED}}
    ]
    lines = document.splitlines()
    lines[3] = json.dumps(slotted_wrong)
    with pytest.raises(RowShapeError) as refusal:
        list(
            atif.turns_of(
                read_back("\n".join(lines).encode("utf-8") + b"\n"), SOURCE, "d"
            )
        )
    assert "step 2 action 1 output" in str(refusal.value)
    assert PLANTED not in str(refusal.value)


def test_the_slot_s_companion_read_carries_a_part_at_least_and_round_trips() -> None:
    """A companion read on the slot carries an opener read, a field read or both, and one with neither is refused at the opener's slot by the rule's sentence.

    A sibling read beside a field read and a repository read alone round-trip through the slot's
    JSON, the sibling's document named by its hash alone.
    """

    facts = example_run([]).model_dump(exclude=NOT_IN_SLOT)
    writer = {"kind": "bench", "code": CODE.model_dump()}
    with pytest.raises(RefusalError) as refused:
        validated(
            {**facts, "writer": writer, "companion": {"opener": None, "field": None}},
            TrajectorySlot,
        )

    assert refused.value.problems() == [
        "companion.opener: has neither an opener read nor a field read"
    ]
    both = CompanionRead(
        opener=SiblingOpened(
            kind="sibling", key_fields=("harness", "lease"), sibling="a" * 64
        ),
        field=FieldRead(column="domain", text="mathematics"),
    )
    for read in (both, REPOSITORY_READ, None):
        slot = TrajectorySlot.model_validate(
            {
                **facts,
                "writer": writer,
                "companion": None if read is None else read.model_dump(mode="json"),
            }
        )
        assert slot.companion == read
        assert TrajectorySlot.model_validate_json(slot.model_dump_json()) == slot

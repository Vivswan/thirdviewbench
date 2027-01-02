"""thirdviewbench root build and root check over the two format booleans of a session.

The writer derives them from the messages by the survey's rule, one log per shape the rule reads; a
disagreeing record is refused by field alone; a line holding either as no strict boolean is refused
by the writer, and a stored row holding either so by the check, each by file, position and field; a
reply nested past the interpreter's depth derives without a crash at the writer and stores at the
check. The check reads the booleans as the row stores them, the survey's reading, which the lean
form cannot redo, so a flipped value under its row is no longer a line of the check. The directive
phrases are the survey's own pins'.
"""

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.root import (
    CONTINUATIONS,
    SESSIONS,
    SIMILAR,
    SUBAGENT,
    TASK,
    TASKS,
    message,
    rewritten_row,
    scratch_tiers,
    session_row,
    with_sessions,
)
from helpers.root_build import (
    AGENT,
    PROMPT,
    RECORDS,
    SENTINEL,
    build,
    files_of,
    input_file,
    named,
    run,
)

from thirdviewbench.contracts.build import BuildReport
from thirdviewbench.contracts.store import SessionRow
from thirdviewbench.contracts.survey.run import Message
from thirdviewbench.contracts.survey.summary import Tags
from thirdviewbench.data.store import SESSIONS_TABLE, read_rows

# One exchange per shape the rule reads, with the pair it sets: a directive in the opening user turn, in a later turn, in both, three assistant turns of one JSON value, two such turns (under the floor), in a system turn alone (never read), and none.
SHAPES: dict[str, tuple[list[Message], tuple[bool, bool]]] = {
    "opening-directive": (
        [
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="Plan the beds for spring. Respond in JSON only.",
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text='{"beds": 3}',
            ),
        ],
        (True, False),
    ),
    "later-directive": (
        [
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="Plan the beds for spring.",
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text="Three beds: beans, squash, greens.",
            ),
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="Use bullet points for the steps.",
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text="- dig\n- sow\n- water",
            ),
        ],
        (False, True),
    ),
    "assistant-protocol": (
        [
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="Plan the beds for spring.",
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text='{"beds": 3}',
            ),
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="And the herb bed?",
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text='{"beds": 4}',
            ),
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="And the berries?",
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text='{"beds": 5}',
            ),
        ],
        (False, True),
    ),
    "opening-and-later-directive": (
        [
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="Plan the beds for spring. Respond in JSON only.",
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text='{"beds": 3}',
            ),
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="Use bullet points for the steps.",
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text="- dig\n- sow\n- water",
            ),
        ],
        (True, True),
    ),
    "two-json-turns": (
        [
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="Plan the beds for spring.",
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text='{"beds": 3}',
            ),
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="And the herb bed?",
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text='{"beds": 4}',
            ),
        ],
        (False, False),
    ),
    "system-directive": (
        [
            Message(
                role="system",
                kind="system",
                provenance="recorded",
                text="Respond in JSON only.",
            ),
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="Plan the beds for spring.",
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text="Three beds: beans, squash, greens.",
            ),
        ],
        (False, False),
    ),
    "plain": (
        [
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="Plan the beds for spring.",
            ),
            Message(
                role="assistant",
                kind="assistant",
                provenance="recorded",
                text="Three beds: beans, squash, greens.",
            ),
        ],
        (False, False),
    ),
}

# The two fields, as the contract names them.
FIELDS = list(Tags.model_fields)

# The lines the trajectory and the continuation earn once the sessions file is refused whole: every reference dangles.
DANGLING = [
    f"trajectories: {TASKS}: row 1: session_sha256 names a session its source lacks",
    f"continuations: {CONTINUATIONS}: row 1: names a session its source lacks",
]

# Every text of the shapes' messages, which no problem and no stderr line may carry.
TEXTS = [message.text for messages, _ in SHAPES.values() for message in messages]

# The two booleans as JSON and as Python would spell them, which no value-free diagnostic carries.
SPELLINGS = ("true", "false", "True", "False")

# The row of the planted session, a plain user turn, under a key of its own.
PLANTED = "planted"

# The key left out of a stored line.
MISSING = object()

# What a planted row may hold in a boolean column in place of a strict boolean, each with the Arrow type the column is written under: a null,
# the row's one form of a missing key, and the two values pydantic's lax mode would read as a boolean.
UNFIT: dict[str, tuple[object, pa.DataType]] = {
    "missing": (None, pa.bool_()),
    "the text false": ("false", pa.large_string()),
    "the count 0": (0, pa.int64()),
}

# What a planted file may hold in a boolean column in place of a strict boolean, each with the Arrow type the column is written under, since the store's own schema admits no other:
# the two values pydantic's lax mode would read as a boolean, and a null, the row's one form of a missing key.
UNFIT_IN_A_ROW: dict[str, tuple[object, pa.DataType]] = {
    "the text false": ("false", pa.large_string()),
    "the count 0": (0, pa.int64()),
    "null": (None, pa.bool_()),
}

# A reply nested past the interpreter's depth, which json.loads ends with a RecursionError.
DEEP = "[" * 10000 + "]" * 10000


def records_of() -> list[dict[str, Any]]:
    """One record of the agentic source per shape, keyed by its shape's name, the first carrying a trajectory of its own, so the tier is a complete root: a root without a pointer is in the sessions phase, which the check refuses without its embed rows."""

    records = [
        {
            **RECORDS[1],
            "source_id": name,
            "messages": [PROMPT, *(message.model_dump() for message in messages)],
        }
        for name, (messages, _) in SHAPES.items()
    ]
    records[0]["trajectory"] = {
        "queries": [
            {
                "prompt": "Which shape?",
                "kind": "normal",
                "author": {"kind": "human"},
                "facts": [{"text": "Names it.", "author": {"kind": "human"}}],
            }
        ],
    }

    return records


def built(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> tuple[Path, Path, Path]:
    """The shapes' records built into a public tier under tmp_path: the tier, its agentic source's sessions file, and the records file."""

    records = input_file(tmp_path, records_of())
    code, _, err, _ = build(tmp_path, records, capsys)
    assert (code, err) == (0, [])
    root = tmp_path / "data" / "public"

    return root, root / "sources" / AGENT / "sessions.parquet", records


def rows_of(sessions: Path) -> list[SessionRow]:
    """The sessions file's rows, in file order, under the store's rule."""

    return read_rows(sessions, SESSIONS_TABLE)


def row_number(sessions: Path, source_id: str) -> int:
    """The row, from one, that stores the session the source publishes under `source_id`."""

    return next(
        number
        for number, row in enumerate(rows_of(sessions), 1)
        if row.source_id == source_id
    )


def planted_column(
    root: Path, field: str, value: object, kind: pa.DataType, path: Path | None = None
) -> None:
    """The public sessions file, or the one at `path`, written again with its `field` column under `kind`, its first row's value `value` and the other rows' their booleans in that type: a file outside the store's schema, which the writer never makes."""

    path = root / SESSIONS if path is None else path
    table = pq.read_table(path)
    index = table.schema.get_field_index(field)
    rest = table.column(field).to_pylist()[1:]
    if kind == pa.large_string():
        values: list[object] = [value, *(str(held).lower() for held in rest)]
    elif kind == pa.int64():
        values = [value, *(int(held) for held in rest)]
    else:
        values = [value, *rest]
    column = pa.array(values, type=kind)
    pq.write_table(table.set_column(index, pa.field(field, kind), column), path)


def assert_value_free(report: BuildReport | None, err: list[str]) -> None:
    """No problem and no stderr line carries a boolean's spelling or a byte of the shapes' messages."""

    said = list(err)
    if report is not None:
        said.extend(problem.detail for problem in report.problems)

    for line in said:
        assert all(word not in line for word in SPELLINGS), line
        assert all(text not in line for text in TEXTS), line


def test_the_writer_derives_both_booleans_per_log_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a derivation returning two constants, or reading the system turn, writes lines the survey would tag otherwise; each shape's line carries the rule's pair, the system-turn directive setting neither."""

    _, sessions, _ = built(tmp_path, capsys)

    written = {
        row.source_id: (row.dictated_format, row.own_format_instruction)
        for row in rows_of(sessions)
    }
    assert written == {name: pair for name, (_, pair) in SHAPES.items()}


@pytest.mark.parametrize("key", ["plain", "other-key"])
@pytest.mark.parametrize("field", FIELDS)
def test_a_record_disagreeing_with_a_stored_boolean_is_refused_by_field_alone(
    field: str, key: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a stored line with a flipped boolean took its session back under its own key or a new one, or the refusal said the record's value and so the stored one; the refusal names the field and no value."""

    root, sessions, _ = built(tmp_path, capsys)
    number = row_number(sessions, "plain")
    stored = getattr(rows_of(sessions)[number - 1], field)
    rewritten_row(
        sessions.relative_to(root), SessionRow, number, **{field: not stored}
    )(root)
    before = files_of(root)
    plain = next(record for record in records_of() if record["source_id"] == "plain")

    code, _, err, report = build(
        tmp_path, input_file(tmp_path, [{**plain, "source_id": key}]), capsys
    )

    assert code == 1
    assert named(report) == [(1, AGENT, key, "index_disagrees")]
    assert (
        report.problems[0].detail
        == f"the stored row holds this session with another {field} than the record"
    )
    assert files_of(root) == before
    assert_value_free(report, err)


@pytest.mark.parametrize("unfit", list(UNFIT_IN_A_ROW))
@pytest.mark.parametrize("field", FIELDS)
def test_a_row_holding_either_boolean_as_no_strict_boolean_is_refused_by_the_check_by_file_row_and_field(
    field: str, unfit: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: lax mode reading the text false, the count 0 or a null as a boolean where a row is read; the check names the file, the row and the field, never the value."""

    root = scratch_tiers(tmp_path) / "public"
    planted_column(root, field, *UNFIT_IN_A_ROW[unfit])

    code, _, err = run(["check", str(root)], capsys)

    assert (code, err) == (
        1,
        [
            f"layout: {SESSIONS}: row 1: {field}: Input should be a valid boolean",
            *DANGLING,
            f"{len(DANGLING) + 1} problem(s) under {root}",
        ],
    )
    assert_value_free(None, err)


@pytest.mark.parametrize("unfit", list(UNFIT))
@pytest.mark.parametrize("field", FIELDS)
def test_a_stored_row_holding_either_boolean_as_null_or_no_strict_boolean_is_refused_by_the_writer_by_file_row_and_field(
    field: str, unfit: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a default on either field let a stored row without it pass, and lax mode read the text false or the count 0 as a boolean where the writer reads the tier back.

    The writer refuses by the file, the row and the field before any write.
    """

    root, sessions, records = built(tmp_path, capsys)
    planted_column(root, field, *UNFIT[unfit], sessions)
    before = files_of(root)

    code, out, err = run(["build", str(root), "--from", str(records)], capsys)
    assert (code, out, err) == (
        1,
        [],
        [
            f"root build: sources/{AGENT}/sessions.parquet: row 1: {field}: Input should be a valid boolean: run root check"
        ],
    )
    assert files_of(root) == before


def test_a_row_whose_message_is_outside_the_contract_is_named_by_its_row_and_the_messages_place_never_its_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a row read past a message outside the contract, or the line carrying the message's text or its stray key; the check names the file, the row and the message's place and kind, nothing of the text."""

    root = scratch_tiers(tmp_path) / "public"
    rewritten_row(
        SESSIONS,
        SessionRow,
        1,
        messages=[
            {
                "role": "user",
                "kind": "human",
                "text": SENTINEL,
                "cut": None,
                "tool_calls": [],
            },
            {
                "role": "oracle",
                "kind": "human",
                "text": SENTINEL,
                "cut": None,
                "tool_calls": [],
            },
        ],
    )(root)

    code, _, err = run(["check", str(root)], capsys)

    assert (code, err) == (
        1,
        [
            f"layout: {SESSIONS}: row 1: messages.1.role: Input should be 'system', 'user', 'assistant' or 'tool'",
            *DANGLING,
            f"{len(DANGLING) + 1} problem(s) under {root}",
        ],
    )
    assert all(SENTINEL not in line for line in err)


def test_a_reply_nested_past_the_depth_derives_as_no_json_value_through_the_check_and_the_writer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: json.loads on such a reply raised RecursionError through signals_of, crashing root check on one stored log and root build on one record.

    The reply is no JSON value, the line derives as a plain log's, a row of it stores and reads
    whole, and both commands end whole.
    """

    root = scratch_tiers(tmp_path) / "public"
    stored = session_row(
        "example-source",
        [message("user", "Plan the beds for spring."), message("assistant", DEEP)],
        PLANTED,
        "example-model",
        5,
    )
    with_sessions([TASK, SUBAGENT, SIMILAR, stored])(root)

    code, _, err = run(["check", str(root)], capsys)
    assert (code, err) == (0, [])

    built_under = tmp_path / "built"
    built_under.mkdir()
    root, sessions, _ = built(built_under, capsys)

    deep = {
        **RECORDS[1],
        "source_id": "deep",
        "messages": [
            PROMPT,
            Message(
                role="user",
                kind="human",
                provenance="recorded",
                text="Plan the herb bed.",
            ).model_dump(),
            Message(
                role="assistant", kind="assistant", provenance="recorded", text=DEEP
            ).model_dump(),
        ],
    }
    code, _, err, report = build(built_under, input_file(built_under, [deep]), capsys)
    assert (code, err, report.problems) == (0, [], [])
    written = next(row for row in rows_of(sessions) if row.source_id == "deep")
    assert (written.dictated_format, written.own_format_instruction) == (False, False)

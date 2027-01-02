"""The thoughttrace adapter over its hand-written rows: one run per line through the JSON Lines reader, the turns under the file's own keys, type and text, and every refusal by the row's position and the place, never its id.

What would drift silently: the card documents other field names than the file carries, so a read
by the card's names would refuse every line; the survey answers hold demographics the card forbids
re-identifying from, and the thoughts beside each message are the study's signal, so none of them
may reach an output; a message without its type or text key is a refusal by its position, never
an empty turn, while a null text is a turn without words; a line holding a literal U+2028 inside
a string reads whole, since the reader cuts on the physical line feed alone.
"""

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.survey import PINNED

from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.data.survey.rules.filters import complete
from thirdviewbench.data.survey.rules.rules import UNREAD_KIND
from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources.chat import thoughttrace
from thirdviewbench.data.survey.sources.records import Row, RowShapeError
from thirdviewbench.testing import (
    OUTPUTS,
    location_of,
    options_of,
    reading,
    rows_file,
    rows_of,
    summaries_in,
)

# The source's name, as the registry, the rows folder and every refusal line carry it.
NAME = thoughttrace.NAME

# A sentence and a path a row plants where a value belongs: no refusal below carries either.
PLANTED = "a sentence the row planted"
PLANTED_PATH = "/home/example-user/planted/thoughttrace.jsonl"

# The value that drops a key from a row in the refusal cases: the absent half of a pair, beside the null half.
ABSENT = object()

# A text with the line separator inside it, which str.splitlines would cut and the physical line feed does not.
SEPARATED = "the first half\u2028the second half"


def kind_of(line: str) -> type[ValueError]:
    """The class a refusal line carries at the adapter's boundary today: the shared helpers' missing or empty column a ValueError until the helpers move, every other site the house class."""

    if " has no " in line or " has an empty " in line:
        return ValueError

    return RowShapeError


def read_whole(path: Path) -> list[Run]:
    """Every run of the staged file, through the source's reader and run_of as a survey calls them."""

    source = thoughttrace.SOURCE

    return [
        source.run_of(row)
        for group in source.reader.groups(
            reading(PINNED, str(path)), str(path), source.columns
        )
        for row in source.reader.rows(
            reading(PINNED, group.location), group, source.columns, None
        )
    ]


def study_strings(rows: list[Row]) -> set[str]:
    """Every string of the rows that is the study's and not the conversation's: the model name, each survey answer, and the text and label of each thought beside a message."""

    strings: set[str] = set()
    for row in rows:
        strings.add(str(row["model_name"]))
        answers = row["survey_answers"]
        assert isinstance(answers, list)
        for answer in answers:
            for value in answer.values():
                strings.update(value if isinstance(value, list) else [value])

        messages = row["messages"]
        assert isinstance(messages, list)
        for message in messages:
            for thought in message.get("reasons", []) + message.get("reactions", []):
                strings.update((thought["text"], thought["label"]))

    return strings


def id_of(row: Row) -> str:
    """The row's id, the text under the file's key."""

    identity = row["id"]
    assert isinstance(identity, str)

    return identity


def texts_of(row: Row) -> list[str | None]:
    """Each message's text under the file's key, in message order: the words, or None where the row wrote null."""

    messages = row["messages"]
    assert isinstance(messages, list)
    texts: list[str | None] = []
    for message in messages:
        text = message["text"]
        assert text is None or isinstance(text, str)
        texts.append(text)

    return texts


def test_the_rows_read_one_run_each_under_the_file_s_keys_with_no_model_and_no_verdict(
    tmp_path: Path,
) -> None:
    """Three lines are three chat runs in file order: the line's id is the run's id and its conversation_id the task, the turns the messages' type and text, no model as a chat run has it, and no verdict.

    Every turn's kind is its role's own, human or assistant: the file marks no tool result and no
    call. The one message whose text is null is a turn without words, no problem recorded, and
    that run alone fails complete.
    """

    runs = read_whole(location_of(PINNED, NAME, tmp_path))

    assert [(run.source_id, run.task, run.problems) for run in runs] == [
        ("example-record-1", "example-conversation-1", ()),
        ("example-record-2", "example-conversation-2", ()),
        ("example-record-3", "example-conversation-3", ()),
    ]
    assert {
        (
            run.source,
            run.setting,
            run.session_model,
            run.repository,
            run.task_kind,
            run.language,
            run.verifiable,
            run.resolved,
            run.ended,
        )
        for run in runs
    } == {(NAME, "chat", None, None, "chat", "en", False, None, True)}
    assert [[(m.role, m.kind) for m in run.messages] for run in runs] == [
        [
            ("user", "human"),
            ("assistant", "assistant"),
            ("user", "human"),
            ("assistant", "assistant"),
        ],
        [("user", "human"), ("assistant", "assistant")],
        [("user", "human"), ("assistant", "assistant"), ("user", "human")],
    ]
    assert all(m.tool_calls == [] for run in runs for m in run.messages)
    texts = [[m.text for m in run.messages] for run in runs]
    assert texts[:2] == [texts_of(row) for row in rows_of(PINNED, NAME)[:2]]
    assert texts[2] == [
        "Can you check this sentence for grammar?",
        "",
        "Hello? Did you get my message?",
    ]
    assert [complete(run) for run in runs] == [True, True, False]


@pytest.mark.parametrize(
    ("messages", "texts"),
    [
        (
            [{"type": "user", "text": None}, {"type": "assistant", "text": "x"}],
            ["", "x"],
        ),
        ([], []),
    ],
    ids=["a null text", "no message"],
)
def test_a_null_text_is_a_turn_without_words_and_no_message_no_turn_the_complete_filter_drops(
    messages: list[object], texts: list[str]
) -> None:
    """The null half of the text pair: a null text is a turn without words, no problem recorded, and no message at all no turn.

    The run stays on record and fails complete. The absent half is a refusal, pinned below.
    """

    run = thoughttrace.run_of({**rows_of(PINNED, NAME)[0], "messages": messages})

    assert ([m.text for m in run.messages], run.problems) == (texts, ())
    assert not complete(run)


def test_a_line_holding_a_literal_line_separator_inside_a_string_reads_whole(
    tmp_path: Path,
) -> None:
    """A text with U+2028 in it, written as the literal character and not its escape, is one line to the reader, which cuts on the physical line feed alone: three rows read, the text intact.

    str.splitlines would cut the line in two and refuse the halves.
    """

    rows = rows_of(PINNED, NAME)
    messages = rows[0]["messages"]
    assert isinstance(messages, list)
    messages[0]["text"] = SEPARATED
    path = tmp_path / f"{NAME}.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    assert "\u2028".encode() in path.read_bytes()

    runs = read_whole(path)

    assert [run.source_id for run in runs] == [row["id"] for row in rows]
    assert runs[0].messages[0].text == SEPARATED


@pytest.mark.parametrize(
    ("at", "broken", "line"),
    [
        (1, {"id": ABSENT}, "a row has no id"),
        (0, {"id": None}, "a row has no id"),
        (0, {"id": " "}, "a row has an empty id"),
        (0, {"id": 7}, "a row's id is int, not str"),
        (0, {"id": [PLANTED_PATH]}, "a row's id is list, not str"),
        (1, {"conversation_id": ABSENT}, "a row has no conversation_id"),
        (0, {"conversation_id": None}, "a row has no conversation_id"),
        (0, {"conversation_id": ""}, "a row has an empty conversation_id"),
        (0, {"conversation_id": [PLANTED]}, "a row's conversation_id is list, not str"),
        (1, {"messages": ABSENT}, "a row has no messages"),
        (0, {"messages": None}, "a row has no messages"),
        (0, {"messages": PLANTED}, "messages is str, not list"),
        (0, {"messages": PLANTED_PATH}, "messages is str, not list"),
        (0, {"messages": [PLANTED]}, "turn 0 is str, not dict"),
        (0, {"messages": [{"text": "x"}]}, "turn 0 has no type"),
        (
            0,
            {"messages": [{"type": None, "text": "x"}]},
            "turn 0: role is NoneType, not str",
        ),
        (
            0,
            {"messages": [{"type": "user", "text": "x"}, {"type": "assistant"}]},
            "turn 1 has no text",
        ),
        (
            0,
            {"messages": [{"type": PLANTED, "text": "x"}]},
            "turn 0: role is none of system, user, assistant",
        ),
        (
            0,
            {"messages": [{"type": PLANTED_PATH, "text": "x"}]},
            "turn 0: role is none of system, user, assistant",
        ),
        (
            0,
            {
                "messages": [
                    {"type": "user", "text": "x"},
                    {"type": "tool", "text": "x"},
                ]
            },
            "turn 1: role is none of system, user, assistant",
        ),
        (0, {"messages": [{"type": 3, "text": "x"}]}, "turn 0: role is int, not str"),
        (
            0,
            {"messages": [{"type": "user", "text": 3}]},
            "turn 0: content is int, not str",
        ),
        (
            0,
            {"messages": [{"type": "user", "text": [PLANTED_PATH]}]},
            "turn 0: content is list, not str",
        ),
    ],
    ids=[
        "an absent id on the second row",
        "a null id",
        "a blank id",
        "an id that is a number",
        "an id that is a list holding a path",
        "an absent conversation_id on the second row",
        "a null conversation_id",
        "an empty conversation_id",
        "a conversation_id that is a list",
        "an absent messages column on the second row",
        "null messages",
        "messages that are a sentence",
        "messages that are a path",
        "a message that is text",
        "a message without a type key",
        "a message with a null type",
        "a message without a text key",
        "a type that is a sentence",
        "a type that is a path",
        "a tool turn in a chat",
        "a type that is a number",
        "a text that is a number",
        "a text that is a list holding a path",
    ],
)
def test_a_line_outside_its_shape_is_refused_at_the_adapter_and_is_the_row_s_problem_through_the_survey(
    at: int, broken: Row, line: str, tmp_path: Path
) -> None:
    """Each refusal is the house class, RowShapeError, at the adapter's boundary, a line naming the source and the field with its kind or the turn by its position; through the survey the row is an empty run at its position with that line as its problem.

    The other two rows are read as before. Never the row's id, a stored value, nor the file's
    path, nor the sentence or the path the row planted, on the line or in an output. Each payload
    field is pinned in its pair: absent, on the second row since the reader reads the first row's
    keys as the file's columns, beside null. The adapter's own refusals are RowShapeError, the
    house class; the shared helpers' missing or empty column a ValueError until the helpers move.
    The positive control for the outputs' silence is the other rows' ids in them.
    """

    rows = rows_of(PINNED, NAME)
    stored_id = id_of(rows[at])
    others = [id_of(row) for position, row in enumerate(rows) if position != at]
    rows[at] = {
        key: value
        for key, value in {**rows[at], **broken}.items()
        if value is not ABSENT
    }
    options = options_of(PINNED, NAME, tmp_path)
    rows_file(PINNED, NAME, tmp_path, rows)

    with pytest.raises(kind_of(line), match=f"^{re.escape(f'{NAME}: {line}')}$"):
        thoughttrace.run_of(rows[at])

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    (unread,) = [s for s in summaries if s.source_id == f"group 0 row {at}"]
    assert (funnel.runs_in, funnel.after["complete"]) == (3, 1)
    assert funnel.problems == {line: 1}
    assert (unread.turns, unread.task_kind, unread.problems) == (
        0,
        UNREAD_KIND,
        (line,),
    )
    assert not unread.filters.complete
    assert [s.source_id for s in summaries if s is not unread] == others
    written = "".join(
        (options.out / name).read_text(encoding="utf-8") for name in OUTPUTS
    )
    assert all(other in written for other in others)
    assert stored_id not in written
    assert PLANTED not in written
    assert PLANTED_PATH not in written
    assert str(tmp_path) not in written


def test_a_file_without_the_messages_column_is_refused_by_file_and_column_before_any_row(
    tmp_path: Path,
) -> None:
    """The reader checks the first line's keys against the columns before any row is read, so a file in the card's shape, the turns under another key, is one line of the house class naming the file's place and the column.

    Never its path, a refusal per line or an empty survey. The reader's refusal is a ValueError
    until the shared readers move to the house class.
    """

    rows = [
        {key: value for key, value in row.items() if key != "messages"}
        for row in rows_of(PINNED, NAME)
    ]
    options = options_of(PINNED, NAME, tmp_path)
    path = rows_file(PINNED, NAME, tmp_path / "card-shape", rows)
    options = replace(
        options, source=replace(options.source, entries=(FileEntry(path=str(path)),))
    )

    with pytest.raises(
        ValueError, match=r"^location 1 of 1: no column messages$"
    ) as refused:
        survey(options)

    assert str(tmp_path) not in str(refused.value)


def test_the_survey_writes_no_model_name_survey_answer_or_thought_into_any_output(
    tmp_path: Path,
) -> None:
    """The six outputs over the rows carry the conversations alone: no model name, which a chat run records nowhere, no survey answer, whose demographics the card forbids re-identifying from, and no thought's text or label, the study's signal.

    The funnel drops the run with the null text at complete and records no problem. The control:
    the sampled runs' human turns are in the outputs, so their silence on the rest is evidence.
    """

    options = options_of(PINNED, NAME, tmp_path)

    funnel = survey(options)

    outputs = "".join(
        (options.out / name).read_text(encoding="utf-8") for name in OUTPUTS
    )
    rows = rows_of(PINNED, NAME)
    strings = study_strings(rows)
    assert any(
        text in outputs for row in rows for text in texts_of(row) if text is not None
    )
    assert strings and not {string for string in strings if string in outputs}
    assert (funnel.runs_in, funnel.after["complete"], funnel.problems) == (3, 2, {})

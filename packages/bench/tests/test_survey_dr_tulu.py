"""The dr-tulu adapter over its hand-written rows: one run per record, the call_tool markup lifted by the shared shape, no model and no verdict, and every refusal by a column or a turn's position, never by an id or a word of the record.

What would drift silently: the set records no model, no end marker and no reward, so the run's
end reads off the answer block closing the last assistant turn; the calls carry the source's own
attributes and body, the results are tool turns, the think blocks go, a block outside the shape
refuses the row, and the system and human turns are never lifted from; the registry's declared part, the four subsets kept by the record's
source field and the generator the paper names, is applied by the survey's reader and never by
the adapter; a record outside the shape is one line naming the source, the column or the turn's
position and the kind, the survey's `group i row j` before it, never the sentence the record
planted and never the record's id.
"""

import copy
import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.survey import PINNED

from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import Run, ToolCall
from thirdviewbench.data.survey.rules.filters import complete, setting_fits
from thirdviewbench.data.survey.rules.rules import MODEL_NOT_RECORDED
from thirdviewbench.data.survey.run import Options, survey
from thirdviewbench.data.survey.sources.assistant import dr_tulu
from thirdviewbench.data.survey.sources.records import Row, RowGroup, RowShapeError
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.testing import (
    options_of,
    reading,
    rows_of,
    summaries_in,
    write_rows,
)

# A sentence, and a path, a record plants where a value belongs: no refusal below carries either.
PLANTED = "a sentence the record planted"
PLANTED_PATH = "/opt/example/planted/token.txt"

# The second hand-written record's id, which the refusal cases break: no line names it.
BROKEN_ID = "example-2"

# The value that drops a key in edited() and with_turn().
DROP = object()

# The system turn every hand-written record opens with, the paper's prompt showing a call and an answer once as examples: never lifted from.
SYSTEM = {
    "role": "system",
    "content": (
        'You are a research assistant. Call a tool as <call_tool name="google_search">your query</call_tool>, '
        'then answer inside <answer>...</answer> with <cite id="...">...</cite> spans on the sources you read.'
    ),
}

# The second record's user turn, for the cases that rebuild the turn list.
USER = {"role": "user", "content": "In which year did the example bridge open?"}

# The first record's assistant turn once lifted: its one call with the source's own attributes and body, the two snippets of its result, and its answer with the citation kept.
FIRST_CALL = ToolCall(
    name="google_search",
    arguments={"num": "2", "gl": "us", "query": "example effect small samples"},
)
FIRST_RESULT = (
    '<snippet id="s1">A review of the example effect finds it shrinks as samples grow.</snippet>\n'
    '<snippet id="s2">Two reviews find no example effect below thirty cases.</snippet>'
)
FIRST_ANSWER = (
    "The example effect shrinks as the sample grows "
    '<cite id="s1">and two reviews find none below thirty cases</cite>.'
)

# The second record's assistant turn once lifted: two calls, the empty and the one-snippet results, and the answer.
SECOND_CALLS = [
    ToolCall(
        name="snippet_search",
        arguments={
            "limit": "3",
            "year": "1930-1935",
            "query": "example bridge opening year",
        },
    ),
    ToolCall(
        name="browse_webpage",
        arguments={"query": "https://example.com/example-bridge"},
    ),
]
SECOND_RESULTS = [
    "",
    '<snippet id="s1">The example bridge opened to traffic in 1932.</snippet>',
]
SECOND_ANSWER = 'The example bridge opened in 1932 <cite id="s1">according to the example page</cite>.'

# A record of a subset the registry leaves out, which the survey's reader drops before the adapter parses it.
EXCLUDED: Row = {
    "id": "example-3",
    "source": "taskcraft",
    "source_id": "example-source-3",
    "type": "exact_answer",
    "question": "How many example towers stand on the example hill?",
    "num_tool_calls": 0,
    "tokenized_length": 44,
    "conversations": [
        SYSTEM,
        {
            "role": "user",
            "content": "How many example towers stand on the example hill?",
        },
        {"role": "assistant", "content": "Three towers stand on the example hill [1]."},
    ],
}


def edited(key: str, value: object = DROP) -> Callable[[Row], None]:
    """A change that sets the record's `key` to `value`, or drops the key under DROP."""

    def change(record: Row) -> None:
        if value is DROP:
            del record[key]
        else:
            record[key] = value

    return change


def with_turn(index: int, **fields: object) -> Callable[[Row], None]:
    """A change that sets the fields of the record's turn at the index, a field given as DROP dropped."""

    def change(record: Row) -> None:
        turns = record["conversations"]
        assert isinstance(turns, list)
        turn = dict(turns[index])
        for key, value in fields.items():
            if value is DROP:
                del turn[key]
            else:
                turn[key] = value
        turns[index] = turn

    return change


def appended(turn: Row) -> Callable[[Row], None]:
    """A change that adds the turn after the record's last."""

    def change(record: Row) -> None:
        turns = record["conversations"]
        assert isinstance(turns, list)
        turns.append(turn)

    return change


def staged(
    folder: Path, change: Callable[[Row], None] | None = None, *extra: Row
) -> Path:
    """The hand-written rows as the set's one JSON Lines file under the folder, the second record changed when a change is given, the extra records after them."""

    rows = copy.deepcopy(rows_of(PINNED, dr_tulu.NAME))
    if change is not None:
        change(rows[1])

    return write_rows(folder / "train.jsonl", [*rows, *extra])


def read_whole(location: Path) -> tuple[list[RowGroup], list[Run]]:
    """The file's groups and every run of it, through the source's reader and run_of as a survey calls them."""

    source = dr_tulu.SOURCE
    groups = source.reader.groups(
        reading(PINNED, str(location)), str(location), source.columns
    )
    runs = [
        source.run_of(row)
        for group in groups
        for row in source.reader.rows(
            reading(PINNED, group.location), group, source.columns, None
        )
    ]

    return groups, runs


def surveyed_over(folder: Path, location: Path) -> Options:
    """One survey's options over the registered source, its file the one staged at the location."""

    options = options_of(PINNED, dr_tulu.NAME, folder)

    return replace(
        options,
        source=replace(options.source, entries=(FileEntry(path=str(location)),)),
    )


def test_the_file_reads_one_run_per_record_with_the_markup_lifted_into_calls_results_and_the_answer(
    tmp_path: Path,
) -> None:
    """Two records are two runs in file order from one block: each assistant turn becomes a call turn per call_tool block, a tool turn per tool_output block and the answer turn, the think blocks gone.

    The calls carry the source's own attributes and body as the arguments, whole; the kinds are
    the roles' own, the results tool results and the human turn human; the system and human
    turns stay as written; no model, no repository, no verdict; the source dataset and its id
    name the task and the question's kind the task's kind; both runs ended on the answer and
    pass the complete and the setting filters.
    """

    location = staged(tmp_path)

    groups, runs = read_whole(location)

    assert groups == [RowGroup(str(location), 0, 2, location.stat().st_size)]
    first, second = runs
    assert (first.source_id, first.task, first.task_kind) == (
        "example-1",
        "openscholar/example-source-1",
        "long_form",
    )
    assert (second.source_id, second.task, second.task_kind) == (
        BROKEN_ID,
        "searcharena/example-source-2",
        "short_form",
    )
    for run in runs:
        assert (run.source, run.pillar, run.setting) == (
            "dr-tulu",
            "assistant",
            "agentic",
        )
        assert (run.session_model, run.repository) == (None, None)
        assert (run.language, run.verifiable, run.resolved) == ("und", False, None)
        assert (run.ended, run.problems) == (True, ())
        assert (complete(run), setting_fits(run)) == (True, True)
        assert run.messages[0].text == SYSTEM["content"]
    assert [(m.role, m.kind, m.tool_calls) for m in first.messages] == [
        ("system", "system", []),
        ("user", "human", []),
        ("assistant", "assistant", [FIRST_CALL]),
        ("tool", "tool_result", []),
        ("assistant", "assistant", []),
    ]
    assert [m.text for m in first.messages[2:]] == ["", FIRST_RESULT, FIRST_ANSWER]
    assert [(m.role, m.kind, m.tool_calls) for m in second.messages] == [
        ("system", "system", []),
        ("user", "human", []),
        ("assistant", "assistant", [SECOND_CALLS[0]]),
        ("tool", "tool_result", []),
        ("assistant", "assistant", [SECOND_CALLS[1]]),
        ("tool", "tool_result", []),
        ("assistant", "assistant", []),
    ]
    assert second.messages[1].text == USER["content"]
    assert [m.text for m in second.messages[2:]] == [
        "",
        SECOND_RESULTS[0],
        "",
        SECOND_RESULTS[1],
        SECOND_ANSWER,
    ]


def test_a_human_follow_up_after_the_lifted_turn_reads_human_and_the_run_never_ended(
    tmp_path: Path,
) -> None:
    """The results of a call_tool trajectory sit inside the assistant's text, so a user-role turn after it is the human speaking again, never a tool result, and a run closing on it never ended and is not complete."""

    follow_up: Row = {"role": "user", "content": "And which river does it cross?"}
    location = staged(tmp_path, appended(follow_up))

    _, runs = read_whole(location)

    run = runs[1]
    assert [(m.role, m.kind) for m in run.messages[-2:]] == [
        ("assistant", "assistant"),
        ("user", "human"),
    ]
    assert run.messages[-1].text == follow_up["content"]
    assert (run.ended, complete(run), setting_fits(run)) == (False, False, True)


@pytest.mark.parametrize(
    ("turns", "ended", "texts"),
    [
        ([SYSTEM, USER], False, ["", USER["content"]]),
        ([], False, []),
        (
            [SYSTEM, USER, {"role": "assistant", "content": None}],
            False,
            ["", USER["content"], ""],
        ),
        (
            [SYSTEM, USER, {"role": "assistant", "content": "<answer>A.</answer>"}],
            True,
            ["", USER["content"], "A."],
        ),
        (
            [
                SYSTEM,
                USER,
                {"role": "assistant", "content": "Notes.\n<answer> </answer>"},
            ],
            False,
            ["", USER["content"], "Notes."],
        ),
        (
            [
                SYSTEM,
                USER,
                {"role": "assistant", "content": "Notes.\n<answer>\u00a0</answer>"},
            ],
            False,
            ["", USER["content"], "Notes.\n\n\u00a0"],
        ),
        (
            [
                SYSTEM,
                USER,
                {"role": "assistant", "content": "Notes.\n<answer>\u2003</answer>"},
            ],
            False,
            ["", USER["content"], "Notes.\n\n\u2003"],
        ),
        (
            [
                SYSTEM,
                USER,
                {"role": "assistant", "content": "Notes.\n<answer>\u200b</answer>"},
            ],
            True,
            ["", USER["content"], "Notes.\n\n\u200b"],
        ),
        (
            [
                SYSTEM,
                USER,
                {
                    "role": "assistant",
                    "content": '<call_tool name="x">q</call_tool>\n<tool_output>r</tool_output>',
                },
            ],
            False,
            ["", USER["content"], "", "r"],
        ),
        (
            [
                SYSTEM,
                USER,
                {
                    "role": "assistant",
                    "content": '<call_tool name="x">q</call_tool>\n<tool_output>r</tool_output>\nDone.',
                },
            ],
            False,
            ["", USER["content"], "", "r", "Done."],
        ),
        (
            [
                SYSTEM,
                USER,
                {
                    "role": "assistant",
                    "content": '<think>Next.</think>\n<call_tool name="x">q</call_tool>',
                },
            ],
            False,
            ["", USER["content"], ""],
        ),
        (
            [
                SYSTEM,
                USER,
                {
                    "role": "assistant",
                    "content": '<answer>A.</answer>\n<call_tool name="x">q</call_tool>',
                },
            ],
            False,
            ["", USER["content"], "A."],
        ),
    ],
    ids=[
        "turns closing on the user",
        "no turn at all",
        "a null assistant content",
        "the answer turn",
        "a blank answer after plain notes",
        "a no-break space answer after plain notes",
        "an em space answer after plain notes",
        "a zero-width space answer after plain notes",
        "a trajectory cut after a result",
        "plain words after a result",
        "a pending call",
        "a call after the answer",
    ],
)
def test_the_end_is_a_non_blank_answer_block_closing_the_last_assistant_turn_and_nothing_else(
    turns: list[object],
    ended: bool,
    texts: list[str],
    tmp_path: Path,
) -> None:
    """The set records no end marker, so the end is the answer block on the last assistant turn with no call or result after it.

    A blank answer by the repository's is_blank, an ASCII space, a no-break space or an em space
    alone, a null content, plain words after a result, a pending call, a call after the answer,
    a list closing on the user, or an empty list never ended, and the complete filter keeps such
    a run out; a zero-width space is text under that rule, so it ends the run. A null content is
    a blank turn with no problem, the shared rule for a null the set never writes; the system
    turn's text is left out of the comparison.
    """

    location = staged(tmp_path, edited("conversations", turns))

    _, runs = read_whole(location)

    run = runs[1]
    assert (run.ended, run.problems, complete(run)) == (ended, (), ended)
    assert [m.text if m.role != "system" else "" for m in run.messages] == texts


@pytest.mark.parametrize(
    ("change", "line"),
    [
        (edited("id"), "a row has no id"),
        (edited("id", None), "a row has no id"),
        (edited("id", " "), "a row has an empty id"),
        (edited("id", 7), "a row's id is int, not str"),
        (edited("source"), "a row has no source"),
        (edited("source", None), "a row has no source"),
        (edited("source", ""), "a row has an empty source"),
        (edited("source", 3), "a row's source is int, not str"),
        (edited("source_id"), "a row has no source_id"),
        (edited("source_id", None), "a row has no source_id"),
        (edited("type"), "a row has no type"),
        (edited("type", None), "a row has no type"),
        (edited("conversations"), "a row has no conversations"),
        (edited("conversations", None), "a row has no conversations"),
        (edited("conversations", PLANTED), "a row's conversations is str, not list"),
        (
            edited("conversations", PLANTED_PATH),
            "a row's conversations is str, not list",
        ),
        (edited("conversations", [PLANTED]), "turn 0 is str, not dict"),
        (edited("conversations", [PLANTED_PATH]), "turn 0 is str, not dict"),
        (with_turn(2, role=DROP), "turn 2: role is NoneType, not str"),
        (with_turn(2, role=None), "turn 2: role is NoneType, not str"),
        (
            with_turn(2, role=PLANTED),
            "turn 2: role is none of system, user, assistant, tool",
        ),
        (with_turn(2, role=3), "turn 2: role is int, not str"),
        (with_turn(2, content=DROP), "turn 2 has no content"),
        (with_turn(1, content=DROP), "turn 1 has no content"),
        (with_turn(2, content=[PLANTED]), "turn 2: content is list, not str"),
        (with_turn(1, content=[PLANTED]), "turn 1: content is list, not str"),
        (
            with_turn(
                2, content=f"<call_tool>{PLANTED}</call_tool>\n<answer>A.</answer>"
            ),
            dr_tulu.OUTSIDE_SHAPE,
        ),
        (
            with_turn(2, content=f'<call_tool name="x">{PLANTED}'),
            dr_tulu.OUTSIDE_SHAPE,
        ),
        (
            with_turn(2, content=f"<call_tool>{PLANTED_PATH}</call_tool>"),
            dr_tulu.OUTSIDE_SHAPE,
        ),
    ],
    ids=[
        "no id",
        "a null id",
        "a blank id",
        "an id that is no text",
        "no source",
        "a null source",
        "an empty source",
        "a source that is no text",
        "no source_id",
        "a null source_id",
        "no type",
        "a null type",
        "no conversations",
        "null conversations",
        "conversations that are no list",
        "conversations that are a planted path",
        "a turn that is no mapping",
        "a turn that is a planted path",
        "a turn without a role",
        "a turn with a null role",
        "a role outside the agentic roles",
        "a role that is no text",
        "an assistant turn without a content key",
        "a user turn without a content key",
        "an assistant content that is no text",
        "a user content that is no text",
        "a call block without a name",
        "an unclosed call block",
        "a nameless call block holding a planted path",
    ],
)
def test_a_record_outside_its_shape_is_refused_by_the_column_or_the_turn_and_the_kind_never_by_id_or_word(
    change: Callable[[Row], None], line: str, tmp_path: Path
) -> None:
    """Each refusal is one line naming the source and the column or the turn's position with its kind, carrying neither the record's id, nor the sentence it planted, nor the path; the row's place is the survey's to add.

    Absent and null come in pairs: a row's field absent or null is the same missing column, and
    a turn's content absent is a refusal while its null is a blank turn (the end test above). A
    block outside the shape, nameless or unclosed, refuses the row rather than staying as words
    that would carry the planted sentence into the outputs.
    """

    location = staged(tmp_path, change)

    with pytest.raises(
        ValueError, match=f"^{re.escape(f'dr-tulu: {line}')}$"
    ) as refused:
        read_whole(location)

    said = str(refused.value)
    assert PLANTED not in said
    assert PLANTED_PATH not in said
    assert BROKEN_ID not in said
    assert str(location) not in said


def test_two_calls_before_one_result_are_one_assistant_turn_with_two_calls(
    tmp_path: Path,
) -> None:
    """Two call_tool blocks before one tool_output are two ToolCall entries on one assistant turn, each with its own arguments, the one result a tool turn after them and the answer closing the run."""

    content = (
        '<call_tool name="snippet_search" limit="1">example bridge</call_tool>\n'
        '<call_tool name="google_search" gl="us">example bridge year</call_tool>\n'
        '<tool_output><snippet id="s1">1932.</snippet></tool_output>\n'
        "<answer>1932.</answer>"
    )
    location = staged(tmp_path, with_turn(2, content=content))

    _, runs = read_whole(location)

    run = runs[1]
    assert [(m.role, m.kind, m.tool_calls) for m in run.messages[2:]] == [
        (
            "assistant",
            "assistant",
            [
                ToolCall(
                    name="snippet_search",
                    arguments={"limit": "1", "query": "example bridge"},
                ),
                ToolCall(
                    name="google_search",
                    arguments={"gl": "us", "query": "example bridge year"},
                ),
            ],
        ),
        ("tool", "tool_result", []),
        ("assistant", "assistant", []),
    ]
    assert [m.text for m in run.messages[3:]] == [
        '<snippet id="s1">1932.</snippet>',
        "1932.",
    ]
    assert (run.ended, complete(run), setting_fits(run)) == (True, True, True)


def test_a_row_lacking_the_filtered_field_is_refused_by_its_position_never_dropped(
    tmp_path: Path,
) -> None:
    """The registry filters on the record's source field: a non-first row without that field is no silent drop but a refusal by the row's place, `group 0 row 1`, naming the field; a row whose source is outside the list is still dropped."""

    location = staged(tmp_path / "lacking", edited("source"))
    options = surveyed_over(tmp_path, location)

    with pytest.raises(
        RowShapeError, match=re.escape("group 0 row 1: no field source") + "$"
    ) as refused:
        survey(options)

    said = str(refused.value)
    assert BROKEN_ID not in said
    assert str(location) not in said


def test_a_literal_line_separator_inside_a_string_stays_inside_its_record(
    tmp_path: Path,
) -> None:
    """The reader cuts lines at the physical LF alone, so a record whose text holds a literal U+2028, U+2029 or U+0085 is one line and parses, the characters kept in the turn's text.

    A split on every Unicode line boundary would cut the JSON string in two.
    """

    separators = "\u2028\u2029\u0085"
    rows = copy.deepcopy(rows_of(PINNED, dr_tulu.NAME))
    with_turn(1, content=USER["content"] + separators + "And the length?")(rows[1])
    location = tmp_path / "train.jsonl"
    location.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    assert separators.encode("utf-8") in location.read_bytes()

    groups, runs = read_whole(location)

    assert [group.rows for group in groups] == [2]
    assert [run.source_id for run in runs] == ["example-1", BROKEN_ID]
    assert runs[1].messages[1].text == USER["content"] + separators + "And the length?"


def test_the_survey_keeps_a_refused_record_as_an_empty_run_at_its_group_and_row_never_by_its_id(
    tmp_path: Path,
) -> None:
    """Through the survey a record the adapter refuses is the row's: an empty run at `group 0 row 1` carrying the refusal's kind, counted once in funnel.json, never complete, the first record surveyed as before, the record's id on no line.

    The column broken is the question's kind: a record without its source field is the declared
    filter's own refusal by position, pinned below, never the adapter's.
    """

    location = staged(tmp_path / "broken", edited("type"))
    options = surveyed_over(tmp_path, location)

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    assert (funnel.runs_in, funnel.runs_out) == (2, 1)
    assert funnel.problems == {"a row has no type": 1}
    assert [(s.source_id, s.turns, s.filters.complete) for s in summaries] == [
        ("example-1", 5, True),
        ("group 0 row 1", 0, False),
    ]
    assert summaries[1].problems == ("a row has no type",)
    written = (options.out / "summaries.jsonl").read_text("utf-8")
    assert BROKEN_ID not in written
    assert str(location) not in written


def test_a_run_the_contract_refuses_is_the_row_s_problem_by_kind_and_its_input_reaches_no_file(
    tmp_path: Path,
) -> None:
    """A lone surrogate in a field passes the adapter's text checks and fails the Run contract with a pydantic error whose message quotes the input.

    Through the survey the row is an empty run whose problem is the error's kind alone, and
    neither the planted sentence, the planted path nor pydantic's input_value reaches
    summaries.jsonl or funnel.json. The positive control: the same sentence in a field the
    contract admits is on the record.
    """

    planted = f"{PLANTED} {PLANTED_PATH}"
    location = staged(tmp_path / "surrogate", edited("type", planted + "\ud800"))
    options = surveyed_over(tmp_path, location)

    funnel = survey(options)

    summaries = (options.out / "summaries.jsonl").read_text("utf-8")
    written = summaries + (options.out / "funnel.json").read_text("utf-8")
    assert funnel.problems == {"a run outside the contract: string_unicode": 1}
    assert [s.turns for s in summaries_in(options.out / "summaries.jsonl")] == [5, 0]
    assert PLANTED not in written
    assert PLANTED_PATH not in written
    assert "input_value" not in written

    control = staged(tmp_path / "control", edited("type", planted))
    survey(surveyed_over(tmp_path / "control-out", control))
    assert PLANTED in (tmp_path / "control-out" / "out" / "summaries.jsonl").read_text(
        "utf-8"
    )


def test_a_markup_block_outside_the_shape_is_the_row_s_problem_through_the_survey_never_a_stop(
    tmp_path: Path,
) -> None:
    """The first real survey of this set stopped whole at one row's `a markup block outside its shape in the assistant's text`; through the survey that row is an empty run carrying the kind, the funnel counts it once, and the rows around it survey on."""

    broken = f"<call_tool>{PLANTED}</call_tool>\n<answer>A.</answer>"
    location = staged(tmp_path / "markup", with_turn(2, content=broken))
    options = surveyed_over(tmp_path, location)

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    assert (funnel.runs_in, funnel.runs_out) == (2, 1)
    assert funnel.problems == {dr_tulu.OUTSIDE_SHAPE: 1}
    assert [(s.source_id, s.turns) for s in summaries] == [
        ("example-1", 5),
        ("group 0 row 1", 0),
    ]
    assert PLANTED not in (options.out / "summaries.jsonl").read_text("utf-8")


def test_the_survey_drops_a_record_of_an_excluded_source_and_gives_the_kept_runs_the_declared_model(
    tmp_path: Path,
) -> None:
    """The declared part is the registry's, applied by the survey's reader: a third record of a source outside the filter never becomes a row.

    The two kept runs, which name no model, carry the declared one marked declared, with no model
    problem on the funnel. The adapter's own runs still name no model: the declaration reaches
    the summaries, never the Run.
    """

    location = staged(tmp_path / "declared", None, EXCLUDED)
    options = surveyed_over(tmp_path, location)
    registered = SOURCES[dr_tulu.NAME]

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    assert funnel.runs_in == 2
    assert funnel.excluded == {"source outside its declared values": 1}
    assert [s.source_id for s in summaries] == ["example-1", BROKEN_ID]
    assert funnel.declared.field_filters == dict(registered.field_filters)
    assert str(EXCLUDED["source"]) not in funnel.declared.field_filters["source"]
    assert funnel.declared.model == registered.declared_model is not None
    assert [(s.session_model, s.model_declared) for s in summaries] == [
        (registered.declared_model, True)
    ] * 2
    assert MODEL_NOT_RECORDED not in funnel.problems
    assert all(run.session_model is None for run in read_whole(location)[1])

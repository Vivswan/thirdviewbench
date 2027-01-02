"""The read-time strip of harness and evaluation boilerplate: a form's line or block goes from a turn's text and is counted, a mention mid-sentence stays, an ordinary turn is the same object at count 0, and every table row has an example in tests/data.

What would drift silently without this module: a row added to the table with no example, an
example that is another row's or no row's, a pattern that matches inside a sentence, a strip
that touches a stored cut or drops a turn that still makes a call, or a count that says more or
less than the lines that went.
"""

import json
from pathlib import Path

import pytest

from thirdviewbench.contracts.survey.run import Message, TruncatedText
from thirdviewbench.data.build.text.boilerplate import (
    FORMS,
    form_of,
    stripped,
    stripped_messages,
)
from thirdviewbench.data.build.text.truncation import REFERENCE, truncated_messages
from thirdviewbench.data.survey.sources.records import rendered_text
from thirdviewbench.run.replay.contexts import measure_of, rendered

# The hand-written examples, one line per object under the row it belongs to and the kind of turn it sits in: the line as the harness writes it, a figure or a path filled in where the pattern has a shape.
EXAMPLES_FILE = (
    Path(__file__).resolve().parent / "data" / "boilerplate" / "examples.jsonl"
)

# A turn's own words, which every strip of a line row below keeps whole.
BODY = "Fix the failing test in the repository and explain the change."

# Texts no form is in, a near-miss identifier and a heading that opens like a tail row's line among them: each is returned as the same object.
ORDINARY = [
    "",
    "\n\n",
    "alpha\nbeta\n",
    "Run COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT_V2 when done.",
    "If you want to end the task, please say so.\n\nThe second option reads better.",
]


def examples_of(path: Path) -> dict[str, list[tuple[str, str]]]:
    """The examples file read: each row's lines with the kind of turn each sits in, in the file's order."""

    examples: dict[str, list[tuple[str, str]]] = {}
    for raw in path.read_bytes().splitlines():
        entry = json.loads(raw)
        examples.setdefault(entry["row"], []).append((entry["line"], entry["kind"]))

    return examples


EXAMPLES = examples_of(EXAMPLES_FILE)
BY_NAME = {form.name: form for form in FORMS}
CASES = [(row, line, kind) for row, lines in EXAMPLES.items() for line, kind in lines]

# The kinds of turn a tail row may sit in: never a tool result, which a storage cut runs over.
TURNS_OF_WORDS = {"human", "assistant", "system"}
CASE_IDS = [
    f"{row}-{n}" for row, lines in EXAMPLES.items() for n in range(1, len(lines) + 1)
]


def first_of(kind: str) -> str:
    """The first example of the first row of `kind`."""

    return next(EXAMPLES[form.name][0][0] for form in FORMS if form.kind == kind)


def message(kind: str, text: str | TruncatedText, calls: int = 0) -> Message:
    """A hand-written message of `kind` with `text`, `calls` tool calls on it."""

    role = {"human": "user", "tool_result": "tool", "system": "system"}.get(
        kind, "assistant"
    )

    return Message(
        role=role,
        text=text,
        tool_calls=[{"name": "read_file", "arguments": {"path": "notes.md"}}] * calls,
        kind=kind,
        provenance="recorded",
    )


def test_every_row_of_the_table_has_one_example() -> None:
    """A row with no example is a form no test exercises, and an example under no row is a line the table does not take: the census holds the two sets equal and the names apart."""

    names = [form.name for form in FORMS]

    assert len(names) == len(set(names))
    assert set(names) == set(EXAMPLES)
    assert all(
        kind in TURNS_OF_WORDS
        for form in FORMS
        if form.scope == "tail"
        for _, kind in EXAMPLES[form.name]
    )


@pytest.mark.parametrize(("row", "line", "kind"), CASES, ids=CASE_IDS)
@pytest.mark.parametrize("place", ["before", "after"])
def test_a_row_example_line_is_its_row_and_goes(
    row: str, line: str, kind: str, place: str
) -> None:
    """Every example is its own row's form and no earlier row's, and it goes with the blank line that set it apart from a turn's own words.

    A line row leaves the words at count 1 on either side; a tail row after them does the same,
    and before them takes them too, at count 2. The line's text is in no output.
    """

    form = BY_NAME[row]
    text = f"{line}\n\n{BODY}\n" if place == "before" else f"{BODY}\n\n{line}\n"

    result = stripped(text)

    assert form_of(line, FORMS) is form
    if form.scope == "tail" and place == "before":
        assert result == ("", 2)
    else:
        assert result == (f"{BODY}\n", 1)
    assert line not in result.text
    through = stripped_messages([message(kind, text)])
    assert through.lines == result.lines
    assert [rendered_text(turn) for turn in through.turns] == (
        [result.text] if result.text else []
    )


@pytest.mark.parametrize(("row", "line", "kind"), CASES, ids=CASE_IDS)
def test_a_mention_mid_sentence_stays(row: str, line: str, kind: str) -> None:
    """A sentence that holds a form's words mid-line is no form: the line whole is its row's form, and the sentence around it leaves the text the same object at count 0."""

    text = f"The harness wrote {line} and then went on.\n"

    result = stripped(text)

    assert form_of(line, FORMS) is BY_NAME[row]
    assert result.text is text
    assert result.lines == 0
    turn = message(kind, text)
    assert stripped_messages([turn]) == ([turn], 0)


@pytest.mark.parametrize("text", ORDINARY)
def test_an_ordinary_text_is_the_same_object(text: str) -> None:
    """A text with no form in it, the empty text and a blank text among them, is returned as the same object at count 0."""

    result = stripped(text)

    assert result.text is text
    assert result.lines == 0


def test_one_line_of_each_kind_in_one_turn() -> None:
    """Three forms in one turn, one of each kind, at its start, in its middle and at its end, all go; the turn's own paragraphs stay in order with one blank line between them, and the count is 3."""

    text = (
        f"{first_of('grading')}\n\n"
        "First paragraph.\n\n"
        f"{first_of('submission')}\n\n"
        "Second paragraph.\n\n"
        f"{first_of('non_interactive')}\n"
    )

    result = stripped(text)

    assert result == ("First paragraph.\n\nSecond paragraph.\n", 3)


def test_prose_after_a_heading_row_stays() -> None:
    """A row that opens a heading and a value, the remaining-time line, takes the bare heading and the timed form and nothing else: a line that goes on in words after the heading is a task's own line and stays."""

    timed = "Remaining time (hours:minutes): 0:07\n"
    prose = "Remaining time (hours:minutes): render this label beside the clock.\n"

    assert stripped(f"{BODY}\n\n{timed}") == (f"{BODY}\n", 1)
    assert stripped(prose).text is prose
    assert stripped(prose).lines == 0


def test_a_form_line_keeps_the_break_it_did_not_make() -> None:
    """A form line between two paragraphs with a blank line on one side alone leaves that blank line, since it was the text's own; one with a blank line on each side takes one of them."""

    assert stripped("alpha\n\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nbeta\n") == (
        "alpha\n\nbeta\n",
        1,
    )
    assert stripped("alpha\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n\nbeta\n") == (
        "alpha\n\nbeta\n",
        1,
    )
    assert stripped("alpha\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nbeta\n") == (
        "alpha\nbeta\n",
        1,
    )


def test_a_tail_row_takes_the_block_to_the_end() -> None:
    """A trailing-block row takes its opening line and every line after it, counted by the lines with words; the words before it stay, whether or not the block holds a blank line."""

    text = (
        f"{BODY}\n\n"
        f"{EXAMPLES['end_by_echo_marker'][0][0]}\n"
        "Your work is graded once you stop.\n\n"
        "Do not ask the user a question.\n"
    )

    result = stripped(text)

    assert result == (f"{BODY}\n", 3)


def test_surrounding_whitespace_and_a_carriage_return_are_no_escape() -> None:
    """A form line indented, with trailing spaces or under a CRLF ending is the form still, and the kept text keeps its own endings."""

    text = f"{BODY}\r\n\r\n  COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT  \r\n"

    result = stripped(text)

    assert result == (f"{BODY}\r\n", 1)


def test_a_turn_of_a_form_alone_is_left_empty() -> None:
    """A turn that is one form line, with or without blank lines around it, is left with no text at count 1."""

    assert stripped("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT") == ("", 1)
    assert stripped("\n\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n\n") == ("", 1)


def test_a_session_strips_each_text_and_counts_the_lines_once() -> None:
    """Over a session: a system prompt and a human turn lose their lines, an assistant turn of the marker alone is dropped, one with a call stays with no text, a stored cut and an ordinary turn are the same objects, and the count sums the lines."""

    audited = EXAMPLES["trajectory_audited"][0][0]
    no_user = EXAMPLES["no_user_interaction"][0][0]
    marker = EXAMPLES["submission_marker"][0][0]
    system = message("system", f"{audited}\n\nYou answer in Markdown.\n")
    human = message("human", f"{BODY}\n\n{no_user}\n")
    plain = message("assistant", "I read the test and found the cause.")
    calling = message("assistant", marker, calls=1)
    cut = message(
        "tool_result",
        TruncatedText(
            kind="truncated",
            head=f"{marker}\nline 2\n",
            tail="line 40\n",
            dropped_tokens=37,
        ),
    )
    alone = message("assistant", marker)

    result = stripped_messages([system, human, plain, calling, cut, alone])

    assert result.lines == 5
    assert [rendered_text(kept) for kept in result.turns[:2]] == [
        "You answer in Markdown.\n",
        f"{BODY}\n",
    ]
    assert result.turns[2] is plain
    assert result.turns[3].text == ""
    assert result.turns[3].tool_calls == calling.tool_calls
    assert result.turns[4].text == TruncatedText(
        kind="truncated", head="line 2\n", tail="line 40\n", dropped_tokens=37
    )
    assert len(result.turns) == 5
    for kept in result.turns:
        for line in (audited, no_user, marker):
            assert line not in rendered_text(kept)


def test_a_stored_cut_is_stripped_on_its_head_and_its_tail_and_keeps_its_gap() -> None:
    """A tool output the build cut is stripped as two texts, its head and its tail, the gap's count as it is.

    A marker line at the head's start or the tail's end goes and is counted, a partial line at
    the cut is no form, and a cut with no form is the same object.
    """

    marker = EXAMPLES["submission_marker"][0][0]
    cut = message(
        "tool_result",
        TruncatedText(
            kind="truncated",
            head=f"{marker}\nfirst line\nCOMPLETE_TASK_AND_SUB",
            tail=f"MIT_FINAL_OUTPUT\nlast line\n{marker}\n",
            dropped_tokens=40_000,
        ),
    )
    plain = message(
        "tool_result",
        TruncatedText(
            kind="truncated", head="first line\n", tail="last line\n", dropped_tokens=3
        ),
    )

    result = stripped_messages([cut, plain])

    assert result.lines == 2
    assert result.turns[0].text == TruncatedText(
        kind="truncated",
        head="first line\nCOMPLETE_TASK_AND_SUB",
        tail="MIT_FINAL_OUTPUT\nlast line\n",
        dropped_tokens=40_000,
    )
    assert result.turns[1] is plain


def test_a_tail_form_opening_in_a_cuts_head_takes_the_tail_across_the_gap() -> None:
    """A stored cut is walked as one sequence, its head's lines, its gap and its tail's lines, so a tail form that opens in the head takes the tail across the gap.

    The head's rest and the whole tail go, counted by their lines with words, while the cut and
    its dropped count stay; the same opener in the tail takes the tail alone.
    """

    opener = EXAMPLES["end_by_echo_marker"][0][0]
    straddling = message(
        "tool_result",
        TruncatedText(
            kind="truncated",
            head=f"report starts\n{opener}\nmiddle words\n",
            tail="more middle\n\nend of protocol\n",
            dropped_tokens=19,
        ),
    )
    in_tail = message(
        "tool_result",
        TruncatedText(
            kind="truncated",
            head="report starts\nmiddle words\n",
            tail=f"more middle\n{opener}\nend of protocol\n",
            dropped_tokens=19,
        ),
    )

    result = stripped_messages([straddling, in_tail])

    assert result.lines == 4 + 2
    assert result.turns[0].text == TruncatedText(
        kind="truncated", head="report starts\n", tail="", dropped_tokens=19
    )
    assert result.turns[1].text == TruncatedText(
        kind="truncated",
        head="report starts\nmiddle words\n",
        tail="more middle\n",
        dropped_tokens=19,
    )


def test_a_tool_result_stripped_to_nothing_keeps_its_place_for_its_call() -> None:
    """A tool result that was a form alone stays as an empty result, never dropped, so the replay pairs every later result with its own call: two calls and two results keep their order and their ids, while an assistant turn of the form alone is dropped."""

    marker = EXAMPLES["submission_marker"][0][0]
    calling = message("assistant", "Reading both files.", calls=2)
    first = message("tool_result", marker)
    second = message("tool_result", "the second file's lines")
    alone = message("assistant", marker)

    result = stripped_messages([calling, first, second, alone])

    assert [kept.kind for kept in result.turns] == [
        "assistant",
        "tool_result",
        "tool_result",
    ]
    assert result.turns[1].text == ""
    assert result.lines == 2
    turns = rendered(result, measure_of("words"), "s")
    assert [turn.call_id for turn in turns] == [
        None,
        turns[0].calls[0].id,
        turns[0].calls[1].id,
    ]
    assert turns[2].text == "the second file's lines"


def test_a_storage_cut_over_a_tool_output_never_splits_a_tail_scope_in_the_turns_beside_it() -> (
    None
):
    """The draft's view, the strip over the whole session then the cut, equals the replay's view, the strip over the stored cut then the recut, because a tail row sits in a human, assistant or system turn and a storage cut runs over tool outputs alone.

    A tail form's opener in a human turn with a grading line after it, beside a tool output of
    40,006 words the reference cut splits: the human turn loses the opener and the line in both
    views, the tool output is the same cut in both, and the grading line reaches neither.
    """

    opener = EXAMPLES["end_by_echo_marker"][0][0]
    messages = [
        message("human", f"Run the suite.\n{opener}\nGrading ends here\n"),
        message("tool_result", " ".join(f"w{n}" for n in range(1, 40_007))),
        message("assistant", "Done."),
    ]

    drafted = truncated_messages(stripped_messages(messages).turns, REFERENCE, "words")
    stored = truncated_messages(messages, REFERENCE, "words")
    replayed = truncated_messages(stripped_messages(stored).turns, REFERENCE, "words")

    assert [rendered_text(turn) for turn in drafted] == [
        rendered_text(turn) for turn in replayed
    ]
    assert rendered_text(drafted[0]) == "Run the suite.\n"
    assert isinstance(drafted[1].text, TruncatedText)
    assert not any("Grading ends here" in rendered_text(turn) for turn in replayed)


def test_a_session_with_no_form_is_the_same_messages() -> None:
    """A session no form is in comes back as the same message objects in order at count 0, and no messages as none."""

    messages = [message("human", BODY), message("assistant", "Done.")]

    result = stripped_messages(messages)

    assert [
        kept is given for kept, given in zip(result.turns, messages, strict=True)
    ] == [True, True]
    assert result.lines == 0
    assert stripped_messages([]) == ([], 0)

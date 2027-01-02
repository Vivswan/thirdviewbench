"""A tool call carried structurally on the Message, its text rendered at read and never stored.

The call keeps an argument value whole whatever characters it holds, the renderer shows it as
name(key=value, ...) as the stored text once read, the stored line carries the structure and so a
session with a call takes a new id, the scrub reaches every text inside the arguments, the draft's
transcript reads the rendering, and a stored log holding the old text form is refused by place.
"""

import json
import traceback
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.survey import ISSUES

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import Message, Run, ToolCall
from thirdviewbench.data.audit.call.retry import Retry
from thirdviewbench.data.audit.call.tokens import WORDS
from thirdviewbench.data.build.draft.input import place_refused
from thirdviewbench.data.build.draft.prompts import shipped, transcript
from thirdviewbench.data.build.folder.hashes import session_id_of
from thirdviewbench.data.build.text.boilerplate import stripped_messages
from thirdviewbench.data.survey.rules.rules import UNREAD_KIND, message_tokens
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import openai_messages
from thirdviewbench.data.survey.sources.records import (
    LogError,
    Reader,
    RowGroup,
    message_named,
    messages_of,
    rendered_call,
    run_named,
    session_bytes,
    turns_of,
)
from thirdviewbench.data.survey.worker.pool import worker_pool
from thirdviewbench.data.survey.worker.scrub import (
    Ledger,
    MergedKeysError,
    scrubbed_call,
)
from thirdviewbench.data.survey.worker.worker import (
    OUTSIDE_CONTRACT,
    Work,
    read_group,
    scrubbed_run,
)

SOURCE = "example-source"
ROW = "example-1"

# The place of the one call's arguments in a two-message run.
ARGUMENTS = ("messages", 1, "tool_calls", 0, "arguments")

# A query whose one argument holds a comma-space and an equals sign, the two characters the rendering spends.
QUERY = "SELECT a, b FROM t WHERE k = 'v'"

# The one call as the reader keeps it, and as a reader shows it.
CALL = ToolCall(name="query_db", arguments={"sql": QUERY})
CALL_TEXT = "query_db(sql=SELECT a, b FROM t WHERE k = 'v')"

# The assistant turn making the call, and the line the text form stored for it.
CALLING = Message(
    role="assistant",
    text="",
    tool_calls=[CALL],
    kind="assistant",
    provenance="recorded",
)
TEXT_FORM_LINE = (
    b'{"role":"assistant","text":"","tool_calls":['
    b"\"query_db(sql=SELECT a, b FROM t WHERE k = 'v')\"]}\n"
)


def test_an_argument_value_with_a_comma_and_an_equals_sign_stays_whole() -> None:
    """A hand-written source's call carries its value intact through the reader and the shared check, where the text form could not be cut back into its parts; the rendering at read is the text form's for such a value."""

    serialized = json.dumps(
        [
            {"role": "user", "content": "Which rows?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "function": {
                            "name": "query_db",
                            "arguments": json.dumps({"sql": QUERY}),
                        }
                    }
                ],
            },
        ]
    )

    messages = turns_of(
        openai_messages.turns_in(serialized, "messages", SOURCE),
        "data",
        SOURCE,
    )

    assert messages[1].tool_calls == [CALL]
    assert messages[1].tool_calls[0].arguments == {"sql": QUERY}
    assert rendered_call(messages[1].tool_calls[0]) == CALL_TEXT


@pytest.mark.parametrize(
    ("call", "text"),
    [
        (
            ToolCall(name="ls", arguments={"path": ".", "all": True}),
            "ls(path=., all=true)",
        ),
        (ToolCall(name="bash", arguments="git status"), "bash(git status)"),
        (ToolCall(name="Bash", arguments=None), "Bash"),
        (ToolCall(name="run", arguments={}), "run()"),
        (
            ToolCall(name="edit", arguments={"lines": [1, 2], "at": {"file": "a.py"}}),
            "edit(lines=1, 2, at=file=a.py)",
        ),
    ],
    ids=["object", "command-string", "name-alone", "empty-object", "nested"],
)
def test_the_renderer_shows_each_argument_form_as_the_text_form_did(
    call: ToolCall, text: str
) -> None:
    """An object renders as key=value pairs, a command string as itself, a nested value decoded, and a call the reader carried the name of alone as the bare name, as the draft's transcript named it."""

    assert rendered_call(call) == text


def test_the_id_bytes_carry_the_structure_and_the_session_takes_a_new_id() -> None:
    """The id's bytes cover the calls as the agent made them, so the id over a message with a call differs from the text form's, pinned as a changed id; a message without a call keeps its bytes and its id."""

    stored = session_bytes([CALLING])

    assert stored == (
        b'{"role":"assistant","text":"","tool_calls":[{"name":"query_db",'
        b'"arguments":{"sql":"SELECT a, b FROM t WHERE k = \'v\'"}}]}\n'
    )
    assert session_id_of(stored) != session_id_of(TEXT_FORM_LINE)
    assert (
        session_bytes(
            [
                Message(
                    role="user", text="Which rows?", kind="human", provenance="recorded"
                )
            ]
        )
        == b'{"role":"user","text":"Which rows?","tool_calls":[]}\n'
    )


def test_a_stored_log_in_the_text_form_is_refused_by_place() -> None:
    """No store reads the text form, so a log line holding it is refused at the call's place and type, never by its text."""

    with pytest.raises(LogError, match=r"^line 1: tool_calls: model_type$"):
        messages_of(TEXT_FORM_LINE)


def test_a_blank_name_is_no_call() -> None:
    """The contract refuses a blank tool name, so a reader never hands one on and a scrub that empties one is refused with the row."""

    with pytest.raises(RefusalError):
        ToolCall(name=" ", arguments={})


def test_the_scrub_reaches_every_text_inside_the_arguments() -> None:
    """A home path nested in a list inside the arguments is placed as a text field's is, and the ledger counts it; a number and a null pass as they are."""

    ledger = Ledger(7)
    call = ToolCall(
        name="edit",
        arguments={"paths": ["/home/octocat/notes.md"], "count": 2, "mode": None},
    )

    scrubbed = scrubbed_call(call, ledger, (), (), ARGUMENTS)

    assert scrubbed["name"] == "edit"
    assert scrubbed["arguments"]["count"] == 2
    assert scrubbed["arguments"]["mode"] is None
    assert "/home/octocat/" not in str(scrubbed["arguments"])
    assert ledger.home_path_count == 1


def test_the_tokens_and_the_transcript_read_the_rendering() -> None:
    """The token count and the draft's transcript spend the rendered text, so a structured call costs what its text form cost."""

    def counter(texts: list[str]) -> list[int]:
        return [len(text.split()) for text in texts]

    run = Run(
        source=SOURCE,
        source_id=ROW,
        pillar="data",
        session_model="example/model-a",
        repository=None,
        task="example-task-1",
        task_kind="data analysis",
        language="unknown",
        verifiable=True,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=[
            Message(
                role="user", text="Which rows?", kind="human", provenance="recorded"
            ),
            CALLING,
        ],
    )

    assert message_tokens(run.messages, counter) == [2, len(CALL_TEXT.split())]
    assert f"[tool calls: {CALL_TEXT}]" in transcript(
        shipped().texts.drafter.frame, stripped_messages(run.messages)
    )


def test_the_scrub_reaches_a_key_as_it_reaches_a_value() -> None:
    """A listed or placed path used as an argument's key is replaced as the same path is in a value, through the same ledger, so neither form survives in the session bytes."""

    ledger = Ledger(7)
    path = "/home/octocat/notes.md"
    call = ToolCall(name="edit", arguments={path: path})

    scrubbed = scrubbed_call(call, ledger, (), (), ARGUMENTS)

    ((key, value),) = scrubbed["arguments"].items()
    assert key == value
    assert "/home/octocat/" not in key
    assert ledger.home_path_count == 2


def test_two_keys_scrubbed_to_one_are_refused_never_merged() -> None:
    """Two listed keys with one replacement would collide in the arguments and the first argument's value would be lost, two sessions then hashing alike: the scrub refuses the call at the arguments' place, through scrubbed_call and through the run."""

    listed = (("/listed/a", "file"), ("/listed/b", "file"))
    call = ToolCall(name="edit", arguments={"/listed/a": 1, "/listed/b": 2})
    with pytest.raises(MergedKeysError) as raised:
        scrubbed_call(call, Ledger(7), (), listed, ARGUMENTS)

    assert raised.value.place == "messages.1.tool_calls.0.arguments"

    run = Run(
        source=SOURCE,
        source_id=ROW,
        pillar="data",
        session_model="example/model-a",
        repository=None,
        task="example-task-1",
        task_kind="data analysis",
        language="unknown",
        verifiable=True,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=[
            Message(
                role="user", text="Which rows?", kind="human", provenance="recorded"
            ),
            Message(
                role="assistant",
                text="",
                tool_calls=[call],
                kind="assistant",
                provenance="recorded",
            ),
        ],
    )

    with pytest.raises(
        ValueError,
        match=r"^example-source: a record: the scrub would merge two keys at messages\.1\.tool_calls\.0\.arguments$",
    ):
        scrubbed_run(run, (), listed, "a record")


# A text no UTF-8 encoder takes: a lone surrogate, as json.loads lets through from a JSON escape and a name read with surrogateescape carries.
SURROGATE = "a\ud800"

# The two kinds a lone surrogate is refused by: the shape's own, for a text under a pattern, which pydantic's regex refuses before the text rule reads it, and the text rule's, for every other text.
NOT_A_STRING = (
    "Input should be a valid string, unable to parse raw data as a unicode string"
)
NOT_UNICODE = "is not valid Unicode"

# A whole assistant document for the contract, with the slot given replaced.
ASSISTANT = {
    "role": "assistant",
    "text": "",
    "tool_calls": [],
    "kind": "assistant",
    "provenance": "recorded",
}


@pytest.mark.parametrize(
    ("document", "place"),
    [
        ({**ASSISTANT, "text": SURROGATE}, "text"),
        (
            {
                **ASSISTANT,
                "tool_calls": [{"name": "edit", "arguments": {"path": SURROGATE}}],
            },
            "tool_calls.0.arguments key 1 of 1",
        ),
        (
            {
                **ASSISTANT,
                "tool_calls": [{"name": "edit", "arguments": {SURROGATE: 1}}],
            },
            "tool_calls.0.arguments key 1 of 1, [key]",
        ),
        (
            {
                **ASSISTANT,
                "tool_calls": [
                    {"name": "edit", "arguments": {"a": [{"b": SURROGATE}]}}
                ],
            },
            "tool_calls.0.arguments key 1 of 1, 0 key 1 of 1",
        ),
        (
            {**ASSISTANT, "tool_calls": [{"name": SURROGATE, "arguments": None}]},
            "tool_calls.0.name",
        ),
    ],
    ids=[
        "content",
        "an argument value",
        "an argument key",
        "a nested argument",
        "a name",
    ],
)
def test_a_lone_surrogate_in_a_message_is_refused_at_construction_by_place_and_kind(
    document: dict[str, object], place: str
) -> None:
    """A lone surrogate in a message's text, a call's name or anywhere in its arguments, a key included, once passed the contract and failed at the worker's write, far from the row and with no position.

    Every text a contract declares is Text, whose validator refuses it at pydantic's own place
    through the renderer, a key by its position and, for a refused key, the marker; the text
    itself in no line.
    """

    # A text under a pattern, the call's name, is refused by pydantic's regex before the rule reads it, in pydantic's own kind.
    kind = NOT_A_STRING if place == "tool_calls.0.name" else NOT_UNICODE

    with pytest.raises(ValueError) as refused:
        message_named(document, SOURCE, "turn 1")

    assert str(refused.value) == f"{SOURCE}: turn 1: {place}: {kind}"
    assert SURROGATE not in str(refused.value)


def test_a_lone_surrogate_in_a_run_s_text_field_is_refused_by_field_and_kind() -> None:
    """The run's own texts take the rule: the task, under a pattern, by the shape's own kind, and a problem, a bare text, by the text rule's; the first by the contract's field order said."""

    fields = {
        "source": SOURCE,
        "source_id": ROW,
        "pillar": "data",
        "session_model": "example/model-a",
        "repository": None,
        "task": "example-task-1",
        "task_kind": "data analysis",
        "language": "unknown",
        "verifiable": True,
        "resolved": None,
        "ended": True,
        "end_kind": "final_report",
        "messages": [],
        "problems": ("kept", SURROGATE),
    }

    with pytest.raises(ValueError) as refused:
        run_named(SOURCE, None, **{**fields, "task": SURROGATE, "problems": ()})
    assert str(refused.value) == f"{SOURCE}: task: {NOT_A_STRING}"

    with pytest.raises(ValueError) as refused:
        run_named(SOURCE, None, **fields)
    assert str(refused.value) == f"{SOURCE}: problems.1: {NOT_UNICODE}"


# Two argument keys that are one login at two mail hosts under the reserved test domain: the scrub's classes alone write them as one key.
MERGING = {"example-user@alpha.test": 1, "example-user@beta.test": 2}

# A replacement list that renames the two apart before the classes see them.
RENAMED_APART = (
    ("example-user@alpha.test", "left"),
    ("example-user@beta.test", "right"),
)


def merging_run(row: dict[str, object]) -> Run:
    """An in-memory adapter's run over the row: a call whose two keys the scrub's classes merge."""

    del row

    return Run(
        source=ISSUES.name,
        source_id=ROW,
        pillar=ISSUES.pillar,
        session_model="example/model-a",
        repository="example-org/alpha",
        task="example-task-1",
        task_kind="issue",
        language="python",
        verifiable=True,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=[
            Message(
                role="user", text="Which rows?", kind="human", provenance="recorded"
            ),
            Message(
                role="assistant",
                text="",
                tool_calls=[ToolCall(name="edit", arguments=MERGING)],
                kind="assistant",
                provenance="recorded",
            ),
        ],
    )


def no_groups(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """The in-memory reader plans nothing: the test hands the worker its one group."""

    del boundary, location, columns

    return []


def one_row(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[dict[str, object]]:
    """The in-memory reader's one row, through no boundary: the row is the test's own."""

    del boundary, group, columns, limit

    return iter([{"id": ROW}])


def test_the_worker_refuses_a_merge_by_the_row_s_position_and_takes_the_operator_s_renames(
    tmp_path: Path,
) -> None:
    """The scrub's key rule runs in the worker alone, with the operator's replacements, which take precedence over the classes.

    Two keys a list renames apart are accepted, and a real merge is refused by the row's
    position in the group, the house refusal itself and no wrapping of it. An early check
    without the list once refused the renamed pair.
    """

    source = replace(
        ISSUES,
        entries=(FileEntry(path=str(tmp_path / "rows.parquet")),),
        reader=Reader(groups=no_groups, rows=one_row),
        run_of=merging_run,
    )
    boundary = Boundary.of(source)
    assert boundary.admits_entry(source.entries[0])
    work = Work(
        source,
        boundary.ticket_of(1, RowGroup(source.entries[0].path, 0, 1, 0)),
        None,
        WORDS,
        (),
        (),
        Retry(),
        0,
        0,
    )

    with pytest.raises(MergedKeysError) as refused:
        read_group(work)

    assert str(refused.value) == (
        f"{ISSUES.name}: group 0 row 0: "
        "the scrub would merge two keys at messages.1.tool_calls.0.arguments"
    )
    assert len(read_group(replace(work, listed=RENAMED_APART)).summaries) == 1


def model_outside_run(row: dict[str, object]) -> Run:
    """An in-memory adapter's run over the row, its model a blank, which the contract refuses at construction."""

    del row

    return Run(
        source=ISSUES.name,
        source_id=ROW,
        pillar=ISSUES.pillar,
        session_model=" ",
        repository="example-org/alpha",
        task="example-task-1",
        task_kind="issue",
        language="python",
        verifiable=True,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=[],
    )


def test_a_refusal_raised_in_a_worker_reaches_the_parent_whole(tmp_path: Path) -> None:
    """The scrub's key refusal crosses the process boundary as itself, its line and the mapping's place, which the parent reads from the refusal and never from a cause.

    A run the contract refuses at construction is the row's, an unread run under the kind, and
    crosses as its summary. The key rule's refusal once came back with its whole sentence as
    its place.
    """

    source = replace(
        ISSUES,
        entries=(FileEntry(path=str(tmp_path / "rows.parquet")),),
        reader=Reader(groups=no_groups, rows=one_row),
        run_of=merging_run,
    )
    boundary = Boundary.of(source)
    assert boundary.admits_entry(source.entries[0])
    work = Work(
        source,
        boundary.ticket_of(1, RowGroup(source.entries[0].path, 0, 1, 0)),
        None,
        WORDS,
        (),
        (),
        Retry(),
        0,
        0,
    )
    outside = replace(work, source=replace(source, run_of=model_outside_run))

    with worker_pool(1) as pool:
        with pytest.raises(MergedKeysError) as merged:
            pool.submit(read_group, work).result()
        (unread,) = pool.submit(read_group, outside).result().summaries

    assert str(merged.value) == (
        f"{ISSUES.name}: group 0 row 0: "
        "the scrub would merge two keys at messages.1.tool_calls.0.arguments"
    )
    assert "input_value" not in "".join(traceback.format_exception(merged.value))
    assert place_refused(merged.value) == "messages.1.tool_calls.0.arguments"
    assert (unread.task_kind, unread.problems) == (
        UNREAD_KIND,
        (f"{OUTSIDE_CONTRACT}: string_pattern_mismatch",),
    )

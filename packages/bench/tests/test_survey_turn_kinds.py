"""A turn's kind as the format readers label it, and what the kind drives.

The derived default in the shared check, the openai_messages marking, the ATIF observation, the
Nebius events, the markup lift's two shapes, the stored bytes that leave
the kind out, the human signals, and the complete filter over an SFT-shaped source. Each pin is
over hand-written bytes in the format's own shape, never a recorded row.
"""

import json
from dataclasses import replace

import pytest
from helpers.survey import ISSUES, PINNED

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.survey.run import (
    DERIVED_KIND,
    Message,
    MessageRole,
    Run,
    ToolCall,
    TurnKind,
)
from thirdviewbench.data.build.folder.hashes import session_id_of
from thirdviewbench.data.survey.rules.filters import (
    complete,
    last_user_turn_of,
    opens_with_user,
    signals_of,
)
from thirdviewbench.data.survey.sources.formats import (
    atif,
    markup,
    nebius_trajectory,
    openai_messages,
)
from thirdviewbench.data.survey.sources.records import (
    RowShapeError,
    Turn,
    marks_result,
    messages_of,
    session_bytes,
    stored_bytes,
    turns_of,
)
from thirdviewbench.testing import rows_of

SOURCE = "example-source"
ROW = "example-1"

# A sentence planted where a refusal must not carry it.
PLANTED = "SHOULD_NOT_LEAK"

# A system prompt and a question, as the data agent's SFT records open.
OPENING: list[Turn] = [
    ("system", "You are a data agent. Call one tool per turn as XML.", []),
    ("user", "Which region had the highest total sales in the example year?", []),
]

# The qwen3_xml record's agent turns: a call, its result under the user role, a second call and result, then the return_answer call and its result.
ANSWERED: list[Turn] = [
    *OPENING,
    (
        "assistant",
        "<think>Look at the sales table first.</think>\n<function=schema_inspect>\n<parameter=table>sales</parameter>\n</function>",
        [],
    ),
    ("user", "The tool schema_inspect was called: sales(region TEXT, amount REAL)", []),
    (
        "assistant",
        "<think>Sum by region.</think>\n<function=query_db>\n<parameter=sql>SELECT region, SUM(amount) AS total FROM sales GROUP BY region</parameter>\n</function>",
        [],
    ),
    ("user", 'The tool query_db was called: [["north", 1200.5]]', []),
    (
        "assistant",
        '<think>Report the region.</think>\n<function=return_answer>\n<parameter=answer>{"region": "north"}</parameter>\n</function>',
        [],
    ),
    ("user", "The tool return_answer was called: accepted.", []),
]

# The same record with the human speaking again after the answer's result.
ASKED_AGAIN: list[Turn] = [
    *ANSWERED,
    ("user", "Thanks. And the lowest region?", []),
]

# One call_tool assistant turn: the reasoning, a call, its result inside the text, more reasoning, and the answer with a citation.
CALL_TOOL_TURN = (
    "<think>Search first.</think>\n"
    '<call_tool name="google_search" limit="2">example effect small samples</call_tool>\n'
    "<tool_output>\n"
    '<snippet id="s1">The example effect shrinks as the sample grows.</snippet>\n'
    '<snippet id="s2">Two reviews find none below thirty cases.</snippet>\n'
    "</tool_output>\n"
    "<think>Enough to answer.</think>\n"
    '<answer>The example effect shrinks as the sample grows <cite id="s1">and two reviews find none below thirty cases</cite>.</answer>'
)

# The result the call_tool turn carries, the snippets as the tool wrote them.
SNIPPETS = (
    '<snippet id="s1">The example effect shrinks as the sample grows.</snippet>\n'
    '<snippet id="s2">Two reviews find none below thirty cases.</snippet>'
)

# The answer the call_tool turn ends on, its citation kept as the model's words.
ANSWER = 'The example effect shrinks as the sample grows <cite id="s1">and two reviews find none below thirty cases</cite>.'


def kinds_of(messages: list[Message]) -> list[TurnKind]:
    """The kinds in order."""

    return [message.kind for message in messages]


def agentic_run(messages: list[Message], ended: bool) -> Run:
    """An agentic run of the data pillar over the messages, ended or not by its marker."""

    return Run(
        source=SOURCE,
        source_id=ROW,
        pillar="data",
        session_model="example/model-a",
        repository=None,
        task="example-task-1",
        task_kind="data analysis",
        language="unknown",
        verifiable=True,
        resolved=True,
        ended=ended,
        end_kind="final_report",
        messages=messages,
    )


@pytest.mark.parametrize(
    ("role", "kind"),
    [
        ("system", "system"),
        ("user", "human"),
        ("assistant", "assistant"),
        ("tool", "tool_result"),
    ],
)
def test_a_role_derives_its_kind_where_the_reader_tells_none(
    role: MessageRole, kind: TurnKind
) -> None:
    """A three-member turn takes the kind its role derives, the default every reader without a marking of its own falls back on; the derived table and the shared check agree."""

    (message,) = turns_of([(role, "words", [])], "coding", SOURCE)

    assert (message.role, message.kind) == (role, kind)
    assert DERIVED_KIND[role] == kind


def test_a_reader_s_fourth_member_is_the_kind_the_shared_check_keeps() -> None:
    """A tool result under the user role is the one kind a reader tells beyond the role, and the check keeps it with the role as the source wrote it."""

    (message,) = turns_of([("user", "a.txt", [], "tool_result")], "coding", SOURCE)

    assert (message.role, message.kind, message.text) == (
        "user",
        "tool_result",
        "a.txt",
    )


@pytest.mark.parametrize(
    ("role", "kind"),
    [
        ("tool", "human"),
        ("assistant", "tool_result"),
        ("system", "human"),
        ("user", "assistant"),
        ("user", "system"),
    ],
)
def test_a_kind_against_its_role_is_no_message(
    role: MessageRole, kind: TurnKind
) -> None:
    """A human turn under the tool role, or a tool result under the assistant's, is a state no reader may write: the contract refuses the pair, and admits each role's own kind and the result under the user role."""

    with pytest.raises(RefusalError, match="is no kind of the message's role"):
        Message(role=role, text="words", kind=kind, provenance="recorded")

    assert (
        Message(
            role=role, text="words", kind=DERIVED_KIND[role], provenance="recorded"
        ).kind
        == DERIVED_KIND[role]
    )
    assert (
        Message(
            role="user", text="words", kind="tool_result", provenance="recorded"
        ).kind
        == "tool_result"
    )


@pytest.mark.parametrize("role", ["tool", "user"])
def test_a_tool_call_on_a_tool_result_is_no_message(role: MessageRole) -> None:
    """A tool result under either role that carries a tool call is refused at tool_calls: the picks count a tool result whole as tool output, so a call there would be counted as output and never as the conversation's.

    The same result without a call is a message, its calls empty.
    """

    call = ToolCall(name="shell", arguments=None)

    with pytest.raises(RefusalError) as refusal:
        Message(
            role=role,
            text="output",
            tool_calls=[call],
            kind="tool_result",
            provenance="recorded",
        )

    first = refusal.value.error.errors()[0]
    assert "carries a tool call on a tool result" in first["msg"]

    assert (
        Message(
            role=role, text="output", kind="tool_result", provenance="recorded"
        ).tool_calls
        == []
    )


def test_openai_messages_tell_a_tool_result_by_the_role_or_by_the_call_id_under_the_user() -> (
    None
):
    """A tool-role message is a tool result, a user-role message carrying tool_call_id is one too, the format's own marking of a result in a set that writes results under the user, and a plain user message is human."""

    serialized = json.dumps(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "List the files."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"function": {"name": "ls", "arguments": '{"path": "."}'}}
                ],
            },
            {"role": "tool", "content": "a.txt", "tool_call_id": "call-1"},
            {"role": "user", "content": "b.txt", "tool_call_id": "call-2"},
            {"role": "user", "content": "And the docs folder?"},
            {"role": "assistant", "content": "guide.md"},
        ]
    )

    messages = turns_of(
        openai_messages.turns_in(serialized, "messages", SOURCE),
        "assistant",
        SOURCE,
    )

    assert kinds_of(messages) == [
        "system",
        "human",
        "assistant",
        "tool_result",
        "tool_result",
        "human",
        "assistant",
    ]
    assert [message.role for message in messages[3:6]] == ["tool", "user", "user"]
    assert messages[2].tool_calls == [ToolCall(name="ls", arguments={"path": "."})]


def test_an_atif_action_output_is_a_tool_result_and_a_user_step_human() -> None:
    """An agent step's action output is the tool's answer, a user step the human's, and an agent step without an action the assistant's answer, through the v2 reader."""

    records = [
        {
            "type": "meta",
            "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"},
        },
        {
            "type": "trajectory",
            "trajectory_id": "t",
            "trajectory": {"agent": {"name": "example"}},
        },
        {
            "type": "step",
            "trajectory_id": "t",
            "step": {
                "step_id": 1,
                "source": "user",
                "content": [{"type": "text", "text": "List the files."}],
            },
        },
        {
            "type": "step",
            "trajectory_id": "t",
            "step": {
                "step_id": 2,
                "source": "agent",
                "content": [
                    {"type": "text", "text": "Listing."},
                    {"type": "action", "action_id": "c1"},
                ],
                "actions": [
                    {
                        "action_id": "c1",
                        "name": "ls",
                        "arguments": {"path": "."},
                        "output": [{"type": "text", "text": "a.txt"}],
                    }
                ],
            },
        },
        {
            "type": "step",
            "trajectory_id": "t",
            "step": {
                "step_id": 3,
                "source": "agent",
                "content": [{"type": "text", "text": "One file, a.txt."}],
            },
        },
    ]
    trajectory = atif.root_of(
        atif.document_of(records, SOURCE, "where"), SOURCE, "where"
    )

    messages = turns_of(atif.turns_of(trajectory, SOURCE, "where"), "coding", SOURCE)

    assert kinds_of(messages) == ["human", "assistant", "tool_result", "assistant"]
    assert [message.role for message in messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]


def test_a_nebius_tool_result_event_is_a_tool_result() -> None:
    """The prompt's user message is human, the assistant message with its call the assistant's, the tool_result event the tool's answer, and the final message the assistant's report."""

    trajectory = json.dumps(
        {
            "events": [
                {
                    "type": "prompt",
                    "messages": [{"role": "user", "content": "Fix the import."}],
                },
                {"type": "assistant_message", "content": "Looking."},
                {"type": "tool_call", "tool": "bash", "input": {"command": "cat a.py"}},
                {"type": "tool_result", "content": "import b\n", "tool_call_id": "c1"},
                {"type": "final_message", "content": "Done: b imported."},
            ]
        }
    )

    read = nebius_trajectory.read_trajectory(trajectory, SOURCE)
    messages = turns_of(read.turns, "coding", SOURCE)

    assert kinds_of(messages) == ["human", "assistant", "tool_result", "assistant"]
    assert read.ended is True


def test_the_call_tool_shape_splits_one_assistant_turn_into_call_result_and_answer() -> (
    None
):
    """One assistant turn holding the reasoning, a call, its result and the answer becomes the call on an assistant turn, the result a tool turn, and the answer the final assistant turn, the reasoning gone and the citation kept."""

    turns, problems = markup.lifted(
        [*OPENING[1:], ("assistant", CALL_TOOL_TURN, [])], markup.CALL_TOOL, SOURCE
    )

    messages = turns_of(turns, "research", SOURCE)

    assert problems == ()
    assert [(m.role, m.kind, m.text, m.tool_calls) for m in messages] == [
        ("user", "human", OPENING[1][1], []),
        (
            "assistant",
            "assistant",
            "",
            [
                ToolCall(
                    name="google_search",
                    arguments={"limit": "2", "query": "example effect small samples"},
                )
            ],
        ),
        ("tool", "tool_result", SNIPPETS, []),
        ("assistant", "assistant", ANSWER, []),
    ]
    assert complete(agentic_run(messages, ended=True)) is True


@pytest.mark.parametrize(
    ("content", "turns", "problems"),
    [
        (
            '<think>As in <call_tool name="x">q</call_tool>.</think>\nIt is up.',
            [("assistant", "It is up.", [])],
            (),
        ),
        (
            'Searching.\n<call_tool name="x">q</call_tool>',
            [("assistant", "Searching.", [("x", {"query": "q"})])],
            (),
        ),
        (
            "Searching.\n<call_tool>q</call_tool>",
            [("assistant", "Searching.\n<call_tool>q</call_tool>", [])],
            (markup.KEPT_BLOCK,),
        ),
        (
            '<call_tool name="  ">q</call_tool>',
            [("assistant", '<call_tool name="  ">q</call_tool>', [])],
            (markup.KEPT_BLOCK,),
        ),
        (
            '<tool_output><webpage id="w1">A page.</webpage></tool_output>',
            [("assistant", "", []), ("tool", '<webpage id="w1">A page.</webpage>', [])],
            (),
        ),
        ("", [("assistant", "", [])], ()),
        (
            "Searching.\n<call_tool name=x>q</call_tool>",
            [("assistant", "Searching.\n<call_tool name=x>q</call_tool>", [])],
            (markup.KEPT_BLOCK,),
        ),
        (
            '<call_tool name="x" junk>q</call_tool>',
            [("assistant", '<call_tool name="x" junk>q</call_tool>', [])],
            (markup.KEPT_BLOCK,),
        ),
        (
            '<call_tool name="x" name="y">q</call_tool>',
            [("assistant", '<call_tool name="x" name="y">q</call_tool>', [])],
            (markup.KEPT_BLOCK,),
        ),
        (
            '<call_tool name="x y">q</call_tool>',
            [("assistant", '<call_tool name="x y">q</call_tool>', [])],
            (markup.KEPT_BLOCK,),
        ),
    ],
    ids=[
        "call-inside-reasoning",
        "words-then-call",
        "block-without-a-name",
        "name-blank",
        "result-first",
        "no-words",
        "attribute-unquoted",
        "attribute-junk",
        "attribute-twice",
        "name-with-whitespace",
    ],
)
def test_a_call_tool_block_is_a_call_only_when_well_formed_and_outside_the_reasoning(
    content: str, turns: list[Turn], problems: tuple[str, ...]
) -> None:
    """A block quoted inside the reasoning goes with it, a block without a name stays as the model's words with the problem named, a result opening the text stands after an empty assistant turn, and an empty text is one empty turn."""

    assert markup.lifted([("assistant", content, [])], markup.CALL_TOOL, SOURCE) == (
        turns,
        problems,
    )


def test_the_qwen3_xml_shape_tells_each_result_under_the_user_role_and_folds_the_answer() -> (
    None
):
    """Each call leaves the assistant's text as a rendered call, the user-role turn after it is a tool result as the source wrote it, the return_answer call's parameter is the final report's text, and its result after it is a tool result too."""

    turns, problems = markup.lifted(ANSWERED, markup.QWEN3_XML, SOURCE)

    messages = turns_of(turns, "data", SOURCE)

    assert problems == ()
    assert [(m.role, m.kind, m.tool_calls) for m in messages] == [
        ("system", "system", []),
        ("user", "human", []),
        (
            "assistant",
            "assistant",
            [ToolCall(name="schema_inspect", arguments={"table": "sales"})],
        ),
        ("user", "tool_result", []),
        (
            "assistant",
            "assistant",
            [
                ToolCall(
                    name="query_db",
                    arguments={
                        "sql": "SELECT region, SUM(amount) AS total FROM sales GROUP BY region"
                    },
                )
            ],
        ),
        ("user", "tool_result", []),
        ("assistant", "assistant", []),
        ("user", "tool_result", []),
    ]
    assert [m.text for m in messages[2:4]] == ["", ANSWERED[3][1]]
    assert messages[6].text == '{"region": "north"}'


def test_the_system_and_human_turns_are_never_lifted_from() -> None:
    """A call written in a human turn or the system prompt is the words of that turn, the human's or the prompt's, and labels nothing."""

    quoted = "Call tools as <function=NAME><parameter=KEY>value</parameter></function>."
    turns, problems = markup.lifted(
        [("system", quoted, []), ("user", quoted, []), ("assistant", "Noted.", [])],
        markup.QWEN3_XML,
        SOURCE,
    )

    assert problems == ()
    assert turns == [
        ("system", quoted, []),
        ("user", quoted, []),
        ("assistant", "Noted.", []),
    ]


@pytest.mark.parametrize(
    ("turns", "ended", "whole"),
    [(ANSWERED, True, True), (ASKED_AGAIN, True, False), (ANSWERED, False, False)],
    ids=["answered-then-its-result", "the-human-again", "not-ended-by-its-marker"],
)
def test_the_complete_filter_reads_an_sft_shaped_record_by_its_kinds(
    turns: list[Turn], ended: bool, whole: bool
) -> None:
    """A record that ends on the answer's result under the user role is whole, one that ends on the human speaking again is not, and one its source did not end is not, whatever its turns: the two new cases the base dropped and kept."""

    messages = turns_of(
        markup.lifted(turns, markup.QWEN3_XML, SOURCE)[0], "data", SOURCE
    )

    assert complete(agentic_run(messages, ended=ended)) is whole


def test_the_id_bytes_and_the_session_id_leave_the_kind_out() -> None:
    """The id's bytes cover the role, the text and the calls alone, so a reader learning to tell a tool result under the user role moves no pinned id."""

    human = Message(role="user", text="b.txt", kind="human", provenance="recorded")
    result = Message(
        role="user", text="b.txt", kind="tool_result", provenance="recorded"
    )

    assert session_bytes([human]) == b'{"role":"user","text":"b.txt","tool_calls":[]}\n'
    assert session_bytes([result]) == session_bytes([human])
    assert session_id_of(session_bytes([result])) == session_id_of(
        session_bytes([human])
    )


def test_the_human_signals_read_the_kind_and_pass_a_result_under_the_user_role_by() -> (
    None
):
    """The later-turn count, the last human turn and the later directive read the human's turns alone, so a result carrying a directive's words is none of them, and a run opening on a result opens with no human."""

    messages = [
        Message(role="system", text="Be brief.", kind="system", provenance="recorded"),
        Message(
            role="user",
            text="Plan the beds. Respond in JSON only.",
            kind="human",
            provenance="recorded",
        ),
        Message(
            role="assistant",
            text="",
            tool_calls=[ToolCall(name="lookup", arguments={"q": "beds"})],
            kind="assistant",
            provenance="recorded",
        ),
        Message(
            role="user",
            text="Use bullet points for the steps.",
            kind="tool_result",
            provenance="recorded",
        ),
        Message(
            role="assistant",
            text='{"beds": 3}',
            kind="assistant",
            provenance="recorded",
        ),
    ]

    signals = signals_of(messages)
    last = last_user_turn_of(messages)

    assert signals.later_human_turns == 0
    assert signals.directives.later_user is None
    assert signals.directives.opening_user is not None
    assert last is not None and (last.is_opening, last.chars) == (
        True,
        len(messages[1].text),
    )
    assert opens_with_user(messages) is True
    assert opens_with_user([messages[0], messages[3], messages[4]]) is False


def test_a_null_or_blank_tool_call_id_marks_no_result_under_the_user_role() -> None:
    """A uniform-schema row carries the key on every message with null in it, and a blank id names no call: only a non-null, non-blank tool_call_id on a user-role message marks a result, so such a row's human turns stay human and its run stays whole."""

    serialized = json.dumps(
        [
            {"role": "system", "content": "Be brief.", "tool_call_id": None},
            {"role": "user", "content": "List the files.", "tool_call_id": None},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"function": {"name": "ls", "arguments": "{}"}}],
                "tool_call_id": None,
            },
            {"role": "tool", "content": "a.txt", "tool_call_id": "call-1"},
            {"role": "assistant", "content": "One file.", "tool_call_id": None},
            {"role": "user", "content": "Thanks.", "tool_call_id": ""},
            {"role": "user", "content": "And the docs?", "tool_call_id": 0},
            {"role": "user", "content": "And the tests?", "tool_call_id": False},
        ]
    )

    messages = turns_of(
        openai_messages.turns_in(serialized, "messages", SOURCE),
        "coding",
        SOURCE,
    )

    assert kinds_of(messages) == [
        "system",
        "human",
        "assistant",
        "tool_result",
        "assistant",
        "human",
        "human",
        "human",
    ]
    assert complete(agentic_run(messages[:5], ended=True)) is True
    assert [marks_result(marker) for marker in ("call-1", " ", "", None, 0, False)] == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]


def test_a_human_turn_after_a_call_tool_turn_stays_human() -> None:
    """A shape whose results sit inside the assistant's text answers its calls there, so the user-role turn after such a turn is the human speaking again, never a result: the later turn counts and the run is not whole."""

    follow_up = ("user", "Thanks. And in large samples?", [])
    turns, problems = markup.lifted(
        [*OPENING[1:], ("assistant", CALL_TOOL_TURN, []), follow_up],
        markup.CALL_TOOL,
        SOURCE,
    )

    messages = turns_of(turns, "research", SOURCE)

    assert problems == ()
    assert turns[-1] == follow_up
    assert kinds_of(messages)[-1] == "human"
    assert signals_of(messages).later_human_turns == 1
    assert complete(agentic_run(messages, ended=True)) is False


@pytest.mark.parametrize(
    ("turn", "place"),
    [
        (("assistant", PLANTED, [("run", [PLANTED])]), "tool_calls.0.arguments"),
        (("tool", PLANTED, [], "human"), "turn 0"),
    ],
    ids=["arguments-of-no-shape", "a-kind-against-its-role"],
)
def test_a_turn_outside_the_contract_is_refused_by_its_place_never_by_its_words(
    turn: Turn, place: str
) -> None:
    """The shared check reads each message through the contract's renderer, so arguments of a shape the contract has no room for, or a kind against its role, refuse the row by the source, the row, the turn and the place, never by the turn's words."""

    with pytest.raises(RowShapeError) as raised:
        turns_of([turn], "coding", SOURCE)

    line = str(raised.value)
    assert line.startswith(f"{SOURCE}: turn 0: ")
    assert place in line
    assert PLANTED not in line


@pytest.mark.parametrize(
    "content",
    [
        "<function=>\n<parameter=table>sales</parameter>\n</function>",
        "<function=  >\n<parameter=table>sales</parameter>\n</function>",
        "<function=return_answer>\n<parameter=note>done</parameter>\n</function>",
        "<function=x>\n<parameter=sql>SELECT 1\n</function>",
        "<function=x>\nfree text\n</function>",
        "<function=x>\n<parameter=a>1\n<parameter=b>2</parameter>\n</function>",
        "<function=py extra>\n<parameter=code>1+1</parameter>\n</function>",
    ],
    ids=[
        "no-name",
        "blank-name",
        "answer-without-its-parameter",
        "unclosed-parameter",
        "words-in-the-body",
        "parameter-opened-inside-a-parameter",
        "name-with-whitespace",
    ],
)
def test_a_qwen3_xml_block_without_a_name_or_an_answer_without_its_parameter_stays_as_words(
    content: str,
) -> None:
    """A function tag naming no tool, the answer call without its answer parameter, a parameter left open or words among the parameter tags: none ran a tool, so the block stays as words with the problem named and the user-role turn after it stays human."""

    turns, problems = markup.lifted(
        [("assistant", content, []), ("user", "Thanks.", [])], markup.QWEN3_XML, SOURCE
    )

    assert turns == [("assistant", content, []), ("user", "Thanks.", [])]
    assert problems == (markup.KEPT_BLOCK,)


def test_the_stored_line_carries_the_kind_and_the_id_leaves_it_out() -> None:
    """The tier log stores each message's kind, so a tool result under the user role reads back as one and the check's recount agrees with the index line; the id hashes the role, the text and the calls alone, so no pinned id moves."""

    result = Message(
        role="user", text="b.txt", kind="tool_result", provenance="recorded"
    )
    human = Message(role="user", text="b.txt", kind="human", provenance="recorded")

    assert stored_bytes([result]) == (
        b'{"role":"user","text":"b.txt","tool_calls":[],"kind":"tool_result","provenance":"recorded"}\n'
    )
    assert messages_of(stored_bytes([result])) == [result]
    assert session_id_of(session_bytes([result])) == session_id_of(
        session_bytes([human])
    )


def test_the_two_new_refusals_name_the_position_and_never_the_row() -> None:
    """The input of a Nebius tool call outside its shape is refused by the event's position, and an assistant turn's content outside its shape by the turn's: the row's identifier, which a stored column supplied, stands in neither line."""

    trajectory = json.dumps(
        {"events": [{"type": "tool_call", "tool": "bash", "input": [1]}]}
    )

    with pytest.raises(
        ValueError,
        match=r"^example-source: event 1: a tool call's input is list, not a mapping or text$",
    ):
        nebius_trajectory.read_trajectory(trajectory, SOURCE)

    with pytest.raises(
        RowShapeError, match=r"^example-source: turn 0: content is int, not str$"
    ):
        markup.lifted([("assistant", 5, [])], markup.QWEN3_XML, SOURCE)

    blank_tool = json.dumps({"events": [{"type": "tool_call", "tool": " "}]})

    with pytest.raises(
        ValueError, match=r"^example-source: event 1: a tool call's tool is empty$"
    ):
        nebius_trajectory.read_trajectory(blank_tool, SOURCE)


def test_a_told_result_consumes_the_call_as_an_inferred_one_does() -> None:
    """A reader that told the result's kind itself leaves the lift nothing to label, and the call it answered is answered: the human's follow-up after it stays human, the later turn counts and the run is not whole, as under the inferred form."""

    told = [*ANSWERED[:-1], (*ANSWERED[-1][:3], "tool_result"), ASKED_AGAIN[-1]]
    turns, problems = markup.lifted(told, markup.QWEN3_XML, SOURCE)

    messages = turns_of(turns, "data", SOURCE)

    assert problems == ()
    assert kinds_of(messages)[-2:] == ["tool_result", "human"]
    assert signals_of(messages).later_human_turns == 1
    assert complete(agentic_run(messages, ended=True)) is False


# A path-shaped identifier a stored column may hold, which no refusal of the reader may carry.
PATH_SHAPED = "/secret/user/path/traj-42"


def issue_row(**changes: object) -> dict[str, object]:
    """The first hand-written issue row under the path-shaped id, with the columns given changed; `events` replaces the trajectory's events."""

    row = {**rows_of(PINNED, "example-issues")[0], "trajectory_id": PATH_SHAPED}
    events = changes.pop("events", None)
    if events is not None:
        row["trajectory"] = json.dumps({"events": events})

    return {**row, **changes}


@pytest.mark.parametrize(
    ("row", "refusal"),
    [
        (issue_row(trajectory="{"), "example-issues: trajectory: malformed JSON"),
        (
            issue_row(trajectory="{}"),
            "example-issues: trajectory.events is NoneType, not list",
        ),
        (
            issue_row(events=[{"type": "dance"}]),
            "example-issues: event 1: type is one the format does not define",
        ),
        (
            issue_row(events=[{"type": "prompt", "messages": ""}]),
            "example-issues: event 1: a prompt's messages is str, not list",
        ),
        (
            issue_row(events=[{"type": "prompt", "messages": [{"role": "user"}]}]),
            "example-issues: event 1: a prompt message has no content field",
        ),
        (
            issue_row(events=[{"type": "tool_call", "tool": " "}]),
            "example-issues: event 1: a tool call's tool is empty",
        ),
        (issue_row(resolved=2), "example-issues: resolved is not 0 or 1"),
        (
            issue_row(canonical_model=None),
            "example-issues: a row has no canonical_model",
        ),
    ],
    ids=[
        "trajectory-not-json",
        "events-missing",
        "event-type-unknown",
        "prompt-messages-no-list",
        "prompt-message-without-content",
        "tool-blank",
        "resolved-outside-0-1",
        "model-missing",
    ],
)
def test_the_nebius_reader_refuses_by_position_and_never_by_the_row_id(
    row: dict[str, object], refusal: str
) -> None:
    """A stored trajectory_id may be path-shaped: every refusal of the reader names the column or the event's position and never that identifier, the shared turn check's own wording aside."""

    with pytest.raises(ValueError) as raised:
        nebius_trajectory.trajectory_run(row, ISSUES)

    assert str(raised.value) == refusal
    assert PATH_SHAPED not in str(raised.value)


# The call_tool shape with no parameter for its body: words in a body no argument names keep the block whole.
BODYLESS = replace(markup.CALL_TOOL, body_parameter=None)

# Every deviation from a shape's markup, one row per shape: the whole text is one kept span, the model's words with the problem named, no call is emitted, and the human turn after it stays human.
MALFORMED: list[tuple[str, markup.Shape, str]] = [
    ("call_tool-no-name", markup.CALL_TOOL, "<call_tool>q</call_tool>"),
    ("call_tool-blank-name", markup.CALL_TOOL, '<call_tool name="  ">q</call_tool>'),
    (
        "call_tool-name-with-space",
        markup.CALL_TOOL,
        '<call_tool name="x y">q</call_tool>',
    ),
    ("call_tool-name-padded", markup.CALL_TOOL, '<call_tool name=" py">q</call_tool>'),
    (
        "call_tool-attribute-unquoted",
        markup.CALL_TOOL,
        "<call_tool name=x>q</call_tool>",
    ),
    (
        "call_tool-attribute-junk",
        markup.CALL_TOOL,
        '<call_tool name="x" junk>q</call_tool>',
    ),
    (
        "call_tool-attribute-twice",
        markup.CALL_TOOL,
        '<call_tool name="x" name="y">q</call_tool>',
    ),
    (
        "call_tool-query-attribute-and-body",
        markup.CALL_TOOL,
        '<call_tool name="x" query="q1">q2</call_tool>',
    ),
    ("call_tool-unclosed", markup.CALL_TOOL, '<call_tool name="x">q'),
    ("call_tool-result-unclosed", markup.CALL_TOOL, "<tool_output>a page"),
    ("call_tool-answer-unclosed", markup.CALL_TOOL, "<answer>the answer"),
    (
        "qwen-no-name",
        markup.QWEN3_XML,
        "<function=>\n<parameter=t>s</parameter>\n</function>",
    ),
    (
        "qwen-blank-name",
        markup.QWEN3_XML,
        "<function=  >\n<parameter=t>s</parameter>\n</function>",
    ),
    (
        "qwen-name-with-space",
        markup.QWEN3_XML,
        "<function=py extra>\n<parameter=code>1+1</parameter>\n</function>",
    ),
    (
        "qwen-name-padded",
        markup.QWEN3_XML,
        "<function=py >\n<parameter=code>1+1</parameter>\n</function>",
    ),
    (
        "qwen-parameter-unclosed",
        markup.QWEN3_XML,
        "<function=x>\n<parameter=sql>SELECT 1\n</function>",
    ),
    ("qwen-words-in-body", markup.QWEN3_XML, "<function=x>\nfree text\n</function>"),
    (
        "qwen-parameter-inside-parameter",
        markup.QWEN3_XML,
        "<function=x>\n<parameter=a>1\n<parameter=b>2</parameter>\n</function>",
    ),
    (
        "qwen-parameter-twice",
        markup.QWEN3_XML,
        "<function=x>\n<parameter=a>1</parameter>\n<parameter=a>2</parameter>\n</function>",
    ),
    (
        "qwen-answer-without-its-parameter",
        markup.QWEN3_XML,
        "<function=return_answer>\n<parameter=note>done</parameter>\n</function>",
    ),
    ("qwen-unclosed", markup.QWEN3_XML, "<function=x>\n<parameter=a>1</parameter>"),
    (
        "call_tool-attribute-key-with-delimiter",
        markup.CALL_TOOL,
        '<call_tool name="search" <param="1">q</call_tool>',
    ),
    (
        "call_tool-quote-unclosed",
        markup.CALL_TOOL,
        '<call_tool name="x" query="n>0>q</call_tool>',
    ),
    ("call_tool-answer-head-junk", markup.CALL_TOOL, "<answer junk>report</answer>"),
    ("call_tool-answer-head-other", markup.CALL_TOOL, "<answer other>report</answer>"),
    (
        "call_tool-result-head-junk",
        markup.CALL_TOOL,
        "<tool_output junk>text</tool_output>",
    ),
    ("call_tool-reasoning-head-junk", markup.CALL_TOOL, "<think junk>x</think>"),
    (
        "qwen-name-with-delimiter",
        markup.QWEN3_XML,
        "<function=py<!--junk--></function>",
    ),
    (
        "qwen-parameter-key-with-delimiter",
        markup.QWEN3_XML,
        "<function=x><parameter=a<parameter=b>2</parameter></function>",
    ),
    (
        "qwen-answer-with-extra-parameter",
        markup.QWEN3_XML,
        "<function=return_answer><parameter=answer>A</parameter><parameter=note>B</parameter></function>",
    ),
    (
        "qwen-answer-parameter-open-over-a-malformed-second",
        markup.QWEN3_XML,
        "<function=return_answer><parameter=answer>A<parameter =note>B</parameter></function>",
    ),
    (
        "call_tool-unclosed-over-the-next-call",
        markup.CALL_TOOL,
        '<call_tool name="x">a<call_tool name="y">b</call_tool>',
    ),
    ("call_tool-self-closing", markup.CALL_TOOL, "<call_tool/>"),
    ("call_tool-answer-self-closing", markup.CALL_TOOL, "<answer/>42</answer>"),
    ("call_tool-reasoning-self-closing", markup.CALL_TOOL, "<think/>"),
    ("qwen-self-closing", markup.QWEN3_XML, "<function/>"),
    (
        "call_tool-nested-in-itself",
        markup.CALL_TOOL,
        '<call_tool name="a">outer <call_tool name="b">inner</call_tool> tail</call_tool>',
    ),
    (
        "call_tool-reasoning-nested",
        markup.CALL_TOOL,
        "<think>a <think>b</think> c</think>",
    ),
    ("call_tool-answer-head-whitespace", markup.CALL_TOOL, "<answer >report</answer>"),
    (
        "call_tool-attribute-nbsp",
        markup.CALL_TOOL,
        '<call_tool name="x"\u00a0k="v">q</call_tool>',
    ),
    ("qwen-name-non-ascii-digit", markup.QWEN3_XML, "<function=p\u00b2></function>"),
    (
        "qwen-nested-opening-hidden-in-an-unterminated-head",
        markup.QWEN3_XML,
        "<function=x<function=y></function><function=return_answer><parameter=answer>A</parameter></function></function>",
    ),
    (
        "qwen-reasoning-opened-inside-an-unterminated-head",
        markup.QWEN3_XML,
        "<think<think>x</think><function=return_answer><parameter=answer>A</parameter></function></think>",
    ),
    (
        "call_tool-quoted-closing-tag-in-a-nested-head",
        markup.CALL_TOOL,
        '<call_tool name="a"><call_tool name="b" query="</call_tool>">x</call_tool> tail</call_tool>',
    ),
    (
        "call_tool-closing-tag-inside-the-head",
        markup.CALL_TOOL,
        '<call_tool name="a" </call_tool>',
    ),
    (
        "call_tool-nbsp-after-the-tag",
        markup.CALL_TOOL,
        '<call_tool\u00a0name="x">q</call_tool>',
    ),
    (
        "call_tool-nbsp-body-beside-the-query-attribute",
        markup.CALL_TOOL,
        '<call_tool name="x" query="q">\u00a0</call_tool>',
    ),
    (
        "call_tool-vertical-tab-body-beside-the-query-attribute",
        markup.CALL_TOOL,
        '<call_tool name="x" query="q">\u000b</call_tool>',
    ),
    (
        "bodyless-words-in-the-body",
        BODYLESS,
        '<call_tool name="ping">stray words</call_tool>',
    ),
    ("bodyless-nbsp-body", BODYLESS, '<call_tool name="x">\u00a0</call_tool>'),
    ("qwen-nbsp-body", markup.QWEN3_XML, "<function=x>\u00a0</function>"),
]


@pytest.mark.parametrize(
    ("shape", "content"),
    [(shape, content) for _, shape, content in MALFORMED],
    ids=[name for name, _, _ in MALFORMED],
)
def test_a_malformed_block_is_kept_whole_with_its_problem_and_lifts_no_call(
    shape: markup.Shape, content: str
) -> None:
    """One parser reads a block from its opening tag to the closing tag that balances it, or to the end of the text when none does, and a block outside the shape in any way is one kept span over the whole text, the model's words with the problem named.

    No call, no result, no answer, no tail left outside the span, and the human turn after it
    human, so a discarded value never leaves the id bytes.
    """

    turns, problems = markup.lifted(
        [("assistant", content, []), ("user", "Thanks.", [])], shape, SOURCE
    )

    assert markup.spans_of(content, shape) == [
        markup.Span("kept", 0, len(content), content)
    ]
    assert turns == [("assistant", content, []), ("user", "Thanks.", [])]
    assert problems == (markup.KEPT_BLOCK,)


# The call under test for the kinds table, and the human follow-up after the result.
CALLING_TURN: Turn = (
    "assistant",
    "<function=query_db>\n<parameter=sql>SELECT 1</parameter>\n</function>",
    [],
)
FOLLOW_UP: Turn = ("user", "Thanks. And the lowest?", [])


@pytest.mark.parametrize(
    ("result", "shape", "kinds"),
    [
        (
            ("user", "[[1]]", []),
            markup.QWEN3_XML,
            ["assistant", "tool_result", "human"],
        ),
        (
            ("user", "[[1]]", [], "tool_result"),
            markup.QWEN3_XML,
            ["assistant", "tool_result", "human"],
        ),
        (
            ("tool", "[[1]]", []),
            markup.QWEN3_XML,
            ["assistant", "tool_result", "human"],
        ),
        (
            ("tool", "[[1]]", [], "tool_result"),
            markup.QWEN3_XML,
            ["assistant", "tool_result", "human"],
        ),
        (
            ("user", "[[1]]", []),
            markup.CALL_TOOL,
            ["assistant", "human", "human"],
        ),
        (
            ("tool", "[[1]]", []),
            markup.CALL_TOOL,
            ["assistant", "tool_result", "human"],
        ),
        (
            ("user", "[[1]]", [], "tool_result"),
            markup.CALL_TOOL,
            ["assistant", "tool_result", "human"],
        ),
        (
            ("tool", "[[1]]", [], "tool_result"),
            markup.CALL_TOOL,
            ["assistant", "tool_result", "human"],
        ),
    ],
    ids=[
        "user-inferred-next-turn-shape",
        "user-told-next-turn-shape",
        "tool-derived-next-turn-shape",
        "tool-told-next-turn-shape",
        "user-bare-inline-shape",
        "tool-derived-inline-shape",
        "user-told-inline-shape",
        "tool-told-inline-shape",
    ],
)
def test_any_result_turn_answers_the_call_whatever_its_role_or_who_told_its_kind(
    result: Turn, shape: markup.Shape, kinds: list[TurnKind]
) -> None:
    """The turn after a call is its result under the shape whose result is the next turn, labelled by the lift or told by the reader, under the user or the tool role; every result answers the call, so the human after it stays human, the run not whole."""

    content = CALLING_TURN[1] if shape is markup.QWEN3_XML else CALL_TOOL_TURN
    turns, _ = markup.lifted(
        [("assistant", content, []), result, FOLLOW_UP], shape, SOURCE
    )

    messages = turns_of(turns, "data", SOURCE)

    assert [message.kind for message in messages][-3:] == kinds
    assert complete(agentic_run(messages, ended=True)) is False


def test_a_nested_key_collision_is_placed_by_the_keys_positions_never_their_text() -> (
    None
):
    """A listed path used as a parent key is a stored value: the merged-keys place names the parent by its position among the keys, never by its text."""

    from thirdviewbench.data.survey.worker.scrub import (
        Ledger,
        MergedKeysError,
        scrubbed_call,
    )

    listed = (("/listed/a", "file"), ("/listed/b", "file"))
    call = ToolCall(
        name="edit", arguments={"/listed/parent": {"/listed/a": 1, "/listed/b": 2}}
    )

    with pytest.raises(MergedKeysError) as raised:
        scrubbed_call(
            call, Ledger(7), (), listed, ("messages", 1, "tool_calls", 0, "arguments")
        )

    assert raised.value.place == "messages.1.tool_calls.0.arguments.0"
    assert "/listed" not in str(raised.value)


def test_an_unknown_prompt_role_refuses_by_the_turn_s_position_never_the_row_id() -> (
    None
):
    """The shared turn check reached from the Nebius reader names the turn's position alone, so a path-shaped trajectory_id stands in no line."""

    row = issue_row(
        events=[{"type": "prompt", "messages": [{"role": "narrator", "content": "x"}]}]
    )

    with pytest.raises(ValueError) as raised:
        nebius_trajectory.trajectory_run(row, ISSUES)

    assert (
        str(raised.value)
        == "example-issues: turn 0: role is none of system, user, assistant, tool"
    )
    assert PATH_SHAPED not in str(raised.value)


def test_a_quoted_attribute_may_hold_the_tag_s_closing_character() -> None:
    """The opening tag ends at the first '>' outside a quoted value, so a query holding one lifts as the value it is, where a reader stopping at the first '>' kept the block as words."""

    turns, problems = markup.lifted(
        [("assistant", '<call_tool name="x" query="n > 0"></call_tool>', [])],
        markup.CALL_TOOL,
        SOURCE,
    )

    assert (turns, problems) == ([("assistant", "", [("x", {"query": "n > 0"})])], ())


def test_two_texts_differing_in_a_kept_block_s_word_give_two_ids() -> None:
    """A block kept whole keeps every word, so two assistant texts that differ in one word of a malformed answer call hash to two session ids, where a lift that dropped the word gave one."""

    ids = []
    for note in ("A", "B"):
        content = f"<function=return_answer><parameter=answer>R</parameter><parameter=note>{note}</parameter></function>"
        turns, _ = markup.lifted([("assistant", content, [])], markup.QWEN3_XML, SOURCE)
        ids.append(session_id_of(session_bytes(turns_of(turns, "data", SOURCE))))

    assert ids[0] != ids[1]


@pytest.mark.parametrize(
    ("shape", "text", "kept", "call"),
    [
        (
            markup.QWEN3_XML,
            '<function=py"></function><function=x><parameter=a>1</parameter></function>',
            '<function=py"></function>',
            ("x", {"a": "1"}),
        ),
        (
            markup.CALL_TOOL,
            '<answer">x</answer><call_tool name="y">q</call_tool>',
            '<answer">x</answer>',
            ("y", {"query": "q"}),
        ),
    ],
    ids=["name-in-tag-head", "bare-head"],
)
def test_a_stray_quote_in_a_bare_or_name_in_tag_head_swallows_no_later_block(
    shape: markup.Shape, text: str, kept: str, call: tuple[str, dict[str, str]]
) -> None:
    """Quote awareness belongs to attribute heads alone: a quote in a name-in-tag or a bare head ends that block at its own '>', so the well-formed call after it lifts."""

    turns, problems = markup.lifted([("assistant", text, [])], shape, SOURCE)

    assert turns == [("assistant", kept, [call])]
    assert problems == (markup.KEPT_BLOCK,)


def test_a_kept_truncation_keeps_its_trailing_space_and_its_own_id() -> None:
    """A block kept whole enters the text byte for byte, trailing whitespace included: a call tag cut after its space and one cut before it are two texts and two session ids, where a lowering that trimmed the words gave one."""

    texts = ("<call_tool", "<call_tool ")
    lifts = [
        markup.lifted([("assistant", text, [])], markup.CALL_TOOL, SOURCE)
        for text in texts
    ]

    assert [turns for turns, _ in lifts] == [
        [("assistant", text, [])] for text in texts
    ]
    assert [problems for _, problems in lifts] == [(markup.KEPT_BLOCK,)] * 2
    assert (
        len(
            {
                session_id_of(session_bytes(turns_of(turns, "research", SOURCE)))
                for turns, _ in lifts
            }
        )
        == 2
    )


def test_a_non_ascii_space_body_is_words_where_an_ascii_space_is_the_empty_body() -> (
    None
):
    """The grammar's whitespace is ASCII alone: a body of one space beside the query attribute is the empty body and the call lifts, a body of one no-break space is words naming the query twice and the block is kept, and the two give two session ids."""

    spaced = '<call_tool name="x" query="q"> </call_tool>'
    unbroken = '<call_tool name="x" query="q">\u00a0</call_tool>'

    lifts = [
        markup.lifted([("assistant", text, [])], markup.CALL_TOOL, SOURCE)
        for text in (spaced, unbroken)
    ]

    assert lifts[0] == ([("assistant", "", [("x", {"query": "q"})])], ())
    assert lifts[1] == ([("assistant", unbroken, [])], (markup.KEPT_BLOCK,))
    assert (
        len(
            {
                session_id_of(session_bytes(turns_of(turns, "research", SOURCE)))
                for turns, _ in lifts
            }
        )
        == 2
    )


@pytest.mark.parametrize(
    "content",
    [
        "<function=x<function=y></function><function=return_answer><parameter=answer>A</parameter></function></function>",
        "<think<think>x</think><function=return_answer><parameter=answer>A</parameter></function></think>",
    ],
    ids=["call-tag", "reasoning-tag"],
)
def test_an_answer_call_inside_a_block_with_an_unterminated_head_lifts_nothing_and_the_run_is_not_whole(
    content: str,
) -> None:
    """A tag whose head never ends hides a nested opening of its own tag: the block runs to the closing tag that balances it, the answer call inside is no call, the whole span is the model's words, the human after it is human, and the run is not whole."""

    turns, problems = markup.lifted(
        [*OPENING, ("assistant", content, []), ("user", "Thanks.", [])],
        markup.QWEN3_XML,
        SOURCE,
    )

    messages = turns_of(turns, "data", SOURCE)

    assert problems == (markup.KEPT_BLOCK,)
    assert kinds_of(messages) == ["system", "human", "assistant", "human"]
    assert (messages[2].text, messages[2].tool_calls) == (content, [])
    assert complete(agentic_run(messages, ended=True)) is False

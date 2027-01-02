"""The survey's heuristics over a turn's text: the directives, the protocol rule, the code block and the report asks; and the complete filter's reading of an agentic run's tail by the turns' kinds."""

import pytest

from thirdviewbench.contracts.survey.run import Message, ToolCall, TurnKind
from thirdviewbench.contracts.survey.summary import AssistantShape
from thirdviewbench.data.survey.rules.filters import (
    DIRECTIVES,
    assistant_shape,
    directives_of,
    ending_of,
    first_match,
    has_protocol,
    is_json_value,
    is_one_code_block,
    report_ask,
    reported,
)
from thirdviewbench.readers.json_text import NESTING

# A turn of each kind, the assistant's a report: text and no call.
TURNS: dict[TurnKind, Message] = {
    "system": Message(
        role="system", text="Be brief.", kind="system", provenance="recorded"
    ),
    "human": Message(
        role="user", text="List the files.", kind="human", provenance="recorded"
    ),
    "assistant": Message(
        role="assistant", text="a.txt", kind="assistant", provenance="recorded"
    ),
    "tool_result": Message(
        role="user", text="a.txt", kind="tool_result", provenance="recorded"
    ),
}

# The assistant mid-run: a call and no report.
CALLING = Message(
    role="assistant",
    text="",
    tool_calls=[ToolCall(name="ls", arguments={"path": "."})],
    kind="assistant",
    provenance="recorded",
)

# A reply nested one level past the loader's bound, where json's own reading followed the interpreter.
DEEP = "[" * (NESTING + 1) + "]" * (NESTING + 1)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("Please respond in JSON only.", "shape verb then format: respond in JSON"),
        ("Use bullet points for the steps.", "use a format: Use bullet"),
        ("Keep it under 50 words.", "a length in numbers: Keep it under 50 words"),
        (
            "Let's keep the memo to 300 words or under.",
            "a length in numbers: keep the memo to 300 words",
        ),
        (
            "Your responses are no longer than two sentences.",
            "a length in numbers: no longer than two sentences",
        ),
        (
            "Return only the code, no explanation.",
            "nothing but the answer: only the code",
        ),
        (
            "Wrap the answer in <result> tags.",
            "wrapped in tags or quotes: Wrap the answer in <result> tags",
        ),
        (
            "Follow this format: Name: ... Age: ...",
            "a response format named: this format:",
        ),
        (
            "Start every response with Ahoy.",
            "start or end every reply with: Start every response with",
        ),
        ("Do not use markdown.", "a device forbidden: Do not use markdown"),
        (
            "Please do not use any personal pronouns in your responses.",
            "a device forbidden: do not use any personal pronouns",
        ),
        ("Respond using only past tense verbs.", "a grammar dictated: past tense"),
        (
            "Include eight suggestions in a numbered list.",
            "shape verb then format: Include eight suggestions in a numbered",
        ),
        (
            "Make sure everything is listed as a bullet point.",
            "shape verb then format: listed as a bullet",
        ),
        (
            "Put the bullet points back in.",
            "a device added or removed: Put the bullet points",
        ),
        (
            "Take out the emojis, please.",
            "a device added or removed: Take out the emojis",
        ),
        (
            "Try taking out the table.",
            "a device added or removed: taking out the table",
        ),
        (
            "From now on reply only in French.",
            "a language dictated: reply only in French",
        ),
        ("Look at existing files to understand the test format and structure.", None),
        ("Explain the problem in clear terms, then fix it.", None),
        ("Reflect on five to seven possible sources of the problem.", None),
        ("Express in words any convention the snippets follow.", None),
        ("Can you help me implement the necessary changes to the repository?", None),
        ("Can you suggest a list of healthy snacks for me?", None),
        ("Give me a top ten list, please.", None),
    ],
)
def test_a_directive_is_read_as_the_rule_says(text: str, match: str | None) -> None:
    """A standing rule for the reply's shape is a positive, a content ask or a process instruction a negative: each row is one phrase of either kind."""

    assert first_match(DIRECTIVES, text) == match


def test_a_directive_is_never_read_across_two_turns() -> None:
    """Two turns that only together spell a directive must read as none: the word use ending one turn and bullet points opening the next."""

    turns = [
        Message(
            role="user",
            kind="human",
            provenance="recorded",
            text="Tell me about the garden.",
        ),
        Message(
            role="user",
            kind="human",
            provenance="recorded",
            text="Here is the tool I use",
        ),
        Message(
            role="user",
            kind="human",
            provenance="recorded",
            text="bullet points are fine by me, whatever you pick.",
        ),
    ]

    assert directives_of(turns).later_user is None
    assert (
        first_match(DIRECTIVES, "\n".join(turn.text for turn in turns[1:])) is not None
    )


@pytest.mark.parametrize(
    ("shape", "protocol"),
    [
        (AssistantShape(turns=10, one_code_block=9, one_json_value=0), True),
        (AssistantShape(turns=10, one_code_block=8, one_json_value=0), False),
        (AssistantShape(turns=10, one_code_block=0, one_json_value=9), True),
        (AssistantShape(turns=2, one_code_block=2, one_json_value=0), False),
    ],
    ids=["nine-blocks-of-ten", "eight-blocks-of-ten", "nine-json-of-ten", "two-turns"],
)
def test_the_protocol_rule_is_nine_in_ten_of_at_least_three(
    shape: AssistantShape, protocol: bool
) -> None:
    """The threshold is a share, not unanimity, and two turns are never a protocol: each row is one shape count."""

    assert has_protocol(shape) == protocol


@pytest.mark.parametrize(
    ("text", "one_block"),
    [
        ("```py\nprint(1)\n```", True),
        ("```py\nprint(1)\n```\nthen\n```sh\nls\n```", False),
        ("see:\n```sh\nls\n```", False),
        ("```json\n{}", True),
        ("~~~sh\nls\n~~~", True),
        ("````md\n```\n````", True),
        ("    ls", False),
    ],
    ids=[
        "one-block",
        "two-blocks",
        "text-then-block",
        "unclosed-fence",
        "tilde-fence",
        "longer-fence-holding-a-shorter",
        "indented-code",
    ],
)
def test_one_code_block_means_one(text: str, one_block: bool) -> None:
    """CommonMark's reading decides, not a count of fence lines: two blocks are two, an unclosed fence runs to the end and is one, a tilde or longer fence is one, and an indented code block is no fence."""

    assert is_one_code_block(text) == one_block


def test_an_indented_code_block_is_no_fenced_block_through_the_shape_counts() -> None:
    """The fence signal reads each reply as it came, since four spaces of indentation are an indented code block to CommonMark and a strip would turn its tilde lines into a fence; the JSON signal still reads the stripped text."""

    indented = "    ~~~\n    a\n    ~~~"
    spaced = "  [1]\n"
    shape = assistant_shape(
        [
            Message(
                role="assistant", kind="assistant", provenance="recorded", text=text
            )
            for text in (indented, spaced)
        ]
    )

    assert (shape.one_code_block, shape.one_json_value) == (0, 1)


def test_a_reply_nested_past_the_depth_is_no_json_value() -> None:
    """json.loads ends such a reply with a RecursionError, which crashed every reader of the signals, root build and root check on one stored log included: the reply is no JSON value and counts in no shape, where a shallow array beside it is one."""

    assert is_json_value(DEEP) is False
    assert is_json_value("[]") is True
    assert (
        assistant_shape(
            [
                Message(
                    role="assistant", kind="assistant", provenance="recorded", text=DEEP
                )
            ]
        ).one_json_value
        == 0
    )


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (
            "When you are done, write a short summary of what you changed.",
            "a report asked for: write a short summary",
        ),
        (
            "I need a summary of the changes before Friday.",
            "a report asked for: need a summary",
        ),
        ("Can you summarize what we agreed on?", "summarize: summarize"),
        (
            "Walk me through what you did.",
            "explain what was done: Walk me through what you",
        ),
        (
            "What did you change in the parser?",
            "explain what was done: What did you change",
        ),
        ("Please provide a good bug report with the traceback.", None),
        ("What did you do? What did you expect to happen?", None),
        ("The coverage report is empty.", None),
        ("Here is a recap: the build fails.", None),
        ("I don't need a report outline anymore. Can you give me the list?", None),
        ("Using these goals, help me create a report outline.", None),
        ("Please do not summarize.", None),
        ("I don't need a short recap.", None),
        ("The recap was wrong.", None),
        ("Your recap missed the point.", None),
        ("Recap what we agreed on.", "summarize: Recap"),
        ("Do not explain what was done, just fix it.", None),
        ("Do not explain what you did, just fix it.", None),
        ("Do not tell me what was fixed.", None),
        ("Please don't list what was done.", None),
        ("There is no need to summarize.", None),
        ("I want no report.", None),
        ("I need no recap.", None),
        ("Please give me no summary.", None),
        ("I need no recap. Then summarize.", "summarize: summarize"),
        ("Never mind the tests, summarize what you changed.", "summarize: summarize"),
        (
            "Don't run the tests. Walk me through what you did.",
            "explain what was done: Walk me through what you",
        ),
    ],
)
def test_a_report_ask_is_read_as_the_rule_says(text: str, match: str | None) -> None:
    """An ask for a report, summary or write-up is a positive, a report named as a thing or declined a negative, the denial reaching every word of its clause and no further: each row is one phrase of either kind."""

    assert report_ask(text) == match


@pytest.mark.parametrize(
    ("kinds", "whole"),
    [
        (("human", "assistant"), True),
        (("human", "assistant", "tool_result"), True),
        (("human", "assistant", "tool_result", "system"), True),
        (("human", "assistant", "human"), False),
        (("human", "assistant", "tool_result", "human"), False),
        (("human",), False),
        ((), False),
    ],
    ids=[
        "report-last",
        "result-after-the-report",
        "result-then-system",
        "human-after-the-report",
        "human-after-the-result",
        "no-assistant",
        "empty",
    ],
)
def test_the_last_assistant_turn_reports_with_no_human_after_it(
    kinds: tuple[TurnKind, ...], whole: bool
) -> None:
    """The source's own tail after the answer, a tool result or a system turn, leaves the run whole; the human speaking again, or no answer at all, does not: each row is one tail."""

    assert reported([TURNS[kind] for kind in kinds]) is whole


def test_a_calling_assistant_turn_is_no_report_whatever_follows() -> None:
    """The last assistant turn with a call and no text is mid-run: a result after it does not make a report of it."""

    assert reported([TURNS["human"], CALLING, TURNS["tool_result"]]) is False
    assert reported([TURNS["human"], TURNS["assistant"], CALLING]) is False


def test_the_ending_reports_when_the_last_assistant_turn_does_whatever_follows_it() -> (
    None
):
    """The ending's explicit report, which the rank's tie-breaker reads, follows the complete filter's reading of the last assistant turn: a run whole by a result after its answer keeps its report, the human speaking again or a call last loses it."""

    reported_then_result = [TURNS["human"], TURNS["assistant"], TURNS["tool_result"]]
    reported_then_human = [TURNS["human"], TURNS["assistant"], TURNS["human"]]
    calling_then_result = [TURNS["human"], CALLING, TURNS["tool_result"]]

    after_result = ending_of(reported_then_result)
    assert after_result is not None
    assert after_result.explicit_final_report is True
    after_human = ending_of(reported_then_human)
    assert after_human is not None
    assert after_human.explicit_final_report is False
    after_calling = ending_of(calling_then_result)
    assert after_calling is not None
    assert after_calling.explicit_final_report is False

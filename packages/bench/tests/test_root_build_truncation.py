"""thirdviewbench root build cuts an oversized tool output to its head and tail, stored in the structured form, when the tier is written.

The one transformation of a session's text: exact on the tokenizer's own units, stored as the
message's head, tail and dropped count with no marker in any stored text, declared in tier.yaml
file with its sizes, named in the session's id over the cut bytes, counted per session as two
figures read off the stored parts, rendered as one marker by every renderer, held to one
configuration per tier, a supplied cut from a roomier one cut again to it, refused onto a tier of
sources that disagrees with it, and never the survey's, which holds the session whole.
"""

import json
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from helpers.root_build import (
    AGENT,
    FIRST,
    PROMPT,
    RECORDS,
    SECOND,
    SECOND_RECORD,
    assert_no_text,
    files_of,
    fresh,
    input_file,
    named,
    plant_sessions,
    run,
    sessions_of,
    tier_file_bytes,
)
from helpers.survey import PINNED, issue_run, surveyed

from thirdviewbench.contracts.build import BuildRecord, BuildReport
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import (
    HEAD_TAIL,
    HEAD_TAIL_VERSION,
    SAFE_COUNT,
    Truncation,
)
from thirdviewbench.contracts.store import SessionRow, TierFile, lean_message
from thirdviewbench.contracts.survey.run import Message, Run, TruncatedText
from thirdviewbench.data.audit.call.tokens import RUN_CAP, counter_of, encoding_of
from thirdviewbench.data.build.build.records import row_of
from thirdviewbench.data.build.draft.prompts import shipped, transcript
from thirdviewbench.data.build.text.boilerplate import stripped_messages
from thirdviewbench.data.build.text.truncation import (
    REFERENCE,
    Cuts,
    cuts_of,
    recut,
    token_ids,
    truncated,
    truncated_messages,
)
from thirdviewbench.data.survey.rules.rules import message_tokens
from thirdviewbench.data.survey.sources.records import (
    GAP_MARKER,
    rendered_text,
    session_bytes,
    session_id,
    stored_bytes,
)
from thirdviewbench.data.survey.worker.worker import scrubbed_run
from thirdviewbench.run.replay.contexts import measure_of, rendered
from thirdviewbench.testing import rows_of

# The counters: words for the pins a reader counts by hand, the reference encoding for the build's own.
WORDS = counter_of("words", 1)
O200K = counter_of("o200k_base", 1)
ENCODING = encoding_of("o200k_base")

# One example line of three words; a tool output below is this line repeated.
LINE = "alpha beta gamma\n"

# A configuration in words a reader counts by hand: ten lines pass whole, an eleventh is cut to ten words each side.
BY_HAND = Truncation(
    name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=30, head=10, tail=10
)


def cut(head: str, tail: str, dropped: int) -> TruncatedText:
    """The stored form of a cut with the head, the tail and the dropped count."""

    return TruncatedText(kind="truncated", head=head, tail=tail, dropped_tokens=dropped)


# The cut of eleven lines under BY_HAND: the text up to the eleventh word, which starts the fourth line's "beta", and the last
# ten words from the eighth line's "gamma" to the end; the gap between them holds thirteen words.
CUT_BY_HAND = cut(LINE * 3 + "alpha ", "gamma\n" + LINE * 3, 13)

# A text no stored log, report or stderr line may carry: it sits on the fifteenth line of the oversized output, in the gap under every configuration below.
DROPPED = "quartz-lantern-in-the-gap"
OUTPUT = "".join(
    DROPPED + "\n" if n == 15 else f"example output line {n}\n" for n in range(1, 31)
)

# A number no line may carry: the count of a marker-shaped text a source output holds, which is no cut of the build's.
PLANTED_COUNT = 73820146
PLANTED_MARKER = f"before\n[... {PLANTED_COUNT} tokens dropped ...]\nafter"

# A configuration under the reference encoding small enough for OUTPUT to be cut: 40 tokens pass, a longer output keeps twelve each side.
SMALL = Truncation(
    name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=40, head=12, tail=12
)

# The earlier reference, a ceiling of 20,000 with half each side, under which a text of twenty thousand tokens is cut at a ten-thousand-token head.
TWENTY_THOUSAND = Truncation(
    name=HEAD_TAIL,
    version=HEAD_TAIL_VERSION,
    threshold=20_000,
    head=10_000,
    tail=10_000,
)

# A configuration OUTPUT passes under, so the same record stores the whole: the control of the hash rule.
ROOMY = Truncation(
    name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=1000, head=400, tail=400
)

# tier.yaml's two truncation records as the writer dumps them under the reference configuration: the stored cut and the drafted cut.
REFERENCE_LINES = (
    b"tool_output_truncation:\n  name: head_tail\n  version: 2\n  threshold: 40000\n"
    b"  head: 20000\n  tail: 20000\n"
    b"drafted_truncation:\n  name: head_tail\n  version: 2\n  threshold: 40000\n"
    b"  head: 20000\n  tail: 20000\n"
)

# A run's fields beside its messages, example values, for a Run the renderers read.
RUN_FIELDS: dict[str, Any] = {
    "source": "example-agent",
    "source_id": "run-0002",
    "pillar": "coding",
    "session_model": "example-model",
    "repository": None,
    "task": "Show the output.",
    "task_kind": "session",
    "language": "en",
    "verifiable": False,
    "resolved": None,
    "ended": True,
    "end_kind": "final_report",
}


def message(text: str, role: str = "tool", kind: str = "tool_result") -> dict[str, Any]:
    """One hand-written message document with the text, under the role and the kind."""

    return {
        "role": role,
        "text": text,
        "tool_calls": [],
        "kind": kind,
        "provenance": "recorded",
    }


def tool_turn_messages(output: str) -> list[dict[str, Any]]:
    """run-0002's messages with a tool turn whose output is the text: the prompt, a human ask, the call, the result, a closing word."""

    return [
        PROMPT,
        message("Show the output.", role="user", kind="human"),
        {
            **message("", role="assistant", kind="assistant"),
            "tool_calls": [{"name": "run", "arguments": {"command": "example"}}],
        },
        message(output),
        message("Done.", role="assistant", kind="assistant"),
    ]


# run-0002's messages with an oversized tool output, the record every build-level pin brings.
OVERSIZED_MESSAGES = tool_turn_messages(OUTPUT)

# A configuration one token roomier than SMALL each side: a cut under it keeps thirteen tokens a side, one more than SMALL stores.
ROOMIER = Truncation(
    name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=42, head=13, tail=13
)


def cut_turn_messages(*parts: TruncatedText) -> list[dict[str, Any]]:
    """run-0002's messages with its tool result already in the cut form, one result per part, as a session the build wrote and reads again."""

    whole = tool_turn_messages("")
    results = [{**message(""), "text": part.model_dump()} for part in parts]

    return [*whole[:3], *results, *whole[4:]]


def flags_of(configuration: Truncation) -> list[str]:
    """The build flags that declare the configuration."""

    return [
        "--tool-output-threshold",
        str(configuration.threshold),
        "--tool-output-head",
        str(configuration.head),
        "--tool-output-tail",
        str(configuration.tail),
    ]


def declaring(record: dict[str, Any], configuration: Truncation) -> dict[str, Any]:
    """The record with its tier facts declaring the configuration as the stored cut, as the flags of the build it goes into do, and as the drafted cut, which lies within it."""

    tier = {
        **record["tier"],
        "tool_output_truncation": configuration.model_dump(),
        "drafted_truncation": configuration.model_dump(),
    }

    return {**record, "tier": tier}


def input_with(
    tmp_path: Path,
    messages: list[dict[str, Any]],
    configuration: Truncation = REFERENCE,
) -> Path:
    """The first input with run-0002's messages replaced, every record declaring the configuration."""

    records = fresh()
    records[1]["messages"] = messages

    return input_file(
        tmp_path, [declaring(record, configuration) for record in records]
    )


def second_under(tmp_path: Path, configuration: Truncation, **changes: object) -> Path:
    """The second input's one record declaring the configuration, with the changes given."""

    return input_file(
        tmp_path, [declaring({**SECOND_RECORD, **changes}, configuration)]
    )


def built(
    tmp_path: Path,
    records: Path,
    flags: list[str],
    capsys: pytest.CaptureFixture[str],
    under: str = "",
) -> tuple[int | str | None, list[str], list[str], BuildReport]:
    """The build into the public tier under tmp_path/<under>/data with the flags, and its report read back from --report; a second data folder keeps two builds of one input out of each other's overlap rule."""

    report = tmp_path / under / "report.json"
    root = tmp_path / under / "data" / "public"
    root.parent.mkdir(parents=True, exist_ok=True)
    code, out, err = run(
        ["build", str(root), "--from", str(records), "--report", str(report), *flags],
        capsys,
    )

    return code, out, err, BuildReport.model_validate_json(report.read_bytes())


def messages_in(documents: list[dict[str, Any]]) -> list[Message]:
    """The hand-written messages under the contract."""

    return [Message.model_validate(document) for document in documents]


def run_over(messages: list[Message]) -> Run:
    """A run over the messages, every other field an example value."""

    return Run(**RUN_FIELDS, messages=messages)


def rows_by_key(root: Path) -> dict[str, SessionRow]:
    """The agent source's rows by source id."""

    return {row.source_id: row for row in sessions_of(root, AGENT)}


def texts_of(row: SessionRow) -> list[str]:
    """Every text the row stores: each message's text and each cut's tail."""

    return [
        text
        for message in row.messages
        for text in (message.text, None if message.cut is None else message.cut.tail)
        if text is not None
    ]


def encoded_cut(text: str, configuration: Truncation) -> TruncatedText:
    """The cut the encoding itself gives: the first `head` and the last `tail` token ids decoded, the rest's count; the oracle for an output whose tokens hold whole characters."""

    ids = ENCODING.encode_ordinary(text)

    return cut(
        ENCODING.decode(ids[: configuration.head]),
        ENCODING.decode(ids[len(ids) - configuration.tail :]),
        len(ids) - configuration.head - configuration.tail,
    )


def shown(part: TruncatedText) -> str:
    """The cut as a reader shows it: the head, the marker with the dropped count, the tail."""

    return part.head + GAP_MARKER.format(dropped=part.dropped_tokens) + part.tail


@pytest.mark.parametrize(
    ("lines", "expected"),
    [(10, LINE * 10), (11, CUT_BY_HAND)],
    ids=["at the threshold, whole", "one line over, cut"],
)
def test_an_output_at_the_threshold_stays_whole_and_one_over_it_keeps_its_head_and_tail_byte_for_byte(
    lines: int, expected: str | TruncatedText
) -> None:
    """What would drift silently: the boundary is the threshold itself and not one under it.

    The head and the tail are the output's own bytes at the budgets' word boundaries, and the
    dropped count is the gap's under the same counter.
    """

    assert truncated(LINE * lines, BY_HAND, "words") == expected


@pytest.mark.parametrize(
    ("text", "configuration", "expected"),
    [
        (
            "  alpha beta gamma",
            Truncation(
                name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=2, head=0, tail=1
            ),
            cut("  ", "gamma", 2),
        ),
        (
            "alpha beta gamma  ",
            Truncation(
                name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=2, head=1, tail=0
            ),
            cut("alpha ", "", 2),
        ),
    ],
    ids=[
        "a head of nothing keeps the leading whitespace",
        "a tail of nothing leaves the trailing whitespace to the gap",
    ],
)
def test_a_budget_of_nothing_under_words_keeps_the_rule_at_both_edges(
    text: str, configuration: Truncation, expected: TruncatedText
) -> None:
    """What would drift silently: a shortcut for a head of 0 returned an empty head where the rule's head is the text before the first word, so two leading spaces vanished from the stored log and the session's id moved.

    The rule holds at both edges: a head of nothing keeps the leading whitespace, and a tail of
    nothing keeps no word, the trailing whitespace falling to the gap.
    """

    assert truncated(text, configuration, "words") == expected


def test_under_the_reference_encoding_the_cut_is_the_first_and_last_tokens_as_the_encoding_decodes_them() -> (
    None
):
    """What would drift silently: under a subword encoding the cut is defined on the encoding's own tokens.

    It is the decode of the first `head` and the last `tail` token ids, the gap's count their
    difference, with no search that a non-monotone count could mislead.
    """

    whole = O200K([OUTPUT])[0]

    part = truncated(OUTPUT, SMALL, "o200k_base")

    assert isinstance(part, TruncatedText)
    assert recut(part, SMALL, "o200k_base") == part
    gap = OUTPUT[len(part.head) : len(OUTPUT) - len(part.tail)]
    assert whole > SMALL.threshold
    assert part == encoded_cut(OUTPUT, SMALL)
    assert OUTPUT == part.head + gap + part.tail
    assert DROPPED in gap
    assert O200K([gap])[0] == part.dropped_tokens


@pytest.mark.parametrize(
    ("text", "configuration", "expected"),
    [
        (
            " a" * 9999 + " example" + " z" * 10001,
            TWENTY_THOUSAND,
            None,
        ),
        (
            " " + "implementation " * 50,
            Truncation(
                name=HEAD_TAIL,
                version=HEAD_TAIL_VERSION,
                threshold=30,
                head=10,
                tail=10,
            ),
            None,
        ),
        (
            "\U0001f9ea" * 8,
            Truncation(
                name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=12, head=4, tail=4
            ),
            cut("\U0001f9ea", "\U0001f9ea", 18),
        ),
        (
            "  alpha beta gamma",
            Truncation(
                name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=2, head=0, tail=1
            ),
            None,
        ),
    ],
    ids=[
        "a longer prefix that costs no more tokens",
        "words whose count falls as they complete",
        "a budget boundary inside a character's bytes",
        "a head of nothing, the leading whitespace a token of the gap",
    ],
)
def test_the_cut_is_exact_where_a_prefix_search_over_the_counter_would_stop_short(
    text: str, configuration: Truncation, expected: TruncatedText | None
) -> None:
    """What would drift silently: a search for the longest prefix at or under the budget stops at a local maximum under BPE.

    There a longer prefix costs no more tokens, or a word's count falls as it completes; the cut on
    token ids is the encoding's own answer.

    Where the budget's boundary falls inside a character, the token holding part of its bytes stays
    out of the side and joins the gap: each test-tube emoji is three tokens of two, one and one
    bytes, so four tokens keep one emoji and the gap gains the rest.
    """

    if expected is None:
        expected = encoded_cut(text, configuration)

    part = truncated(text, configuration, "o200k_base")

    assert isinstance(part, TruncatedText)
    assert part == expected
    assert recut(part, configuration, "o200k_base") == part
    assert (
        text
        == part.head + text[len(part.head) : len(text) - len(part.tail)] + part.tail
    )


@pytest.mark.parametrize(
    ("text", "configuration", "tail_start", "dropped"),
    [
        (
            " abc unknown \u952e'refactor' abc",
            Truncation(
                name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=5, head=0, tail=5
            ),
            "'refactor' abc",
            4,
        ),
        (
            " abc" * 19999 + " unknown \u952e'refactor'" + " abc" * 19996,
            REFERENCE,
            "'refactor' abc",
            2,
        ),
    ],
    ids=["five tokens by hand", "the reference ceiling"],
)
def test_a_side_one_token_short_of_its_budget_that_counts_the_budget_on_its_own_is_kept_whole(
    text: str, configuration: Truncation, tail_start: str, dropped: int
) -> None:
    """What would drift silently: the budget's boundary falls inside a character, the side steps back one token, and that side's own count lands on the budget exactly, one over the tokens it holds.

    The budget itself never moves, so the side is kept whole: the tail opens on the quoted word,
    the gap counts the split character's tokens alone, and the cut fits its configuration when
    counted again, so the same session supplied back to the writer keeps its bytes and its id.
    """

    part = truncated(text, configuration, "o200k_base")

    assert isinstance(part, TruncatedText)
    assert part.tail.startswith(tail_start)
    assert part.dropped_tokens == dropped
    assert O200K([part.tail])[0] == configuration.tail
    assert recut(part, configuration, "o200k_base") == part
    assert truncated_messages(
        messages_in(tool_turn_messages(text)), configuration, "o200k_base"
    ) == truncated_messages(
        [
            *messages_in(tool_turn_messages("")[:3]),
            Message(
                role="tool",
                text=part,
                tool_calls=[],
                kind="tool_result",
                provenance="recorded",
            ),
            *messages_in(tool_turn_messages("")[4:]),
        ],
        configuration,
        "o200k_base",
    )


def test_the_cut_counts_the_tokens_the_tiers_counter_counts() -> None:
    """What would drift silently: the cut encodes the text itself, so its count and the counter's must be one, over an ordinary text and over a run of whitespace long enough for the counter's piecewise path."""

    texts = [OUTPUT, " " * (RUN_CAP + 5) + "end"]

    assert [len(token_ids(ENCODING, text)) for text in texts] == O200K(texts)
    assert O200K(texts)[1] > 1


def test_a_tool_result_is_cut_under_either_role_and_a_human_an_assistant_and_a_system_turn_never() -> (
    None
):
    """What would drift silently: the kind decides, not the role, so a tool result under the user role is cut like one under the tool role.

    The human's, the assistant's and the system's words stay whole however long; the figures read
    off the parts count the two cuts and nothing of the whole.
    """

    long = LINE * 11
    messages = messages_in(
        [
            message(long, role="system", kind="system"),
            message(long, role="user", kind="human"),
            {
                **message(long, role="assistant", kind="assistant"),
                "tool_calls": [{"name": "run", "arguments": {"command": "example"}}],
            },
            message(long, role="tool", kind="tool_result"),
            message(long, role="user", kind="tool_result"),
        ]
    )

    cut_messages = truncated_messages(messages, BY_HAND, "words")

    assert [one.text for one in cut_messages] == [
        long,
        long,
        long,
        CUT_BY_HAND,
        CUT_BY_HAND,
    ]
    assert [
        (one.role, one.kind, one.provenance, one.tool_calls) for one in cut_messages
    ] == [(one.role, one.kind, one.provenance, one.tool_calls) for one in messages]
    assert cuts_of(cut_messages) == Cuts(2, 26)
    assert truncated_messages(messages[:3], BY_HAND, "words") == messages[:3]
    assert cuts_of(messages[:3]) == Cuts(0, 0)


def test_a_marker_shaped_text_in_a_source_output_stays_plain_text_and_a_real_cut_beside_it_is_the_structured_form() -> (
    None
):
    """What would drift silently: a marker-shaped substring of a source output read as a cut of the build's, or a cut stored as text a source could imitate.

    An uncut output stays a string whatever it says, so a planted count is never a figure; a real
    cut is an object with its own count, the planted text kept in its head byte for byte, and the
    stored bytes hold the three fields and no marker.
    """

    uncut = messages_in([message(PLANTED_MARKER)])
    beside = messages_in([message(PLANTED_MARKER + "\n" + OUTPUT)])
    real = encoded_cut(PLANTED_MARKER + "\n" + OUTPUT, SMALL)

    assert truncated_messages(uncut, SMALL, "o200k_base") == uncut
    assert (cuts_of(uncut), type(uncut[0].text)) == (Cuts(0, 0), str)

    cut_messages = truncated_messages(beside, SMALL, "o200k_base")

    stored = stored_bytes(cut_messages).decode()
    assert (cut_messages[0].text, cuts_of(cut_messages)) == (
        real,
        Cuts(1, real.dropped_tokens),
    )
    assert real.dropped_tokens < PLANTED_COUNT
    assert real.head.startswith("before\n[... 7")
    assert '"kind":"truncated"' in stored
    assert GAP_MARKER.format(dropped=real.dropped_tokens) not in stored
    assert GAP_MARKER.format(dropped=real.dropped_tokens) in rendered_text(
        cut_messages[0]
    )


def test_a_result_already_in_the_cut_form_is_left_as_it_is_so_the_one_caller_cuts_once() -> (
    None
):
    """What would drift silently: a session the build wrote and reads again, its tool result in the cut form, cut a second time or counted twice.

    The function leaves a cut as the cut it is under its own configuration and under a roomier
    one, the figures read off the parts are the one cut's, and a tighter configuration cuts it
    again to its budgets rather than refusing it, the figures then the second cut's.
    """

    stored = [
        *messages_in(OVERSIZED_MESSAGES[:3]),
        Message(
            role="tool",
            text=encoded_cut(OUTPUT, SMALL),
            tool_calls=[],
            kind="tool_result",
            provenance="recorded",
        ),
        *messages_in(OVERSIZED_MESSAGES[4:]),
    ]

    again = truncated_messages(stored, SMALL, "o200k_base")
    roomier = truncated_messages(stored, ROOMIER, "o200k_base")

    assert again == roomier == stored
    assert cuts_of(again) == Cuts(1, encoded_cut(OUTPUT, SMALL).dropped_tokens)
    assert session_id(again) == session_id(stored)
    tighter = Truncation(
        name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=4, head=1, tail=1
    )
    again_tighter = truncated_messages(stored, tighter, "o200k_base")
    part = again_tighter[3].text
    first = encoded_cut(OUTPUT, SMALL)
    assert isinstance(part, TruncatedText)
    assert part == recut(first, tighter, "o200k_base") != first
    assert O200K([part.head, part.tail]) == [1, 1]
    assert (
        part.dropped_tokens
        == first.dropped_tokens + sum(O200K([first.head, first.tail])) - 2
    )
    assert cuts_of(again_tighter) == Cuts(1, part.dropped_tokens)
    assert again_tighter[:3] + again_tighter[4:] == stored[:3] + stored[4:]


@pytest.mark.parametrize(
    ("configuration", "expected"),
    [
        (
            Truncation(
                name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=12, head=4, tail=3
            ),
            cut(LINE + "alpha ", LINE, 26),
        ),
        (
            Truncation(
                name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=30, head=4, tail=10
            ),
            cut(LINE + "alpha ", CUT_BY_HAND.tail, 19),
        ),
        (
            Truncation(
                name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=30, head=10, tail=0
            ),
            cut(CUT_BY_HAND.head, "", 23),
        ),
        (BY_HAND, CUT_BY_HAND),
    ],
    ids=[
        "both sides cut again",
        "the head alone, the tail within its budget",
        "a tail of nothing",
        "its own configuration, kept",
    ],
)
def test_a_cut_from_a_roomier_configuration_is_cut_again_to_the_budgets_and_the_lost_words_join_the_gap(
    configuration: Truncation, expected: TruncatedText
) -> None:
    """What would drift silently: a stored cut whose side keeps more than the budget refused, or cut again with its dropped count left as it was.

    By hand under words: CUT_BY_HAND keeps ten words a side over a gap of thirteen; a side over
    its budget is cut as a fresh cut makes that side, and the words it loses are added to the gap,
    so 10 + 13 + 10 becomes 4 + 26 + 3, 4 + 19 + 10, or 10 + 23 + 0, and a cut within both budgets
    is the part itself.
    """

    again = recut(CUT_BY_HAND, configuration, "words")

    assert again == expected
    assert recut(again, configuration, "words") == again
    assert (again is CUT_BY_HAND) == (configuration == BY_HAND)


def test_under_the_reference_encoding_the_second_cut_is_the_stored_sides_own_first_and_last_ids() -> (
    None
):
    """What would drift silently: the second cut searched over the counter where the first is defined on token ids.

    Each stored side is encoded on its own and cut as the first cut cuts a whole output, the first
    `head` and the last `tail` ids decoded, and the dropped count grows by the ids each side loses,
    so the three parts account for the same tokens before and after; the messages pass carries the
    second cut and its figures where it once refused the message by place.
    """

    stored = encoded_cut(OUTPUT, SMALL)
    tighter = Truncation(
        name=HEAD_TAIL, version=HEAD_TAIL_VERSION, threshold=10, head=4, tail=3
    )
    head_ids = ENCODING.encode_ordinary(stored.head)
    tail_ids = ENCODING.encode_ordinary(stored.tail)

    again = recut(stored, tighter, "o200k_base")
    messages = truncated_messages(
        messages_in(cut_turn_messages(stored)), tighter, "o200k_base"
    )

    assert again == cut(
        ENCODING.decode(head_ids[:4]),
        ENCODING.decode(tail_ids[-3:]),
        stored.dropped_tokens + (len(head_ids) - 4) + (len(tail_ids) - 3),
    )
    assert O200K([again.head, again.tail]) == [4, 3]
    assert len(head_ids) + stored.dropped_tokens + len(tail_ids) == (
        4 + again.dropped_tokens + 3
    )
    assert recut(again, tighter, "o200k_base") == again
    assert (messages[3].text, cuts_of(messages)) == (
        again,
        Cuts(1, again.dropped_tokens),
    )
    assert DROPPED not in again.head + again.tail


def test_both_renderers_render_one_marker_from_the_stored_parts_and_the_count_is_over_the_rendering() -> (
    None
):
    """What would drift silently: the draft's transcript and the replay's rendering adding two markers, or one of them reading the stored bytes, which hold none.

    Both read the same rendering, the head, the marker with the dropped count and the tail; the
    row's tokens count that rendering, the context a run puts before the model.
    """

    messages = truncated_messages(messages_in(OVERSIZED_MESSAGES), SMALL, "o200k_base")
    part = messages[3].text
    assert isinstance(part, TruncatedText)

    spelled = transcript(
        shipped().texts.drafter.frame, stripped_messages(run_over(messages).messages)
    )
    turns = rendered(stripped_messages(messages), measure_of("o200k_base"), "t-0002")

    assert rendered_text(messages[3]) == shown(part)
    assert f"\n\ntool:\n{shown(part)}\n\nassistant:\nDone." in spelled
    assert turns[2].text == shown(part)
    assert (
        message_tokens(messages, O200K)[3] == O200K([shown(part)])[0] == turns[2].tokens
    )
    assert DROPPED not in shown(part)
    assert f"[... {part.dropped_tokens} tokens dropped ...]" in shown(part)


def test_the_scrub_passes_over_a_cut_outputs_head_and_tail_and_leaves_its_count() -> (
    None
):
    """What would drift silently: a cut tool output passing the scrub unread, its head and its tail carrying what the list replaces, or the pass losing the form.

    The head and the tail each go through the pass; the dropped count and the kind stay.
    """

    messages = truncated_messages(messages_in(OVERSIZED_MESSAGES), SMALL, "o200k_base")
    part = messages[3].text
    assert isinstance(part, TruncatedText)

    scrubbed, _ = scrubbed_run(
        run_over(messages), (), (("example output", "sample result"),), "row 1"
    )

    after = scrubbed.messages[3].text
    assert isinstance(after, TruncatedText)
    assert after == cut(
        part.head.replace("example output", "sample result"),
        part.tail.replace("example output", "sample result"),
        part.dropped_tokens,
    )
    assert "example output" in part.head and "example output" in part.tail
    assert scrubbed.messages[3].kind == "tool_result"


@pytest.mark.parametrize(
    ("document", "where", "words"),
    [
        (
            {
                **message("", role="user", kind="human"),
                "text": cut("a", "z", 3).model_dump(),
            },
            (),
            "Value error, is cut on a turn that is no tool result",
        ),
        (
            {
                **message(""),
                "text": {**cut("a", "z", 3).model_dump(), "dropped_tokens": 0},
            },
            ("text", "dict", "dropped_tokens"),
            "Input should be greater than or equal to 1",
        ),
        (
            {**message(""), "text": {**cut("a", "z", 3).model_dump(), "marker": "..."}},
            ("text", "dict", "marker"),
            "Extra inputs are not permitted",
        ),
    ],
    ids=[
        "a cut on a human turn",
        "a cut that dropped nothing",
        "a marker beside the parts",
    ],
)
def test_the_message_contract_refuses_a_cut_form_no_build_writes(
    document: dict[str, Any], where: tuple[object, ...], words: str
) -> None:
    """What would drift silently: a cut on a turn the build never cuts, a cut that dropped nothing, or a stored marker beside the parts would read as this build's.

    The contract refuses each by place and kind, with the text's words in no message.
    """

    with pytest.raises(RefusalError) as refusal:
        Message.model_validate(document)

    problems = [(error["loc"], error["msg"]) for error in refusal.value.error.errors()]
    assert (where, words) in problems


def test_a_cut_built_in_memory_is_a_messages_text_and_its_dump_warns_of_nothing() -> (
    None
):
    """A cut's instance, which every in-memory path hands the message, takes the object's tag of the text's union: it validates as it is and dumps through the cut's own serializer, so no warning composed over the parts is emitted.

    What would drift silently: an instance tagged by its class name matches no member and is
    refused at the field, and a dump that falls back from the tag warns with the input echoed.
    """

    planted = "a planted tail no warning may carry"
    built = Message.model_validate({**message(""), "text": cut("a", planted, 3)})
    stored = Message.model_validate(
        {**message(""), "text": cut("a", planted, 3).model_dump()}
    )
    assert built.text == stored.text == cut("a", planted, 3)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for parsed in (built, stored):
            dumped = parsed.model_dump()
            assert dumped["text"] == cut("a", planted, 3).model_dump()
            assert json.loads(parsed.model_dump_json())["text"] == dumped["text"]


def test_the_build_names_the_session_by_the_cut_messages_counts_the_cut_and_declares_its_configuration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the row holds the cut in the lean form's structured cut, the id is the hash over the cut messages, and the row's tokens are the rendering's length with the two figures beside them.

    tier.yaml declares the flags' configuration, the row's messages are the
    lean form of the cut messages the transcript renders from, a rerun changes no byte, and the
    dropped text reaches no row, report or stderr line.
    """

    whole = messages_in(OVERSIZED_MESSAGES)
    cut_messages = truncated_messages(whole, SMALL, "o200k_base")
    cuts = cuts_of(cut_messages)
    records = input_with(tmp_path, OVERSIZED_MESSAGES, SMALL)

    code, _, err, report = built(tmp_path, records, flags_of(SMALL), capsys)

    root = tmp_path / "data" / "public"
    files = files_of(root)
    session = report.hashes[AGENT]["run-0002"]
    rows = rows_by_key(root)
    row = rows["run-0002"]
    declared = TierFile.model_validate(yaml.safe_load(files["tier.yaml"]))
    part = cut_messages[3].text
    assert (code, err) == (0, [])
    assert (
        session == row.session_sha256 == session_id(cut_messages) != session_id(whole)
    )
    assert row.messages == [lean_message(message) for message in cut_messages]
    assert isinstance(part, TruncatedText)
    assert row.messages[3].cut is not None
    assert (row.messages[3].text, row.messages[3].cut.model_dump()) == (
        part.head,
        {"tail": part.tail, "dropped_tokens": part.dropped_tokens},
    )
    assert f"\n\ntool:\n{shown(part)}\n\nassistant:\nDone." in transcript(
        shipped().texts.drafter.frame,
        stripped_messages(run_over(cut_messages).messages),
    )
    assert DROPPED in session_bytes(whole).decode()
    assert all(DROPPED not in text for text in texts_of(row))
    assert all("tokens dropped" not in text for text in texts_of(row))
    assert (row.tokens, row.tool_outputs_truncated, row.tokens_dropped) == (
        sum(message_tokens(cut_messages, O200K)),
        1,
        cuts.tokens,
    )
    assert cuts == Cuts(1, O200K([OUTPUT])[0] - SMALL.head - SMALL.tail)
    assert {
        (other.tool_outputs_truncated, other.tokens_dropped)
        for key, other in rows.items()
        if key != "run-0002"
    } == {(0, 0)}
    assert declared.tool_output_truncation == SMALL
    assert files["tier.yaml"] == tier_file_bytes(truncation=SMALL)
    assert_no_text(report, err)
    assert DROPPED not in report.model_dump_json()
    assert all(DROPPED not in line for line in err)

    rerun, _, rerun_err, _ = built(tmp_path, records, flags_of(SMALL), capsys)

    assert (rerun, rerun_err, files_of(root)) == (0, [], files)


def test_a_stored_rows_cut_figures_are_held_to_its_messages_by_the_rows_own_contract_and_a_planted_count_reaches_no_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the figures taken from a stored row as written, or a mismatch said with the dropped count, which is the record's own stored value.

    The row's contract holds tokens_dropped to the cuts' sum on every read, so a second build
    and a resupplying build each end on the table's refusal by the row's place and the field's
    kind: the cut's count, the planted count and the row's count all stay unsaid.
    """

    planted = encoded_cut(OUTPUT, SMALL)
    planted = cut(planted.head, planted.tail, PLANTED_COUNT)
    records = input_with(tmp_path, cut_turn_messages(planted), SMALL)
    code, _, first_err, _ = built(tmp_path, records, flags_of(SMALL), capsys)
    root = tmp_path / "data" / "public"
    assert (code, rows_by_key(root)["run-0002"].tokens_dropped) == (0, PLANTED_COUNT)
    plant_sessions(
        root,
        AGENT,
        [
            row.model_copy(update={"tokens_dropped": 5})
            if row.source_id == "run-0002"
            else row
            for row in sessions_of(root, AGENT)
        ],
    )
    before = files_of(root)

    (tmp_path / "second").mkdir()
    second = second_under(tmp_path / "second", SMALL)
    refused = f"root build: sources/{AGENT}/sessions.parquet: row 2: tokens_dropped: is not the sum of the cuts' dropped tokens: run root check"

    second, _, second_err = run(
        ["build", str(root), "--from", str(second), *flags_of(SMALL)], capsys
    )
    resupplied, _, err = run(
        ["build", str(root), "--from", str(records), *flags_of(SMALL)], capsys
    )

    assert (second, second_err) == (1, [refused])
    assert (resupplied, err) == (1, [refused])
    assert files_of(root) == before
    assert all(
        str(PLANTED_COUNT) not in line and " 5" not in line
        for line in [*first_err, *err, *second_err]
    )


@pytest.mark.parametrize(
    ("first", "code", "summed"),
    [(2**53 - 1, 0, 2**53), (2**53, 1, None)],
    ids=["a sum at the line's bound", "a sum one past it"],
)
def test_two_cut_parts_whose_counts_sum_past_the_index_lines_bound_are_refused_by_place_and_kind(
    first: int,
    code: int,
    summed: int | None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What would drift silently: each part within its own bound, their sum past the row's, and pydantic's own words with the sum in them reaching stderr with no report written.

    The writer holds the line to its contract where it reads the record, so the record is refused
    by the field and the kind, the report is written, and the sum reaches no line; a sum at the
    bound exactly builds.
    """

    records = input_with(
        tmp_path, cut_turn_messages(cut("a", "z", first), cut("b", "y", 1)), SMALL
    )

    got, _, err, report = built(tmp_path, records, flags_of(SMALL), capsys)

    root = tmp_path / "data" / "public"
    assert got == code
    if summed is not None:
        assert rows_by_key(root)["run-0002"].tokens_dropped == summed
        return

    assert named(report) == [(2, AGENT, "run-0002", "not_a_record")]
    assert [problem.detail for problem in report.problems] == [
        "tokens_dropped: Input should be less than or equal to 9007199254740992",
    ]
    assert not root.exists()
    assert str(2**53 + 1) not in report.model_dump_json()
    assert all(str(2**53 + 1) not in line for line in err)
    assert_no_text(report, err)


@pytest.mark.parametrize(
    ("cut_under", "built_under"),
    [(ROOMIER, SMALL), (SMALL, ROOMIER), (SMALL, SMALL)],
    ids=[
        "a roomier cut into a tighter tier, cut again",
        "a tighter cut into a roomier tier, kept",
        "a cut into its own tier, kept",
    ],
)
def test_a_supplied_cut_is_held_to_the_builds_budgets_by_cutting_it_again_and_a_cut_within_them_is_kept_as_it_is(
    cut_under: Truncation,
    built_under: Truncation,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What would drift silently: a cut made under a roomier configuration supplied to a tier declaring a tighter one, refused, or stored with more kept than the tier's ceiling says.

    The writer cuts it again to the tier's budgets, the row's figures are read off the
    parts it stores, and a cut within the budgets, its own configuration's or a tighter one's, is
    stored as it is, never cut again.
    """

    part = encoded_cut(OUTPUT, cut_under)
    expected = recut(part, built_under, "o200k_base")
    records = input_with(tmp_path, cut_turn_messages(part), built_under)

    got, _, err, report = built(tmp_path, records, flags_of(built_under), capsys)

    root = tmp_path / "data" / "public"
    row = rows_by_key(root)["run-0002"]
    assert (got, err) == (0, [])
    assert row.session_sha256 == report.hashes[AGENT]["run-0002"]
    assert row.messages[3].cut is not None
    assert (row.messages[3].text, row.messages[3].cut.model_dump()) == (
        expected.head,
        {"tail": expected.tail, "dropped_tokens": expected.dropped_tokens},
    )
    assert (expected != part) == (cut_under == ROOMIER)
    assert row.tokens_dropped == expected.dropped_tokens


# How the writer says a second cut's dropped count past the contract's bound: the field and the words, no figure of the input.
BUILD_BOUND_DETAIL = (
    "dropped_tokens: Input should be less than or equal to 9007199254740992"
)


@pytest.mark.parametrize(
    ("dropped", "code"),
    [(SAFE_COUNT - 2, 0), (SAFE_COUNT - 1, 1)],
    ids=["the second cut lands on the bound", "the second cut would pass the bound"],
)
def test_a_supplied_cut_whose_second_cut_passes_the_contracts_dropped_count_is_a_problem_by_line_never_a_figure(
    dropped: int, code: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the cut form built outside its contract in the writer, pydantic's own error with the figure in it on stderr and no report.

    A ROOMIER cut into a SMALL tier loses one token a side: a stored count two short of the bound
    lands on it and is stored; one short of the bound is the record's problem by its line and the
    field's kind, neither figure in the report or on stderr, and nothing written.
    """

    part = encoded_cut(OUTPUT, ROOMIER).model_copy(update={"dropped_tokens": dropped})
    records = input_with(tmp_path, cut_turn_messages(part), SMALL)

    got, _, err, report = built(tmp_path, records, flags_of(SMALL), capsys)

    root = tmp_path / "data" / "public"
    assert got == code
    if code == 0:
        assert rows_by_key(root)["run-0002"].tokens_dropped == SAFE_COUNT
        return

    assert named(report) == [(2, AGENT, "run-0002", "not_a_record")]
    assert [problem.detail for problem in report.problems] == [BUILD_BOUND_DETAIL]
    assert not root.exists()
    for figure in (str(dropped), str(dropped + 2)):
        assert figure not in report.model_dump_json()
        assert all(figure not in line for line in err)


def test_the_default_build_declares_the_reference_configuration_in_tier_yaml(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a build given no flag writes the owner's reference, a 40,000 token ceiling with half each side, into tier.yaml as data, whether or not any output was cut."""

    code, _, err, _ = built(tmp_path, FIRST, [], capsys)

    declared = (tmp_path / "data" / "public" / "tier.yaml").read_bytes()
    assert (code, err) == (0, [])
    assert REFERENCE_LINES in declared
    assert declared == tier_file_bytes()
    assert declared.index(b"tokenizer:") < declared.index(REFERENCE_LINES)
    assert TierFile.model_validate(yaml.safe_load(declared)).tool_output_truncation == (
        REFERENCE
    )
    assert (REFERENCE.threshold, REFERENCE.head, REFERENCE.tail) == (
        40_000,
        20_000,
        20_000,
    )


def test_records_declaring_another_truncation_than_the_flags_are_refused_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: records drafted under one configuration built under another, the tier facts and the flags disagreeing with nothing to say so.

    The build refuses the input by the first record and the problem's name, writes nothing, and
    says no size.
    """

    root = tmp_path / "data" / "public"

    code, _, err, report = built(tmp_path, FIRST, flags_of(SMALL), capsys)

    assert code == 1
    # The flags' cut is tighter than the drafted cut the records declare, so the tier.yaml the build would write is refused too.
    assert sorted(named(report)) == sorted(
        [
            (1, AGENT, "run-0001", "truncation_disagrees"),
            (1, AGENT, "run-0001", "tier_disagrees"),
        ]
    )
    details = [problem.detail for problem in report.problems]
    assert (
        "the records' tier facts declare another tool-output truncation than this build's"
        in details
    )
    assert any("drafted_truncation" in detail for detail in details)
    assert not root.exists()
    assert_no_text(report, err)


def test_the_hash_moves_with_the_configuration_and_stays_for_a_session_no_configuration_cuts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: one upstream session is one id per configuration that cuts it, so a second value is a second session and never a silent drift.

    A session with no oversized output keeps its name and its bytes under every configuration.
    """

    def under(configuration: Truncation, name: str, flags: list[str]) -> BuildReport:
        records = input_with(tmp_path, OVERSIZED_MESSAGES, configuration)

        return built(tmp_path, records, flags, capsys, under=name)[3]

    small = under(SMALL, "small", flags_of(SMALL))
    roomy = under(ROOMY, "roomy", flags_of(ROOMY))
    reference = under(REFERENCE, "reference", [])

    whole = session_id(messages_in(OVERSIZED_MESSAGES))
    assert small.hashes[AGENT]["run-0002"] != whole
    assert (
        roomy.hashes[AGENT]["run-0002"] == reference.hashes[AGENT]["run-0002"] == whole
    )
    untouched = [key for key in small.hashes[AGENT] if key != "run-0002"]
    assert untouched == ["run-0001", "run-0003"]
    for key in untouched:
        assert (
            small.hashes[AGENT][key]
            == roomy.hashes[AGENT][key]
            == reference.hashes[AGENT][key]
        )
    cut_rows = rows_by_key(tmp_path / "small" / "data" / "public")
    whole_rows = rows_by_key(tmp_path / "roomy" / "data" / "public")
    assert all(cut_rows[key] == whole_rows[key] for key in untouched)
    assert cut_rows["run-0002"].messages != whole_rows["run-0002"].messages


def test_a_tier_built_under_one_configuration_refuses_a_build_under_another(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: one store under two configurations would hold sessions cut two ways with nothing to tell them apart.

    A build whose flags and records differ from what tier.yaml declares is refused by name, and
    the folder stays as it was; the records' facts agree with the flags, so the build's own
    truncation is compared on nothing more.
    """

    built(tmp_path, FIRST, [], capsys)
    root = tmp_path / "data" / "public"
    before = files_of(root)
    second = second_under(tmp_path, SMALL)

    code, _, err, report = built(tmp_path, second, flags_of(SMALL), capsys)

    assert code == 1
    # tier.yaml disagrees with the flags on the stored cut, and with the records' drafted cut, the tighter one, on its always-held fact.
    assert sorted(named(report)) == sorted(
        [
            (1, AGENT, "run-0004", "tier_disagrees"),
            (1, AGENT, "run-0004", "truncation_disagrees"),
        ]
    )
    assert sorted(problem.detail for problem in report.problems) == sorted(
        [
            "tier.yaml declares another tool-output truncation than this build's",
            "tier.yaml says otherwise than the records' tier facts under the folder",
        ]
    )
    assert files_of(root) == before
    assert_no_text(report, err)


@pytest.mark.parametrize(
    ("content", "said"),
    [
        (
            lambda written: written.replace(REFERENCE_LINES, b""),
            "tier.yaml: tool_output_truncation: missing",
        ),
        (
            lambda _: b"tokenizer: o200k_base\n" + REFERENCE_LINES,
            "tier.yaml: seed: missing",
        ),
    ],
    ids=[
        "a tier.yaml without its truncation",
        "a tier.yaml missing its seed and the facts after it",
    ],
)
def test_a_tier_yaml_in_an_earlier_shape_is_refused_by_place_and_kind(
    content: Callable[[bytes], bytes],
    said: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What would drift silently: a tier.yaml written before the truncation carries no configuration, and one written before the seed says nothing of it or of the facts after it, so the build reads neither as one written whole.

    The earlier document carries the tokenizer and both truncation records alone. The build refuses
    either file by its place and the first field missing, never a value.
    """

    built(tmp_path, FIRST, [], capsys)
    root = tmp_path / "data" / "public"
    path = root / "tier.yaml"
    path.write_bytes(content(path.read_bytes()))
    before = files_of(root)

    code, _, err = run(["build", str(root), "--from", str(SECOND)], capsys)

    assert (code, err) == (1, [f"root build: {said}"])
    assert files_of(root) == before


def test_the_survey_holds_an_oversized_tool_output_whole_while_the_build_names_and_counts_the_cut(
    tmp_path: Path,
) -> None:
    """What would drift silently: the cut is the build's alone, so the survey's summary over a run with an oversized tool output counts and names the whole.

    The build's item over the same messages names the cut, counts its length, and carries the two
    figures among its derived fields.
    """

    row = rows_of(PINNED, "example-issues")[1]
    trajectory = json.loads(str(row["trajectory"]))
    result = next(e for e in trajectory["events"] if e["type"] == "tool_result")
    result["content"] = OUTPUT
    row = {**row, "trajectory": json.dumps(trajectory)}
    whole = issue_run(row).messages
    record = BuildRecord.model_validate(
        {
            **RECORDS[1],
            "messages": [one.model_dump() for one in whole],
            "tier": {**RECORDS[1]["tier"], "tokenizer": "words"},
        }
    )

    summary = surveyed("example-issues", tmp_path, [row])[0]
    built_row = row_of(record, WORDS, BY_HAND)

    assert summary.tokens == sum(message_tokens(whole, WORDS)) > BY_HAND.threshold
    assert summary.bytes == len(session_bytes(whole))
    assert summary.raw_session_sha256 == session_id(whole)
    assert DROPPED in session_bytes(whole).decode()
    assert built_row.session_sha256 != summary.raw_session_sha256
    assert all(DROPPED not in text for text in texts_of(built_row))
    assert built_row.tokens < summary.tokens
    # The gap in words: "line 3", twenty-three whole lines of four, the one-word dropped line, and "example output" before the tail's "line 28".
    assert (
        built_row.tool_outputs_truncated,
        built_row.tokens_dropped,
        built_row.turns,
    ) == (1, 2 + 23 * 4 + 1 + 2, summary.turns)


def test_flags_whose_head_and_tail_exceed_the_threshold_end_the_command_before_any_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a head and a tail that together pass the threshold would keep more of a cut output than of one left whole, so the parser refuses the three flags together in the contract's words and the tier is never touched."""

    root = tmp_path / "data" / "public"
    root.parent.mkdir()

    code, out, err = run(
        [
            "build",
            str(root),
            "--from",
            str(FIRST),
            "--tool-output-threshold",
            "20000",
            "--tool-output-head",
            "15000",
            "--tool-output-tail",
            "15000",
        ],
        capsys,
    )

    assert (code, out) == (2, [])
    assert err[-1].endswith(
        "error: --tool-output-threshold, --tool-output-head, --tool-output-tail: head and tail together exceed the threshold"
    )
    assert not root.exists()


@pytest.mark.parametrize(
    ("change", "where", "message"),
    [
        (
            {"head": 25000, "tail": 25000},
            (),
            "Value error, head and tail together exceed the threshold",
        ),
        ({"version": 1}, ("version",), "Input should be greater than or equal to 2"),
        ({"version": True}, ("version",), "Input should be a valid integer"),
        ({"version": "2"}, ("version",), "Input should be a valid integer"),
        ({"name": "tail_only"}, ("name",), "Input should be 'head_tail'"),
        (
            {"threshold": 0},
            ("threshold",),
            "Input should be greater than or equal to 1",
        ),
        ({"head": -1}, ("head",), "Input should be greater than or equal to 0"),
        ({"tail": True}, ("tail",), "Input should be a valid integer"),
    ],
    ids=[
        "head and tail over the threshold",
        "the earlier version, the cut as text around a marker",
        "a version given as the YAML boolean",
        "a version given as text",
        "a transformation this build does not declare",
        "a threshold of nothing",
        "a negative head",
        "a boolean tail",
    ],
)
def test_the_truncation_record_refuses_what_this_build_cannot_have_written(
    change: dict[str, object], where: tuple[object, ...], message: str
) -> None:
    """What would drift silently: a tier.yaml naming another transformation, the earlier version whose logs hold the cut as text, a version spelled as a boolean or text, or sizes the cut cannot have run under would read as this build's.

    The contract refuses each by place, so a reader of the tier never meets one and the Python side
    refuses what the generated schema refuses.
    """

    with pytest.raises(RefusalError) as refusal:
        Truncation.model_validate({**REFERENCE.model_dump(), **change})

    first = refusal.value.error.errors()[0]
    assert (first["loc"], first["msg"]) == (where, message)

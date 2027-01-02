"""The partition parser's property over generated markup: a valid block per shape with one mutation at one grammar boundary carries its own expected outcome, and the parser meets it on every case.

The generator renders valid call blocks from trees under one seed, then applies one mutation
per grammar boundary, each with the outcome the grammar fixes for it. A mutation that keeps the
block valid by construction, a '>' dropped inside a quoted or a parameter value, expects the
exact call with that value changed; a mutation that opens no block, the whitespace after the
tag dropped or a truncation inside the tag, expects the text plain with no problem; every other
mutation expects the whole text as one kept span with KEPT_BLOCK, the assistant's text the input
byte for byte, no call, and the human's follow-up human. A truncation at every byte offset is a
case, and the cases of one mutation under a shape are the cells of one collected item. Every case
asserts the spans reconstruct the source and the lowered text equals the retained text; one test
shows distinct inputs give distinct session ids, and one forces a call span onto a kept case and
shows the property fail, the batched item naming the case. The paired form, a name block with an
arguments block after it, is pinned on hand-written texts: the lifted calls and words, the
arguments text carried as written, and every deviation kept.
"""

import random
import re
from dataclasses import dataclass, replace
from functools import partial

import pytest
from helpers.cells import checked_cells
from pydantic import JsonValue

from thirdviewbench.data.build.folder.hashes import session_id_of
from thirdviewbench.data.survey.sources.formats import markup
from thirdviewbench.data.survey.sources.records import (
    Call,
    Turn,
    session_bytes,
    turns_of,
)

# The generator's seed and how many valid trees it builds per shape; every case derives from those.
SEED = 20261229
TREES_PER_SHAPE = 50

# The characters a generated name or value is made of: names from the grammar's set, values from words with spaces; the '>' a value holds is planted, never picked.
NAME_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789_-.:"
VALUE_ALPHABET = "abc xyz 0123 -_"

# The characters the word before a planted '>' is made of, no space among them, so a body never opens with whitespace and then '>'.
LETTERS = "abcxyz0123-_"

# The characters a corrupted name takes in, each outside the grammar's set: a slash, a space, a tag opener, an accented letter, a superscript digit and a quote.
CORRUPTIONS = ("/", " ", "<", "\u00e9", "\u00b2", '"')

# The argument names the shapes read themselves, which a generated argument never takes.
RESERVED = frozenset({"name", "query", "answer"})

# The non-ASCII space the body takes in one mutation, outside the grammar's whitespace.
NBSP = "\u00a0"

# The human's turn after the assistant's, which no kept or plain case may relabel.
FOLLOW_UP: Turn = ("user", "Thanks. And the lowest?", [])

# The two shapes the generator covers, by the label their cases carry.
SHAPES = (("call_tool", markup.CALL_TOOL), ("qwen3_xml", markup.QWEN3_XML))

# The tail a mutation's name carries per case, a truncation's offset or a corruption's code point, which its item's name leaves off.
MUTATION_TAIL = re.compile(r"-\d+$")

# The shape whose call is two sibling blocks, the tool's name as one block's body and the arguments as one JSON text in the next; its result is the turn after the call.
PAIRED = markup.Shape(
    reasoning="thought",
    call="action",
    name_in_tag=False,
    parameter=None,
    body_parameter=None,
    result=None,
    answer="final_answer",
    answer_call=None,
    arguments="action_input",
)

# An assistant text under PAIRED: a reasoning block quoting a call, prose, two call pairs, a name block with no arguments block, the answer block and prose after it; the JSON texts hold a path and escaped quotes, carried as written.
PAIRED_TEXT = (
    "<thought>\nFind the page, a <action>search</action> first.\n</thought>\n"
    "Searching first.\n"
    "<action>search</action>\n"
    '<action_input>{"query": "example page", "path": "/example/planted-text"}'
    "</action_input>\n"
    "Then the page itself.\n"
    "<action>read_page</action>\n"
    '<action_input>\n{"url": "https://example.com/table", "note": "a \\"quoted\\" word"}\n'
    "</action_input>\n"
    "One more call with nothing to pass.\n"
    "<action>list_tools</action>\n"
    "<final_answer>\nThe first row names the north region.\n</final_answer>\n"
    "Done."
)

# The observation after the assistant's turn, under the user role as a scaffold's loop writes it back, which the lift tells as the result.
OBSERVATION: Turn = ("user", "Observation: 3 results.", [])

# Every deviation of a lone block from the paired form, each the whole text kept as the model's words: an arguments block that follows no name block, a head on the name block, a name that is no NAME, an empty name block and one left open.
PAIRED_KEPT: list[tuple[str, str]] = [
    ("arguments-block-alone", '<action_input>{"q": 1}</action_input>'),
    ("name-block-with-a-head", '<action tool="search">search</action>'),
    ("name-with-a-space", "<action>search tool</action>"),
    ("name-block-empty", "<action></action>"),
    ("name-block-unclosed", "<action>search"),
]

# A name block whose arguments block is not whole, by name, the text, and the words left after the call: the call stands with the name alone and the block after it is kept.
PAIRED_HALF: list[tuple[str, str, str]] = [
    (
        "arguments-unclosed",
        '<action>search</action>\n<action_input>{"q": 1}',
        '<action_input>{"q": 1}',
    ),
    (
        "arguments-nested",
        '<action>search</action>\n<action_input>{"q": "<action_input>"}</action_input>',
        '<action_input>{"q": "<action_input>"}</action_input>',
    ),
    (
        "words-between",
        "<action>search</action> now <action_input>{}</action_input>",
        "now <action_input>{}</action_input>",
    ),
    (
        "arguments-block-with-a-head",
        '<action>search</action>\n<action_input lang="json">{}</action_input>',
        '<action_input lang="json">{}</action_input>',
    ),
]


@dataclass(frozen=True)
class Tree:
    """One valid call before rendering: the tool's name, its arguments in order, and its body where the shape has one."""

    name: str
    arguments: tuple[tuple[str, str], ...]
    body: str


@dataclass(frozen=True)
class Outcome:
    """What the parser must make of one case: kept, the whole text one kept span with KEPT_BLOCK; plain, the whole text one plain span with no problem; call, the one call; answer, the folded answer's text."""

    kind: str
    call: Call | None = None
    answer: str = ""


KEPT = Outcome("kept")
PLAIN = Outcome("plain")


@dataclass(frozen=True)
class Case:
    """One generated input with the outcome the grammar fixes for it, under the item of its shape and mutation."""

    name: str
    mutation: str
    shape: markup.Shape
    text: str
    expected: Outcome


@dataclass(frozen=True)
class Rendering:
    """A valid tree as its shape writes it, with the offsets the mutations cut at.

    Attributes:
        text: the block as written.
        name_at: the tool name's first character.
        attribute_at: the first attribute's leading space, -1 without attributes.
        value_at: the first value's first character, -1 without arguments.
        head_end: the opening tag's '>'.
        body_start: the body's first character.
        parameter_close_at: the first parameter element's closing tag, -1 without one.
    """

    text: str
    name_at: int
    attribute_at: int
    value_at: int
    head_end: int
    body_start: int
    parameter_close_at: int


def word(generator: random.Random, alphabet: str, longest: int) -> str:
    """A word of one to `longest` characters of the alphabet."""

    return "".join(
        generator.choice(alphabet) for _ in range(generator.randint(1, longest))
    )


def planted(generator: random.Random) -> str:
    """A value with one '>' inside it, a word without spaces before it and a word after, so a mutation may drop that '>' and the opening tag's '>' dropped never finds this one behind whitespace alone."""

    return f"{word(generator, LETTERS, 6)}>{word(generator, VALUE_ALPHABET, 6)}"


def tree_of(generator: random.Random, shape: markup.Shape, number: int) -> Tree:
    """The valid tree of the number: every fifth under a shape with an answer call is that call; the tool name carries the number, so no two trees lift to one call; the first value and the body hold a planted '>'."""

    if shape.answer_call is not None and number % 5 == 0:
        return Tree(
            shape.answer_call[0],
            ((shape.answer_call[1], f"the answer > {number}"),),
            "",
        )

    keys: list[str] = []
    while len(keys) < generator.randint(0, 3):
        key = word(generator, NAME_ALPHABET, 6)
        if key not in keys and key not in RESERVED:
            keys.append(key)
    arguments = tuple(
        (key, planted(generator) if index == 0 else word(generator, VALUE_ALPHABET, 12))
        for index, key in enumerate(keys)
    )
    body = planted(generator) if shape.body_parameter is not None else ""

    return Tree(f"t{number}.{word(generator, NAME_ALPHABET, 6)}", arguments, body)


def rendered(tree: Tree, shape: markup.Shape) -> Rendering:
    """The tree as the shape writes it: '<function=NAME>' with one parameter element per line, or '<call_tool name="NAME" key="value">body</call_tool>'."""

    if shape.name_in_tag:
        opening = f"<{shape.call}={tree.name}>"
        elements = "".join(
            f"\n<{shape.parameter}={key}>{value}</{shape.parameter}>"
            for key, value in tree.arguments
        )
        text = f"{opening}{elements}\n</{shape.call}>"
        first_value = (
            len(opening) + 1 + len(f"<{shape.parameter}={tree.arguments[0][0]}>")
            if tree.arguments
            else -1
        )

        return Rendering(
            text=text,
            name_at=len(shape.call) + 2,
            attribute_at=-1,
            value_at=first_value,
            head_end=len(opening) - 1,
            body_start=len(opening),
            parameter_close_at=text.find(f"</{shape.parameter}>"),
        )

    named = f'<{shape.call} name="{tree.name}"'
    attributes = "".join(f' {key}="{value}"' for key, value in tree.arguments)
    text = f"{named}{attributes}>{tree.body}</{shape.call}>"

    return Rendering(
        text=text,
        name_at=len(shape.call) + len(' name="') + 1,
        attribute_at=len(named) if tree.arguments else -1,
        value_at=len(named) + len(f' {tree.arguments[0][0]}="')
        if tree.arguments
        else -1,
        head_end=len(named) + len(attributes),
        body_start=len(named) + len(attributes) + 1,
        parameter_close_at=-1,
    )


def trimmed(value: str) -> str:
    """The value with the grammar's whitespace off both ends, the test's own reading of the lift's trimming rule."""

    return value.strip(" \t\n\r")


def outcome_of(tree: Tree, shape: markup.Shape) -> Outcome:
    """What a valid tree lifts to: the answer where it is the answer call, else the call with attribute values as written, parameter values and the body trimmed, and no body parameter for a body of whitespace alone."""

    if shape.answer_call is not None and tree.name == shape.answer_call[0]:
        return Outcome("answer", answer=trimmed(tree.arguments[0][1]))

    arguments: dict[str, JsonValue] = {
        key: trimmed(value) if shape.name_in_tag else value
        for key, value in tree.arguments
    }
    if shape.body_parameter is not None and trimmed(tree.body) != "":
        arguments[shape.body_parameter] = trimmed(tree.body)

    return Outcome("call", call=(tree.name, arguments))


def without_gt(tree: Tree, body: bool) -> Tree:
    """The tree with the planted '>' gone from its body, or from its first value."""

    if body:
        return replace(tree, body=tree.body.replace(">", "", 1))

    (key, value), *rest = tree.arguments

    return replace(tree, arguments=((key, value.replace(">", "", 1)), *rest))


def cut(text: str, at: int) -> str:
    """The text with the character at the offset gone."""

    return text[:at] + text[at + 1 :]


def put(text: str, at: int, piece: str) -> str:
    """The text with the piece inserted at the offset."""

    return text[:at] + piece + text[at:]


def mutations(tree: Tree, shape: markup.Shape) -> list[tuple[str, str, Outcome]]:
    """Every mutation of the tree's rendering, by name, with the outcome the grammar fixes for it.

    The boundaries: the tool name, the character after the tag, the opening tag's '>', the
    body's start, the first argument's key and value, the whitespace before an attribute, the
    first quote, the answer call's arguments, and every byte offset for a truncation.
    """

    form = rendered(tree, shape)
    text, tag = form.text, shape.call
    is_answer = shape.answer_call is not None and tree.name == shape.answer_call[0]
    nested = f"<{tag}=z>" if shape.name_in_tag else f'<{tag} name="z">'
    out: list[tuple[str, str, Outcome]] = [
        ("valid", text, outcome_of(tree, shape)),
        ("quote-after-the-tag", put(text, len(tag) + 1, '"'), KEPT),
        ("slash-after-the-tag", put(text, len(tag) + 1, "/"), KEPT),
        ("opening-terminator-dropped", cut(text, form.head_end), KEPT),
        ("same-tag-opened-inside", put(text, form.body_start, nested), KEPT),
        (
            "same-tag-nested-and-closed",
            put(text, form.body_start, f"{nested}x</{tag}>"),
            KEPT,
        ),
    ]
    out.extend(
        (
            f"corrupt-name-{ord(corruption)}",
            put(text, form.name_at + 1, corruption),
            KEPT,
        )
        for corruption in CORRUPTIONS
    )
    if shape.name_in_tag:
        out.extend(qwen3_xml_mutations(tree, shape, form, is_answer))
    else:
        out.extend(call_tool_mutations(tree, shape, form))
    out.extend(
        (
            f"truncate-{offset}",
            text[:offset],
            PLAIN if offset <= len(tag) else KEPT,
        )
        for offset in range(1, len(text))
    )

    return out


def call_tool_mutations(
    tree: Tree, shape: markup.Shape, form: Rendering
) -> list[tuple[str, str, Outcome]]:
    """The mutations of an attribute-style head whose body is a parameter.

    The whitespace after the tag or before an attribute dropped, the first quote dropped, a
    '>' dropped inside a quoted value or the body, junk, a repeated attribute or one colliding
    with the body in the head, a key with a space, and a non-ASCII space as the body beside the
    attribute that names it.
    """

    text = form.text
    body_parameter = shape.body_parameter or ""
    body_gt = text.index(">", form.body_start)
    body_end = len(text) - len(f"</{shape.call}>")
    first = (
        f' {tree.arguments[0][0]}="{tree.arguments[0][1]}"' if tree.arguments else ""
    )
    out = [
        ("whitespace-after-the-tag-dropped", cut(text, len(shape.call) + 1), PLAIN),
        ("quote-dropped", cut(text, text.index('"')), KEPT),
        (
            "terminator-dropped-in-the-body",
            cut(text, body_gt),
            outcome_of(without_gt(tree, body=True), shape),
        ),
        ("junk-in-the-head", put(text, form.head_end, " junk"), KEPT),
        (
            "attribute-repeated",
            put(text, form.head_end, first or ' name="again"'),
            KEPT,
        ),
        (
            "body-named-by-an-attribute-too",
            put(text, form.head_end, f' {body_parameter}="q"'),
            KEPT,
        ),
        (
            "non-ascii-space-body-beside-the-attribute",
            put(
                text[: form.body_start] + NBSP + text[body_end:],
                form.head_end,
                f' {body_parameter}="q"',
            ),
            KEPT,
        ),
    ]
    if tree.arguments:
        out.extend(
            [
                (
                    "whitespace-before-an-attribute-dropped",
                    cut(text, form.attribute_at),
                    KEPT,
                ),
                (
                    "terminator-dropped-in-an-attribute-value",
                    cut(text, text.index(">", form.value_at)),
                    outcome_of(without_gt(tree, body=False), shape),
                ),
                ("key-with-a-space", put(text, form.attribute_at + 2, " "), KEPT),
            ]
        )

    return out


def qwen3_xml_mutations(
    tree: Tree, shape: markup.Shape, form: Rendering, is_answer: bool
) -> list[tuple[str, str, Outcome]]:
    """The mutations of a name-in-tag head with parameter elements.

    Words in the body, a repeated element, a '>' dropped inside a value, an element left open
    or opened inside a value, a key with a space, and the answer call's one argument added to
    or dropped, or another call renamed to the answer call.
    """

    text, parameter = form.text, shape.parameter
    first = (
        f"<{parameter}={tree.arguments[0][0]}>{tree.arguments[0][1]}</{parameter}>"
        if tree.arguments
        else ""
    )
    doubled = f"<{parameter}=dup>v</{parameter}>" * 2
    out = [
        ("words-in-the-body", put(text, form.body_start, "junk"), KEPT),
        ("parameter-repeated", put(text, form.body_start, first or doubled), KEPT),
    ]
    if tree.arguments:
        key_at = form.body_start + 1 + len(f"<{parameter}=") + 1
        out.extend(
            [
                (
                    "terminator-dropped-in-a-parameter-value",
                    cut(text, text.index(">", form.value_at)),
                    outcome_of(without_gt(tree, body=False), shape),
                ),
                (
                    "parameter-left-open",
                    text[: form.parameter_close_at]
                    + text[form.parameter_close_at + len(f"</{parameter}>") :],
                    KEPT,
                ),
                (
                    "parameter-opened-in-a-value",
                    put(text, form.value_at, f"<{parameter}=z>"),
                    KEPT,
                ),
                ("key-with-a-space", put(text, key_at, " "), KEPT),
            ]
        )
    if is_answer and shape.answer_call is not None:
        answer_key = shape.answer_call[1]
        out.extend(
            [
                (
                    "answer-argument-added",
                    put(text, form.body_start, f"<{parameter}=note>b</{parameter}>"),
                    KEPT,
                ),
                (
                    "answer-argument-dropped",
                    text.replace(
                        f"<{parameter}={answer_key}>", f"<{parameter}=note>", 1
                    ),
                    KEPT,
                ),
            ]
        )
    elif shape.answer_call is not None:
        out.append(
            (
                "renamed-to-the-answer-call",
                text.replace(tree.name, shape.answer_call[0], 1),
                KEPT,
            )
        )

    return out


def cases_of(label: str, shape: markup.Shape) -> list[Case]:
    """Every case of the shape: TREES_PER_SHAPE valid trees under the seed, each with every mutation, each case under the item of its shape and mutation.

    A text two mutations render alike, as truncations inside a shared prefix do, stands once under
    the first name, its outcome the same from both.
    """

    generator = random.Random(SEED)
    cases: dict[str, Case] = {}
    for number in range(TREES_PER_SHAPE):
        for name, text, expected in mutations(tree_of(generator, shape, number), shape):
            case = Case(
                f"{label}-tree-{number}-{name}",
                f"{label}-{MUTATION_TAIL.sub('', name)}",
                shape,
                text,
                expected,
            )
            assert cases.setdefault(text, case).expected == expected, case.name

    return list(cases.values())


# Every generated case of both shapes, and the items they run under, one per shape and mutation.
CASES: list[Case] = [case for label, shape in SHAPES for case in cases_of(label, shape)]

MUTATIONS = sorted({case.mutation for case in CASES})


def checked(case: Case) -> None:
    """The property on one case, as assertions: the spans partition the text and reconstruct it, the lowered assistant text is the retained text byte for byte, and the outcome is the expected one exactly."""

    spans = markup.spans_of(case.text, case.shape)

    assert "".join(span.raw for span in spans) == case.text
    assert [span.start for span in spans] == [0, *(span.end for span in spans[:-1])]
    assert all(span.raw == case.text[span.start : span.end] for span in spans)
    assert all(span.end > span.start for span in spans)

    turns, problems = markup.lifted(
        [("assistant", case.text, []), FOLLOW_UP], case.shape, "example"
    )
    retained = "".join(span.raw for span in spans if span.kind in ("plain", "kept"))
    expected = case.expected
    if expected.kind in ("kept", "plain"):
        assert [span.kind for span in spans] == [expected.kind]
        assert retained == case.text
        assert turns == [("assistant", case.text, []), FOLLOW_UP]
        assert problems == ((markup.KEPT_BLOCK,) if expected.kind == "kept" else ())
        return

    assert [span.kind for span in spans] == ["call"]
    assert problems == ()
    answered = (*FOLLOW_UP, "tool_result") if case.shape.result is None else FOLLOW_UP
    if expected.kind == "call":
        assert turns == [("assistant", retained, [expected.call]), answered]
        assert retained == ""
        return

    assert turns == [("assistant", expected.answer, []), answered]


def test_the_generator_gives_every_case_its_own_text_and_outcome() -> None:
    """No two cases of a shape share a text, so the session id check reads distinct inputs; the kept, plain and call outcomes all occur under each shape; and the mutations beyond the truncations number a few hundred per shape."""

    for label, shape in SHAPES:
        cases = [case for case in CASES if case.shape is shape]
        mutants = [case for case in cases if "-truncate-" not in case.name]

        assert len({case.text for case in cases}) == len(cases), label
        assert {case.expected.kind for case in cases} >= {"kept", "plain", "call"}
        assert len(mutants) >= 300, label


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_every_case_meets_the_outcome_its_mutation_fixes(mutation: str) -> None:
    """One mutation at one grammar boundary, one outcome, every tree's case a cell of this item: the exact call where the block stays valid, plain words where no block opens, else the whole text kept with KEPT_BLOCK and the follow-up human."""

    checked_cells(
        (case.name, partial(checked, case))
        for case in CASES
        if case.mutation == mutation
    )


@pytest.mark.parametrize(("label", "shape"), SHAPES, ids=[label for label, _ in SHAPES])
def test_distinct_inputs_give_distinct_session_ids(
    label: str, shape: markup.Shape
) -> None:
    """Two cases that differ in one byte never hash to one session id: a kept block enters the text whole, so a truncation and its longer neighbour differ, and no two calls agree."""

    ids: dict[str, str] = {}
    for case in CASES:
        if case.shape is not shape:
            continue
        turns, _ = markup.lifted([("assistant", case.text, [])], shape, "example")
        session = session_id_of(session_bytes(turns_of(turns, "data", "example")))
        assert session not in ids, f"{case.name} shares its id with {ids[session]}"
        ids[session] = case.name

    assert len(ids) == sum(case.shape is shape for case in CASES), label


def test_a_block_nested_five_thousand_deep_is_one_kept_span_at_any_depth() -> None:
    """The balancing is a loop over the grammar's tokens, never a grammar rule per nesting level: a recursive grammar failed at depth 100 in the probe, so a model looping its opening tag would crash the survey rather than keep the block whole."""

    for label, shape in SHAPES:
        opening = (
            f"<{shape.call}=a>" if shape.name_in_tag else f'<{shape.call} name="a">'
        )
        closing = f"</{shape.call}>"
        for text in (opening * 5000, opening * 5000 + closing * 5000):
            spans = markup.spans_of(text, shape)
            turns, problems = markup.lifted([("assistant", text, [])], shape, "example")

            assert spans == [markup.Span("kept", 0, len(text), text)], label
            assert turns == [("assistant", text, [])], label
            assert problems == (markup.KEPT_BLOCK,), label


def test_a_forced_call_on_a_kept_case_fails_the_property(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The property can fail: a parser that lifts a call from a malformed block, forced here by a call span over the whole text, is caught on the outcome, the spans still reconstructing the source, and the batched item names the case and counts it."""

    case = next(
        case
        for case in CASES
        if case.name.endswith("-opening-terminator-dropped") and case.expected is KEPT
    )
    forced = [markup.Span("call", 0, len(case.text), case.text, name="x")]
    monkeypatch.setattr(markup, "spans_of", lambda _text, _shape: forced)

    with pytest.raises(AssertionError) as raised:
        checked(case)
    with pytest.raises(AssertionError) as batched:
        checked_cells([(case.name, partial(checked, case))])

    assert "kept" in str(raised.value)
    assert str(batched.value).startswith(f"1 of 1 cells fail:\n{case.name}: ")
    assert "kept" in str(batched.value)


def test_a_paired_shape_lifts_each_name_block_with_the_arguments_block_after_it() -> (
    None
):
    """A call is the name block and the arguments block after it, whitespace alone between; the arguments text rides as written and trimmed, never decoded.

    A name block with no arguments block is a call with the name alone; the reasoning block
    leaves the text with the call it quotes; the answer block is the report; the words around
    them stay; the observation after the turn is told as the result.
    """

    spans = markup.spans_of(PAIRED_TEXT, PAIRED)
    turns, problems = markup.lifted(
        [("assistant", PAIRED_TEXT, []), OBSERVATION], PAIRED, "example"
    )

    assert "".join(span.raw for span in spans) == PAIRED_TEXT
    assert [span.kind for span in spans] == [
        "reasoning",
        "plain",
        "call",
        "plain",
        "call",
        "plain",
        "call",
        "plain",
        "answer",
        "plain",
    ]
    assert problems == ()
    assert turns == [
        (
            "assistant",
            (
                "Searching first.\n\nThen the page itself.\n\n"
                "One more call with nothing to pass.\n\n\nDone.\n\n"
                "The first row names the north region."
            ),
            [
                (
                    "search",
                    '{"query": "example page", "path": "/example/planted-text"}',
                ),
                (
                    "read_page",
                    '{"url": "https://example.com/table", "note": "a \\"quoted\\" word"}',
                ),
                ("list_tools", None),
            ],
        ),
        (*OBSERVATION, "tool_result"),
    ]


def test_a_paired_arguments_text_is_carried_as_written_when_it_is_no_json() -> None:
    """The arguments block's text is the call's arguments as the model wrote it, trimmed of the grammar's whitespace alone and never decoded, so a JSON text left unterminated is the call's arguments string, not a refusal and not a kept block."""

    content = '<action>search</action>\n<action_input>\n{"query": "unterminated\n</action_input>'

    turns, problems = markup.lifted([("assistant", content, [])], PAIRED, "example")

    assert problems == ()
    assert turns == [("assistant", "", [("search", '{"query": "unterminated')])]


@pytest.mark.parametrize(
    ("name", "content"), PAIRED_KEPT, ids=[name for name, _ in PAIRED_KEPT]
)
def test_a_lone_block_outside_the_paired_form_is_kept_whole_and_lifts_no_call(
    name: str, content: str
) -> None:
    """An arguments block is read after a name block alone, and a name block is a call only with an empty head and a NAME as its body.

    Any other lone block is one kept span over the whole text, the model's words with the
    problem named, the human after it human.
    """

    turns, problems = markup.lifted(
        [("assistant", content, []), FOLLOW_UP], PAIRED, "example"
    )

    assert markup.spans_of(content, PAIRED) == [
        markup.Span("kept", 0, len(content), content)
    ], name
    assert turns == [("assistant", content, []), FOLLOW_UP]
    assert problems == (markup.KEPT_BLOCK,)


@pytest.mark.parametrize(
    ("name", "content", "words"), PAIRED_HALF, ids=[name for name, _, _ in PAIRED_HALF]
)
def test_a_name_block_before_a_block_that_is_not_whole_is_a_call_with_the_name_alone(
    name: str, content: str, words: str
) -> None:
    """The arguments block is optional after a name block, as the scaffold's own parser reads it, so one that is not whole is no part of the call.

    Left open, nesting its own tag, carrying a head or set apart by words, the block is kept as
    the model's words with the problem named, and the call stands with the name alone.
    """

    turns, problems = markup.lifted(
        [("assistant", content, []), FOLLOW_UP], PAIRED, "example"
    )

    assert [span.kind for span in markup.spans_of(content, PAIRED)][:1] == ["call"]
    assert turns == [
        ("assistant", words, [("search", None)]),
        (*FOLLOW_UP, "tool_result"),
    ]
    assert problems == (markup.KEPT_BLOCK,), name


def test_a_shape_naming_both_an_arguments_block_and_an_answer_call_is_refused_at_declaration() -> (
    None
):
    """A call under an arguments block carries one text and no parameter the answer could sit in, so the pair is refused where the shape is declared, never met by a lift indexing that text by a parameter name."""

    with pytest.raises(ValueError, match="arguments block"):
        replace(PAIRED, answer_call=("final", "answer"))

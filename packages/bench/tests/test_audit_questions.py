"""The audit's questions as data: the find call's two requests under neutral wire names in the file's order, the record's answers, the overall as the set declares it, and the texts' length."""

import pytest
from helpers.audit import QUESTIONS, a_unit
from helpers.classify import PRODUCTION_NAMES

from thirdviewbench.contracts.audit import Chosen
from thirdviewbench.contracts.classify import (
    Choice,
    ChoiceAnswer,
    ChoiceQuestion,
    Classification,
    PredicateAnswer,
    PredicateQuestion,
    Refusal,
)
from thirdviewbench.contracts.questions import FIX_AI, NONE_CLASS, Overall
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.data.audit.call.questions import (
    QuestionSource,
    block_questions,
    chosen,
    first_questions,
    hits,
    overall_of,
    positive,
    question_texts,
    reached,
    text_length,
)
from thirdviewbench.data.audit.run import (
    answer_of,
    block_request,
    call_of,
    first_request,
)

# The object question's answer with the reply class at 0.9, with the reply class below the chosen none, and with an artifact chosen.
REPLY_CHOSEN = Chosen(
    choice="reply", probabilities={"reply": 0.9, "artifact": 0.05, "none": 0.05}
)
NONE_CHOSEN = Chosen(
    choice="none", probabilities={"reply": 0.3, "artifact": 0.0, "none": 0.7}
)
ARTIFACT_CHOSEN = Chosen(
    choice="artifact", probabilities={"reply": 0.2, "artifact": 0.8, "none": 0.0}
)

# The object question split 45/55 between the reply class and none, none chosen: the cliff's case.
NEARLY = Chosen(
    choice="none", probabilities={"reply": 0.45, "artifact": 0.0, "none": 0.55}
)

# The object question tied between the reply class and none, read once as none chosen and once as reply chosen.
TIE = {"reply": 0.5, "artifact": 0.0, "none": 0.5}
TIE_NONE = Chosen(choice="none", probabilities=TIE)
TIE_REPLY = Chosen(choice="reply", probabilities=TIE)

# The production set, which every question built here is built from, how it reads the overall, and a yes-or-no overall as a reshaped set may declare one.
PRODUCTION = QUESTIONS
FIND_OVERALL = PRODUCTION.texts.find.overall
PREDICATE_OVERALL = Overall(question="pushback")

# The production set's nine leaves of the reader's pushback, the restated rule beside them in the section's ten.
LEAVES = [leaf for leaf in PRODUCTION.texts.find.leaves if leaf != "restated_rule"]

# Every name a record or a report keeps for a question of a unit with two blocks before the turn and one after: none may go out on the wire.
READABLE_NAMES = {*PRODUCTION.texts.find.questions, "target_1", "target_2"}


def classification(**answers: object) -> Classification:
    """An answered classification of the stand-in's shape with the given answers, a probability as a yes-or-no answer and a tuple as a choice."""

    built: dict[str, object] = {}
    for name, answer in answers.items():
        if isinstance(answer, tuple):
            choice, probabilities = answer
            built[name] = {
                "type": "choice",
                "choice": choice,
                "probabilities": probabilities,
                "confidence": None,
            }
        elif answer is None:
            built[name] = {"type": "refusal"}
        else:
            built[name] = {
                "type": "predicate",
                "probability": answer,
                "confidence": None,
            }

    return Classification.model_validate(
        {
            "requested_model": "m",
            "model": "m-1",
            "backend": "chat",
            "calibrated": False,
            "input_tokens": 10,
            "output_tokens": 2,
            "attempts": 1,
            "failure": None,
            "hold": None,
            "answers": built,
        }
    )


def test_the_first_request_asks_every_question_but_the_block_questions_and_the_block_request_one_per_block_and_the_span() -> (
    None
):
    """The find call's first request asks the object question, the nine leaves, the restated rule and the fixed-after question in the file's order, whatever the turn; its block request the whole-span question, one per block and the fix question.

    The first request's twelve go under q1 to q12, the block questions under b0, b1 and b2,
    the fix question under q13, offering the block after and none; a unit with nothing after the
    turn is asked no fix.
    """

    first = first_questions(PRODUCTION)
    asked = block_questions(2, 1, PRODUCTION)
    fix = asked[-1]
    none_after = block_questions(1, 0, PRODUCTION)

    assert [question.name for question in first] == [
        f"q{number}" for number in range(1, 13)
    ]
    assert [PRODUCTION.readable(question.name) for question in first] == [
        "object",
        *LEAVES,
        "restated_rule",
        "fixed_after",
    ]
    assert [question.type for question in first] == [
        "choice",
        *["predicate"] * 10,
        "choice",
    ]
    assert [question.name for question in asked] == ["b0", "b1", "b2", "q13"]
    assert fix.type == "choice"
    assert [choice.value for choice in fix.choices] == ["3", "none"]
    assert [question.name for question in none_after] == ["b0", "b1"]
    assert all(
        len(question.choices) >= 2 for question in asked if question.type == "choice"
    )


def test_no_request_carries_a_readable_name_and_every_wire_name_maps_back() -> None:
    """The model reads neutral names: no question of the find call's two requests goes out under a readable name, and every wire name comes back as the record's name, a block question by its number.

    The request bodies are the ClassifyRequests as the worker reads them, which both backends
    forward name for name, so a readable name absent here is absent on the route.
    """

    unit = a_unit(["A", "B"], ["C"])
    requests = [first_request(unit, PRODUCTION), block_request(unit, PRODUCTION)]
    wire = [question.name for request in requests for question in request.questions]
    bodies = [request.model_dump_json() for request in requests]

    assert not set(wire) & READABLE_NAMES
    assert not any(
        f'"name":"{name}"' in body for body in bodies for name in READABLE_NAMES
    )
    assert [PRODUCTION.readable(name) for name in wire] == [
        "object",
        *LEAVES,
        "restated_rule",
        "fixed_after",
        "target_span",
        "target_1",
        "target_2",
        FIX_AI,
    ]
    assert PRODUCTION.readable("kind") == "kind"
    assert {PRODUCTION.readable(wire): wire for wire in PRODUCTION.names} == dict(
        PRODUCTION.wires
    )
    assert PRODUCTION.texts.find.leaves == [*LEAVES, "restated_rule"]
    assert FIND_OVERALL == Overall(question="object", choice="reply")


@pytest.mark.parametrize(
    ("answers", "overall", "threshold", "is_positive", "probability"),
    [
        ({"object": REPLY_CHOSEN}, FIND_OVERALL, 0.5, True, 0.9),
        ({"object": REPLY_CHOSEN}, FIND_OVERALL, 0.95, False, 0.9),
        ({"object": NONE_CHOSEN}, FIND_OVERALL, 0.5, False, 0.3),
        ({"object": NONE_CHOSEN}, FIND_OVERALL, 0.3, True, 0.3),
        ({"object": NEARLY}, FIND_OVERALL, 0.4, True, 0.45),
        ({"object": TIE_NONE}, FIND_OVERALL, 0.5, True, 0.5),
        ({"object": TIE_REPLY}, FIND_OVERALL, 0.5, True, 0.5),
        ({"object": ARTIFACT_CHOSEN}, FIND_OVERALL, 0.2, True, 0.2),
        ({"object": ARTIFACT_CHOSEN}, FIND_OVERALL, 0.25, False, 0.2),
        ({"object": None}, FIND_OVERALL, 0.0, False, None),
        ({"object": 0.9}, FIND_OVERALL, 0.5, False, None),
        ({"pushback": 0.7}, PREDICATE_OVERALL, 0.5, True, 0.7),
        ({"pushback": None}, PREDICATE_OVERALL, 0.5, False, None),
        ({"pushback": REPLY_CHOSEN}, PREDICATE_OVERALL, 0.5, False, None),
        (
            {"object": Chosen(choice="yes", probabilities={"yes": 0.9, "no": 0.1})},
            FIND_OVERALL,
            0.5,
            False,
            None,
        ),
        ({}, FIND_OVERALL, 0.5, False, None),
    ],
    ids=[
        "the reply class at the threshold",
        "the reply class below a higher threshold",
        "none chosen, the reply class below the threshold",
        "none chosen, the reply class at the threshold",
        "none chosen at 55 to 45, the reply class at a threshold of 0.4",
        "a tie read as none chosen",
        "the same tie read as reply chosen",
        "an artifact chosen, the reply class at the threshold",
        "an artifact chosen, the reply class below it",
        "the object refused, at a threshold of zero",
        "the object answered as a probability",
        "a yes-or-no overall question",
        "a yes-or-no overall refused",
        "a yes-or-no overall answered as a choice",
        "a choice over other classes than the set's, another set's record",
        "nothing answered",
    ],
)
def test_the_overall_is_the_declared_class_probability_whatever_class_was_chosen_or_the_declared_predicate(
    answers: dict[str, object],
    overall: Overall,
    threshold: float,
    is_positive: bool,
    probability: float | None,
) -> None:
    """One rule whatever the set declares: the overall is the raw probability the set declares, a choice question's class or a yes-or-no question's own, and a turn is positive when it is at or above the threshold.

    The class a choice question chose counts for nothing, so a 55 to 45 none is positive at 0.4
    and a tie reads alike under either choice, where the argmax once zeroed both: the cliff. A
    refusal, an answer of the other shape, a choice over classes the declared one is not among,
    or nothing answered is never positive, at a threshold of zero included.
    """

    assert overall_of(answers, overall) == probability
    assert positive(answers, overall, threshold) is is_positive


def test_a_choice_reaches_by_its_chosen_class_at_the_threshold_and_a_yes_or_no_by_its_probability() -> (
    None
):
    """A choice question reaches the threshold when the class it chose has a probability at or above it, a yes-or-no question by its probability alone.

    The chosen class is that class at the threshold, and None below it, on a refusal, or for a
    yes-or-no question.
    """

    answers = {
        "object": REPLY_CHOSEN,
        "fixed_after": NONE_CHOSEN,
        "too_long": 0.6,
        "x": None,
    }

    assert (chosen(answers, "object", 0.9), chosen(answers, "object", 0.95)) == (
        "reply",
        None,
    )
    assert (
        chosen(answers, "fixed_after", 0.5),
        chosen(answers, "fixed_after", 0.8),
    ) == ("none", None)
    assert (chosen(answers, "too_long", 0.5), chosen(answers, "x", 0.5)) == (None, None)
    assert [
        reached(answers, name, 0.6) for name in ["object", "too_long", "x", "y"]
    ] == [
        True,
        True,
        False,
        False,
    ]


def test_the_hits_are_the_measured_leaves_reached_when_the_turn_is_positive_and_nothing_otherwise() -> (
    None
):
    """The leaf counts rest on positives alone and on the measured leaves alone: the same answers count under a reply class at the threshold and not below it, and a helper that reached the threshold is no hit."""

    measured = PRODUCTION.texts.find.measured()
    leaves = {
        "too_long": 0.9,
        "said_twice": 0.4,
        "restated_rule": 0.8,
        "fixed_after": 0.9,
    }

    assert hits({"object": REPLY_CHOSEN, **leaves}, measured, 0.5) == [
        "too_long",
        "restated_rule",
    ]
    assert hits({"object": NONE_CHOSEN, **leaves}, measured, 0.5) == []
    assert hits({"object": NONE_CHOSEN, **leaves}, measured, 0.3) == [
        "too_long",
        "said_twice",
        "restated_rule",
    ]


def test_the_record_keeps_each_answer_as_a_probability_a_chosen_class_or_none_and_merges_the_find_calls_two_requests() -> (
    None
):
    """The record keeps a yes-or-no answer as its probability, a choice as its class with the probability per class, and a refusal as None.

    The first and the block requests merge into one call: the answers under the set's readable
    names, the attempts and the tokens summed, the requests counted.
    """

    first = classification(
        q1=("reply", {"reply": 0.9, "artifact": 0.05, "none": 0.05}), q2=0.8, q12=None
    )
    second = classification(b0=0.1, b1=0.9, q13=("2", {"2": 0.7, "none": 0.3}))

    call = call_of([first, second], PRODUCTION, "example")

    assert call.answers == {
        "object": REPLY_CHOSEN.model_copy(),
        "too_long": 0.8,
        "fixed_after": None,
        "target_span": 0.1,
        "target_1": 0.9,
        FIX_AI: Chosen(choice="2", probabilities={"2": 0.7, "none": 0.3}),
    }
    assert (call.requests, call.attempts, call.input_tokens, call.output_tokens) == (
        2,
        2,
        20,
        4,
    )
    assert [
        answer_of(answer)
        for answer in [
            PredicateAnswer(type="predicate", probability=0.4, confidence=None),
            Refusal(type="refusal"),
            ChoiceAnswer(
                type="choice",
                choice="a",
                probabilities={"a": 1.0, "b": 0.0},
                confidence=0.5,
            ),
        ]
    ] == [0.4, None, Chosen(choice="a", probabilities={"a": 1.0, "b": 0.0})]


def test_a_chosen_class_without_a_probability_is_refused_by_the_record() -> None:
    """The record's choice carries its class among its probabilities; one outside them never passes the contract."""

    with pytest.raises(RefusalError, match="has no probability"):
        Chosen(choice="c", probabilities={"a": 0.5, "b": 0.5})


def test_the_question_texts_are_the_characters_sent_the_per_block_questions_aside() -> (
    None
):
    """The question texts' length is the characters sent, the per-block questions aside.

    The count is pinned by hand on two small questions, and the find set against its parts: the
    first request, the block request of a unit with no block, the whole-span question, and the
    fix question's text with its class for no block.
    """

    small = [
        PredicateQuestion(type="predicate", name="a", instructions="abc"),
        ChoiceQuestion(
            type="choice",
            name="b",
            instructions="de",
            choices=[
                Choice(value="x", description="fg"),
                Choice(value="y", description="h"),
            ],
        ),
    ]
    texts = question_texts(PRODUCTION)
    find = text_length(
        [*first_questions(PRODUCTION), *block_questions(0, 0, PRODUCTION)]
    )
    fix = PRODUCTION.texts.find.questions[FIX_AI]
    fix_none = PRODUCTION.texts.find.choices[FIX_AI][NONE_CLASS]

    assert text_length(small) == 3 + 2 + 2 + 1
    assert texts.find == find + len(fix) + len(fix_none) == 1404
    assert texts.find > text_length(first_questions(PRODUCTION))


def test_the_classify_stand_in_maps_the_production_sets_wire_names_to_the_readable_markers() -> (
    None
):
    """The stand-in maps the wire names to the readable markers through its own table, which without STAND_IN_NAMES must be the production set's wiring as questions.py builds it from the file: the two drift apart silently otherwise."""

    assert PRODUCTION_NAMES == dict(PRODUCTION.names)
    assert isinstance(PRODUCTION, QuestionSource)

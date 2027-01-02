"""The pass lines over stored votes: a class by the panel's majority, a probability per judge at 0.5 or more then by majority, skim counted only when both orders agree, facts' all yes, and the answers no pass line reads.

The average form stays named behind the module and reaches no command; the tie fails skim, and
an even split fails every majority.
"""

import pytest
from helpers.score import JUDGES, facts_vote, vote_fields, winner_vote
from pydantic import TypeAdapter, ValidationError

from thirdviewbench.contracts.calibration_gate import GateRecord
from thirdviewbench.contracts.score import ScoreFile
from thirdviewbench.contracts.votes import StrictPredicateAnswer, Vote
from thirdviewbench.score import pass_lines
from thirdviewbench.score.calibrate_agreement import Answers, majority
from thirdviewbench.score.pass_lines import (
    PASS_LINES,
    Outcome,
    YesNo,
    averaged,
    facts_pass,
    judged,
    outcome_of,
    probability_of,
    reduced_class,
    skim_passes,
    yes_of,
)
from thirdviewbench.score.util import UnreadAnswerError

FIELDS = vote_fields(JUDGES[0], "example/named", "image")
PAIR = ("1" * 64, "2" * 64)


@pytest.mark.parametrize(
    ("votes", "reduced"),
    [
        (["A", "A", "B"], "A"),
        (["tie", "tie", "A"], "tie"),
        (["A", "B"], None),
        (["A", "B", "tie"], None),
        (["A", "A", "B", "B"], None),
        (["A", "A", None], "A"),
        (["A", None, None], None),
        ([None, None, None], None),
        ([], None),
    ],
    ids=[
        "majority",
        "tie-majority",
        "even-split",
        "three-ways",
        "even-four",
        "two-of-three-with-one-dropped",
        "one-of-three-with-two-dropped",
        "all-dropped",
        "none",
    ],
)
def test_a_class_reduces_by_majority_of_the_panel_and_an_even_split_fails(
    votes: list[str | None], reduced: str | None
) -> None:
    """The denominator is the panel, a dropped vote among it: two of four, one of three, or one counted of three names no class."""

    assert reduced_class(votes) == reduced


@pytest.mark.parametrize(
    ("probabilities", "per_judge", "average"),
    [
        ([0.9, 0.9, 0.1], "yes", "yes"),
        ([0.6, 0.6, 0.1], "yes", "no"),
        ([0.5, 0.5, 0.5], "yes", "no"),
        ([0.9, 0.4, 0.4], "no", "yes"),
        ([0.1, 0.3, 0.9], "no", "no"),
        ([0.75, 0.25], None, "no"),
        ([0.9, None, None], None, "yes"),
        ([], None, None),
    ],
    ids=[
        "two-sure",
        "two-lean-yes-one-sure-no",
        "coin-flips",
        "one-sure-two-lean-no",
        "average-below",
        "even-split",
        "one-of-three-answered",
        "none",
    ],
)
def test_a_probability_reduces_per_judge_at_a_half_then_by_majority_and_the_average_form_stays_named(
    probabilities: list[float | None], per_judge: YesNo | None, average: YesNo | None
) -> None:
    """The first form, v1's, reads each judge's yes at probability 0.5 or more and takes the panel's majority, an even split no verdict.

    The second form, the exact average above the cut, differs on 0.6, 0.6, 0.1 and reaches no command; the seam answers with the first.
    """

    assert judged(probabilities) == per_judge
    assert averaged(probabilities) == average
    assert yes_of(probabilities) == per_judge


def test_the_pass_lines_carry_the_version_the_gates_record_names() -> None:
    """score.yaml and the calibration gate's record name one pass-line version: the string lives in this module alone."""

    assert PASS_LINES == "2026-12-29.1"


def test_the_one_seam_moves_the_scores_facts_and_the_gates_verdict_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both readers reduce a yes-or-no question through yes_of, so a form swapped behind the seam moves the score and the gate together.

    Over the same answers, 0.6, 0.6 and 0.1, the score's facts verdict and the gate's majority
    both turn from yes to no when the average form stands in.
    """

    panel = tuple(JUDGES)
    answers: Answers = {
        (judge, "present"): StrictPredicateAnswer(
            type="predicate", probability=probability, confidence=None
        )
        for judge, probability in zip(panel, (0.6, 0.6, 0.1), strict=True)
    }
    facts = [{(0, "f1", "present"): probability} for probability in (0.6, 0.6, 0.1)]

    assert (facts_pass(facts), majority(answers, "present", len(panel))) == (
        True,
        "yes",
    )

    monkeypatch.setattr(pass_lines, "FORM", "average")

    assert (facts_pass(facts), majority(answers, "present", len(panel))) == (
        False,
        "no",
    )


@pytest.mark.parametrize(
    ("model", "name"), [(ScoreFile, "pass_lines"), (GateRecord, "pass_line")]
)
def test_both_records_take_the_shared_pass_line_and_refuse_the_gates_earlier_spelling(
    model: type[ScoreFile | GateRecord], name: str
) -> None:
    """One spelling, defined once: the score file's field and the gate record's take PASS_LINES and refuse the name the gate once wrote, so the two records cannot drift apart."""

    field = model.model_fields[name]
    adapter = TypeAdapter(field.rebuild_annotation())

    assert adapter.validate_python(PASS_LINES) == PASS_LINES
    with pytest.raises(ValidationError):
        adapter.validate_python("yes-from-half-then-majority")


SAMPLE: tuple[Outcome, Outcome] = ("sample", "sample")
BASELINE: tuple[Outcome, Outcome] = ("baseline", "baseline")
TIE: tuple[Outcome, Outcome] = ("tie", "tie")


@pytest.mark.parametrize(
    ("orders", "passes"),
    [
        ([SAMPLE, SAMPLE, SAMPLE], True),
        ([SAMPLE, SAMPLE, ("baseline", "sample")], True),
        ([SAMPLE, BASELINE, ("sample", "baseline")], False),
        ([TIE, TIE, SAMPLE], False),
        ([("sample", "baseline")] * 3, False),
        ([SAMPLE, ("tie", "sample"), ("sample", "tie")], False),
        ([], False),
    ],
    ids=[
        "all-agree",
        "dropped-order-does-not-count-against",
        "even-split-after-a-drop",
        "tie-majority-fails",
        "no-counted-vote",
        "one-counted-vote-of-three-is-no-majority",
        "no-judge",
    ],
)
def test_skim_counts_a_judge_only_when_both_orders_agree_and_the_tie_fails(
    orders: list[tuple[Outcome, Outcome]], passes: bool
) -> None:
    """A judge whose two orders disagree is dropped, counted for no side but still of the panel; more than half of the panel must name the sample."""

    assert skim_passes(orders) is passes


@pytest.mark.parametrize(
    ("answers", "passes"),
    [
        ([{(0, "f1", "present"): 0.9, (1, "f2", "present"): 0.9}] * 3, True),
        (
            [
                {(0, "f1", "placed"): 0.6},
                {(0, "f1", "placed"): 0.6},
                {(0, "f1", "placed"): 0.1},
            ],
            True,
        ),
        (
            [
                {(0, "f1", "present"): 0.9, (1, "f2", "present"): 0.1},
                {(0, "f1", "present"): 0.9, (1, "f2", "present"): 0.3},
                {(0, "f1", "present"): 0.9, (1, "f2", "present"): 0.9},
            ],
            False,
        ),
        ([{}] * 3, False),
        ([], False),
    ],
    ids=["all-yes", "two-judges-lean-yes", "one-fact-fails", "no-fact", "no-judge"],
)
def test_facts_takes_the_first_form_per_fact_and_question_then_all_yes(
    answers: list[dict[tuple[int, str, str], float]], passes: bool
) -> None:
    """Each fact's question reduces per judge then by majority, so two judges leaning yes carry it; one fact's question failing fails the reply whatever the other facts say, and no fact is no pass."""

    assert facts_pass(answers) is passes


@pytest.mark.parametrize(
    ("side", "outcome"),
    [
        ("A", "sample"),
        ("A", "baseline"),
        ("B", "sample"),
        ("B", "baseline"),
        ("A", "tie"),
    ],
)
def test_a_winner_vote_is_read_against_the_side_the_sample_held(
    side: str, outcome: Outcome
) -> None:
    """The same class, A, is the sample under one order and the baseline under the other: the vote's own sample field decides."""

    vote = winner_vote(FIELDS, PAIR, side, outcome)

    assert outcome_of(vote) is outcome or outcome_of(vote) == outcome


def test_a_facts_vote_yields_its_probability_of_yes() -> None:
    """The pass line reads the probability as the route gave it, not a rounded or thresholded form."""

    assert probability_of(facts_vote(FIELDS, "3" * 64, "placed", 0.3)) == 0.3


def refusal_answer(vote: Vote) -> Vote:
    """The vote with its answer replaced by the route's refusal."""

    return Vote.model_validate({**vote.model_dump(), "answer": {"type": "refusal"}})


def test_a_refusal_is_an_answer_no_pass_line_reads() -> None:
    """A judge's refusal is neither a class nor a probability: the pass line says which it wanted, and the reader places it by its line."""

    winner = refusal_answer(winner_vote(FIELDS, PAIR, "A", "sample"))
    fact = refusal_answer(facts_vote(FIELDS, "3" * 64, "present", 0.9))

    with pytest.raises(
        UnreadAnswerError, match=r"^no class where the pass line reads one$"
    ):
        outcome_of(winner)
    with pytest.raises(
        UnreadAnswerError, match=r"^no probability where the pass line reads one$"
    ):
        probability_of(fact)


def test_a_class_outside_the_three_is_an_answer_the_skim_pass_line_cannot_read() -> (
    None
):
    """A question set that offers a fourth class passes the votes contract, which checks the offer against itself; the pass line reads the sample's side, the other side and the tie alone."""

    vote = winner_vote(FIELDS, PAIR, "A", "sample")
    document = vote.model_dump()
    document["offered"] = ["A", "B", "neither"]
    document["answer"] = {
        "type": "choice",
        "choice": "neither",
        "probabilities": {"A": 0.1, "B": 0.1, "neither": 0.8},
        "confidence": None,
    }

    with pytest.raises(UnreadAnswerError, match=r"^a class outside A, B and tie$"):
        outcome_of(Vote.model_validate(document))


def test_a_class_on_a_facts_question_is_an_answer_the_facts_pass_line_cannot_read() -> (
    None
):
    """A facts question asked as a choice passes the contract when the offer is well formed; the pass line reads a probability of yes alone."""

    document = facts_vote(FIELDS, "3" * 64, "present", 0.9).model_dump()
    document["offered"] = ["yes", "no"]
    document["answer"] = {
        "type": "choice",
        "choice": "yes",
        "probabilities": {"yes": 0.9, "no": 0.1},
        "confidence": None,
    }

    with pytest.raises(
        UnreadAnswerError, match=r"^no probability where the pass line reads one$"
    ):
        probability_of(Vote.model_validate(document))

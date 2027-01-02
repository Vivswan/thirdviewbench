"""The pass lines over stored votes, the scoring's reductions of one question's answers across the judges, under PASS_LINES: the one module the score and the calibration gate reduce through.

A class reduces by majority of the panel, more than half of the judges named, a dropped vote
counting for no class and an even split failing. A probability reduces through yes_of, the one
seam, under the form in force: the first, v1's default, each judge's yes at probability YES_FROM
or more then the panel's majority, an even split no verdict; the second, the exact average above
CUT, stays named here and reaches no command. Skim counts a judge's vote only when both orders of
the pair agree, and the sample wins when the panel's majority names it, a tie failing. Facts takes
the line per fact and question, then all yes. The gate reads the same seam per order and keeps no
verdict apart from no.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from fractions import Fraction
from typing import Literal

from thirdviewbench.contracts.votes import (
    SkimQuestion,
    StrictChoiceAnswer,
    StrictPredicateAnswer,
    Vote,
)
from thirdviewbench.score.util import UnreadAnswerError

# The pass lines' version, which score.yaml and the calibration gate's record name: one string for the one module that reduces.
PASS_LINES = "2026-12-29.1"

# The probability a judge's yes starts at under the first form.
YES_FROM = Fraction(1, 2)

# The cut the probabilities' average passes above under the second form: the coin flip fails there.
CUT = Fraction(1, 2)

# The skim question the win rate reads, by its name in the set, and the classes it offers: the two sides and the tie.
WINNER = "winner"
TIE = "tie"
WINNER_CLASSES = ("A", "B", TIE)

# What a winner vote says once read against the side the sample held.
Outcome = Literal["sample", "baseline", "tie"]

# What a yes-or-no question's judges said once reduced; None is no verdict: an even split, a refusing panel or no judge.
YesNo = Literal["yes", "no"]

# The probability line's two forms by name: the first, v1's default, in force; the second named behind this module, which no command sets.
Form = Literal["per_judge", "average"]
FORM: Form = "per_judge"

# A facts question's identity on a reply: the fact's place in the query's list, the fact's hash and the question's name.
type FactKey = tuple[int, str, str]


def reduced_class(votes: Iterable[str | None]) -> str | None:
    """The class more than half of the panel's votes name, a None among them a judge who gave none; None when no class has that majority: an even split, three ways, or too many dropped."""

    given = list(votes)
    counted = Counter(vote for vote in given if vote is not None)
    if not counted:
        return None

    leading, named = counted.most_common(1)[0]
    if 2 * named <= len(given):
        return None

    return leading


def judged(probabilities: Iterable[float | None]) -> YesNo | None:
    """The first form, v1's: each judge's yes at probability YES_FROM or more, a None a judge who gave none, then the panel's majority; None when no side has it."""

    votes = [
        None if p is None else ("yes" if Fraction(p) >= YES_FROM else "no")
        for p in probabilities
    ]
    verdict = reduced_class(votes)
    if verdict is None:
        return None

    return "yes" if verdict == "yes" else "no"


def averaged(probabilities: Iterable[float | None]) -> YesNo | None:
    """The second form, named and kept behind this module, which no command reaches: the given probabilities' exact average above CUT is yes, at or below it no; None over none."""

    given = [Fraction(p) for p in probabilities if p is not None]
    if not given:
        return None

    return "yes" if sum(given) / len(given) > CUT else "no"


# The forms by name, below the two they name.
FORMS: dict[Form, Callable[[Iterable[float | None]], YesNo | None]] = {
    "per_judge": judged,
    "average": averaged,
}


def yes_of(probabilities: Iterable[float | None]) -> YesNo | None:
    """The probability line's verdict under the form in force, FORM: the one seam the score and the calibration gate read a yes-or-no question through, so a form swapped here moves both."""

    return FORMS[FORM](list(probabilities))


def outcome_of(vote: Vote) -> Outcome:
    """What a winner vote says of the sample: the class read against the side the sample held under that order.

    Raises:
        UnreadAnswerError: the answer is no class, or a class outside the question's three.
    """

    asked = vote.asked
    answer = vote.answer
    if not isinstance(asked, SkimQuestion) or not isinstance(
        answer, StrictChoiceAnswer
    ):
        raise UnreadAnswerError("no class where the pass line reads one")

    if answer.choice not in WINNER_CLASSES:
        raise UnreadAnswerError("a class outside A, B and tie")

    if answer.choice == TIE:
        return "tie"

    if answer.choice == asked.sample:
        return "sample"

    return "baseline"


def probability_of(vote: Vote) -> float:
    """The probability of yes a facts vote carries.

    Raises:
        UnreadAnswerError: the answer is no probability, a refusal or a class.
    """

    answer = vote.answer
    if not isinstance(answer, StrictPredicateAnswer):
        raise UnreadAnswerError("no probability where the pass line reads one")

    return answer.probability


def skim_passes(orders: Iterable[tuple[Outcome, Outcome]]) -> bool:
    """Whether the sample beat the baseline: each judge's two orders counted only when they agree, a judge whose orders disagree dropped but still of the panel, then the panel's majority naming the sample; a tie or an even split fails."""

    votes = [first if first == second else None for first, second in orders]

    return reduced_class(votes) == "sample"


def facts_pass(answers: Iterable[Mapping[FactKey, float]]) -> bool:
    """Whether every fact passed every facts question: per fact and question the judges' probabilities through the line in force, then all yes; no fact at all is no pass."""

    by_judge = list(answers)
    if not by_judge:
        return False

    keys = sorted(by_judge[0])
    if not keys:
        return False

    return all(yes_of(judge[key] for judge in by_judge) == "yes" for key in keys)

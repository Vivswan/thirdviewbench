"""The eleven yes-or-no questions, as data: one overall, nine leaves, one for a restated rule, each phrased for the call that sees the turn and for the two that see the reply alone."""

from collections.abc import Mapping
from typing import Literal

from thirdviewbench.contracts.classify import PredicateQuestion

# Goes into every record. Bump it when any wording below changes.
QUESTION_VERSION = "2026-12-25.1"

# The question whose answer makes a turn positive.
OVERALL = "pushback"

# The question beside the nine leaves: the reader repeating a rule given before.
RESTATED = "restated_rule"

# One clause per leaf, which leaf_text reads two ways.
LEAVES: dict[str, str] = {
    "too_long": "the reply is too long: over a cap, past one screen, more than was asked for",
    "said_twice": "the reply carries one point twice: restated, summarized again, echoed",
    "wrong_device": "the reply uses the wrong device: prose where a table, a list, a tree, or a figure would show it",
    "too_dense": "the reply is too dense: a node, a cell, or a bullet holding a whole sentence or more",
    "in_pieces": "the reply is in pieces: many small views and no whole",
    "point_last": "the reply puts the point last: the setup before the answer",
    "hard_words": "the reply uses hard words: idioms, coined names, hedges, or jargon left unglossed",
    "unmarked_guess": "the reply shows a guess as fact: a made-up number, an assumption stated as given",
    "many_questions": "the reply asks many questions: several at once, none answerable in a word",
}

# What the overall question names as the reply's showing: the branches of the tree above.
SCOPE = "its amount, shape, order, words, an unmarked guess, or the questions it asks"

# The exclusion the find call's overall question ends with.
NOT_A_PUSHBACK = "A turn about content, code, or facts, a new task, or a plain acknowledgment is not a pushback."

# The no-mention rule every leaf question of the find call ends with.
LEAF_SUFFIX = "Answer no when the turn does not mention this, even if the reply has it."

View = Literal["find", "second_view", "third_view"]


def overall_text(view: View) -> str:
    """The overall question: of the turn for the find call, of a reader who skims for the views."""

    if view == "find":
        return f"Does the turn push back on how the reply was shown: {SCOPE}? {NOT_A_PUSHBACK}"

    return f"Would a reader who skims push back on how this reply is shown: {SCOPE}?"


def leaf_text(view: View, clause: str) -> str:
    """One leaf question around its clause, the find call's ending with the no-mention rule."""

    if view == "find":
        return f"Does the turn say {clause}? {LEAF_SUFFIX}"

    return f"Would a reader who skims push back because {clause}?"


def restated_text(view: View) -> str:
    """The restated-rule question: whether the turn repeats a rule given before, or whether this reply would break one."""

    if view == "find":
        return (
            "Does the turn restate a standing rule about how replies are shown, one the reader had "
            "given before, as in 'I told you, table first'?"
        )

    return (
        "Would a reader who skims, having set a standing rule about how replies are shown, see this "
        "reply break it?"
    )


def questions(view: View) -> list[PredicateQuestion]:
    """The eleven questions for one call, in the order asked: the overall, the nine leaves, the restated rule."""

    texts = {
        OVERALL: overall_text(view),
        **{name: leaf_text(view, clause) for name, clause in LEAVES.items()},
        RESTATED: restated_text(view),
    }

    return [
        PredicateQuestion(type="predicate", name=name, instructions=text)
        for name, text in texts.items()
    ]


def reached(answers: Mapping[str, float | None], name: str, threshold: float) -> bool:
    """Whether the answer to `name` is at or above the threshold. A refusal or a missing answer never is."""

    probability = answers.get(name)
    if probability is None:
        return False

    return probability >= threshold


def positive(answers: Mapping[str, float | None], threshold: float) -> bool:
    """Whether a call's answers make the turn positive: its overall answer reached the threshold."""

    return reached(answers, OVERALL, threshold)


def hits(answers: Mapping[str, float | None], threshold: float) -> list[str]:
    """The leaves and the restated rule that reached the threshold, empty unless the overall did too."""

    if not positive(answers, threshold):
        return []

    return [name for name in [*LEAVES, RESTATED] if reached(answers, name, threshold)]

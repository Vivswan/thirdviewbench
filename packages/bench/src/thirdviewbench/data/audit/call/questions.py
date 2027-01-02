"""The questions, as data: the find call's first request, asked every turn, and its block request, asked once the overall reaches the block gate.

Every question goes out under a neutral wire name, so the model reads the question and not a name
that judges for it, and comes back under the readable name the record and the report keep. The
texts and the structure are a question set, one YAML file of QuestionSet's shape read by the
shared loader, thirdviewbench.readers.question_sets: the set of record a run asks under by
--questions, or a round's candidate of the same shape. The set says which questions the section
asks, which is the overall and which are the leaves; the wire names follow the file's order.
Every record and the run carry the sha256 of the set's file's bytes, not of its texts, so a
reformatted or reshaped file is another source.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from thirdviewbench.contracts.audit import Answered, Chosen, QuestionTexts
from thirdviewbench.contracts.classify import (
    Choice,
    ChoiceQuestion,
    PredicateQuestion,
    Question,
)
from thirdviewbench.contracts.questions import (
    BLOCK,
    BLOCK_QUESTIONS,
    FIX_AI,
    NONE_CLASS,
    NUMBER,
    OVERALL,
    TARGET,
    TARGET_SPAN,
    Measured,
    Name,
    Overall,
    QuestionSet,
)
from thirdviewbench.readers import question_sets
from thirdviewbench.readers.question_sets import SetSource, on_the_wire, question_of

# The wire's prefixes: the find call's questions q<n>, the block questions b<n>, b0 for the whole span and b<n> for block [n].
FIND_WIRE = "q"
BLOCK_WIRE = "b"

# The two block questions that go out as b<n>, the other questions of the find section numbered q<n> around them in the file's order.
NUMBERED_BY_BLOCK = (TARGET_SPAN, TARGET)


def wire_names(texts: QuestionSet) -> dict[str, str]:
    """The find section's questions by name to their names on the wire: q1.. in the file's order, the two block predicates apart."""

    find = [name for name in texts.find.questions if name not in NUMBERED_BY_BLOCK]

    return on_the_wire(FIND_WIRE, find)


@dataclass(frozen=True)
class QuestionSource(SetSource[QuestionSet]):
    """The question set a run asks under, as the shared loader read it from the file --questions names, with its wire names.

    Attributes:
        wires: each question's name on the wire, by the record's name.
        names: every wire name of the set back to the record's name.
    """

    texts: QuestionSet
    wires: Mapping[Name, Name] = field(init=False)
    names: Mapping[Name, Name] = field(init=False)

    def __post_init__(self) -> None:
        """Wire the set once, so every request and every answer maps without rebuilding the tables."""

        wires = wire_names(self.texts)
        object.__setattr__(self, "wires", wires)
        object.__setattr__(self, "names", {wire: name for name, wire in wires.items()})

    def readable(self, wire: str) -> str:
        """The record's name for a question as it went out on the wire: a find question mapped back, a block question by its number, any other name as it is."""

        if wire in self.names:
            return self.names[wire]

        if wire.startswith(BLOCK_WIRE) and wire[len(BLOCK_WIRE) :].isdigit():
            number = int(wire[len(BLOCK_WIRE) :])
            return TARGET_SPAN if number == 0 else f"{TARGET}_{number}"

        return wire


def wired(source: SetSource[QuestionSet]) -> QuestionSource:
    """The shared loader's reading of a set as the audit keeps it, its wire names built once."""

    return QuestionSource(source.texts, source.path, source.sha256)


class Shipped(NamedTuple):
    """A set's names, the closed set a line names a question or a class by: a stored name equal to one prints as the set's own, any other by its number."""

    questions: tuple[str, ...]
    classes: Mapping[str, tuple[str, ...]]


def names_of(texts: QuestionSet) -> Shipped:
    """The set's names, the closed set a line names a question or a class by: the report's overall row name, the set's question names, the choice questions among them, and the classes each choice question offers."""

    find = texts.find

    return Shipped(
        questions=(OVERALL, *find.questions, *find.choices),
        classes={name: tuple(classes) for name, classes in find.choices.items()},
    )


def question_source(path: Path) -> QuestionSource:
    """The question set of a --questions YAML file through the shared loader, wired.

    Raises:
        OSError: the file cannot be read.
        ValueError: the file is no .yaml file, the loader refuses it or it is outside the contract, named by the file and the problem's place and never by a text.
    """

    return wired(question_sets.read_set(path, QuestionSet))


def with_number(text: str, number: int) -> str:
    """A text asked once per block, with the block's number in its place."""

    return text.replace(NUMBER, str(number))


def first_questions(source: QuestionSource) -> list[Question]:
    """The find call's first request, asked every turn: every question of the find section but the block questions, in the file's order, the overall, the leaves and the helpers alike."""

    texts = source.texts.find

    return [
        question_of(name, source.wires[name], texts)
        for name in texts.questions
        if name not in BLOCK_QUESTIONS
    ]


def fix_question(
    blocks_before: int, blocks_after: int, source: QuestionSource
) -> ChoiceQuestion:
    """Which block after the turn is the first to show the thing redone, among the after span's numbers, or none."""

    described = source.texts.find.choices[FIX_AI]
    choices = [
        Choice(value=str(number), description=with_number(described[BLOCK], number))
        for number in range(blocks_before + 1, blocks_before + blocks_after + 1)
    ]
    choices.append(Choice(value=NONE_CLASS, description=described[NONE_CLASS]))

    return ChoiceQuestion(
        type="choice",
        name=source.wires[FIX_AI],
        instructions=source.texts.find.questions[FIX_AI],
        choices=choices,
    )


def block_questions(
    blocks_before: int, blocks_after: int, source: QuestionSource
) -> list[Question]:
    """The find call's block request, asked once the overall reaches the block gate: the whole-span question, one yes-or-no question per block of the span before the turn, and the fix question when a block follows the turn.

    The block questions are yes-or-no each, since the reader may push back on several blocks or
    on all of them, which a choice of one class cannot say. The fix question is a choice, since
    one block is the first to show the thing redone.
    """

    find = source.texts.find
    questions: list[Question] = [
        PredicateQuestion(
            type="predicate",
            name=f"{BLOCK_WIRE}0",
            instructions=find.questions[TARGET_SPAN],
        )
    ]
    questions.extend(
        PredicateQuestion(
            type="predicate",
            name=f"{BLOCK_WIRE}{number}",
            instructions=with_number(find.questions[TARGET], number),
        )
        for number in range(1, blocks_before + 1)
    )
    if blocks_after > 0:
        questions.append(fix_question(blocks_before, blocks_after, source))

    return questions


def text_length(questions: Sequence[Question]) -> int:
    """The characters of the questions' instructions and class descriptions, as sent."""

    return sum(
        len(question.instructions)
        + sum(
            len(choice.description)
            for choice in (question.choices if question.type == "choice" else [])
        )
        for question in questions
    )


def question_texts(source: QuestionSource) -> QuestionTexts:
    """The characters of the question texts asked under the set.

    The find call's are its first request, the block request of a unit with no block, the
    whole-span question, and the fix question's text with its class for no block. The per-block
    questions and the fix question's per-block classes, which are a unit's own, stay aside.
    """

    find = [*first_questions(source), *block_questions(0, 0, source)]
    fix = source.texts.find.questions[FIX_AI]
    none = source.texts.find.choices[FIX_AI][NONE_CLASS]

    return QuestionTexts(find=text_length(find) + len(fix) + len(none))


def overall_of(answers: Mapping[str, Answered], overall: Overall) -> float | None:
    """The probability a call puts on a pushback, as the set declares the overall: a yes-or-no question's probability, or a choice question's probability of the pushback class, whatever class it chose; None on a refusal or a question never asked."""

    answer = answers.get(overall.question)
    if overall.choice is None:
        return answer if isinstance(answer, float) else None

    # The class is among the probabilities whenever the record's version is the run's; a record of another set reads as refused.
    if isinstance(answer, Chosen):
        return answer.probabilities.get(overall.choice)

    return None


def chosen(answers: Mapping[str, Answered], name: str, threshold: float) -> str | None:
    """The class a choice question chose when its probability is at or above the threshold, None below it, on a refusal, or for a yes-or-no question."""

    answer = answers.get(name)
    if not isinstance(answer, Chosen):
        return None

    if answer.probabilities[answer.choice] < threshold:
        return None

    return answer.choice


def reached(answers: Mapping[str, Answered], name: str, threshold: float) -> bool:
    """Whether the answer to `name` is at or above the threshold: a yes-or-no question's probability, a choice question's chosen class. A refusal or a missing answer never is."""

    answer = answers.get(name)
    if isinstance(answer, Chosen):
        return chosen(answers, name, threshold) is not None

    return answer is not None and answer >= threshold


def positive(
    answers: Mapping[str, Answered], overall: Overall, threshold: float
) -> bool:
    """Whether a call's answers make the turn positive: its overall, as the set declares it, at or above the threshold. A refusal never is."""

    probability = overall_of(answers, overall)

    return probability is not None and probability >= threshold


def hits(
    answers: Mapping[str, Answered], measured: Measured, threshold: float
) -> list[str]:
    """The measured leaves that reached the threshold, empty unless the turn is positive."""

    if not positive(answers, measured.overall, threshold):
        return []

    return [name for name in measured.leaves if reached(answers, name, threshold)]

"""The question set the audit asks under, as data: the find call's one section, declaring its overall and its measured leaves.

The section says how its overall pushback probability is read, which yes-or-no questions it
measures as leaves, every question's text and every choice question's class descriptions. The
set of record and a round's candidate sets are YAML files of this shape, each named by the
sha256 of its bytes, so a proposer edits a copy of a real file and the baseline is the file
itself. A proposer may add, drop, split or reword
questions and classes: the contract holds only what the evaluator reads, the section's overall
and its leaves, and the find call's three block questions, asked once per block under the names
below. Every other question is a helper, asked and recorded and never scored.
"""

import re
from typing import Annotated, ClassVar, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    Reason,
    RuleError,
    SetContract,
    Text,
    listed,
)

# Where a text that is asked once per block takes the block's number.
NUMBER = "{number}"

# The fix question's class for a block after the turn, one per block in a request, carried once with the number's place in its description.
BLOCK = "block"

# The find call's block questions, by the names its section holds them under: whether the turn pushes back on the whole span, whether it pushes back on block [n], asked once per block before the turn, and which block after the turn first shows the fix.
TARGET_SPAN = "target_span"
TARGET = "target"
FIX_AI = "fix_ai"

# The three block questions together, asked in the find call's second request alone.
BLOCK_QUESTIONS = (TARGET_SPAN, TARGET, FIX_AI)

# The fix question's class for no block.
NONE_CLASS = "none"

# A question's or a class's name: a letter, then letters, digits, underscores or hyphens, so no name is blank, is __proto__, which the route refuses, or holds the "=" of the table's question=class rows.
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")

# How a name outside NAME is refused.
NAME_RULE = "a letter, then letters, digits, underscores or hyphens"

# A name as a field: the same shape, so a stored name is never free text; a line names it by a closed set's member or by its position.
Name = Annotated[str, Field(pattern=f"^{NAME.pattern}$"), TEXT_RULE]

# A class a choice question offers, as a field: a name, or a block's number for the fix question, whose classes are the blocks after the turn.
ClassName = Annotated[
    str, Field(pattern=f"^(?:{NAME.pattern}|[1-9][0-9]*)$"), TEXT_RULE
]

# The name the report keys a section's overall row under, which no question but a section's own overall yes-or-no question may take.
OVERALL = "pushback"

# The record's name for a block question's answer, target_<n>, which no question of the find section may take.
BLOCK_ANSWER = re.compile(rf"{TARGET}_\d+")

# The one section of a set, the find call's, which every table keyed by section holds.
Section = Literal["find"]


class Overall(Contract):
    """How a section's overall pushback probability is read: a yes-or-no question's probability of yes, or a choice question's probability of the one class that means pushback."""

    model_config = ConfigDict(extra="forbid")

    question: Name = Field(
        description="The question the overall is read from, by its name in the section."
    )
    choice: Name | None = Field(
        default=None,
        description="For a choice question, the class whose probability is the overall; None for a yes-or-no question.",
    )


class Measured(Contract):
    """What the evaluator reads of a section: its overall, and the yes-or-no questions it measures as leaves, each scored against the units file by name."""

    model_config = ConfigDict(extra="forbid")

    overall: Overall = Field(
        description="How the section's overall pushback probability is read."
    )
    leaves: list[Name] = Field(
        description="The measured leaves, by name, in the order the report lists them: yes-or-no questions of the section, each once, the overall question not among them."
    )


class SectionTexts(Contract):
    """What any section of any set carries: every question's text by name in the order asked, and each choice question's class descriptions."""

    model_config = ConfigDict(extra="forbid")

    questions: dict[Text, Text] = Field(
        description="The text of each question the section asks, by the record's name, in the order asked; a text asked with a value holds its place, {number} for the find call's per-block question."
    )
    choices: dict[Text, dict[Text, Text]] = Field(
        default_factory=dict,
        description="Per choice question of the section, the description of each class, by the class, in the order offered, two at least; a question not here is a yes-or-no question; the fix question's per-block class once, as block, holding {number}.",
    )


class QuestionSection(SectionTexts, Measured):
    """The section of the audit's set: what the evaluator reads of it, over the texts it carries."""

    def measured(self) -> Measured:
        """What the evaluator reads of the section, as the run record carries it."""

        return Measured(overall=self.overall, leaves=list(self.leaves))


class QuestionReason(Reason):
    """Every reason a question set is refused for, each one fixed sentence: the contract's closed vocabulary, which a RuleError carries and nothing else."""

    BLANK = "is blank"
    UNNUMBERED = f"holds no {NUMBER}, where the block's number goes"
    NOT_A_NAME = f"not a name of the form {NAME_RULE}"
    NO_SUCH_QUESTION = "names a question the section lacks"
    OVERALL_NAME_AS_CHOICE = f"names {OVERALL}, the report's name for the overall, which no choice question may take"
    TOO_FEW_CLASSES = "offers fewer than the route's two classes"
    OVERALL_IS_BLOCK = "names a block question, which the first request never asks"
    CLASS_OF_PREDICATE = "names a class of a yes-or-no question"
    NO_CLASS_OF_CHOICE = "names no class of a choice question"
    NO_SUCH_CLASS = "names a class the question lacks"
    LEAF_AGAIN = "names a leaf again"
    LEAF_IS_CHOICE = "names a choice question, where a leaf is a yes-or-no question"
    LEAF_IS_BLOCK = "names a block question, asked once the overall reaches the gate and never every turn"
    LEAF_IS_OVERALL = "names the overall question"
    NAMED_LIKE_BLOCK_ANSWER = (
        f"is named like a block answer, {TARGET}_<n>, the record's own"
    )
    OVERALL_NAME_AS_HELPER = f"is named {OVERALL}, the report's name for the overall, which only the section's overall question may take"
    NO_WHOLE_SPAN = f"misses {TARGET_SPAN}, the whole-span block question"
    NO_PER_BLOCK = f"misses {TARGET}, the per-block question"
    WHOLE_SPAN_AS_CHOICE = f"names {TARGET_SPAN}, a yes-or-no block question"
    PER_BLOCK_AS_CHOICE = f"names {TARGET}, a yes-or-no block question"
    NO_FIX = f"misses {FIX_AI}, the fix question"
    OTHER_FIX_CLASSES = f"offers other classes than {BLOCK} and {NONE_CLASS}"


listed(QuestionReason)


# A place in a set: parts of the path, field names, a mapping's keys and indices, which the renderer says by position.
Place = tuple[int | str, ...]


def question_place(section: str, name: str) -> Place:
    """Where a question sits: the section, its questions mapping, the key."""

    return (section, "questions", name)


def choice_place(section: str, name: str) -> Place:
    """Where a choice question sits: the section, its choices mapping, the key."""

    return (section, "choices", name)


def class_place(section: str, name: str, cls: str) -> Place:
    """Where a class sits: its choice question's place, then the class key."""

    return (section, "choices", name, cls)


def not_blank(where: Place, text: str) -> None:
    """Refuse a blank text at `where`, which the model would read as no question.

    Raises:
        RuleError: the text is empty or whitespace.
    """

    if text.strip() == "":
        raise RuleError(where, QuestionReason.BLANK)


def numbered(where: Place, text: str) -> None:
    """Refuse a text asked once per block that has no place for the block's number.

    Raises:
        RuleError: the text holds no NUMBER.
    """

    if NUMBER not in text:
        raise RuleError(where, QuestionReason.UNNUMBERED)


def texts_at(section: str, texts: SectionTexts) -> list[tuple[Place, str]]:
    """Every text of a section with its place in the file: each question's, then each choice question's class descriptions."""

    return [
        *(
            (question_place(section, name), text)
            for name, text in texts.questions.items()
        ),
        *(
            (class_place(section, name, cls), text)
            for name, classes in texts.choices.items()
            for cls, text in classes.items()
        ),
    ]


def key_places(section: str, texts: SectionTexts) -> list[tuple[Place, str]]:
    """Every key of a section's texts with its place: the questions', then the choices'."""

    return [
        *((question_place(section, name), name) for name in texts.questions),
        *((choice_place(section, name), name) for name in texts.choices),
    ]


def every_class_a_name(section: str, texts: SectionTexts) -> None:
    """Refuse a class key outside NAME by its place alone.

    Raises:
        RuleError: a class's key is outside NAME.
    """

    for name, classes in texts.choices.items():
        for cls in classes:
            if NAME.fullmatch(cls) is None:
                raise RuleError(
                    class_place(section, name, cls), QuestionReason.NOT_A_NAME
                )


def every_key_a_name(section: str, texts: SectionTexts) -> None:
    """Refuse a question's key, a choice question's key or a class's key outside NAME by its place alone, never by its text: what every section of any set holds, checked before any other check of it.

    Raises:
        RuleError: a key is outside NAME.
    """

    for where, name in key_places(section, texts):
        if NAME.fullmatch(name) is None:
            raise RuleError(where, QuestionReason.NOT_A_NAME)

    every_class_a_name(section, texts)


def every_name_a_name(section: Section, texts: QuestionSection) -> None:
    """Refuse a key or a name outside NAME by its place alone, never by its text: a text that slipped into a name's place, de-indented or aliased, would otherwise print whole.

    This runs before every other check of the section, so no later check meets a name that is no name.

    Raises:
        RuleError: a question's key, a choice question's key, a class's key, a leaf, or the overall's question or class is outside NAME.
    """

    named: list[tuple[Place, str]] = [
        *key_places(section, texts),
        *(
            ((section, "leaves", index), leaf)
            for index, leaf in enumerate(texts.leaves)
        ),
        ((section, "overall", "question"), texts.overall.question),
    ]
    if texts.overall.choice is not None:
        named.append(((section, "overall", "choice"), texts.overall.choice))

    for where, name in named:
        if NAME.fullmatch(name) is None:
            raise RuleError(where, QuestionReason.NOT_A_NAME)

    every_class_a_name(section, texts)


def choices_among_the_questions(
    section: str, texts: SectionTexts, reserved: str | None = None
) -> None:
    """Refuse a choice question the section never asks, one under the name `reserved`, the audit's name for the overall, or one offering fewer than two classes.

    Raises:
        RuleError: a key of choices is no question, or offers fewer than two classes.
    """

    for name, classes in texts.choices.items():
        where = choice_place(section, name)
        if name not in texts.questions:
            raise RuleError(where, QuestionReason.NO_SUCH_QUESTION)

        if reserved is not None and name == reserved:
            raise RuleError(where, QuestionReason.OVERALL_NAME_AS_CHOICE)

        if len(classes) < 2:
            raise RuleError(where, QuestionReason.TOO_FEW_CLASSES)


def overall_declared(section: Section, texts: QuestionSection) -> None:
    """Refuse an overall read from a question the section never asks or asks once per block, from a class its choice question never offers, or from a class of a yes-or-no question.

    Raises:
        RuleError: the overall names no first-request question of the section, or its class does not fit the question.
    """

    overall = texts.overall
    question_at: Place = (section, "overall", "question")
    choice_at: Place = (section, "overall", "choice")
    if overall.question not in texts.questions:
        raise RuleError(question_at, QuestionReason.NO_SUCH_QUESTION)

    if overall.question in BLOCK_QUESTIONS:
        raise RuleError(question_at, QuestionReason.OVERALL_IS_BLOCK)

    classes = texts.choices.get(overall.question)
    if classes is None:
        if overall.choice is not None:
            raise RuleError(choice_at, QuestionReason.CLASS_OF_PREDICATE)

        return

    if overall.choice is None:
        raise RuleError(choice_at, QuestionReason.NO_CLASS_OF_CHOICE)

    if overall.choice not in classes:
        raise RuleError(choice_at, QuestionReason.NO_SUCH_CLASS)


def leaves_declared(section: Section, texts: QuestionSection) -> None:
    """Refuse a leaf that names no yes-or-no question of the section asked every turn apart from the overall, and one named twice.

    Raises:
        RuleError: a leaf is outside the section's yes-or-no questions, a block question, repeats, or is the overall question.
    """

    seen: set[str] = set()
    for index, leaf in enumerate(texts.leaves):
        where: Place = (section, "leaves", index)
        if leaf in seen:
            raise RuleError(where, QuestionReason.LEAF_AGAIN)

        seen.add(leaf)
        if leaf not in texts.questions:
            raise RuleError(where, QuestionReason.NO_SUCH_QUESTION)

        if leaf in texts.choices:
            raise RuleError(where, QuestionReason.LEAF_IS_CHOICE)

        if leaf in BLOCK_QUESTIONS:
            raise RuleError(where, QuestionReason.LEAF_IS_BLOCK)

        if leaf == texts.overall.question:
            raise RuleError(where, QuestionReason.LEAF_IS_OVERALL)


def questions_named(section: Section, texts: QuestionSection) -> None:
    """Refuse a question named like a block question's answer, which the record keys as target_<n>, or one under the report's name for the overall that is not the section's overall yes-or-no question.

    Raises:
        RuleError: a question's name matches BLOCK_ANSWER, or is OVERALL apart from the overall.
    """

    for name in texts.questions:
        where = question_place(section, name)
        if BLOCK_ANSWER.fullmatch(name):
            raise RuleError(where, QuestionReason.NAMED_LIKE_BLOCK_ANSWER)

        if name == OVERALL and name != texts.overall.question:
            raise RuleError(where, QuestionReason.OVERALL_NAME_AS_HELPER)


def block_questions_of_the_find_call(texts: QuestionSection) -> None:
    """Refuse a find section without its three block questions in their shapes.

    The whole-span and the per-block yes-or-no questions, the latter holding the number's place,
    and the fix question offering the per-block class, with the place, and the class for no block.

    Raises:
        RuleError: a block question is missing or of another shape.
    """

    if TARGET_SPAN not in texts.questions:
        raise RuleError(("find", "questions"), QuestionReason.NO_WHOLE_SPAN)

    if TARGET not in texts.questions:
        raise RuleError(("find", "questions"), QuestionReason.NO_PER_BLOCK)

    if TARGET_SPAN in texts.choices:
        raise RuleError(
            choice_place("find", TARGET_SPAN), QuestionReason.WHOLE_SPAN_AS_CHOICE
        )

    if TARGET in texts.choices:
        raise RuleError(
            choice_place("find", TARGET), QuestionReason.PER_BLOCK_AS_CHOICE
        )

    numbered(question_place("find", TARGET), texts.questions[TARGET])
    fix = texts.choices.get(FIX_AI)
    if fix is None:
        raise RuleError(("find", "choices"), QuestionReason.NO_FIX)

    if set(fix) != {BLOCK, NONE_CLASS}:
        raise RuleError(choice_place("find", FIX_AI), QuestionReason.OTHER_FIX_CLASSES)

    numbered(class_place("find", FIX_AI, BLOCK), fix[BLOCK])


class QuestionSet(SetContract):
    """The find call's section, the shape of the audit's set of record and of a round's candidate."""

    model_config = ConfigDict(extra="forbid")

    what: ClassVar[str] = "a question set"

    find: QuestionSection = Field(
        description="The find call's section: its first request's questions in order, and the three block questions of its second."
    )

    def sections(self) -> dict[Section, QuestionSection]:
        """The set's one section by name, the shape every table keyed by section is built from."""

        return {"find": self.find}

    def measured(self) -> dict[Section, Measured]:
        """What the evaluator reads of the section, as the run record carries it."""

        return {name: texts.measured() for name, texts in self.sections().items()}

    @model_validator(mode="after")
    def the_sections_declare_what_they_ask(self) -> Self:
        """Refuse a section whose declarations do not fit its questions, or a blank text, which the schema cannot say.

        Every name is a name, said by its place alone, before any message prints one; then the
        choice questions name questions of the section with two classes at least, the overall
        and the leaves name first-request questions of the right shape, no question is named
        like a block answer or under the overall's name apart from the overall, and the find
        call holds its block questions in their shapes.
        """

        for section, texts in self.sections().items():
            every_name_a_name(section, texts)
            choices_among_the_questions(section, texts, reserved=OVERALL)
            overall_declared(section, texts)
            questions_named(section, texts)
            leaves_declared(section, texts)
            for where, text in texts_at(section, texts):
                not_blank(where, text)

        block_questions_of_the_find_call(self.find)

        return self

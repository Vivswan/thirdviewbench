"""The graders' questions as data: the judge template and every grader's questions in three sections, skim, facts and checklist, one YAML file, prompts/graders.yaml at the repository root, every text asked under both modalities.

A run asks under that file without --questions; `grade --questions FILE` asks a file of the same
shape; both are read by the shared loader, thirdviewbench.readers.question_sets, into this model.
The set says which questions each grader asks and which are choices with which classes, as the
audit's set does; every question goes out under a neutral wire name, so the model reads the
question and not a name that judges for it, and comes back under the readable name the vote
keeps. Every vote carries the sha256 of the set's file's bytes, not of its texts, so a
reformatted file is another source. No text names a modality: one set of words goes to a judge
that sees the reply and to one that reads it, so the modality is the one difference.
"""

import re
from typing import ClassVar, Final, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from thirdviewbench.contracts.questions import (
    Place,
    SectionTexts,
    choices_among_the_questions,
    class_place,
    every_key_a_name,
    not_blank,
    question_place,
    texts_at,
)
from thirdviewbench.contracts.refusal import RuleError, SetContract
from thirdviewbench.contracts.votes import GRADERS, Grader, GraderSetReason
from thirdviewbench.readers import question_sets
from thirdviewbench.readers.question_sets import SetSource, filled, on_the_wire

# The repository's graders file, by its name under prompts/.
FILE: Final = "graders.yaml"

# The wire's prefix per grader: a question goes out as the prefix and its place in the section, s1.., f1.., c1...
PREFIX: dict[Grader, str] = {"skim": "s", "facts": "f", "checklist": "c"}

# The place each value takes in a text asked with it.
READER = "reader"
QUERY = "query"
FACT = "fact"
LINE = "line"

# The words that name one modality, each form spelled out so a word that merely begins with one, textbook, passes: no text or class name may hold one, since each is asked under both modalities.
MODALITY_WORDS = (
    "image",
    "images",
    "screenshot",
    "screenshots",
    "attach",
    "attached",
    "attaching",
    "attachment",
    "attachments",
    "render",
    "rendered",
    "rendering",
    "renders",
    "shown",
    "text",
    "texts",
    "textual",
)

# A modality word standing alone, no letter or digit code point of any script on either side, so Markdown emphasis, _image_, hides none and a longer word, preimage, passes; a combining mark is no letter, so an accent written as one bounds a word.
MODALITY_WORD = re.compile(
    rf"(?<![^\W_])(?:{'|'.join(MODALITY_WORDS)})(?![^\W_])", re.IGNORECASE
)


def holds(where: Place, text: str, name: str, reason: GraderSetReason) -> None:
    """Refuse a text asked with a value that has no place for it, by its place and the reason alone.

    Raises:
        RuleError: the text holds no {name}.
    """

    if f"{{{name}}}" not in text:
        raise RuleError(where, reason)


def modality_free(where: Place, text: str) -> None:
    """Refuse a text, or a class name, that names a modality, by its place and the reason alone.

    Raises:
        RuleError: the text holds a word of MODALITY_WORD.
    """

    if MODALITY_WORD.search(text) is not None:
        raise RuleError(where, GraderSetReason.NAMES_A_MODALITY)


class Template(BaseModel):
    """What a request opens with: the reader line, the query line when the run has a query, and the frame line the reply, or the pair, follows, the same words under both modalities."""

    model_config = ConfigDict(extra="forbid")

    reader: str = Field(
        description="The reader line, holding {reader} where the profile's reader goes."
    )
    query: str = Field(
        description="The query line, holding {query} where the reader's request goes; skim and the facts grader carry it always, the checklist when the run has a query."
    )
    one: str = Field(
        description="The frame line one reply follows: as the images attached under the image modality, as its Markdown after the line under the text modality; it names neither."
    )
    pair: str = Field(
        description="The frame line a pair follows, reply A then reply B: as the images attached in that order under the image modality, as the two texts labelled after the line under the text modality; it names neither."
    )


class GraderSet(SetContract):
    """The texts of the judge template and of every grader's questions, the skim, facts and checklist sections, each declaring its questions and choices: prompts/graders.yaml's shape."""

    model_config = ConfigDict(extra="forbid")

    what: ClassVar[str] = "a graders' question set"

    template: Template = Field(description="What every request opens with.")
    skim: SectionTexts = Field(
        description="Skim's questions, asked of the pair under each order, and the classes of its choices."
    )
    facts: SectionTexts = Field(
        description="The facts grader's questions, asked of each fact, each holding {fact} where the fact goes."
    )
    checklist: SectionTexts = Field(
        description="The checklist's questions, asked of each check line, each holding {line} where the line goes."
    )

    def sections(self) -> dict[Grader, SectionTexts]:
        """The set's texts by grader."""

        return {"skim": self.skim, "facts": self.facts, "checklist": self.checklist}

    @model_validator(mode="after")
    def the_sections_declare_what_they_ask(self) -> Self:
        """Refuse a section asking nothing, a choice over no question of its section or under two classes, a name that is no name, a blank text, or a text with no place for what it is asked with, which the schema cannot say.

        A text or a class name naming a modality is refused too: the judge reads both under
        either modality.
        """

        for grader, texts in self.sections().items():
            if not texts.questions:
                raise RuleError((grader, "questions"), GraderSetReason.ASKS_NOTHING)

            every_key_a_name(grader, texts)
            choices_among_the_questions(grader, texts)
            for where, text in texts_at(grader, texts):
                not_blank(where, text)
                modality_free(where, text)
            # The judge reads a class's name beside its description, so a name is held to the same words.
            for name, classes in texts.choices.items():
                for cls in classes:
                    modality_free(class_place(grader, name, cls), cls)

        template = self.template.model_dump()
        for field, text in template.items():
            not_blank(("template", field), text)
            modality_free(("template", field), text)

        holds(
            ("template", READER),
            template[READER],
            READER,
            GraderSetReason.NO_READER_PLACE,
        )
        holds(
            ("template", QUERY), template[QUERY], QUERY, GraderSetReason.NO_QUERY_PLACE
        )
        for name, text in self.facts.questions.items():
            holds(
                question_place("facts", name), text, FACT, GraderSetReason.NO_FACT_PLACE
            )
        for name, text in self.checklist.questions.items():
            holds(
                question_place("checklist", name),
                text,
                LINE,
                GraderSetReason.NO_LINE_PLACE,
            )

        return self


def shipped() -> SetSource[GraderSet]:
    """The repository's graders file, the set a run asks under without --questions, read through the shared loader.

    Raises:
        ValueError: the file is missing, refused by the loader or outside the contract, named by its place under the repository.
    """

    return question_sets.shipped(FILE, GraderSet)


def wire_names(texts: GraderSet) -> dict[Grader, dict[str, str]]:
    """Each grader's questions by name to their names on the wire: the grader's prefix and the question's place in the file's order, from one."""

    return {
        grader: on_the_wire(PREFIX[grader], texts.sections()[grader].questions)
        for grader in GRADERS
    }


def reader_line(texts: GraderSet, reader: str) -> str:
    """The line every request opens with: the template's reader line with the profile's reader in its place."""

    return filled(texts.template.reader, reader=reader)


def query_line(texts: GraderSet, query: str) -> str:
    """The line a request carries after the reader line when the run has a query: the template's query line with the reader's request in its place."""

    return filled(texts.template.query, query=query)

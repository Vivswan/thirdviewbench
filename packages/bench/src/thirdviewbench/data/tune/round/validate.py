"""Candidate validation on a proposer's output.

The overall is read from the question and class the loop froze, or the candidate is refused
by the name it was given before a check runs; then every leaf of the loop's vocabulary maps
to an active question, the vocabulary's auxiliary questions keep the baseline's
text, and every place added, changed or deleted carries the brief's support, two distinct Tune
sessions with one from Tune_random, each a session the bundle issued under its stratum and in
error on the find section's rows.
"""

from collections.abc import Mapping, Sequence

from thirdviewbench.contracts.questions import Overall
from thirdviewbench.contracts.refusal import Place
from thirdviewbench.contracts.tune.brief import (
    Check,
    ClauseTag,
    ErrorTable,
    Problem,
    Tags,
    Validation,
)
from thirdviewbench.contracts.tune.inputs import Auxiliary, CandidateFile, FileRecord
from thirdviewbench.contracts.tune.loop import Loop
from thirdviewbench.contracts.tune.words import CheckName
from thirdviewbench.data.tune.constants import (
    FIND,
    SECTIONS,
    TAG_RANDOM,
    TAG_SESSIONS,
    VALIDATION_CHECKS,
    VIEWS_OF,
    Section,
    Stratum,
)
from thirdviewbench.data.tune.shapes import QuestionSetFile, SectionTexts
from thirdviewbench.data.tune.util import now

# The three checks by name, in the record's order.
LEAVES_ACTIVE, AUXILIARY, TAGGED = VALIDATION_CHECKS

# The place of the find section's overall declaration, whose question or class a change must tag like a text.
OVERALL_PLACE = "overall"

# What each fault says, the problem's positions before it: the fixed sentences of the contract's ValidationFault.
LEAF_UNMAPPED = "a canonical leaf is not measured or not asked as a yes-or-no question"
TEXT_CHANGED = "an auxiliary question's text changed"
CLASSES_CHANGED = "an auxiliary question's classes changed"
NO_TAGS = "no tags"
UNISSUED = "a session the bundle did not issue"
NOT_IN_ERROR = "a session in no error row of the section"
FEW_SESSIONS = "fewer distinct sessions in error than the floor"
FEW_RANDOM = "fewer from Tune_random than the floor"
UNPROPOSED = "a clause the bundle did not propose"


def dotted(*parts: str) -> str:
    """A place's key from its parts, joined by dots: the set's own keys, which name a clause and never a line."""

    return ".".join(parts)


def places_of(section: Section, texts: SectionTexts) -> dict[str, str]:
    """Every place of the find section by name: its overall declaration, each question's text, and each choice question's class descriptions.

    A place is the key a Tags record's clause names, built from the set's own keys by joins, never
    a line.
    """

    places = {
        dotted(section, OVERALL_PLACE): "=".join(
            (texts.overall_question, texts.overall_choice or "")
        )
    }
    places.update(
        {
            dotted(section, "questions", name): text
            for name, text in texts.questions.items()
        }
    )
    for name, classes in texts.choices.items():
        for cls, text in classes.items():
            places[dotted(section, "choices", name, cls)] = text

    return places


def changed_places(
    baseline: QuestionSetFile, candidate: QuestionSetFile, section: Section
) -> list[str]:
    """The find section's places the candidate added, changed or deleted: the candidate's in its order, then the baseline's it no longer has."""

    before = places_of(section, baseline.sections[section])
    after = places_of(section, candidate.sections[section])
    changed = [place for place, text in after.items() if before.get(place) != text]
    changed.extend(place for place in before if place not in after)

    return changed


def check_of(name: CheckName, problems: Sequence[Problem]) -> Check:
    """A check by its name and the problems it found: it holds when there are none."""

    return Check(name=name, holds=not problems, problems=list(problems))


def require_frozen_overall(
    candidate: QuestionSetFile, overall: Overall, given: Place
) -> None:
    """Refuse a candidate reading the overall from another question or class than the loop froze: the overall's name and class are the vocabulary's, its text alone a candidate's to change.

    Args:
        candidate: the candidate set, read whole.
        overall: the loop's frozen overall.
        given: the candidate file as the argument named it, before any resolution.

    Raises:
        ValueError: the candidate's overall declaration is not the frozen one, by the given name and the place.
    """

    texts = candidate.sections[FIND]
    if (texts.overall_question, texts.overall_choice) != (
        overall.question,
        overall.choice,
    ):
        raise ValueError(
            f"{given}: find.overall: is not the loop's frozen overall question and class"
        )


def leaves_check(candidate: QuestionSetFile, leaves: Sequence[str]) -> Check:
    """Every leaf of the loop's vocabulary, `leaves`, is measured and maps to a yes-or-no question the find section asks: a problem names a leaf by its position among the vocabulary's leaves."""

    problems = [
        Problem(position=number, fault=LEAF_UNMAPPED)
        for section in SECTIONS
        for texts in [candidate.sections[section]]
        for number, leaf in enumerate(leaves, 1)
        if leaf not in texts.leaves
        or leaf not in texts.questions
        or leaf in texts.choices
    ]

    return check_of(LEAVES_ACTIVE, problems)


def auxiliary_check(
    baseline: QuestionSetFile, candidate: QuestionSetFile, auxiliary: Auxiliary
) -> Check:
    """The vocabulary's auxiliary questions and their classes keep the baseline's text: a problem names a question by its position among the auxiliary questions, or a choice question by its position among the auxiliary choices."""

    before = baseline.sections["find"]
    after = candidate.sections["find"]
    problems = [
        Problem(position=number, fault=TEXT_CHANGED)
        for number, name in enumerate(auxiliary.questions, 1)
        if after.questions.get(name) != before.questions.get(name)
    ]
    problems.extend(
        Problem(position=number, fault=CLASSES_CHANGED)
        for number, name in enumerate(auxiliary.choices, 1)
        if after.choices.get(name) != before.choices.get(name)
    )

    return check_of(AUXILIARY, problems)


def error_sessions(table: ErrorTable, section: Section) -> dict[Stratum, set[str]]:
    """Per stratum, the anonymized sessions in error on the find section's rows: a false or a missed entry of any of them."""

    sessions: dict[Stratum, set[str]] = {"random": set(), "keyword": set()}
    for row in table.rows:
        if row.view not in VIEWS_OF[section]:
            continue

        for entry in [*row.false, *row.missed]:
            sessions[entry.stratum].add(entry.session)

    return sessions


def tag_problems(
    position: int,
    clause: Sequence[ClauseTag],
    issued: Mapping[Stratum, set[str]],
    in_error: Mapping[Stratum, set[str]],
) -> list[Problem]:
    """What is wrong with one clause's tags, by the clause's position in the Tags record and the tag's in the clause, nothing of the record's text.

    A session the bundle never issued under that stratum, one not in error on the find section,
    or, over the tags that pass both, too few distinct sessions or too few from random.
    """

    problems = []
    counted = []
    for number, tag in enumerate(clause, 1):
        if tag.session not in issued.get(tag.stratum, set()):
            problems.append(Problem(position=position, tag=number, fault=UNISSUED))
        elif tag.session not in in_error.get(tag.stratum, set()):
            problems.append(Problem(position=position, tag=number, fault=NOT_IN_ERROR))
        else:
            counted.append(tag)

    sessions = {tag.session for tag in counted}
    random = {tag.session for tag in counted if tag.stratum == "random"}
    if len(sessions) < TAG_SESSIONS:
        problems.append(Problem(position=position, fault=FEW_SESSIONS))

    if len(random) < TAG_RANDOM:
        problems.append(Problem(position=position, fault=FEW_RANDOM))

    return problems


def tags_check(
    baseline: QuestionSetFile,
    candidate: QuestionSetFile,
    section: Section,
    tags: Tags,
    table: ErrorTable,
) -> Check:
    """Every added, changed or deleted place of the find section carries TAG_SESSIONS distinct Tune session tags, TAG_RANDOM of them from Tune_random.

    Each tag is a session the bundle issued under its stratum and in error on the find section. A
    tag on a place that did not change is a problem too. A problem names a changed place by its
    position among the changes, a clause by its position in the Tags record and a tag by its
    position in the clause, never the records' text.
    """

    changed = changed_places(baseline, candidate, section)
    issued = {stratum: set(sessions) for stratum, sessions in table.issued.items()}
    in_error = error_sessions(table, section)
    positions = {place: number for number, place in enumerate(tags.clauses, 1)}
    problems = []
    for number, place in enumerate(changed, 1):
        clause = tags.clauses.get(place)
        if not clause:
            problems.append(Problem(position=number, fault=NO_TAGS))
            continue

        problems.extend(tag_problems(positions[place], clause, issued, in_error))

    problems.extend(
        Problem(position=positions[place], fault=UNPROPOSED)
        for place in tags.clauses
        if place not in changed
    )

    return check_of(TAGGED, problems)


def problem_words(check: Check, problem: Problem) -> str:
    """One problem as a line says it: its positions, each named for what it counts under the check, then the fault."""

    if problem.position is None:
        return problem.fault

    if check.name == LEAVES_ACTIVE:
        counted = "leaf"
    elif check.name == AUXILIARY:
        counted = "question" if problem.fault == TEXT_CHANGED else "choice question"
    elif problem.fault == NO_TAGS:
        counted = "change"
    else:
        counted = "clause"

    tag = "" if problem.tag is None else f", tag {problem.tag}"

    return f"{counted} {problem.position}{tag}: {problem.fault}"


def validation_of(
    section: Section,
    round_number: int,
    sets: Mapping[str, QuestionSetFile],
    tags: Tags,
    table: ErrorTable,
    loop: Loop,
    files: Mapping[str, CandidateFile],
    pinned: Mapping[str, FileRecord],
) -> Validation:
    """Every check of the candidate against the baseline and its tags, for the find section in one round.

    Args:
        section: the find section, which the proposer was asked to change.
        round_number: the round the bundle was written for.
        sets: the baseline, the set the proposer was given, and the candidate, its output, by those names.
        tags: the proposer's tags per changed place.
        table: the bundle's error table, whose issued sessions and error rows the tags are held to.
        loop: the loop, for its id and its vocabulary, whose leaves a candidate keeps active and whose auxiliary questions it keeps the baseline's text of; the candidate's overall was held to the vocabulary's by require_frozen_overall before.
        files: the candidate and the baseline files, by those names.
        pinned: the bundle record and its error table, by those names, each by path and sha256.
    """

    baseline = sets["baseline"]
    candidate = sets["candidate"]
    checks: Sequence[Check] = [
        leaves_check(candidate, loop.vocabulary.leaves),
        auxiliary_check(baseline, candidate, loop.vocabulary.auxiliary),
        tags_check(baseline, candidate, section, tags, table),
    ]

    return Validation(
        loop=loop.id,
        round=round_number,
        section=section,
        written_at=now(),
        candidate=files["candidate"],
        baseline=files["baseline"],
        bundle=pinned["bundle"],
        error_table=pinned["error_table"],
        checks=list(checks),
        valid=all(check.holds for check in checks),
    )

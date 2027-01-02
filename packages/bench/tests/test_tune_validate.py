"""Candidate validation.

Derived from the baseline, every leaf of the loop's vocabulary active, the auxiliary texts kept,
and every added, changed or deleted place, the overall declaration among them, tagged by two
distinct sessions the bundle issued under their stratum and in error, one from random, with no
tag on an unchanged place.
"""

import pytest
from helpers.tune import (
    LEAVES,
    candidate_file,
    check_stub,
    loop_stub,
    question_set,
    set_of,
    truths_of,
)

from thirdviewbench.contracts.refusal import RefusalError, file_place
from thirdviewbench.contracts.tune.brief import (
    Check,
    ClauseTag,
    ErrorEntry,
    ErrorRow,
    ErrorTable,
    Problem,
    Tags,
    Validation,
)
from thirdviewbench.contracts.tune.inputs import FileRecord
from thirdviewbench.data.tune.constants import (
    FIND,
    SESSION_HASH_LENGTH,
    VALIDATION_CHECKS,
    Stratum,
)
from thirdviewbench.data.tune.round.validate import (
    changed_places,
    problem_words,
    require_frozen_overall,
    validation_of,
)
from thirdviewbench.data.tune.shapes import QuestionSetFile
from thirdviewbench.data.tune.util import sha256_of_text

BASELINE = set_of(question_set())
LOOP = loop_stub(truths_of(8))
FILES = {
    "candidate": candidate_file("candidate"),
    "baseline": candidate_file("baseline"),
}
PINNED = {
    "bundle": FileRecord(path="bundle/bundle.json", sha256="ab" * 32),
    "error_table": FileRecord(path="bundle/error_table.json", sha256="cd" * 32),
}

# The anonymized sessions the tests tag with, by a short handle: each twelve hex digits as the brief spells one.
SESSIONS = {
    handle: sha256_of_text(handle)[:SESSION_HASH_LENGTH]
    for handle in ("r1", "r2", "r3", "k1", "k2")
}

# The bundle's table: r1 and r2 (random) and k1 (keyword) are in error; r3 and k2 are issued but in no error row.
TABLE = ErrorTable(
    threshold=0.5,
    rows=[
        ErrorRow(
            view=FIND,
            question="pushback",
            positives=3,
            false=[ErrorEntry(session=SESSIONS["r1"], stratum="random")],
            missed=[
                ErrorEntry(session=SESSIONS["k1"], stratum="keyword"),
                ErrorEntry(session=SESSIONS["r2"], stratum="random"),
            ],
            unanswered=0,
        )
    ],
    issued={
        "random": [SESSIONS["r1"], SESSIONS["r2"], SESSIONS["r3"]],
        "keyword": [SESSIONS["k1"], SESSIONS["k2"]],
    },
)


def tagged(*pairs: tuple[str, Stratum]) -> list[ClauseTag]:
    """Tags from (session handle, stratum) pairs, each session as the brief spells it."""

    return [
        ClauseTag(session=SESSIONS[session], stratum=stratum)
        for session, stratum in pairs
    ]


def checks_of(candidate: QuestionSetFile, tags: Tags) -> dict[str, tuple[bool, str]]:
    """The validation's checks by name: whether each holds, and its problems as the validate command prints them, joined by semicolons."""

    validation = validation_of(
        FIND,
        1,
        {"baseline": BASELINE, "candidate": candidate},
        tags,
        TABLE,
        LOOP,
        FILES,
        PINNED,
    )

    return {
        check.name: (
            check.holds,
            "; ".join(problem_words(check, problem) for problem in check.problems),
        )
        for check in validation.checks
    }


def test_changed_places_are_the_texts_added_changed_or_deleted_and_the_overall_declaration() -> (
    None
):
    """A reworded question, a new question, a changed class description, a deleted helper question, a deleted class and a changed overall class each count; an unchanged text does not."""

    content = question_set(
        find__questions__too_long="Is the block too long?",
    )
    content[FIND]["questions"]["helper"] = "A new helper question."
    content[FIND]["choices"]["object"]["none"] = "Nothing at all."
    del content[FIND]["questions"]["fixed_after"]
    del content[FIND]["choices"]["fixed_after"]
    content[FIND]["overall"]["choice"] = "artifact"

    assert changed_places(BASELINE, set_of(content), FIND) == [
        "find.overall",
        "find.questions.too_long",
        "find.questions.helper",
        "find.choices.object.none",
        "find.questions.fixed_after",
        "find.choices.fixed_after.yes",
        "find.choices.fixed_after.partial",
        "find.choices.fixed_after.ack",
        "find.choices.fixed_after.no",
        "find.choices.fixed_after.n-a",
    ]
    assert changed_places(BASELINE, BASELINE, FIND) == []


def test_tags_count_only_issued_sessions_under_their_stratum_that_are_in_error() -> (
    None
):
    """Two distinct in-error sessions with one from random hold; a session issued under the other stratum, issued but in no error row, or never issued does not count, the shortfall said by the clause's and the tag's positions, never the session."""

    content = question_set(
        find__questions__too_long="Is the block too long?",
    )
    candidate = set_of(content)
    place = "find.questions.too_long"

    good = checks_of(
        candidate, Tags(clauses={place: tagged(("r1", "random"), ("k1", "keyword"))})
    )
    two_random = checks_of(
        candidate, Tags(clauses={place: tagged(("r1", "random"), ("r2", "random"))})
    )
    wrong_stratum = checks_of(
        candidate, Tags(clauses={place: tagged(("r1", "random"), ("r2", "keyword"))})
    )
    not_in_error = checks_of(
        candidate, Tags(clauses={place: tagged(("r1", "random"), ("r3", "random"))})
    )
    keyword_issued = checks_of(
        candidate, Tags(clauses={place: tagged(("r1", "random"), ("k2", "keyword"))})
    )
    repeated = checks_of(
        candidate, Tags(clauses={place: tagged(("r1", "random"), ("r1", "random"))})
    )
    untagged = checks_of(candidate, Tags(clauses={}))

    assert good["changed places tagged"] == (True, "")
    assert two_random["changed places tagged"] == (True, "")
    assert wrong_stratum["changed places tagged"] == (
        False,
        (
            "clause 1, tag 2: a session the bundle did not issue; "
            "clause 1: fewer distinct sessions in error than the floor"
        ),
    )
    assert not_in_error["changed places tagged"] == (
        False,
        (
            "clause 1, tag 2: a session in no error row of the section; "
            "clause 1: fewer distinct sessions in error than the floor"
        ),
    )
    assert keyword_issued["changed places tagged"] == (
        False,
        (
            "clause 1, tag 2: a session in no error row of the section; "
            "clause 1: fewer distinct sessions in error than the floor"
        ),
    )
    assert repeated["changed places tagged"] == (
        False,
        "clause 1: fewer distinct sessions in error than the floor",
    )
    assert untagged["changed places tagged"] == (False, "change 1: no tags")
    for detail in (
        wrong_stratum["changed places tagged"][1],
        not_in_error["changed places tagged"][1],
        keyword_issued["changed places tagged"][1],
    ):
        assert place not in detail
        assert not any(SESSIONS[handle] in detail for handle in ("r2", "r3", "k2"))


def test_a_tag_on_an_unchanged_place_and_a_keyword_only_clause_are_problems() -> None:
    """A tag claims support for a change; on an unchanged place it is refused; two keyword sessions lack the one from random."""

    content = question_set(
        find__questions__too_long="Is the block too long?",
    )
    candidate = set_of(content)
    place = "find.questions.too_long"

    stray = checks_of(
        candidate,
        Tags(
            clauses={
                place: tagged(("r1", "random"), ("k1", "keyword")),
                "find.questions.said_twice": tagged(("r1", "random")),
            }
        ),
    )
    keyword_only = checks_of(
        candidate, Tags(clauses={place: tagged(("k1", "keyword"), ("k1", "keyword"))})
    )

    assert stray["changed places tagged"] == (
        False,
        "clause 2: a clause the bundle did not propose",
    )
    assert keyword_only["changed places tagged"] == (
        False,
        (
            "clause 1: fewer distinct sessions in error than the floor; "
            "clause 1: fewer from Tune_random than the floor"
        ),
    )


def test_a_deleted_class_needs_tags() -> None:
    """Dropping a class of the object question is a change like a text's; moving the overall is no change but a refusal, the frozen overall's own pin."""

    content = question_set()
    del content[FIND]["choices"]["object"]["artifact"]

    checks = checks_of(set_of(content), Tags(clauses={}))

    assert checks["changed places tagged"] == (False, "change 1: no tags")


def test_a_candidate_changing_the_overalls_class_or_question_is_refused_by_place() -> (
    None
):
    """The overall's name and class are the loop's frozen vocabulary's, its text a candidate's to change.

    A candidate moving the class to artifact, or reading the overall from another question, is
    refused by the name the argument gave and the place before a check runs; one rewording the
    overall's text passes and reaches the checks.
    """

    moved = question_set()
    moved[FIND]["overall"]["choice"] = "artifact"
    renamed = question_set()
    renamed[FIND]["overall"] = {"question": "fixed_after", "choice": "yes"}
    reworded = question_set(
        find__questions__object="Which thing does reader 1 push back on?",
    )

    for content in (moved, renamed):
        with pytest.raises(
            ValueError,
            match=r"^given\.yaml: find\.overall: is not the loop's frozen overall question and class$",
        ):
            require_frozen_overall(
                set_of(content), LOOP.vocabulary.overall, file_place("given.yaml")
            )
    require_frozen_overall(
        set_of(reworded), LOOP.vocabulary.overall, file_place("given.yaml")
    )
    assert checks_of(set_of(reworded), Tags(clauses={}))["changed places tagged"] == (
        False,
        "change 1: no tags",
    )


def test_a_dropped_or_unmeasured_canonical_leaf_fails() -> None:
    """Every leaf of the loop's vocabulary maps to an active yes-or-no question: the nine of the pushback and restated_rule."""

    dropped = question_set()
    del dropped[FIND]["questions"]["in_pieces"]
    dropped[FIND]["leaves"].remove("in_pieces")
    unmeasured = question_set()
    unmeasured[FIND]["leaves"].remove("restated_rule")

    in_pieces = LEAVES.index("in_pieces") + 1
    restated = LEAVES.index("restated_rule") + 1
    unmapped = "a canonical leaf is not measured or not asked as a yes-or-no question"

    assert checks_of(set_of(dropped), Tags(clauses={}))["canonical leaves active"] == (
        False,
        f"leaf {in_pieces}: {unmapped}",
    )
    assert checks_of(set_of(unmeasured), Tags(clauses={}))[
        "canonical leaves active"
    ] == (False, f"leaf {restated}: {unmapped}")


def test_a_changed_auxiliary_text_fails() -> None:
    """fixed_after, target_span, target and fix_ai and their classes keep the baseline's text."""

    content = question_set(
        find__questions__target="Is block [{number}] the one?",
    )
    content[FIND]["choices"]["fix_ai"]["none"] = "None of them."

    assert checks_of(set_of(content), Tags(clauses={}))["auxiliary texts kept"] == (
        False,
        (
            "question 3: an auxiliary question's text changed; "
            "choice question 2: an auxiliary question's classes changed"
        ),
    )


def test_the_validation_record_carries_the_loop_the_files_and_the_bundle() -> None:
    """The gate and the log later match the record to the loop, the round, the section, the candidate and the incumbent by sha256, and to the bundle and the error table the proposer read."""

    validation = validation_of(
        FIND,
        3,
        {
            "baseline": BASELINE,
            "candidate": set_of(question_set()),
        },
        Tags(clauses={}),
        TABLE,
        LOOP,
        FILES,
        PINNED,
    )

    assert validation.valid
    assert validation.loop == LOOP.id
    assert validation.round == 3
    assert validation.section == FIND
    assert validation.candidate == FILES["candidate"]
    assert validation.bundle == PINNED["bundle"]
    assert validation.error_table == PINNED["error_table"]
    assert [check.name for check in validation.checks] == list(VALIDATION_CHECKS)


def test_a_validation_whose_bit_disagrees_with_its_checks_is_refused_at_read() -> None:
    """Codex's edited bit and dropped check: valid is every one of the three checks holding and nothing else, so a record saying valid with a failing check, and one short of a check, are each refused by the model."""

    def record(checks: list[Check]) -> Validation:
        return Validation(
            loop="cd" * 32,
            round=1,
            section=FIND,
            written_at="2026-01-01T00:00:00+00:00",
            candidate=FILES["candidate"],
            baseline=FILES["baseline"],
            bundle=PINNED["bundle"],
            error_table=PINNED["error_table"],
            checks=checks,
            valid=True,
        )

    holding = [Check(name=name, holds=True, problems=[]) for name in VALIDATION_CHECKS]
    assert record(holding).valid

    with pytest.raises(ValueError, match="is not what the checks give"):
        record([*holding[:-1], check_stub(VALIDATION_CHECKS[-1], holds=False)])
    with pytest.raises(
        ValueError, match="are not the three checks in order, each once"
    ):
        record(holding[:-1])
    with pytest.raises(
        ValueError, match="are not the three checks in order, each once"
    ):
        record([holding[1], holding[0], *holding[2:]])


@pytest.mark.parametrize(
    ("holds", "problems", "refusal"),
    [
        (True, [Problem(fault="no tags")], "holds and lists a problem"),
        (False, [], "fails and lists no problem"),
    ],
    ids=["holds with a problem", "fails without one"],
)
def test_a_check_whose_bit_disagrees_with_its_problems_is_refused_at_read(
    holds: bool, problems: list[Problem], refusal: str
) -> None:
    """A stored check's bit and its problem list drift apart silently, the bit edited or the problems dropped: a check that holds lists no problem and one that fails lists one at least.

    Each is refused at the problems field by its kind, so a failing check always says what failed.
    """

    with pytest.raises(RefusalError) as refused:
        Check(name=VALIDATION_CHECKS[-1], holds=holds, problems=problems)

    [error] = refused.value.error.errors()
    rule = error["ctx"]["error"]

    assert (rule.place, str(rule)) == (("problems",), refusal)

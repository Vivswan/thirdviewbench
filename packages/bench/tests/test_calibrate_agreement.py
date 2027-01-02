"""The gate's reductions over the hand-written example: the whole record under the panel of three, and each rule the scoring page fixes, pinned by what it changes.

Pinned: the record over the example, three profiles with the guide and the control calibrated
and the neutral greyed by its line; a check column at exactly nine in ten passing and one row
short failing, a not-applicable cell leaving the denominator; skim scored in both orders, so a
panel that always picks one side and an even panel fail; skim passing only where it beats the
word-count baseline; the outcome reported and never moving the verdict; a reordered check list
greying the changed line alone with the other labels carried across; another question file or
modality greying the profile through its stale votes; and every join refusal by place.
"""

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.calibrate import (
    GUIDE,
    LABELS,
    NEUTRAL,
    check_keys,
    expected_rows,
    named_profiles,
    replies_of,
)
from helpers.calibrate_votes import (
    CONTROL_LINE,
    CONTROL_NAMED,
    GUIDE_LINES,
    GUIDE_NAMED,
    JUDGES,
    NEUTRAL_LINE,
    NEUTRAL_NAMED,
    current,
    placed,
    stored_replies,
    votes_for,
    with_words,
)

from thirdviewbench.contracts.calibration_gate import (
    Agreement,
    CheckColumn,
    GatedColumn,
    GateRecord,
    LabelsFile,
    LabelsRow,
    ProfileGate,
    Skim,
    SkimLeftOut,
    reaches,
)
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.score import SCORING_VERSION
from thirdviewbench.contracts.votes import (
    CheckQuestion,
    FactQuestion,
    SkimQuestion,
    StrictPredicateAnswer,
    StrictRefusal,
)
from thirdviewbench.data.build.folder.hashes import file_hash, text_hash
from thirdviewbench.profile.graders.cli import profile_file
from thirdviewbench.profile.graders.records import NamedProfile
from thirdviewbench.score.calibrate_agreement import (
    Answers,
    Current,
    PlacedVote,
    Replies,
    gate,
    majority,
    place_of,
    verdict_of,
)
from thirdviewbench.score.calibrate_labels import CalibrateError
from thirdviewbench.score.pass_lines import PASS_LINES
from thirdviewbench.workers import GroupedModel

# The votes one judge casts under the guide: two lines and three fact questions on eighteen replies, and six skim questions on nine pairs.
GUIDE_VOTES_PER_JUDGE = 18 * 5 + 9 * 6

# The guide's second line in other words, for the reordered list.
REWORDED_LINE = "is every list seven items or fewer"

# What skim leaves out of the example under any profile: the two pairs whose skim cells are not applicable, the fail-fail pair among them.
LEFT_OUT = SkimLeftOut(identical=0, no_preference=2)


def agreement(rows: int, agreed: int) -> Agreement:
    """An agreement from its counts."""

    return Agreement(
        rows=rows, agreed=agreed, rate=None if rows == 0 else agreed / rows
    )


def gated(rows: int, agreed: int) -> GatedColumn:
    """A gated column from its counts."""

    return GatedColumn(
        **agreement(rows, agreed).model_dump(), passes=reaches(agreed, rows)
    )


def check(place: int, line: str, rows: int, agreed: int) -> CheckColumn:
    """A check column from its counts, keyed by the line's text."""

    return CheckColumn(
        **gated(rows, agreed).model_dump(), place=place, text_hash=text_hash(line)
    )


def skim(
    as_a: int,
    as_b: int,
    baseline: int,
    rows: int = 7,
    left_out: SkimLeftOut = LEFT_OUT,
) -> Skim:
    """Skim from the agreeing rows of each order and the baseline's, over `rows` pairs, the example's pairs left out unless told otherwise."""

    whole = agreement(2 * rows, as_a + as_b)

    return Skim(
        **whole.model_dump(),
        faster_as_a=agreement(rows, as_a),
        faster_as_b=agreement(rows, as_b),
        word_count_baseline=agreement(2 * rows, baseline),
        left_out=left_out,
        passes=reaches(as_a + as_b, 2 * rows) and as_a + as_b > baseline,
    )


def profile_gate(
    named: NamedProfile,
    skim_column: Skim,
    facts: GatedColumn,
    checks: list[CheckColumn],
    outcome: Agreement,
    stale: int = 0,
    unvoted: int = 0,
) -> ProfileGate:
    """A profile's gate, its verdict from its columns."""

    passing = skim_column.passes and facts.passes and all(c.passes for c in checks)

    return ProfileGate(
        profile=named.name,
        profile_hash=named.hash,
        stale=stale,
        unvoted=unvoted,
        skim=skim_column,
        facts=facts,
        checks=checks,
        outcome=outcome,
        verdict="calibrated" if passing else "greyed",
    )


def labels_of(rows: Sequence[LabelsRow]) -> LabelsFile:
    """The example's labels over other rows, under the example file's hash."""

    return LabelsFile(
        columns=check_keys(named_profiles()), rows=list(rows), sha256=file_hash(LABELS)
    )


def record(
    profiles: list[ProfileGate], held: Current, unmatched: int = 0
) -> GateRecord:
    """A gate record over the example's labels."""

    return GateRecord(
        panel=sorted(held.judges()),
        questions_sha256=held.questions_sha256,
        prompts_sha256=held.prompts_sha256,
        modality=held.modality,
        labels_sha256=file_hash(LABELS),
        pass_line=PASS_LINES,
        scoring_version=SCORING_VERSION,
        unmatched_columns=unmatched,
        profiles=profiles,
    )


def example_votes(
    profiles: Sequence[NamedProfile] | None = None, replies: Replies | None = None
) -> list[PlacedVote]:
    """The example's votes, every judge over every profile and reply, placed."""

    return placed(votes_for(profiles or named_profiles(), replies or stored_replies()))


def guide_of(found: GateRecord) -> ProfileGate:
    """The guide's gate of a record."""

    return next(gate for gate in found.profiles if gate.profile == GUIDE_NAMED.name)


def test_the_record_over_the_example_under_the_panel_of_three() -> None:
    """Every column of every profile from the votes and the labels, the profiles sorted by name.

    The guide and the control are calibrated and the neutral greyed by its line at eight in ten;
    skim stands at thirteen of fourteen over the baseline's ten, and the outcome is reported below
    the share.
    """

    held = current()

    found = gate(
        named_profiles(),
        example_votes(),
        stored_replies(),
        labels_of(expected_rows()),
        held,
    )

    assert found == record(
        [
            profile_gate(
                NEUTRAL_NAMED,
                skim(7, 6, 10),
                gated(18, 18),
                [check(0, NEUTRAL_LINE, 10, 8)],
                agreement(9, 7),
            ),
            profile_gate(
                CONTROL_NAMED,
                skim(7, 6, 10),
                gated(18, 18),
                [check(0, CONTROL_LINE, 18, 18)],
                agreement(9, 9),
            ),
            profile_gate(
                GUIDE_NAMED,
                skim(7, 6, 10),
                gated(18, 17),
                [check(0, GUIDE_LINES[0], 10, 9), check(1, GUIDE_LINES[1], 18, 17)],
                agreement(9, 8),
            ),
        ],
        held,
    )


def with_first_line_cell(reply: str, cell: str) -> list[LabelsRow]:
    """The example's rows with one reply's cell under the guide's first line changed."""

    rows = expected_rows()

    return [
        row.model_copy(update={"checks": [cell, *row.checks[1:]]})
        if row.reply == reply
        else row
        for row in rows
    ]


@pytest.mark.parametrize(
    ("rows", "expected", "verdict"),
    [
        pytest.param(
            expected_rows(),
            check(0, GUIDE_LINES[0], 10, 9),
            "calibrated",
            id="nine in ten",
        ),
        pytest.param(
            with_first_line_cell("r09", "yes"),
            check(0, GUIDE_LINES[0], 10, 8),
            "greyed",
            id="one row short",
        ),
        pytest.param(
            with_first_line_cell("r10", "na"),
            check(0, GUIDE_LINES[0], 9, 9),
            "calibrated",
            id="not applicable",
        ),
    ],
)
def test_a_column_at_nine_in_ten_passes_one_row_short_fails_and_na_leaves_the_denominator(
    rows: list[LabelsRow], expected: CheckColumn, verdict: str
) -> None:
    """The share is read in whole numbers: nine of ten passes, eight of ten fails and greys the profile, and a cell made not applicable leaves both counts."""

    found = guide_of(
        gate(
            named_profiles(),
            example_votes(),
            stored_replies(),
            labels_of(rows),
            current(),
        )
    )

    assert (found.checks[0], found.verdict) == (expected, verdict)


@pytest.mark.parametrize(
    ("judges", "expected", "stale"),
    [
        pytest.param(
            ("judge-2",),
            skim(7, 0, 10),
            2 * GUIDE_VOTES_PER_JUDGE,
            id="always one side",
        ),
        pytest.param(
            ("judge-2", "judge-3"),
            skim(6, 0, 10),
            GUIDE_VOTES_PER_JUDGE,
            id="even split",
        ),
    ],
)
def test_skim_is_scored_in_both_orders_so_a_one_sided_panel_and_an_even_split_fail(
    judges: tuple[str, ...], expected: Skim, stale: int
) -> None:
    """A panel that always picks reply A agrees on every row where the faster reply is A and on none where it is B, half in all; an even panel splits wherever its two disagree, and a split is no majority; the other judges' votes are stale and counted."""

    found = guide_of(
        gate(
            named_profiles(),
            example_votes(),
            stored_replies(),
            labels_of(expected_rows()),
            current(judges),
        )
    )

    assert (found.skim, found.stale, found.verdict) == (expected, stale, "greyed")


def test_skim_passes_only_where_it_beats_the_word_count_baseline() -> None:
    """With the passing replies of the two longer pairs made shorter, the shorter reply is the faster one on every row, the baseline is perfect, and skim at thirteen of fourteen reaches the share and still fails."""

    replies = with_words(stored_replies(), {"r12": 5, "r14": 5})

    found = guide_of(
        gate(
            named_profiles(),
            example_votes(replies=replies),
            replies,
            labels_of(expected_rows()),
            current(),
        )
    )

    assert (found.skim, found.verdict) == (skim(7, 6, 14), "greyed")


def test_the_outcome_is_reported_and_never_moves_the_verdict() -> None:
    """With the reader's outcome swapped within every fail-pass pair, the pairs stay fail-pass, skim's rows stay, the outcome agrees on the fail-fail pair alone, and the guide stays calibrated."""

    rows = [
        row.model_copy(update={"outcome": "yes" if row.outcome == "no" else "no"})
        if row.reply not in ("r17", "r18")
        else row
        for row in expected_rows()
    ]

    found = guide_of(
        gate(
            named_profiles(),
            example_votes(),
            stored_replies(),
            labels_of(rows),
            current(),
        )
    )

    assert (found.outcome, found.skim.rows, found.verdict) == (
        agreement(9, 1),
        14,
        "calibrated",
    )


def test_a_reordered_check_list_greys_the_changed_line_alone(tmp_path: Path) -> None:
    """The guide's lines swapped and the second reworded: the labels keyed by text hash carry the first line's rows to its new place, the reworded line has no column and fails, the old column matches no line, and the profile greys."""

    folder = tmp_path / "profiles" / "tier" / "example"
    folder.mkdir(parents=True)
    base = f"reader: a reader who skims the first screen and stops\nconditions: [alpha]\ncheck:\n  - {REWORDED_LINE}\n  - {GUIDE_LINES[0]}\n"
    (folder / "base.yaml").write_text(base, encoding="utf-8")
    (folder / "guide.yaml").write_text(
        GUIDE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    reordered = profile_file(str(folder / "guide.yaml"))
    profiles = [reordered, CONTROL_NAMED, NEUTRAL_NAMED]

    found = gate(
        profiles,
        example_votes(profiles),
        stored_replies(),
        labels_of(expected_rows()),
        current(),
    )

    assert (guide_of(found), found.unmatched_columns) == (
        profile_gate(
            reordered,
            skim(7, 6, 10),
            gated(18, 17),
            [check(0, REWORDED_LINE, 0, 0), check(1, GUIDE_LINES[0], 10, 9)],
            agreement(9, 8),
        ),
        1,
    )


@pytest.mark.parametrize(
    "held",
    [
        pytest.param(
            replace(current(), questions_sha256="c" * 64),
            id="another question file",
        ),
        pytest.param(
            replace(current(), prompts_sha256="d" * 64),
            id="another classify prompts file",
        ),
        pytest.param(current(modality="text"), id="modality"),
    ],
)
def test_another_question_file_or_modality_greys_the_profile_through_stale_votes(
    held: Current,
) -> None:
    """Every vote under the older set or the other modality is stale, so every labeled row has no verdict and counts against, the rows so counted are on the record, and the profile greys until it is graded again under the current one."""

    found = guide_of(
        gate(
            named_profiles(),
            example_votes(),
            stored_replies(),
            labels_of(expected_rows()),
            held,
        )
    )

    assert found == profile_gate(
        GUIDE_NAMED,
        skim(0, 0, 10),
        gated(18, 0),
        [check(0, GUIDE_LINES[0], 10, 0), check(1, GUIDE_LINES[1], 18, 0)],
        agreement(9, 0),
        stale=3 * GUIDE_VOTES_PER_JUDGE,
        unvoted=14 + 18 + 10 + 18 + 9,
    )


def first(votes: list[PlacedVote], kind: type) -> int:
    """The index of the first vote asking a question of `kind`."""

    return next(
        index for index, one in enumerate(votes) if isinstance(one.vote.asked, kind)
    )


def with_asked(
    votes: list[PlacedVote], kind: type, **changes: object
) -> list[PlacedVote]:
    """The votes with the first question of `kind` changed in place."""

    at = first(votes, kind)
    changed = votes[at].vote.model_copy(
        update={"asked": votes[at].vote.asked.model_copy(update=changes)}
    )

    return [*votes[:at], replace(votes[at], vote=changed), *votes[at + 1 :]]


def under_other_profile(votes: list[PlacedVote]) -> list[PlacedVote]:
    """The first vote under a profile hash none of the profiles has."""

    changed = votes[0].vote.model_copy(update={"profile_hash": "0" * 64})

    return [replace(votes[0], vote=changed), *votes[1:]]


def cast_again(votes: list[PlacedVote]) -> list[PlacedVote]:
    """The first vote cast again from another file."""

    return [*votes, PlacedVote(Given("again"), 1, votes[0].vote)]


def across_pairs(votes: list[PlacedVote]) -> list[PlacedVote]:
    """The first skim vote over replies of two pairs."""

    replies = stored_replies()
    shown = [replies.by_id["r01"].text_hash, replies.by_id["r04"].text_hash]

    return with_asked(votes, SkimQuestion, replies=shown)


REFUSED: list[tuple[str, Callable[[list[PlacedVote]], list[PlacedVote]], str]] = [
    (
        "other profile",
        under_other_profile,
        "example/guide/r01/votes.jsonl:1: names a profile none of --profile resolves to",
    ),
    (
        "unknown reply",
        lambda votes: with_asked(votes, CheckQuestion, reply="1" * 64),
        "example/guide/r01/votes.jsonl:1: names a reply none of the stored replies is",
    ),
    (
        "two pairs",
        across_pairs,
        "example/guide/r01/votes.jsonl:6: shows two replies of no one pair",
    ),
    (
        "line past the list",
        lambda votes: with_asked(votes, CheckQuestion, line=2),
        "example/guide/r01/votes.jsonl:1: names a line past the profile's check list",
    ),
    (
        "cast again",
        cast_again,
        "again/votes.jsonl:1: a vote the judge already cast on the question",
    ),
]


@pytest.mark.parametrize(
    ("changed", "expected"),
    [pytest.param(changed, expected, id=name) for name, changed, expected in REFUSED],
)
def test_a_vote_the_gate_cannot_place_is_refused_by_its_file_and_line(
    changed: Callable[[list[PlacedVote]], list[PlacedVote]], expected: str
) -> None:
    """A vote joined to nothing would be dropped in silence or counted under the wrong row: each is refused by the votes file as given and the line, never by a hash or a text."""

    with pytest.raises(CalibrateError) as refused:
        gate(
            named_profiles(),
            changed(example_votes()),
            stored_replies(),
            labels_of(expected_rows()),
            current(),
        )

    assert str(refused.value) == expected


def test_a_labels_row_naming_no_stored_reply_and_a_profile_given_twice_are_refused_by_position() -> (
    None
):
    """A labeled reply the folder lacks is a mismatch between the two inputs, said by the row; a profile resolving twice would be gated twice, said by the files' positions."""

    stray = LabelsRow(
        reply="r99", skim="na", facts="na", checks=["na"] * 4, outcome="na"
    )
    with pytest.raises(CalibrateError) as unknown:
        gate(
            named_profiles(),
            [],
            stored_replies(),
            labels_of([*expected_rows(), stray]),
            current(),
        )

    with pytest.raises(CalibrateError) as twice:
        gate(
            [GUIDE_NAMED, GUIDE_NAMED],
            [],
            stored_replies(),
            labels_of(expected_rows()),
            current(),
        )

    assert (str(unknown.value), str(twice.value)) == (
        "--labels: row 19 names a reply none of the stored replies is",
        "--profile: file 1 and file 2 resolve to one profile",
    )


def faster_as_a_alone(votes: list[PlacedVote]) -> list[PlacedVote]:
    """The skim votes of the order showing the even reply as A alone, every pair's other order dropped."""

    replies = stored_replies()

    return [
        one
        for one in votes
        if not isinstance(one.vote.asked, SkimQuestion)
        or int(replies.by_hash[one.vote.asked.replies[0]].id[1:]) % 2 == 0
    ]


def without_one_order(votes: list[PlacedVote]) -> list[PlacedVote]:
    """The third pair's order showing its even reply as A dropped, every other vote kept."""

    replies = stored_replies()
    odd, even = replies_of("pair-3")
    dropped = [replies.by_id[even].text_hash, replies.by_id[odd].text_hash]

    return [
        one
        for one in votes
        if not isinstance(one.vote.asked, SkimQuestion)
        or one.vote.asked.replies != dropped
    ]


@pytest.mark.parametrize(
    ("judges", "changed", "expected"),
    [
        pytest.param(
            ("judge-2",),
            faster_as_a_alone,
            "--votes: pair folder 1: one skim order missing",
            id="the contrarian over the faster-as-A orders alone",
        ),
        pytest.param(
            JUDGES,
            without_one_order,
            "--votes: pair folder 3: one skim order missing",
            id="one order of one pair dropped under the panel of three",
        ),
    ],
)
def test_a_pair_with_one_skim_order_present_is_refused_by_its_position(
    judges: tuple[str, ...],
    changed: Callable[[list[PlacedVote]], list[PlacedVote]],
    expected: str,
) -> None:
    """A pair counts under both role assignments or is refused by its position and the kind.

    A single-order pair once let an always-A panel pass skim seven of seven against a baseline
    of five of seven, and one dropped order went unnoticed under the panel of three.
    """

    with pytest.raises(CalibrateError) as refused:
        gate(
            named_profiles(),
            changed(example_votes()),
            stored_replies(),
            labels_of(expected_rows()),
            current(judges),
        )

    assert str(refused.value) == expected


def test_no_majority_is_no_verdict_so_an_even_split_agrees_with_no_label() -> None:
    """An even panel splitting one to one on every yes-or-no question has no verdict, and no verdict agrees with no label, yes or no: facts, both check lines and the outcome agree on nothing, where a split read as no once agreed with every no."""

    found = guide_of(
        gate(
            named_profiles(),
            example_votes(),
            stored_replies(),
            labels_of(expected_rows()),
            current(("judge-1", "judge-2")),
        )
    )

    assert (
        found.facts,
        found.checks,
        (found.skim.rows, found.skim.agreed),
        found.outcome,
        found.verdict,
    ) == (
        gated(18, 0),
        [check(0, GUIDE_LINES[0], 10, 0), check(1, GUIDE_LINES[1], 18, 0)],
        (14, 7),
        agreement(9, 0),
        "greyed",
    )


def without_fact_questions(votes: list[PlacedVote]) -> list[PlacedVote]:
    """The facts votes on placed and reachable dropped, present alone left."""

    return [
        one
        for one in votes
        if not isinstance(one.vote.asked, FactQuestion)
        or one.vote.asked.name == "present"
    ]


def test_a_question_the_set_asks_with_no_vote_is_no_verdict_never_a_pass() -> None:
    """The reduction runs over the set's questions, so a question with no vote is no pass.

    With the placed and reachable votes gone, facts once passed seventeen of eighteen over the
    one question left: now a passing reply has no verdict where two questions have no vote, and
    a failing one keeps its majority of no on the one that has.
    """

    found = guide_of(
        gate(
            named_profiles(),
            without_fact_questions(example_votes()),
            stored_replies(),
            labels_of(expected_rows()),
            current(),
        )
    )

    assert (found.facts, found.verdict) == (gated(18, 9), "greyed")


def test_an_identical_pair_and_the_pairs_without_a_preference_are_left_out_and_counted() -> (
    None
):
    """A skim key showing one reply twice, and the two pairs whose skim cells name no faster reply, give no row and are counted by kind, so nothing leaves skim in silence."""

    votes = example_votes()
    skim_vote = votes[first(votes, SkimQuestion)]
    same = stored_replies().by_id["r01"].text_hash
    doubled = skim_vote.vote.model_copy(
        update={
            "asked": skim_vote.vote.asked.model_copy(update={"replies": [same, same]})
        }
    )

    found = guide_of(
        gate(
            named_profiles(),
            [*votes, PlacedVote(Given("doubled"), 1, doubled)],
            stored_replies(),
            labels_of(expected_rows()),
            current(),
        )
    )

    assert (found.skim.left_out, found.skim.rows) == (
        SkimLeftOut(identical=1, no_preference=2),
        14,
    )


def neutral_of(found: GateRecord) -> ProfileGate:
    """The neutral's gate of a record."""

    return next(gate for gate in found.profiles if gate.profile == NEUTRAL_NAMED.name)


def test_the_outcome_column_enters_no_row_set_and_no_verdict() -> None:
    """Skim's rows come from the skim cells and the pair folders alone, the outcome reported alone.

    Setting the outcome cells of the two longer pairs' passing replies to na once dropped those
    pairs from skim and turned the control from thirteen of fourteen against ten, calibrated,
    into ten of ten against ten, greyed; now the verdicts and the rows stand.
    """

    rows = [
        row.model_copy(update={"outcome": "na"}) if row.reply in ("r12", "r14") else row
        for row in expected_rows()
    ]

    found = gate(
        named_profiles(), example_votes(), stored_replies(), labels_of(rows), current()
    )
    control = next(
        gate for gate in found.profiles if gate.profile == CONTROL_NAMED.name
    )

    assert (
        control.skim,
        control.verdict,
        guide_of(found).skim,
        guide_of(found).verdict,
        guide_of(found).outcome,
    ) == (skim(7, 6, 10), "calibrated", skim(7, 6, 10), "calibrated", agreement(7, 6))


def test_a_stored_reply_with_no_label_row_refuses_the_labels_file_by_position() -> None:
    """Deleting the rows of two replies once turned the neutral from eight of ten greyed into eight of eight calibrated: every stored reply has a row, or the labels file is refused by the reply's position in the folder and the kind."""

    rows = [row for row in expected_rows() if row.reply not in ("r03", "r08")]

    with pytest.raises(CalibrateError) as refused:
        gate(
            named_profiles(),
            example_votes(),
            stored_replies(),
            labels_of(rows),
            current(),
        )

    assert str(refused.value) == "--labels: pair folder 2, entry 1: no label row"


def without_runs(
    votes: list[PlacedVote], replies: tuple[str, ...] = ("r03", "r08")
) -> list[PlacedVote]:
    """The grade runs of some replies dropped under every profile: their check and facts votes, and for an odd reply its pair's skim votes."""

    return [one for one in votes if one.folder.split("/")[2] not in replies]


def test_a_reply_with_no_current_vote_is_no_verdict_counted_as_disagreeing_never_dropped() -> (
    None
):
    """A reply with no vote has no verdict and counts against, and the rows so counted are on the record.

    Omitting the grade runs of two replies once turned the neutral from eight of ten greyed into
    eight of eight calibrated: the rows come from the labels and the folder, never the votes.
    """

    found = neutral_of(
        gate(
            named_profiles(),
            without_runs(example_votes()),
            stored_replies(),
            labels_of(expected_rows()),
            current(),
        )
    )

    assert (found.checks, found.verdict, found.unvoted) == (
        [check(0, NEUTRAL_LINE, 10, 8)],
        "greyed",
        8,
    )


def test_facts_votes_at_one_position_disagreeing_on_the_fact_or_query_are_refused_before_any_reduction() -> (
    None
):
    """Facts votes with another fact hash at the same reply and position were once pooled into one majority: the instance keeps the fact's and the query's hashes, and a vote naming another is refused by its place."""

    votes = example_votes()
    at = next(
        index
        for index, one in enumerate(votes)
        if isinstance(one.vote.asked, FactQuestion) and one.vote.judge == "judge-2"
    )
    changed = votes[at].vote.model_copy(
        update={
            "asked": votes[at].vote.asked.model_copy(update={"fact_hash": "9" * 64})
        }
    )
    votes[at] = replace(votes[at], vote=changed)

    with pytest.raises(CalibrateError) as refused:
        gate(
            named_profiles(),
            votes,
            stored_replies(),
            labels_of(expected_rows()),
            current(),
        )

    assert (
        str(refused.value)
        == f"{place_of(votes[at])}: names another fact or query than an earlier vote at the position"
    )


def answers(*said: str) -> Answers:
    """One question instance's answers to the question q, one judge per word: yes, no, or a refusal."""

    found: Answers = {}
    for number, word in enumerate(said, 1):
        if word == "refusal":
            found[GroupedModel("example", f"judge-{number}"), "q"] = StrictRefusal(
                type="refusal"
            )
        else:
            probability = 0.9 if word == "yes" else 0.1
            found[GroupedModel("example", f"judge-{number}"), "q"] = (
                StrictPredicateAnswer(
                    type="predicate", probability=probability, confidence=None
                )
            )

    return found


@pytest.mark.parametrize(
    ("instances", "names", "expected"),
    [
        pytest.param([answers("yes", "yes", "no")], ("q",), "yes", id="majority yes"),
        pytest.param([answers("yes", "no", "no")], ("q",), "no", id="majority no"),
        pytest.param([answers("yes", "no")], ("q",), None, id="even split under three"),
        pytest.param(
            [answers("refusal", "refusal", "yes")], ("q",), None, id="refusing panel"
        ),
        pytest.param(
            [answers("yes", "yes", "yes"), answers("no", "no", "yes")],
            ("q",),
            "no",
            id="one instance no",
        ),
        pytest.param(
            [answers("yes", "yes", "yes"), answers("yes", "no")],
            ("q",),
            None,
            id="one instance split",
        ),
        pytest.param(
            [answers("yes", "yes", "yes")],
            ("q", "r"),
            None,
            id="a question with no vote",
        ),
        pytest.param(
            [answers("no", "no", "no")],
            ("q", "r"),
            "no",
            id="no beside a question with no vote",
        ),
        pytest.param([], ("q",), None, id="no instance"),
    ],
)
def test_the_reduction_runs_over_the_sets_questions_and_no_majority_is_no_verdict(
    instances: list[Answers],
    names: tuple[str, ...],
    expected: str | None,
) -> None:
    """A split, a refusing panel, a question with no vote and no instance at all once read as no, which agreed with every no label: each is no verdict; no is a majority of no on some question, yes a majority of yes on every question the set asks."""

    assert (
        verdict_of(instances, names, current(("judge-1", "judge-2", "judge-3")))
        == expected
    )
    assert majority(answers("yes", "no"), "q", 2) is None


def with_identical_pair_run(
    votes: list[PlacedVote], reply: str = "r01"
) -> list[PlacedVote]:
    """The guide's run over one reply with its skim votes made the grader's over an identical pair: the same reply as A and as B, both orders, under every judge."""

    same = stored_replies().by_id[reply].text_hash
    prefix = f"{GUIDE_NAMED.name}/{reply}"
    changed = []
    for one in votes:
        asked = one.vote.asked
        if isinstance(asked, SkimQuestion) and one.folder == prefix:
            doubled = asked.model_copy(update={"replies": [same, same]})
            changed.append(
                replace(one, vote=one.vote.model_copy(update={"asked": doubled}))
            )
        else:
            changed.append(one)

    return changed


def test_both_orders_of_an_identical_pair_are_counted_once_and_refuse_nothing() -> None:
    """Both orders of an identical pair count into one, and refuse nothing.

    The grader publishes both orders, the reply hashes the same and the sample side telling them
    apart; the second order was once refused as the judge's second vote on the question. The
    pair's own orders, now without votes, count against skim and among the unvoted.
    """

    found = guide_of(
        gate(
            named_profiles(),
            with_identical_pair_run(example_votes()),
            stored_replies(),
            labels_of(expected_rows()),
            current(),
        )
    )

    assert (found.skim.left_out, found.skim.rows, found.skim.agreed, found.unvoted) == (
        SkimLeftOut(identical=1, no_preference=2),
        14,
        11,
        2,
    )


def test_the_outcome_counts_every_pair_whatever_the_profiles_lines(
    tmp_path: Path,
) -> None:
    """A profile with no check lines once recorded outcome rows 0 and said calibrated over nothing: the outcome's rows are every pair with both outcome cells, a reply with no line to judge it has no verdict, counting against and among the unvoted."""

    folder = tmp_path / "profiles" / "tier" / "baselines"
    folder.mkdir(parents=True)
    (folder / "neutral.yaml").write_text(
        "reader: a reader\nconditions: []\nrule: Anything goes.\n", encoding="utf-8"
    )
    bare = profile_file(str(folder / "neutral.yaml"))
    profiles = [GUIDE_NAMED, CONTROL_NAMED, bare]
    labels = LabelsFile(
        columns=check_keys(profiles),
        rows=[
            row.model_copy(update={"checks": row.checks[:3]}) for row in expected_rows()
        ],
        sha256=file_hash(LABELS),
    )

    found = neutral_of(
        gate(profiles, example_votes(profiles), stored_replies(), labels, current())
    )

    assert (found.outcome, found.checks, found.unvoted, found.verdict) == (
        agreement(9, 0),
        [],
        9,
        "calibrated",
    )


def test_an_outcome_pair_counts_among_the_unvoted_unless_every_line_it_needs_has_a_vote() -> (
    None
):
    """An outcome pair is voted only when every line it needs has a current vote.

    A reply with votes on one check line and none on another once left its pair out of the
    unvoted count, the pair disagreeing all the same: with r01's first-line votes dropped under
    the guide, the outcome reads seven of nine and the unvoted count the line's row and the pair.
    """

    votes = [
        one
        for one in example_votes()
        if not (
            isinstance(one.vote.asked, CheckQuestion)
            and one.vote.asked.line == 0
            and one.folder == f"{GUIDE_NAMED.name}/r01"
        )
    ]

    found = guide_of(
        gate(
            named_profiles(),
            votes,
            stored_replies(),
            labels_of(expected_rows()),
            current(),
        )
    )

    assert (found.outcome, found.checks[0], found.unvoted) == (
        agreement(9, 7),
        check(0, GUIDE_LINES[0], 10, 8),
        2,
    )


def test_check_votes_at_one_line_disagreeing_on_the_query_are_refused_before_any_reduction() -> (
    None
):
    """A check line's instance keeps the query's hash, as the facts instance does.

    A check vote under another query, or under none, at the same reply and line as an earlier
    one would pool two prompts into one majority: it is refused by its place.
    """

    votes = example_votes()
    at = next(
        index
        for index, one in enumerate(votes)
        if isinstance(one.vote.asked, CheckQuestion) and one.vote.judge == "judge-2"
    )
    changed = votes[at].vote.model_copy(
        update={"asked": votes[at].vote.asked.model_copy(update={"query": None})}
    )
    votes[at] = replace(votes[at], vote=changed)

    with pytest.raises(CalibrateError) as refused:
        gate(
            named_profiles(),
            votes,
            stored_replies(),
            labels_of(expected_rows()),
            current(),
        )

    assert (
        str(refused.value)
        == f"{place_of(votes[at])}: names another query than an earlier vote at the line"
    )


def test_a_profile_named_by_its_own_hash_runs_to_the_record_and_twins_still_refuse(
    tmp_path: Path,
) -> None:
    """A profile named by its own hash runs to the record; twins of one content or one name still refuse.

    A standalone profile whose file stem is its own canonical sha256 once refused as a duplicate
    of itself, names and hashes kept in one table; the two kinds of twin refuse by their positions.
    """

    text = NEUTRAL.read_text(encoding="utf-8")
    first = tmp_path / "first.yaml"
    first.write_text(text, encoding="utf-8")
    digest = profile_file(str(first)).hash
    hashed = tmp_path / f"{digest}.yaml"
    hashed.write_text(text, encoding="utf-8")
    by_hash = profile_file(str(hashed))
    profiles = [GUIDE_NAMED, CONTROL_NAMED, by_hash]
    other = tmp_path / "other" / "profiles" / "tier" / "example"
    other.mkdir(parents=True)
    (other / "base.yaml").write_text(
        GUIDE.with_name("base.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (other / "guide.yaml").write_text(
        "rule: Another rule under the same name.\n", encoding="utf-8"
    )
    same_name = profile_file(str(other / "guide.yaml"))

    found = gate(
        profiles,
        example_votes(profiles),
        stored_replies(),
        labels_of(expected_rows()),
        current(),
    )
    with pytest.raises(CalibrateError) as content_twins:
        gate(
            [NEUTRAL_NAMED, by_hash],
            [],
            stored_replies(),
            labels_of(expected_rows()),
            current(),
        )
    with pytest.raises(CalibrateError) as name_twins:
        gate(
            [GUIDE_NAMED, CONTROL_NAMED, same_name],
            [],
            stored_replies(),
            labels_of(expected_rows()),
            current(),
        )

    assert (by_hash.name, by_hash.hash) == (digest, digest)
    assert [
        (gate.profile, gate.verdict)
        for gate in found.profiles
        if gate.profile == digest
    ] == [(digest, "greyed")]
    assert (str(content_twins.value), str(name_twins.value)) == (
        "--profile: file 1 and file 2 resolve to one profile",
        "--profile: file 1 and file 3 resolve to one profile",
    )

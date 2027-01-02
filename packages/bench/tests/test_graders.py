"""The graders' pure parts: the requests each builds and the vote an answer becomes, with no worker run.

Pinned: each grader's requests for one example, under neutral wire names with the readable names
on the vote, the reader and query lines, the images by the audit's one rule and the vote naming
whether the full page went; skim's two orders with the sample's side on the vote, an identical
pair graded like any other; the facts grader's per-fact fan-out; the checklist's one request per
line, the query line before the reply when one is given, and none for no lines; the query's hash
on every grader's vote, None on the checklist's without a query, and the query held once with
what it grades against, or alone; the parse of a choice, a yes-or-no and a refusal into a vote,
the vote refusing what no validated set produces and what the route never wrote, read back
strictly; and a judge that answered nothing as a failure naming the question and the kind alone.
"""

import re
from pathlib import Path

import pytest
from helpers.audit import STAND_IN_SETTINGS
from helpers.endpoint import grouped
from helpers.graders import (
    BASELINE,
    FACTS,
    LINES,
    NO,
    PLANTED,
    PRODUCTION,
    QUERY,
    READER,
    RESOLVED,
    SITS_CLASSES,
    WINNER_A,
    WINNER_CLASSES,
    a_rendered,
    answered,
    expected_votes,
    options_for,
    query_line,
    reader_line,
    sha,
    shape,
)

from thirdviewbench.contracts.classify import Classification
from thirdviewbench.contracts.votes import Vote
from thirdviewbench.profile.graders import checklist, facts, skim
from thirdviewbench.profile.graders.records import Ask
from thirdviewbench.profile.graders.run import (
    GradeError,
    Queried,
    vote_of,
)
from thirdviewbench.profile.resolve import profile_hash


def test_skim_asks_every_question_per_order_under_neutral_wire_names_with_the_sample_side_on_the_vote() -> (
    None
):
    """A judge that saw one order alone would be the order's bias, and a judge that read the question's name would be judged by it.

    The pair goes out twice, the sample as A then as B, each question under s<n> with the
    readable name on the vote beside the side the sample held, and the images by the audit's
    rule, the full page only where the page is taller than the first screen.
    """

    sample, baseline = a_rendered("sample", page_height=1200), a_rendered("baseline")
    texts = PRODUCTION.texts

    asked = skim.asks(sample, baseline, READER, QUERY, texts)

    def state(parts: str) -> dict[str, str]:
        return {
            "reader": reader_line(),
            "query": query_line(),
            "replies": f"{texts.template.pair}\n\nWhat follows, in order: {parts}.",
        }

    first, full, other = (
        sample.render.first_screen,
        sample.render.full_page,
        baseline.render.first_screen,
    )
    orders = (
        (
            sample,
            baseline,
            "A",
            [first, full, other],
            "reply A, part 1 of 2; reply A, part 2 of 2; reply B, part 1 of 1",
            [True, False],
        ),
        (
            baseline,
            sample,
            "B",
            [other, first, full],
            "reply A, part 1 of 1; reply B, part 1 of 2; reply B, part 2 of 2",
            [False, True],
        ),
    )
    assert [shape(ask) for ask in asked] == [
        (
            {
                "grader": "skim",
                "name": name,
                "replies": [a.text_hash, b.text_hash],
                "sample": side,
                "query": sha(QUERY),
                "full_pages": full_pages,
            },
            state(parts),
            images,
            wire,
            kind,
            classes,
            texts.skim.questions[name],
        )
        for a, b, side, images, parts, full_pages in orders
        for name, wire, kind, classes in (
            ("winner", "s1", "choice", WINNER_CLASSES),
            ("first_screen_enough", "s2", "predicate", None),
            ("answer_sits", "s3", "choice", SITS_CLASSES),
        )
    ]


def test_facts_asks_every_question_of_each_fact_in_the_query_order() -> None:
    """Scoring passes a fact only when every question of it is yes, so each fact fans out to one request per question, each naming the fact in its words under f<n>, the vote naming it by index and text hash beside the query's."""

    reply = a_rendered("sample")
    texts = PRODUCTION.texts
    state = {
        "reader": reader_line(),
        "query": query_line(),
        "reply": f"{texts.template.one}\n\nWhat follows, in order: the reply, part 1 of 1.",
    }

    asked = facts.asks(reply, FACTS, READER, QUERY, texts)

    assert [shape(ask) for ask in asked] == [
        (
            {
                "grader": "facts",
                "name": name,
                "fact": index,
                "fact_hash": sha(fact),
                "reply": reply.text_hash,
                "query": sha(QUERY),
                "full_page": False,
            },
            state,
            [reply.render.first_screen],
            wire,
            "predicate",
            None,
            texts.facts.questions[name].replace("{fact}", fact),
        )
        for index, fact in enumerate(FACTS)
        for name, wire in (("present", "f1"), ("placed", "f2"), ("reachable", "f3"))
    ]


@pytest.mark.parametrize(
    "query", [None, QUERY], ids=["without the query", "with the query"]
)
def test_the_checklist_asks_each_check_line_in_order_with_the_query_line_when_one_is_given(
    query: str | None,
) -> None:
    """A profile's check lines are read for the reader, so the grader asks them as given, one request per line in the profile's order under c1, the full page going where the page is tall enough.

    A line that refers to the question, the depth it calls for, is answerable only with the
    query, so the query line goes between the reader line and the reply when the run has one,
    where skim and the facts grader put it, and nowhere without; the vote names the query's hash
    as theirs do, None without. The checklist once asked every line without it, and its vote
    named no query under one.
    """

    reply = a_rendered("sample", page_height=1500)
    texts = PRODUCTION.texts
    state = {"reader": reader_line()}
    if query is not None:
        state["query"] = query_line()
    state["reply"] = (
        f"{texts.template.one}\n\nWhat follows, in order: the reply, part 1 of 2; "
        "the reply, part 2 of 2."
    )

    asked = checklist.asks(reply, LINES, READER, texts, query)

    assert [list(ask.request.state) for ask in asked] == [list(state)] * len(LINES)
    assert [shape(ask) for ask in asked] == [
        (
            {
                "grader": "checklist",
                "name": "line",
                "line": index,
                "reply": reply.text_hash,
                "query": None if query is None else sha(query),
                "full_page": True,
            },
            state,
            [reply.render.first_screen, reply.render.full_page],
            "c1",
            "predicate",
            None,
            texts.checklist.questions["line"].replace("{line}", line),
        )
        for index, line in enumerate(LINES)
    ]


def test_a_profile_with_no_check_lines_asks_nothing() -> None:
    """A profile without check lines has no checklist: the grader asks nothing rather than a placeholder question."""

    assert checklist.asks(a_rendered("sample"), [], READER, PRODUCTION.texts) == []


def test_two_queries_over_one_pair_and_one_fact_list_are_two_asked_apart_by_the_query_hash() -> (
    None
):
    """Scoring keys a vote by what the judge saw, and the query changed the prompt: the same pair, facts and check lines under another query are other asked, apart by the query's text hash alone, one value across a run's three graders.

    Without a query the checklist's asked carries None. Two runs under two queries once published
    one checklist asked, the store's keys alone telling them apart.
    """

    sample, baseline = a_rendered("sample"), a_rendered("baseline")
    texts = PRODUCTION.texts
    first_query, second_query = "What is a.txt?", "How big is b.txt?"

    def asked_under(query: str) -> list[dict[str, object]]:
        asks = [
            *skim.asks(sample, baseline, READER, query, texts),
            *facts.asks(sample, FACTS, READER, query, texts),
            *checklist.asks(sample, LINES, READER, texts, query),
        ]
        return [ask.asked.model_dump(mode="json") for ask in asks]

    first, second = asked_under(first_query), asked_under(second_query)

    assert first != second
    assert [{**asked, "query": None} for asked in first] == [
        {**asked, "query": None} for asked in second
    ]
    assert (
        {asked["query"] for asked in first},
        {asked["query"] for asked in second},
    ) == (
        {sha(first_query)},
        {sha(second_query)},
    )
    assert [
        ask.asked.model_dump(mode="json")["query"]
        for ask in checklist.asks(sample, LINES, READER, texts)
    ] == [None] * len(LINES)


def test_an_identical_pair_is_graded_like_any_other_with_the_sample_side_telling_the_orders_apart() -> (
    None
):
    """A model that ignored the rule writes the baseline again, and that tie is the finding: an identical pair goes out in both orders like any other, the hashes equal and the sample's side alone telling the two apart."""

    same = a_rendered("the same reply")

    asked = skim.asks(same, same, READER, QUERY, PRODUCTION.texts)

    assert [(ask.asked.sample, ask.asked.replies) for ask in asked] == [
        *[("A", [same.text_hash, same.text_hash])] * 3,
        *[("B", [same.text_hash, same.text_hash])] * 3,
    ]


@pytest.mark.parametrize(
    ("ask", "answer"),
    [
        (
            skim.asks(
                a_rendered("sample"),
                a_rendered("baseline"),
                READER,
                QUERY,
                PRODUCTION.texts,
            )[0],
            {
                "type": "choice",
                "choice": "B",
                "probabilities": {"A": 0.15, "B": 0.8, "tie": 0.05},
                "confidence": 0.8,
            },
        ),
        (
            facts.asks(a_rendered("sample"), FACTS, READER, QUERY, PRODUCTION.texts)[0],
            {"type": "predicate", "probability": 0.3, "confidence": None},
        ),
        (
            checklist.asks(a_rendered("sample"), LINES, READER, PRODUCTION.texts)[1],
            {"type": "refusal"},
        ),
    ],
    ids=["a choice", "a yes-or-no", "a refusal"],
)
def test_an_answer_becomes_the_vote_as_classify_gave_it(
    ask: Ask, answer: dict[str, object], tmp_path: Path
) -> None:
    """A vote is stored whole and reduced by nobody here, so it carries the answer as the route gave it under the question's readable name, the classes offered, the judge as named and as reported, and the profile.

    Settings and question set it was asked under.
    """

    options = options_for(tmp_path)

    judge = grouped("judge-1")

    vote = vote_of(ask, answered(ask.wire, answer), options, STAND_IN_SETTINGS, judge)

    assert vote.model_dump(mode="json") == {
        "asked": ask.asked.model_dump(mode="json"),
        "judge": "judge-1",
        "endpoint": "example",
        "model": "judge-1-stand-in",
        "profile": "example/guide",
        "profile_hash": profile_hash(RESOLVED),
        "modality": "image",
        "settings_hash": STAND_IN_SETTINGS,
        "questions_sha256": PRODUCTION.sha256,
        "prompts_sha256": options.prompts.sha256,
        "offered": ask.offered,
        "answer": answer,
    }


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"answer": NO}, "answers a choice question with a probability"),
        (
            {"offered": None},
            "answers a yes-or-no question with a class",
        ),
        (
            {
                "answer": {
                    **WINNER_A,
                    "choice": "other",
                    "probabilities": {"A": 0.5, "B": 0.3, "tie": 0.2},
                }
            },
            "chooses a class that has no probability",
        ),
        (
            {"answer": {**WINNER_A, "probabilities": {"A": 0.9, "B": 0.1}}},
            "answers over other classes than offered, or in another order",
        ),
        (
            {"answer": {**WINNER_A, "probabilities": {"B": 0.1, "A": 0.9, "tie": 0.1}}},
            "answers over other classes than offered, or in another order",
        ),
        (
            {
                "offered": ["A", "A", "B", "tie"],
                "answer": {
                    **WINNER_A,
                    "probabilities": {"A": 0.9, "B": 0.1, "tie": 0.1},
                },
            },
            "offers a class twice",
        ),
        (
            {"offered": ["A"], "answer": {**WINNER_A, "probabilities": {"A": 1.0}}},
            "offered",
        ),
        ({"offered": [], "answer": {"type": "refusal"}}, "offered"),
        ({"offered": ["A", "B", " "], "answer": {"type": "refusal"}}, "offered"),
        (
            {
                "asked": {
                    "grader": "skim",
                    "name": "two words",
                    "replies": [sha("a"), sha("b")],
                    "sample": "A",
                    "query": sha(QUERY),
                    "full_pages": [False, False],
                },
                "offered": None,
                "answer": NO,
            },
            "name",
        ),
        (
            {
                "asked": {
                    "grader": "skim",
                    "name": "winner",
                    "replies": [sha("a"), sha("a")],
                    "sample": "A",
                    "query": sha(QUERY),
                    "full_pages": [False, True],
                }
            },
            "sends the full page for one side of an identical pair",
        ),
        ({"judge": " "}, "judge"),
        ({"settings_hash": "stand-in"}, "settings_hash"),
    ],
    ids=[
        "a probability on a choice question",
        "a class on a yes-or-no question",
        "a class the question never offered",
        "probabilities over fewer classes",
        "probabilities in another order",
        "a class offered twice",
        "one class offered",
        "no class offered under a refusal",
        "a blank class offered",
        "a name that is no name",
        "an identical pair with one full page",
        "a blank judge",
        "a settings hash that is no hash",
    ],
)
def test_a_vote_refuses_what_no_validated_set_produces(
    changes: dict[str, object], reason: str
) -> None:
    """A vote whose answer is of the other kind than its question, names a class the question never offered, or carries classes no set could declare, would score as a real answer.

    The contract refuses it at construction, over the classes the vote itself carries, in their
    order.
    """

    vote = expected_votes(["judge-1"], PRODUCTION)[0]

    Vote.model_validate(vote)
    with pytest.raises(ValueError, match=re.escape(reason)):
        Vote.model_validate({**vote, **changes})


@pytest.mark.parametrize(
    ("asked", "changes", "field"),
    [
        ("facts", {"fact": True}, "fact"),
        ("facts", {"fact": "1"}, "fact"),
        ("facts", {"full_page": "yes"}, "full_page"),
        ("skim", {"full_pages": [0, 1]}, "full_pages"),
    ],
    ids=[
        "a boolean as a fact index",
        "a string as a fact index",
        "a word as a page flag",
        "numbers as page flags",
    ],
)
def test_a_vote_is_read_back_strictly_never_recast(
    asked: str, changes: dict[str, object], field: str
) -> None:
    """A reader that recast fact=true to index 1 or full_page='yes' to true would mint valid-looking evidence from a malformed line: the shapes refuse a value of another type than declared, on reading as on writing."""

    votes = expected_votes(["judge-1"], PRODUCTION)
    vote = next(vote for vote in votes if vote["asked"]["grader"] == asked)

    Vote.model_validate(vote)
    with pytest.raises(ValueError, match=field):
        Vote.model_validate({**vote, "asked": {**vote["asked"], **changes}})


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (
            {
                "attempts": 6,
                "failure": {
                    "kind": "status",
                    "status": 500,
                    "retry_after": None,
                    "message": "the route answered with an HTTP status",
                },
            },
            "failed on all 6 attempt(s): status 500",
        ),
        (
            {"hold": {"reset_at": 4102444800.0}},
            "held by the route past the run",
        ),
    ],
    ids=["failed past the retries", "held"],
)
def test_a_judge_that_answered_nothing_is_a_failure_naming_the_question_and_the_kind_alone(
    changes: dict[str, object], reason: str, tmp_path: Path
) -> None:
    """A failed or held request has no answer to store, and a vote with none would read as a refusal.

    The run stops on it, naming the judge, the question by its recorded and wire names, and the
    failure's kind, never the route's words, which may echo a reply.
    """

    ask = facts.asks(a_rendered("sample"), FACTS, READER, QUERY, PRODUCTION.texts)[0]
    unanswered = {
        "requested_model": "judge-1",
        "model": None,
        "backend": "chat",
        "calibrated": False,
        "input_tokens": None,
        "output_tokens": None,
        "attempts": 1,
        "failure": None,
        "hold": None,
        "answers": {},
    }
    classification = Classification.model_validate({**unanswered, **changes})

    with pytest.raises(GradeError) as failure:
        vote_of(
            ask,
            classification,
            options_for(tmp_path),
            STAND_IN_SETTINGS,
            grouped("judge-1"),
        )

    assert (
        str(failure.value)
        == f"example:judge-1 answered no question of facts present (f1, fact 0): {reason}"
    )
    assert PLANTED not in str(failure.value)


def test_the_query_is_held_once_with_what_it_grades_against_or_alone() -> None:
    """Two readers' requests in one run would judge the graders against different questions: the query is held once, with the baseline and the facts for skim and the facts grader, or alone for the checklist, which it says.

    A query alone was once refused at construction; the run alone knows whether check lines
    carry it, so the refusal is the run's.
    """

    alone = Queried(QUERY)
    both = Queried(QUERY, BASELINE.read_text(encoding="utf-8"), tuple(FACTS))

    assert (alone.alone, alone.query, alone.baseline, alone.facts) == (
        True,
        QUERY,
        None,
        None,
    )
    assert (both.alone, both.query, both.baseline is not None, both.facts) == (
        False,
        QUERY,
        True,
        tuple(FACTS),
    )


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        (
            {"answer": {"type": "predicate", "probability": True, "confidence": None}},
            "probability",
        ),
        (
            {"answer": {"type": "predicate", "probability": "0.9", "confidence": None}},
            "probability",
        ),
        (
            {
                "answer": {
                    **WINNER_A,
                    "probabilities": {"A": "0.9", "B": 0.1, "tie": 0.1},
                }
            },
            "probabilities",
        ),
    ],
    ids=[
        "a boolean as a probability",
        "a string as a probability",
        "a string among choice probabilities",
    ],
)
def test_a_vote_refuses_what_the_route_never_wrote(
    changes: dict[str, object], field: str
) -> None:
    """Probabilities of another type than the route writes would be minted into evidence by a lax reader: the vote reads its answer strictly through to its probabilities."""

    votes = expected_votes(["judge-1"], PRODUCTION)
    vote = votes[0]
    if changes["answer"]["type"] == "predicate":
        vote = next(v for v in votes if v["offered"] is None)

    Vote.model_validate(vote)
    with pytest.raises(ValueError, match=field):
        Vote.model_validate({**vote, **changes})

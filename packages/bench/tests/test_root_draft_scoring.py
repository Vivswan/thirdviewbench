"""The scorers of the drafting pipeline over the hand-written logs under tests/data/root-draft.

One call per scorer per list, the mean, every score on the author, a declined candidate left out
alone, the pilot scorer never averaged and failing as any scorer fails, the query's kind, the
estimate.
"""

import re
from pathlib import Path

import pytest
from helpers.endpoint import BOTH, OTHER, OTHER_ARGV, grouped
from helpers.root_draft import (
    LOG_B,
    LOGS,
    MODELS_ARGV,
    SCORER_A,
    SCORER_B,
    SESSION_B,
    UPSTREAM_B,
    asked,
    full_detail,
    identified,
    options,
    prompts_of,
    query,
    records_of,
    score_request,
    scripted,
)
from pydantic import ValidationError

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.draft import DraftRequest
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.data.audit.call.tokens import word_counts
from thirdviewbench.data.build.draft.cost import estimate, overheads_of
from thirdviewbench.data.build.draft.options import settings_of
from thirdviewbench.data.build.draft.prompts import shipped
from thirdviewbench.data.build.draft.records import READ_BACK, Failed, Settings
from thirdviewbench.data.build.draft.run import draft
from thirdviewbench.workers import GroupedModel

# One candidate's line in the scorer's ask, its id numbered from one, as the shipped scorer file lays it out.
NUMBERED = re.compile(r"^- \d+: ", re.MULTILINE)

# A value planted in a scorer's failed reply, which no line and no report may carry.
PLANTED_CODE = "4242"

# A scorer's entry for a candidate it rates yes on every question, and the three questions' names in the reply's order.
YES = {"grounded": 0.9, "specific": 0.9, "no_leakage": 0.9}
PILOT = grouped("pilot-model")


def replied(
    entries: list[dict[str, float] | None],
) -> dict[str, dict[str, float | None]]:
    """A scorer's reply over a query batch, keyed by candidate id from one in the entries' order: an entry as given, or null under every question for a candidate it declines."""

    names = [question.name for question in shipped().texts.scorer.questions.query]

    return {
        str(number): dict.fromkeys(names) if entry is None else entry
        for number, entry in enumerate(entries, 1)
    }


def with_one_candidate_each(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scorer_b: list[dict[str, float] | None],
) -> Path:
    """Session B drafted with one query and the full-detail one per drafter, three kept, the second scorer's query batch scripted to `scorer_b`: six candidates in the order a's query, a's full detail, then b's and c's the same way."""

    out = tmp_path / "records.jsonl"
    scripted(
        tmp_path,
        monkeypatch,
        {score_request(SESSION_B, SCORER_B.id): {"json": replied(scorer_b)}},
    )
    draft(options(out, paths=(LOG_B,), candidates=1, queries=3))

    return out


def test_each_scorer_judges_one_batch_over_the_candidate_queries_and_one_over_each_kept_queries_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The budget's arithmetic, one plus the kept queries per scorer: session B's two scorers each make one call over its nine candidate queries and one over each kept query's six candidate facts.

    The ask puts the session first, the questions next and the candidates after them, each under
    its id, so every call of the session shares the longest prefix; the words are the shipped
    scorer file's.
    """

    out = tmp_path / "records.jsonl"
    counts = scripted(tmp_path, monkeypatch, {})

    report = draft(options(out, paths=(LOG_B,)))

    requests = asked(counts)
    words = shipped().texts.scorer
    opening = words.opening.split("{session}")[0]
    asking = words.ask.split("{one}")[0]
    reply = words.ask.split("{candidates}")[1].split("{")[0]
    for scorer in (SCORER_A, SCORER_B):
        batches = [
            request
            for request in requests
            if request.startswith(f"{SESSION_B}:score-") and f":{scorer.id}" in request
        ]
        assert len(batches) == 1 + 5
        assert report.measured.models[str(scorer)].calls == 1 + 5

        system, ask = requests[score_request(SESSION_B, scorer.id)]
        assert system == words.system
        assert len(NUMBERED.findall(ask)) == 9
        assert ask.startswith(opening)
        assert (
            len(opening)
            < ask.index(asking)
            < ask.index("\n- 1: ")
            < ask.rindex("\n- 9: ")
            < ask.rindex(reply)
        )

        facts = [request for request in batches if ":score-facts:" in request]
        assert [len(NUMBERED.findall(requests[request][1])) for request in facts] == [
            6
        ] * 5

    assert report.kept == [UPSTREAM_B]


def test_the_mean_over_the_scorers_decides_and_every_scorers_score_sits_on_the_author(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A query one scorer rates 0.9 and the other 0.0 has a mean of 0.45 under the floor of 0.5 and drops, one rated 0.9 and 0.2 has 0.55 and stays, and a kept query's author carries both scores under the scorers' ids.

    The kept queries come in walk order: the best mean first, ties in the drafters' order.
    """

    weak = {"grounded": 0.2, "specific": 0.9, "no_leakage": 0.9}
    none = {"grounded": 0.0, "specific": 0.0, "no_leakage": 0.0}

    out = with_one_candidate_each(
        tmp_path, monkeypatch, [weak, YES, none, YES, YES, YES]
    )

    (record,) = records_of(out)
    assert record.trajectory is not None
    queries = record.trajectory.queries
    assert [item.prompt for item in queries] == [
        full_detail(SESSION_B, "a"),
        query(SESSION_B, "c", 1),
        query(SESSION_B, "a", 1),
    ]
    assert [item.kind for item in queries] == ["full_detail", "normal", "normal"]
    assert [getattr(item.author, "scores", None) for item in queries] == [
        {"scorer-a": 0.9, "scorer-b": 0.9},
        {"scorer-a": 0.9, "scorer-b": 0.9},
        {"scorer-a": 0.9, "scorer-b": 0.2},
    ]
    assert all(
        fact.author.kind == "model"
        and set(fact.author.scores) == {"scorer-a", "scorer-b"}
        for item in queries
        for fact in item.facts
    )


@pytest.mark.parametrize("averaged", [2, 3], ids=["two scorers", "three scorers"])
def test_a_candidate_every_scorer_rates_at_the_floor_stays_under_two_and_three_scorers_alike(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, averaged: int
) -> None:
    """A candidate every scorer rates exactly at the floor has the floor as its mean and stays, under three scorers as under two.

    Summed as floats, three scores of 0.7 over 3 came out a hair under 0.7, so the first round
    kept nothing and the redraft's candidates took the slots. Every first-round candidate is
    rated at the floor, so the kept queries are the first round's in the drafters' order, each
    author carrying the floor under every scorer's id.
    """

    scorers = [SCORER_A, SCORER_B, grouped("scorer-c")][:averaged]
    at_floor = {"grounded": 0.7, "specific": 0.7, "no_leakage": 0.7}
    out = tmp_path / "records.jsonl"
    scripted(
        tmp_path,
        monkeypatch,
        {
            score_request(SESSION_B, scorer.id): {"json": replied([at_floor] * 6)}
            for scorer in scorers
        },
    )

    draft(
        options(
            out,
            paths=(LOG_B,),
            candidates=1,
            queries=3,
            score=0.7,
            scorers=scorers,
        )
    )

    (record,) = records_of(out)
    assert record.trajectory is not None
    queries = record.trajectory.queries
    assert [item.prompt for item in queries] == [
        query(SESSION_B, "a", 1),
        full_detail(SESSION_B, "a"),
        query(SESSION_B, "b", 1),
    ]
    assert [getattr(item.author, "scores", None) for item in queries] == [
        {scorer.id: 0.7 for scorer in scorers}
    ] * 3


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("", "the reply has no text, 0 byte(s), opening with nothing"),
        (
            f"The vault code is {PLANTED_CODE} and the file b.txt holds 3 KB.",
            "the reply is not JSON, 53 byte(s), opening with a letter",
        ),
        (
            f'{{"1": {{"grounded": 0.9, "vault": {PLANTED_CODE}}}}}',
            "the reply is outside its schema, 39 byte(s), opening with a brace",
        ),
        (
            f'{{"1": {{"vault": {PLANTED_CODE}, "grounded": 0.',
            "the reply is not JSON, 36 byte(s), opening with a brace",
        ),
    ],
    ids=[
        "an empty reply",
        "a sentence",
        "JSON short of the schema",
        "JSON cut short, as a reply at its token cap ends",
    ],
)
def test_a_scorers_failed_reply_is_said_by_the_scorer_the_byte_count_and_the_opening_and_counted_under_the_scorer(
    text: str,
    said: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A scorer's empty, non-JSON or off-schema reply over the query batch fails the session with a line that names the scorer as --scorers gave it, the reply's bytes and what it opens with, so a report tells a silent scorer from one cut short at its cap.

    The failed session and the report count the reply under that scorer, and the planted code
    reaches neither the line nor the report. Sixty of one source's 210 sessions were lost to
    such replies and the report said only "the reply is not JSON".
    """

    out = tmp_path / "records.jsonl"
    scripted(
        tmp_path, monkeypatch, {score_request(SESSION_B, SCORER_A.id): {"text": text}}
    )

    report = draft(options(out, paths=(LOG_B,)))

    line = f"score batch 1 of 1 failed, scorer {SCORER_A}: {said}"
    written = report.model_dump_json()
    err = capsys.readouterr().err
    assert report.failed == [
        Failed(
            source_id=identified(UPSTREAM_B),
            session_sha256=SESSION_B,
            error=line,
            scorers={str(SCORER_A): 1},
        )
    ]
    assert report.scorer_failures == {str(SCORER_A): 1}
    assert f"session {SESSION_B}: failed, {line}\n" in err
    assert (PLANTED_CODE in text) == (text != "")
    assert [PLANTED_CODE in written, PLANTED_CODE in err] == [False, False]


def test_every_scorers_failed_reply_is_counted_and_the_line_names_the_first_in_scorers_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both scorers answering the query batch with no text: every scorer's run completes before the session ends, so the report counts one failed reply under each, and the line names the first scorer in --scorers order."""

    out = tmp_path / "records.jsonl"
    scripted(
        tmp_path,
        monkeypatch,
        {
            score_request(SESSION_B, SCORER_B.id): {"text": ""},
            score_request(SESSION_B, SCORER_A.id): {"text": ""},
        },
    )

    report = draft(options(out, paths=(LOG_B,)))

    counted = {str(SCORER_A): 1, str(SCORER_B): 1}
    assert [(failed.error, failed.scorers) for failed in report.failed] == [
        (
            (
                f"score batch 1 of 1 failed, scorer {SCORER_A}: the reply has no text, "
                "0 byte(s), opening with nothing"
            ),
            counted,
        )
    ]
    assert report.scorer_failures == counted


def test_a_candidate_one_scorer_declines_drops_alone_and_counts_once_while_the_rest_of_its_batch_is_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Null under every question of one candidate in one scorer's batch reply is that candidate's refusal by that scorer alone: the candidate has no mean and drops, the five others of the batch are scored, and the session is kept."""

    out = with_one_candidate_each(
        tmp_path, monkeypatch, [None, YES, YES, YES, YES, YES]
    )

    (record,) = records_of(out)
    assert record.trajectory is not None
    prompts = [item.prompt for item in record.trajectory.queries]
    assert query(SESSION_B, "a", 1) not in prompts
    assert set(prompts) == {
        query(SESSION_B, "b", 1),
        query(SESSION_B, "c", 1),
        full_detail(SESSION_B, "a"),
    }


def test_the_declining_scorer_is_counted_once_per_candidate_and_the_session_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The count behind the drop: one refusal in one scorer's reply is one problem, where both scorers declining a candidate are two."""

    out = tmp_path / "records.jsonl"
    scripted(
        tmp_path,
        monkeypatch,
        {
            score_request(SESSION_B, SCORER_B.id): {
                "json": replied([None, YES, YES, YES, YES, YES])
            }
        },
    )

    report = draft(options(out, paths=(LOG_B,), candidates=1, queries=3))

    assert (report.kept, report.problems) == (
        [UPSTREAM_B],
        {"a candidate the scorer refused a question on": 1},
    )


def test_a_pilot_scorer_is_asked_every_batch_recorded_under_its_id_and_never_averaged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pilot scorer rating every query zero moves no mean: every query the two scorers keep stays kept, and its author carries the pilot's zero beside the two scores.

    The pilot's six calls are paid under its grouped name, and the tier facts' drafting record
    lists it apart from the scorers.
    """

    out = tmp_path / "records.jsonl"
    zero = {"grounded": 0.0, "specific": 0.0, "no_leakage": 0.0}
    scripted(
        tmp_path,
        monkeypatch,
        {score_request(SESSION_B, PILOT.id): {"json": replied([zero] * 9)}},
    )

    report = draft(options(out, paths=(LOG_B,), pilot_scorers=[PILOT]))

    (record,) = records_of(out)
    assert record.trajectory is not None
    assert record.tier.drafting is not None
    assert (report.kept, report.measured.models[str(PILOT)].calls) == (
        [UPSTREAM_B],
        1 + 5,
    )
    assert [
        getattr(item.author, "scores", None) for item in record.trajectory.queries
    ] == [{"scorer-a": 0.9, "scorer-b": 0.9, "pilot-model": 0.0}] * 5
    assert (
        record.tier.drafting.scorers,
        record.tier.drafting.pilot_scorers,
        report.settings.pilot_scorers,
    ) == (["scorer-a", "scorer-b"], ["pilot-model"], [str(PILOT)])


def test_a_pilot_scorers_failed_reply_fails_the_session_and_is_counted_under_the_pilot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pilot scorer moves no mean, yet its empty reply over the query batch fails the session as an averaged scorer's does and is counted under the pilot's id: a pilot's failure is never read as the decline its None would be."""

    out = tmp_path / "records.jsonl"
    scripted(tmp_path, monkeypatch, {score_request(SESSION_B, PILOT.id): {"text": ""}})

    report = draft(options(out, paths=(LOG_B,), pilot_scorers=[PILOT]))

    line = (
        f"score batch 1 of 1 failed, scorer {PILOT}: the reply has no text, "
        "0 byte(s), opening with nothing"
    )
    assert (report.kept, report.failed, report.scorer_failures) == (
        [],
        [
            Failed(
                source_id=identified(UPSTREAM_B),
                session_sha256=SESSION_B,
                error=line,
                scorers={str(PILOT): 1},
            )
        ],
        {str(PILOT): 1},
    )


def test_every_kept_trajectory_has_one_full_detail_query_and_the_rest_normal(
    tmp_path: Path,
) -> None:
    """The kind the select step keeps a query under reaches the record: four normal queries and the one asking for full detail, per session."""

    out = tmp_path / "records.jsonl"

    draft(options(out))

    kinds = [
        sorted(item.kind for item in record.trajectory.queries)
        for record in records_of(out)
        if record.trajectory is not None
    ]
    assert kinds == [["full_detail", "normal", "normal", "normal", "normal"]] * 2
    assert len(prompts_of(out)) == 2


@pytest.mark.parametrize(
    ("scorers", "pilot_scorers"),
    [
        ([SCORER_A, grouped("scorer-a", OTHER)], []),
        ([SCORER_A, SCORER_B], [grouped("scorer-a", OTHER)]),
        ([SCORER_A, SCORER_B], [SCORER_A]),
    ],
    ids=[
        "one id on two groups among the scorers",
        "a pilot scorer with a scorer's id on another group",
        "a pilot scorer among the scorers",
    ],
)
def test_one_scorer_id_named_twice_across_groups_or_lists_is_refused_before_any_call(
    scorers: list[GroupedModel],
    pilot_scorers: list[GroupedModel],
    tmp_path: Path,
) -> None:
    """The author's scores and the tier facts' drafting record key a scorer by its bare id, so one id under two groups, or in both lists, would write one scorer over the other and move the selection.

    The options and the settings refuse it before any call, and the parser refuses the line
    naming both flags.

    Before the check, a pilot scorer other:scorer-a overwrote the averaged example:scorer-a's
    scores and a run kept five queries where the mean kept none.
    """

    out = tmp_path / "records.jsonl"
    said = "--scorers and --pilot-scorers name a model id twice"

    with pytest.raises(ValueError, match=said):
        options(out, scorers=scorers, pilot_scorers=pilot_scorers, endpoints=BOTH)
    fields = settings_of(options(out), dry_run=True).model_dump()
    with pytest.raises(ValidationError, match=said):
        Settings.model_validate(
            {
                **fields,
                "endpoints": sorted(BOTH),
                "scorers": [str(scorer) for scorer in scorers],
                "pilot_scorers": [str(scorer) for scorer in pilot_scorers],
            },
            context=READ_BACK,
        )


def test_the_parser_refuses_one_scorer_id_under_two_groups_naming_both_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command line's refusal of one scorer id under two groups is a usage error, exit 2, naming both flags, before any walk."""

    out = tmp_path / "records.jsonl"
    argv = [
        "root",
        "draft",
        "--log-folder",
        str(LOGS),
        "--out",
        str(out),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        *MODELS_ARGV,
        *OTHER_ARGV,
        "--pilot-scorers",
        str(grouped("scorer-a", OTHER)),
    ]

    with pytest.raises(SystemExit) as refused:
        args = build_parser().parse_args(argv)
        args.run(args)

    assert refused.value.code == 2
    assert (
        "--scorers and --pilot-scorers name a model id twice" in capsys.readouterr().err
    )


def test_no_scorer_request_can_carry_a_temperature() -> None:
    """The request contract has no temperature field, so no call can set one: a request naming it is refused, and every call samples at the model's default."""

    with pytest.raises(RefusalError) as refused:
        DraftRequest.model_validate(
            {
                "id": "s",
                "messages": [{"role": "user", "content": "judge"}],
                "temperature": 0,
            }
        )

    assert str(refused.value) == "key 3 of 3: Extra inputs are not permitted"
    assert refused.value.error.errors()[0]["loc"] == ("temperature",)


def test_the_estimate_counts_one_query_batch_and_one_fact_batch_per_kept_query_per_scorer(
    tmp_path: Path,
) -> None:
    """The estimate's arithmetic before any call is paid, over one session of 100 tokens with three drafters, two candidates, five kept queries and two scorers.

    Six calls per scorer: the query batch's input is the session, the questions and nine
    candidate queries; each fact batch's the session, the questions, the query and six candidate
    facts. The embedder one call per candidate list, the queries list and each kept query's facts
    list, its input every candidate's text.
    """

    settings = settings_of(options(tmp_path / "records.jsonl"), dry_run=True)

    words = overheads_of(shipped().texts, settings.candidates, word_counts)

    cost = estimate(settings, [100], words)

    scorer_a = cost.models[str(SCORER_A)]
    assert (scorer_a.calls, scorer_a.input_tokens, scorer_a.output_tokens) == (
        1 + 5,
        (100 + words.query_score + 9 * 40) + 5 * (100 + words.fact_score + 40 + 6 * 30),
        9 * 20 + 5 * 6 * 20,
    )
    assert cost.models[str(SCORER_B)] == scorer_a
    embedder = cost.models["example:embedder-model"]
    assert (embedder.calls, embedder.input_tokens) == (1 + 5, 9 * 40 + 30 * 30)

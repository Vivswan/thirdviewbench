"""The candidates file beside the records file: one line per candidate the scorers saw, with every score, the vector and the outcome, so the two cutoffs re-tune offline over the hand-written logs' runs."""

import errno
import json
import math
import os
import subprocess
from pathlib import Path
from typing import IO

import pytest
from helpers.endpoint import grouped
from helpers.root_draft import (
    EXPECTED_RECORDS,
    FORBIDDEN_SCRIPTS,
    LOG_A,
    LOG_B,
    LOGS,
    MODELS_ARGV,
    QUERY_MARKERS,
    SCORER_A,
    SCORER_B,
    SESSION_B,
    UPSTREAM_A,
    UPSTREAM_B,
    dropped_of,
    options,
    prompts_of,
    query,
    query_request,
    score_request,
    scripted,
)
from pydantic import ValidationError

from thirdviewbench.arguments import GivenFile
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.build import BuildRecord
from thirdviewbench.data.build.draft import run as draft_run
from thirdviewbench.data.build.draft.candidates import (
    CandidatesWrite,
    candidates_path,
)
from thirdviewbench.data.build.draft.records import (
    READ_BACK,
    CandidateRecord,
    Report,
    UnderStandard,
)
from thirdviewbench.data.build.draft.run import (
    draft,
    plan,
)
from thirdviewbench.data.build.draft.select import Candidate, Scored, Slots, walked
from thirdviewbench.data.build.draft.writer import report_path

# A pilot scorer whose zeros never enter the mean, and its entry rating every question zero.
PILOT = grouped("pilot-model")
ZERO = {"grounded": 0.0, "specific": 0.0, "no_leakage": 0.0}


def candidates_of(out: Path) -> list[CandidateRecord]:
    """The candidates file's lines beside `out`, each as its record."""

    return [
        CandidateRecord.model_validate_json(line)
        for line in candidates_path(out).read_text(encoding="utf-8").split("\n")
        if line
    ]


def test_every_candidate_the_scorers_saw_is_a_line_with_its_scores_vector_and_outcome(
    tmp_path: Path,
) -> None:
    """Session B's nine candidate queries and thirty candidate facts are thirty-nine lines.

    The five kept queries and their thirty facts kept, the four other queries dropped, two
    normal and two full-detail, every line carrying both scorers' scores, a vector, and the
    run's two cutoffs.
    """

    out = tmp_path / "records.jsonl"

    draft(options(out, paths=(LOG_B,)))

    lines = candidates_of(out)
    assert len(lines) == 9 + 30
    assert [line.outcome for line in lines].count("kept") == 5 + 30
    dropped = [line.slot for line in lines if line.outcome == "dropped"]
    assert sorted(dropped) == ["full_detail", "full_detail", "normal", "normal"]
    assert all(
        set(line.scores) == {"scorer-a", "scorer-b"}
        and line.vector is not None
        and (line.thresholds.score, line.thresholds.similarity) == (0.5, 0.9)
        and (line.session_sha256, line.source_id, line.round)
        == (SESSION_B, UPSTREAM_B, 0)
        for line in lines
    )
    assert sorted({line.slot for line in lines}) == ["fact", "full_detail", "normal"]
    assert all((line.query is None) == (line.slot != "fact") for line in lines)


def test_a_candidate_under_the_floor_or_declined_is_a_dropped_line_with_no_vector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A query one scorer rates zero has a mean under the floor and no vector, since it is never embedded; one a scorer declines carries None under that scorer and no vector; both are dropped lines beside the kept ones."""

    out = tmp_path / "records.jsonl"
    yes = {"grounded": 0.9, "specific": 0.9, "no_leakage": 0.9}
    zero = {"grounded": 0.0, "specific": 0.0, "no_leakage": 0.0}
    nulls = dict.fromkeys(yes)
    entries = [zero, yes, nulls, yes, yes, yes]
    scripted(
        tmp_path,
        monkeypatch,
        {
            score_request(SESSION_B, SCORER_B.id): {
                "json": {str(number): entry for number, entry in enumerate(entries, 1)}
            }
        },
    )

    draft(options(out, paths=(LOG_B,), candidates=1, queries=3))

    by_text = {line.text: line for line in candidates_of(out) if line.slot != "fact"}
    under = by_text[query(SESSION_B, "a", 1)]
    declined = by_text[query(SESSION_B, "b", 1)]
    assert (under.scores, under.vector, under.outcome) == (
        {"scorer-a": 0.9, "scorer-b": 0.0},
        None,
        "dropped",
    )
    assert (declined.scores, declined.vector, declined.outcome) == (
        {"scorer-a": 0.9, "scorer-b": None},
        None,
        "dropped",
    )
    assert by_text[query(SESSION_B, "c", 1)].outcome == "kept"


def test_a_dropped_sessions_candidates_are_written_as_dropped_and_a_dry_run_writes_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session dropped as too thin still leaves its scored candidates in the file, every one dropped, so a re-tune sees what the run saw; a dry run opens no sink and writes no candidates file."""

    out = tmp_path / "records.jsonl"
    weak = {"json": {"queries": ["weak one", "weak two"], "full_detail": "weak all"}}
    scripted(
        tmp_path,
        monkeypatch,
        {f"{SESSION_B}:queries:{n}:drafter-{d}": weak for n in (0, 1) for d in "abc"},
    )

    report = draft(options(out, paths=(LOG_B,)))
    planned = tmp_path / "planned.jsonl"
    plan(options(planned, paths=(LOG_B,), scripts=FORBIDDEN_SCRIPTS))

    lines = candidates_of(out)
    assert report.dropped == {"reader": {"under-standard": 1}}
    assert [line.drop for line in dropped_of(out)] == [UnderStandard(short="queries")]
    assert len(lines) == 2 * 9
    assert {line.outcome for line in lines} == {"dropped"}
    assert not candidates_path(planned).exists()


def test_an_embed_failure_after_the_scorers_answered_keeps_every_score_in_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The embedder failing past the retries on one of session B's nine candidate queries fails the session, and the nine candidates are still written with both scorers' scores, no vector and the outcome dropped.

    A file written after the embedding alone lost all nine.
    """

    out = tmp_path / "records.jsonl"
    scripted(
        tmp_path,
        monkeypatch,
        {
            query_request(SESSION_B, "b"): {
                "json": {
                    "queries": [
                        f"x [embed fail] {QUERY_MARKERS} [vec x]",
                        f"y {QUERY_MARKERS} [vec y]",
                    ],
                    "full_detail": f"z {QUERY_MARKERS} [vec z]",
                }
            }
        },
    )

    report = draft(options(out, paths=(LOG_B,)))

    lines = candidates_of(out)
    assert [failed.source_id for failed in report.failed] == [UPSTREAM_B]
    assert len(lines) == 9
    assert all(
        set(line.scores) == {"scorer-a", "scorer-b"}
        and line.score == 0.9
        and line.vector is None
        and line.outcome == "dropped"
        for line in lines
    )


def kept_prompts_of_session_b() -> list[str]:
    """Session B's five kept queries in walk order, as the expected records file holds them."""

    for line in EXPECTED_RECORDS.split("\n"):
        if not line:
            continue

        record = BuildRecord.model_validate_json(line)
        if record.source_id == UPSTREAM_B and record.trajectory is not None:
            return [item.prompt for item in record.trajectory.queries]

    raise AssertionError("session B is in the expected records")


def test_one_fact_batch_failing_after_the_others_answered_keeps_their_scores_in_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second scorer failing past the retries on the fourth of five fact batches fails the session with that batch named, and the four batches every scorer answered are still written.

    Their twenty-four facts with both scores and no vector, dropped, beside the nine embedded
    queries.

    A failure raised as the scorer's records came in lost all twenty-four.
    """

    out = tmp_path / "records.jsonl"
    prompts = kept_prompts_of_session_b()
    fourth = score_request(SESSION_B, SCORER_B.id, prompts[3], place=3)
    scripted(tmp_path, monkeypatch, {fourth: {"status": 503}})

    report = draft(options(out, paths=(LOG_B,)))

    lines = candidates_of(out)
    facts = [line for line in lines if line.slot == "fact"]
    assert [failed.error for failed in report.failed] == [
        f"score batch 4 of 5 failed, scorer {SCORER_B}: HTTP 503"
    ]
    assert report.scorer_failures == {str(SCORER_B): 1}
    assert (len(lines), len(facts)) == (9 + 24, 24)
    assert {line.query for line in facts} == {prompts[i] for i in (0, 1, 2, 4)}
    assert all(
        set(line.scores) == {"scorer-a", "scorer-b"}
        and line.score == 0.9
        and line.vector is None
        and line.outcome == "dropped"
        for line in facts
    )
    assert all(line.vector is not None for line in lines if line.slot != "fact")


def test_two_fact_batches_of_one_scorer_failing_count_two_under_it_and_the_line_names_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second scorer failing on the second fact batch past the retries and answering the fourth with no text: the session's line names the second batch.

    The report counts both replies under that scorer and none under the first, which answered
    every batch.
    """

    out = tmp_path / "records.jsonl"
    prompts = kept_prompts_of_session_b()
    second = score_request(SESSION_B, SCORER_B.id, prompts[1], place=1)
    fourth = score_request(SESSION_B, SCORER_B.id, prompts[3], place=3)
    scripted(tmp_path, monkeypatch, {second: {"status": 503}, fourth: {"text": ""}})

    report = draft(options(out, paths=(LOG_B,)))

    assert [(failed.error, failed.scorers) for failed in report.failed] == [
        (
            f"score batch 2 of 5 failed, scorer {SCORER_B}: HTTP 503",
            {str(SCORER_B): 2},
        )
    ]
    assert report.scorer_failures == {str(SCORER_B): 2}


@pytest.mark.parametrize(
    ("scripted_batch", "error", "kept_places"),
    [
        (
            ("b", 4, {"outside": True}),
            "score request 5 of 5: the route answered outside its shape",
            (0, 1, 2, 3),
        ),
        (
            ("a", 1, {"status": 503}),
            "score batch 2 of 5 failed, scorer example:scorer-a: HTTP 503",
            (0, 2, 3, 4),
        ),
    ],
    ids=[
        "the second scorer refused on the fifth batch after the others answered",
        "the first scorer failing on the second batch",
    ],
)
def test_a_refused_or_failed_fact_batch_keeps_every_batch_the_scorers_answered(
    scripted_batch: tuple[str, int, dict[str, object]],
    error: str,
    kept_places: tuple[int, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scorer's request the route answers outside its shape, which the call refuses and the run raises on, or a scorer's status past the retries, ends the session with that request named.

    And every fact batch both scorers answered is still written with its scores beside the nine
    embedded queries.

    The refusal once raised out of the run before any of that round's batches reached the file,
    losing the twenty-four scored facts.
    """

    out = tmp_path / "records.jsonl"
    prompts = kept_prompts_of_session_b()
    scorer, place, script = scripted_batch
    scripted(
        tmp_path,
        monkeypatch,
        {
            score_request(
                SESSION_B, f"scorer-{scorer}", prompts[place], place=place
            ): script
        },
    )

    report = draft(options(out, paths=(LOG_B,)))

    lines = candidates_of(out)
    facts = [line for line in lines if line.slot == "fact"]
    assert [failed.error for failed in report.failed] == [error]
    assert (len(lines), len(facts)) == (9 + 24, 24)
    assert {line.query for line in facts} == {prompts[i] for i in kept_places}
    assert all(
        set(line.scores) == {"scorer-a", "scorer-b"}
        and line.score == 0.9
        and line.vector is None
        and line.outcome == "dropped"
        for line in facts
    )


@pytest.mark.parametrize(
    "alias", ["records", "report"], ids=["the records file", "its report"]
)
def test_a_candidates_file_hard_linked_to_the_records_file_or_its_report_is_refused_before_any_write(
    alias: str, tmp_path: Path
) -> None:
    """A hard link at the candidates name to the records file or to its report is two names of one file, which no resolved path tells apart.

    The run refuses it by the files' identities before the census and the first report write,
    and the linked file keeps its bytes.

    Through the link a second session's candidates were appended to the records file, and the
    final report overwrote every candidate.
    """

    out = tmp_path / "records.jsonl"
    target = out if alias == "records" else report_path(out)
    target.write_text("kept\n", encoding="utf-8")
    os.link(target, candidates_path(out))

    with pytest.raises(ValueError) as refused:
        draft(options(out, paths=(LOG_B,)))

    said = "the candidates file beside records.jsonl: one file with the records file or its report"
    assert str(refused.value) == said
    assert target.read_text(encoding="utf-8") == "kept\n"


@pytest.mark.parametrize(
    "alias", ["records", "report"], ids=["the records file", "its report"]
)
def test_a_candidates_file_that_is_the_records_file_or_its_report_is_refused_before_any_write(
    alias: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A link at the candidates name to the records file or to its report is refused by the run before the census and the first report write, and by the parser before any walk, naming the records file as typed and the kind.

    Through the alias a run corrupted the records file, and the final report overwrote every
    candidate.
    """

    out = tmp_path / "records.jsonl"
    target = out if alias == "records" else report_path(out)
    candidates_path(out).symlink_to(target)

    with pytest.raises(ValueError) as refused:
        draft(options(out, paths=(LOG_B,)))
    with pytest.raises(SystemExit) as usage:
        build_parser().parse_args(
            [
                "root",
                "draft",
                "--log-folder",
                str(LOGS),
                "--out",
                str(out),
                *MODELS_ARGV,
            ]
        )

    said = "the candidates file beside records.jsonl: one file with the records file or its report"
    assert str(refused.value) == said
    assert usage.value.code == 2
    assert said in capsys.readouterr().err
    assert not out.exists() and not report_path(out).exists()


@pytest.mark.parametrize(
    "in_checkout", [False, True], ids=["outside any checkout", "in an ignored folder"]
)
@pytest.mark.parametrize(
    ("planted", "kind"),
    [
        pytest.param("a folder", "a folder, not a file", id="a folder elsewhere"),
        pytest.param(
            "a file",
            "a link out of the records file's folder",
            id="a file in another folder",
        ),
        pytest.param(
            "under a file",
            "a link out of the records file's folder",
            id="a path under a plain file",
        ),
    ],
)
def test_a_link_at_the_candidates_name_is_resolved_and_held_to_the_records_folder(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    planted: str,
    kind: str,
    in_checkout: bool,
) -> None:
    """A link at the candidates file's name is followed to its destination and held to the records file's folder: a folder is refused as one, a file in another folder or a path under a plain file as a link out of the folder.

    The run refuses it before any append and the parser before any walk, each placing it beside
    the records file by the name the operator typed and the kind, never the destination; with
    the records file in a folder git ignores inside a checkout, the kind is the same, since git
    is asked last and only about a file in that folder.
    """

    folder = tmp_path
    if in_checkout:
        checkout = tmp_path / "checkout"
        folder = checkout / "work"
        folder.mkdir(parents=True)
        (checkout / ".gitignore").write_text("work/\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    out = folder / "records.jsonl"
    elsewhere = tmp_path / "elsewhere"
    if planted == "a folder":
        elsewhere.mkdir()
        target = elsewhere
    elif planted == "a file":
        elsewhere.mkdir()
        target = elsewhere / "kept.txt"
        target.write_text("kept\n", encoding="utf-8")
    else:
        elsewhere.write_text("kept\n", encoding="utf-8")
        target = elsewhere / "under"
    candidates_path(out).symlink_to(target)

    with pytest.raises(ValueError) as refused:
        draft(options(out, paths=(LOG_B,)))
    with pytest.raises(SystemExit) as usage:
        build_parser().parse_args(
            [
                "root",
                "draft",
                "--log-folder",
                str(LOGS),
                "--out",
                str(out),
                *MODELS_ARGV,
            ]
        )

    said = f"the candidates file beside records.jsonl: {kind}"
    assert str(refused.value) == said
    assert usage.value.code == 2
    assert said in capsys.readouterr().err
    assert "elsewhere" not in str(refused.value)
    assert not out.exists()


def test_the_candidates_file_replays_the_selection_from_its_score_and_vector_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The walk over the file's query lines, each as its score and vector, at the run's two cutoffs keeps the records file's five queries in order, with a pilot scorer's zeros on every line.

    The mean over every score in scores would keep none at a floor of 0.8 where the run's score
    keeps all five.
    """

    out = tmp_path / "records.jsonl"
    scripted(
        tmp_path,
        monkeypatch,
        {
            score_request(SESSION_B, PILOT.id): {
                "json": {str(number): ZERO for number in range(1, 10)}
            }
        },
    )

    draft(options(out, paths=(LOG_B,), pilot_scorers=[PILOT]))

    queries = [line for line in candidates_of(out) if line.slot != "fact"]
    items = [
        Scored(
            Candidate(line.text, line.drafter, line.slot),
            line.score,
            None if line.vector is None else tuple(line.vector),
        )
        for line in queries
    ]
    replayed = Slots.filled(walked(items, 0.5, 0.9), 4, 1)
    assert [item.text for item in replayed.kept] == prompts_of(out)[0]
    assert all(line.score == 0.9 for line in queries)
    naive = [sum(line.scores.values()) / len(line.scores) for line in queries]
    assert all(mean < 0.8 for mean in naive) and len(walked(items, 0.8, 0.9)) == 9


def test_an_unterminated_last_line_of_the_candidates_file_is_ended_before_the_append(
    tmp_path: Path,
) -> None:
    """A candidates file whose last line lacks its newline, a run cut mid-write, gets the newline before the next session's lines are appended, so no two lines share one: a resume read "line 39 Extra data" where they merged."""

    out = tmp_path / "records.jsonl"
    candidates_path(out).write_text('{"planted": true}', encoding="utf-8")

    draft(options(out, paths=(LOG_B,)))

    lines = candidates_path(out).read_text(encoding="utf-8").split("\n")
    assert lines[0] == '{"planted": true}'
    assert len([line for line in lines if line]) == 1 + 39
    assert all(CandidateRecord.model_validate_json(line) for line in lines[1:] if line)


class CutShort:
    """A stand-in for the candidates log's raw file: the first write puts ten bytes in and refuses the rest with the planted errno, as a full disk cuts a write short; every later call is the file's."""

    def __init__(self, file: IO[bytes]) -> None:
        self.file = file
        self.cut = False

    def write(self, data: bytes) -> int:
        if not self.cut:
            self.cut = True
            self.file.write(bytes(data[:10]))
            raise OSError(errno.ENOSPC, "planted")

        return self.file.write(data)

    def __getattr__(self, name: str) -> object:
        return getattr(self.file, name)


def test_a_refused_write_of_a_sessions_candidates_leaves_the_file_and_cuts_the_log_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The system cutting a session's candidate lines short, before its records line is written, leaves the records file as it was and the log without the session, said as the candidates file and the kind.

    The rerun drafts the session again and both files hold it. Before the fix the part was promoted with a line whose candidates the log lacked, so a resume
    saw the session complete and its candidates were lost for good; and the cut write's bytes
    stayed in the log as a torn line.
    """

    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(LOG_A,)))
    before = (out.read_bytes(), candidates_path(out).read_bytes())
    opened = draft_run.appended

    def planted(given: GivenFile) -> CandidatesWrite:
        log = opened(given)
        log.file = CutShort(log.file)
        return log

    monkeypatch.setattr(draft_run, "appended", planted)
    with pytest.raises(
        OSError, match=r"^records\.candidates\.jsonl: No space left on device$"
    ):
        draft(options(out, paths=(LOG_A, LOG_B)))

    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert (out.read_bytes(), candidates_path(out).read_bytes()) == before
    assert (beside.interrupted, beside.kept) == (True, [])

    monkeypatch.setattr(draft_run, "appended", opened)
    again = draft(options(out, paths=(LOG_A, LOG_B)))

    assert again.kept == [UPSTREAM_B] and out.read_bytes().count(b"\n") == 2
    assert {line.source_id for line in candidates_of(out)} == {UPSTREAM_A, UPSTREAM_B}


def test_the_cap_met_mid_session_keeps_every_score_in_hand_and_fails_the_session_under_its_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--max-calls met by the estimate and passed by retried sends ends the run on the cap: every candidate the scorers saw, the uncapped run's exact set, is in the file, dropped, the session is failed under the cap's words, and the refusal goes on.

    Before the fix the refusal bypassed the session's handlers: no candidate reached the writer
    and the session ended with no line in the report.
    """

    out = tmp_path / "records.jsonl"
    draft(options(tmp_path / "uncapped.jsonl", paths=(LOG_B,)))
    seen = {
        (line.slot, line.query, line.text)
        for line in candidates_of(tmp_path / "uncapped.jsonl")
    }
    planned = plan(options(out, paths=(LOG_B,))).estimate
    calls = sum(model.calls for model in planned.models.values())
    scripted(
        tmp_path,
        monkeypatch,
        {
            score_request(SESSION_B, SCORER_A.id): {"status": 429, "times": 2},
            score_request(SESSION_B, SCORER_B.id): {"status": 429, "times": 2},
        },
    )

    with pytest.raises(
        ValueError,
        match=r"^the next send would pass --max-calls \d+: \d+ sent, \d+ open, at session \w+ in the \w+ stage$",
    ) as refused:
        draft(options(out, paths=(LOG_B,), max_calls=calls))

    lines = candidates_of(out)
    beside = Report.model_validate_json(report_path(out).read_text(encoding="utf-8"))
    assert {(line.slot, line.query, line.text) for line in lines} == seen
    assert {line.outcome for line in lines} == {"dropped"}
    assert {line.score for line in lines} == {0.9}
    assert [failed.error for failed in beside.failed] == [str(refused.value)]
    assert (beside.interrupted, beside.kept, out.read_bytes()) == (True, [], b"")


@pytest.mark.parametrize(
    ("name", "planted", "number"),
    [
        pytest.param(
            "records.jsonl", "self", errno.ELOOP, id="a link at the name to itself"
        ),
        pytest.param(
            "x" * 240 + ".jsonl",
            None,
            errno.ENAMETOOLONG,
            id="a records name the candidates suffix takes past the system's limit",
        ),
    ],
)
def test_the_systems_refusal_at_the_candidates_name_is_said_by_its_place_and_the_errno_words(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    planted: str | None,
    number: int,
) -> None:
    """The system refusing the candidates file's destination, a link loop or a name too long, is said by the candidates file beside the records file and the errno's words, at the run and at the door alike.

    Before the fix the output rule's refusal was re-said by a closed set of kinds, a folder or a
    file git would track, which none of these is.
    """

    out = tmp_path / name
    if planted == "self":
        candidates_path(out).symlink_to(candidates_path(out).name)

    with pytest.raises(OSError) as refused:
        draft(options(out, paths=(LOG_B,)))
    with pytest.raises(SystemExit) as usage:
        build_parser().parse_args(
            [
                "root",
                "draft",
                "--log-folder",
                str(LOGS),
                "--out",
                str(out),
                *MODELS_ARGV,
            ]
        )

    said = f"the candidates file beside {name}: {os.strerror(number)}"
    assert str(refused.value) == said
    assert usage.value.code == 2
    assert said in capsys.readouterr().err
    assert not out.exists()


def test_two_attempts_of_one_session_carry_two_tokens_and_the_last_block_is_its_current_lines(
    tmp_path: Path,
) -> None:
    """A session drafted again, its records file and report gone and the log kept, appends a second block under a second attempt token, so a reader tells the two blocks apart and takes the last as the session's current lines.

    Before the fix the two blocks were the same bytes as one attempt with twice the drafters,
    and no reader could take the latest lines the docstrings promised.
    """

    out = tmp_path / "records.jsonl"
    draft(options(out, paths=(LOG_B,)))
    first = candidates_of(out)
    out.unlink()
    report_path(out).unlink()

    draft(options(out, paths=(LOG_B,)))

    lines = candidates_of(out)
    tokens = [line.attempt for line in lines]
    assert len(lines) == 2 * len(first) and len(set(tokens)) == 2
    assert tokens[: len(first)] == [first[0].attempt] * len(first)
    assert tokens[len(first) :] == [tokens[-1]] * len(first)
    assert [line.text for line in lines[len(first) :]] == [line.text for line in first]


def test_a_read_the_system_refuses_at_the_report_destination_is_a_usage_error_at_the_door(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The system refusing the stat that tells the report's destination from the other two, read inside the candidates file's own check, makes the parser exit 2 with the report's place beside the records file as typed and the kind, as any usage error does.

    The OS error of the check once escaped the door and ended the command at exit 1 through its
    last handler, and the check once read the report under the records file's own name.
    """

    out = tmp_path / "records.jsonl"
    stat = Path.stat

    def refusing(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self.name.endswith(".report.json"):
            raise PermissionError(errno.EACCES, "planted")
        return stat(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", refusing)

    with pytest.raises(SystemExit) as usage:
        build_parser().parse_args(
            [
                "root",
                "draft",
                "--log-folder",
                str(LOGS),
                "--out",
                str(out),
                *MODELS_ARGV,
            ]
        )

    err = capsys.readouterr().err
    assert usage.value.code == 2
    assert f"the report beside records.jsonl: {os.strerror(errno.EACCES)}" in err
    assert "planted" not in err and str(tmp_path) not in err


def test_a_candidate_line_refuses_a_vector_that_is_not_finite() -> None:
    """The vector is the embedder's own contract, at least one float and every one finite, so a hand-edited line with a NaN, an infinity or no float is refused where a replay would compute a cosine of NaN or divide by nothing."""

    line = {
        "session_sha256": "0" * 64,
        "source_id": "u",
        "attempt": "0123abcd",
        "round": 0,
        "slot": "normal",
        "query": None,
        "text": "t",
        "drafter": {"id": "m", "reasoning": "low"},
        "scores": {"s": 0.5},
        "score": 0.5,
        "vector": [0.6, 0.8],
        "outcome": "kept",
        "thresholds": {"score": 0.5, "similarity": 0.9},
    }

    assert CandidateRecord.model_validate(line, context=READ_BACK).vector == [
        0.6,
        0.8,
    ]
    for bad in ([math.nan, 0.8], [math.inf, 0.8], []):
        with pytest.raises(ValidationError, match="vector"):
            CandidateRecord.model_validate({**line, "vector": bad}, context=READ_BACK)
    read = CandidateRecord.model_validate(line, context=READ_BACK)
    assert json.loads(read.model_dump_json())["vector"] == [0.6, 0.8]


def test_a_link_at_the_report_name_out_of_the_records_folder_is_refused_at_the_door_by_the_reports_place(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A link at the report's name to a file in another folder is followed and refused by the parser before any walk, placed as the report beside the records file and the house's words, never the destination.

    The door once asked git about the report's name alone and let the link through, where a run
    would have written the report over the file. A folder or an unreadable file at the report's
    destination stays the run's read to say, by the OS kind, as tests/test_resume_reads.py pins
    it.
    """

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    planted = elsewhere / "planted-page.md"
    planted.write_text("kept\n", encoding="utf-8")
    out = tmp_path / "records.jsonl"
    report_path(out).symlink_to(planted)

    with pytest.raises(SystemExit) as usage:
        build_parser().parse_args(
            [
                "root",
                "draft",
                "--log-folder",
                str(LOGS),
                "--out",
                str(out),
                *MODELS_ARGV,
            ]
        )

    err = capsys.readouterr().err
    assert usage.value.code == 2
    assert (
        "the report beside records.jsonl: a link out of the records file's folder"
        in err
    )
    assert "planted" not in err and "elsewhere" not in err
    assert planted.read_text(encoding="utf-8") == "kept\n" and not out.exists()


def test_a_link_loop_at_the_report_name_is_said_as_the_report_beside_the_records_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A link at the report's name that points at itself is the system's refusal of the report's read, said as the report beside the records file and the errno's words, at the run and at the door alike.

    Before the fix the three files' identity check read the report under the records file's
    name, so the line blamed the records file for the report's loop.
    """

    out = tmp_path / "records.jsonl"
    report_path(out).symlink_to(report_path(out).name)

    with pytest.raises(OSError) as refused:
        draft(options(out, paths=(LOG_B,)))
    with pytest.raises(SystemExit) as usage:
        build_parser().parse_args(
            [
                "root",
                "draft",
                "--log-folder",
                str(LOGS),
                "--out",
                str(out),
                *MODELS_ARGV,
            ]
        )

    said = f"the report beside records.jsonl: {os.strerror(errno.ELOOP)}"
    assert str(refused.value) == said
    assert usage.value.code == 2
    assert said in capsys.readouterr().err
    assert not out.exists()

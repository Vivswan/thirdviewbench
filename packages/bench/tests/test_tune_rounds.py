"""The rounds log.

Bound to one loop and in order, appended under an exclusive lock, the incumbent moved by an
acceptance alone, the section frozen after three consecutive rejections or five rounds and never
lifted, every picked candidate file and its runs pinned by sha256, every logged summary matched
against its hashed gate record. A selection is admitted only when every candidate carries a
passing validation of this round against the round's canonical bundle, its pick and advance are
what its own scores give, its numbers are what their parts give and its incumbent is the log's by
sha, runs and score. A verdict is admitted only when its numbers and word are what its own checks
give, its runs and scores the pinned ones and its validation the selection's.
"""

import fcntl
import json
import threading
import time
from pathlib import Path

import pytest
from helpers.denial import no_descriptor_left
from helpers.tune import (
    INCUMBENT_SCORE,
    KL_STUB,
    STEP,
    candidate_file,
    given,
    log_of,
    loop_stub,
    pinned,
    round0_stub,
    selection_stub,
    truths_of,
    tune_entry_stub,
    val_score_stub,
    validation_stub,
    verdict_stub,
)
from pydantic import BaseModel

from thirdviewbench.contracts.tune.gate import GateVerdict, Selection, TuneEntry
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord
from thirdviewbench.contracts.tune.loop import Loop
from thirdviewbench.contracts.tune.rounds import (
    RoundRecord,
    SectionRound,
    SectionStatus,
)
from thirdviewbench.data.tune.constants import FIND, LAMBDA_KL
from thirdviewbench.data.tune.rounds import (
    append_round,
    moved_files,
    read_rounds,
    require_log,
    round_of,
    status_words,
    statuses_of,
)
from thirdviewbench.data.tune.util import GivenPath

TRUTH = truths_of(48)


def written[Record: BaseModel](
    tmp_path: Path, name: str, record: Record
) -> tuple[Record, Path]:
    """A record written under tmp_path, with its path."""

    path = tmp_path / name
    path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return record, path


def admitted(
    tmp_path: Path,
    loop: Loop,
    name: str,
    score: float,
    number: int = 1,
    baseline: CandidateFile | None = None,
) -> TuneEntry:
    """A validated candidate entry for the round against the baseline given, the loop's without one, its validation written."""

    candidate = candidate_file(name, folder=tmp_path)
    validation = validation_stub(loop, number, candidate, baseline or loop.baseline)
    _, path = written(tmp_path, f"validation-{name}.json", validation)

    return tune_entry_stub(
        name, score=score, loop=loop, folder=tmp_path, validation=pinned(path)
    )


def test_the_log_reads_in_order_for_one_loop_and_refuses_a_gap_or_another_loop(
    tmp_path: Path,
) -> None:
    """A line whose round is not the next, or whose loop is another, is named by path and line."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    rounds = log_of(tmp_path, ["lost"] * 2, loop)
    path = tmp_path / "rounds.jsonl"
    lines = [
        rounds[0].model_dump_json(),
        rounds[1].model_copy(update={"round": 3}).model_dump_json(),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    other = tmp_path / "other.jsonl"
    other.write_text(
        rounds[0].model_copy(update={"loop": "ff" * 32}).model_dump_json() + "\n",
        encoding="utf-8",
    )

    assert read_rounds(given(tmp_path / "none.jsonl"), loop) == []
    with pytest.raises(
        ValueError, match=r"rounds.jsonl:2: round 3 where round 2 is next"
    ):
        read_rounds(given(path), loop)
    with pytest.raises(ValueError, match=r"^other\.jsonl:1: belongs to another loop$"):
        read_rounds(given(other), loop)


def test_the_incumbent_moves_on_an_acceptance_alone(tmp_path: Path) -> None:
    """A rejected Val verdict and a Tune loss both leave the incumbent; an acceptance makes the pick the incumbent after, by its file, with its Tune and Val runs and scores pinned in the log for the rounds that follow."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    rounds = log_of(tmp_path, ["rejected", "accepted", "rejected", "lost"], loop)
    statuses = statuses_of(rounds, loop)
    first, second, third, fourth = (record.sections[FIND] for record in rounds)
    assert first.incumbent_after.name == "baseline"
    assert first.advanced and first.gate is not None
    assert first.gate.resamples == loop.resamples
    assert first.gate.candidate_runs == loop.runs["val"]
    assert first.candidate_tune_runs is not None
    assert first.candidate_tune_runs["random"] == loop.runs["random"]
    assert second.incumbent_after.name == "c2"
    assert second.gate is not None and third.gate is not None
    assert second.gate.candidate_val_score == pytest.approx(INCUMBENT_SCORE + STEP)
    assert third.gate.incumbent_val_score == pytest.approx(INCUMBENT_SCORE + STEP)
    assert not fourth.advanced
    assert fourth.incumbent_after.name == "c2"
    assert second.candidate is not None
    assert statuses[FIND].incumbent.sha256 == second.candidate.sha256
    assert statuses[FIND].status == "open"
    assert statuses[FIND].consecutive_rejections == 2


def test_three_consecutive_rejections_freeze_and_an_acceptance_resets_the_count(
    tmp_path: Path,
) -> None:
    """The section freezes at its third straight rejection, a Tune loss counting as one; an acceptance in between resets the count; a frozen section plays no further round."""

    loop = loop_stub(TRUTH, folder=tmp_path)

    frozen = statuses_of(log_of(tmp_path, ["lost", "rejected", "lost"], loop), loop)
    reset = statuses_of(
        log_of(tmp_path / "reset", ["rejected", "accepted", "lost", "rejected"], loop),
        loop,
    )

    assert frozen[FIND].status == "frozen"
    assert status_words(frozen[FIND]) == "3 consecutive rejected rounds"
    assert frozen[FIND].incumbent.name == "baseline"
    assert reset[FIND].status == "open"
    assert reset[FIND].consecutive_rejections == 2
    assert reset[FIND].incumbent.name == "c2"
    with pytest.raises(
        ValueError, match="the section is frozen: the loop is over, the lock is next"
    ):
        log_of(tmp_path / "fourth", ["lost", "rejected", "lost", "lost"], loop)


def test_five_rounds_freeze_the_section_and_a_sixth_is_neither_played_nor_read(
    tmp_path: Path,
) -> None:
    """Alternating acceptances and rejections reach the round cap with the fifth round's gate recorded; the sixth round refuses the frozen section, and a record or status numbered past the cap is refused by the contract."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    script = ["accepted", "rejected", "accepted", "rejected", "accepted"]

    rounds = log_of(tmp_path, script, loop)
    statuses = statuses_of(rounds, loop)
    sixth_record = {**rounds[-1].model_dump(), "round": 6}
    sixth_status = {**statuses[FIND].model_dump(), "rounds_played": 6}

    assert statuses[FIND].status == "frozen"
    assert status_words(statuses[FIND]) == "5 rounds played"
    assert statuses[FIND].incumbent.name == "c5"
    assert rounds[-1].round == 5
    assert rounds[-1].sections[FIND].gate is not None
    with pytest.raises(
        ValueError, match="the section is frozen: the loop is over, the lock is next"
    ):
        round_of(rounds, loop, round0_stub(), {}, {})
    with pytest.raises(ValueError, match="less than or equal to 5"):
        RoundRecord.model_validate(sixth_record)
    with pytest.raises(ValueError, match="less than or equal to 5"):
        SectionStatus.model_validate(sixth_status)


def test_a_selection_is_admitted_only_as_its_own_scores_and_validations_give_it(
    tmp_path: Path,
) -> None:
    """Each refused by name.

    Codex's loser named over a winner, an advance its scores do not give, an unvalidated
    candidate, a candidate validated under another round's bundle, an incumbent Tune score other
    than the pinned one, a Tune_score other than its formula, another loop, round or incumbent,
    other incumbent Tune runs than the pinned ones, a frozen section, an open section without one,
    and an advance without a verdict.
    """

    loop = loop_stub(TRUTH, folder=tmp_path)
    round0 = round0_stub()
    incumbent = tune_entry_stub("baseline", score=0.5, loop=loop)
    winner = admitted(tmp_path, loop, "w", 0.6)
    loser = admitted(tmp_path, loop, "l", 0.4)

    def refused(
        name: str,
        selection: Selection,
        problem: str,
        rounds: list[RoundRecord] | None = None,
    ) -> None:
        record, path = written(tmp_path, name, selection)
        with pytest.raises(ValueError, match=problem):
            round_of(rounds or [], loop, round0, {FIND: (record, given(path))}, {})

    sound = selection_stub(incumbent, [winner, loser], loop_id=loop.id)
    refused(
        "loser.json",
        sound.model_copy(update={"picked": loser.candidate}),
        "picked: is not the candidate the scores pick",
    )
    refused(
        "advance.json",
        sound.model_copy(update={"advances": False}),
        "advances: is not what the scores give",
    )
    unvalidated = tune_entry_stub("u", score=0.7, loop=loop, folder=tmp_path)
    refused(
        "unvalidated.json",
        selection_stub(incumbent, [unvalidated], loop_id=loop.id),
        "unvalidated.json: candidate 1: entered the selection unvalidated",
    )
    stale = admitted(tmp_path, loop, "s", 0.7, number=2)
    refused(
        "stale.json",
        selection_stub(incumbent, [stale], loop_id=loop.id),
        "is of round 2, not 1",
    )
    refused(
        "score.json",
        selection_stub(
            tune_entry_stub("baseline", score=0.55, loop=loop),
            [winner],
            loop_id=loop.id,
        ),
        "incumbent Tune_score 0.55 is not the pinned 0.5",
    )
    forged = winner.model_copy(deep=True)
    forged.tune.score = 0.9
    refused(
        "formula.json",
        selection_stub(incumbent, [forged], loop_id=loop.id),
        "score: is not what the formula gives",
    )
    refused(
        "other-loop.json",
        selection_stub(incumbent, [winner], loop_id="ff" * 32),
        "belongs to another loop",
    )
    refused(
        "other-round.json",
        selection_stub(incumbent, [winner], number=2, loop_id=loop.id),
        "made for round 2, not round 1",
    )
    refused(
        "other-incumbent.json",
        selection_stub(
            tune_entry_stub("someone", score=0.5, loop=loop), [winner], loop_id=loop.id
        ),
        "other-incumbent.json: the selection's incumbent is not the log's",
    )
    other_runs = incumbent.model_copy(
        update={"runs": {"random": {}, "keyword": dict(loop.runs["keyword"])}}
    )
    refused(
        "other-runs.json",
        selection_stub(other_runs, [winner], loop_id=loop.id),
        "incumbent Tune runs are not the pinned ones",
    )
    refused("advancing.json", sound, "a pick that advanced has a gate verdict")

    with pytest.raises(ValueError, match="find is open and needs its Tune selection"):
        round_of([], loop, round0, {}, {})

    frozen = log_of(tmp_path / "frozen", ["lost"] * 3, loop)
    refused("frozen.json", sound, "the section is frozen: the loop is over", frozen)


class Bench:
    """A round-1 selection of one admitted winner with a sound accepting verdict, and the refusal of a verdict in its place."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.loop = loop_stub(TRUTH, folder=tmp_path)
        self.round0 = round0_stub()
        self.incumbent = tune_entry_stub("baseline", score=0.5, loop=self.loop)
        self.winner = admitted(tmp_path, self.loop, "w", 0.9)
        self.selection, self.selection_path = written(
            tmp_path,
            "selection.json",
            selection_stub(self.incumbent, [self.winner], loop_id=self.loop.id),
        )
        assert self.winner.validation is not None
        self.sound = verdict_stub(
            self.winner.candidate,
            self.loop.baseline,
            True,
            (pinned(self.selection_path), self.winner.validation),
            self.loop,
        )

    def round(self, verdict: tuple[GateVerdict, Path]) -> RoundRecord:
        """Round 1 from the bench's selection and the verdict given."""

        record, path = verdict

        return round_of(
            [],
            self.loop,
            self.round0,
            {FIND: (self.selection, given(self.selection_path))},
            {FIND: (record, given(path))},
        )

    def refused(self, name: str, verdict: GateVerdict, problem: str) -> None:
        """The verdict, written under the name, is refused by the problem."""

        record = written(self.tmp_path, name, verdict)
        with pytest.raises(ValueError, match=problem):
            self.round(record)


def test_a_verdict_is_admitted_only_as_its_own_checks_give_it(tmp_path: Path) -> None:
    """Each refused by name before it enters the log.

    Codex's flipped verdict, a word of accepted with both checks false; a delta other than its
    scores give; a one-resample run; another seed; another baseline or candidate; another floor; a
    validation other than the selection's, of another round, or failed.
    """

    bench = Bench(tmp_path)
    loop, winner, sound = bench.loop, bench.winner, bench.sound
    refused = bench.refused

    flipped = sound.model_copy(deep=True)
    flipped.reading.clears_delta = False
    flipped.reading.clears_bootstrap = False
    refused(
        "flipped.json",
        flipped,
        "clears_delta: is not what the delta and the floor give",
    )

    word = sound.model_copy(deep=True)
    word.reading.verdict = "rejected"
    refused("word.json", word, "verdict: is not what the two checks give")

    delta = sound.model_copy(deep=True)
    delta.reading.delta = 0.3
    refused("delta.json", delta, "reading.delta: is not the difference of the scores")

    one_resample = sound.model_copy(deep=True)
    one_resample.reading.bootstrap.resamples = 1
    refused("one.json", one_resample, "ran 1 resamples, not the loop's 10")

    other_seed = sound.model_copy(deep=True)
    other_seed.reading.bootstrap.seed = 99
    refused("seed.json", other_seed, "under the seed 99, not the loop's 1")

    refused(
        "baseline.json",
        sound.model_copy(update={"baseline": candidate_file("other")}),
        "baseline is not the loop's",
    )
    refused(
        "candidate.json",
        sound.model_copy(update={"candidate": candidate_file("other")}),
        "the verdict gates another candidate than the selection's pick",
    )

    other_floor = sound.model_copy(deep=True)
    other_floor.reading.section_run_spread = 0.5
    other_floor.reading.delta_floor = 0.5
    other_floor.reading.clears_delta = False
    other_floor.reading.verdict = "rejected"
    refused("floor.json", other_floor, "section_run_spread 0.5 is not Round 0's 0.0")

    bare_floor = sound.model_copy(deep=True)
    bare_floor.reading.delta_floor = 0.5
    refused(
        "bare-floor.json",
        bare_floor,
        "delta_floor: is not what the section_run_spread gives",
    )

    other = admitted(tmp_path, loop, "o", 0.9)
    _, elsewhere = written(
        tmp_path,
        "other-selection.json",
        selection_stub(bench.incumbent, [other], loop_id=loop.id),
    )
    refused(
        "admitted.json",
        sound.model_copy(update={"selection": pinned(elsewhere)}),
        "admitted by another selection",
    )
    refused(
        "round.json",
        sound.model_copy(update={"round": 2}),
        "the verdict is of round 2, not 1",
    )
    refused(
        "validation.json",
        sound.model_copy(update={"validation": other.validation}),
        "not the one the selection admitted the pick by",
    )

    record = bench.round(written(tmp_path, "sound.json", sound))
    assert record.sections[FIND].outcome == "accepted"
    assert record.sections[FIND].incumbent_after.sha256 == winner.candidate.sha256


def test_a_verdicts_readings_are_held_to_the_pinned_records_figure_for_figure(
    tmp_path: Path,
) -> None:
    """Codex's lowered figures, each refused by name.

    A verdict whose incumbent reading is a consistent one at another score than the pinned
    record's, whose baseline reading is not Round 0's, whose incumbent reading is pinned in
    another record, or whose incumbent runs are not the pinned ones; an incumbent score edited
    alone is refused by the record's own formula first.
    """

    bench = Bench(tmp_path)
    loop, winner, sound, selection_path = (
        bench.loop,
        bench.winner,
        bench.sound,
        bench.selection_path,
    )

    edited_score = sound.model_copy(deep=True)
    edited_score.reading.incumbent_val.score = 0.5
    bench.refused(
        "edited-score.json",
        edited_score,
        "incumbent_val.score: is not what the formula gives",
    )
    assert winner.validation is not None
    bench.refused(
        "incumbent-score.json",
        verdict_stub(
            winner.candidate,
            loop.baseline,
            True,
            (pinned(selection_path), winner.validation),
            loop,
            held_to=(0.5, None),
        ),
        r"the verdict's incumbent Val reading is not the pinned record's, figure for figure",
    )
    baseline_score = sound.model_copy(deep=True)
    baseline_score.reading.baseline_val = val_score_stub(0.4)
    bench.refused(
        "baseline-score.json",
        baseline_score,
        r"the verdict's baseline Val reading is not Round 0's, figure for figure",
    )
    bench.refused(
        "elsewhere.json",
        sound.model_copy(update={"incumbent_pinned": pinned(selection_path)}),
        "the verdict pins the incumbent's reading in another record than the log's",
    )
    bench.refused(
        "runs.json",
        sound.model_copy(update={"incumbent_runs": {}}),
        "incumbent Val runs are not the pinned ones",
    )
    assert (
        bench.round(written(tmp_path, "sound.json", sound)).sections[FIND].outcome
        == "accepted"
    )


def test_a_logged_summary_is_matched_against_its_hashed_gate_record(
    tmp_path: Path,
) -> None:
    """Codex's edited AP: a log whose candidate AP_comb was changed from the gate record's is refused on read; so is a gate record that moved, and a selection record that moved."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    round0 = round0_stub()
    rounds = log_of(tmp_path, ["accepted", "lost"], loop)

    require_log(rounds, loop, round0)
    edited = [rounds[0].model_copy(deep=True), rounds[1]]
    edited_gate = edited[0].sections[FIND].gate
    assert edited_gate is not None
    edited_gate.candidate_ap_comb = 0.95
    with pytest.raises(
        ValueError,
        match="round 1 find: the logged gate summary is not what the gate record",
    ):
        require_log(edited, loop, round0)

    selection = rounds[1].sections[FIND].selection
    assert selection is not None
    Path(selection.path).unlink()
    with pytest.raises(ValueError, match=r"^round 2 find: selection: is gone$"):
        require_log(rounds, loop, round0)

    gate = rounds[0].sections[FIND].gate
    assert gate is not None
    Path(gate.path).write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"^round 1 find: gate: has moved$"):
        require_log(rounds, loop, round0)


def test_the_outer_outcome_is_what_the_hashed_gate_gives_on_every_read(
    tmp_path: Path,
) -> None:
    """Codex's reopened section: a log line whose third rejection was turned to accepted is refused by the record itself when the summary still says rejected, and by the walk against the hashed gate record when the summary was turned with it.

    The frozen section stays frozen.
    """

    loop = loop_stub(TRUTH, folder=tmp_path)
    round0 = round0_stub()
    rounds = log_of(tmp_path, ["rejected"] * 3, loop)
    assert statuses_of(rounds, loop)[FIND].status == "frozen"

    lines = [record.model_dump_json() for record in rounds]
    third = json.loads(lines[2])
    third["sections"][FIND]["outcome"] = "accepted"
    third["sections"][FIND]["incumbent_after"] = third["sections"][FIND]["candidate"]
    log = tmp_path / "turned.jsonl"
    log.write_text("\n".join([*lines[:2], json.dumps(third)]) + "\n", encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=r"turned.jsonl:3: .*outcome: is not what the gate gives",
    ):
        read_rounds(given(log), loop)

    third["sections"][FIND]["gate"]["verdict"] = "accepted"
    log.write_text("\n".join([*lines[:2], json.dumps(third)]) + "\n", encoding="utf-8")
    turned = read_rounds(given(log), loop)
    with pytest.raises(
        ValueError,
        match="round 3 find: the logged gate summary is not what the gate record",
    ):
        require_log(turned, loop, round0)


def test_an_accepted_candidate_is_held_to_its_score_without_the_kl_term(
    tmp_path: Path,
) -> None:
    """Codex's stopped loop: the winner paid a KL penalty on Tune; as the incumbent it pays none, so the log pins its score with the term dropped.

    The next round's incumbent entry at that score is admitted, and one at the penalized score is
    refused by the pin.
    """

    loop = loop_stub(TRUTH, folder=tmp_path)
    round0 = round0_stub()
    rounds = log_of(tmp_path, ["accepted"], loop)
    played = rounds[0].sections[FIND]
    winner = played.candidate
    assert winner is not None

    assert played.candidate_tune_score == pytest.approx(0.5 + STEP)
    assert played.incumbent_after_tune_score == pytest.approx(
        0.5 + STEP + LAMBDA_KL * KL_STUB
    )
    assert played.candidate_tune_score is not None
    assert played.incumbent_after_tune_score is not None
    assert played.incumbent_after_tune_score > played.candidate_tune_score

    def selection_at(score: float) -> tuple[Selection, GivenPath]:
        incumbent = tune_entry_stub(
            winner.name, score=score, loop=loop, folder=tmp_path
        )
        loser = admitted(tmp_path, loop, "l2", 0.3, number=2, baseline=winner)
        selection = selection_stub(incumbent, [loser], 2, loop.id)
        path = tmp_path / f"selection-2-{score}.json"
        path.write_text(selection.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return selection, given(path)

    with pytest.raises(
        ValueError, match=r"incumbent Tune_score 0.55 is not the pinned 0.552"
    ):
        round_of(rounds, loop, round0, {FIND: selection_at(0.5 + STEP)}, {})

    record = round_of(
        rounds, loop, round0, {FIND: selection_at(0.5 + STEP + LAMBDA_KL * KL_STUB)}, {}
    )
    assert record.sections[FIND].incumbent_after_tune_score == pytest.approx(
        played.incumbent_after_tune_score
    )


def test_append_holds_the_log_under_an_exclusive_lock_and_refuses_a_round_that_is_not_next(
    tmp_path: Path,
) -> None:
    """While another holder keeps the log's lock an append waits; released, it lands once; the second round cannot be appended twice."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    rounds = log_of(tmp_path, ["lost"] * 2, loop)
    path = tmp_path / "rounds.jsonl"
    append_round(given(path), rounds[0], loop)

    with path.open("a", encoding="utf-8") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
        worker = threading.Thread(
            target=append_round, args=(given(path), rounds[1], loop)
        )
        worker.start()
        time.sleep(0.2)
        assert worker.is_alive()
        assert [record.round for record in read_rounds(given(path), loop)] == [1]
        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert [record.round for record in read_rounds(given(path), loop)] == [1, 2]
    with pytest.raises(ValueError, match="round 2 where round 3 is next"):
        append_round(given(path), rounds[1], loop)


def test_a_picked_candidate_file_that_moved_is_reported(tmp_path: Path) -> None:
    """The verify command re-hashes every picked file against the log and names the round and the role of one that changed, is gone or cannot be read, never the file's stored path or name.

    The read is denied under no descriptor left, which the kernel refuses for root too.
    """

    rounds = log_of(tmp_path, ["lost", "lost"], loop_stub(TRUTH, folder=tmp_path))
    first_pick, second_pick = (record.sections[FIND].candidate for record in rounds)
    assert first_pick is not None and second_pick is not None
    first = Path(first_pick.path)
    second = Path(second_pick.path)

    assert moved_files(rounds) == []
    first.write_text("changed\n", encoding="utf-8")
    second.unlink()
    assert moved_files(rounds) == [
        "round 1 find: picked candidate: has moved",
        "round 2 find: picked candidate: is gone",
    ]
    with no_descriptor_left():
        moved = moved_files(rounds)
    assert moved[0] == "round 1 find: picked candidate: Too many open files"
    assert first.name not in " ".join(moved)


def test_a_frozen_section_round_plays_no_candidate() -> None:
    """The record refuses a frozen section with a candidate, an open one without its runs, an acceptance that never advanced, and a round without the section."""

    with pytest.raises(ValueError, match="a frozen section plays no candidate"):
        SectionRound(
            status="frozen",
            selection=None,
            candidate=candidate_file("x"),
            candidate_tune_runs=None,
            candidate_shadow_runs=None,
            candidate_tune_score=None,
            incumbent_tune_score=None,
            advanced=False,
            gate=None,
            outcome="frozen",
            incumbent_after=candidate_file("baseline"),
            incumbent_after_tune_score=None,
        )

    with pytest.raises(ValueError, match="an open section names its selection"):
        SectionRound(
            status="open",
            selection=None,
            candidate=candidate_file("x"),
            candidate_tune_runs=None,
            candidate_shadow_runs=None,
            candidate_tune_score=0.4,
            incumbent_tune_score=0.5,
            advanced=False,
            gate=None,
            outcome="rejected",
            incumbent_after=candidate_file("baseline"),
            incumbent_after_tune_score=0.5,
        )

    with pytest.raises(ValueError, match="is not what the gate gives"):
        SectionRound(
            status="open",
            selection=FileRecord(path="s.json", sha256="ab" * 32),
            candidate=candidate_file("x"),
            candidate_tune_runs={"random": {}, "keyword": {}},
            candidate_shadow_runs=None,
            candidate_tune_score=0.4,
            incumbent_tune_score=0.5,
            advanced=False,
            gate=None,
            outcome="accepted",
            incumbent_after=candidate_file("x"),
            incumbent_after_tune_score=0.4,
        )

    with pytest.raises(ValueError, match="names other sections than find"):
        RoundRecord(
            loop="cd" * 32, round=1, written_at="2026-01-01T00:00:00+00:00", sections={}
        )

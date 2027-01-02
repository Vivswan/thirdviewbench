"""The sealed replay's predeclared verdict at its exact edges, and the lock the replay trusts no number of.

The baseline ships as it is, 14 positives is inconclusive and 15 is not, the margin, the retention
cap at exactly 0.12, a baseline leaf at exactly 0.20 collapsing at 0.0499 and not at 0.05; and the
lock's Val gain recomputed from the log and Round 0, its trade-off re-verified, the picks paired
exactly once.
"""

from pathlib import Path

import numpy as np
import pytest
from helpers.tune import (
    LEAVES,
    STEP,
    candidate_file,
    given,
    log_of,
    loop_stub,
    round0_stub,
    synthetic,
    truths_of,
)

from thirdviewbench.contracts.refusal import file_place
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord, RunFile
from thirdviewbench.contracts.tune.locks import Lock, SectionLock, TradeOff, TradeOffRow
from thirdviewbench.contracts.tune.loop import Loop
from thirdviewbench.contracts.tune.replay import SealedPick, SealedRuns, SealedVerdict
from thirdviewbench.data.tune.constants import FIND, OVERALL
from thirdviewbench.data.tune.reading import Reading, lifted, with_probability
from thirdviewbench.data.tune.report.lock import lock_of
from thirdviewbench.data.tune.report.replay import (
    played_picks,
    replay_of,
    require_lock,
    require_picks,
    sealed_reasons,
    sealed_verdict,
)
from thirdviewbench.data.tune.rounds import statuses_of
from thirdviewbench.data.tune.shapes import Split
from thirdviewbench.data.tune.util import identity_of, read_identified, write_record

# The names a reason prints a leaf by: the report's overall and the hand-written sets' leaves.
NAMES = (OVERALL, *LEAVES)


def split_of(reading: Reading) -> Split:
    """The sealed split behind a reading."""

    return Split(
        path=Path("sealed/units.jsonl"),
        sha256="ab" * 32,
        sessions=reading.sessions,
        uuids=reading.uuids,
        truth=dict(reading.truth),
    )


def trade_off_stub(winner: CandidateFile) -> TradeOff:
    """A trade-off with the least evidence the record takes: one run and one row per split of the find call."""

    run = RunFile(
        records=FileRecord(path="r", sha256="ab" * 32),
        counts=FileRecord(path="c", sha256="ab" * 32),
    )

    return TradeOff(
        loop="cd" * 32,
        section=FIND,
        winner=winner,
        runs={split: {FIND: [run]} for split in ("random", "keyword", "val")},
        rows=[
            TradeOffRow(
                split=split, view=FIND, threshold=0.05, precision=0.5, recall=1.0
            )
            for split in ("random", "keyword", "val")
        ],
    )


def locked(winner: str, winner_round: int, val_gain: float) -> SectionLock:
    """The section's lock with the given winner and Val gain."""

    return SectionLock(
        winner=candidate_file(winner),
        winner_round=winner_round,
        baseline=candidate_file("baseline"),
        val_ap_comb_winner=0.05 + val_gain,
        val_ap_comb_baseline=0.05,
        val_gain=val_gain,
        operating_threshold=0.5,
        trade_off=trade_off_stub(candidate_file(winner)),
    )


def verdict_of(
    baseline: Reading,
    winner: Reading,
    lock: SectionLock,
    loop: Loop | None = None,
) -> SealedVerdict:
    """The sealed verdict under a stub loop of 100 resamples unless given, the lock's Val gain taken as recomputed."""

    return sealed_verdict(
        FIND,
        lock,
        lock.val_gain,
        loop or loop_stub(baseline.truth, resamples=100),
        split_of(baseline),
        {"baseline": {FIND: baseline}, "winner": {FIND: winner}},
        {"baseline": 1000, "winner": 1000},
    )


def test_a_baseline_winner_ships_as_it_is() -> None:
    """A winner that is the baseline is the word baseline, with the sealed scores written and nothing else read."""

    reading = synthetic(1, units=80)

    verdict = verdict_of(reading, reading, locked("baseline", 0, 0.0))

    assert verdict.verdict == "baseline"
    assert verdict.positives == 20
    assert verdict.bootstrap is None
    assert [point.view for point in verdict.operating] == [FIND]


def test_fourteen_sealed_positives_is_inconclusive_and_fifteen_is_read() -> None:
    """56 units hold 14 positives and decide nothing; 60 hold 15 and are read."""

    fourteen = synthetic(1, units=56)
    fifteen = synthetic(1, units=60)

    short = verdict_of(fourteen, lifted(fourteen, 0.3), locked("w", 1, 0.05))
    read = verdict_of(fifteen, lifted(fifteen, 0.3), locked("w", 1, 0.05))

    assert short.verdict == "inconclusive"
    assert sealed_reasons(short, NAMES) == ["14 sealed positives, under 15"]
    assert short.delta is None
    assert read.positives == 15
    assert read.verdict in ("pass", "fail")
    assert read.delta is not None


def test_a_better_winner_that_kept_its_gain_passes() -> None:
    """Margin, bootstrap and retention all clear."""

    reading = synthetic(1, units=80)

    verdict = verdict_of(reading, lifted(reading, 0.3), locked("w", 1, 0.05))

    assert verdict.verdict == "pass"
    assert sealed_reasons(verdict, NAMES) == []
    assert (
        verdict.clears_margin and verdict.clears_bootstrap and verdict.clears_retention
    )
    assert verdict.sealed_gain == pytest.approx(verdict.delta)
    assert verdict.delta is not None
    assert verdict.retention == pytest.approx(0.05 - verdict.delta)
    assert all(not collapse.collapsed for collapse in verdict.leaves)


def test_a_sealed_delta_under_the_margin_fails_on_the_margin() -> None:
    """A winner that is the baseline plus a hair is under 0.01 and fails by the margin alone."""

    reading = synthetic(1, units=80)
    overall = reading.probability[OVERALL].copy()
    overall[np.flatnonzero(reading.truth[OVERALL])[0]] = 1.0
    hair = with_probability(reading, {**reading.probability, OVERALL: overall})

    verdict = verdict_of(reading, hair, locked("w", 1, 0.0))

    assert verdict.delta is not None
    assert verdict.delta < 0.01
    assert not verdict.clears_margin
    assert sealed_reasons(verdict, NAMES)[0].startswith("sealed delta")


def tied_split() -> Reading:
    """A sealed reading of 100 units, 20 positives, every leaf negative so no leaf is measured and AP_comb is AP_overall, every probability tied at 0.5 so the baseline's AP_overall is exactly 0.2."""

    reading = synthetic(1, units=100)
    for question in reading.questions:
        reading.truth[question][:] = False
        reading.probability[question][:] = 0.5
    reading.truth[OVERALL][:20] = True

    return reading


def grouped(reading: Reading, top: int, negatives: int) -> Reading:
    """The tied reading with `top` positives and `negatives` negatives raised to one tie group at 0.9 over the rest: its AP_overall is (top^2 / (top + negatives) + (20 - top) * 0.2) / 20."""

    overall = reading.probability[OVERALL].copy()
    overall[:top] = 0.9
    overall[20 : 20 + negatives] = 0.9

    return with_probability(reading, {**reading.probability, OVERALL: overall})


def test_a_sealed_delta_of_exactly_the_margin_clears_and_a_hair_under_fails() -> None:
    """Codex's exact edge: four positives tied with twelve negatives over the rest read 0.21 against the tied baseline's 0.2, a delta of exactly 0.01, which clears.

    With a thirteenth negative in the group the delta is under the margin and fails on it alone.
    """

    baseline = tied_split()

    exact = verdict_of(baseline, grouped(baseline, 4, 12), locked("w", 1, 0.01))
    under = verdict_of(baseline, grouped(baseline, 4, 13), locked("w", 1, 0.01))

    assert exact.baseline_sealed is not None
    assert exact.baseline_sealed.ap_comb == pytest.approx(0.2)
    assert exact.delta == pytest.approx(0.01)
    assert exact.clears_margin
    assert not any(
        reason.startswith("sealed delta") for reason in sealed_reasons(exact, NAMES)
    )
    assert under.delta is not None
    assert under.delta < 0.01
    assert not under.clears_margin
    assert sealed_reasons(under, NAMES)[0].startswith("sealed delta")


def test_a_probability_of_exactly_three_quarters_clears_inside_the_verdict() -> None:
    """Codex's recipe: two sessions of 40 units, the baseline tied throughout, only the second session improved to a perfect ranking, so a replicate wins exactly when that session is taken, three times in four.

    Under 20 resamples a seed with 15 wins clears at P = 0.75 and one with 14 does not.
    """

    reading = synthetic(1, units=80, sessions=("a",) * 40 + ("b",) * 40)
    reading.probability[OVERALL][:] = 0.5
    improved = reading.probability[OVERALL].copy()
    second = np.arange(80) >= 40
    improved[second & reading.truth[OVERALL]] = 0.9
    improved[second & ~reading.truth[OVERALL]] = 0.1
    winner = with_probability(reading, {**reading.probability, OVERALL: improved})
    found = {}
    for seed in range(1, 200):
        verdict = verdict_of(
            reading,
            winner,
            locked("w", 1, 0.0),
            loop_stub(reading.truth, resamples=20, seed=seed),
        )
        assert verdict.bootstrap is not None
        wins = round(verdict.bootstrap.probability_positive * 20)
        if wins in (14, 15) and wins not in found:
            found[wins] = verdict
        if len(found) == 2:
            break

    assert set(found) == {14, 15}, "no seed under 200 gave both 14 and 15 wins of 20"
    assert found[15].bootstrap is not None
    assert found[15].bootstrap.probability_positive == 0.75
    assert found[15].clears_bootstrap
    assert not found[14].clears_bootstrap
    assert sealed_reasons(found[14], NAMES)[0].startswith("P(delta > 0) 0.7000")


def test_a_retention_of_exactly_the_cap_clears_and_a_hair_over_fails() -> None:
    """Val gain less sealed gain at exactly 0.12 stays within the cap; at 0.1201 it is over."""

    reading = synthetic(1, units=80)
    winner = lifted(reading, 0.3)
    delta = verdict_of(reading, winner, locked("w", 1, 0.0)).delta
    assert delta is not None

    exact = verdict_of(reading, winner, locked("w", 1, delta + 0.12))
    over = verdict_of(reading, winner, locked("w", 1, delta + 0.1201))

    assert exact.retention == pytest.approx(0.12)
    assert exact.clears_retention
    assert exact.verdict == "pass"
    assert not over.clears_retention
    assert sealed_reasons(over, NAMES)[0].startswith("Val gain")


def test_a_baseline_leaf_at_exactly_the_floor_collapses_at_0_0499_and_not_at_0_05() -> (
    None
):
    """A leaf with 3 positives the baseline ranks 5th, 10th and 15th reads AP 0.20 exactly; a winner reading it at 3/60 = 0.05 does not collapse it, at 3/64 it does."""

    for units, collapses in ((60, False), (64, True)):
        reading = synthetic(1, units=units)
        positives = np.flatnonzero(reading.truth[OVERALL])
        reading.truth["many_questions"][:] = False
        reading.truth["many_questions"][positives[:3]] = True
        ranking = np.linspace(0.9, 0.1, units)
        order = [index for index in range(units) if index not in positives[:3]]
        reading.probability["many_questions"][:] = 0.0
        reading.probability["many_questions"][order[:4]] = ranking[:4]
        reading.probability["many_questions"][positives[0]] = ranking[4]
        reading.probability["many_questions"][order[4:8]] = ranking[5:9]
        reading.probability["many_questions"][positives[1]] = ranking[9]
        reading.probability["many_questions"][order[8:12]] = ranking[10:14]
        reading.probability["many_questions"][positives[2]] = ranking[14]
        reading.probability["many_questions"][order[12:]] = ranking[15:]
        winner = lifted(reading, 0.3)
        winner.probability["many_questions"] = np.where(
            reading.truth["many_questions"], 0.0, 1.0
        )

        verdict = verdict_of(reading, winner, locked("w", 1, 0.05))

        collapse = next(
            leaf for leaf in verdict.leaves if leaf.leaf == "many_questions"
        )
        assert collapse.baseline == pytest.approx(0.20)
        assert collapse.winner == pytest.approx(3 / units)
        assert collapse.collapsed == collapses
        assert (verdict.verdict == "fail") == collapses


def test_the_replay_trusts_no_number_of_the_lock(tmp_path: Path) -> None:
    """Codex's edited gain and threshold: a lock edited in place is refused by its own id at read; re-signed, a Val gain not what the log and Round 0 give is refused and the replay takes the recomputed gain.

    So are another loop, another Round 0, a changed log, an open section, a winner other than the
    log's, a wrong winner round, and a trade-off over other runs; a lock recording no Val AP_comb
    for the winner or the baseline is refused by the missing figure before the gain is compared.
    """

    truth = truths_of(48)
    loop = loop_stub(truth, folder=tmp_path)
    round0 = round0_stub()
    rounds = log_of(tmp_path, ["accepted", "lost", "lost", "lost"], loop)
    Path(loop.rounds_path).write_text(
        "".join(record.model_dump_json() + "\n" for record in rounds), encoding="utf-8"
    )
    statuses = statuses_of(rounds, loop)
    record = TradeOff(
        loop=loop.id,
        section=FIND,
        winner=statuses[FIND].incumbent,
        runs={
            split: {FIND: loop.runs[split][FIND]}
            for split in ("random", "keyword", "val")
        },
        rows=[
            TradeOffRow(
                split=split, view=FIND, threshold=0.05, precision=0.5, recall=1.0
            )
            for split in ("random", "keyword", "val")
        ],
    )
    trade_offs = {FIND: (record, given(tmp_path / "trade-off-find.json"))}
    sound = lock_of(
        loop, round0, rounds, {FIND: 0.5}, trade_offs, file_place("loop.json")
    )
    path = tmp_path / "lock.json"

    gains = require_lock(sound, given(path), loop, round0, rounds, statuses)
    assert gains == {FIND: pytest.approx(STEP)}
    assert sound.id == identity_of(sound)

    def resigned(lock: Lock) -> Lock:
        return lock.model_copy(update={"id": identity_of(lock)})

    def changed(**update: object) -> Lock:
        return resigned(
            sound.model_copy(
                update={
                    "sections": {FIND: sound.sections[FIND].model_copy(update=update)}
                }
            )
        )

    write_record(path, sound)
    assert read_identified(Lock, given(path), "the lock") == sound
    write_record(
        path,
        sound.model_copy(
            update={
                "sections": {
                    FIND: sound.sections[FIND].model_copy(
                        update={"operating_threshold": 0.95}
                    )
                }
            }
        ),
    )
    with pytest.raises(
        ValueError, match=r"lock\.json: the lock record's id is not its own sha256"
    ):
        read_identified(Lock, given(path), "the lock")

    with pytest.raises(
        ValueError, match=r"find Val gain 0.85 is not what the log and Round 0 give"
    ):
        require_lock(
            changed(val_gain=0.85), given(path), loop, round0, rounds, statuses
        )
    for field, missing in (
        ("val_ap_comb_winner", "winner"),
        ("val_ap_comb_baseline", "baseline"),
    ):
        write_record(path, changed(**{field: None}))
        unrecorded = read_identified(Lock, given(path), "the lock")
        with pytest.raises(
            ValueError,
            match=rf"^lock\.json: the lock records no find Val AP_comb for the {missing}$",
        ):
            require_lock(unrecorded, given(path), loop, round0, rounds, statuses)
    with pytest.raises(ValueError, match="belongs to another loop"):
        require_lock(
            resigned(sound.model_copy(update={"loop": "ff" * 32})),
            given(path),
            loop,
            round0,
            rounds,
            statuses,
        )
    with pytest.raises(ValueError, match="rests on another Round 0"):
        require_lock(
            resigned(
                sound.model_copy(
                    update={"round0": FileRecord(path="x", sha256="ff" * 32)}
                )
            ),
            given(path),
            loop,
            round0,
            rounds,
            statuses,
        )
    with pytest.raises(ValueError, match="winner round 2 is not the log's 1"):
        require_lock(
            changed(winner_round=2), given(path), loop, round0, rounds, statuses
        )
    with pytest.raises(
        ValueError,
        match=r"^lock\.json: the lock's find winner is not the log's incumbent$",
    ):
        require_lock(
            changed(winner=candidate_file("other")),
            given(path),
            loop,
            round0,
            rounds,
            statuses,
        )
    swapped = record.model_copy(
        update={
            "runs": {**record.runs, "val": {FIND: loop.runs["random"][FIND]}},
        }
    )
    with pytest.raises(
        ValueError, match="the trade-off's val runs are not the winner's logged runs"
    ):
        require_lock(
            changed(trade_off=swapped), given(path), loop, round0, rounds, statuses
        )
    with pytest.raises(ValueError, match=r"is open .* under a lock"):
        require_lock(
            sound, given(path), loop, round0, rounds[:2], statuses_of(rounds[:2], loop)
        )
    Path(loop.rounds_path).write_text("changed\n", encoding="utf-8")
    with pytest.raises(
        ValueError, match=r"^rounds\.jsonl: has changed since the lock$"
    ):
        require_lock(sound, given(path), loop, round0, rounds, statuses)


def test_the_replay_pairs_exactly_the_played_picks_each_once(tmp_path: Path) -> None:
    """A played pick without sealed runs, sealed runs of a pick the log never played, or a pick listed twice: each refused."""

    loop = loop_stub(truths_of(48), folder=tmp_path)
    rounds = log_of(tmp_path, ["accepted", "lost"], loop)
    played = played_picks(rounds)
    path = tmp_path / "sealed.json"

    assert set(played) == {(1, FIND), (2, FIND)}
    complete = SealedRuns(
        baseline=Path("b.json"),
        picks=[
            SealedPick(round=number, section=section, runs=Path("r.json"))
            for number, section in played
        ],
    )
    require_picks(complete, given(path), played)

    with pytest.raises(
        ValueError,
        match=r"sealed.json: no sealed runs of the played pick\(s\) round 2 find",
    ):
        require_picks(
            SealedRuns(baseline=Path("b.json"), picks=complete.picks[:1]),
            given(path),
            played,
        )

    extra = SealedRuns(
        baseline=Path("b.json"),
        picks=[
            *complete.picks,
            SealedPick(round=3, section=FIND, runs=Path("r.json")),
        ],
    )
    with pytest.raises(
        ValueError, match="sealed runs of round 3 find, which the log never played"
    ):
        require_picks(extra, given(path), played)

    with pytest.raises(ValueError, match="lists a round and section twice"):
        SealedRuns(
            baseline=Path("b.json"), picks=[complete.picks[0], complete.picks[0]]
        )


def test_the_replay_fills_the_curves_sealed_column(tmp_path: Path) -> None:
    """Round 0's Sealed figure comes from the verdict's baseline score, each played round's from the picks."""

    reading = synthetic(1, units=80)
    loop = loop_stub(reading.truth, folder=tmp_path)
    round0 = round0_stub()
    rounds = log_of(tmp_path, ["accepted", "lost"], loop, round0)
    lock_path = tmp_path / "lock.json"
    lock_path.write_text("{}\n", encoding="utf-8")
    verdict = verdict_of(reading, reading, locked("baseline", 0, 0.0))

    replay = replay_of(
        loop,
        given(lock_path),
        round0,
        rounds,
        {FIND: verdict},
        {(1, FIND): 0.8, (2, FIND): 0.3},
    )

    by_key = {
        (point.round, point.section): point.sealed_ap_comb for point in replay.curve
    }
    assert verdict.baseline_sealed is not None
    assert by_key[(0, FIND)] == pytest.approx(verdict.baseline_sealed.ap_comb)
    assert by_key[(1, FIND)] == 0.8
    assert by_key[(2, FIND)] == 0.3
    assert replay.loop == loop.id

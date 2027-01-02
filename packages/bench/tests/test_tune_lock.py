"""The lock.

Written only once the section froze and every picked file, frozen units file and the sealed units
file still hash as recorded, naming the winner with its round and a Val gain from the log and
Round 0, carrying the operating threshold parsed through the record's own type and the trade-off,
the winner's own by sha, over its logged runs by hash, with rows.
"""

import json
from pathlib import Path

import pytest
from helpers.contracts import place_among
from helpers.tune import (
    INCUMBENT_SCORE,
    SHA,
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
from thirdviewbench.contracts.tune.locks import Lock, TradeOff, TradeOffRow
from thirdviewbench.contracts.tune.loop import Loop
from thirdviewbench.contracts.tune.words import ScoredSplit
from thirdviewbench.data.tune.ap import precision_recall_at
from thirdviewbench.data.tune.constants import FIND, OVERALL, View
from thirdviewbench.data.tune.report.lock import (
    TRADE_OFF_THRESHOLDS,
    lock_of,
    threshold_of,
    trade_off_of,
)
from thirdviewbench.data.tune.util import read_record

TRUTH = truths_of(48)
THRESHOLDS = {FIND: 0.5}


# The loop record as the lock's refusals name it, the argument's own name.
WHERE = file_place("loop.json")


def rows_of() -> list[TradeOffRow]:
    """One row per split of the find call at the first threshold."""

    return [
        TradeOffRow(split=split, view=FIND, threshold=0.05, precision=0.5, recall=1.0)
        for split in ("random", "keyword", "val")
    ]


def trade_offs_of(tmp_path: Path, loop: Loop, winner: CandidateFile) -> dict:
    """The trade-off for the given winner over the loop's own runs, written under tmp_path, keyed by the section."""

    record = TradeOff(
        loop=loop.id,
        section=FIND,
        winner=winner,
        runs={split: dict(loop.runs[split]) for split in ("random", "keyword", "val")},
        rows=rows_of(),
    )
    path = tmp_path / "trade-off-find.json"
    path.write_text(record.model_dump_json(), encoding="utf-8")

    return {FIND: (record, given(path))}


def written_log(loop: Loop, rounds: list) -> None:
    """The log at the loop's place."""

    Path(loop.rounds_path).write_text(
        "".join(record.model_dump_json() + "\n" for record in rounds), encoding="utf-8"
    )


def test_the_lock_waits_for_the_section_to_freeze_and_names_the_winner(
    tmp_path: Path,
) -> None:
    """An open section is named with its standing; frozen with the baseline standing, the winner is round 0 with gain 0."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    round0 = round0_stub()
    open_log = log_of(tmp_path, ["lost"] * 2, loop)
    frozen_log = log_of(tmp_path / "frozen", ["lost"] * 3, loop)

    with pytest.raises(ValueError, match="no round played, nothing to lock"):
        lock_of(
            loop,
            round0,
            [],
            THRESHOLDS,
            trade_offs_of(tmp_path, loop, loop.baseline),
            WHERE,
        )

    with pytest.raises(
        ValueError,
        match=r"find is open \(2 rounds played, 2 consecutive rejected\)",
    ):
        lock_of(
            loop,
            round0,
            open_log,
            THRESHOLDS,
            trade_offs_of(tmp_path, loop, loop.baseline),
            WHERE,
        )

    written_log(loop, frozen_log)
    lock = lock_of(
        loop,
        round0,
        frozen_log,
        THRESHOLDS,
        trade_offs_of(tmp_path, loop, loop.baseline),
        WHERE,
    )
    assert lock.loop == loop.id
    assert lock.sections[FIND].winner.name == "baseline"
    assert lock.sections[FIND].winner_round == 0
    assert lock.sections[FIND].val_gain == 0.0
    assert lock.sections[FIND].operating_threshold == 0.5
    assert lock.round0 == loop.round0


def test_the_lock_names_the_winner_its_round_and_the_val_gain_from_the_log(
    tmp_path: Path,
) -> None:
    """The winner is the incumbent at the freeze; its round is the accepting one and its Val gain the gate's AP_comb over Round 0's."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    round0 = round0_stub()
    rounds = log_of(tmp_path, ["accepted", "rejected", "rejected", "rejected"], loop)
    written_log(loop, rounds)
    winner = rounds[0].sections[FIND].candidate
    assert winner is not None

    lock = lock_of(
        loop, round0, rounds, {FIND: 0.6}, trade_offs_of(tmp_path, loop, winner), WHERE
    )

    assert lock.sections[FIND].winner.name == "c1"
    assert lock.sections[FIND].winner_round == 1
    assert lock.sections[FIND].val_ap_comb_winner == pytest.approx(
        INCUMBENT_SCORE + STEP
    )
    assert lock.sections[FIND].val_ap_comb_baseline == INCUMBENT_SCORE
    assert lock.sections[FIND].val_gain == pytest.approx(STEP)
    assert lock.sections[FIND].operating_threshold == 0.6
    assert lock.rounds_count == 4


def test_a_moved_pick_a_moved_units_file_or_an_unfit_trade_off_refuses_the_lock(
    tmp_path: Path,
) -> None:
    """Every saved pick, every frozen units file and the sealed units file are re-hashed before locking; a trade-off of another winner, another loop or over other runs than the winner's logged ones is refused by file; a missing one by section."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    round0 = round0_stub()
    rounds = log_of(tmp_path, ["lost"] * 3, loop)
    written_log(loop, rounds)

    with pytest.raises(ValueError, match="no trade-off for find"):
        lock_of(loop, round0, rounds, THRESHOLDS, {}, WHERE)

    with pytest.raises(
        ValueError, match=r"^trade-off-find.json: the trade-off is not the winner's$"
    ):
        lock_of(
            loop,
            round0,
            rounds,
            THRESHOLDS,
            trade_offs_of(tmp_path, loop, candidate_file("other")),
            WHERE,
        )

    other_loop = trade_offs_of(tmp_path, loop, loop.baseline)
    record = other_loop[FIND][0].model_copy(update={"loop": "ff" * 32})
    other_loop[FIND][1].path.write_text(record.model_dump_json(), encoding="utf-8")
    other_loop[FIND] = (record, other_loop[FIND][1])
    with pytest.raises(ValueError, match="the trade-off belongs to another loop"):
        lock_of(loop, round0, rounds, THRESHOLDS, other_loop, WHERE)

    other_runs = trade_offs_of(tmp_path, loop, loop.baseline)
    swapped = {**loop.runs["val"], FIND: loop.runs["random"][FIND]}
    record = other_runs[FIND][0].model_copy(
        update={"runs": {**other_runs[FIND][0].runs, "val": swapped}}
    )
    other_runs[FIND] = (record, other_runs[FIND][1])
    with pytest.raises(
        ValueError, match="the trade-off's val runs are not the winner's logged runs"
    ):
        lock_of(loop, round0, rounds, THRESHOLDS, other_runs, WHERE)

    Path(loop.sealed.units).write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="the sealed units file has moved"):
        lock_of(
            loop,
            round0,
            rounds,
            THRESHOLDS,
            trade_offs_of(tmp_path, loop, loop.baseline),
            WHERE,
        )

    Path(loop.sealed.units).write_text("sealed\n", encoding="utf-8")
    Path(loop.splits["val"].units).write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="a frozen units file has moved"):
        lock_of(
            loop,
            round0,
            rounds,
            THRESHOLDS,
            trade_offs_of(tmp_path, loop, loop.baseline),
            WHERE,
        )

    Path(loop.splits["val"].units).write_text("val\n", encoding="utf-8")
    picked = rounds[0].sections[FIND].candidate
    assert picked is not None
    Path(picked.path).unlink()
    with pytest.raises(
        ValueError,
        match=r"picked candidate file\(s\) moved since the log recorded them: round 1 find",
    ):
        lock_of(
            loop,
            round0,
            rounds,
            THRESHOLDS,
            trade_offs_of(tmp_path, loop, loop.baseline),
            WHERE,
        )


def test_a_trade_off_whose_run_files_moved_is_refused(tmp_path: Path) -> None:
    """The trade-off pins the winner's run files by hash; a changed one is named."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    rounds = log_of(tmp_path, ["lost"] * 3, loop)
    written_log(loop, rounds)
    trade_offs = trade_offs_of(tmp_path, loop, loop.baseline)

    lock_of(loop, round0_stub(), rounds, THRESHOLDS, trade_offs, WHERE)
    Path(loop.runs["random"][FIND][0].records.path).write_text(
        "changed\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="the trade-off's random find run has moved"):
        lock_of(loop, round0_stub(), rounds, THRESHOLDS, trade_offs, WHERE)


def test_a_trade_off_without_evidence_is_refused_by_the_record() -> None:
    """Codex's empty trade-off: no rows, or no run of the find call on a split, is refused at model time."""

    runs: dict[ScoredSplit, dict[View, list[RunFile]]] = {
        split: {
            FIND: [
                RunFile(
                    records=FileRecord(path="r", sha256=SHA),
                    counts=FileRecord(path="c", sha256=SHA),
                )
            ]
        }
        for split in ("random", "keyword", "val")
    }

    TradeOff(
        loop=SHA, section=FIND, winner=candidate_file("w"), runs=runs, rows=rows_of()
    )
    with pytest.raises(ValueError, match="at least 1 item"):
        TradeOff(loop=SHA, section=FIND, winner=candidate_file("w"), runs=runs, rows=[])
    with pytest.raises(ValueError, match="lists no find run"):
        TradeOff(
            loop=SHA,
            section=FIND,
            winner=candidate_file("w"),
            runs={**runs, "val": {}},
            rows=rows_of(),
        )
    with pytest.raises(ValueError, match="hold no find row on every split"):
        TradeOff(
            loop=SHA,
            section=FIND,
            winner=candidate_file("w"),
            runs=runs,
            rows=[row for row in rows_of() if row.split != "keyword"],
        )


@pytest.mark.parametrize("text", ["nan", "inf", "-0.1", "1.5", "abc", ""])
def test_a_threshold_outside_the_unit_interval_or_not_a_number_is_refused(
    text: str,
) -> None:
    """The flag parses through the record's own type: no NaN, no infinity, nothing outside [0, 1], no free text; the refusal names the flag and the text."""

    with pytest.raises(
        ValueError, match=f"--operating-threshold {text}: not a probability"
    ):
        threshold_of(text)

    assert threshold_of("0.5") == 0.5


def test_a_lock_without_an_operating_threshold_a_trade_off_or_the_section_is_refused_at_read(
    tmp_path: Path,
) -> None:
    """The Lock model requires the section with its threshold and trade-off, so the replay, which reads the lock through it, refuses to run without them."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    rounds = log_of(tmp_path, ["lost"] * 3, loop)
    written_log(loop, rounds)
    lock = lock_of(
        loop,
        round0_stub(),
        rounds,
        THRESHOLDS,
        trade_offs_of(tmp_path, loop, loop.baseline),
        WHERE,
    )
    path = tmp_path / "lock.json"

    sections = json.loads(lock.model_dump_json())["sections"]
    for field, problem in (
        (
            "operating_threshold",
            rf"sections {place_among(sections, FIND)}, operating_threshold: Field required",
        ),
        (
            "trade_off",
            rf"sections {place_among(sections, FIND)}, trade_off: Field required",
        ),
    ):
        content = json.loads(lock.model_dump_json())
        del content["sections"][FIND][field]
        path.write_text(json.dumps(content), encoding="utf-8")
        with pytest.raises(ValueError, match=f"lock.json: {problem}"):
            read_record(Lock, given(path))

    content = json.loads(lock.model_dump_json())
    content["sections"] = {}
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match="sections: names other sections than find"):
        read_record(Lock, given(path))


def test_the_trade_off_grid_reads_precision_and_recall_per_split_and_threshold(
    tmp_path: Path,
) -> None:
    """One row per scored split and threshold of the grid, each the overall's P and R at that threshold, the run files carried by hash."""

    loop = loop_stub(TRUTH, folder=tmp_path)
    reading = synthetic(1)

    trade_off = trade_off_of(
        loop,
        FIND,
        candidate_file("w"),
        {split: loop.runs[split] for split in ("random", "keyword", "val")},
        {"random": {FIND: reading}, "keyword": {FIND: reading}, "val": {FIND: reading}},
    )

    assert len(trade_off.rows) == 3 * len(TRADE_OFF_THRESHOLDS)
    row = next(
        row for row in trade_off.rows if row.split == "val" and row.threshold == 0.5
    )
    assert (row.precision, row.recall) == precision_recall_at(
        reading.truth[OVERALL], reading.probability[OVERALL], 0.5
    )
    assert trade_off.runs["val"][FIND] == loop.runs["val"][FIND]
    assert trade_off.loop == loop.id
    assert TRADE_OFF_THRESHOLDS[0] == 0.05
    assert TRADE_OFF_THRESHOLDS[-1] == 0.95

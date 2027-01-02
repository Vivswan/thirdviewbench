"""The lock, written once after the loop froze and before any sealed record is read.

The find section's winner, its Val gain recomputed from the log and Round 0, and the operating
threshold the classifier ships with, chosen on the winner's own Tune and Val runs by the recall
and precision trade-off, which the replay refuses to run without; and the trade-off table the
choice is made by, bound to the winner and to its logged runs by hash.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from thirdviewbench.contracts.refusal import Place
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord, RunFile
from thirdviewbench.contracts.tune.locks import Lock, SectionLock, TradeOff, TradeOffRow
from thirdviewbench.contracts.tune.loop import Loop, Round0
from thirdviewbench.contracts.tune.rounds import RoundRecord, SectionStatus
from thirdviewbench.contracts.tune.words import SCORED_SPLITS, ScoredSplit
from thirdviewbench.data.tune.ap import precision_recall_at
from thirdviewbench.data.tune.constants import (
    OVERALL,
    SECTIONS,
    STATEMENT,
    VIEWS_OF,
    Section,
    Stratum,
    View,
)
from thirdviewbench.data.tune.loop import (
    ROUNDS_FILE,
    require_same_files,
    same_runs,
    scored_split_files,
)
from thirdviewbench.data.tune.reading import Reading
from thirdviewbench.data.tune.rounds import (
    accepted_in,
    pinned_tune_runs,
    pinned_val_runs,
    require_unmoved,
    status_words,
    statuses_of,
)
from thirdviewbench.data.tune.util import (
    GivenPath,
    canonical,
    identity_of,
    now,
    probability_of_text,
    sha256_at,
)

# The thresholds the trade-off is read at: every twentieth from 0.05 to 0.95.
TRADE_OFF_STEP = 0.05
TRADE_OFF_THRESHOLDS = tuple(
    float(round(step, 2)) for step in np.arange(TRADE_OFF_STEP, 1.0, TRADE_OFF_STEP)
)


def threshold_of(text: str) -> float:
    """An operating threshold from the command line, in [0, 1] and finite.

    Raises:
        ValueError: the text is no such number, named with the flag.
    """

    return probability_of_text(text, f"--operating-threshold {text}")


def trade_off_of(
    loop: Loop,
    section: Section,
    winner: CandidateFile,
    runs: Mapping[ScoredSplit, Mapping[View, Sequence[RunFile]]],
    readings: Mapping[ScoredSplit, Mapping[View, Reading]],
    thresholds: Sequence[float] = TRADE_OFF_THRESHOLDS,
) -> TradeOff:
    """The winner's precision and recall on the overall per split and threshold, over its own runs, pinned by hash.

    Args:
        loop: the loop.
        section: the find section.
        winner: the winner's file.
        runs: per scored split, under the find call, the winner's run files by hash.
        readings: per scored split, the winner's reading under the find call.
        thresholds: the grid.
    """

    rows = [
        TradeOffRow(
            split=split,
            view=view,
            threshold=threshold,
            precision=figures[0],
            recall=figures[1],
        )
        for split in SCORED_SPLITS
        for view in VIEWS_OF[section]
        for threshold in thresholds
        for figures in [
            precision_recall_at(
                readings[split][view].truth[OVERALL],
                readings[split][view].probability[OVERALL],
                threshold,
            )
        ]
    ]

    return TradeOff(
        loop=loop.id,
        section=section,
        winner=winner,
        runs={
            split: {view: list(files) for view, files in by_view.items()}
            for split, by_view in runs.items()
        },
        rows=rows,
    )


def winner_runs(
    rounds: Sequence[RoundRecord], loop: Loop, round0: Round0, status: SectionStatus
) -> dict[ScoredSplit, dict[View, list[RunFile]]]:
    """The winner's logged runs per scored split: its Tune runs and its Val runs as pinned."""

    tune: Mapping[Stratum, Mapping[View, list[RunFile]]] = pinned_tune_runs(
        rounds, loop, round0, status
    )

    return {
        "random": dict(tune["random"]),
        "keyword": dict(tune["keyword"]),
        "val": dict(pinned_val_runs(rounds, loop, round0, status)),
    }


def require_trade_off(
    trade_off: TradeOff,
    given: GivenPath,
    loop: Loop,
    round0: Round0,
    status: SectionStatus,
    rounds: Sequence[RoundRecord],
) -> None:
    """Refuse a trade-off of another loop or winner, or not of the find section, over other runs than the winner's logged ones, or whose runs no longer hash as recorded.

    Raises:
        ValueError: any of these, named by the trade-off's place.
    """

    section = status.section
    winner = status.incumbent
    if trade_off.loop != loop.id:
        raise ValueError(f"{given.where}: the trade-off belongs to another loop")

    if trade_off.section != section:
        raise ValueError(f"{given.where}: the trade-off is not {section}'s")

    if trade_off.winner.sha256 != winner.sha256:
        raise ValueError(f"{given.where}: the trade-off is not the winner's")

    logged = winner_runs(rounds, loop, round0, status)
    for split in SCORED_SPLITS:
        listed = {
            view: files
            for view, files in trade_off.runs.get(split, {}).items()
            if view in VIEWS_OF[section]
        }
        pinned = {
            view: files
            for view, files in logged[split].items()
            if view in VIEWS_OF[section]
        }
        if not same_runs(listed, pinned):
            raise ValueError(
                f"{given.where}: the trade-off's {split} runs are not the winner's "
                "logged runs, file for file in run order"
            )

    for split, by_view in trade_off.runs.items():
        for view, files in by_view.items():
            require_same_files(
                [record for run in files for record in (run.records, run.counts)],
                f"the trade-off's {split} {view} run",
                given.where,
            )


def winner_val_ap_comb(
    rounds: Sequence[RoundRecord], round0: Round0, section: Section, round_number: int
) -> float | None:
    """The winner's Val AP_comb: Round 0's for the baseline, else the accepting round's gate summary.

    Raises:
        ValueError: the accepting round carries no gate summary.
    """

    if round_number == 0:
        return round0.val[section].val.ap_comb

    gate = rounds[round_number - 1].sections[section].gate
    if gate is None:
        raise ValueError(
            f"round {round_number} {section}: accepted with no gate summary"
        )

    return gate.candidate_ap_comb


def val_gain_of(
    rounds: Sequence[RoundRecord], round0: Round0, section: Section, round_number: int
) -> tuple[float, float, float]:
    """The winner's Val AP_comb, the baseline's, and the gain, from the log and Round 0 alone.

    Raises:
        ValueError: a Val AP_comb is undefined, which Val with a positive never is.
    """

    winner = winner_val_ap_comb(rounds, round0, section, round_number)
    baseline = round0.val[section].val.ap_comb
    if winner is None or baseline is None:
        raise ValueError(
            f"{section}: Val AP_comb undefined, which Val with a positive never is"
        )

    return winner, baseline, winner - baseline


def section_lock(
    rounds: Sequence[RoundRecord],
    loop: Loop,
    round0: Round0,
    status: SectionStatus,
    threshold: float,
    trade_off: tuple[TradeOff, GivenPath],
) -> SectionLock:
    """The find section's lock from its frozen status.

    Raises:
        ValueError: the find section is open, the trade-off does not fit, or a Val AP_comb is undefined.
    """

    section = status.section
    if status.status != "frozen":
        raise ValueError(
            f"{section} is open ({status_words(status)}): the lock waits for the section "
            "to freeze"
        )

    record, path = trade_off
    require_trade_off(record, path, loop, round0, status, rounds)
    round_number = accepted_in(rounds, section, status.incumbent)
    winner_ap, baseline_ap, gain = val_gain_of(rounds, round0, section, round_number)

    return SectionLock(
        winner=status.incumbent,
        winner_round=round_number,
        baseline=loop.baseline,
        val_ap_comb_winner=winner_ap,
        val_ap_comb_baseline=baseline_ap,
        val_gain=gain,
        operating_threshold=threshold,
        trade_off=record,
    )


def lock_of(
    loop: Loop,
    round0: Round0,
    rounds: Sequence[RoundRecord],
    thresholds: Mapping[Section, float],
    trade_offs: Mapping[Section, tuple[TradeOff, GivenPath]],
    where: Place,
) -> Lock:
    """The lock over the frozen log, a refusal of a file the loop pins said under `where`, the loop as the argument gave it.

    Raises:
        ValueError: the log is empty, the find section is open, a picked file moved, a frozen split's units file moved, the sealed units file among them, or the find section's threshold or trade-off is missing or does not fit.
    """

    if not rounds:
        raise ValueError(f"{ROUNDS_FILE}: no round played, nothing to lock")

    require_unmoved(rounds)
    require_same_files(scored_split_files(loop), "a frozen units file", where)
    require_same_files(
        [FileRecord(path=loop.sealed.units, sha256=loop.sealed.units_sha256)],
        "the sealed units file",
        where,
    )

    missing = [section for section in SECTIONS if section not in thresholds]
    if missing:
        raise ValueError(f"no operating threshold for {', '.join(missing)}")

    missing = [section for section in SECTIONS if section not in trade_offs]
    if missing:
        raise ValueError(f"no trade-off for {', '.join(missing)}")

    statuses = statuses_of(rounds, loop)
    sections = {
        section: section_lock(
            rounds, loop, round0, status, thresholds[section], trade_offs[section]
        )
        for section, status in statuses.items()
    }
    log = canonical(ROUNDS_FILE, Path(loop.rounds_path))

    lock = Lock(
        id="0" * 64,
        loop=loop.id,
        locked_at=now(),
        rounds=FileRecord(path=str(log.path), sha256=sha256_at(log)),
        rounds_count=len(rounds),
        round0=loop.round0,
        sections=sections,
        statement=STATEMENT,
    )

    return lock.model_copy(update={"id": identity_of(lock)})

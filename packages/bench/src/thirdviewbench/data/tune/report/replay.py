"""The sealed replay after the loop froze.

Given the loop, its lock, the baseline's sealed records and every picked candidate's, the
predeclared verdict of the find section and the curve's Sealed column, every pick paired against the
loop's one frozen Sealed split. The replay runs under the lock alone and trusts no number in it:
the lock's loop, Round 0 and log must be the loop's as they stand, its winner the log's, its
trade-off the winner's logged runs, its Val gain what the log and Round 0 give, and every played
pick must have its sealed runs, each once.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

from thirdviewbench.contracts.refusal import field_place, member_place
from thirdviewbench.contracts.tune.inputs import CandidateFile, FileRecord
from thirdviewbench.contracts.tune.locks import Lock, SectionLock
from thirdviewbench.contracts.tune.loop import Loop, Round0
from thirdviewbench.contracts.tune.replay import (
    LeafCollapse,
    OperatingPoint,
    Replay,
    SealedRuns,
    SealedVerdict,
)
from thirdviewbench.contracts.tune.rounds import RoundRecord, SectionStatus
from thirdviewbench.contracts.tune.score import SectionScore
from thirdviewbench.data.tune.ap import precision_recall_at
from thirdviewbench.data.tune.bootstrap import paired_bootstrap
from thirdviewbench.data.tune.constants import (
    LEAF_BASELINE_FLOOR,
    LEAF_COLLAPSE,
    OVERALL,
    RETENTION_CAP,
    SEALED_MARGIN,
    SEALED_MIN_POSITIVES,
    SEALED_PROBABILITY,
    VIEWS_OF,
    Section,
    View,
)
from thirdviewbench.data.tune.gate import delta_under
from thirdviewbench.data.tune.loop import ROUNDS_FILE
from thirdviewbench.data.tune.reading import Reading, comparable
from thirdviewbench.data.tune.report.curve import points_of, with_sealed
from thirdviewbench.data.tune.report.lock import require_trade_off, val_gain_of
from thirdviewbench.data.tune.rounds import accepted_in, require_unmoved, status_words
from thirdviewbench.data.tune.score import measured_leaves_of, section_score
from thirdviewbench.data.tune.shapes import Split
from thirdviewbench.data.tune.util import (
    GivenPath,
    at_least,
    at_most,
    below,
    canonical,
    cell,
    close,
    now,
    sha256_at,
)


def leaf_ap(score: SectionScore, view: View, leaf: str) -> float | None:
    """A leaf's average precision out of a section score."""

    block = next(block for block in score.views if block.view == view)

    return next(row.average_precision for row in block.leaves if row.leaf == leaf)


def leaf_collapses(
    section: Section,
    baseline: SectionScore,
    winner: SectionScore,
    measured: Sequence[str],
    positives: Mapping[str, int],
) -> list[LeafCollapse]:
    """Every measured sealed leaf of the find section: collapsed when the baseline measured it at or over the floor and the winner reads it under the collapse line."""

    collapses = []
    for view in VIEWS_OF[section]:
        for leaf in measured:
            before = leaf_ap(baseline, view, leaf)
            after = leaf_ap(winner, view, leaf)
            collapsed = (
                before is not None
                and after is not None
                and at_least(before, LEAF_BASELINE_FLOOR)
                and below(after, LEAF_COLLAPSE)
            )
            collapses.append(
                LeafCollapse(
                    view=view,
                    leaf=leaf,
                    positives=positives[leaf],
                    baseline=before,
                    winner=after,
                    collapsed=collapsed,
                )
            )

    return collapses


class SealedBase(TypedDict):
    """What every sealed verdict carries whatever its word: the section, the two files, the split's figures, the two sealed scores and the operating points."""

    section: Section
    winner: CandidateFile
    winner_round: int
    baseline: CandidateFile
    positives: int
    min_positives: int
    measured_leaves: list[str]
    baseline_sealed: SectionScore
    winner_sealed: SectionScore
    operating: list[OperatingPoint]


class SealedUnread(TypedDict):
    """The reading's fields of a verdict that never reached it: the baseline shipping as it is, or too few positives."""

    delta: None
    margin: float
    clears_margin: None
    bootstrap: None
    clears_bootstrap: None
    val_gain: None
    sealed_gain: None
    retention: None
    clears_retention: None
    leaves: list[LeafCollapse]


def operating_points(
    winner: Mapping[View, Reading], threshold: float
) -> list[OperatingPoint]:
    """The winner's precision and recall on the overall at the locked operating threshold."""

    points = []
    for view, reading in winner.items():
        precision, recall = precision_recall_at(
            reading.truth[OVERALL], reading.probability[OVERALL], threshold
        )
        points.append(
            OperatingPoint(
                view=view, threshold=threshold, precision=precision, recall=recall
            )
        )

    return points


def sealed_verdict(
    section: Section,
    locked: SectionLock,
    val_gain: float,
    loop: Loop,
    split: Split,
    readings: Mapping[str, Mapping[View, Reading]],
    chars: Mapping[str, int],
) -> SealedVerdict:
    """The find section's verdict on Sealed, every number written.

    Args:
        section: the find section.
        locked: the find section's lock, for the winner and the operating threshold.
        val_gain: the winner's Val gain as recomputed from the log and Round 0.
        loop: the loop, for the seed, the resamples, the reading runs, the characters and the vocabulary's leaves.
        split: the loop's frozen sealed split, read once.
        readings: the baseline's and the winner's sealed readings under the find call, by those names, the winner's the baseline's again when the winner is the baseline.
        chars: the baseline's and the winner's characters of the find section, by those names.

    Raises:
        ValueError: the readings are over different units or asked under different prompts files.
    """

    baseline = readings["baseline"]
    winner = readings["winner"]
    for view in VIEWS_OF[section]:
        comparable([baseline[view], winner[view]], f"sealed {view}")

    measured = measured_leaves_of(split.truth, loop.vocabulary.leaves)
    runs = {view: loop.reading_runs[view] for view in VIEWS_OF[section]}
    before = section_score(
        section,
        baseline,
        runs,
        measured,
        split.sha256,
        chars["baseline"],
        loop.chars[section],
    )
    after = section_score(
        section,
        winner,
        runs,
        measured,
        split.sha256,
        chars["winner"],
        loop.chars[section],
    )
    base: SealedBase = {
        "section": section,
        "winner": locked.winner,
        "winner_round": locked.winner_round,
        "baseline": locked.baseline,
        "positives": split.positives,
        "min_positives": SEALED_MIN_POSITIVES,
        "measured_leaves": measured,
        "baseline_sealed": before,
        "winner_sealed": after,
        "operating": operating_points(winner, locked.operating_threshold),
    }
    unread: SealedUnread = {
        "delta": None,
        "margin": SEALED_MARGIN,
        "clears_margin": None,
        "bootstrap": None,
        "clears_bootstrap": None,
        "val_gain": None,
        "sealed_gain": None,
        "retention": None,
        "clears_retention": None,
        "leaves": [],
    }

    if locked.winner.sha256 == locked.baseline.sha256:
        return SealedVerdict(**base, **unread, verdict="baseline")

    if split.positives < SEALED_MIN_POSITIVES:
        return SealedVerdict(**base, **unread, verdict="inconclusive")

    if before.ap_comb is None or after.ap_comb is None:
        raise ValueError(
            f"{section}: AP_comb undefined on Sealed, which has a positive"
        )

    delta = after.ap_comb - before.ap_comb
    first = winner[VIEWS_OF[section][0]]
    bootstrap = paired_bootstrap(
        first.sessions,
        first.truth[OVERALL],
        delta_under(winner, baseline, measured, 0.0),
        loop.resamples,
        loop.seed,
    )
    retention = val_gain - delta
    positives = {leaf: int(split.truth[leaf].sum()) for leaf in measured}
    collapses = leaf_collapses(section, before, after, measured, positives)

    clears = (
        at_least(delta, SEALED_MARGIN),
        at_least(bootstrap.probability_positive, SEALED_PROBABILITY),
        at_most(retention, RETENTION_CAP),
        not any(collapse.collapsed for collapse in collapses),
    )

    return SealedVerdict(
        **base,
        delta=delta,
        margin=SEALED_MARGIN,
        clears_margin=at_least(delta, SEALED_MARGIN),
        bootstrap=bootstrap,
        clears_bootstrap=at_least(bootstrap.probability_positive, SEALED_PROBABILITY),
        val_gain=val_gain,
        sealed_gain=delta,
        retention=retention,
        clears_retention=at_most(retention, RETENTION_CAP),
        leaves=collapses,
        verdict="pass" if all(clears) else "fail",
    )


def sealed_reasons(verdict: SealedVerdict, names: Sequence[str]) -> list[str]:
    """Why the sealed verdict is what it is, read off its own checks and figures; none for a pass.

    The baseline shipping as it is, too few positives, the delta under the margin, the bootstrap
    under its bar, the retention over its cap, and every collapsed leaf as the --questions file
    names it or by its position among the measured leaves.
    """

    if verdict.verdict == "baseline":
        return ["the winner is the baseline, which ships as it is"]

    if verdict.verdict == "inconclusive":
        return [f"{verdict.positives} sealed positives, under {verdict.min_positives}"]

    reasons = []
    if verdict.clears_margin is False:
        reasons.append(
            f"sealed delta {verdict.delta:+.4f} is under the margin {verdict.margin}"
        )

    if verdict.clears_bootstrap is False and verdict.bootstrap is not None:
        reasons.append(
            f"P(delta > 0) {cell(verdict.bootstrap.probability_positive)} is under "
            f"{SEALED_PROBABILITY}"
        )

    if verdict.clears_retention is False:
        reasons.append(
            f"Val gain {verdict.val_gain:+.4f} less sealed gain {verdict.sealed_gain:+.4f} "
            f"is over {RETENTION_CAP}"
        )

    for number, collapse in enumerate(verdict.leaves, 1):
        if not collapse.collapsed:
            continue

        leaf = member_place(collapse.leaf, names, "measured leaf", number)
        reasons.append(
            f"{collapse.view} {leaf} falls from {cell(collapse.baseline)} "
            f"to {cell(collapse.winner)}"
        )

    return reasons


def require_lock(
    lock: Lock,
    given: GivenPath,
    loop: Loop,
    round0: Round0,
    rounds: Sequence[RoundRecord],
    statuses: Mapping[Section, SectionStatus],
) -> dict[Section, float]:
    """Refuse a lock that is not this loop's as it stands; its id was verified over the file as written when it was read.

    Another loop, a Round 0 or a log other than the loop's now, an open find section, a winner other
    than the log's incumbent at the freeze, a winner round other than the accepting round, a
    baseline other than the loop's, a picked file that moved, a trade-off that is not the winner's
    logged runs, or a Val gain other than the log and Round 0 give.

    Returns:
        The Val gain recomputed from the log and Round 0, keyed by the find section, which the replay uses in place of the lock's number.

    Raises:
        ValueError: any of these, named by the lock's place.
    """

    if lock.loop != loop.id:
        raise ValueError(f"{given.where}: the lock belongs to another loop")

    if lock.round0.sha256 != loop.round0.sha256:
        raise ValueError(
            f"{given.where}: the lock rests on another Round 0 than the loop's"
        )

    log = canonical(ROUNDS_FILE, Path(loop.rounds_path))
    if sha256_at(log) != lock.rounds.sha256:
        raise ValueError(f"{log.where}: has changed since the lock")

    require_unmoved(rounds)
    gains = {}
    for section, locked in lock.sections.items():
        status = statuses[section]
        if status.status != "frozen":
            raise ValueError(
                f"{given.where}: {section} is open ({status_words(status)}) under a lock"
            )

        if locked.winner.sha256 != status.incumbent.sha256:
            raise ValueError(
                f"{given.where}: the lock's {section} winner is not the log's incumbent"
            )

        round_number = accepted_in(rounds, section, locked.winner)
        if locked.winner_round != round_number:
            raise ValueError(
                f"{given.where}: the lock's {section} winner round {locked.winner_round} "
                f"is not the log's {round_number}"
            )

        if locked.baseline.sha256 != loop.baseline.sha256:
            raise ValueError(
                f"{given.where}: the lock's {section} baseline is not the loop's"
            )

        require_trade_off(
            locked.trade_off,
            GivenPath(
                field_place(given.where, f"sections.{section}.trade_off"), given.path
            ),
            loop,
            round0,
            status,
            rounds,
        )
        winner_ap, baseline_ap, gain = val_gain_of(
            rounds, round0, section, round_number
        )
        winner_recorded = locked.val_ap_comb_winner
        baseline_recorded = locked.val_ap_comb_baseline
        if winner_recorded is None or baseline_recorded is None:
            missing = "winner" if winner_recorded is None else "baseline"
            raise ValueError(
                f"{given.where}: the lock records no {section} Val AP_comb for the {missing}"
            )

        recorded = (winner_recorded, baseline_recorded, locked.val_gain)
        if not all(
            close(one, other)
            for one, other in zip(recorded, (winner_ap, baseline_ap, gain), strict=True)
        ):
            raise ValueError(
                f"{given.where}: the lock's {section} Val gain {locked.val_gain} is not "
                f"what the log and Round 0 give ({gain})"
            )

        gains[section] = gain

    return gains


def played_picks(
    rounds: Sequence[RoundRecord],
) -> dict[tuple[int, Section], CandidateFile]:
    """Every picked candidate the log played, by round."""

    return {
        (record.round, section): played.candidate
        for record in rounds
        for section, played in record.sections.items()
        if played.candidate is not None
    }


def require_picks(
    sealed: SealedRuns,
    given: GivenPath,
    played: Mapping[tuple[int, Section], CandidateFile],
) -> None:
    """Refuse sealed runs that do not list exactly the played picks, each once.

    Raises:
        ValueError: a played pick has no sealed runs, or sealed runs name a pick the log never played.
    """

    listed = {(pick.round, pick.section) for pick in sealed.picks}
    missing = sorted(set(played) - listed)
    if missing:
        named = ", ".join(f"round {number} {section}" for number, section in missing)
        raise ValueError(f"{given.where}: no sealed runs of the played pick(s) {named}")

    extra = sorted(listed - set(played))
    if extra:
        named = ", ".join(f"round {number} {section}" for number, section in extra)
        raise ValueError(
            f"{given.where}: sealed runs of {named}, which the log never played"
        )


def replay_of(
    loop: Loop,
    lock: GivenPath,
    round0: Round0,
    rounds: Sequence[RoundRecord],
    verdicts: Mapping[Section, SealedVerdict],
    sealed: Mapping[tuple[int, Section], float | None],
) -> Replay:
    """The replay record: the loop, the lock it ran under, the verdicts, and the curve with its Sealed column, the baseline's at round 0 from the verdicts' baseline scores."""

    column = dict(sealed)
    for section, verdict in verdicts.items():
        if verdict.baseline_sealed is not None:
            column[(0, section)] = verdict.baseline_sealed.ap_comb

    return Replay(
        loop=loop.id,
        replayed_at=now(),
        lock=FileRecord(path=str(lock.path), sha256=sha256_at(lock)),
        sections=dict(verdicts),
        curve=with_sealed(points_of(round0, rounds=rounds), column),
    )

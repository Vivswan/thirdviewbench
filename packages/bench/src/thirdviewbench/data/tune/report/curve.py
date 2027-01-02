"""The round curve: one point per round, the baseline at round 0, with its Tune_score, its Val_score when it advanced, its outcome, and the Sealed column once the replay filled it; and the table that prints them."""

from collections.abc import Mapping, Sequence

from thirdviewbench.contracts.tune.loop import Round0
from thirdviewbench.contracts.tune.replay import CurvePoint
from thirdviewbench.contracts.tune.rounds import RoundRecord
from thirdviewbench.data.tune.constants import PLACES, SECTIONS, Section
from thirdviewbench.data.tune.util import cell


def points_of(round0: Round0, *, rounds: Sequence[RoundRecord]) -> list[CurvePoint]:
    """The find section's points in round order, the Sealed column empty: round 0 from Round 0's own scores, each played round from the log."""

    points = []
    for section in SECTIONS:
        points.append(
            CurvePoint(
                round=0,
                section=section,
                tune_score=round0.tune[section].score,
                val_score=round0.val[section].score,
                outcome="baseline",
                sealed_ap_comb=None,
            )
        )
        for record in rounds:
            played = record.sections[section]
            if played.candidate is None or played.outcome == "frozen":
                continue

            points.append(
                CurvePoint(
                    round=record.round,
                    section=section,
                    tune_score=played.candidate_tune_score,
                    val_score=None
                    if played.gate is None
                    else played.gate.candidate_val_score,
                    outcome=played.outcome,
                    sealed_ap_comb=None,
                )
            )

    return points


def with_sealed(
    points: Sequence[CurvePoint], sealed: Mapping[tuple[int, Section], float | None]
) -> list[CurvePoint]:
    """The points with the Sealed column filled from the replay's sealed AP_comb per round."""

    return [
        point.model_copy(
            update={"sealed_ap_comb": sealed.get((point.round, point.section))}
        )
        for point in points
    ]


def table_of(points: Sequence[CurvePoint]) -> str:
    """The curve as fixed-width text: one block, a row per round, Tune, Val and Sealed as columns."""

    lines = []
    for section in SECTIONS:
        rows = [point for point in points if point.section == section]
        if not rows:
            continue

        if lines:
            lines.append("")

        lines.append(
            f"{section}\n{'round':>5}  {'tune':>{PLACES + 4}}"
            f"{'val':>{PLACES + 4}}{'sealed':>{PLACES + 4}}  outcome"
        )
        lines.extend(
            f"{point.round:>5}  "
            f"{cell(point.tune_score):>{PLACES + 4}}"
            f"{cell(point.val_score):>{PLACES + 4}}{cell(point.sealed_ap_comb):>{PLACES + 4}}"
            f"  {point.outcome}"
            for point in rows
        )

    return "\n".join(lines) + "\n"

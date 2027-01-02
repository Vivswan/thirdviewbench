"""The lines the run says on stderr for what happens to a turn or to the run: a hold begun, a record superseded, a record voided, a record dropped unwritten."""

from thirdviewbench.contracts.audit import AuditRecord, FailedTurn, SupersededTurn
from thirdviewbench.contracts.classify import Hold
from thirdviewbench.data.audit.walk.walk import window_words


def hold_line(hold: Hold, left: float) -> str:
    """The line said as the run's pause begins: how long is left to the reset the hold names."""

    return (
        f"hold: {left:g} s ({left / 60:.1f} min) to the reset at {hold.reset_at:.0f}, "
        "every session paused until then"
    )


def superseded_line(superseded: SupersededTurn) -> str:
    """The stderr line for a turn audited again: how the span after it stands against its record."""

    return (
        f"turn {superseded.turn_index} of session {superseded.session_id[:8]} superseded: "
        f"the window after it is {window_words(superseded.current)} where its record "
        f"had {window_words(superseded.recorded)}"
    )


def voided_line(failed: FailedTurn) -> str:
    """The stderr line for a record voided: the turn's audit of its grown window failed, so its earlier record no longer stands."""

    return (
        f"turn {failed.turn_index} of session {failed.session_id[:8]} voided: its "
        f"{len(failed.voided)} record(s) of shorter windows no longer stand"
    )


def dropped_line(record: AuditRecord) -> str:
    """The stderr line for a record retired before it was written: a longer window of its turn landed this run, recorded or failed, so a record of the shorter window does not stand."""

    return (
        f"turn {record.turn_index} of session {record.session_id[:8]} dropped: a longer "
        "window after it landed this run, so its record of a shorter window does not stand"
    )

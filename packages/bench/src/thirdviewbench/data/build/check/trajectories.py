"""The trajectories gate: every task row against the tier, one row per session in its file and its own session a stored row of its source."""

from thirdviewbench.contracts.store import TASKS_FILE, TaskRow
from thirdviewbench.data.build.check.records import Facts, Outcome, Tables, earlier_row


def reference_problem(
    place: str, row: TaskRow, held: dict[tuple[str, str], Facts]
) -> str | None:
    """What is wrong with the row's reference, or None: its session under its source stores no row, named by the field, never by its text."""

    if (row.source, row.session_sha256) in held:
        return None

    return f"{place}: session_sha256 names a session its source lacks"


def trajectories(tables: Tables) -> Outcome:
    """Every task row against the tier: its session once in its file, and a stored session of its source.

    A row repeating an earlier row's session is one line by the two rows, as a sessions or
    continuations file's repeated session is, and compares nothing else.
    """

    held = tables.held()
    problems = []
    count = 0
    for source, held_tables in tables.by_source.items():
        relative = tables.table_path(source, TASKS_FILE)
        first_row: dict[str, int] = {}
        for number, row in enumerate(held_tables.tasks or [], 1):
            count += 1
            place = f"{relative}: row {number}"
            earlier = earlier_row(first_row, row.session_sha256, number)
            if earlier is not None:
                problems.append(f"{place}: repeats the session of row {earlier}")
                continue

            problem = reference_problem(place, row, held)
            if problem is not None:
                problems.append(problem)

    return Outcome("trajectories", f"{count} trajectory(ies)", problems)

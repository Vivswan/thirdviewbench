"""One collected item over a generated matrix: every cell checked, every failing cell named in one message, so a product of thousands of cases costs one item per value of its outer axis and a failure still says which cell."""

from collections.abc import Callable, Iterable

# How many failing cells one message spells out with their assertion's words; the count carries the rest.
NAMED = 10


def checked_cells(cells: Iterable[tuple[str, Callable[[], None]]]) -> None:
    """Runs every cell's check and fails once, the failing cells counted and the first NAMED spelled out by name with their assertion's words.

    Raises:
        AssertionError: a cell's check failed.
    """

    failures = []
    count = 0
    for name, check in cells:
        count += 1
        try:
            check()
        except AssertionError as error:
            failures.append(f"{name}: {error}")

    if failures:
        raise AssertionError(
            f"{len(failures)} of {count} cells fail:\n" + "\n".join(failures[:NAMED])
        )

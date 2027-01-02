"""The leaf's boundary over the reader's paths: one guard around each stat, open, read and write of a path a flag named, turning an OS error into a refusal by the flag or label, the fixed file name where there is one, and the kind, never the path."""

from collections.abc import Callable

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.readers.refused import why


class BoundaryError(ValueError):
    """An OS error at the boundary, rendered: the place the caller named and the error's kind alone."""


def guarded[Result](place: str | None, action: Callable[[], Result]) -> Result:
    """The action's result, an OS error in it refused by `place` and the error's kind: the flag or label, or the fixed file name, or nothing when argparse names the flag itself.

    Raises:
        BoundaryError: the action raised an OSError.
    """

    try:
        return action()
    except OSError as error:
        if place is None:
            refuse(BoundaryError(why(error)))

        refuse(BoundaryError(f"{place}: {why(error)}"))

"""The holds a survey keeps per process, registered once where each is declared, so one call can read them all and put them all back.

A pool's workers start empty and die with their holds; a survey read in this process would leave
its holds behind for the next call. Each module that keeps state for the process registers it here
at import: the companion listings and tables, the hub's verified trees, folder listings and HTTP
clients, its configuration and its cost counters. The survey of one worker takes a snapshot of
every registered hold before it configures anything, starts each one fresh as a worker would, and
puts every one back when it ends, whatever way it ends.

Not registered, by design: the loader's directory packages and their pins, which live in
sys.modules beside the import system's own state; and the pure caches of a name to its tokenizer
or grammar, the same answer for the same name.
"""

from collections.abc import Callable, Generator, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class Hold:
    """One hold: its name, how to read a copy of its state, how to put a state back, and how to start it fresh."""

    name: str
    read: Callable[[], object]
    write: Callable[[object], None]
    fresh: Callable[[], None]


# Every hold registered in this process, in registration order; a name registers once.
HOLDS: dict[str, Hold] = {}


def hold(
    name: str,
    read: Callable[[], object],
    write: Callable[[object], None],
    fresh: Callable[[], None],
) -> None:
    """Register the hold `name`, read by `read`, put back by `write` and started afresh by `fresh`.

    Raises:
        ValueError: the name is registered already.
    """

    if name in HOLDS:
        raise ValueError(f"hold registered twice: {name}")

    HOLDS[name] = Hold(name, read, write, fresh)


def dict_hold(name: str, mapping: MutableMapping[object, object]) -> None:
    """Register the mapping as the hold `name`: a copy is its state, a state goes back in place and fresh is empty, so the mapping keeps its identity for every reference to it.

    The hold is on the mapping object: a name rebound to another mapping leaves the hold on the
    one registered, so a module's hold is mutated in place, never rebound.
    """

    def write(state: object) -> None:
        mapping.clear()
        mapping.update(state)

    hold(name, lambda: dict(mapping), write, mapping.clear)


def state() -> dict[str, object]:
    """Every registered hold's state now, by name."""

    return {name: held.read() for name, held in HOLDS.items()}


def restore(saved: dict[str, object]) -> None:
    """Every registered hold put back to `saved`, a state from state(); a write that fails stops no other hold's, and the failures are raised once every hold was tried.

    Raises:
        ExceptionGroup: the ordinary failures of the writes that failed, after every other hold went back.
        BaseException: a stop raised by a write (one outside Exception, a StoppedError or a KeyboardInterrupt), itself, after every other hold went back, the ordinary failures as its cause.
    """

    failures: list[BaseException] = []
    for name, held in HOLDS.items():
        try:
            held.write(saved[name])
        except BaseException as failure:  # noqa: BLE001
            failures.append(failure)
    failed("holds not restored", failures)


def failed(message: str, failures: Sequence[BaseException]) -> None:
    """Raise what a loop that tried every member collected, nothing when it collected nothing.

    The ordinary failures go as one ExceptionGroup under `message`; a stop (one outside Exception)
    goes as itself, the ordinary ones as its cause, so a command's stop arm still catches it.
    """

    stops = [failure for failure in failures if not isinstance(failure, Exception)]
    others = [failure for failure in failures if isinstance(failure, Exception)]
    if stops and others:
        raise stops[0] from ExceptionGroup(message, others)
    if stops:
        raise stops[0]
    if others:
        raise ExceptionGroup(message, others)


@contextmanager
def kept() -> Generator[None]:
    """Inside the block every hold starts fresh and is the block's own, as a worker's would be; leaving it, by a return, an exception or a stop while the holds are still being started, puts every one back as found."""

    saved = state()
    try:
        for held in HOLDS.values():
            held.fresh()
        yield
    finally:
        restore(saved)

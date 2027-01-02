"""The census's signature map keeps one entry per function of the scope, by module and line, so two functions of one module under one name settle at the fixpoint instead of writing each other's entry.

Two close(self) methods of two classes in one module shared one entry, the fixpoint flipping
between their flows and never settling, so the full census ran past its time.
"""

import ast
import threading

from helpers.census.build import Names, Signature, names_of, signatures_of

# Two classes of one module each with a close(self, note), the note unannotated so the census probes it: one sinks it into a line, the other returns it, so their flows differ and one shared entry would flip each pass.
SOURCE = (
    "class Writer:\n"
    "    def close(self, note) -> None:\n"
    "        print(note)\n"
    "\n"
    "\n"
    "class Keeper:\n"
    "    def close(self, note):\n"
    "        return note\n"
)


def settled(
    trees: dict[str, ast.Module], namespaces: dict[str, Names], seconds: float
) -> dict[str, list[Signature]] | None:
    """signatures_of's map once its fixpoint settles within the seconds, None when it has not by then."""

    results: list[dict[str, list[Signature]]] = []
    worker = threading.Thread(
        target=lambda: results.append(signatures_of(trees, namespaces)),
        daemon=True,
    )
    worker.start()
    worker.join(seconds)

    return results[0] if results else None


def test_two_functions_of_one_module_under_one_name_keep_entries_of_their_own() -> None:
    """What would drift silently: two methods close(self) of one module wrote each other's entry at every pass, so the fixpoint never settled and the census never answered; each keeps its own by module and line, and the map settles with both flows."""

    trees = {"two.py": ast.parse(SOURCE)}
    namespaces = {"two.py": names_of("two.py")}

    signatures = settled(trees, namespaces, 60)

    assert signatures is not None, "the fixpoint did not settle within 60 seconds"
    writer, keeper = signatures["close"]
    assert (writer[0], writer[1], keeper[0], keeper[1]) == (
        "two.py",
        ["self", "note"],
        "two.py",
        ["self", "note"],
    )
    assert writer[2] and not keeper[2]
    assert keeper[3] and not writer[3]

"""The reader's three word lists under one folder, by fixed names: the keywords the walk matches anywhere in a turn, the phrases the pairs stage matches in the marked prefix, and the complete correction vocabulary read against the next reader turn."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.data.scan.boundary import guarded
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.readers.unread import is_file_at, is_folder_at

# The three files under --words, each required, each one term per line.
KEYWORDS_FILE = "keywords.txt"
PHRASES_FILE = "phrases.txt"
NEXT_TURN_FILE = "next-turn.txt"
FILES = (KEYWORDS_FILE, PHRASES_FILE, NEXT_TURN_FILE)

# What the hit list's keys column joins the keywords on, so no term may hold it.
KEYS_JOIN = ","

# A file the reader hands in that is not UTF-8, refused by its name alone.
NOT_UTF8 = "not UTF-8"


@dataclass(frozen=True)
class Words:
    """The three lists as read, each lowercased for the match: the keywords, the selection phrases, and the complete correction vocabulary, which adds nothing from the other two."""

    keywords: tuple[str, ...]
    phrases: tuple[str, ...]
    next_turn: tuple[str, ...]


def read_terms(path: Path, name: str) -> tuple[str, ...]:
    """The terms of the file at `path`, one per line, lowercased for the match, blank lines skipped, every refusal naming the file by `name`, its fixed name under the folder.

    Raises:
        ValueError: the file cannot be read, is not UTF-8, holds no term, a term holds a tab or the keys column's join, or a term is given twice, each by the name and the line and never by its text or the file's path.
    """

    try:
        text = guarded(name, lambda: path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        refuse(FileRefusalError(f"{name}: {NOT_UTF8}"))

    terms: dict[str, int] = {}
    for number, line in enumerate(text.splitlines(), 1):
        term = line.strip().lower()
        if term == "":
            continue

        if "\t" in term or KEYS_JOIN in term:
            raise FileRefusalError(f"{name}:{number}: a term holds a tab or a comma")

        if term in terms:
            raise FileRefusalError(
                f"{name}:{number}: the term of line {terms[term]} again"
            )

        terms[term] = number

    if not terms:
        raise FileRefusalError(f"{name}: holds no term")

    return tuple(terms)


def read_words(folder: Path) -> Words:
    """The three lists under `folder`, each by its fixed name, a missing one refused by its name before any is read, so a run never looks configured with a list it lacks.

    Raises:
        ValueError: the path names no folder or cannot be read, a file is missing or cannot be read, or a file read_terms refuses, each by the fixed name alone.
    """

    if not guarded(None, partial(is_folder_at, folder)):
        raise FileRefusalError("names no folder")

    missing = [
        name for name in FILES if not guarded(name, partial(is_file_at, folder / name))
    ]
    if missing:
        raise FileRefusalError(f"no {missing[0]} in the folder")

    return Words(
        keywords=read_terms(folder / KEYWORDS_FILE, KEYWORDS_FILE),
        phrases=read_terms(folder / PHRASES_FILE, PHRASES_FILE),
        next_turn=read_terms(folder / NEXT_TURN_FILE, NEXT_TURN_FILE),
    )

"""The in-memory shapes the access layer hands the scoring: a split read whole, and a question set file read whole, each in arrays and plain fields the scoring reads without the library's readers."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from thirdviewbench.contracts.questions import ClassName, Name
from thirdviewbench.contracts.sessions import Sha256
from thirdviewbench.data.tune.constants import OVERALL, Section


@dataclass(frozen=True)
class Split:
    """A units file read whole: its path and sha256, its units in file order by session and uuid, and the labels' truth per question, the overall under OVERALL."""

    path: Path
    sha256: Sha256
    sessions: tuple[str, ...]
    uuids: tuple[str, ...]
    truth: dict[str, np.ndarray]

    @property
    def count(self) -> int:
        """The units the file lists."""

        return len(self.sessions)

    @property
    def positives(self) -> int:
        """The units the labels say are a pushback."""

        return int(self.truth[OVERALL].sum())


@dataclass(frozen=True)
class SectionTexts:
    """The find section of a question set file: how its overall is read, its measured leaves, every question's text by name, and every choice question's class descriptions, the names and classes the contract's bounded shapes."""

    overall_question: Name
    overall_choice: Name | None
    leaves: tuple[Name, ...]
    questions: dict[Name, str]
    choices: dict[Name, dict[ClassName, str]]


@dataclass(frozen=True)
class QuestionSetFile:
    """A question set file read whole: its path and sha256, and the find section, keyed by name."""

    path: Path
    sha256: Sha256
    sections: dict[Section, SectionTexts]

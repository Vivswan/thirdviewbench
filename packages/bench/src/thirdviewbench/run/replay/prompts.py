"""The replay's words, prompts/replay.yaml at the repository root, read through the shared loader: the one sentence the nudge sends, in ReplayPrompts' shape.

A run sends that file's sentence without --nudge; --nudge FILE gives a file of the same shape. The
plan and every nudge record name the file by the sha256 of its bytes, and every generation's key
covers that sha256, so a changed sentence is another generation and, over a stored --out, another
plan.
"""

from typing import Final

from thirdviewbench.contracts.run import ReplayPrompts
from thirdviewbench.readers import question_sets
from thirdviewbench.readers.question_sets import SetSource

# The repository's nudge file, by its name under prompts/.
FILE: Final = "replay.yaml"

# The words a run sends, as the shared loader read them: the texts, the file and the sha256 of its bytes.
type Prompts = SetSource[ReplayPrompts]


def shipped() -> Prompts:
    """The repository's nudge file, the one a run sends without --nudge, read through the shared loader.

    Raises:
        ValueError: the file is missing, refused by the loader or outside the contract, named by its place under the repository.
    """

    return question_sets.shipped(FILE, ReplayPrompts)

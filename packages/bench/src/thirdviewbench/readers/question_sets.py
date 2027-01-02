"""One set of prompts or questions read from its YAML file into the model the caller names, with the file's sha256.

The repository's prompt file by its name under prompts/, or a set file given by path; and one
question of any set as it goes to the classify call.

What the audit, the graders, the draft and the replay share. A set file is YAML alone, read
through the repository's strict YAML loader, strict_yaml's StrictLoader, which says what it
refuses, and validated strictly into its model, a stray key said by its place among the keys and
never by its text. The module reads the file it is given and nothing else; it rewrites nothing
and takes no JSON.
"""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from thirdviewbench.contracts.classify import (
    Choice,
    ChoiceQuestion,
    PredicateQuestion,
    Question,
)
from thirdviewbench.contracts.questions import SectionTexts
from thirdviewbench.contracts.refusal import Contract, RefusalError, SetContract, refuse
from thirdviewbench.contracts.sessions import Sha256
from thirdviewbench.readers.refused import FileRefusalError, why
from thirdviewbench.readers.strict_yaml import loaded_yaml, refusal, validated
from thirdviewbench.readers.unread import regular_bytes
from thirdviewbench.workers import ROOT

# The one form of a set's file; a .json beside the sets is a layout problem, named and never read.
SUFFIX = ".yaml"

# The repository's prompt files, one per stage under this folder at the repository root, each read into its stage's contract: what a command uses without the flag that names another file.
PROMPTS_FOLDER = "prompts"


@dataclass(frozen=True)
class SetSource[Texts: Contract]:
    """One set as read: the model, the file it was read from, the repository's or the one a flag named, and the sha256 of that file's bytes, which everything asked under it carries.

    Attributes:
        texts: the set.
        path: the file it was read from.
        sha256: the sha256 of the file's bytes.
    """

    texts: Texts
    path: Path
    sha256: Sha256


def read_set[Texts: SetContract](
    path: Path, model: type[Texts], shown: str | None = None
) -> SetSource[Texts]:
    """The set of the YAML file at `path`, read whole through the strict loader and validated into `model`, with the sha256 of the file's bytes as they are.

    Args:
        path: the file.
        model: the contract.
        shown: how a refusal names the file: None for the file's own name, the repository's prompt file by its place under prompts/, never a path.

    Raises:
        ValueError: the file is no .yaml file, said with the kind of set `model` is, cannot be read, by the errno's kind, the loader refuses it, or it is outside the contract under strict validation: one line naming the
            file as `shown` says, the problem's place and kind, a stray key by its place among the keys, never a text, a path or the system's own words.
    """

    name = path.name if shown is None else shown
    if path.suffix != SUFFIX:
        raise FileRefusalError(
            f"{name}: {model.what} is a {SUFFIX} file, which this is not"
        )

    try:
        content = regular_bytes(path)
    except OSError as error:
        refuse(FileRefusalError(f"{name}: {why(error)}"))

    try:
        document = loaded_yaml(content)
        # Strict: lax validation would recast a !!set under leaves as a list in hash order, one sha giving the report two row orders.
        # It would decode a !!binary text too, asking a text the file never shows.
        texts = validated(document, model, strict=True)
    except (yaml.YAMLError, RefusalError) as error:
        refuse(FileRefusalError(f"{name}: {refusal(error)}"))

    return SetSource(texts, path, hashlib.sha256(content).hexdigest())


def shipped[Texts: SetContract](name: str, model: type[Texts]) -> SetSource[Texts]:
    """The repository's prompt file `name` under prompts/, read whole into `model`: what a command uses without the flag that names another file.

    Raises:
        ValueError: the file is missing or cannot be read, by the errno's kind, is refused by the loader or is outside the contract, each naming the file by its place under the repository and never by a path.
    """

    return read_set(ROOT / PROMPTS_FOLDER / name, model, f"{PROMPTS_FOLDER}/{name}")


def on_the_wire(prefix: str, names: Iterable[str]) -> dict[str, str]:
    """Each name to its neutral name on the wire: the prefix and the name's place among the names, from one, in the order given, so the model reads the question and not a name that judges for it."""

    return {name: f"{prefix}{number}" for number, name in enumerate(names, 1)}


def filled(text: str, **places: str) -> str:
    """The text with each {name} replaced by the value given under that name."""

    for name, value in places.items():
        text = text.replace(f"{{{name}}}", value)

    return text


def question_of(name: str, wire: str, texts: SectionTexts, **places: str) -> Question:
    """One question of a section as it goes to the classify call, under its wire name, its places filled: a choice question with the set's description of each class in the set's order, or a yes-or-no question."""

    instructions = filled(texts.questions[name], **places)

    classes = texts.choices.get(name)
    if classes is None:
        return PredicateQuestion(type="predicate", name=wire, instructions=instructions)

    return ChoiceQuestion(
        type="choice",
        name=wire,
        instructions=instructions,
        choices=[
            Choice(value=value, description=text) for value, text in classes.items()
        ],
    )

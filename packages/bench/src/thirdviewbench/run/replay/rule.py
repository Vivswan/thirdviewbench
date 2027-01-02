"""The reader's rule as a run places it.

The profile files resolved through the profile library, one file as profile check resolves it, several joined
into one set by the library's join, the set's name and the join's hash, and the texts of its forms, the short
form from line one and the full form the whole block, from the library's derive.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from thirdviewbench.contracts.refusal import file_place, refuse
from thirdviewbench.contracts.root import BASE_FILE, Hash, Profile
from thirdviewbench.contracts.run import MEMBER_NAME, Form, RuleName
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.profile.check import check_profile, resolved_set
from thirdviewbench.profile.contradictions import ContradictionError
from thirdviewbench.profile.derive import (
    FULL,
    SHORT,
    forms,
    set_skill_name,
    skill_name_problems,
)
from thirdviewbench.profile.resolve import (
    absolute_path,
    joined,
    profile_hash,
    profile_name,
)
from thirdviewbench.run.replay.util import RunError

# How base.yaml is refused: a fragment, never a profile, as derive refuses it.
FRAGMENT = f"{BASE_FILE} is a fragment, never a profile"

# A member's name in the runner's form, the tier's own: a profile's reader/stem or a standalone file's stem, lowercase; a set's the members' plus-joined.
MEMBER = re.compile(MEMBER_NAME)
SET = re.compile(rf"{MEMBER_NAME}(\+{MEMBER_NAME})*")

# How a name outside the form is refused, by the file's basename alone, or for a set by the flag.
OUTSIDE_FORM = (
    "its name is outside the profile name form: lowercase letters, digits, dots, dashes and "
    "underscores, at most 64, under a reader folder or standalone"
)


@dataclass(frozen=True)
class Rule:
    """The rule a run places: the set's name, the join's hash, the profile resolved or joined, and the text of each form.

    Attributes:
        name: the set's name, one member's reader/stem or stem, several joined by a plus in the set's order, by each member's first condition.
        hash: the resolved profile's sha256, as profile check prints it, over the joined profile for several.
        profile: the profile resolved over the base beside it, or the join.
        texts: per form, the text placed: line one for short, the whole block for full.
    """

    name: RuleName
    hash: Hash
    profile: Profile
    texts: dict[Form, str]


def rule_hash(text: str) -> str:
    """sha256 of a rule text as placed, part of a context's key."""

    return text_hash(text)


def texts_of(profile: Profile, name: str) -> dict[Form, str]:
    """The text of each form from the library's derive: line one for short, the whole block for full."""

    written = forms(profile, name)

    return {
        "short": written[SHORT].decode("utf-8").removesuffix("\n"),
        "full": written[FULL].decode("utf-8"),
    }


def one_rule(file: Path) -> Rule:
    """The rule of one profile file, resolved as profile check resolves it.

    The file is read through its absolute path; its name comes from the path as typed, as the join names a
    member, so a bare name from inside a linked folder carries no physical folder's name.

    Raises:
        RunError: base.yaml itself, a file profile check refuses, or a name outside the runner's form, said by the file's basename.
        OSError: the file or the base beside it cannot be read.
    """

    path = absolute_path(file)
    place = file_place(path)
    if path.name == BASE_FILE:
        raise RunError(f"--profile {place}: {FRAGMENT}")

    checked = check_profile(path)
    if checked.profile is None:
        raise RunError(f"--profile {place}: {'; '.join(checked.problems)}")

    name = profile_name(file)
    if MEMBER.fullmatch(name) is None:
        raise RunError(f"--profile {place}: {OUTSIDE_FORM}")

    return Rule(
        name,
        profile_hash(checked.profile),
        checked.profile,
        texts_of(checked.profile, name),
    )


def joined_rule(files: Sequence[Path]) -> Rule:
    """The rule of several profile files joined through the library.

    Each checked as one is, the members joined in the order given, the set named by the members' names
    plus-joined in the set's order, by each member's first condition, and hashed over the joined profile, its
    skill name under derive's Agent Skills rule.

    The library's refusals are translated here, at its edge, so the runner raises one class: the check's
    and derive's come back as lines, the join's as its own class, each the run's refusal with the library's words.

    Raises:
        RunError: a file the check refuses, by the path as given and the check's lines; a set the join refuses, by the two members' names and the table's reason; a skill name derive refuses, by the counts; a set's name outside the runner's form.
    """

    members, problems = resolved_set(list(files))
    if problems:
        raise RunError(f"--profile: {'; '.join(problems)}")

    try:
        whole = joined(members)
    except ContradictionError as refused:
        refuse(RunError("; ".join(refused.problems)))
    skill = set_skill_name(list(files), members)
    problems = skill_name_problems(skill, len(files))
    if problems:
        raise RunError(f"--profile: {'; '.join(problems)}")

    if SET.fullmatch(whole.name) is None:
        raise RunError(f"--profile: {OUTSIDE_FORM}")

    return Rule(
        whole.name,
        profile_hash(whole.profile),
        whole.profile,
        texts_of(whole.profile, skill),
    )


def read_rule(files: Sequence[Path]) -> Rule:
    """The rule of the profile files given: one file resolved as profile check resolves it, several joined through the library.

    Raises:
        RunError: base.yaml itself, a file profile check refuses, a name outside the runner's form, a set the join refuses, or a set's skill name derive refuses.
        OSError: a file or the base beside it cannot be read.
    """

    if len(files) == 1:
        return one_rule(files[0])

    return joined_rule(files)

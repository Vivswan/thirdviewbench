"""The profile check: one file over the base.yaml beside it, against its shape and the attribution table, or several files joined into one set.

One file prints one line per field and the hash last, or every problem, the base's beside the file's; a set prints its
name and its hash, or every member's problems.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from thirdviewbench.arguments import why
from thirdviewbench.contracts.refusal import RefusalError, problem
from thirdviewbench.contracts.root import BASE_FIELDS, BASE_FILE, Profile, ReaderBase
from thirdviewbench.profile.attribution import attribution_problems, fragment_problems
from thirdviewbench.profile.contradictions import ContradictionError
from thirdviewbench.profile.resolve import (
    MISPLACED_BASE,
    ResolvedProfile,
    absolute_path,
    base_beside,
    joined,
    misplaced,
    profile_hash,
    profile_name,
    resolved,
)
from thirdviewbench.readers.strict_yaml import loaded_yaml, parsed, refusal, refusals
from thirdviewbench.readers.unread import is_file_at

# A profile's fields, in the order the lines come.
FIELDS = ("reader", "conditions", "rule", "check", "sources")

# How a base file's report opens: it is checked as the fragment it is, and hashes to nothing.
FRAGMENT = f"{BASE_FILE}: a fragment, the fields the files beside it share, no hash"

# Why a base.yaml among several files refuses the set: a fragment has no rule, so it is no member.
NOT_A_MEMBER = f"{BASE_FILE} is a fragment, never a profile: no member of a set"

# Why a set is refused when one file comes again under another spelling, a link or a path through `..`: a member is the file, which a set names once.
FILE_AGAIN = "the same file given again, a set names each once"

# The errors a refused base leaves open: a field it may supply, missing from the sibling, is not yet the sibling's problem.
MAYBE_INHERITED = {(field,) for field in BASE_FIELDS}


@dataclass(frozen=True)
class Checked:
    """What the check found: one line per field and, for a clean profile, its hash last; one line per problem; the resolved profile for a clean file.

    The profile is None for a refused file or a base, and comes with the lines so a caller that needs it, the
    derive command, resolves the file no second time; a clean set's members come too, for its skill's name.
    """

    lines: list[str]
    problems: list[str]
    profile: Profile | None = None
    members: tuple[ResolvedProfile, ...] = ()


def origin(field: str, own: set[str], inherited: set[str]) -> str:
    """Where a field's value came from: the file, the base beside it, or nowhere."""

    if field in own:
        return "in the file"

    if field in inherited:
        return f"from {BASE_FILE}"

    return "absent"


def facts(profile: Profile) -> dict[str, str]:
    """Per field, what held of a resolved profile, in the words the check prints."""

    conditions = "none"
    if profile.conditions:
        conditions = (
            f"{len(profile.conditions)} word(s), none twice, in alphabetical order"
        )

    found = {
        "reader": "one line",
        "conditions": conditions,
        "rule": f"{len(profile.rule.splitlines())} line(s), line one the short form",
    }
    if profile.check is not None:
        found["check"] = f"{len(profile.check)} line(s), none twice"

    if profile.sources is not None:
        found["sources"] = f"{len(profile.sources)} line(s), none twice"

    return found


def checked_base(path: Path) -> Checked:
    """A base file checked as the fragment it is: one line per field it may hold, no hash, and the attribution table over its reader line, which every sibling without one takes. Under baselines/ it is refused, as root check refuses it."""

    if misplaced(path):
        return Checked([FRAGMENT], [MISPLACED_BASE])

    try:
        base = parsed(path, ReaderBase)
    except (RefusalError, yaml.YAMLError) as error:
        return Checked([FRAGMENT], refusals(error))

    own = set(base.model_fields_set)
    lines = [FRAGMENT]
    lines.extend(f"{field}: {origin(field, own, set())}" for field in BASE_FIELDS)

    return Checked(lines, fragment_problems(base))


def read_base(beside: Path) -> tuple[ReaderBase | None, list[str]]:
    """The fragment at the base entry beside a file, or None with its problems: an entry that is no file, said by name, or a file the loader or the contract refuses."""

    if not is_file_at(beside):
        return None, [f"{BASE_FILE} beside it is not a file"]

    try:
        return parsed(beside, ReaderBase), []
    except (RefusalError, yaml.YAMLError) as error:
        return None, [f"{BASE_FILE} beside it: {found}" for found in refusals(error)]


def own_problems(document: object) -> list[str]:
    """The problems of a file whose base is refused and so cannot resolve: every problem of its own fields, a missing rule among them, which no base supplies; a reader, conditions or check it lacks may yet be the base's."""

    try:
        Profile.model_validate(document)
    except RefusalError as error:
        return [
            problem(found, document, Profile)
            for found in error.error.errors()
            if not (found["type"] == "missing" and found["loc"] in MAYBE_INHERITED)
        ]

    return []


def resolution(
    document: object, base: ReaderBase | None
) -> tuple[Profile | None, list[str]]:
    """The document's profile over the base when it is clean, else None with every problem: the contract's, said over the file's own keys, or the attribution table's over the resolved prompt-bearing lines."""

    try:
        profile = resolved(document, base)
    except RefusalError as error:
        return None, error.problems()

    problems = attribution_problems(profile)
    if problems:
        return None, problems

    return profile, []


def check_profile(path: Path) -> Checked:
    """The file checked: resolved over the base beside it when one is there, every problem of both reported, or as the fragment when it is base.yaml itself; clean only when no prompt-bearing line holds a form of the attribution table.

    The path is made absolute and lexically normal first, so a bare name from inside a folder, or a name
    through `..`, is judged by the folder it names, and never resolved through a symlink.

    Raises:
        OSError: the file, or the base beside it, cannot be read.
    """

    path = absolute_path(path)
    if path.name == BASE_FILE:
        return checked_base(path)

    base = None
    problems = []
    beside = base_beside(path)
    if beside is not None:
        base, problems = read_base(beside)

    try:
        document = loaded_yaml(path.read_bytes())
    except yaml.YAMLError as error:
        return Checked([], [*problems, refusal(error)])

    if not isinstance(document, dict):
        return Checked([], [*problems, *own_problems(document)])

    own = set(document) & set(FIELDS)
    inherited = set() if base is None else set(base.model_fields_set) - own
    origins = {field: origin(field, own, inherited) for field in FIELDS}
    lines = [f"{field}: {origins[field]}" for field in FIELDS]

    if base is None and beside is not None:
        return Checked(lines, [*problems, *own_problems(document)])

    profile, problems = resolution(document, base)
    if profile is None:
        return Checked(lines, problems)

    held = facts(profile)
    lines = []
    for field in FIELDS:
        line = f"{field}: {origins[field]}"
        if field in held:
            line = f"{line}, {held[field]}"
        lines.append(line)
    lines.append(profile_hash(profile))

    return Checked(lines, [], profile)


def file_identity(path: Path) -> tuple[int, int]:
    """The file a path reaches, by device and inode, so two spellings of one file, a link or a path through `..` among them, are one member.

    Raises:
        OSError: the file cannot be reached.
    """

    status = path.stat()

    return status.st_dev, status.st_ino


def resolved_set(paths: Sequence[Path]) -> tuple[list[ResolvedProfile], list[str]]:
    """One set's members from the files: each checked as check_profile checks it, the clean ones under their typed names, every problem behind the file as given; a base.yaml, an unreadable file and one file given again are problems too."""

    members = []
    problems = []
    seen: dict[tuple[int, int], str] = {}
    for path in paths:
        absolute = absolute_path(path)
        if absolute.name == BASE_FILE:
            problems.append(f"{path}: {NOT_A_MEMBER}")
            continue

        try:
            identity = file_identity(absolute)
            checked = check_profile(absolute)
        except OSError as error:
            problems.append(f"{path}: {why(error)}")
            continue

        name = profile_name(path)
        if identity in seen:
            problems.append(f"{seen[identity]} and {name}: {FILE_AGAIN}")
            continue

        seen[identity] = name
        problems.extend(f"{path}: {found}" for found in checked.problems)
        if checked.profile is not None:
            members.append(ResolvedProfile(name, checked.profile))

    return members, problems


def place_of(paths: Sequence[Path]) -> str:
    """What a count line closes with: in the one file as given, or among the files given, by their number."""

    if len(paths) == 1:
        return f"in {paths[0]}"

    return f"among {len(paths)} files"


def check_set(paths: Sequence[Path]) -> Checked:
    """One file checked as check_profile checks it; several resolved each, every file's own problems first, and joined only when every file is clean, so a contradicting pair is reported over a clean set alone; the set's name then its hash the lines.

    Raises:
        OSError: the one file, or the base beside it, cannot be read; among several files that is a problem line.
    """

    if len(paths) == 1:
        return check_profile(paths[0])

    members, problems = resolved_set(paths)
    if problems:
        return Checked([], problems)

    try:
        member = joined(members)
    except ContradictionError as error:
        return Checked([], error.problems)

    return Checked(
        [member.name, profile_hash(member.profile)],
        [],
        member.profile,
        tuple(members),
    )

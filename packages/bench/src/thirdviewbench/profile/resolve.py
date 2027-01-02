"""One profile file resolved over the base beside it, several joined into one set, and what a run records of the result: its name, its canonical bytes, their sha256, and the order a set's members take."""

import hashlib
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.contracts.root import (
    BASE_FILE,
    BASELINES,
    CONDITIONS,
    LINE_BREAKS,
    Profile,
    ReaderBase,
    set_name,
    short_form,
)
from thirdviewbench.profile.contradictions import TABLE, ContradictionError
from thirdviewbench.readers.json_text import dumps
from thirdviewbench.readers.unread import is_there

# The folder beside the store that keeps the profiles, one tier under it, profiles/<tier>/<reader>/<file>.yaml: a reader folder names a profile with the file's stem.
PROFILES_FOLDER = "profiles"

# What a base.yaml under BASELINES earns, in root check and profile check alike: the folder's files stand alone by design.
MISPLACED_BASE = (
    f"a base file, which {BASELINES}/ never holds, its files standing alone"
)

# What joins two readers' lines into one reader's: each a noun phrase, so "also" says one person carries both.
READER_JOIN = ", also "

# The heading over each member's block in a joined rule, the member's stem after it: the stem alone, so a guide's heading names no condition the guide itself keeps quiet about.
HEADING = "## "

# Why a set is refused when a member's name comes again, the same file twice or two paths of one name: a set names each member once.
MEMBER_AGAIN = "a member given again, a set names each once"


@dataclass(frozen=True)
class ResolvedProfile:
    """A resolved profile under its name: a file's, <reader>/<stem> or the stem alone as profile_name gives it, or a set's, its members' names joined by PLUS."""

    name: str
    profile: Profile


def absolute_path(path: Path) -> Path:
    """The path absolute and lexically normal, every `..` collapsed and no symlink followed: the one form the folder rules read, so a bare name or a name through `..` is judged by the folder it names."""

    return Path(os.path.normpath(path.absolute()))


def misplaced(base: Path) -> bool:
    """Whether a base file sits under BASELINES, whose files stand alone."""

    return base.name == BASE_FILE and base.parent.name == BASELINES


def typed_path(path: Path) -> Path:
    """The path as typed, collapsed lexically, every `..` folded where it can be and nothing of the working directory prepended: what a name is read from, so a bare name from inside a linked folder carries no physical folder."""

    return Path(os.path.normpath(path))


def profiles_tier(root: Path) -> Path:
    """The profiles tier of a data root: for R at <X>/store/data/<tier>, <X>/profiles/<tier>, beside the store and never inside it.

    R.parent.parent.parent / PROFILES_FOLDER / R.name over the root made absolute lexically, a `..` folded
    and no symlink followed, so the pairing is read off the tree as laid out.
    """

    root = absolute_path(root)

    return root.parent.parent.parent / PROFILES_FOLDER / root.name


def profile_name(path: Path) -> str:
    """A profile's name in its path form, read from the path as typed: <reader>/<file> for a file typed as profiles/<tier>/<reader>/<file>.yaml, a reader folder of a profiles tier, else the file's stem, a standalone profile's or a bare name's."""

    path = typed_path(path)
    if path.parent.parent.parent.name == PROFILES_FOLDER:
        return f"{path.parent.name}/{path.stem}"

    return path.stem


def listed_name(relative: Path) -> str:
    """A profile's name off its place in a profiles tier's listing, <reader>/<file>.yaml under the tier: <reader>/<file>, what profile_name reads off the typed path through the tier folder."""

    return f"{relative.parent.name}/{relative.stem}"


def base_beside(path: Path) -> Path | None:
    """The base.yaml a profile file is laid over: the entry of that name beside it, a file or not, for the caller to refuse a non-file by name.

    None beside base.yaml itself, under BASELINES, and where nothing of the name is there. The path is read as
    given, so the caller makes it absolute first, or a bare name has no folder to judge.
    """

    if path.name == BASE_FILE or path.parent.name == BASELINES:
        return None

    beside = path.with_name(BASE_FILE)
    if not is_there(beside, follow_symlinks=False):
        return None

    return beside


def resolved(document: object, base: ReaderBase | None) -> Profile:
    """The profile a file's document resolves to: each field the document sets, else the base's, a set field replacing the base's whole, validated as one so every field's problem is reported together.

    Raises:
        RefusalError: the resolved fields are no profile, a document that is no mapping among them, with the file's document kept so a stray key is named by its place there.
    """

    fields = document
    if isinstance(document, dict):
        fields = {}
        if base is not None:
            fields.update(base.model_dump(exclude_unset=True))
        fields.update(document)

    try:
        return Profile.model_validate(fields)
    except RefusalError as error:
        refuse(error.over(document))


def canonical_bytes(profile: Profile) -> bytes:
    """The one byte form of a resolved profile: its fields as JSON with the keys sorted, no space, non-ASCII as itself, an absent field left out, in UTF-8.

    PyYAML's emitter varies quoting, width and escapes by version and content, so YAML has no one form; strings
    and lists of strings in canonical JSON have exactly one.
    """

    fields = profile.model_dump()
    text = dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    return text.encode("utf-8")


def profile_hash(profile: Profile) -> str:
    """sha256 hex over canonical_bytes: what a run records for its rule, one file's resolved profile or a set's joined one, and profile check prints last."""

    return hashlib.sha256(canonical_bytes(profile)).hexdigest()


def rank(profile: Profile) -> int:
    """A profile's place among a set's members: its first condition's index in CONDITIONS, after every condition when it has none."""

    if not profile.conditions:
        return len(CONDITIONS)

    return CONDITIONS.index(profile.conditions[0])


def canonical(profiles: dict[str, Profile]) -> list[str]:
    """The names of a set's members in canonical order: by rank, ties by name."""

    return sorted(profiles, key=lambda name: (rank(profiles[name]), name))


def stem(name: str) -> str:
    """A profile name's stem: what follows its slash, or the whole of a standalone profile's."""

    return name.rpartition("/")[2]


def once_each(lines: Iterable[str]) -> list[str]:
    """The lines with each at its first place and a later copy dropped."""

    return list(dict.fromkeys(lines))


def repeated_members(members: Sequence[ResolvedProfile]) -> list[str]:
    """Every member whose name an earlier member has, one line each by the name alone and MEMBER_AGAIN."""

    seen: set[str] = set()
    problems = []
    for member in members:
        if member.name in seen:
            problems.append(f"{member.name}: {MEMBER_AGAIN}")

        seen.add(member.name)

    return problems


def contradicted(members: Sequence[ResolvedProfile]) -> list[str]:
    """Every pair of members that holds a row of the contradictions table, one line each in the table's order: the two names and the row's reason, never a line's text."""

    return [
        f"{one.name} and {other.name}: {row.reason}"
        for row in TABLE
        for one, other in combinations(members, 2)
        if row.between(one.profile, other.profile)
    ]


def joined_rule(members: Sequence[ResolvedProfile]) -> str:
    """The rule of a set: the members' line ones joined by a space as its line one, a blank line, then each member's block under HEADING and its stem, every block closed by one newline and a blank line between two.

    A block loses its trailing line breaks alone, every separator str.splitlines reads, never a trailing space, which a
    Markdown hard line break ends in.
    """

    line_one = " ".join(short_form(member.profile.rule) for member in members)
    blocks = [
        f"{HEADING}{stem(member.name)}\n\n{member.profile.rule.rstrip(LINE_BREAKS)}\n"
        for member in members
    ]

    return f"{line_one}\n\n" + "\n".join(blocks)


def union(lists: Iterable[list[str] | None]) -> list[str] | None:
    """The lines of several optional lists as one, each at its first place; None when every list is None, since an empty list and an absent field would be two spellings of none."""

    given = [lines for lines in lists if lines is not None]
    if not given:
        return None

    return once_each(line for lines in given for line in lines)


def present(**fields: object) -> dict[str, object]:
    """The fields given, a None left out: the contract's one spelling of an absent optional field, which refuses a null."""

    return {name: value for name, value in fields.items() if value is not None}


def joined(members: Sequence[ResolvedProfile]) -> ResolvedProfile:
    """The set the members form: one profile, named by set_name and hashed by profile_hash as any profile is.

    One member is the identity, the same ResolvedProfile back. Several: the rule by joined_rule, the distinct reader
    lines joined by READER_JOIN, the check lines and the sources every member's once each, these four in the order
    given, and the conditions the union in CONDITIONS' order. The hash is profile_hash over that profile, so it
    follows each member's stem, in the headings, and what the join keeps in the order given, and nothing else: not a
    member's folder, which the set's name alone carries in the condition table's order, and not the conditions'
    given order, which CONDITIONS fixes.

    Raises:
        ContradictionError: a member's name comes again, said by the name, or two members hold a row of the contradictions table, every such pair named by the two members and the row's reason.
    """

    if len(members) == 1:
        return members[0]

    problems = [*repeated_members(members), *contradicted(members)]
    if problems:
        raise ContradictionError(problems)

    profiles = [member.profile for member in members]
    named = [condition for profile in profiles for condition in profile.conditions]
    fields = present(
        reader=READER_JOIN.join(once_each(profile.reader for profile in profiles)),
        conditions=[condition for condition in CONDITIONS if condition in named],
        rule=joined_rule(members),
        check=union(profile.check for profile in profiles),
        sources=union(profile.sources for profile in profiles),
    )

    return ResolvedProfile(
        set_name([member.name for member in members]), Profile.model_validate(fields)
    )

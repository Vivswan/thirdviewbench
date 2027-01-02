"""One profile's three forms, short.txt, full.md and SKILL.md, from the file as profile check resolves it, or a joined set's from several files, and the resolved profile's hash last.

The hash is profile check's over the resolved profile: it names what the forms hold, not the written bytes. The
skill's name comes from the file's own place, so two identical standalone files print one hash under two names; a
set's skill is named by its members' skill names in the set's own order, by each member's first condition, joined by a hyphen
where the set's own name has its plus. A skill name outside the Agent Skills name rule, one member or many, derives
to nothing. Every line naming a file under --out spells it as the folder was typed, never resolved.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.root import BASE_FILE, Profile, ordered, short_form
from thirdviewbench.profile.check import check_set, place_of
from thirdviewbench.profile.resolve import (
    ResolvedProfile,
    absolute_path,
    base_beside,
    profile_hash,
    profile_name,
    typed_path,
)
from thirdviewbench.readers.unread import is_folder_at, is_link_at

# The three files, in the order they are written and named on stdout.
SHORT = "short.txt"
FULL = "full.md"
SKILL = "SKILL.md"
FORMS = (SHORT, FULL, SKILL)

# What joins the members' skill names for a set's skill: a hyphen in place of the set name's PLUS, since a skill's name takes lowercase letters, digits and hyphens alone.
SKILL_JOIN = "-"

# The Agent Skills name rule: at most SKILL_NAME_LIMIT characters, lowercase letters and digits with single hyphens between them. One member's name or a set's.
SKILL_NAME_LIMIT = 64
SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

# Why a derive refuses a skill name, one line per rule broken, by the counts alone, never the name: the one owner of the two rules' words.
SKILL_NAME_TOO_LONG = "the set's skill name exceeds the Agent Skills limit of {limit} characters: {members} members, {characters} characters"
SKILL_NAME_CHARACTERS = "the set's skill name breaks the Agent Skills character rule, lowercase letters, digits and single hyphens: {members} members"

# Why base.yaml derives to nothing, however clean profile check finds it.
NOTHING_TO_DERIVE = f"{BASE_FILE} is a fragment, never a profile: nothing to derive"

# The skill's trigger line over the reader line, a noun phrase such as "a reader who skims".
TRIGGER = "Use for every reply to this reader: {reader}."

# What the two frontmatter lines escape: every character outside YAML's printable set, which the loader refuses
# in a stream, and within the set the tab and the line breaks NEL, LS and PS, so each line stays one physical line.
ESCAPED = re.compile(
    r"[^\x20-\x7E\xA0-\u2027\u202A-\uD7FF\uE000-\uFFFD\U00010000-\U0010FFFF]"
)


@dataclass(frozen=True)
class Written:
    """The forms written: each file in writing order, spelled under --out as the folder was typed, and the resolved profile's hash, which stdout prints last."""

    files: list[str]
    hash: str


@dataclass(frozen=True)
class Refused:
    """Nothing written: one line per problem, and what the count line closes with, the profile file the check's problems are in, as given, or the --out folder a taken form name is under."""

    problems: list[str]
    where: str


# The alias names the two outcomes, so it sits below them rather than in the constants block.
Derived = Written | Refused


def quoted(text: str) -> str:
    """The text as a YAML double-quoted scalar the strict loader reads back as exactly the text: a backslash and a double quote escaped, and each character of ESCAPED as its four-digit u escape."""

    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    escaped = ESCAPED.sub(lambda found: f"\\u{ord(found.group()):04X}", escaped)

    return f'"{escaped}"'


def forms(profile: Profile, name: str) -> dict[str, bytes]:
    """The three forms by file name, in writing order: line one of the rule with one newline, the rule block as the profile holds it, and the skill page, its frontmatter naming the skill and its trigger, a blank line, then the block."""

    short = short_form(profile.rule)
    description = quoted(TRIGGER.format(reader=profile.reader))
    frontmatter = f"---\nname: {quoted(name)}\ndescription: {description}\n---\n\n"

    return {
        SHORT: f"{short}\n".encode(),
        FULL: profile.rule.encode(),
        SKILL: f"{frontmatter}{profile.rule}".encode(),
    }


def skill_name(path: Path, beside: Path | None) -> str:
    """The skill's name from the path as typed, collapsed lexically: <folder>-<stem> for a file over the base beside it whose typed path carries its folder; the stem alone for a standalone file, or a bare name, which carries no folder to say."""

    if beside is None or path.parent.name in ("", ".."):
        return path.stem

    return f"{path.parent.name}-{path.stem}"


def set_skill_name(paths: Sequence[Path], members: Sequence[ResolvedProfile]) -> str:
    """The skill's name for the files given: one file's skill_name, or several members' in the set's order, joined by SKILL_JOIN, a hyphen where the set's own name has its PLUS.

    The order is set_name's, ordered over the members, so the set and its skill name the members alike; each
    member's file is the path of its name, the base beside it found by the absolute path, the name read from the
    typed one.
    """

    if len(paths) == 1:
        return skill_name(typed_path(paths[0]), base_beside(absolute_path(paths[0])))

    by_name = {profile_name(path): path for path in paths}
    names = ordered({member.name: member.profile for member in members})

    return SKILL_JOIN.join(
        skill_name(typed_path(by_name[name]), base_beside(absolute_path(by_name[name])))
        for name in names
    )


def skill_name_problems(name: str, members: int) -> list[str]:
    """Why the skill's name is refused under the Agent Skills name rule, one line per rule it breaks, none when it passes: the length past SKILL_NAME_LIMIT, then the characters outside SKILL_NAME, each by the counts alone."""

    problems = []
    if len(name) > SKILL_NAME_LIMIT:
        problems.append(
            SKILL_NAME_TOO_LONG.format(
                limit=SKILL_NAME_LIMIT, members=members, characters=len(name)
            )
        )

    if SKILL_NAME.fullmatch(name) is None:
        problems.append(SKILL_NAME_CHARACTERS.format(members=members))

    return problems


def taken(out: GivenFolder) -> list[str]:
    """The form names already taken under `out` by what no form is written through or over, one line each by the typed spelling: a symlink, which a write would follow, or a directory."""

    problems = []
    for file_name in FORMS:
        file = out.path / file_name
        if is_link_at(file):
            problems.append(
                f"{out.as_given(file_name)} is a symlink: no form is written through a link"
            )
            continue

        if is_folder_at(file):
            problems.append(
                f"{out.as_given(file_name)} is a directory: no form is written in its place"
            )

    return problems


def written(profile: Profile, name: str, out: GivenFolder) -> Written:
    """The profile's three forms written under `out`, made when missing, the three files overwritten and nothing else touched, the skill named `name`, each file spelled under the folder as typed.

    Raises:
        OSError: the folder cannot be made or a form cannot be written.
    """

    out.path.mkdir(parents=True, exist_ok=True)
    files = []
    for file_name, content in forms(profile, name).items():
        (out.path / file_name).write_bytes(content)
        files.append(out.as_given(file_name))

    return Written(files, profile_hash(profile))


def derive_set(paths: Sequence[Path], out: GivenFolder) -> Derived:
    """The files' three forms under `out`: one file's as check resolves it, several files' as their join's; base.yaml alone, what check refuses, a skill name outside the Agent Skills name rule, or a link or directory at a form's name derives to nothing.

    Each path is made absolute as profile check makes it, collapsed lexically and never through a symlink, so the two commands read one profile from one spelling.

    Raises:
        OSError: the one file, or the base beside it, cannot be read, or a form cannot be written.
    """

    if len(paths) == 1 and absolute_path(paths[0]).name == BASE_FILE:
        return Refused([NOTHING_TO_DERIVE], place_of(paths))

    checked = check_set(paths)
    if checked.profile is None:
        return Refused(checked.problems, place_of(paths))

    name = set_skill_name(paths, checked.members)
    problems = skill_name_problems(name, len(paths))
    if problems:
        return Refused(problems, place_of(paths))

    problems = taken(out)
    if problems:
        return Refused(problems, f"under {out.given}")

    return written(checked.profile, name, out)

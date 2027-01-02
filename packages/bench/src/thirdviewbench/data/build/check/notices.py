"""The notices guard: a profiles tier's files against its NOTICES.md both ways, and no attribution or licence form in a profile's prompt-bearing lines, which the notice alone keeps.

Both ways: each sources URL is named by a section of the notice, and each file a section's Used in line
names carries one of that section's URLs. The notice is read by its landed shape, the convention
check/__init__.py's docstring states: a section opens at a second-level heading, its Used in bullet names
the citing files as <reader>/<file>.yaml, and a URL runs from its scheme to the next whitespace, less the
punctuation a sentence closes it with. The forms are the profile library's attribution table, the one the
profile check reads.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from thirdviewbench.arguments import placed_at
from thirdviewbench.contracts.root import BASE_FILE, PROFILE_NAME, Profile
from thirdviewbench.data.build.check.records import NOTICES, ProfilesTier
from thirdviewbench.data.build.folder.listing import Listing, Relative
from thirdviewbench.profile.attribution import attribution_problems
from thirdviewbench.profile.resolve import PROFILES_FOLDER, listed_name, misplaced

# Where a section opens: a second-level heading, one per outside document.
HEADING = "## "

# The bullet of a section naming the profile files that cite its document.
USED_IN = "- **Used in:**"

# A profile file as the Used in line names one: a profile name with its suffix, which profile_name reads back.
PROFILE_FILE = re.compile(rf"\b{PROFILE_NAME}\.yaml\b")

# A URL runs from its scheme to the next whitespace.
URL = re.compile(r"https?://\S+")

# What a sentence closes a URL with, no part of it.
CLOSING = ".,;:"


@dataclass(frozen=True)
class Section:
    """One section of the notice: its position among the sections from one, the URLs its text carries in order and once each, and the profile files its Used in line names."""

    position: int
    urls: list[str]
    files: list[str]


def urls_in(text: str) -> list[str]:
    """The URLs the text carries, in order and once each, a sentence's closing punctuation stripped."""

    return list(dict.fromkeys(url.rstrip(CLOSING) for url in URL.findall(text)))


def files_in(body: list[str]) -> list[str]:
    """The profile files a section's Used in lines name, in order and once each. A URL's text is set aside first: a path ending in .yaml names no file of the tier."""

    files = [
        file
        for line in body
        if line.startswith(USED_IN)
        for file in PROFILE_FILE.findall(URL.sub(" ", line))
    ]

    return list(dict.fromkeys(files))


def sections_of(text: str) -> list[Section]:
    """The notice's sections in order: what sits under each second-level heading until the next, the text above the first heading being no section."""

    bodies: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith(HEADING):
            bodies.append([])
        elif bodies:
            bodies[-1].append(line)

    return [
        Section(position, urls_in("\n".join(body)), files_in(body))
        for position, body in enumerate(bodies, 1)
    ]


def place_of(section: Section) -> str:
    """How a problem names a section: its position alone, never its heading's words or a URL's host, which is the document's text."""

    return f"section {section.position}"


def urls_of(profile: Profile) -> set[str]:
    """Every URL the profile's sources field carries."""

    return {url for line in profile.sources or [] for url in urls_in(line)}


def cited_problems(
    profiles: dict[str, Profile], sections: list[Section], present: bool
) -> list[str]:
    """One line per URL of a profile's sources field that no section names, by the file and the field's index, the URL unsaid, its host included. With no notices file in the tier, every such URL is one, said so."""

    named = {url for section in sections for url in section.urls}
    kind = f"has no section in {NOTICES}"
    if not present:
        kind = f"has no notice, the tier has no {NOTICES}"

    return [
        f"{PROFILES_FOLDER}/{name}.yaml: sources.{index}: its URL {kind}"
        for name, profile in profiles.items()
        for index, line in enumerate(profile.sources or [])
        for url in urls_in(line)
        if url not in named
    ]


def named_problems(
    listing: Listing,
    profiles: dict[str, Profile],
    refused: set[Relative],
    sections: list[Section],
) -> list[str]:
    """One line per profile file a section's Used in line names that the tier lacks, or whose sources carry none of the section's URLs, by the section's place and the file's place among the line's, never the name, which is the notice's text.

    A base file carries no sources, so a section naming a valid one is the second kind. A named path the
    layout refused gets no line here, the refusal being enough: a symlink there, a folder where a base
    file would be, a file the loader or the contract refused, a base out of place or in a folder of
    `refused`.
    """

    files = set(listing.files)
    symlinks = set(listing.symlinks)
    folders = set(listing.folders)
    problems = []
    for section in sections:
        count = len(section.files)
        for position, file in enumerate(section.files, 1):
            relative = Path(PROFILES_FOLDER) / file
            if relative in symlinks:
                continue

            if relative.name == BASE_FILE and relative in folders:
                continue

            where = (
                f"{NOTICES}: {place_of(section)}: Used in file {position} of {count}"
            )
            if relative not in files:
                problems.append(f"{where}, no such file under {PROFILES_FOLDER}/")
                continue

            profile = profiles.get(listed_name(relative))
            if profile is None and relative.name != BASE_FILE:
                continue

            if relative.name == BASE_FILE and (
                relative.parent in refused or misplaced(relative)
            ):
                continue

            carried = set() if profile is None else urls_of(profile)
            if not carried & set(section.urls):
                problems.append(f"{where}, whose sources carry none of its URLs")

    return problems


def prompt_problems(profiles: dict[str, Profile]) -> list[str]:
    """One line per form of the attribution table a prompt-bearing line of a resolved profile holds, by the file and the library's own words: the field, the line's number and the form's name, never the line's text."""

    return [
        f"{PROFILES_FOLDER}/{name}.yaml: {problem}"
        for name, profile in profiles.items()
        for problem in attribution_problems(profile)
    ]


def notice_problems(
    profiles_tier: ProfilesTier, profiles: dict[str, Profile], refused: set[Relative]
) -> list[str]:
    """The three rules over the profiles tier: the profiles' sources URLs against the notice's sections, the sections' named files against the profiles, then the profiles' prompt-bearing lines against the attribution table.

    Args:
        profiles_tier: the profiles tier beside the root's store, listed under profiles/.
        profiles: the profiles resolved from the tier, by name, as profiles_of gives them.
        refused: the folders whose base file the layout refused, as profiles_of gives them.

    Returns:
        One line per problem in root check's form, the place then the kind, with no URL's text or host, no words of the notice and no line of a profile in any.

    Raises:
        OSError: the notices file cannot be read.
    """

    relative = Relative(Path(NOTICES))
    present = relative in profiles_tier.listing.files
    sections: list[Section] = []
    if present:
        with placed_at(NOTICES):
            text = profiles_tier.path_of(relative).read_text(
                encoding="utf-8", errors="replace"
            )
        sections = sections_of(text)

    return [
        *cited_problems(profiles, sections, present),
        *named_problems(profiles_tier.listing, profiles, refused, sections),
        *prompt_problems(profiles),
    ]

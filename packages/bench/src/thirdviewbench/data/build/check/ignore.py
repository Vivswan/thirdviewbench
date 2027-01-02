"""The ignore gate: the files under the root outside sources/ and the profiles tier's files that git ignores, each one a tracked tier would lose silently, where git found each rule, and a git that could not answer as a problem, never a skip.

sources/ is the hub dataset repository's, and git's rule over it is by design. The two trees are
asked apart, each in its own work tree: the data root may sit where git ignores it whole while
the profiles tier is tracked.
"""

import subprocess
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Literal

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.store import SOURCES_FOLDER
from thirdviewbench.data.build.check.records import (
    PROFILES_FOLDER,
    Outcome,
    ProfilesTier,
)
from thirdviewbench.data.build.folder.listing import Listing, Relative
from thirdviewbench.git import git, outside_any_repository


@dataclass(frozen=True)
class Standing:
    """How one tree stood against git's ignore rules: measured over its files, or why not, the files counted, and the problems.

    The kinds: measured; outside a git work tree; ignored as a whole; unanswered, git could not
    answer; absent, no such tree. One problem per file a rule excludes, or one when git could not
    answer.
    """

    kind: Literal["measured", "outside", "whole", "unanswered", "absent"]
    files: int
    problems: list[str]


def unanswered(result: subprocess.CompletedProcess[str], where: str) -> Standing:
    """A tree whose git could not answer: one problem carrying git's exit code, never its stderr, which names the folder it was asked in."""

    return Standing(
        "unanswered", 0, [f"{where}git could not answer: exit {result.returncode}"]
    )


def rule_source(source: str) -> str:
    """Where git found an ignore rule, by role alone: the global excludes file, the repository's own info/exclude, or a .gitignore of the work tree; never the path git names, which may sit under the operator's home."""

    if source.endswith("info/exclude"):
        return "the repository's info/exclude"

    if Path(source).is_absolute():
        return "the global excludes file"

    return "a .gitignore of the work tree"


def tracked_files(listing: Listing) -> list[Relative]:
    """The files of the listing a tracked tier keeps in git: every file outside sources/."""

    return [
        relative for relative in listing.files if relative.parts[0] != SOURCES_FOLDER
    ]


def tree_files(listing: Listing, under: Relative | None) -> list[Relative]:
    """The files git is asked about, by their listed names: the root's files outside sources/, or every file of the profiles tier's listing."""

    if under is None:
        return tracked_files(listing)

    return list(listing.files)


def git_paths(files: list[Relative], under: Relative | None) -> list[Relative]:
    """The paths git sees the listed files at from their tree's folder, in order: the names as listed, or each less the profiles/ the profiles tier's listing opens every name with."""

    if under is None:
        return files

    return [Relative(relative.relative_to(under)) for relative in files]


def tree_standing(
    folder: Path, listing: Listing, under: Relative | None, where: str
) -> Standing:
    """One tree's files against git's ignore rules, asked in the tree's own work tree: each file by its listed name and the path git sees it at from `folder`, both the listing's own; `where` opens a problem of git's own.

    Outside a git work tree, or under a folder git ignores as a whole, nothing is measured and the
    standing says which; any other failure of git is a problem.
    """

    files = tree_files(listing, under)
    seen = git_paths(files, under)
    resolved = folder.resolve()
    toplevel = git(resolved, "rev-parse", "--show-toplevel")
    if outside_any_repository(toplevel):
        return Standing("outside", 0, [])

    if toplevel.returncode != 0:
        return unanswered(toplevel, where)

    # The work tree's own top is tracked by definition, so only a folder below it can be ignored as a whole.
    if resolved != Path(toplevel.stdout.strip()):
        whole = git(
            resolved.parent, "check-ignore", "-q", "--no-index", "--", resolved.name
        )
        if whole.returncode == 0:
            return Standing("whole", 0, [])

        if whole.returncode != 1:
            return unanswered(whole, where)

    paths = "".join(f"{seen_at.as_posix()}\0" for seen_at in seen)
    found = git(
        resolved, "check-ignore", "-z", "-v", "--no-index", "--stdin", stdin=paths
    )
    if found.returncode not in (0, 1):
        return unanswered(found, where)

    # Under -z -v, each matched path comes as four NUL-ended fields: the rule's source, its line, the rule, the path.
    # A negated rule, shown with its leading !, includes the path, so it is no exclusion. The path is said as the
    # listing has it and the rule by its source's role and line, never by git's text.
    listed = {
        seen_at.as_posix(): relative
        for relative, seen_at in zip(files, seen, strict=True)
    }
    fields = found.stdout.split("\0")[:-1]
    problems = [
        f"{listed.get(path, 'a file outside the listing')}: ignored by {rule_source(source)}, line {int(number)}"
        for source, number, rule, path in batched(fields, 4, strict=True)
        if not rule.startswith("!")
    ]

    return Standing("measured", len(files), problems)


def root_words(tier: GivenFolder, standing: Standing) -> str:
    """The data root's standing as the covered line opens: the files outside sources/ measured, or skipped with the tier as given, or not measured."""

    if standing.kind == "measured":
        return f"{standing.files} file(s) outside {SOURCES_FOLDER}/ against git's ignore rules"

    if standing.kind == "outside":
        return f"skipped, {tier.given} is outside a git work tree"

    if standing.kind == "whole":
        return f"skipped, {tier.given} is ignored as a whole"

    return "not measured, git could not answer"


def profiles_words(standing: Standing) -> str:
    """The profiles tier's standing as the covered line closes: its files measured, or why not, by its role alone."""

    if standing.kind == "measured":
        return f"{standing.files} file(s) against git's ignore rules"

    if standing.kind == "outside":
        return "outside a git work tree"

    if standing.kind == "whole":
        return "ignored as a whole"

    if standing.kind == "unanswered":
        return "not measured, git could not answer"

    return "absent"


def ignored(
    tier: GivenFolder, listing: Listing, profiles_tier: ProfilesTier
) -> Outcome:
    """The files under the root outside sources/, and the profiles tier's files, that git ignores, each one a tracked tier would lose silently to a rule.

    Each tree is said with its own standing: skipped, with the tier as given, where the root is
    outside a git work tree or ignored as a whole, as an ignored tier is; the profiles tier by its
    role, absent when no folder sits beside the store. Any other failure of git is a problem.
    """

    under = tree_standing(tier.path, listing, None, "")
    beside = Standing("absent", 0, [])
    if profiles_tier.listing.folders:
        beside = tree_standing(
            profiles_tier.root,
            profiles_tier.listing,
            PROFILES_FOLDER,
            "the profiles tier: ",
        )

    return Outcome(
        "ignored",
        f"{root_words(tier, under)}, the profiles tier {profiles_words(beside)}",
        [*under.problems, *beside.problems],
    )

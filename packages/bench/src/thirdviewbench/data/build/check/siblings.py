"""The siblings gate: every tier beside the root walked once, the source names a tier's listing breaches, the tiers whose names sit within the checked tier's rule, and a session this root stores that a tier beside it stores too."""

import re
from pathlib import Path

from thirdviewbench.arguments import GivenFolder, placed_at
from thirdviewbench.contracts.root import SOURCE_NAME
from thirdviewbench.contracts.store import SESSIONS_FILE
from thirdviewbench.data.build.check.records import (
    SESSIONS,
    SOURCE_FOLDERS,
    SOURCE_RULE,
    Outcome,
    Tables,
)
from thirdviewbench.data.build.folder.listing import Listed, Listing, listing_of
from thirdviewbench.data.store import SESSIONS_TABLE, StoreError, column_values
from thirdviewbench.readers.unread import is_folder_at, is_link_at


def stored_ids_of(
    name: Listed, folder: Path, listing: Listing
) -> tuple[dict[str, list[str]], list[str]]:
    """Every session id the tier `name` beside the root stores, each with the places storing it, <file>, row <n> in listing order, read off the id column alone, and one line per file the reader refuses, by the path and the reader's words.

    Raises:
        PlacedError: a file cannot be opened or read, placed at the tier's name and the file's listing path.
    """

    ids: dict[str, list[str]] = {}
    refusals = []
    for relative in listing.files_matching(SESSIONS):
        try:
            with placed_at(f"{name}: {relative}"):
                values = column_values(
                    folder / relative, SESSIONS_TABLE, "session_sha256"
                )
                for number, (value, _, _) in enumerate(values, 1):
                    ids.setdefault(str(value), []).append(f"{relative}, row {number}")
        except StoreError as error:
            refusals.append(f"{relative}: {error}")

    return ids, refusals


def siblings_of(tier: GivenFolder) -> dict[Listed, Listing]:
    """Every tier beside the root, by name in sorted order, each walked once here for the checks that look across tiers.

    Raises:
        PlacedError: the folder above the root cannot be listed, or a tier beside the root cannot be walked, said by its position among them and the tier as given.
    """

    resolved = tier.path.resolve()
    with placed_at(f"the folder above {tier.given}"):
        beside = sorted(
            path
            for path in resolved.parent.iterdir()
            if is_folder_at(path) and not is_link_at(path) and path != resolved
        )

    siblings = {}
    for position, path in enumerate(beside, 1):
        with placed_at(f"tier {position} of {len(beside)} beside {tier.given}"):
            siblings[Listed(path.name)] = listing_of(path)

    return siblings


def breach_of_rule(listing: Listing) -> str | None:
    """The source rule's breach when a source folder of the listing is named outside it, in the layout's words, None when every source name is in rule.

    Read over the checked tier and the tiers beside it alike by the pair and overlap checks: a
    name outside its rule cannot be a row's label or a report's entry, so a tier with one is
    compared with nothing.
    """

    if SOURCE_RULE.outside(listing):
        return SOURCE_RULE.breach

    return None


def unsayable(name: str, breach: str) -> Outcome:
    """The pair or overlap check named `name` skipped over a tier whose own names breach the source rule: said with the breach, which the layout names by its place."""

    return Outcome(
        name, f"skipped, {breach} under sources/, which the layout names", []
    )


def siblings_in_rule(
    siblings: dict[Listed, Listing],
) -> tuple[dict[Listed, Listing], list[str]]:
    """The tiers beside the root whose names sit within the rules the checked tier's own are held to, and one layout line per tier left out, by its position among the tiers.

    A folder beside the root with no source folder under sources/ is no tier and compares with
    nothing, a work tree's own folders among them. A tier's folder name within SOURCE_NAME and
    its listing within breach_of_rule's rule: a name outside them cannot be said in a line or a
    report, so the tier is compared with nothing, and the line names the kind and the place alone.
    """

    tiers = [
        (name, listing)
        for name, listing in siblings.items()
        if listing.folders_matching(SOURCE_FOLDERS)
    ]
    kept: dict[Listed, Listing] = {}
    problems = []
    for position, (name, listing) in enumerate(tiers, 1):
        where = f"tier {position} of {len(tiers)} beside the root"
        breach = breach_of_rule(listing)
        if re.fullmatch(SOURCE_NAME, name) is None:
            problems.append(f"{where}: a tier name matches {SOURCE_NAME}")
        elif breach is not None:
            problems.append(f"{where}: {breach}")
        else:
            kept[name] = listing

    return kept, problems


def overlap(
    tier: GivenFolder, tables: Tables, siblings: dict[Listed, Listing]
) -> Outcome:
    """A session this root stores that a tier beside it stores too: public must never hold a private session.

    Ids are content hashes, so the id says what the bytes would. A sibling's sessions file the
    reader refuses hides what it may store, so it is a problem by its path under the sibling's
    name. Skipped, and said with the tier as given, when no folder sits beside the root.
    """

    if not siblings:
        return Outcome("overlap", f"skipped, no tier beside {tier.given}", [])

    mine = [
        (tables.table_path(source, SESSIONS_FILE), fact)
        for source, held in tables.by_source.items()
        for fact in held.sessions or []
    ]
    parent = tier.path.resolve().parent
    problems = []
    for name, sibling in siblings.items():
        theirs, refusals = stored_ids_of(name, parent / name, sibling)
        problems.extend(f"{name}: {refusal}" for refusal in refusals)
        for relative, fact in mine:
            if fact.session_sha256 not in theirs:
                continue

            where = ", ".join(theirs[fact.session_sha256])
            problems.append(
                f"{relative}: row {fact.number}: its session is also in {name} at {where}"
            )

    names = ", ".join(siblings)
    return Outcome("overlap", f"{len(mine)} session(s) against {names}", problems)

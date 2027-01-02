"""The tier file gate: the profiles tier's files over their bases, and tier.yaml against the root.

tier.yaml is held on four sides: its drafting against the task rows' model authors, its splits
against the task rows, its calibration hash against calibration/, and its embedder against the
embeddings rows.
"""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel

from thirdviewbench.arguments import placed_at
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import (
    BASE_FILE,
    PROFILE_NAME,
    Drafting,
    Profile,
    ReaderBase,
)
from thirdviewbench.contracts.store import (
    TASKS_FILE,
    TIER_FILE,
    ModelAuthor,
    TaskRow,
    TierFile,
)
from thirdviewbench.data.build.check.records import (
    CALIBRATION,
    PROFILES,
    PUBLIC_TIER,
    TIER_YAML,
    Outcome,
    ProfilesTier,
    Tables,
    base_folders,
)
from thirdviewbench.data.build.draft.select import mean_of
from thirdviewbench.data.build.folder.hashes import folder_hash
from thirdviewbench.data.build.folder.listing import Listing, Relative
from thirdviewbench.profile.resolve import (
    MISPLACED_BASE,
    listed_name,
    misplaced,
    resolved,
)
from thirdviewbench.readers.strict_yaml import loaded_yaml, parsed, refusal


def bases_of(
    profiles_tier: ProfilesTier,
) -> tuple[dict[Relative, ReaderBase], set[Relative], list[str]]:
    """Every base.yaml of the profiles tier read: the fragments by their folder, the folders whose base was refused, and one line per base refused, under BASELINES, whose files stand alone by design, or a folder where the file would be.

    Under BASELINES nothing is refused for the siblings, which stand alone whatever sits beside them.
    """

    listing = profiles_tier.listing
    bases: dict[Relative, ReaderBase] = {}
    refused: set[Relative] = set()
    problems = []
    for relative in base_folders(listing):
        problems.append(f"{relative}: a folder where the base file would be")
        if not misplaced(relative):
            refused.add(relative.parent)

    for relative in listing.files_matching(PROFILES):
        if relative.name != BASE_FILE:
            continue

        if misplaced(relative):
            problems.append(f"{relative}: {MISPLACED_BASE}")
            continue

        try:
            with placed_at(str(relative)):
                bases[relative.parent] = parsed(
                    profiles_tier.path_of(relative), ReaderBase
                )
        except (RefusalError, yaml.YAMLError) as error:
            problems.append(f"{relative}: {refusal(error)}")
            refused.add(relative.parent)

    return bases, refused, problems


def profiles_of(
    profiles_tier: ProfilesTier,
) -> tuple[dict[str, Profile], set[Relative], list[str]]:
    """Every profile file of the profiles tier resolved over the base beside it, by name, the folders whose base was refused, and one line per file named outside PROFILE_NAME, refused by the loader or the resolution, and per base out of place.

    A sibling of a refused base is left unresolved with no line of its own, the base's being enough.
    """

    bases, refused, problems = bases_of(profiles_tier)
    profiles: dict[str, Profile] = {}
    for relative in profiles_tier.listing.files_matching(PROFILES):
        if relative.name == BASE_FILE or relative.parent in refused:
            continue

        name = listed_name(relative)
        if re.fullmatch(PROFILE_NAME, name) is None:
            problems.append(f"{relative}: a profile name matches {PROFILE_NAME}")
            continue

        try:
            with placed_at(str(relative)):
                text = profiles_tier.path_of(relative).read_bytes()
            document = loaded_yaml(text)
            profiles[name] = resolved(document, bases.get(relative.parent))
        except (RefusalError, yaml.YAMLError) as error:
            problems.append(f"{relative}: {refusal(error)}")

    return profiles, refused, problems


def task_rows(tables: Tables) -> list[tuple[Relative, int, TaskRow]]:
    """The trajectory rows under sources/*/tasks.parquet, each as its file, row number and row, in listing and file order."""

    return [
        (tables.table_path(source, TASKS_FILE), number, row)
        for source, held in tables.by_source.items()
        for number, row in enumerate(held.tasks or [], 1)
    ]


def model_authors(row: TaskRow) -> list[tuple[str, ModelAuthor]]:
    """Every model author of the row with its field, queries.<q>.author or queries.<q>.facts.<f>.author, in order."""

    authors = []
    for place, query in enumerate(row.queries):
        if query.author.model is not None:
            authors.append((f"queries.{place}.author", query.author.model))

        for position, fact in enumerate(query.facts):
            if fact.author.model is not None:
                authors.append(
                    (f"queries.{place}.facts.{position}.author", fact.author.model)
                )

    return authors


def author_problems(author: ModelAuthor, drafting: Drafting, field: str) -> list[str]:
    """How one model author disagrees with the tier file's drafting, each by the author's field.

    Its model at its effort is no drafter, a scores entry names no scorer and no pilot scorer, a
    scorer has no entry, or the mean over the scorers is under the floor.

    The mean is the selection's own, the one score it kept the text by; an entry and a scorer are
    named by position, never by id.
    """

    problems = []
    drafters = {(drafter.id, drafter.reasoning) for drafter in drafting.drafters}
    if (author.id, author.reasoning) not in drafters:
        problems.append(f"{field} names no drafter of the drafting")

    scorers = {*drafting.scorers, *drafting.pilot_scorers}
    scores = {entry.scorer: entry.score for entry in author.scores}
    problems.extend(
        f"{field}.scores entry {position} of {len(scores)} names no scorer of the drafting"
        for position, key in enumerate(scores, 1)
        if key not in scorers
    )

    count = len(drafting.scorers)
    lacking = [
        f"{field}.scores lacks scorer {position} of {count} of the drafting"
        for position, scorer in enumerate(drafting.scorers, 1)
        if scorer not in scores
    ]
    if lacking:
        return [*problems, *lacking]

    mean = mean_of([scores[scorer] for scorer in drafting.scorers])
    if mean is not None and mean < drafting.thresholds.score:
        problems.append(
            f"{field}.scores mean over the drafting's scorers is under its score floor"
        )

    return problems


def drafting_standing(
    rows: list[tuple[Relative, int, TaskRow]], declared: TierFile
) -> tuple[str, list[str]]:
    """How tier.yaml's drafting stands against the task rows' model authors: a note for the covered line, and a problem per author with no drafting in the file or per author's disagreement with it.

    The drafting is the run's record, which the build writes into tier.yaml ahead of any
    trajectory and keeps over rows with no model-drafted text, so it stands with no author to
    compare. A row is named by its file and number.
    """

    if not rows:
        note = (
            "drafting none"
            if declared.drafting is None
            else "drafting ahead of any trajectory"
        )
        return note, []

    authors = [
        (relative, number, field, author)
        for relative, number, row in rows
        for field, author in model_authors(row)
    ]

    drafting = declared.drafting
    if drafting is None:
        problems = [
            f"{TIER_FILE}: {relative} row {number} {field} is a model's and the file has no drafting"
            for relative, number, field, _ in authors
        ]
        return ("drafting unmatched" if problems else "drafting none"), problems

    problems = [
        f"{TIER_FILE}: {relative} row {number} {problem}"
        for relative, number, field, author in authors
        for problem in author_problems(author, drafting, field)
    ]
    if problems:
        return "drafting unmatched", problems

    return f"drafting over {len(authors)} model-drafted text(s)", []


def split_standing(
    rows: list[tuple[Relative, int, TaskRow]], declared: TierFile
) -> tuple[str, list[str]]:
    """How tier.yaml's splits stand against the task rows: a note for the covered line, and a problem per entry naming a session with no trajectory row under sources/, by the split's name and the entry's position.

    The entry's id reaches no line: a split names sessions by their ids, and the trajectory the
    id selects is the row under sources/ whose session it is.
    """

    if not declared.splits:
        return "splits none", []

    stored = {row.session_sha256 for _, _, row in rows}
    problems = [
        f"{TIER_FILE}: splits.{name}.{index} names no trajectory row under sources/"
        for name, ids in declared.splits.items()
        for index, id in enumerate(ids)
        if id not in stored
    ]
    if problems:
        return "splits unmatched", problems

    count = sum(len(ids) for ids in declared.splits.values())
    return f"splits over {count} trajectory(ies)", []


def calibration_standing(
    root: Path, listing: Listing, declared: TierFile
) -> tuple[str, list[str]]:
    """How tier.yaml's calibration hash stands against calibration/, as a note for the covered line and the problem when the folder hashes to something else."""

    if declared.calibration_sha256 is None:
        return "no calibration hash", []

    if root.resolve().name == PUBLIC_TIER or CALIBRATION not in listing.folders:
        return "calibration not present here", []

    files = [
        relative.relative_to(CALIBRATION)
        for relative in listing.files_matching(f"{CALIBRATION}/**")
    ]
    with placed_at(str(CALIBRATION)):
        matched = folder_hash(root / CALIBRATION, files) == declared.calibration_sha256
    if matched:
        return "calibration matched", []

    return "calibration unmatched", [
        f"{TIER_FILE}: calibration_sha256 differs from calibration/"
    ]


def embedder_standing(
    declared: TierFile, rows: dict[str, int]
) -> tuple[str, list[str]]:
    """How tier.yaml's embedder stands against the tier's embeddings files, as a note for the covered line and the problem when it has no rows: by its role alone."""

    if declared.embedder is None:
        return "embedder none", []

    count = rows.get(declared.embedder.grouped(), 0)
    if count == 0:
        return "embedder without rows", [
            f"{TIER_FILE}: the embedder has no rows in the tier's embeddings files"
        ]

    return f"embedder with {count} row(s)", []


def declared_of(records: dict[Relative, BaseModel]) -> TierFile | None:
    """tier.yaml as parsed, None when the root lacks it or the loader or the contract refused it, which is the layout's line."""

    declared = records.get(TIER_YAML)
    return declared if isinstance(declared, TierFile) else None


def tier_file(
    root: Path,
    listing: Listing,
    records: dict[Relative, BaseModel],
    tables: Tables,
    rows: dict[str, int],
) -> Outcome:
    """tier.yaml against the root: its drafting by the task rows' model authors, its splits by the task rows, its calibration hash by calibration/, its embedder by the rows per model.

    Skipped, and said, with no tier.yaml read: one missing or refused is the layout check's
    problem, said here and not counted again.
    """

    declared = declared_of(records)
    if declared is None:
        return Outcome("tier", f"skipped, {TIER_FILE} missing or refused", [])

    tasks = task_rows(tables)
    drafting, problems = drafting_standing(tasks, declared)
    splits, split_problems = split_standing(tasks, declared)
    problems.extend(split_problems)
    calibration, calibration_problems = calibration_standing(root, listing, declared)
    problems.extend(calibration_problems)
    embedder, embedder_problems = embedder_standing(declared, rows)
    problems.extend(embedder_problems)

    covered = f"{TIER_FILE} over trajectories {len(tasks)}, {splits}, {calibration}, {embedder}, {drafting}"

    return Outcome("tier", covered, problems)


def threshold_of(
    near_duplicate: float | None, records: dict[Relative, BaseModel]
) -> float | None:
    """The cosine the pair check runs above: --near-duplicate when given, else tier.yaml's when it names one, else None."""

    if near_duplicate is not None:
        return near_duplicate

    declared = declared_of(records)
    return declared.near_duplicate if declared is not None else None


def embedder_of(records: dict[Relative, BaseModel]) -> str | None:
    """The embedder tier.yaml names, as NAME:model as the rows carry it, None without the file or with one naming none."""

    declared = declared_of(records)
    if declared is not None and declared.embedder is not None:
        return declared.embedder.grouped()

    return None

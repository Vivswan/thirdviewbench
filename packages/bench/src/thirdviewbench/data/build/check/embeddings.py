"""The embeddings gate: every source's embedding rows against the sessions stored beside them, the rows and vector widths per model, the near pairs above the threshold and the sessions they drop, the rows missing, and the standing against each sibling."""

from pathlib import Path

import numpy as np

from thirdviewbench.arguments import placed_at
from thirdviewbench.contracts.build import DroppedSession, Phase
from thirdviewbench.contracts.store import (
    EMBEDDINGS_FILE,
    SESSIONS_FILE,
    SOURCES_FOLDER,
    EmbeddingRow,
)
from thirdviewbench.data.build.check.readers import source_of
from thirdviewbench.data.build.check.records import (
    EMBEDDINGS,
    NO_COSINE,
    NO_FILE,
    NO_ROWS,
    PASS_COSINE,
    RUN_EMBED,
    SESSIONS,
    SESSIONS_GATE,
    SOURCE_FOLDERS,
    Models,
    Near,
    Outcome,
    Tables,
)
from thirdviewbench.data.build.embed.embeddings import near_pairs, unit_vectors
from thirdviewbench.data.build.folder.listing import Listed, Listing, Relative
from thirdviewbench.data.store import (
    EMBEDDINGS_TABLE,
    SESSIONS_TABLE,
    StoreError,
    column_values,
    read_rows,
)

# A file's rows with their row numbers, counted from one in the file at the read, which a row keeps through any filtering so a line names the file's own row.
type Numbered = list[tuple[int, EmbeddingRow]]


def numbered(rows: list[EmbeddingRow]) -> Numbered:
    """A file's rows as read, numbered from one in file order."""

    return list(enumerate(rows, 1))


def stores_of(tables: Tables) -> dict[Relative, Numbered]:
    """Every embeddings file the tier's source folders hold, read already, by its path, each row with its row number."""

    return {
        tables.table_path(source, EMBEDDINGS_FILE): numbered(held.embeddings)
        for source, held in tables.by_source.items()
        if held.embeddings is not None
    }


# The session ids a tier stores, by source folder: each id with its row number in the folder's sessions file, counted from one, which the problem lines name in the id's stead.
type Stored = dict[Relative, dict[str, int]]


def ids_of(tables: Tables) -> Stored:
    """Every session id stored under each source folder that holds a sessions file, by the folder, each with its row number."""

    return {
        Relative(Path(SOURCES_FOLDER) / source): {
            fact.session_sha256: number for number, fact in enumerate(held.sessions, 1)
        }
        for source, held in tables.by_source.items()
        if held.sessions is not None
    }


def rows_per_model(stores: dict[Relative, Numbered]) -> dict[str, int]:
    """The rows every model has over the files, by model."""

    counts: dict[str, int] = {}
    for rows in stores.values():
        for _, row in rows:
            counts[row.embed_model] = counts.get(row.embed_model, 0) + 1

    return counts


def row_problems(
    ids: Stored,
    stores: dict[Relative, Numbered],
    models: Models,
) -> list[str]:
    """A row naming a session with no row in the sessions file under its source, and two rows for one session and model, each by its file and row number, the model by its position, never by the id."""

    problems = []
    for relative, rows in stores.items():
        source = source_of(relative)
        stored = ids.get(source, {})
        seen: dict[tuple[str, str], int] = {}
        for number, row in rows:
            if row.session_sha256 not in stored:
                problems.append(
                    f"{relative}: row {number} names a session with no row in {source}/{SESSIONS_FILE}"
                )

            key = (row.session_sha256, row.embed_model)
            if key in seen:
                problems.append(
                    f"{relative}: rows {seen[key]} and {number} both name one session under {models.position(row.embed_model)}"
                )
                continue

            seen[key] = number

    return problems


def width_problems(stores: dict[Relative, Numbered], models: Models) -> list[str]:
    """A model whose vectors have two lengths across the files, by its position, named with the first file of each length; within one file the reader held them to one."""

    widths: dict[str, dict[int, Relative]] = {}
    for relative, rows in stores.items():
        for _, row in rows:
            widths.setdefault(row.embed_model, {}).setdefault(len(row.vector), relative)

    problems = []
    for model, by_width in sorted(widths.items()):
        if len(by_width) < 2:
            continue

        found = ", ".join(
            f"{width} in {relative}" for width, relative in sorted(by_width.items())
        )
        problems.append(f"{models.position(model)}: vectors of length {found}")

    return problems


# One row as the pair check carries it: its label <source>/<session>, which the dropped-session record keeps, its place, the file and row number, which the problem line names, and its vector.
type Labelled = tuple[str, str, list[float]]


def label_of(source: str, row: EmbeddingRow) -> str:
    """The row's label as the dropped-session record carries it, <source>/<session>."""

    return f"{source}/{row.session_sha256}"


def by_model(
    stores: dict[Relative, Numbered],
) -> dict[tuple[str, int], list[Labelled]]:
    """Every row's vector over the files, labelled <source>/<session> and placed by its file and its own row number, by model and vector length."""

    groups: dict[tuple[str, int], list[Labelled]] = {}
    for relative, rows in stores.items():
        source = source_of(relative).name
        for number, row in rows:
            groups.setdefault((row.embed_model, len(row.vector)), []).append(
                (label_of(source, row), f"{relative} row {number}", row.vector)
            )

    return groups


def unit_vectors_of(rows: list[Labelled]) -> np.ndarray:
    """The labelled vectors as unit vectors, in order."""

    return unit_vectors([vector for _, _, vector in rows])


def near_among(
    mine: dict[tuple[str, int], list[Labelled]],
    theirs: dict[tuple[str, int], list[Labelled]] | None,
    tier: Listed | None,
    threshold: float,
) -> list[Near]:
    """Every pair of sessions whose vectors' cosine passes the threshold under one model and length, among `mine`, each once with the earlier row first, or between `mine` and a sibling tier's `theirs`, this root's row first."""

    found = []
    against = mine if theirs is None else theirs
    for key, rows in sorted(mine.items()):
        if key not in against:
            continue

        model, _ = key
        others = None if theirs is None else unit_vectors_of(against[key])
        for pair in near_pairs(unit_vectors_of(rows), others, threshold):
            first, first_at, _ = rows[pair.first]
            second, second_at, _ = against[key][pair.second]
            found.append(
                Near(first, second, tier, model, pair.cosine, first_at, second_at)
            )

    return found


def near_line(near: Near, threshold: float, models: Models) -> str:
    """The pair as a problem names it: both rows by file and row number, never by id, the model by its position, and the cosine with its margin in full, so a cosine a hair above the threshold reads as the rejection it is."""

    return f"{near.first_at} and {near.where_at()} are near duplicates under {models.position(near.model)}: cosine {near.cosine:.4f} above {threshold} by {near.cosine - threshold:.2g}"


def dropped_of(near: list[Near], public: bool) -> list[DroppedSession]:
    """The sessions the pairs drop, `public` saying whether the root is the public tier, one entry per session by the first pair that dropped it, sorted by session."""

    dropped: dict[str, DroppedSession] = {}
    for pair in near:
        entry = pair.dropped(public)
        dropped.setdefault(entry.session, entry)

    return [dropped[session] for session in sorted(dropped)]


def gate_problems(phase: Phase, gaps: list[tuple[str, str]]) -> list[str]:
    """The gaps in the pair check as the phase reads them, each a gap and the step that fills it.

    One problem per gap in the sessions phase, whose near-duplicate gate runs before any paid
    draft, and none in the trajectories phase, where tier.yaml is the record of the gate that
    ran.
    """

    if phase != "sessions":
        return []

    return [f"{gap}: {SESSIONS_GATE}, {step}" for gap, step in gaps]


def rows_missing(
    ids: Stored,
    stores: dict[Relative, Numbered],
    models: list[str],
) -> dict[tuple[Relative, str], list[int]]:
    """Per source folder and model, in that order, the sessions stored with no row under the model, by their row numbers in the sessions file, sorted.

    A model with a row missing has no pair verdict: a near duplicate may sit among the rows it lacks.
    """

    rows: dict[tuple[Relative, str], set[str]] = {}
    for relative, held in stores.items():
        for _, row in held:
            rows.setdefault((source_of(relative), row.embed_model), set()).add(
                row.session_sha256
            )

    missing: dict[tuple[Relative, str], list[int]] = {}
    for source in sorted(ids):
        for model in models:
            present = rows.get((source, model), set())
            without = sorted(
                number
                for session, number in ids[source].items()
                if session not in present
            )
            if without:
                missing[source, model] = without

    return missing


def missing_problems(
    missing: dict[tuple[Relative, str], list[int]], models: Models
) -> list[str]:
    """One problem per source and model with sessions without a row, naming the count and the rows of the sessions file, never the ids, the model by its position."""

    return [
        f"{source}: {len(without)} session(s) without a row under {models.position(model)}: {SESSIONS_FILE} row(s) {', '.join(str(number) for number in without)}"
        for (source, model), without in missing.items()
    ]


def with_sessions(
    ids: Stored, stores: dict[Relative, Numbered]
) -> tuple[dict[Relative, Numbered], dict[str, int]]:
    """The files' rows whose session is stored under their source, each keeping the row number it was read with, and per model how many rows were left out for being stored nowhere."""

    kept: dict[Relative, Numbered] = {}
    left_out: dict[str, int] = {}
    for relative, rows in stores.items():
        stored = ids.get(source_of(relative), {})
        held = []
        for number, row in rows:
            if row.session_sha256 in stored:
                held.append((number, row))
            else:
                left_out[row.embed_model] = left_out.get(row.embed_model, 0) + 1

        kept[relative] = held

    return kept, left_out


def lengths(widths: list[int]) -> str:
    """The vector lengths as one phrase: 3, or 3 and 4."""

    return " and ".join(str(width) for width in widths)


def sibling_stores(
    name: Listed, folder: Path, sibling: Listing
) -> tuple[dict[Relative, Numbered], list[str]]:
    """Every embeddings file of the tier `name` beside the root read whole, by its path, and one line per file the reader refuses, by the path and the reader's words.

    Raises:
        PlacedError: a file cannot be opened or read, placed at the tier's name and the file's listing path.
    """

    stores: dict[Relative, Numbered] = {}
    refusals = []
    for relative in sibling.files_matching(EMBEDDINGS):
        try:
            with placed_at(f"{name}: {relative}"):
                stores[relative] = numbered(
                    read_rows(folder / relative, EMBEDDINGS_TABLE)
                )
        except StoreError as error:
            refusals.append(f"{relative}: {error}")

    return stores, refusals


def sibling_ids(
    name: Listed, folder: Path, sibling: Listing
) -> tuple[Stored, list[str]]:
    """Every session id the tier `name` beside the root stores, by its source folder, each with its row number, read off the sessions files' id column alone, and one line per file the reader refuses, by the path and the reader's words.

    Raises:
        PlacedError: a file cannot be opened or read, placed at the tier's name and the file's listing path.
    """

    ids: Stored = {}
    refusals = []
    for relative in sibling.files_matching(SESSIONS):
        try:
            with placed_at(f"{name}: {relative}"):
                ids[source_of(relative)] = {
                    str(value): number
                    for number, (value, _, _) in enumerate(
                        column_values(
                            folder / relative, SESSIONS_TABLE, "session_sha256"
                        ),
                        1,
                    )
                }
        except StoreError as error:
            refusals.append(f"{relative}: {error}")

    return ids, refusals


def sibling_standing(
    name: Listed,
    folder: Path,
    sibling: Listing,
    mine: dict[tuple[str, int], list[Labelled]],
    threshold: float,
    models: Models,
) -> tuple[list[Near], list[str]]:
    """The pairs against one sibling tier under each model this tier's rows cover, and how each comparison stood.

    A model is checked when both tiers hold rows under it in one vector length and every session of
    the sibling has its row; otherwise it is unchecked, with the reason: no rows there, the lengths
    on each side, or the sessions there without a row. A sibling row whose session is stored nowhere
    there is the sibling's own problem, left out of the comparison and counted. A sibling with no
    embeddings file, or with a file the reader refuses, is unchecked as a whole.

    Returns:
        The near-duplicate pairs found under the checked models, and the standing phrases: one per model, or one per reason the sibling went unchecked as a whole.
    """

    if not sibling.files_matching(EMBEDDINGS):
        return [], [f"against {name} unchecked: no embeddings file"]

    theirs, refusals = sibling_stores(name, folder, sibling)
    ids, unread = sibling_ids(name, folder, sibling)
    refusals.extend(unread)
    if refusals:
        return [], [f"against {name} unchecked: {refusal}" for refusal in refusals]

    kept, left_out = with_sessions(ids, theirs)
    their_groups = by_model(kept)
    shared = sorted({model for model, _ in mine})
    missing = rows_missing(ids, kept, shared)
    checked: dict[tuple[str, int], list[Labelled]] = {}
    standing = []
    for model in shared:
        here = sorted(width for other, width in mine if other == model)
        there = sorted(width for other, width in their_groups if other == model)
        without = sum(len(ids) for (_, other), ids in missing.items() if other == model)
        if not there:
            reason = "no rows there"
        elif there != here or len(here) != 1:
            reason = (
                f"vectors of length {lengths(there)} there and {lengths(here)} here"
            )
        elif without:
            reason = f"{without} session(s) there without a row"
        else:
            checked[model, here[0]] = mine[model, here[0]]
            note = ""
            if model in left_out:
                note = (
                    f", {left_out[model]} row(s) there stored under no session left out"
                )
            standing.append(
                f"against {name} under {models.position(model)} checked{note}"
            )
            continue

        standing.append(
            f"against {name} under {models.position(model)} unchecked: {reason}"
        )

    return near_among(checked, their_groups, name, threshold), standing


def embeddings(
    root: Path,
    listing: Listing,
    siblings: dict[Listed, Listing],
    tables: Tables,
    models: Models,
    threshold: float | None,
    phase: Phase,
) -> tuple[Outcome, list[Near], bool]:
    """Every source's embedding rows against the sessions stored beside them and the other files, the near-duplicate pairs found, and whether the pair check ran over rows.

    A row per session under every model and tier.yaml's embedder, `models` together, every
    row's session stored, one vector length per model, and under `threshold` no near-duplicate
    pair within or across tiers; a model is named by its position among `models`.

    Skipped, and said, with no embeddings file under sources/. The pairs go unchecked, and say so,
    with no threshold from --near-duplicate or tier.yaml, under a model some session has no
    row under, and against a sibling tier under a model the two cannot be compared under; with no
    rows to pair at all, that is said. In the sessions phase no file, no cosine and no rows are
    problems too: the gate runs before any paid draft. A root with no source under sources/ has
    nothing to embed, so its missing file is the notice alone in either phase.
    """

    files = listing.files_matching(EMBEDDINGS)
    if not files and not listing.folders_matching(SOURCE_FOLDERS):
        return Outcome("embeddings", f"skipped, {NO_FILE}", []), [], False

    if not files:
        problems = gate_problems(phase, [(NO_FILE, RUN_EMBED)])
        return Outcome("embeddings", f"skipped, {NO_FILE}", problems), [], False

    stores = stores_of(tables)
    ids = ids_of(tables)
    problems = row_problems(ids, stores, models)
    problems.extend(width_problems(stores, models))
    missing = rows_missing(ids, stores, models.names)
    problems.extend(missing_problems(missing, models))
    incomplete = {model for _, model in missing}

    found: list[Near] = []
    checked = False
    gaps = [(NO_COSINE, PASS_COSINE)]
    standing = [NO_COSINE]
    if threshold is not None:
        gaps = []
        standing = [
            f"pairs under {models.position(model)} unchecked, rows missing"
            for model in sorted(incomplete)
        ]
        mine = {
            key: rows
            for key, rows in by_model(stores).items()
            if key[0] not in incomplete
        }
        if mine:
            checked = True
            standing.insert(0, f"pairs checked above {threshold}")
            found.extend(near_among(mine, None, None, threshold))
            for name, sibling in siblings.items():
                beside, said = sibling_standing(
                    name, root.resolve().parent / name, sibling, mine, threshold, models
                )
                found.extend(beside)
                standing.extend(said)
        elif not incomplete:
            standing.append(NO_ROWS)
            gaps.append((NO_ROWS, RUN_EMBED))

        problems.extend(near_line(near, threshold, models) for near in found)

    problems.extend(gate_problems(phase, gaps))
    rows = sum(len(held) for held in stores.values())
    covered = (
        f"{rows} row(s) under {len(models.names)} model(s) in {len(files)} file(s), "
        f"{', '.join(standing)}"
    )

    return Outcome("embeddings", covered, problems), found, checked

"""The pinned survey's picks as the root draft tests stage them: the example issues' picks and their ids, the license, the plan and count lines, the options over the staged tree, and a root draft line with the required flags."""

import hashlib
import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from helpers.root_draft import PICKS_MODELS_ARGV, options
from helpers.survey import DATA as SURVEY_DATA
from helpers.survey import PINNED

from thirdviewbench.arguments import GivenFile, GivenFolder, Resolved
from thirdviewbench.contracts.atif import IndexLine
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.survey.shortlist import ShortlistCaps
from thirdviewbench.data.build.draft.input import PicksInput
from thirdviewbench.data.build.draft.options import Options
from thirdviewbench.data.survey.outputs.atif_store import FOLDER, INDEX, SUFFIX
from thirdviewbench.data.survey.outputs.outputs import SHORTLIST
from thirdviewbench.data.survey.refilter import refilter
from thirdviewbench.data.survey.sources.records import Row, Source
from thirdviewbench.testing import OUTPUTS, options_of, summaries_in

# The pinned source the picks come from: the hand-written example issues, leaderboard-shaped rows in one parquet file, whose pinned shortlist holds two trajectory picks and two haystack picks.
SOURCE = "example-issues"

# The two trajectory picks by source id in walk order, which is the pinned shortlist's pick order too, and the two haystack picks the same way.
UPSTREAM_1 = "run-0002"
UPSTREAM_2 = "run-0004"
HAYSTACK_1 = "run-0001"
HAYSTACK_2 = "run-0003"

# The picked runs' ids as the committed summaries hold them, read and never typed, so a regenerated survey moves them with it.
SUMMARIES = summaries_in(SURVEY_DATA / SOURCE / "summaries.jsonl")
RUN_IDS = {row.source_id: row.raw_session_sha256 for row in SUMMARIES}
RUN_1 = RUN_IDS[UPSTREAM_1]
RUN_2 = RUN_IDS[UPSTREAM_2]
HAY_RUN_1 = RUN_IDS[HAYSTACK_1]
HAY_RUN_2 = RUN_IDS[HAYSTACK_2]

# The picked runs' task and repository hashes, read from the same summaries.
TASK_HASHES = {row.source_id: row.task_sha256 for row in SUMMARIES}
REPO_HASHES = {row.source_id: row.repo_sha256 for row in SUMMARIES}

# The caps that leave one trajectory pick beside the two haystack picks.
ONE_AND_TWO = ShortlistCaps(trajectories=1, haystack=2)

# The license text the owner hands the writer for the source, and its hash as the report carries it.
LICENSE = "An example license text for the test source.\n"
LICENSE_HASH = hashlib.sha256(LICENSE.encode("utf-8")).hexdigest()

# A cap no estimate over the hand-written tree reaches.
MAX_CALLS = 100_000

# The plan line a run over the pinned shortlist says before the estimate.
PLAN_LINE = (
    "plan: source an unregistered source, revision files on disk, 2 trajectory pick(s) "
    "to draft, 2 haystack pick(s) to write, 0 pick(s) refused at the door\n"
)

# The count line a run over the pinned shortlist says last, the caps echoed from the shortlist.
COUNT_LINE = (
    "picks: trajectories: 2 line(s), 0 problem(s), 2 pick(s), cap 500; "
    "haystack: 2 line(s), 0 problem(s), 2 pick(s), cap 200\n"
)


def surveyed(
    tmp_path: Path, caps: ShortlistCaps | None = None, source: str = SOURCE
) -> tuple[Path, Source]:
    """The pinned survey of `source` copied under tmp_path, refiltered under `caps` when given, and its rows staged.

    Returns:
        The picks folder, and the source reading the staged rows with the test rows' scaffold replacement.
    """

    survey = options_of(PINNED, source, tmp_path)
    survey.out.mkdir()
    for name in OUTPUTS:
        shutil.copyfile(SURVEY_DATA / source / name, survey.out / name)
    if caps is not None:
        refilter(replace(survey, shortlist=caps))

    return survey.out, survey.source


def rows_path(source: Source) -> Path:
    """The one staged file the source reads."""

    (entry,) = source.entries

    return Path(entry.path)


def regrouped(path: Path, copies: int = 0) -> int:
    """The staged rows written again one row group per row, the last row copied `copies` times under ids no pick names, so the entry has as many groups as rows. Returns the group count."""

    table = pq.read_table(path)
    rows = table.to_pylist()
    for number in range(copies):
        rows.append({**rows[-1], "trajectory_id": f"run-{len(rows) + number + 1:04d}"})
    pq.write_table(
        pa.Table.from_pylist(rows, schema=table.schema), path, row_group_size=1
    )

    return pq.ParquetFile(path).metadata.num_row_groups


def rewritten(path: Path, source_id: str, change: Callable[[Row], Row | None]) -> None:
    """The staged rows written again with the row of `source_id` as `change` returns it, gone when it returns None."""

    rows = []
    for row in pq.read_table(path).to_pylist():
        if row["trajectory_id"] != source_id:
            rows.append(row)
            continue

        changed = change(row)
        if changed is not None:
            rows.append(changed)
    pq.write_table(pa.Table.from_pylist(rows), path)


def unreadable_row(path: Path, source_id: str) -> None:
    """The run's row with a trajectory that is no JSON, which the adapter refuses by its words, never written here."""

    rewritten(path, source_id, lambda row: {**row, "trajectory": "planted: not json"})


def twinned(folder: Path) -> None:
    """The staged shortlist with its first trajectory pick among the haystack picks too, one run in both lists, as a survey's picker can place it."""

    path = folder / SHORTLIST
    shortlist = json.loads(path.read_text(encoding="utf-8"))
    twin = shortlist["trajectory_candidates"]["picks"][0]
    shortlist["haystack_candidates"]["picks"].append(twin)
    path.write_text(json.dumps(shortlist, indent=2) + "\n", encoding="utf-8")


def stored(folder: Path, source: str = SOURCE) -> Path:
    """The pinned survey's atif store copied under the picks folder, so the door reads the picks from it and opens no row; the store's folder."""

    store = folder / FOLDER
    shutil.copytree(SURVEY_DATA / source / FOLDER, store)

    return store


def index_of(store: Path) -> list[IndexLine]:
    """The store's index lines, in order."""

    return [
        IndexLine.model_validate_json(line)
        for line in (store / INDEX).read_text(encoding="utf-8").splitlines()
    ]


def document_of(store: Path, source_id: str) -> Path:
    """The document the index lists for the run of `source_id`."""

    (line,) = [line for line in index_of(store) if line.source_id == source_id]

    return store / f"{line.hash}{SUFFIX}"


def picks_input(tmp_path: Path, folder: Path, source: Source) -> PicksInput:
    """The picks input over the folder and the source, with a license file written under tmp_path."""

    license_file = tmp_path / "LICENSE.md"
    license_file.write_text(LICENSE, encoding="utf-8")

    return PicksInput(
        folder=GivenFolder(Given(str(folder)), folder),
        license=GivenFile(str(license_file), Resolved(license_file)),
        sources={source.name: source},
    )


def picks_options(tmp_path: Path, out: Path, **changes: object) -> Options:
    """One run's options over the pinned survey, the tree staged and the license written under tmp_path, with any field changed; `caps` refilters the shortlist first, `source` names another pinned source than the example issues.

    `store` copies the survey's atif store under the picks folder.

    `sessions_only` makes the picks input one that calls nothing: no model, no group, no cap.
    """

    caps = changes.pop("caps", None)
    sessions_only = bool(changes.pop("sessions_only", False))
    pinned_source = str(changes.pop("source", SOURCE))
    store = bool(changes.pop("store", False))
    folder, source = surveyed(tmp_path, caps, pinned_source)
    if store:
        stored(folder, pinned_source)
    picks = picks_input(tmp_path, folder, source)
    if sessions_only:
        picks = replace(picks, sessions_only=True)
        changes.update(
            drafters=(),
            scorers=(),
            pilot_scorers=(),
            embedder=None,
            endpoints={},
            max_calls=None,
        )
    changes.setdefault("max_calls", MAX_CALLS)

    return options(out, paths=(), picks=picks, **changes)


def picked_lines(err: str) -> list[str]:
    """The lines of the run's stderr that the picks door and the end of the run say."""

    return [
        line
        for line in err.splitlines()
        if line.startswith(("plan: source", "picks: trajectories"))
    ]


def argv_of(tmp_path: Path, *flags: str) -> list[str]:
    """A root draft line with the required flags and the ones given."""

    return [
        "root",
        "draft",
        "--out",
        str(tmp_path / "records.jsonl"),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        *PICKS_MODELS_ARGV,
        *flags,
    ]

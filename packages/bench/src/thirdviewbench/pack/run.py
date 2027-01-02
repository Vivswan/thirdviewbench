"""The pack's run action: `thirdviewbench pack run --run DIR --out DIR`, the archive of one run written from its work folder under its tier's folder, and the action's parser.

Under --out, the runs root, the archive sits at <tier>/<run_id>: the tier folder named by the
run's tier kind as data/ names it, the run's folder by the work folder's name as typed, which is
the run's id. The archive's folder holds the archive's files alone: run.yaml, score.yaml when the
run is scored, generations.parquet and votes.parquet. A folder already holding the archive is
written again; one holding any other entry, a score.yaml of a run since unscored among them, or an
entry under an archive name that is no regular file, is refused before anything is written, since
the archive is those files and nothing else, and so is a tier or run folder on the way that is a
symlink or no folder. Both YAML files are the tier writer's emission of a parsed record, one
writer for every YAML file the package writes: no byte of the work folder's score.yaml reaches the
archive except through the parsed score record. Every record's own strings, the generations' and
the votes' among them, are read before serialization for a credential, a private host, a URL outside the URL form, a file URL
or a path, which refuse the whole pack by the record's source, the field and the kind, never the
value. A score whose tier is not the run's is refused too.
"""

import argparse
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from pydantic import BaseModel

from thirdviewbench.arguments import (
    Commands,
    GivenFolder,
    given_existing_folder,
    given_output_folder,
    placed_at,
)
from thirdviewbench.contracts.pack import (
    ARCHIVE,
    RUN_FILE,
    RUN_ID,
    SCORE_FILE,
    ArchivedPlan,
    ArchiveFile,
    Column,
    RunFile,
    archive_folder,
    columns_of,
    row_of,
)
from thirdviewbench.contracts.refusal import Given, refuse
from thirdviewbench.contracts.root import TIER_NAMES, TierName
from thirdviewbench.contracts.score import ScoreFile
from thirdviewbench.data.build.folder.documents import UnwritableError, yaml_bytes
from thirdviewbench.pack.leaks import leak_in_document
from thirdviewbench.pack.tables import table_bytes
from thirdviewbench.pack.work import (
    PackError,
    WorkRun,
    entry_kind,
    read_work,
    table_places,
    table_records,
)
from thirdviewbench.readers.refused import os_words
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import is_folder_at, is_link_at, is_there
from thirdviewbench.run.replay.store import land_bytes

# How an entry under --out that is none of the archive's files is refused, by its position in the folder's listing.
FOREIGN = "not one of the archive's files"

# How a score.yaml under --out is refused when the run is unscored: the archive of an unscored run holds none, and the pack deletes nothing.
STALE_SCORE = "present, and the run is unscored"

# How the tier is refused: its folder named none of the three kinds.
KIND_UNKNOWN = "kind unknown"

# How --run is refused when its name, the run's id, is outside the id's form.
NO_RUN_ID = "the folder's name is no run id"

# How a tier or run folder on the way to the archive is refused: a symlink, whatever it points at, or there and no folder.
A_SYMLINK = "a symlink"
NOT_A_FOLDER = "not a folder"

# How a YAML file is refused when the tier writer reads back other than it wrote.
NOT_READ_BACK = "not read back as written"

# How score.yaml is refused when its tier is not the run's.
OTHER_TIER = "differs from the run's"

# How a declared record file the pack cannot fill fails, loudly: a record it writes no file of.
NO_RECORD = "the pack writes no record file of that record"


class Table(NamedTuple):
    """One table over the work folder: its record, the records, their rows, and the derived columns."""

    model: type[BaseModel]
    records: list[BaseModel]
    rows: list[dict[str, object]]
    columns: list[Column]


def run_id_of(run: GivenFolder) -> str:
    """The run's id: the work folder's name as typed, work/runs/<run_id>, under the id's form.

    Raises:
        PackError: a name outside the form, the empty name of . or / among them, by the flag and the kind.
    """

    name = Path(run.given).name
    if RUN_ID.fullmatch(name) is None:
        raise PackError(f"--run: {NO_RUN_ID}")

    return name


def tier_kind(given: Given) -> TierName:
    """The tier's kind from the tier folder's own name as the plan carries it: public, private or personal.

    Raises:
        PackError: a folder named none of the three, by the field and the kind.
    """

    name = Path(given).name
    for kind in TIER_NAMES:
        if name == kind:
            return kind

    raise PackError(f"{RUN_FILE}: tier: {KIND_UNKNOWN}")


def run_file_of(work: WorkRun) -> RunFile:
    """run.yaml's record over the work folder's three: the tier's kind in place of its path, the plan without the tier, the trajectories and the models.

    Raises:
        PackError: the tier's kind unknown, or a score whose tier is not the run's.
    """

    kind = tier_kind(work.plan.tier)
    if work.score is not None and work.score.tier != kind:
        raise PackError(f"{SCORE_FILE}: tier: {OTHER_TIER}")

    plan = validated(work.plan.model_dump(exclude={"tier"}), ArchivedPlan)

    return RunFile(
        tier=kind, plan=plan, trajectories=work.trajectories, models=work.counts.models
    )


def leaking_record(name: str, record: BaseModel, model: type[BaseModel]) -> str | None:
    """Why the record file `name` cannot be packed, None when it can: the first field of the record that carries a leak, by the contract's names and the kind."""

    found = leak_in_document(record.model_dump(mode="json"), model)
    if found is None:
        return None

    where, kind = found

    return f"{name}: {where}: carries {kind}"


def leaking_records(
    places: list[str], records: list[BaseModel], model: type[BaseModel]
) -> str | None:
    """Why a table's records cannot be packed, None when they can: the first record with a leak, by the place it was read from, the field and the kind."""

    for place, record in zip(places, records, strict=True):
        found = leaking_record(place, record, model)
        if found is not None:
            return found

    return None


def yaml_file(name: str, record: BaseModel) -> bytes:
    """A record as the archive's YAML file holds it: the tier writer's emission, read back by it before it is trusted.

    Raises:
        PackError: the writer reads back other than it wrote, by the file and the kind.
    """

    try:
        return yaml_bytes(record)
    except UnwritableError as error:
        refuse(PackError(f"{name}: {NOT_READ_BACK}: {error}"))


def record_of(file: ArchiveFile, record: RunFile, work: WorkRun) -> BaseModel | None:
    """The record a declared record file holds over the work folder: run.yaml's, or the score's, None while the run is unscored.

    Raises:
        TypeError: a declaration of a record the pack writes no file of.
    """

    if file.model is RunFile:
        return record

    if file.model is ScoreFile:
        return work.score

    raise TypeError(NO_RECORD)


def packed_table(work: WorkRun, model: type[BaseModel]) -> Table:
    """The table of `model` over the work folder: its records and their rows under the derived columns."""

    columns = columns_of(model)
    records = table_records(work, model)
    rows = [row_of(record, columns) for record in records]

    return Table(model, records, rows, columns)


def refused_folder(out: Path, under: PurePosixPath) -> str | None:
    """Why the archive's folder cannot be written under --out, None when it can: the first of the tier's folder and the run's that is a symlink, read first whatever it points at, or there and no folder, by its path under --out and the kind.

    Raises:
        OSError: a folder on the way cannot be read, placed at the flag.
    """

    with placed_at("--out"):
        for depth in range(1, len(under.parts) + 1):
            relative = PurePosixPath(*under.parts[:depth])
            path = out / relative
            if is_link_at(path):
                return f"{relative}: {A_SYMLINK}"

            if is_there(path) and not is_folder_at(path):
                return f"{relative}: {NOT_A_FOLDER}"

    return None


def refused_entry(folder: Path, scored: bool, names: set[str]) -> str | None:
    """Why the archive's folder cannot take the archive, None when it can: the first entry, by its position in name order, that is no regular file, by its kind, or none of the archive's `names`, or a score.yaml while the run is unscored.

    Raises:
        OSError: the folder cannot be listed or an entry read, placed at the flag.
    """

    with placed_at("--out"):
        if not is_folder_at(folder):
            return None

        entries = [
            (entry.name, entry_kind(entry)) for entry in sorted(folder.iterdir())
        ]

    for position, (name, kind) in enumerate(entries, 1):
        if kind is not None:
            return f"entry {position}: {kind}"

        if name not in names:
            return f"entry {position}: {FOREIGN}"

        if name == SCORE_FILE and not scored:
            return f"{SCORE_FILE}: {STALE_SCORE}"

    return None


def packed(
    run: GivenFolder, out: GivenFolder, files: tuple[ArchiveFile, ...] = ARCHIVE
) -> list[str]:
    """The archive written at <tier>/<run_id> under --out, one file per declaration in `files`: the files written, in order, each spelled under --out as typed.

    Every record is read for leaks before the first write.

    Raises:
        PackError: --run's name is no run id, the work folder refuses, the tier is unknown, the score's tier is not the run's, a record leaks, or --out holds what the archive cannot take; by place and kind, nothing written.
        OSError: a file cannot be read or written, placed at its name.
    """

    run_id = run_id_of(run)
    work = read_work(run.path)
    record = run_file_of(work)
    records = {
        file.name: record_of(file, record, work)
        for file in files
        if file.kind == "record"
    }
    tables = {
        file.name: packed_table(work, file.model)
        for file in files
        if file.kind == "table"
    }

    refused = None
    for file in files:
        if file.kind == "record":
            held = records[file.name]
            if held is not None:
                refused = refused or leaking_record(file.name, held, file.model)
            continue

        table = tables[file.name]
        places = table_places(work, table.model)
        refused = refused or leaking_records(places, table.records, table.model)
    if refused is not None:
        raise PackError(refused)

    under = archive_folder(record.tier, run_id)
    refused = refused_folder(out.path, under)
    if refused is not None:
        raise PackError(f"--out: {refused}")

    names = {file.name for file in files}
    folder = out.path / under
    refused = refused_entry(folder, work.score is not None, names)
    if refused is not None:
        raise PackError(f"--out: {under}: {refused}")

    written = []
    for file in files:
        if file.kind == "record":
            held = records[file.name]
            if held is None:
                continue

            data = yaml_file(file.name, held)
        else:
            table = tables[file.name]
            data = table_bytes(table.rows, table.columns)

        with placed_at(file.name):
            land_bytes(folder / file.name, data)
        written.append(file.name)

    return [out.as_given(str(under / name)) for name in written]


def run_pack(args: argparse.Namespace) -> None:
    """Write the archive of args.work under args.out and print each file written, spelled under --out as typed.

    A refusal of the work folder or of --out is one line, `pack run: <place>: <kind>`, exit 1, with
    nothing written; an OS error is one line of its own, the file's name and the errno's words, exit
    1, with whatever was written before it left in place.
    """

    try:
        written = packed(args.work, args.out)
    except OSError as failure:
        raise SystemExit(f"pack run: {os_words(failure)}") from failure
    except PackError as refused:
        raise SystemExit(f"pack run: {refused}") from refused

    for line in written:
        print(line)


def add_pack_run(actions: Commands) -> None:
    """The run action of the pack branch: `thirdviewbench pack run --run DIR --out DIR`."""

    parser = actions.add_parser(
        "run",
        help="the archive of one run from its work folder: run.yaml, score.yaml when the run is scored, generations.parquet and votes.parquet at <tier>/<run_id> under --out and nothing else; the contexts and renders stay behind, never read",
    )
    parser.description = (
        "run.yaml holds the tier's kind, plan.json without the tier's path, trajectories.json and the models of "
        "counts.json as they are; score.yaml is the score command's record read under its contract and written "
        "again by the same writer, absent when the run is unscored; generations.parquet holds one row per "
        "generation, rule and baseline alike, and votes.parquet one per raw judge vote of every votes.jsonl under "
        "votes/, both modalities, their columns derived from the two records' fields. The archive sits at "
        "<tier>/<run_id> under --out, the tier folder named by the run's tier kind as data/ names it, the run's by "
        "--run's name. The work folder is refused by file and kind when a file is missing, outside its contract, or "
        "disagrees with plan.json, and so is a score whose tier is not the run's; a field of any record carrying "
        "a credential, a private host, a "
        "URL outside the URL form, a file URL or a path refuses the pack by the record's source, the field and the "
        "kind; and --out is refused by the folder on the way or the entry when the archive's folder holds anything "
        "but the archive's files; each before anything is written."
    )
    parser.add_argument(
        "--run",
        dest="work",
        type=given_existing_folder,
        required=True,
        metavar="DIR",
        help="the run's work folder, work/runs/<run_id>, its name as typed the run's id: plan.json, trajectories.json, counts.json and generations/ as the runner wrote them, the graders' votes.jsonl under votes/, and score.yaml once scored",
    )
    parser.add_argument(
        "--out",
        type=given_output_folder,
        required=True,
        metavar="DIR",
        help="the runs root, runs/: the archive goes to <tier>/<run_id> under it, made when missing, written again over the archive, refused over anything else; outside the repository, or inside it where git ignores; named in every line as typed",
    )
    parser.set_defaults(run=run_pack)

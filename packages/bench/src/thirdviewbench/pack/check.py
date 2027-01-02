"""The pack's check action: `thirdviewbench pack check --run DIR --out DIR`, the archive read back from <tier>/<run_id> under the runs root and compared with the work folder's records field by field, and the action's parser.

The archive is looked for where the pack lays it: the tier folder from run.yaml's tier kind, the
run's folder from --run's name, never from a path. Green when the archive holds what the work folder holds, one file per declaration of the contract,
every file byte for byte the writer's fresh emission from the work folder's records: a record file
through the strict loader under its contract, field by field, and then its bytes; a table by its
bytes, and when they differ through its derived columns back to records under their contract for
the reader's benefit; every entry a regular file by the writer's own rule, a symlink read first,
and no other entry. Red otherwise, one line per problem by place and kind: a file missing, present
when the work folder has none, a symlink or a folder under its name, other bytes than the writer
emits, a recompressed table or a hand-edited score among them, unreadable, outside its contract,
or differing, the first difference named by the contract's field names down to the record that
holds it, never by a value. A file the system will not open ends the check at its name with the
errno's words; a file the reader takes and cannot parse is a problem line, and so is a JSON cell
the bounded loader refuses, by the loader's kind.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from pydantic import BaseModel

from thirdviewbench.arguments import (
    Commands,
    GivenFolder,
    given_existing_folder,
    given_output_folder,
    placed_at,
)
from thirdviewbench.contracts.location import annotated, peeled
from thirdviewbench.contracts.pack import (
    ARCHIVE,
    ArchiveFile,
    RunFile,
    archive_folder,
    columns_of,
    document_of,
    row_of,
)
from thirdviewbench.contracts.refusal import RefusalError, stored_detail
from thirdviewbench.pack.run import (
    FOREIGN,
    STALE_SCORE,
    record_of,
    refused_folder,
    run_file_of,
    run_id_of,
    yaml_file,
)
from thirdviewbench.pack.tables import schema_of, table_bytes
from thirdviewbench.pack.work import (
    MISSING,
    PackError,
    WorkRun,
    entry_kind,
    read_work,
    table_records,
)
from thirdviewbench.readers.json_text import JSONTextError
from thirdviewbench.readers.refused import os_words
from thirdviewbench.readers.strict_yaml import loaded_yaml, refusal, validated
from thirdviewbench.readers.unread import is_folder_at, is_there

# The kinds a line of the check says beside a place.
DIFFERS = "differs"
NOT_EMITTED = "not as the writer emits it"
UNREADABLE = "unreadable as a Parquet file"
JSON_CELL = "json_invalid"

# What the check prints when the archive holds what the work folder holds.
OK = "pack check: the archive holds what the work folder holds"


def difference(
    model: type[BaseModel], packed: BaseModel, work: BaseModel
) -> str | None:
    """Where two records of one contract first differ, None when they are equal: the field's name, and through a field holding one record its field under it with a dot, the contract's own words and nothing of either record."""

    for name, field in model.model_fields.items():
        one = getattr(packed, name)
        other = getattr(work, name)
        if one == other:
            continue

        inner, _ = peeled(annotated(field))
        if (
            isinstance(inner, type)
            and issubclass(inner, BaseModel)
            and isinstance(one, inner)
            and isinstance(other, inner)
        ):
            found = difference(inner, one, other)
            return name if found is None else f"{name}.{found}"

        return name

    return None


def entries_of(out: Path) -> dict[str, str | None]:
    """Every entry under --out by name, in name order, with why it is no regular file, a symlink read first, None when it is one: the writer's own rule, so the check accepts nothing the writer would refuse.

    Raises:
        OSError: the folder cannot be listed or an entry read, placed at the flag.
    """

    with placed_at("--out"):
        return {entry.name: entry_kind(entry) for entry in sorted(out.iterdir())}


def record_problems(
    out: Path, file: ArchiveFile, expected: BaseModel | None
) -> list[str]:
    """How the record file under --out stands to the work folder's record, at most one line: present while the work folder has none, missing, refused by the loader or the contract, differing at a field, or other bytes than the writer's emission."""

    path = out / file.name
    with placed_at(file.name):
        present = is_there(path)
        if expected is None:
            return [f"{file.name}: {STALE_SCORE}"] if present else []

        if not present:
            return [f"{file.name}: {MISSING}"]

        data = path.read_bytes()

    try:
        packed = validated(loaded_yaml(data), file.model)
    except (RefusalError, yaml.YAMLError) as error:
        return [f"{file.name}: {refusal(error)}"]

    found = difference(file.model, packed, expected)
    if found is not None:
        return [f"{file.name}: {found}: {DIFFERS}"]

    if data != yaml_file(file.name, expected):
        return [f"{file.name}: {NOT_EMITTED}"]

    return []


def read_table(path: Path) -> pa.Table | None:
    """The Parquet table at `path`, None when the reader takes the file and cannot parse it.

    Raises:
        OSError: the system will not open the file, with its errno; the reader's own OSError without one is a malformed file.
    """

    try:
        return pq.read_table(path)
    except OSError as error:
        if error.errno:
            raise

        return None
    except pa.ArrowException, ValueError:
        return None


def table_problems(
    out: Path, file: ArchiveFile, records: Sequence[BaseModel]
) -> list[str]:
    """How the table under --out differs from the work folder's records, one line each: missing, or other bytes than the writer emits over the records, and then the reader's findings.

    The reader's findings, for the reader's benefit: unreadable, another schema, another row count,
    or per row a JSON cell the bounded loader refuses by its kind, a record the contract refuses or
    one differing at a field. The writer is deterministic, so a table that is the records' is
    byte-equal to its fresh emission; one that is not, a recompressed file or a cell rewritten to
    the same value, differs by the file.
    """

    path = out / file.name
    columns = columns_of(file.model)
    with placed_at(file.name):
        if not is_there(path):
            return [f"{file.name}: {MISSING}"]

        data = path.read_bytes()
    if data == table_bytes([row_of(record, columns) for record in records], columns):
        return []

    problems = [f"{file.name}: {NOT_EMITTED}"]
    with placed_at(file.name):
        table = read_table(path)
    if table is None:
        return [*problems, f"{file.name}: {UNREADABLE}"]

    if not table.schema.equals(schema_of(columns), check_metadata=False):
        return [*problems, f"{file.name}: schema: {DIFFERS}"]

    rows = table.to_pylist()
    if len(rows) != len(records):
        return [
            *problems,
            f"{file.name}: {len(rows)} row(s), the work folder holds {len(records)}",
        ]

    for position, (row, record) in enumerate(zip(rows, records, strict=True), 1):
        try:
            packed = validated(document_of(row, columns), file.model)
        except RefusalError as error:
            problems.append(f"{file.name}: row {position}: {stored_detail(error)}")
            continue
        except JSONTextError as error:
            problems.append(f"{file.name}: row {position}: {error.kind}")
            continue
        except ValueError:
            problems.append(f"{file.name}: row {position}: {JSON_CELL}")
            continue

        found = difference(file.model, packed, record)
        if found is not None:
            problems.append(f"{file.name}: row {position}: {found}: {DIFFERS}")

    return problems


def file_problems(
    out: Path, file: ArchiveFile, record: RunFile, work: WorkRun
) -> list[str]:
    """The problems of one declared file under --out against the work folder, by the file's kind."""

    if file.kind == "record":
        return record_problems(out, file, record_of(file, record, work))

    return table_problems(out, file, table_records(work, file.model))


def checked(
    run: GivenFolder, out: Path, files: tuple[ArchiveFile, ...] = ARCHIVE
) -> list[str]:
    """Every way the archive at <tier>/<run_id> under --out differs from the work folder, one line each by place and kind; none when it holds what the work folder holds.

    The foreign entries come first, then each declared file in the declaration's order, an entry
    under its name that is no regular file named by its kind in place of any read.

    Raises:
        PackError: --run's name is no run id, the work folder refuses, the tier's kind is unknown, --out or the archive's folder under it is missing, or a folder on the way is a symlink or no folder, by place and kind.
        OSError: a file cannot be read, placed at its name.
    """

    run_id = run_id_of(run)
    work = read_work(run.path)
    record = run_file_of(work)
    with placed_at("--out"):
        is_dir = is_folder_at(out)
    if not is_dir:
        raise PackError(f"--out: {MISSING}")

    under = archive_folder(record.tier, run_id)
    refused = refused_folder(out, under)
    if refused is not None:
        raise PackError(f"--out: {refused}")

    archive = out / under
    with placed_at("--out"):
        is_dir = is_folder_at(archive)
    if not is_dir:
        raise PackError(f"--out: {under}: {MISSING}")

    entries = entries_of(archive)
    names = {file.name for file in files}
    problems = [
        f"--out: {under}: entry {position}: {FOREIGN}"
        for position, name in enumerate(entries, 1)
        if name not in names
    ]
    for file in files:
        kind = entries.get(file.name)
        if kind is not None:
            problems.append(f"{file.name}: {kind}")
            continue

        problems.extend(file_problems(archive, file, record, work))

    return problems


def run_check(args: argparse.Namespace) -> None:
    """Compare the archive under args.out with the work folder args.work: one line on stdout when they agree; else one line per problem on stderr with the count last, exit 1.

    A refusal of the work folder, or an --out or an archive folder under it that is no folder, is
    one line, `pack check: <place>: <kind>`, exit 1; an OS error is one line of its own, the file's
    name and the errno's words, exit 1.
    """

    try:
        problems = checked(args.work, args.out.path)
    except OSError as failure:
        raise SystemExit(f"pack check: {os_words(failure)}") from failure
    except PackError as refused:
        raise SystemExit(f"pack check: {refused}") from refused

    if not problems:
        print(OK)
        return

    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"{len(problems)} problem(s) under --out", file=sys.stderr)
    raise SystemExit(1)


def add_pack_check(actions: Commands) -> None:
    """The check action of the pack branch: `thirdviewbench pack check --run DIR --out DIR`."""

    parser = actions.add_parser(
        "check",
        help="the archive under --out compared with the writer's own emission over the work folder's records, byte for byte and field by field: one line when they agree, else one line per difference by file, place and kind",
    )
    parser.description = (
        "run.yaml and score.yaml are read through the strict loader under their contracts and compared with the "
        "tier's kind, plan.json without the tier's path, trajectories.json, counts.json and the work folder's score, "
        "field by field and then byte for byte against the writer's own emission; generations.parquet and "
        "votes.parquet are compared byte for byte against the writer's own emission over the work folder's records, "
        "then read back through their derived columns into records under the Generation and Vote contracts and "
        "compared row by row in the archive's order; score.yaml must be absent "
        "while the run is unscored; any other entry in the archive's folder, or a symlink or folder under an archive "
        "name, is a problem. The archive is read at <tier>/<run_id> under --out, the tier from run.yaml's tier kind "
        "and the run's folder from --run's name. A difference is named by the file, the row where there is one, the "
        "field, and the kind, never by a value; a file the system will not open ends the check at its name with the "
        "errno's words."
    )
    parser.add_argument(
        "--run",
        dest="work",
        type=given_existing_folder,
        required=True,
        metavar="DIR",
        help="the run's work folder, work/runs/<run_id>, as pack run read it, its name the run's id",
    )
    parser.add_argument(
        "--out",
        type=given_output_folder,
        required=True,
        metavar="DIR",
        help="the runs root pack run wrote under, runs/: the archive is read at <tier>/<run_id> under it, never written; the same rule as pack run's --out",
    )
    parser.set_defaults(run=run_check)

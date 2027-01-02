"""The run's store under --out: the plan, the trajectories, the cells by position, the contexts and the generations by hash, and the counts.

A generation's key is the hash over what makes two calls the same call: the context, the model on
its group, the sampling, the mode, the reasoning effort, the code and the nudge file; a stored
generation under another model, effort, code or nudge file is never reused, since its key differs.
"""

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import assert_never

from pydantic import BaseModel

from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.refusal import RefusalError, refuse, stored_detail
from thirdviewbench.contracts.root import Reasoning
from thirdviewbench.contracts.run import (
    Context,
    Generation,
    Harness,
    HarnessCell,
    PlainCell,
    Sampling,
)
from thirdviewbench.readers.json_line import JsonLineError, loaded_json
from thirdviewbench.readers.json_text import dumps
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import is_file_at
from thirdviewbench.run.replay.util import RunError
from thirdviewbench.workers import GroupedModel

# The files and folders under --out.
PLAN_FILE = "plan.json"
TRAJECTORIES_FILE = "trajectories.json"
CELLS_FILE = "cells.jsonl"
CONTEXTS_FOLDER = "contexts"
GENERATIONS_FOLDER = "generations"
COUNTS_FILE = "counts.json"

# The mode a context the bench assembled itself generates under, part of every key; a harness cell's mode is its harness.
MODE: Harness = "replay"

# A file's name while it is written, moved into place whole once it is.
PART = ".part"


def mode_of(context: Context) -> Harness:
    """The mode a generation over the context is made under: replay for the bench's own messages, the harness for a request verbatim derived; a cell of any other kind is unreachable by the contract and refused here."""

    cell = context.cell
    match cell:
        case PlainCell():
            return MODE
        case HarnessCell():
            return cell.mode
        case _:
            assert_never(cell)


def canonical(document: object) -> bytes:
    """A document as one byte form: JSON with the keys sorted, no space, non-ASCII as itself, in UTF-8."""

    text = dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    return text.encode("utf-8")


def generation_key(
    context: str,
    model: GroupedModel,
    sampling: Sampling,
    code: RunCode,
    reasoning: Reasoning,
    nudge: str,
    *,
    mode: Harness,
) -> str:
    """sha256 over the key fields' canonical JSON: the context's hash, the group's name, the model's id, the sampling, the mode the generation is made under, the reasoning effort, the code and the nudge file's sha256."""

    fields = {
        "code": code.model_dump(),
        "context": context,
        "endpoint": model.endpoint,
        "mode": mode,
        "model": model.id,
        "nudge": nudge,
        "reasoning": reasoning,
        "sampling": sampling.model_dump(),
    }

    return hashlib.sha256(canonical(fields)).hexdigest()


def generation_path(out: Path, key: str) -> Path:
    """Where a generation sits under --out."""

    return out / GENERATIONS_FOLDER / f"{key}.json"


def stored_generation(out: Path, key: str) -> Generation | None:
    """The generation stored under `key`, None when none is.

    Raises:
        RunError: a stored file outside the contract or under another key, said by the key and the kind.
        OSError: the file cannot be read.
    """

    path = generation_path(out, key)
    if not is_file_at(path):
        return None

    try:
        generation = validated(loaded_json(path.read_bytes()), Generation)
    except JsonLineError as error:
        refuse(RunError(f"{GENERATIONS_FOLDER}/{key}: {error}"))
    except RefusalError as error:
        refuse(RunError(f"{GENERATIONS_FOLDER}/{key}: {stored_detail(error)}"))

    if generation.key != key:
        raise RunError(f"{GENERATIONS_FOLDER}/{key}: names another key")

    return generation


def land_bytes(path: Path, data: bytes) -> None:
    """The bytes written whole: into a part file beside the path, moved into place once written, the part removed on any failure.

    Raises:
        OSError: the folder cannot be made or the file cannot be written.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + PART)
    try:
        part.write_bytes(data)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def store_record(path: Path, record: BaseModel) -> None:
    """A record written as JSON, indented, one newline at the end."""

    land_bytes(path, (record.model_dump_json(indent=2) + "\n").encode("utf-8"))


def store_lines(path: Path, records: Iterable[BaseModel]) -> None:
    """Records written as JSON Lines, one per line."""

    lines = "".join(record.model_dump_json() + "\n" for record in records)
    land_bytes(path, lines.encode("utf-8"))

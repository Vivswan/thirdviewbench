"""The run's work folder as the pack reads it: work/runs/<run_id>/, the runner's records by their names, the generations by key, the graders' votes under votes/, and score.yaml's record when the run is scored.

A refusal names the place and the kind: a file by its name, a generation by its key, a votes file
by its position among those found and a line by its number, a field by the renderer's words;
never a value, a path from a record or the folder as resolved.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import yaml
from pydantic import BaseModel

from thirdviewbench.arguments import placed_at
from thirdviewbench.contracts.pack import SCORE_FILE
from thirdviewbench.contracts.refusal import RefusalError, refuse, stored_detail
from thirdviewbench.contracts.run import Generation, RunCounts, RunPlan, Trajectories
from thirdviewbench.contracts.score import ScoreFile
from thirdviewbench.contracts.sessions import SHA256
from thirdviewbench.contracts.votes import Vote
from thirdviewbench.profile.graders.run import VOTES_FILE
from thirdviewbench.readers.json_line import JsonLineError, every_line_of, loaded_json
from thirdviewbench.readers.strict_yaml import loaded_yaml, refusal, validated
from thirdviewbench.readers.unread import is_file_at, is_folder_at, is_link_at, is_there
from thirdviewbench.run.replay.store import (
    COUNTS_FILE,
    GENERATIONS_FOLDER,
    PLAN_FILE,
    TRAJECTORIES_FILE,
    canonical,
    stored_generation,
)
from thirdviewbench.run.replay.util import RunError

# The graders' folders sit under this folder of the run, each with its votes.jsonl; the answers.jsonl beside it is the resume store and stays.
VOTES_FOLDER = "votes"

# A generation's file name under generations/: its key, a sha256, and the .json suffix; matched whole, since the pattern's `$` alone would take a key with a line feed after it, which the key's line would then echo.
KEY = re.compile(SHA256)

# How a file the pack needs and the folder lacks is refused.
MISSING = "missing"

# How a file of the run is refused when it disagrees with plan.json: one run writes the three files from one plan.
ANOTHER_PLAN = "not the plan of plan.json"
OTHER_TRAJECTORIES = "not the trajectories of plan.json"

# How generations/ and votes/ are refused when they hold nothing to pack.
EMPTY = "empty"
NO_GENERATION = "not a generation's file"


class VoteSource(NamedTuple):
    """Where a vote was read from, as a line says it: its file's position among the votes files found, in path order, how many were found, and its line.

    Attributes:
        position: the file's position, from one.
        count: how many votes files the run holds.
        line: the vote's line in the file, from one.
    """

    position: int
    count: int
    line: int


class VoteRead(NamedTuple):
    """One vote as the pack holds it: where it was read from, and the vote."""

    source: VoteSource
    vote: Vote


class PackError(ValueError):
    """What the pack refuses, in the work folder or under --out, by a place and a kind: a file by its name, a line by its number, a field by the renderer's words, never a value or a path."""


@dataclass(frozen=True)
class WorkRun:
    """One run as its work folder holds it.

    Attributes:
        plan: plan.json.
        trajectories: trajectories.json, naming the plan's trajectories.
        counts: counts.json, its plan the same as plan.json's.
        generations: every generation under generations/, by key.
        votes: every vote under votes/, each with where it was read from, in the order the table keeps them.
        score: score.yaml's record under the score contract, None while the run is unscored.
    """

    plan: RunPlan
    trajectories: Trajectories
    counts: RunCounts
    generations: list[Generation]
    votes: list[VoteRead]
    score: ScoreFile | None


def work_record[Record: BaseModel](run: Path, name: str, model: type[Record]) -> Record:
    """The record the file `name` under the run folder holds, under its contract.

    Raises:
        PackError: the file is missing, is no JSON, or is outside its contract, by the file and the kind.
        OSError: the file cannot be read, placed at its name.
    """

    path = run / name
    with placed_at(name):
        is_file = is_file_at(path)
    if not is_file:
        raise PackError(f"{name}: {MISSING}")

    with placed_at(name):
        data = path.read_bytes()

    try:
        return validated(loaded_json(data), model)
    except JsonLineError as error:
        refuse(PackError(f"{name}: {error}"))
    except RefusalError as error:
        refuse(PackError(f"{name}: {stored_detail(error)}"))


def entry_kind(entry: Path) -> str | None:
    """Why an entry is no regular file the pack may hold or write, None when it is one: a symlink, whatever it points at, read first, a folder, or anything else that is no file."""

    if is_link_at(entry):
        return "a symlink"

    if is_folder_at(entry):
        return "a folder"

    if not is_file_at(entry):
        return "not a regular file"

    return None


def read_score(run: Path) -> ScoreFile | None:
    """score.yaml's record under the score contract, read through the strict loader, None when nothing is under the name: the run is unscored.

    Raises:
        PackError: an entry under the name that is no regular file, a symlink read first, or a file the loader or the score contract refuses, by the file and the kind.
        OSError: the file cannot be read, placed at its name.
    """

    path = run / SCORE_FILE
    with placed_at(SCORE_FILE):
        present = is_link_at(path) or is_there(path)
        kind = entry_kind(path) if present else None
    if not present:
        return None

    if kind is not None:
        raise PackError(f"{SCORE_FILE}: {kind}")

    with placed_at(SCORE_FILE):
        data = path.read_bytes()

    try:
        return validated(loaded_yaml(data), ScoreFile)
    except (RefusalError, yaml.YAMLError) as error:
        refuse(PackError(f"{SCORE_FILE}: {refusal(error)}"))


def read_generations(run: Path) -> list[Generation]:
    """Every generation under generations/, through the runner's reader, in key order.

    Raises:
        PackError: the folder missing or empty, an entry that is no generation's file, by its position, or a generation outside its contract or under another key, by its key and the kind.
        OSError: the folder cannot be listed or a file read, placed at the folder.
    """

    folder = run / GENERATIONS_FOLDER
    with placed_at(GENERATIONS_FOLDER):
        is_dir = is_folder_at(folder)
        entries = sorted(folder.iterdir()) if is_dir else []
    if not is_dir:
        raise PackError(f"{GENERATIONS_FOLDER}: {MISSING}")

    if not entries:
        raise PackError(f"{GENERATIONS_FOLDER}: {EMPTY}")

    generations = []
    for position, entry in enumerate(entries, 1):
        if entry.suffix != ".json" or KEY.fullmatch(entry.stem) is None:
            raise PackError(f"{GENERATIONS_FOLDER}: entry {position}: {NO_GENERATION}")

        try:
            with placed_at(GENERATIONS_FOLDER):
                generation = stored_generation(run, entry.stem)
        except RunError as refused:
            refuse(PackError(f"{refused}"))

        if generation is None:
            raise PackError(f"{GENERATIONS_FOLDER}: entry {position}: {MISSING}")

        generations.append(generation)

    return sorted(generations, key=lambda generation: generation.key)


def vote_order(vote: Vote) -> tuple[bytes, bytes]:
    """Where a vote sorts in the table: the question asked, then the whole vote, each in the runner's canonical form, the form its keys are hashed in."""

    document = vote.model_dump(mode="json")

    return canonical(document["asked"]), canonical(document)


def votes_files(folder: Path) -> list[Path]:
    """Every votes.jsonl under the votes folder, in path order.

    Each folder is listed in turn, breadth first in name order, the renders' folders among them, and
    no file but a votes.jsonl is opened; a symlink is not followed.

    Raises:
        OSError: a folder cannot be listed, placed at the votes folder and the folder's position among those walked.
    """

    found: list[Path] = []
    pending = [folder]
    position = 0
    while pending:
        current = pending.pop(0)
        position += 1
        with placed_at(f"{VOTES_FOLDER}: folder {position}"):
            for entry in sorted(current.iterdir()):
                if is_link_at(entry):
                    continue

                if is_folder_at(entry):
                    pending.append(entry)
                elif entry.name == VOTES_FILE and is_file_at(entry):
                    found.append(entry)

    return sorted(found)


def vote_place(source: VoteSource) -> str:
    """Where a vote was read from, as a line says it: the votes folder, the file's position among those found, and the line."""

    return (
        f"{VOTES_FOLDER}: file {source.position} of {source.count}, line {source.line}"
    )


def read_votes(run: Path) -> list[VoteRead]:
    """Every vote of every votes.jsonl under votes/, each with where it was read from, sorted by the question asked and then by the whole vote, both in the runner's canonical form, so the table's order owes nothing to the folders' names.

    Raises:
        PackError: the folder missing or holding no votes.jsonl, or a line that is no JSON or outside the Vote contract, by the file's position among those found, the line and the kind.
        OSError: a folder cannot be listed, placed at the votes folder and the folder's position among those walked, or a file read, placed at its position.
    """

    folder = run / VOTES_FOLDER
    with placed_at(VOTES_FOLDER):
        is_dir = is_folder_at(folder)
    if not is_dir:
        raise PackError(f"{VOTES_FOLDER}: {MISSING}")

    files = votes_files(folder)
    if not files:
        raise PackError(f"{VOTES_FOLDER}: holds no {VOTES_FILE}")

    votes = []
    for position, path in enumerate(files, 1):
        with placed_at(f"{VOTES_FOLDER}: file {position} of {len(files)}"):
            data = path.read_bytes()

        for number, line in every_line_of(data):
            source = VoteSource(position, len(files), number)
            try:
                vote = validated(loaded_json(line), Vote)
            except JsonLineError as error:
                refuse(PackError(f"{vote_place(source)}: {error}"))
            except RefusalError as error:
                refuse(PackError(f"{vote_place(source)}: {stored_detail(error)}"))

            votes.append(VoteRead(source, vote))

    return sorted(votes, key=lambda read: vote_order(read.vote))


def read_work(run: Path) -> WorkRun:
    """The run folder read whole: plan.json, trajectories.json and counts.json under their contracts and agreeing on the plan, the generations, the votes, and score.yaml's record when the run is scored.

    Raises:
        PackError: a file missing or outside its contract, counts.json carrying another plan, trajectories.json naming other trajectories, or generations/, votes/ or score.yaml refusing, by place and kind.
        OSError: a file cannot be read, placed at its name.
    """

    plan = work_record(run, PLAN_FILE, RunPlan)
    trajectories = work_record(run, TRAJECTORIES_FILE, Trajectories)
    counts = work_record(run, COUNTS_FILE, RunCounts)

    if counts.plan != plan:
        raise PackError(f"{COUNTS_FILE}: plan: {ANOTHER_PLAN}")

    selected = [trajectory.session_sha256 for trajectory in trajectories.trajectories]
    if selected != plan.trajectories:
        raise PackError(f"{TRAJECTORIES_FILE}: trajectories: {OTHER_TRAJECTORIES}")

    return WorkRun(
        plan,
        trajectories,
        counts,
        read_generations(run),
        read_votes(run),
        read_score(run),
    )


# How a declared table the work folder cannot fill fails, loudly: a record it reads no table of.
NO_TABLE = "the work folder reads no table of that record"


def table_records(work: WorkRun, model: type[BaseModel]) -> list[BaseModel]:
    """The records of the table of `model` over the work folder, in the table's order: the generations by key, the votes by the question asked.

    Raises:
        TypeError: a record the work folder reads no table of.
    """

    if model is Generation:
        return list(work.generations)

    if model is Vote:
        return [read.vote for read in work.votes]

    raise TypeError(NO_TABLE)


def table_places(work: WorkRun, model: type[BaseModel]) -> list[str]:
    """Where each record of the table of `model` was read from, in the table's order: a generation by its key, a vote by its file's position and line.

    Raises:
        TypeError: a record the work folder reads no table of.
    """

    if model is Generation:
        return [f"{GENERATIONS_FOLDER}/{one.key}" for one in work.generations]

    if model is Vote:
        return [vote_place(read.source) for read in work.votes]

    raise TypeError(NO_TABLE)

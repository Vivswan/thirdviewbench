"""The files under --out: their names, the staging folder a run writes into and the publish that moves them into place, and each one read back under its contract."""

import os
import shutil
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from pydantic import BaseModel

from thirdviewbench.contracts.refusal import RefusalError, refuse, stored_detail
from thirdviewbench.contracts.survey.funnel import Funnel
from thirdviewbench.contracts.survey.run import Grading
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.data.survey.outputs.atif_store import FOLDER
from thirdviewbench.data.survey.sources.records import outcome_problem
from thirdviewbench.readers.json_line import JsonLineError, loaded_json
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import is_there, unread_kind

# One run summary per line, the input of every other output.
SUMMARIES = "summaries.jsonl"


# The length table over every run and over the pool.
LENGTHS = "lengths.json"


# The reach and disk per pillar and session model.
REACH = "reach.json"


# The sampled runs with their turns, for the hand check, in key order.
HAND_CHECK = "hand-check.jsonl"


# The best runs of the source for a build, by their keys: the trajectory candidates and the haystack candidates.
SHORTLIST = "shortlist.json"


# The completion record, published last and taken away first: a folder without it is a run that stopped short.
FUNNEL = "funnel.json"


# Every record output, in the order the new set is moved into place: what a refilter rebuilds from the summaries.
OUTPUTS = (SUMMARIES, LENGTHS, REACH, HAND_CHECK, SHORTLIST, FUNNEL)


# The ATIF store, one document per run under its folder, which a survey publishes among the outputs and a refilter leaves as it stands: a function of the runs' text, which a refilter never sees.
ATIF = FOLDER


# Every output of a survey, the store before the completion record, in the order the new set is moved into place.
PUBLISHED = (*OUTPUTS[:-1], ATIF, FUNNEL)


# Where a run writes before it publishes, under --out and named by the process.
STAGING = ".staging"


# Where a run moves the previous outputs while it publishes, under --out and named by the process, so a run that stopped short leaves the previous set whole and apart.
PREVIOUS = ".previous"


# The summaries as the workers hand them over, before the two passes.
ARRIVED = "arrived.jsonl"


# The summaries after the first pass, the deduplication slots taken.
SLOTTED = "slotted.jsonl"


# The summaries of the runs that waited for the sibling index, as the second step hands them over, and the arrived file merged back into the source's row order from both.
LATE = "late.jsonl"


ORDERED = "ordered.jsonl"


# Under the ATIF store, the index lines of the runs opened late, interleaved into the index as the late summaries are into the arrived ones.
LATE_INDEX = "late-index.jsonl"


# What a refusal says of a saved output whose bytes no UTF-8 decoder takes, the codec's own words, a byte and a position, never printed.
NOT_UTF8 = "not UTF-8"


def saved[Record: BaseModel](text: str, record: type[Record], where: str) -> Record:
    """A saved output's text under its record's contract: the survey's own file, read again under --refilter.

    Raises:
        ValueError: the text is no JSON, or JSON outside the contract, named with where it sits and the first problem's place and kind, never its text, which is a run's own.
    """

    try:
        document = loaded_json(text)
        return validated(document, record)
    except RefusalError as error:
        refuse(ValueError(f"{where}: {stored_detail(error)}"))
    except (JsonLineError, FileRefusalError) as error:
        refuse(ValueError(f"{where}: {error}"))


def raw_lines(path: Path) -> Iterator[tuple[int, bytes]]:
    """Each line of the file as its bytes with its number from one, the open and every read under the one boundary, so the system's own message, which names the path, reaches no line.

    Raises:
        ValueError: the system will not open or read the file, named with the file's name and the kind.
    """

    try:
        with path.open("rb") as file:
            yield from enumerate(file, 1)
    except OSError as error:
        refuse(ValueError(f"{path.name}: {unread_kind(error)}"))


def placed_lines[Record: BaseModel](
    path: Path, record: type[Record]
) -> Iterator[tuple[str, Record]]:
    """Every record of a JSON Lines file with its place, the file's name and the line's number from one, in order, one at a time, each line decoded on its own so a byte that is no UTF-8 is named by its line.

    Raises:
        ValueError: the system will not read the file, named with the file's name and the kind, or a line is no UTF-8, no JSON or outside the contract, named with the file's name and the line's number, never the folder.
    """

    for number, raw in raw_lines(path):
        where = f"{path.name}:{number}"
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError:
            refuse(ValueError(f"{where}: {NOT_UTF8}"))

        if line.strip():
            yield where, saved(line, record, where)


def lines_of[Record: BaseModel](path: Path, record: type[Record]) -> Iterator[Record]:
    """Every record of a JSON Lines file, in order, as placed_lines yields them, their places left off.

    Raises:
        ValueError: as placed_lines raises.
    """

    return (found for _, found in placed_lines(path, record))


def held_to_grading(path: Path, grading: Grading) -> None:
    """Every saved summary's outcome against the source's grading as declared now, before a refilter ranks or publishes under it: a line whose outcome is outside the word is refused by the line and the kind, never ranked.

    Outside the word: a verdict under fractional or none, a score under pass_fail or none, forms
    the word declared now cannot read off a saved line of another word. Every line is read, a
    line of no turns too: a record read whole with no turns carries its outcome, and the
    worker's placeholder for an unread row carries none, so neither is passed over.

    A refilter once published the new word's funnel over the old word's outcomes: a survey's
    verdicts reached the solve rates under fractional, and its scores changed a pass_fail pick.

    Raises:
        ValueError: the first such line, named with the file's name, the line's number, the field and the word, never the value.
    """

    for where, summary in placed_lines(path, RunSummary):
        problem = outcome_problem(grading, summary.resolved, summary.score)
        if problem is not None:
            raise ValueError(f"{where}: {problem}")


def append(sink: object, records: Sequence[BaseModel]) -> None:
    """The records as JSON Lines onto an open text sink."""

    for record in records:
        sink.write(record.model_dump_json() + "\n")


def write_json(path: Path, record: BaseModel) -> None:
    """The record as indented JSON, one newline last."""

    path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")


@contextmanager
def staged(out: Path) -> Generator[Path]:
    """A fresh staging folder under --out for this process, removed again on any exit of the block that left it there: a run that fails leaves nothing of its own behind, and touches nothing of another run's, a previous set another run left included."""

    out.mkdir(parents=True, exist_ok=True)
    staging = out / f"{STAGING}-{os.getpid()}"
    staging.mkdir()
    try:
        yield staging
    finally:
        if is_there(staging):
            shutil.rmtree(staging)


def publish(out: Path, staging: Path, names: Sequence[str]) -> None:
    """The staged outputs into place: the previous set moved whole into a folder of its own first, its funnel.json before the rest, the new set moved in with funnel.json last, the previous set then gone.

    A run that stops between the moves leaves the previous set under PREVIOUS and no funnel.json in
    place, never a mix that reads as complete. The names are the set published, PUBLISHED for a
    survey and OUTPUTS for a refilter, each ending in funnel.json.
    """

    previous = out / f"{PREVIOUS}-{os.getpid()}"
    previous.mkdir()
    # The completion record goes first, so no step leaves it beside a set that is no longer whole.
    for name in reversed(names):
        if is_there(out / name):
            (out / name).replace(previous / name)

    for name in names:
        (staging / name).replace(out / name)

    shutil.rmtree(previous)
    staging.rmdir()


def interleaved(arrived: Path, late: Path, orders: Sequence[Sequence[bool]]) -> None:
    """The arrived summaries back in the source's row order, merged by each group's row kinds from the file of the runs summarized as read and the file of the runs opened late, each in that order already.

    So the passes settle the pool in the order the rows came, whatever waited.

    Raises:
        ValueError: a file holds fewer or more lines than the groups' kinds say.
    """

    ordered = arrived.with_name(ORDERED)
    with (
        arrived.open(encoding="utf-8") as now,
        late.open(encoding="utf-8") as later,
        ordered.open("w", encoding="utf-8") as sink,
    ):
        for order in orders:
            for summarized_now in order:
                line = now.readline() if summarized_now else later.readline()
                if not line:
                    raise ValueError("fewer arrived summaries than the groups' runs")

                sink.write(line)

        if now.readline() or later.readline():
            raise ValueError("more arrived summaries than the groups' runs")

    ordered.replace(arrived)
    late.unlink()


def read_funnel(out: Path) -> Funnel:
    """funnel.json under `out` as --refilter reads it, under the contract.

    Raises:
        ValueError: the system will not read the file, or it is no UTF-8, no JSON or outside the contract, named with the file's name and the kind, a problem's place too, never its text or its folder.
    """

    try:
        document = loaded_json((out / FUNNEL).read_text(encoding="utf-8"))
        return validated(document, Funnel)
    except OSError as error:
        refuse(ValueError(f"{FUNNEL}: {unread_kind(error)}"))
    except UnicodeDecodeError:
        refuse(ValueError(f"{FUNNEL}: {NOT_UTF8}"))
    except JsonLineError as error:
        refuse(ValueError(f"{FUNNEL}: {error}"))
    except RefusalError as error:
        refuse(ValueError(f"{FUNNEL}: {stored_detail(error)}"))

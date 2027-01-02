"""thoughttrace-dataset/thoughttrace: 2,206 conversations between people and a chat model, one JSON Lines file, each message with the thoughts its writer reported beside it.

The file's keys are read, not the card's: a message's role is type and its words are text. The
model name, the thoughts beside a message (reasons on the user's, reactions on the assistant's)
and the survey answers, which hold demographics the card forbids re-identifying from, are never
read: a chat run records no model, and the rest is the study's and not the survey's.

Every other key of a row or a message is ignored. A message without its type or text key is
refused by the turn's position; a null text is a turn without words. An empty messages list is
a run of no turn, kept on record and dropped by the complete filter; a null or absent messages
column is refused alike, since the reader hands an absent column as null. The file has no end
marker: a chat ends on its last message, so every run is ended.
"""

from thirdviewbench.contracts.root import Pillar
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.data.survey.sources.formats import jsonl
from thirdviewbench.data.survey.sources.records import (
    Row,
    RowShapeError,
    Source,
    Turn,
    chat_source,
    required,
    required_text,
    run_named,
    turns_of,
    typed,
)

NAME = "thoughttrace"
PILLAR: Pillar = "chat"
SOURCE_URL = "https://huggingface.co/datasets/thoughttrace-dataset/thoughttrace"

# The one file, pinned at the repository's head of 2026-12-28; registry.py says how a pin is renewed.
FILE = "hf://datasets/thoughttrace-dataset/thoughttrace@a2f0ff0889db95e3708d7d9622889de3061e95f3/thoughttrace.jsonl"

# A message's role under the file's own key, which the card names role.
ROLE = "type"

# A message's words under the file's own key, which the card names content.
TEXT = "text"

# The card's one language, which no record carries.
LANGUAGE = "en"


def read_turns(entries: list[object]) -> list[Turn]:
    """The messages as turns for turns_of to check, each its role under type and its words under text.

    The file writes type and text on every message, so a message without either key is refused
    by its position, never read as an empty turn. A null text is a message that carried no words:
    a turn without text, as text_of reads it, which the complete filter then drops. A null type
    names no role, which turns_of refuses by the turn's position and the value's kind.

    Raises:
        RowShapeError: a message is no mapping, or lacks its type or text key, named by the turn's position.
    """

    turns: list[Turn] = []
    for index, entry in enumerate(entries):
        record = typed(entry, dict, f"turn {index}", NAME)
        for key in (ROLE, TEXT):
            if key not in record:
                raise RowShapeError(f"{NAME}: turn {index} has no {key}")

        turns.append((record[ROLE], record[TEXT], ()))

    return turns


def run_of(row: Row) -> Run:
    """The row as a Run. The line's id is the run's id and its conversation_id the task; the set records no verdict and ships no reference answers.

    Raises:
        RowShapeError: a required column is missing or null, a value is not the shape the column states, a turn fails the shared check, or a field misses the contract, the row named by the worker's position alone and never a value.
    """

    record_id = required_text(row, "id", NAME)
    conversation_id = required_text(row, "conversation_id", NAME)
    entries = typed(required(row, "messages", NAME), list, "messages", NAME)

    return run_named(
        NAME,
        None,
        source=NAME,
        source_id=record_id,
        pillar=PILLAR,
        session_model=None,
        repository=None,
        task=conversation_id,
        task_kind="chat",
        language=LANGUAGE,
        verifiable=False,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=turns_of(read_turns(entries), PILLAR, NAME),
    )


SOURCE = Source(
    name=NAME,
    record=chat_source(SOURCE_URL, "CC-BY-4.0", "public"),
    entries=(FileEntry(path=FILE),),
    columns=("id", "conversation_id", "messages"),
    reader=jsonl.READER,
    version="1",
    run_of=run_of,
    # A chat records no outcome of a run.
    grading="none",
)

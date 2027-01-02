"""rl-research/dr-tulu-sft-data: the Deep Research Tulu SFT trajectories, one JSON Lines file of three-turn conversations, a system, a user and an assistant turn each, the prompt's source dataset named per record.

The set records no model, no end marker and no reward. The assistant turn holds the whole
trajectory as call_tool markup: the shared lift reads each call with its attributes and body as
the call's arguments, each tool_output block as a tool turn, the answer as the closing assistant
turn, and drops the think blocks. A run ended when its last turn, the assistant's, closes on the
answer block with text in it: a blank answer, plain words after a result, a pending call or a
null content never ended. A block
outside the shape refuses the row, since the shared lift would keep it as the model's words and
those words would reach the outputs. The prompt's source dataset and its id there name the task,
shared by any rerun of one prompt, and the question's kind, long form, short form or exact
answer, is the task's kind. The reader counts no row, so a refusal names the row by the position
the survey is at, never by the record's id.
"""

from collections.abc import Sequence

from thirdviewbench.contracts.root import Pillar, is_blank
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.data.survey.sources.formats import jsonl, markup
from thirdviewbench.data.survey.sources.records import (
    Row,
    RowShapeError,
    Source,
    Turn,
    agentic_source,
    required,
    required_text,
    turns_of,
    typed,
)

# The name the registry, the command line and the pinned data folder share: a rename moves packages/bench/tests/data/survey/<name> with it.
NAME = "dr-tulu"

# The pillar the registry's block must match, and the one the setting agentic derives from.
PILLAR: Pillar = "assistant"

# Where the set is published, as the tier writes it into the source record.
SOURCE_URL = "https://huggingface.co/datasets/rl-research/dr-tulu-sft-data"

# The set's one file, pinned at the repository's head of 2026-12-28; registry.py says how a pin is renewed.
FILE = "hf://datasets/rl-research/dr-tulu-sft-data@5480d9fa638ffffe05e2c38560b278ebfc6367e0/train.jsonl"

# BCP 47's tag for a language the set does not record: the file has no language column.
UNDETERMINED = "und"

# The columns the adapter reads: the record's id, the prompt's source dataset and its id there, the question's kind, and the turns.
COLUMNS = ("id", "source", "source_id", "type", "conversations")

# The refusal of a row whose assistant text holds a block outside the shape, a nameless or an unclosed one: kept as words, its text would reach the outputs.
OUTSIDE_SHAPE = "a markup block outside its shape in the assistant's text"


def turns_in(entries: Sequence[object]) -> list[Turn]:
    """The conversation's turns for the lift, each entry a mapping with a role and a content key, in order.

    The content is the turn's text: an entry without the key is outside the set's shape and
    refused by the turn's position; a null, which the set's scan never showed, reads as a turn
    without text, the shared rule for a null. The role goes to the shared check as the entry
    holds it.

    Raises:
        RowShapeError: an entry is no mapping, or has no content key, named with the turn's position.
    """

    turns: list[Turn] = []
    for index, entry in enumerate(entries):
        record = typed(entry, dict, f"turn {index}", NAME)
        if "content" not in record:
            raise RowShapeError(f"{NAME}: turn {index} has no content")

        turns.append((record.get("role"), record["content"], ()))

    return turns


def answered(turns: Sequence[Turn]) -> bool:
    """Whether the record closes on its answer, the run's own end where the set records no marker: the last turn is the assistant's and its text holds an answer block that is not blank, with no call or result block after it.

    Blank is the repository's one rule, is_blank, the one the complete filter reads by, so a
    Unicode space alone is no answer while the parser's own trim reads ASCII alone. A blank
    answer, plain words after a result, a pending call, a null content, a list closing on the
    user's turn or an empty list never ended.
    """

    if not turns:
        return False

    role, content = turns[-1][:2]
    if role != "assistant" or not isinstance(content, str):
        return False

    for span in reversed(markup.spans_of(content, markup.CALL_TOOL)):
        if span.kind == "answer":
            return not is_blank(span.text)

        if span.kind in ("call", "result"):
            return False

    return False


def run_of(row: Row) -> Run:
    """The row as a Run: no model, no verdict, the source dataset and its id as the task, the question's kind as the task's kind, the assistant's markup lifted, and ended when the last turn closes on the answer block.

    Raises:
        ValueError: a required column is missing, null or blank, named with the column; the survey adds the row's position.
        RowShapeError: a value is not the shape the column states, a turn has no content key, named with the column or the turn's position, or a markup block is outside the shape.
    """

    source_id = required_text(row, "id", NAME)
    dataset = required_text(row, "source", NAME)
    dataset_id = required_text(row, "source_id", NAME)
    kind = required_text(row, "type", NAME)
    entries = typed(
        required(row, "conversations", NAME), list, "a row's conversations", NAME
    )
    turns = turns_in(entries)
    lifted, kept = markup.lifted(turns, markup.CALL_TOOL, NAME)
    if kept:
        raise RowShapeError(f"{NAME}: {OUTSIDE_SHAPE}")

    messages = turns_of(lifted, PILLAR, NAME, None)

    return Run(
        source=NAME,
        source_id=source_id,
        pillar=PILLAR,
        session_model=None,
        repository=None,
        task=f"{dataset}/{dataset_id}",
        task_kind=kind,
        language=UNDETERMINED,
        verifiable=False,
        resolved=None,
        ended=answered(turns),
        end_kind="final_report",
        problems=(),
        messages=messages,
    )


SOURCE = Source(
    name=NAME,
    record=agentic_source(PILLAR, "research", SOURCE_URL, "ODC-BY", "public"),
    entries=(FileEntry(path=FILE),),
    columns=COLUMNS,
    reader=jsonl.READER,
    version="1",
    run_of=run_of,
    # The set records no outcome of a run, neither a verdict nor a figure.
    grading="none",
)

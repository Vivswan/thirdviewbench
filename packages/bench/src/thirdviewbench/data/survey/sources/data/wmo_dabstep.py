"""experiential-labs/wmo-dabstep-traces: DABstep data-analysis runs captured as OpenTelemetry GenAI spans, one file of spans for the whole set, each run a bash tool called step by step over the staged data files.

The spans go through otel_genai, which groups the file into traces and orders each trace's spans.
The capture tool's own record of a run, the model, the reward, the run id and the final answer,
sits as JSON text in one attribute of the trace's first chat span. The run id holds the task id,
dab-train-<n>, with a run suffix after it on most traces and bare on the rest, so the task is the
id found inside it. A record holding a final answer marks a run that ended by its own step, and
the stored answer becomes the run's closing assistant turn through records.rebuilt_closing, built
from the record rather than read as a turn, so carried as rebuilt, its text the stored value as
given and no call on it; beside it the adapter notes how the answer sits against the trace, equal
to the last tool output, inside some tool output, or nowhere in it, and the survey counts the
three over the source. A record without the answer and without credit is a run that did not end
by its own step and gains no turn; one with credit and no answer is contradictory and refused, as
is an empty answer, which would make an empty turn. The record's model is the agent
model, and each chat span's request model is held to a model name's shape and against it, so a
path in the record never reaches a published line. The adapter opens the span file by name alone;
the registry declares the data files and the derived index beside it skipped.
"""

import re
from collections.abc import Sequence

from thirdviewbench.contracts.root import Pillar
from thirdviewbench.contracts.survey.declared import FolderEntry
from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import otel_genai
from thirdviewbench.data.survey.sources.records import (
    Reader,
    Row,
    RowGroup,
    RowShapeError,
    Source,
    agentic_source,
    number,
    parsed_json,
    rebuilt_closing,
    required,
    required_text,
    turns_of,
    typed,
)

# The name in the registry and where the set is published.
NAME = "wmo-dabstep"
SOURCE_URL = "https://huggingface.co/datasets/experiential-labs/wmo-dabstep-traces"

# The registry block the source sits in, which also derives its setting, agentic.
PILLAR: Pillar = "data"

# The one file of spans, at the repository's root.
TRACES = "traces.otel.jsonl"

# The capture tool's record of the run, JSON text in one attribute of the trace's first chat span.
METADATA = "wmh.trace.metadata"

# The record's model, a string on every trace; absent or null is refused by the row.
MODEL = "model"

# The record's reward, a number on every trace; absent or null is refused by the row.
REWARD = "reward"

# The record's run id, a string holding the task id on every trace; absent or null is refused by the row.
RUN_ID = "task_id"

# The record's final answer, a string on a trace that ended by its own step and absent on one that did not; its text becomes the closing assistant turn, rebuilt; a null, another kind or an empty string is outside the record and refused.
FINAL_ANSWER = "final_answer"

# The task id inside the run id, dab-train-<n> or dab-test-<n>, as the set's own index names it.
TASK = re.compile(r"dab-(?:train|test)-\d+")

# A model name as the hub writes one, org/name with an optional :tag, its first part two characters or more as every hub name is, so a drive prefix is no name; a slash first, a backslash, a .. segment or whitespace is a path, never published.
MODEL_NAME = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]+(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?(?::[A-Za-z0-9][A-Za-z0-9._-]*)?"
)

# The set writes a reward of 1.0 for an accepted answer and 0.0 otherwise, so one resolves the run and no other value does.
FULL_REWARD = 1


def groups_of(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """The span file under the repository's root as one unit of traces, through otel_genai.

    Args:
        boundary: the boundary the span file is opened through.
        location: the repository's root, on the hub or on disk.
        columns: the row's keys, which must be among otel_genai.COLUMNS.

    Returns:
        One RowGroup, or none for a file with no span.

    Raises:
        ValueError: a column asked for is none the reader yields, or a line of the file is no span, said by position.
        OSError: the file is not there, the declaration leaves it out, or the hub refused or failed, said by position and kind.
    """

    return otel_genai.trace_groups(
        boundary, f"{location.rstrip('/')}/{TRACES}", columns
    )


def task_of(run_id: str, where: str) -> str:
    """The task id inside the run id.

    Raises:
        RowShapeError: the run id holds none, named by the row and never by the id's text.
    """

    found = TASK.search(run_id)
    if found is None:
        raise RowShapeError(f"{NAME}: {where}: {RUN_ID} names no task")

    return found.group()


def record_of(read: list[otel_genai.ReadSpan], where: str) -> dict[str, object]:
    """The capture tool's record of the run, parsed from the first chat span's attribute.

    Raises:
        RowShapeError: the trace has no chat span, its first has no record, or the record is no JSON object, named by the row.
    """

    first = otel_genai.first_chat(read, NAME, where)
    if METADATA not in first:
        raise RowShapeError(f"{NAME}: {where}: the first chat span has no {METADATA}")

    what = f"{where} {METADATA}"

    return typed(parsed_json(first[METADATA], what, NAME), dict, what, NAME)


def held_against(read: list[otel_genai.ReadSpan], model: str, where: str) -> None:
    """Each chat span's request model held to a model name's shape, then against the record's model, which the set writes equal on every trace, so the session model is a name by construction; the reader has refused a chat span without one already.

    Raises:
        RowShapeError: a chat span's request model is no model name, or names another model than the record, by the span's position and no value.
    """

    for index, (operation, attributes) in enumerate(read, 1):
        if operation != otel_genai.CHAT:
            continue

        what = f"{where} span {index}"
        name = attributes[otel_genai.REQUEST_MODEL]
        if MODEL_NAME.fullmatch(name) is None:
            raise RowShapeError(f"{NAME}: {what}: model is no model name")

        if name != model:
            raise RowShapeError(
                f"{NAME}: {what}: request model differs from the run's model"
            )


def run_of(row: Row) -> Run:
    """The trace's row as a Run: its source id the trace id, a 32-hex figure by the reader's check; ended by the final answer's presence, the answer then the rebuilt closing turn with its placement noted, else no turn.

    Raises:
        ValueError: a required field is missing or null, named by the row's position.
        RowShapeError: a value is not the shape the capture tool writes, a null or empty final answer included, or the record carries credit and no answer, named by the row's position.
    """

    position = typed(required(row, "position", NAME), int, "a row's position", NAME)
    where = f"row {position}"
    trace = required_text(row, "trace", NAME, position)
    spans = typed(required(row, "spans", NAME, position), list, f"{where} spans", NAME)
    read = otel_genai.read_spans(spans, NAME, where)
    record = record_of(read, where)
    reward = number(required(record, REWARD, NAME, position), f"{where} {REWARD}", NAME)
    task = task_of(required_text(record, RUN_ID, NAME, position), where)
    model = required_text(record, MODEL, NAME, position)
    held_against(read, model, where)
    messages = turns_of(otel_genai.turns_of(read, NAME, where), PILLAR, NAME, position)

    ended = FINAL_ANSWER in record
    if reward != 0 and not ended:
        raise RowShapeError(f"{NAME}: {where}: a reward without a final answer")

    placement = None
    if ended:
        answer = typed(record[FINAL_ANSWER], str, f"{where} {FINAL_ANSWER}", NAME)
        closing, placement = rebuilt_closing(
            answer, messages, FINAL_ANSWER, NAME, where
        )
        messages.append(closing)

    return Run(
        source=NAME,
        source_id=trace,
        pillar=PILLAR,
        session_model=model,
        repository=None,
        task=task,
        task_kind="data analysis",
        language="unknown",
        verifiable=True,
        resolved=reward == FULL_REWARD,
        ended=ended,
        end_kind="final_report",
        answer_placement=placement,
        messages=messages,
    )


SOURCE = Source(
    name=NAME,
    record=agentic_source(PILLAR, "data", SOURCE_URL, "CC-BY-4.0", "public"),
    # Pinned at the repository's head of 2026-12-29; registry.py says how a pin is renewed.
    entries=(
        FolderEntry(
            path="hf://datasets/experiential-labs/wmo-dabstep-traces@6969ce345d3d082ea193a0dd135bccc526bb7c95"
        ),
    ),
    columns=otel_genai.COLUMNS,
    reader=Reader(groups=groups_of, rows=otel_genai.trace_rows),
    version="1",
    run_of=run_of,
    # The record's reward is 1.0 for an accepted answer and 0.0 otherwise: the source's own pass-or-fail verdict.
    grading="pass_fail",
)

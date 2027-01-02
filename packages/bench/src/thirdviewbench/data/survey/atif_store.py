"""The ATIF store the survey writes beside its records: one ATIF v2.0 trajectories document per run under the atif folder, named by its content hash, and one index line per run in index.jsonl there.

A document is the record of one run, the scrubbed messages as steps and the run's facts in the
bench's slot, so the data thread reads a run from the store alone and joins it to the survey's
records by the index: the content hash, the run id, the source id, the source, the pillar and
the run's position in the survey's order. The hash is sha256 over the document's bytes, so two
runs of one content write one file, and no stored value is a file name.

The mapping from a run's turns to the document's steps is one table:

    turn                                   ATIF v2.0
    a system turn                          a system step, its text one text part
    a human turn                           a user step, its text one text part
    an assistant turn                      an agent step, its text one text part, each call an
                                           action named and with its object arguments, and an
                                           action marker per call after the text
    a tool_result turn                     the output of the call it answers, the next unanswered
                                           call of the agent step just before it; past the calls,
                                           an internal action named observation on that step; with
                                           no agent step just before it, on an agent step of its
                                           own with no text, which reads back as an assistant turn
    a tool_result the build cut            the output one data part, the stored form's object: its
                                           kind, head, tail and dropped_tokens, no marker and no
                                           join of the two ends; the bench's reader takes it back
                                           under the action's slot, a foreign reader as data
    the think block                        absent: the bench drops it
    the turn's role, kind and provenance   the step's slot; a tool result's on its action's slot
    a call's bare-string arguments         the action's slot; the object form the action's own
    the end, the stop facts, the figures   the trajectory's slot, with the run's other facts
    the model                              trajectory.agent.model.name, the spec's home for it
    timestamps                             none: the run's date, when the adapter read one, is in
                                           the slot with where it was read, never on a step

The writer has two callers over one serialization: the survey's stored-session path, records_of,
whose trajectory carries the run's facts in the bench's slot, and the runner's harness cells,
which hand document_records the cut trajectory's messages with a token count per message, so every
agent step carries the metrics a harness's session needs and the first step the start time the
trajectory names. The slot's writer names the bench's own code; a document verbatim converts names
verbatim's version instead, a form this writer never produces. A later stage that hands a document to
verbatim strips the slot's namespace first or passes --drop-unsupported and reads the dropped
list, since verbatim refuses by default a field a harness's store cannot carry.

The table reads the other way too: run_in gives a document of the store back as the run it was
written from, the slot's facts under the Run's names and the steps as its messages with their
labels, which is how the draft's picks door takes a surveyed session from the store in place of
the source's rows.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from thirdviewbench.contracts.atif import (
    INTERNAL,
    NAMESPACE,
    SCHEMA_VERSION,
    TRAJECTORIES,
    ActionSlot,
    BenchWriter,
    CompanionRead,
    IndexLine,
    MetaRecord,
    Record,
    StepRecord,
    TrajectoryRecord,
    TrajectorySlot,
    TurnLabels,
)
from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.survey.run import Message, Run, Text
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.data.survey.sources.formats.atif import (
    OBSERVED,
    ReadTrajectory,
    call_of,
    document_in,
    output_text,
    root_of,
    slot_of,
    text_in,
    trajectory_slot,
)
from thirdviewbench.data.survey.sources.records import (
    Call,
    RowShapeError,
    run_named,
    session_id,
)
from thirdviewbench.readers.strict_yaml import validated

# The store's folder under --out, its index there, and a document's suffix, the spec's own for a trajectories document.
FOLDER = "atif"
INDEX = "index.jsonl"
SUFFIX = ".atif.jsonl"

# The name the spec's migration gives an action the environment produced with no call behind it, the one this writer makes for a tool result past the calls.
OBSERVATION = "observation"

# The step's author for each turn the writer makes a step of; a tool result makes none.
SOURCE_OF = {"system": "system", "human": "user", "assistant": "agent"}

# The status a run that ended by its own closing step declares; any other end is unknown to the spec's words and omitted.
COMPLETED = "completed"

# The Run fields the slot does not carry: the messages, which the steps hold, and the companion path, written by no record.
NOT_IN_SLOT = frozenset({"messages", "companion_path"})

# The one key of a record's extensions map the bench writes, which without_slots takes off a document handed to verbatim.
SLOT_KEYS = frozenset({NAMESPACE})

type Document = dict[str, object]


@dataclass
class Built:
    """A step under construction: its fields, its content parts and its actions, folded into one record once every tool result that answers it is in."""

    fields: Document
    content: list[Document] = field(default_factory=list)
    actions: list[Document] = field(default_factory=list)

    def record(self) -> Document:
        """The step's record, the content and the actions in when there are any."""

        record = dict(self.fields)
        if self.content:
            record["content"] = self.content
        if self.actions:
            record["actions"] = self.actions

        return record


def labels_of(message: Message) -> TurnLabels:
    """The turn's labels as the slot carries them."""

    return TurnLabels(
        role=message.role, kind=message.kind, provenance=message.provenance
    )


def slotted(record: Document, slot: BaseModel) -> Document:
    """The record with the slot under the bench's namespace, in JSON terms: a null where the run records none, a list for a tuple, an optional field of the slot's left out where None."""

    record["extensions"] = {NAMESPACE: slot.model_dump(mode="json")}

    return record


def agent_step(message: Message | None, step_id: int) -> Built:
    """An agent step for the assistant turn, its calls as actions and markers, with the step's slot; with no turn, a bare step for results that have no agent step just before them."""

    built = Built({"step_id": step_id, "source": "agent"})
    if message is None:
        return built

    if message.text:
        built.content.append({"type": "text", "text": message.text})
    for index, call in enumerate(message.tool_calls, 1):
        action: Document = {"action_id": f"{step_id}-{index}", "name": call.name}
        slot = ActionSlot()
        if isinstance(call.arguments, str):
            slot = ActionSlot(arguments=call.arguments)
        elif call.arguments is not None:
            action["arguments"] = call.arguments
        built.actions.append(slotted(action, slot))
        built.content.append({"type": "action", "action_id": action["action_id"]})

    slotted(built.fields, labels_of(message))

    return built


def plain_step(message: Message, step_id: int) -> Built:
    """A system or user step for the turn, its text one part, with the step's slot."""

    built = Built({"step_id": step_id, "source": SOURCE_OF[message.kind]})
    if message.text:
        built.content.append({"type": "text", "text": message.text})
    slotted(built.fields, labels_of(message))

    return built


def output_of(message: Message) -> list[Document]:
    """The tool result as an action's output: its text one text part, or for a result the build cut one data part carrying the stored form whole, so the document holds the three fields as stored and never a marker."""

    if isinstance(message.text, str):
        return [{"type": "text", "text": message.text}]

    return [{"type": "data", "data": message.text.model_dump()}]


def answered(built: Built, message: Message) -> None:
    """The tool result as the output of the step's next unanswered call, or of an internal observation action past the calls, the result's labels on the action's slot."""

    output = output_of(message)
    labels = labels_of(message)
    for action in built.actions:
        if "output" in action or action.get("type") == INTERNAL:
            continue

        action["output"] = output
        slot = ActionSlot.model_validate(action["extensions"][NAMESPACE])
        slotted(action, slot.model_copy(update={"result": labels}))

        return

    observed = sum(1 for action in built.actions if action.get("type") == INTERNAL)
    action: Document = {
        "action_id": f"{built.fields['step_id']}-obs-{observed + 1}",
        "type": INTERNAL,
        "name": OBSERVATION,
        "output": output,
    }
    built.actions.append(slotted(action, ActionSlot(result=labels)))
    built.content.append({"type": "action", "action_id": action["action_id"]})


def steps_of(
    messages: Sequence[Message],
    *,
    tokens: Sequence[int] | None = None,
    start_time: str | None = None,
) -> list[Document]:
    """The run's turns as step records, by the module's table: one step per system, human or assistant turn, a tool result folded into the agent step just before it.

    With `tokens`, one count per message under the tier's tokenizer, every agent step carries
    metrics: the counts of the messages before it as its input tokens, its own as its output
    tokens. With `start_time`, the first step carries it.
    """

    steps: list[Built] = []
    agent: Built | None = None
    seen = 0
    for index, message in enumerate(messages):
        own = 0 if tokens is None else tokens[index]
        if message.kind == "tool_result":
            if agent is None:
                agent = agent_step(None, len(steps) + 1)
                steps.append(agent)
            answered(agent, message)
        elif message.kind == "assistant":
            agent = agent_step(message, len(steps) + 1)
            if tokens is not None:
                agent.fields["metrics"] = {"input_tokens": seen, "output_tokens": own}
            steps.append(agent)
        else:
            agent = None
            steps.append(plain_step(message, len(steps) + 1))

        seen += own

    if start_time is not None and steps:
        steps[0].fields["start_time"] = start_time

    return [built.record() for built in steps]


def document_records(
    messages: Sequence[Message],
    *,
    trajectory_id: str,
    body: Document,
    tokens: Sequence[int] | None = None,
    start_time: str | None = None,
) -> list[Record]:
    """The messages as the records of one trajectories document, each under the contract: the header, the trajectory with `body` and the steps' count, then one record per step.

    The one serialization of the store: the survey's records_of calls it with the run's slot on
    the body, the runner's harness cells with the cut trajectory's counts and start time.

    Args:
        messages: the turns, by the module's table.
        trajectory_id: the trajectory's id in the document.
        body: the trajectory's fields beside the steps' count: the agent, the depth, the slot.
        tokens: one count per message, for the agent steps' metrics; None for none.
        start_time: the first step's start, which the body names as the trajectory's; None for none.

    Raises:
        RefusalError: a record outside the contract, by its place and kind: a defect of a caller, never a document.
    """

    steps = steps_of(messages, tokens=tokens, start_time=start_time)
    trajectory: Document = {**body, "step_count": len(steps)}
    if steps:
        trajectory["first_step_id"] = 1

    header = {"schema_version": SCHEMA_VERSION, "document_type": TRAJECTORIES}
    records: list[Record] = [
        validated({"type": "meta", "meta": header}, MetaRecord),
        validated(
            {
                "type": "trajectory",
                "trajectory_id": trajectory_id,
                "trajectory": trajectory,
            },
            TrajectoryRecord,
        ),
    ]
    records.extend(
        validated(
            {"type": "step", "trajectory_id": trajectory_id, "step": step}, StepRecord
        )
        for step in steps
    )

    return records


def stripped(value: object) -> object:
    """A value with the bench's key taken out of every extensions map under it: a record through without_slots, a list member by member, a scalar as it is."""

    if isinstance(value, dict):
        return without_slots(value)

    if isinstance(value, list):
        return [stripped(item) for item in value]

    return value


def without_slots(record: Document) -> Document:
    """The record with the bench's key taken out of every extensions map, and the map itself where it held nothing else: what a document handed to verbatim carries, since its stores have no field for a foreign key."""

    kept: Document = {}
    for key, value in record.items():
        member = value
        if key == "extensions" and isinstance(value, dict):
            member = {
                name: item for name, item in value.items() if name not in SLOT_KEYS
            }
            if not member:
                continue

        kept[key] = stripped(member)

    return kept


def trajectory_body(
    source: str, model: str | None, *, provider: str | None = None
) -> Document:
    """A root trajectory's fields before its steps' count: the agent named after the source with the recorded model where there is one, under its provider where one is named, no ancestors, depth zero."""

    agent: Document = {"name": source}
    if model is not None:
        recorded: Document = {"name": model}
        if provider is not None:
            recorded["provider"] = provider
        agent["model"] = recorded

    return {"ancestor_trajectory_ids": [], "trajectory_depth": 0, "agent": agent}


def records_of(
    run: Run, code: RunCode, companion: CompanionRead | None
) -> list[Record]:
    """The run as the records of its document, each under the contract: the header, the trajectory with the run's facts in its slot, then one record per step.

    Args:
        run: the run, scrubbed, as the summary was made from it.
        code: the code the survey runs under, the slot's writer.
        companion: what the companion gave the run, by its parts, None for a run it gave nothing.

    Raises:
        RefusalError: a record outside the contract, by its place and kind: a defect of this writer, never a document.
    """

    slot = TrajectorySlot(
        writer=BenchWriter(code=code),
        companion=companion,
        **run.model_dump(exclude=NOT_IN_SLOT),
    )
    body = trajectory_body(run.source, run.session_model)
    if run.ended:
        body["status"] = COMPLETED
    slotted(body, slot)

    return document_records(
        run.messages, trajectory_id=session_id(run.messages), body=body
    )


def document_text(records: Sequence[Record]) -> str:
    """The document's text: one JSON line per record, the house serializer, its optional fields left out where None."""

    return "".join(record.model_dump_json() + "\n" for record in records)


def write_document(
    folder: Path, run: Run, code: RunCode, companion: CompanionRead | None
) -> str:
    """The run's document written under the folder by its content hash, atomically, and the hash: a worker of another group writing the same content writes the same bytes under the same name.

    Returns:
        The sha256 hex of the document's bytes, the file's stem.

    Raises:
        RefusalError: a record outside the contract, a defect of this writer.
        OSError: the folder cannot be written.
    """

    text = document_text(records_of(run, code, companion))
    digest = text_hash(text)
    part = folder / f".{os.getpid()}{SUFFIX}.part"
    part.write_text(text, encoding="utf-8")
    part.replace(folder / f"{digest}{SUFFIX}")

    return digest


def index_line(digest: str, summary: RunSummary, position: int) -> IndexLine:
    """The run's line in the store's index, from its document's hash and its summary."""

    return IndexLine(
        hash=digest,
        raw_session_sha256=summary.raw_session_sha256,
        source_id=summary.source_id,
        source=summary.source,
        pillar=summary.pillar,
        position=position,
    )


def message_document(labels: TurnLabels, text: Text, calls: Sequence[Call]) -> Document:
    """One message as the Run's contract reads it: the slot's labels, the text, whole or the cut's stored form, and the calls, a row of the table read back."""

    return {
        "role": labels.role,
        "text": text,
        "tool_calls": [
            {"name": name, "arguments": arguments} for name, arguments in calls
        ],
        "kind": labels.kind,
        "provenance": labels.provenance,
    }


def messages_of(trajectory: ReadTrajectory, source: str, where: str) -> list[Document]:
    """The document's steps as the run's messages, the table read the other way: a step with the bench's labels one message, its calls the actions that are no observation, then one message per action carrying an output, under the output's labels.

    A cut output comes back as its stored form. A step without labels is the writer's own, made
    for results alone, and no message.

    Raises:
        RowShapeError: a slot outside its model, an output with no labels, which this writer never leaves, or a cut outside its stored form; by the step's place and kind.
    """

    messages = []
    for step in trajectory.steps:
        what = f"{where} step {step.step_id}"
        labels = slot_of(step.extensions, TurnLabels, what, source)
        actions = step.actions or []
        slots = [
            slot_of(action.extensions, ActionSlot, f"{what} action {index}", source)
            for index, action in enumerate(actions, 1)
        ]
        if labels is not None:
            calls = [
                call_of(action, slot)
                for action, slot in zip(actions, slots, strict=True)
                if action.type not in OBSERVED
            ]
            messages.append(message_document(labels, text_in(step.content), calls))

        for index, (action, slot) in enumerate(zip(actions, slots, strict=True), 1):
            if action.output is None:
                continue

            if slot is None or slot.result is None:
                raise RowShapeError(
                    f"{source}: {what} action {index}: an output with no result labels"
                )

            text = output_text(
                action.output, slot.result, f"{what} action {index}", source
            )
            messages.append(message_document(slot.result, text, []))

    return messages


def run_in(data: bytes, source: str, where: str) -> Run:
    """The run a document of the store was written from: the one root trajectory's slot under the Run's own names, the writer and the companion commit left aside, and its steps as the messages; the scrub is the survey's, applied once and never again.

    Args:
        data: the document's bytes.
        source: the source's name, for a refusal.
        where: the document's place as the caller counts it, for a refusal; never its name.

    Raises:
        RowShapeError: the bytes are no document of the store, by its place and kind: outside the format or its ordering, no bench slot on the trajectory or another writer's, a slot outside its model, or the fields outside the Run's contract.
    """

    root = root_of(document_in(data, source, where), source, where)
    slot = trajectory_slot(root, source, where)
    if slot is None:
        raise RowShapeError(f"{source}: {where} trajectory: no {NAMESPACE} slot")

    if not isinstance(slot.writer, BenchWriter):
        raise RowShapeError(f"{source}: {where} trajectory: not the bench's writer")

    fields = slot.model_dump(exclude={"writer", "companion"})

    return run_named(source, None, **fields, messages=messages_of(root, source, where))

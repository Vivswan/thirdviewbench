"""ATIF v2.0, Harbor's trajectory interchange format, as a trajectories document: one JSON line per record, the header first, a trajectory before its steps, the steps contiguous from the first.

The spec's "Record Ordering and Self-Containment" orders them so, and the reader holds a document
to it: the header's version and type, a trajectory before its steps and a delta trajectory after
its parent, the steps contiguous and ascending from the first, a trajectory with no step excluded
starting at 1, the inherited steps of a delta trajectory supplied by its parent chain, a step
count that is the steps' count, an action id once per trajectory, and a header preview that
agrees with its body record. Each line goes through the contract; a header field the contract
does not know is dropped, as the spec has a reader do, and a record of a type the spec does not
list is skipped.

The one root trajectory reads as turns: a system or user step its text, an agent step the
assistant's text and the calls among its actions, then one tool turn per action that carries an
output, empty included, in the actions' order. An action typed internal or system, the spec's
words for an observation the environment produced with no call behind it, is no call and its
output is a tool turn all the same.

A document that declares another version, an events document, or an event record among the lines
is refused by its place and kind, never by its text: a trajectory is named by its position among
the document's trajectories, never by its stored id. The bench's own slot under NAMESPACE, when a
record carries one, gives a turn back its labels, the role and the kind the step's source cannot
tell apart, and a call its bare-string arguments; a document without the slot reads by the step's
source alone. The reader is strict where the spec lets a reader be lenient: the version exact, a
count a JSON number. For stage 2: turns_of yields a turn's role, text, calls and kind, so
records.turns_of marks every turn recorded; a reader that rebuilds a Run takes the provenance
from the step's TurnLabels, where the slot keeps it.
"""

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel

from thirdviewbench.contracts.atif import (
    INTERNAL,
    NAMESPACE,
    SCHEMA_VERSION,
    TRAJECTORIES,
    Action,
    ActionSlot,
    ContentPart,
    DocumentMeta,
    ExtensionRecord,
    Extensions,
    MetaRecord,
    OutputContentPart,
    PreviewTrajectoryRecord,
    ReadMetaRecord,
    Record,
    SessionRecord,
    Step,
    StepRecord,
    TrajectoryRecord,
    TrajectorySlot,
    TurnLabels,
)
from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.contracts.survey.run import TruncatedText
from thirdviewbench.data.survey.sources.records import (
    Call,
    RowShapeError,
    Turn,
    typed,
)
from thirdviewbench.readers.json_line import (
    JSON_INVALID,
    JsonLineError,
    every_line_of,
    loaded_json,
)
from thirdviewbench.readers.strict_yaml import validated

# The step's author, as ATIF names them, to the turn's role.
ROLES = {"system": "system", "user": "user", "agent": "assistant"}

# The role a tool's output is given as when no slot says otherwise.
TOOL = "tool"

# Each record type a trajectories document admits to its model, the header's included; the event type belongs to an events document and a type outside the six is skipped, as the spec has a reader do.
MODELS: dict[str, type[BaseModel]] = {
    "meta": MetaRecord,
    "session": SessionRecord,
    "trajectory": TrajectoryRecord,
    "step": StepRecord,
    "extension": ExtensionRecord,
}
EVENT = "event"

# The action types the spec gives an observation with no call behind it: no call of the assistant's.
OBSERVED = frozenset({INTERNAL, "system"})

# The problem recorded on a kept run whose trajectory holds no step.
NO_STEPS = "no steps"


@dataclass(frozen=True)
class ReadTrajectory:
    """One trajectory of a document with its steps gathered under it."""

    record: TrajectoryRecord
    steps: list[Step]


@dataclass(frozen=True)
class Document:
    """One trajectories document read whole: the header, the sessions, the trajectories with their steps, the extension records."""

    meta: DocumentMeta
    sessions: list[SessionRecord]
    trajectories: list[ReadTrajectory]
    extensions: list[ExtensionRecord]


def problems_at(what: str, source: str, error: RefusalError) -> str:
    """A contract's refusal as the reader's line: the source, the place and every problem as the renderer writes it, never a value."""

    return f"{source}: {what}: {'; '.join(error.problems())}"


def record_of(raw: object, what: str, source: str) -> Record | None:
    """One line as its record, or None for a record of a type the spec does not list, which a reader skips.

    Raises:
        RowShapeError: the line is no mapping, carries no record type that is text, is an event record, or is outside its record's contract, by its place and kind.
    """

    mapping = typed(raw, dict, what, source)
    kind = mapping.get("type")
    if not isinstance(kind, str):
        raise RowShapeError(f"{source}: {what} has no record type")

    if kind == EVENT:
        raise RowShapeError(
            f"{source}: {what} is an event record in a trajectories document"
        )

    model = MODELS.get(kind)
    if model is None:
        return None

    try:
        return validated(mapping, model)
    except RefusalError as error:
        refuse(RowShapeError(problems_at(what, source, error)))


def header_of(raw: object, what: str, source: str) -> DocumentMeta:
    """Line 1 as the header of a trajectories document, a header field the contract does not know dropped.

    Raises:
        RowShapeError: the line declares a schema_version other than the one the bench reads, a v1 document among them; is not a meta record; or declares an events document.
    """

    mapping = typed(raw, dict, what, source)
    if "schema_version" in mapping and mapping.get("schema_version") != SCHEMA_VERSION:
        raise RowShapeError(
            f"{source}: {what} declares a schema_version other than {SCHEMA_VERSION}"
        )

    if mapping.get("type") != "meta":
        raise RowShapeError(f"{source}: {what} is not a meta record")

    try:
        record = validated(mapping, ReadMetaRecord)
    except RefusalError as error:
        refuse(RowShapeError(problems_at(what, source, error)))

    if record.meta.document_type != TRAJECTORIES:
        raise RowShapeError(
            f"{source}: {what} declares a document type other than {TRAJECTORIES}"
        )

    return record.meta


def disagreeing(preview: BaseModel, body: BaseModel) -> str | None:
    """The first field the preview populates with another value than the body's, by the spec's field name; None when every populated field agrees. The agent compares by its own populated fields."""

    previewed = preview.model_dump(exclude_none=True)
    held = body.model_dump(exclude_none=True)
    for name, value in previewed.items():
        if name == "agent":
            agent = held.get("agent") or {}
            if any(agent.get(key) != inner for key, inner in value.items()):
                return name
            continue

        if held.get(name) != value:
            return name

    return None


@dataclass
class Gathering:
    """The ordering rules applied as the body's records arrive, each trajectory's steps gathered under it: the source and the document's place for a refusal, and what has arrived."""

    source: str
    where: str
    sessions: list[SessionRecord] = field(default_factory=list)
    trajectories: dict[str, ReadTrajectory] = field(default_factory=dict)
    extensions: list[ExtensionRecord] = field(default_factory=list)
    sessions_used: set[str] = field(default_factory=set)

    def refuse(self, what: str, kind: str) -> RowShapeError:
        """The refusal of a line, by its place and the kind."""

        return RowShapeError(f"{self.source}: {what}: {kind}")

    def take(self, record: Record, what: str) -> None:
        """One body record in its place.

        Raises:
            RowShapeError: a second header; a session record after a trajectory carrying its id; what take_trajectory and take_step refuse.
        """

        match record:
            case MetaRecord():
                raise self.refuse(what, "a second meta record")
            case SessionRecord():
                if record.session_id in self.sessions_used:
                    raise self.refuse(
                        what, "a session record after a trajectory carrying its id"
                    )

                self.sessions.append(record)
            case TrajectoryRecord():
                self.take_trajectory(record, what)
            case StepRecord():
                self.take_step(record, what)
            case ExtensionRecord():
                self.extensions.append(record)

    def take_trajectory(self, record: TrajectoryRecord, what: str) -> None:
        """One trajectory record, its id new, its parent earlier when it excludes the parent's steps, its first step 1 otherwise.

        Raises:
            RowShapeError: a trajectory id twice, a delta trajectory before its parent record, or a first step id other than 1 with no step excluded.
        """

        if record.trajectory_id in self.trajectories:
            raise self.refuse(what, "a trajectory id twice")

        body = record.trajectory
        if body.parent_steps_excluded:
            if body.parent_trajectory_id not in self.trajectories:
                raise self.refuse(what, "a delta trajectory before its parent record")
        elif body.first_step_id not in (None, 1):
            raise self.refuse(
                what, "a first step id other than 1 with no step excluded"
            )

        if record.session_id is not None:
            self.sessions_used.add(record.session_id)
        self.trajectories[record.trajectory_id] = ReadTrajectory(record, [])

    def take_step(self, record: StepRecord, what: str) -> None:
        """One step record under its trajectory, contiguous and ascending from the trajectory's first step.

        Raises:
            RowShapeError: no trajectory record precedes it, its session is not its trajectory's, or its id is not the next one.
        """

        trajectory = self.trajectories.get(record.trajectory_id)
        if trajectory is None:
            raise self.refuse(what, "a step before its trajectory record")

        if (
            record.session_id is not None
            and record.session_id != trajectory.record.session_id
        ):
            raise self.refuse(
                what, "a step under another session than its trajectory's"
            )

        first = trajectory.record.trajectory.first_step_id
        expected = (1 if first is None else first) + len(trajectory.steps)
        if record.step.step_id != expected:
            raise self.refuse(what, "a step out of the contiguous ascending order")

        trajectory.steps.append(record.step)

    def inherited(self, trajectory: ReadTrajectory) -> set[int]:
        """The step ids a delta trajectory's parent chain supplies: each parent's own steps, on up while the parent excludes steps itself."""

        ids: set[int] = set()
        parent_id = trajectory.record.trajectory.parent_trajectory_id
        seen: set[str] = set()
        while parent_id in self.trajectories and parent_id not in seen:
            seen.add(parent_id)
            parent = self.trajectories[parent_id]
            ids.update(step.step_id for step in parent.steps)
            if not parent.record.trajectory.parent_steps_excluded:
                break

            parent_id = parent.record.trajectory.parent_trajectory_id

        return ids

    def whole(self, ordinal: int, trajectory: ReadTrajectory) -> None:
        """One trajectory once every line is in: its step count the steps' count, its inherited steps supplied, its action ids once each.

        Raises:
            RowShapeError: a step_count other than the steps' count, an inherited step the parent chain does not supply, or an action id twice, by the trajectory's position.
        """

        what = f"{self.where} trajectory {ordinal}"
        body = trajectory.record.trajectory
        if body.step_count is not None and body.step_count != len(trajectory.steps):
            raise self.refuse(what, "a step_count other than its steps' count")

        first = 1 if body.first_step_id is None else body.first_step_id
        if body.parent_steps_excluded and not set(range(1, first)) <= self.inherited(
            trajectory
        ):
            raise self.refuse(
                what, "an inherited step the parent chain does not supply"
            )

        ids = [
            action.action_id
            for step in trajectory.steps
            for action in step.actions or []
        ]
        if len(ids) != len(set(ids)):
            raise self.refuse(what, "an action id twice")

    def previewed(self, meta: DocumentMeta) -> None:
        """The header's preview agrees with the body: each previewed session and trajectory is in the body, and every field a preview populates is the body record's.

        Raises:
            RowShapeError: a preview of a record the body does not hold, or a previewed field other than the body's, by the preview's position and the field's spec name.
        """

        if meta.manifest is None:
            return

        by_session = {record.session_id: record for record in self.sessions}
        for position, session in enumerate(meta.manifest.sessions or [], 1):
            what = f"{self.where} header session preview {position}"
            held = by_session.get(session.session_id)
            if held is None:
                raise self.refuse(what, "a preview of a session the body does not hold")

            name = disagreeing(session.session, held.session)
            if name is not None:
                raise self.refuse(what, f"a {name} other than its body record's")

        for position, preview in enumerate(meta.manifest.trajectories or [], 1):
            self.previewed_trajectory(preview, position)

    def previewed_trajectory(
        self, preview: PreviewTrajectoryRecord, position: int
    ) -> None:
        """One trajectory preview against its body record.

        Raises:
            RowShapeError: a preview of a trajectory the body does not hold, a session id other than the body record's, or a previewed field other than the body's.
        """

        what = f"{self.where} header trajectory preview {position}"
        held = self.trajectories.get(preview.trajectory_id)
        if held is None:
            raise self.refuse(what, "a preview of a trajectory the body does not hold")

        if (
            preview.session_id is not None
            and preview.session_id != held.record.session_id
        ):
            raise self.refuse(what, "a session_id other than its body record's")

        name = disagreeing(preview.trajectory, held.record.trajectory)
        if name is not None:
            raise self.refuse(what, f"a {name} other than its body record's")

    def document(self, meta: DocumentMeta) -> Document:
        """The document once every line is in, each trajectory held whole and the header's preview held to the body.

        Raises:
            RowShapeError: what whole and previewed refuse.
        """

        for ordinal, trajectory in enumerate(self.trajectories.values(), 1):
            self.whole(ordinal, trajectory)
        self.previewed(meta)

        return Document(
            meta, self.sessions, list(self.trajectories.values()), self.extensions
        )


def document_of(records: Sequence[object], source: str, where: str) -> Document:
    """The parsed records of a trajectories document, read whole under the contract and the ordering rules.

    Args:
        records: the lines, parsed, the header first.
        source: the source, for a refusal.
        where: the document's place as the caller counts it, for a refusal; never its id.

    Raises:
        RowShapeError: no line, a header that is none, or a line outside its record's contract or out of order, by its place and kind.
    """

    if not records:
        raise RowShapeError(f"{source}: {where} has no line")

    meta = header_of(records[0], f"{where} line 1", source)
    gathering = Gathering(source, where)
    for number, raw in enumerate(records[1:], 2):
        record = record_of(raw, f"{where} line {number}", source)
        if record is not None:
            gathering.take(record, f"{where} line {number}")

    return gathering.document(meta)


def document_in(data: bytes, source: str, where: str) -> Document:
    """A trajectories document from its bytes: one JSON value per line through the strict loader, then document_of.

    A file whose first line is no JSON on its own but which parses whole, a pretty-printed single
    document, is read whole so the header check can refuse it by its declared version.

    Raises:
        RowShapeError: a line that is no JSON, by its number and the loader's one kind; or what document_of refuses.
    """

    records: list[object] = []
    for number, line in every_line_of(data):
        try:
            records.append(loaded_json(line))
        except JsonLineError:
            if number == 1:
                records = [whole_document(data, source, where)]
                break

            refuse(RowShapeError(f"{source}: {where} line {number}: {JSON_INVALID}"))

    return document_of(records, source, where)


def whole_document(data: bytes, source: str, where: str) -> object:
    """The file as one JSON value, for a header check over a document not written one record per line.

    Raises:
        RowShapeError: the file is no JSON whole either.
    """

    try:
        return loaded_json(data)
    except JsonLineError:
        refuse(RowShapeError(f"{source}: {where} line 1: {JSON_INVALID}"))


def root_of(document: Document, source: str, where: str) -> ReadTrajectory:
    """The document's one root trajectory, the one with no parent, which the bench reads; its children, subagents and branches, are not read here.

    Raises:
        RowShapeError: no root trajectory, or several.
    """

    roots = [
        trajectory
        for trajectory in document.trajectories
        if trajectory.record.trajectory.parent_trajectory_id is None
    ]
    if len(roots) != 1:
        raise RowShapeError(
            f"{source}: {where} has {len(roots)} root trajectories, not one"
        )

    return roots[0]


def slot_of[Slot: BaseModel](
    extensions: Extensions | None, model: type[Slot], what: str, source: str
) -> Slot | None:
    """The bench's slot under NAMESPACE of a record's extensions, under its model; None when the record carries none.

    Raises:
        RowShapeError: the slot is outside its model, by its place and kind.
    """

    if extensions is None or NAMESPACE not in extensions:
        return None

    try:
        return validated(extensions[NAMESPACE], model)
    except RefusalError as error:
        refuse(RowShapeError(problems_at(f"{what} {NAMESPACE}", source, error)))


def trajectory_slot(
    trajectory: ReadTrajectory, source: str, where: str
) -> TrajectorySlot | None:
    """The bench's slot on the trajectory, None on a document another writer wrote.

    Raises:
        RowShapeError: the slot is outside its model.
    """

    return slot_of(
        trajectory.record.trajectory.extensions,
        TrajectorySlot,
        f"{where} trajectory",
        source,
    )


def text_in(parts: Sequence[ContentPart | OutputContentPart] | None) -> str:
    """The text parts joined, one per line; empty when there is none."""

    return "\n".join(part.text for part in parts or [] if part.text is not None)


def output_text(
    parts: Sequence[OutputContentPart],
    labels: TurnLabels | None,
    what: str,
    source: str,
) -> str | TruncatedText:
    """An action's output as the turn's text: under the bench's own labels a lone data part is a tool output the build cut, read back as the stored form; else the text parts joined, as text_in has them.

    Raises:
        RowShapeError: the data part is outside the stored form, by its place and kind.
    """

    if labels is None or len(parts) != 1 or parts[0].data is None:
        return text_in(parts)

    try:
        return validated(parts[0].data, TruncatedText)
    except RefusalError as error:
        refuse(RowShapeError(problems_at(f"{what} output", source, error)))


def call_of(action: Action, slot: ActionSlot | None) -> Call:
    """The action as the bench's call: its name, and its arguments as the source gave them, the slot's bare string over the object."""

    if slot is not None and slot.arguments is not None:
        return action.name, slot.arguments

    return action.name, action.arguments


def turn(
    role: str,
    text: str | TruncatedText,
    calls: Sequence[Call],
    labels: TurnLabels | None,
) -> Turn:
    """One turn as records.turns_of takes it: with the slot's role and kind when the record carries labels, else the role alone and the kind derived."""

    if labels is None:
        return role, text, calls

    return labels.role, text, calls, labels.kind


def turns_of(trajectory: ReadTrajectory, source: str, where: str) -> Iterator[Turn]:
    """The trajectory's steps as turns in order: a system or user step its text; an agent step the assistant's text and calls; then, for any step, one tool turn per action carrying an output, an empty one included, an omitted one none.

    Yields:
        One turn per step, and one per action with an output.

    Raises:
        RowShapeError: a slot outside its model.
    """

    for step in trajectory.steps:
        what = f"{where} step {step.step_id}"
        labels = slot_of(step.extensions, TurnLabels, what, source)
        actions = step.actions or []
        slots = [
            slot_of(action.extensions, ActionSlot, f"{what} action {index}", source)
            for index, action in enumerate(actions, 1)
        ]
        calls = [
            call_of(action, slot)
            for action, slot in zip(actions, slots, strict=True)
            if action.type not in OBSERVED
        ]
        yield turn(ROLES[step.source], text_in(step.content), calls, labels)

        for index, (action, slot) in enumerate(zip(actions, slots, strict=True), 1):
            if action.output is None:
                continue

            result = None if slot is None else slot.result
            text = output_text(action.output, result, f"{what} action {index}", source)
            yield turn(TOOL, text, [], result)


def step_model(trajectory: ReadTrajectory) -> str | None:
    """The model behind most agent steps: each step's own model name, or the trajectory's session model where a step names none or a blank; None when neither names one."""

    agent = trajectory.record.trajectory.agent.model
    default = "" if agent is None or agent.name is None else agent.name
    counted: Counter[str] = Counter()
    for step in trajectory.steps:
        if step.source != "agent":
            continue

        own = "" if step.model is None or step.model.name is None else step.model.name
        name = own.strip() or default.strip()
        if name:
            counted[name] += 1

    if not counted:
        return None

    return counted.most_common(1)[0][0]

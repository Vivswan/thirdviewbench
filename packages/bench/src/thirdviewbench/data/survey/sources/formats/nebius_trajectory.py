"""The trajectory format a leaderboard's trajectory column ships: its JSON, its prompt and its events in order, read as the survey's messages, with whether the agent closed the run itself."""

import re
from dataclasses import dataclass, field

from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.data.survey.sources.records import (
    Call,
    Row,
    RowShapeError,
    Source,
    Turn,
    nonempty,
    parsed_json,
    rendered,
    required_text,
    run_named,
    turns_of,
    typed,
)

# The prompt event's roles as the survey's. Codex's developer message is its system prompt; any other role goes through as it is.
PROMPT_ROLES = {"system": "system", "developer": "system", "user": "user"}

# Events that are no message: a CLI's bookkeeping, a model call's retry or reconnection notice, and the analysis channel.
NOT_A_MESSAGE = frozenset(
    {
        "attempt_start",
        "attempt_end",
        "background_task",
        "file_change",
        "plan_update",
        "retry",
        "error",
        "assistant_analysis",
    }
)

# Junie's one event per step: an action by name with its outcome, its only record of tool use.
AGENT_STEP = "agent_step"

# The common scaffold's terminal tool.
TERMINAL = "bash_terminal"

# The command that closes a run in the common scaffold, last on its line.
SUBMIT = "submit"

# What separates the commands of one line.
COMMAND_BREAK = re.compile(r"&&|\|\||\||;|\n")

# The resolved column's two values.
RESOLVED = {0: False, 1: True}

# The columns both sets share and the adapters read.
COLUMNS = (
    "trajectory_id",
    "instance_id",
    "repo",
    "programming_language",
    "canonical_model",
    "resolved",
    "trajectory",
)


@dataclass(frozen=True)
class Trajectory:
    """What the survey reads of one trajectory."""

    # The turns, in event order, for the shared role check.
    turns: list[Turn]

    # The agent closed the run itself: a final_message event, or the common scaffold's submit command.
    ended: bool


@dataclass
class Reply:
    """One assistant turn being assembled: its text and the tool calls that follow it."""

    text: str
    calls: list[Call]

    def turn(self) -> Turn:
        """The turn, the assistant's."""

        return ("assistant", self.text, self.calls)


@dataclass
class Assembly:
    """The messages being assembled from the events, with the turn still open and what the stream said last."""

    # The source's name, for a refusal.
    source: str

    # The turns closed so far.
    turns: list[Turn] = field(default_factory=list)

    # The assistant turn still collecting tool calls, None between turns.
    reply: Reply | None = None

    # The assistant said something since the last tool result, so a final_message would repeat it.
    spoke: bool = False

    # The agent closed the run itself: a final_message event, or the common scaffold's submit command.
    ended: bool = False

    # The ids of the submit commands whose tool result is still due: that result is no message.
    closing: set[object] = field(default_factory=set)

    def close_reply(self) -> None:
        """End the open assistant turn, if any."""

        if self.reply is not None:
            self.turns.append(self.reply.turn())
            self.reply = None

    def take_call(self, event: dict[str, object], position: int) -> None:
        """A tool call joins the open turn, or opens one. The submit command closes the run and is kept by no turn."""

        if is_submit(event):
            self.ended = True
            self.closing.add(event.get("tool_call_id"))
            return

        if self.reply is None:
            self.reply = Reply("", [])
        self.reply.calls.append(event_call(event, self.source, position))

    def take_result(self, event: dict[str, object]) -> None:
        """A tool result is a tool message, unless it answers a submit command."""

        self.spoke = False
        call_id = event.get("tool_call_id")
        if call_id in self.closing:
            self.closing.discard(call_id)
            return

        self.turns.append(("tool", result_text(event), []))

    def take_step(self, event: dict[str, object]) -> None:
        """Junie's step: a call by the step's name, then its outcome as the tool's message."""

        self.turns.append(
            ("assistant", "", [(AGENT_STEP, {"name": event_text(event, "name")})])
        )
        self.turns.append(("tool", event_text(event, "content"), []))
        self.spoke = False

    def take(self, raw: object, position: int) -> None:
        """Read one event, the trajectory's `position`-th counted from one, which a refusal names.

        Raises:
            RowShapeError: the event is not a mapping, or its type is one the format does not define, named by the event's position and never its text.
        """

        what = f"event {position}"
        event = typed(raw, dict, what, self.source)
        kind = typed(event.get("type"), str, f"{what}'s type", self.source)
        if kind in NOT_A_MESSAGE:
            return

        if kind == "tool_call":
            self.take_call(event, position)
            return

        self.close_reply()
        if kind == "prompt":
            self.turns.extend(prompt_turns(event, self.source, position))
        elif kind == "assistant_message":
            text = event_text(event, "content")
            self.reply = Reply(text, [])
            self.spoke = text.strip() != ""
        elif kind == "final_message":
            self.ended = True
            if not self.spoke:
                self.reply = Reply(event_text(event, "content"), [])
        elif kind == "tool_result":
            self.take_result(event)
        elif kind == AGENT_STEP:
            self.take_step(event)
        else:
            raise RowShapeError(
                f"{self.source}: {what}: type is one the format does not define"
            )


def rendered_text(value: object) -> str:
    """A content value as the turn's text: empty for null, text as itself, and structured content, a tool's output as a mapping or a list, rendered decoded, so no escape of the adapter's making reaches the scrub."""

    if value is None:
        return ""

    return rendered(value)


def event_text(event: dict[str, object], key: str) -> str:
    """The event's text under the key, empty when the key is absent, as a tool result's content is in the format when its error text or an omission note stands in."""

    return rendered_text(event.get(key))


def result_text(event: dict[str, object]) -> str:
    """A tool result's text: its content, or the error text a failed call carries instead, or nothing when the normalizer omitted it."""

    return event_text(event, "content") or event_text(event, "error")


def is_submit(event: dict[str, object]) -> bool:
    """Whether the tool call is the common scaffold's closing step: its terminal command ends in submit."""

    if event.get("tool") != TERMINAL:
        return False

    command = ""
    inputs = event.get("input")
    if isinstance(inputs, dict):
        command = str(inputs.get("command") or "")

    for piece in reversed(COMMAND_BREAK.split(command)):
        if piece.strip():
            return piece.strip() == SUBMIT

    return False


def event_call(event: dict[str, object], source: str, position: int) -> Call:
    """The tool call as the survey keeps it: the tool's name and its input as the event gives it, a mapping or a command string, None where the event carries none.

    Raises:
        RowShapeError: the tool's name is not text, or blank; the input is neither a mapping, text nor null; each said by the event's position alone, never the row's identifier.
    """

    tool = nonempty(event.get("tool"), f"event {position}: a tool call's tool", source)
    arguments = event.get("input")
    if arguments is not None and not isinstance(arguments, (dict, str)):
        raise RowShapeError(
            f"{source}: event {position}: a tool call's input is {type(arguments).__name__}, not a mapping or text"
        )

    return tool, arguments


def prompt_turns(event: dict[str, object], source: str, position: int) -> list[Turn]:
    """The prompt event's messages as turns, Codex's developer role read as system, no messages at all as none.

    Raises:
        RowShapeError: the messages are neither a list nor null, a message is not a mapping, or a message has no content field, each by the event's position.
    """

    where = f"event {position}: "
    raws = event.get("messages")
    if raws is None:
        raws = []

    turns = []
    for raw in typed(raws, list, f"{where}a prompt's messages", source):
        prompt = typed(raw, dict, f"{where}a prompt message", source)
        if "content" not in prompt:
            raise RowShapeError(
                f"{source}: {where}a prompt message has no content field"
            )

        role = PROMPT_ROLES.get(str(prompt.get("role")), prompt.get("role"))
        turns.append((role, rendered_text(prompt["content"]), []))

    return turns


def read_trajectory(text: str, source: str) -> Trajectory:
    """The trajectory column's JSON as turns, event by event: the prompt's, each assistant message with the tool calls after it, each tool result, and the final message when the agent said nothing since its last result.

    Args:
        text: the trajectory column.
        source: the source's name, for a refusal.

    Returns:
        The turns and whether the agent closed the run.

    Raises:
        ValueError: the column is not the format's JSON, or an event type is one the format does not define, by the event's position and never the row's identifier.
    """

    document = typed(
        parsed_json(text, "trajectory", source), dict, "trajectory", source
    )
    assembly = Assembly(source)
    events = typed(document.get("events"), list, "trajectory.events", source)
    for position, event in enumerate(events, 1):
        assembly.take(event, position)
    assembly.close_reply()

    return Trajectory(assembly.turns, assembly.ended)


def verdict(value: object, source: str) -> bool:
    """The resolved column's value as the survey's verdict.

    Raises:
        RowShapeError: a value other than 0 or 1, named by the field and never the value.
    """

    number = typed(value, int, "resolved", source)
    if number not in RESOLVED:
        raise RowShapeError(f"{source}: resolved is not 0 or 1")

    return RESOLVED[number]


def trajectory_run(row: Row, source: Source) -> Run:
    """The row as a Run of the source: an issue in a repository, the model by its canonical name, the language as the row states it.

    Raises:
        ValueError: a required column is missing or null, a value is not the shape the column states, a role is none the setting allows, or an event is one the format does not define; by the column or the event's position, never the row's id.
    """

    name = source.name
    source_id = required_text(row, "trajectory_id", name)
    trajectory = read_trajectory(required_text(row, "trajectory", name), name)
    resolved = None
    if row.get("resolved") is not None:
        resolved = verdict(row.get("resolved"), name)

    return run_named(
        name,
        None,
        source=name,
        source_id=source_id,
        pillar=source.pillar,
        session_model=required_text(row, "canonical_model", name),
        repository=required_text(row, "repo", name),
        task=required_text(row, "instance_id", name),
        task_kind="issue",
        language=required_text(row, "programming_language", name).lower(),
        verifiable=True,
        resolved=resolved,
        ended=trajectory.ended,
        end_kind="final_report",
        messages=turns_of(trajectory.turns, source.pillar, name),
    )

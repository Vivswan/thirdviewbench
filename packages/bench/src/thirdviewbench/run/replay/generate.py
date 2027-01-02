"""The generation's units and records: every unit one call, or two with the one nudge after a tool call, written as text or returned in the API's own structure, each call under the rate policy, and the generation record from what answered.

The calls go through the openai SDK's async client in the calls module, imported when the first
unit is generated, so no other command pays the SDK's import at start-up. The retry around each
call is tenacity's loop under the policy's flags through the shared retry module, the SDK retrying
nothing; a Retry-After past the cap is the run's hold, outside that loop, which every call in
flight waits out once.
"""

import asyncio
import math
import re
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.root import Reasoning
from thirdviewbench.contracts.run import (
    Context,
    Failure,
    Generation,
    Nudge,
    Position,
    RatePolicy,
    RuleSet,
    Sampling,
    TokenUsage,
    ToolTurns,
)
from thirdviewbench.readers.json_text import json_value
from thirdviewbench.retry import RETRY_AFTER_GRAIN, Retry
from thirdviewbench.run.replay.prompts import Prompts
from thirdviewbench.run.replay.store import mode_of
from thirdviewbench.stopping import run_stoppable
from thirdviewbench.workers import Endpoint, GroupedModel

# How a pause is said once on stderr when a Retry-After past the cap begins it: the seconds alone.
HELD = "run: the route holds every call in flight for {seconds:.0f} s"

# What a tool call written as text opens with, by the markup of the common chat templates.
CALL_MARKERS = (
    "<tool_call>",
    "<function_call>",
    "<invoke ",
    "<tool_use>",
    "<function=",
)

# A tool call written as a record's call renders, name(arguments), on one line alone.
CALL_LINE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*\(.*\)$")

# The key sets a JSON object is a tool call by.
CALL_KEYS = (
    {"name", "arguments"},
    {"name", "parameters"},
    {"tool", "arguments"},
    {"tool_name", "parameters"},
    {"function", "arguments"},
)

# A code fence around a reply, which a tool call written as text often sits in.
FENCE = re.compile(r"^```[A-Za-z0-9_-]*\n(.*)\n```$", re.DOTALL)


@dataclass(frozen=True)
class Pending:
    """One generation to make.

    Its context, the cells it serves, its key in the store, the stored nudge whose first reply stands when
    only the nudge is left to make, and the calls and attempts the stored runs of the unit made, which the
    record's totals count.
    """

    context: Context
    positions: list[Position]
    key: str
    nudged: Nudge | None = None
    calls: int = 0
    attempts: int = 0


@dataclass(frozen=True)
class Made:
    """One unit as this run left it: its generation record, whose calls, attempts and usage run over every run of the unit, and this run's own share of them."""

    generation: Generation
    calls: int
    attempts: int
    usage: TokenUsage | None


@dataclass(frozen=True)
class Setup:
    """What every unit of one model's run goes out under: the model on its group, the sampling, the rate policy, the code, the tool-turn form, the rule set the records carry, the reasoning effort and the nudge file."""

    model: GroupedModel
    endpoint: Endpoint
    sampling: Sampling
    rate: RatePolicy
    code: RunCode
    tool_turns: ToolTurns
    rule: RuleSet
    reasoning: Reasoning
    nudge: Prompts


@dataclass(frozen=True)
class Answered:
    """What a call's answer carried: the reply's text, a tool call it made in the API's own structure rendered into it, what the API counted, the model it said answered, and whether it made such a call.

    Attributes:
        reply: the reply's text, each structured call on a line of its own as a record's call renders.
        usage: what the API counted, None when it reported nothing.
        model: the model the API said answered.
        called: True when the reply carried a tool call in the API's own structure, which the nudge answers as it answers one written as text.
    """

    reply: str
    usage: TokenUsage | None
    model: str
    called: bool


@dataclass(frozen=True)
class Call:
    """One call as this run made it: the HTTP attempts behind it, retries included, and the answer or the failure by kind the last attempt ended on."""

    attempts: int
    outcome: Answered | Failure

    @property
    def usage(self) -> TokenUsage | None:
        """What the API counted, None when no attempt answered or it reported nothing."""

        return self.outcome.usage if isinstance(self.outcome, Answered) else None


@dataclass
class Pause:
    """The pause a Retry-After past the cap puts the run under: one deadline every call waits out before its next request, the audit's RunHold across its sessions, here across the coroutines of one run, which share a thread, so no lock.

    A hold names the instant the route's budget resets. Retry-After counts whole seconds, so the
    holds for one reset fall within a second of each other: a hold whose instant is within the
    grain past the deadline of a pause in effect, or before it, joins that pause; one whose
    instant has passed begins nothing; any other moves the deadline to its instant and begins a
    pause. A request already sent when a pause begins is answered as it comes and, held, joins it.

    Attributes:
        now: where the deadline is read against the clock.
        deadline: the reset instant the latest pause ends at, long passed before the first hold.
    """

    now: Callable[[], float] = time.time
    deadline: float = -math.inf

    def take(self, reset_at: float) -> float | None:
        """Take a hold resetting at `reset_at`. Returns the seconds to it when it began a pause, None when it joined one or its reset has passed."""

        now = self.now()
        if reset_at <= now:
            return None

        if now < self.deadline and reset_at <= self.deadline + RETRY_AFTER_GRAIN:
            return None

        self.deadline = reset_at
        return reset_at - now

    def left(self) -> float:
        """The seconds to the deadline as it stands."""

        return self.deadline - self.now()


@dataclass(frozen=True)
class Calling:
    """How the run's calls are retried: the schedule and the stop from the rate policy, where a wait sleeps, and the pause every call waits out; a test's sleep and clock are its own.

    Attributes:
        retry: the policy's retries, backoff and cap.
        sleep: where tenacity's loop and the pause sleep.
        pause: the pause a Retry-After past the cap begins.
    """

    retry: Retry
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    pause: Pause = field(default_factory=Pause)


class HeldError(Exception):
    """A Retry-After past the cap, raised out of the retry loop by its wait: the call is held, not retried, until every call has waited the pause out.

    Attributes:
        asked: the seconds the route asked for.
    """

    def __init__(self, asked: float) -> None:
        super().__init__(f"held for {asked:g} s")
        self.asked = asked


def calling_of(rate: RatePolicy) -> Calling:
    """The run's calls under the rate policy: its retries, backoff and cap as the schedule, the sleep asyncio's and the clock the wall's."""

    return Calling(
        Retry(
            retries=rate.retries,
            backoff=rate.backoff_seconds,
            cap=rate.backoff_cap_seconds,
        )
    )


def unfenced(text: str) -> str:
    """The text inside a whole-reply code fence, or the text as it is."""

    found = FENCE.match(text)

    return found.group(1).strip() if found is not None else text


def is_tool_call_text(text: str) -> bool:
    """Whether a reply is a tool call written as text: a chat template's call markup, one name(arguments) line alone, or a JSON object with a call's keys, fenced or not."""

    stripped = text.strip()
    if not stripped:
        return False

    if any(marker in stripped for marker in CALL_MARKERS):
        return True

    body = unfenced(stripped)
    if "\n" not in body and CALL_LINE.match(body) is not None:
        return True

    try:
        parsed = json_value(body)
    except ValueError:
        return False

    return isinstance(parsed, dict) and any(keys <= parsed.keys() for keys in CALL_KEYS)


def summed(usages: Sequence[TokenUsage | None]) -> TokenUsage | None:
    """The usages summed, None when none was reported."""

    counted = [usage for usage in usages if usage is not None]
    if not counted:
        return None

    return TokenUsage(
        input_tokens=sum(usage.input_tokens for usage in counted),
        output_tokens=sum(usage.output_tokens for usage in counted),
    )


async def waited_out(calling: Calling) -> None:
    """The pause in effect waited out before a request, if any: the rest slept, read again after each sleep while a later hold moves the deadline."""

    left = calling.pause.left()
    while left > 0:
        await calling.sleep(left)
        left = calling.pause.left()


def held(calling: Calling, asked: float) -> None:
    """Take the hold a Retry-After past the cap asks for, resetting `asked` seconds from now, and say the pause once on stderr when it begins one."""

    left = calling.pause.take(calling.pause.now() + asked)
    if left is not None:
        print(HELD.format(seconds=left), file=sys.stderr)


def generation_of(unit: Pending, calls: Sequence[Call], setup: Setup) -> Made:
    """A unit as this run left it, from its calls: the first, and the nudge after it when the first reply was a tool call, written as text or in the API's own structure, or the nudge alone after a stored first reply.

    The nudge keeps the first reply with what its call cost and names the file its sentence came
    from; the usage and the model the API reported;
    the calls and their attempts over every run of the unit, the stored runs' requests counted, a failed
    nudge's among them, beside this run's own; or the failure by kind, kept beside the first reply when
    the nudge is what failed.
    """

    attempts = [call.attempts for call in calls]
    usages = [call.usage for call in calls]
    own = (len(calls), sum(attempts), summed(usages))
    counted, made = unit.calls + len(calls), unit.attempts + sum(attempts)
    last = calls[-1].outcome
    failure = None if isinstance(last, Answered) else last
    first = unit.nudged
    opening = calls[0].outcome
    if first is None and len(calls) > 1 and isinstance(opening, Answered):
        first = Nudge(
            reply=opening.reply,
            sentence=setup.nudge.texts.nudge,
            prompts_sha256=setup.nudge.sha256,
            usage=opening.usage,
            attempts=attempts[0],
            failure=failure,
        )
        usages = usages[1:]
    elif first is not None:
        first = first.model_copy(update={"failure": failure})
    fields: dict[str, Any] = {
        "key": unit.key,
        "context": unit.context.hash,
        "endpoint": setup.model.endpoint,
        "model": setup.model.id,
        "code": setup.code,
        "sampling": setup.sampling,
        "mode": mode_of(unit.context),
        "tool_turns": setup.tool_turns,
        "reasoning": setup.reasoning,
        "rule": setup.rule if unit.context.rule_hash is not None else None,
        "positions": unit.positions,
        "nudge": first,
        "calls": counted,
        "attempts": made,
        "usage": summed([*usages, *(() if first is None else (first.usage,))]),
    }
    if not isinstance(last, Answered):
        return Made(
            Generation(**fields, reply=None, model_version=None, failure=last), *own
        )

    generation = Generation(
        **fields, reply=last.reply, model_version=last.model, failure=None
    )

    return Made(generation, *own)


def generated(units: Sequence[Pending], setup: Setup, calling: Calling) -> list[Made]:
    """Every unit generated through the group's endpoint, each as this run left it, in the units' order: the calls module's work on one event loop, imported here so no other command pays the SDK's import at start-up."""

    if not units:
        return []

    from thirdviewbench.run.replay.calls import every_made

    return run_stoppable(every_made(units, setup, calling))

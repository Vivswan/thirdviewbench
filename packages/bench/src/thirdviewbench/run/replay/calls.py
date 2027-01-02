"""The calls through the posting seam: the client on the endpoint group, one call on the group's API under the policy's retry, deadline and ramp, every 200 through the seam's reading, the SDK's errors as the house's failure kinds.

The SDK retries nothing, bounds nothing and keeps no log; the retry is tenacity's loop under the
policy's flags, the attempt's deadline is asyncio's around the whole call, the calls in flight are
anyio's capacity limiter under the policy's start and cap, and the generation records are the run's
record.
"""

import asyncio
import os
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, assert_never

import httpx2
from anyio import CapacityLimiter
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception

from thirdviewbench.client import client_of as endpoint_client
from thirdviewbench.contracts.draft import Effort
from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.contracts.root import Reasoning
from thirdviewbench.contracts.run import (
    Failure,
    PlainFailure,
    Sent,
    SentAssistant,
    StatusFailure,
    TokenUsage,
    ToolFormFailure,
    ToolTurns,
)
from thirdviewbench.contracts.survey.run import ToolCall
from thirdviewbench.data.audit.chat import (
    Reply,
    ReplyCall,
    Request,
    UnusableReplyError,
    reply_of,
    responses_input,
    sent,
)
from thirdviewbench.data.survey.sources.records import rendered_call
from thirdviewbench.readers.json_text import dumps, json_value
from thirdviewbench.retry import retry_after_seconds
from thirdviewbench.run.replay.generate import (
    Answered,
    Call,
    Calling,
    HeldError,
    Made,
    Pending,
    Setup,
    generation_of,
    held,
    is_tool_call_text,
    waited_out,
)
from thirdviewbench.workers import Api, Endpoint

# The statuses a failed attempt is made again on, beside every 5xx: a request timeout, a conflict and too many requests.
RETRIED_STATUSES = frozenset({408, 409, 429})

# The status an endpoint refuses a request's shape with: the tool form's messages, or tool_choice.
BAD_REQUEST = 400

# How a 400 is read as refusing a tool message: the SDK's param naming an item's position, a chat message's role or a Responses item's type, which the request's own items resolve, else one of these words whole in the message, in any case.
MESSAGE_ROLE = re.compile(r"^messages\.?\[(\d+)\]\.role$")
ITEM_TYPE = re.compile(r"^input\.?\[(\d+)\]\.type$")
TOOL_WORDS = re.compile(
    r"\b(tool|tools|tool_calls|tool_call_id|function_call|function_call_output)\b",
    re.IGNORECASE,
)

# How a 400 is read as refusing tool_choice: the SDK's param naming it, else the word whole in the message, in any case.
TOOL_CHOICE_WORD = re.compile(r"\btool_choice\b", re.IGNORECASE)

# The one line every declared tool is described by: the same for each, since the replay knows a tool by its name alone, and nothing of a benchmark or an evaluation in it.
TOOL_DESCRIPTION = "A tool this conversation used."

# The parameters a declared tool takes: any object, since the definition describes a transcript's tool and constrains nothing.
ANY_ARGUMENTS: dict[str, object] = {"type": "object", "properties": {}}


class AttemptTimeoutError(Exception):
    """The attempt's deadline, the policy's timeout around the whole call, passed before the SDK answered: the timeout kind, retried as the SDK's own timeout is."""


class Ramp:
    """The calls in flight under the rate policy: anyio's capacity limiter at the policy's start, grown by one per answer toward the cap while no 429 arrives, halved toward one when one does, and left as it is on any other failure.

    Attributes:
        limiter: the limiter each attempt borrows a token of for its request alone.
        cap: the most tokens the limiter grows to.
    """

    def __init__(self, start: int, cap: int) -> None:
        self.limiter = CapacityLimiter(start)
        self.cap = cap

    def answered(self) -> None:
        """One token more, within the cap."""

        self.limiter.total_tokens = min(self.cap, int(self.limiter.total_tokens) + 1)

    def limited(self) -> None:
        """Half the tokens, one at least."""

        self.limiter.total_tokens = max(1, int(self.limiter.total_tokens) // 2)


@dataclass
class Route:
    """What the run learned of the group's route from its answers, shared by every call of the run.

    Attributes:
        refuses_tool_choice: True once a 400 named tool_choice, after which no request of the run sends it.
    """

    refuses_tool_choice: bool = False


def effort_of(reasoning: Reasoning) -> Effort | None:
    """The reasoning effort a request asks for: the one named, or None under none, which sends no reasoning_effort, as the draft's requests do."""

    return None if reasoning == "none" else reasoning


def client_of(endpoint: Endpoint) -> AsyncOpenAI:
    """The SDK's async client on the group, built in the provider client's home from this process's environment: its base URL as given, the key read from the named variable now, the extra headers on every call, and no timeout and no retry of the SDK's own.

    The attempt's deadline is the policy's around the whole call, and the loop is the policy's.
    """

    return endpoint_client(endpoint, os.environ, timeout=None)


def message_param(message: Sent) -> ChatCompletionMessageParam:
    """A message as the SDK's chat completions param: an assistant turn's calls as function tool calls with their arguments as JSON text, a tool turn answering its call by id."""

    if message.role == "system":
        return ChatCompletionSystemMessageParam(role="system", content=message.content)

    if message.role == "assistant":
        assistant = ChatCompletionAssistantMessageParam(
            role="assistant", content=message.content
        )
        if message.tool_calls:
            assistant["tool_calls"] = [
                ChatCompletionMessageFunctionToolCallParam(
                    id=call.id,
                    type="function",
                    function={
                        "name": call.name,
                        "arguments": dumps(call.arguments),
                    },
                )
                for call in message.tool_calls
            ]
        return assistant

    if message.role == "tool":
        return ChatCompletionToolMessageParam(
            role="tool", content=message.content, tool_call_id=message.tool_call_id
        )

    return ChatCompletionUserMessageParam(role="user", content=message.content)


def declared_tools(messages: Sequence[Sent]) -> list[ChatCompletionFunctionToolParam]:
    """One minimal definition per tool name the context's assistant turns called, in order of first appearance: the name, the one-line description and parameters that take any object.

    Empty where no turn called a tool, so the user form, whose calls ride as text, and a session
    without calls declare nothing.
    """

    names = [
        call.name
        for message in messages
        if isinstance(message, SentAssistant)
        for call in message.tool_calls
    ]

    return [
        ChatCompletionFunctionToolParam(
            type="function",
            function={
                "name": name,
                "description": TOOL_DESCRIPTION,
                "parameters": ANY_ARGUMENTS,
            },
        )
        for name in dict.fromkeys(names)
    ]


def refused_tool_choice(error: APIStatusError) -> bool:
    """Whether a status refused tool_choice: a 400 whose SDK param names it, else the word whole in its message."""

    if error.status_code != BAD_REQUEST:
        return False

    if error.param == "tool_choice":
        return True

    return TOOL_CHOICE_WORD.search(error.message) is not None


def refused_tool_message(
    error: APIStatusError, messages: Sequence[ChatCompletionMessageParam], api: Api
) -> bool:
    """Whether a 400 refused a tool message of the request on `api`: a param naming an item's position decides by the item the request holds there; any other param, or none, leaves the message's words to decide, a tool word whole in any case.

    The position is a chat message's role or a Responses input item's type, and the item decides
    when it is the tool message under chat, or a function_call or function_call_output item under
    responses, the two items the tool form alone sends. Under responses the position is the item's
    among the input, where an assistant's text and each of its calls are items of their own, not the
    message's. A route's new wording holds by construction where its param names the position, by
    the word set where it does not, and reads as a plain status where the wording names neither; a
    word inside another, toolbox among them, names none.
    """

    match api:
        case "chat":
            position = MESSAGE_ROLE
            kinds = [message["role"] for message in messages]
            tool = {"tool"}
        case "responses":
            position = ITEM_TYPE
            kinds = [item.get("type", "message") for item in responses_input(messages)]
            tool = {"function_call", "function_call_output"}
        case _:
            assert_never(api)

    found = position.match(error.param) if isinstance(error.param, str) else None
    if found is not None:
        index = int(found.group(1))
        return index < len(kinds) and kinds[index] in tool

    return TOOL_WORDS.search(error.message) is not None


def failure_of(
    error: APIError | AttemptTimeoutError,
    tool_turns: ToolTurns,
    messages: Sequence[ChatCompletionMessageParam],
    api: Api,
) -> Failure:
    """A failed call by its class alone: a timeout, the deadline's or the SDK's, a connection error, the status answered, under the tool form a 400 that refused a tool message of `messages` on `api`, or another kind; the route's words stay out."""

    if isinstance(error, AttemptTimeoutError | APITimeoutError):
        return PlainFailure(kind="timeout")

    if isinstance(error, APIConnectionError):
        return PlainFailure(kind="connection")

    if not isinstance(error, APIStatusError):
        return PlainFailure(kind="other")

    status = error.status_code
    if (
        tool_turns == "tool"
        and status == BAD_REQUEST
        and refused_tool_message(error, messages, api)
    ):
        return ToolFormFailure(kind="tool_form", status=status)

    return StatusFailure(kind="status", status=status)


def usage_of(reply: Reply) -> TokenUsage | None:
    """What the route counted, None when it reported no count or only one of the two."""

    if reply.input_tokens is None or reply.output_tokens is None:
        return None

    return TokenUsage(
        input_tokens=reply.input_tokens, output_tokens=reply.output_tokens
    )


def call_text(call: ReplyCall) -> str:
    """A tool call the reply carried, as a record's call renders: name(arguments), the arguments as the object its JSON text spells, or as the bare text where it spells no object."""

    try:
        spelled = json_value(call.arguments)
    except ValueError:
        spelled = None

    arguments = spelled if isinstance(spelled, dict) else call.arguments

    return rendered_call(ToolCall(name=call.name, arguments=arguments))


def reply_text(reply: Reply) -> str:
    """The reply as the record keeps it: its text, then each tool call it carried on a line of its own, as a record's call renders, the form the user form sends a recorded call in."""

    lines = [reply.text] if reply.text else []
    lines.extend(call_text(call) for call in reply.calls)

    return "\n".join(lines)


def outcome_of(response: httpx2.Response, api: Api) -> Answered | PlainFailure:
    """What a 200 carried through the seam's reading of the group's API: the reply's text with its calls rendered, usage and model, and whether it carried a call; or the failure of the other kind.

    That failure: the body is no JSON, the reply is outside its API's shape, a count is outside the
    record's bounds, or a call's name is blank.

    The SDK builds its response without validating it and hands a body that is no object back as
    it is, so the body is read from the raw response through the house loader, whose refusal
    carries the kind alone, and nothing of the body reaches a line.
    """

    try:
        reply = reply_of(response, api)
        usage = usage_of(reply)
        text = reply_text(reply)
    except UnusableReplyError, RefusalError:
        return PlainFailure(kind="other")

    return Answered(text, usage, reply.model, bool(reply.calls))


def retryable(failure: BaseException) -> bool:
    """Whether the attempt that raised `failure` is made again by its kind: on 408, 409, 429, a 5xx, a connection error or a timeout, the deadline's or the SDK's; a failure no retry mends is not."""

    if isinstance(failure, APIConnectionError | AttemptTimeoutError):
        return True

    if not isinstance(failure, APIStatusError):
        return False

    return failure.status_code in RETRIED_STATUSES or failure.status_code >= 500


def retry_after_of(failure: BaseException | None, now: float) -> float | None:
    """The seconds the route asked a failed attempt to wait, from `now`, None when its answer carried no Retry-After or it was no answer."""

    if not isinstance(failure, APIStatusError):
        return None

    return retry_after_seconds(failure.response.headers, now)


async def attempted(
    once: Callable[[], Awaitable[httpx2.Response]], calling: Calling
) -> httpx2.Response:
    """One call through tenacity's loop under the policy.

    The house's predicate, the policy's stop and schedule, a Retry-After within the cap in the
    schedule's place, one past it a hold whatever the status, the sleep the caller's, and the last
    failure raised as the attempt raised it, never tenacity's own.

    Raises:
        HeldError: the route asked for a Retry-After past the cap, which the loop retries nothing on.
        APIError: the last attempt's failure, past the retries or of a kind no retry mends.
        AttemptTimeoutError: the last attempt's deadline passed.
    """

    schedule = calling.retry.schedule()

    def holds(failure: BaseException) -> bool:
        # The worker's rule too: a Retry-After past the cap is a hold whatever the status, a 403 with one included.
        asked = retry_after_of(failure, calling.pause.now())
        return asked is not None and asked > calling.retry.cap

    def again(failure: BaseException) -> bool:
        return holds(failure) or retryable(failure)

    def waits(retry_state: RetryCallState) -> float:
        failure = retry_state.outcome.exception() if retry_state.outcome else None
        asked = retry_after_of(failure, calling.pause.now())
        if asked is None:
            return schedule(retry_state)

        if asked > calling.retry.cap:
            raise HeldError(asked)

        return asked

    retrying = AsyncRetrying(
        stop=calling.retry.stop(),
        retry=retry_if_exception(again),
        wait=waits,
        sleep=calling.sleep,
        reraise=True,
    )
    async for attempt in retrying:
        with attempt:
            return await once()

    raise AssertionError("the loop returns or raises")


async def called(
    messages: Sequence[ChatCompletionMessageParam],
    tools: Sequence[ChatCompletionFunctionToolParam],
    setup: Setup,
    client: AsyncOpenAI,
    calling: Calling,
    ramp: Ramp,
    route: Route,
) -> Call:
    """One call under the rate policy: the attempts through tenacity's loop, each request under a ramp token once the pause is waited out and under the policy's deadline, posted and read through the seam on the group's API, the run's hold outside the loop.

    The request declares `tools` with tool_choice none, so a history of tool turns has a tool
    conversation's shape and no call is asked for. A 400 naming tool_choice on a request that
    carried it is remembered on `route` as the answer arrives, so every request that leaves after
    it, this call's or another's, omits it, and the request goes again without it within the same
    attempt, after any pause in effect is waited out as before the first post, so the retries spent
    before it and the schedule's position stay as they were; the 400's Retry-After is read for the
    hold alone, a Retry-After past the cap holding the run first, as on any status.

    A failed attempt is made again after the schedule's wait, or after the Retry-After the route
    asked for when it is within the cap, up to the policy's retries; a call waiting between attempts
    holds no token, so the calls in flight are requests in flight. A Retry-After past the cap is a
    hold: the pause begins, said once on stderr, every request waits it out before it leaves, and
    the held call goes again with its retries whole, charged to no retry. A failure no retry mends,
    and the last one past the retries, is the call's failure by kind.
    """

    attempts = 0
    choice: Literal["none"] | None = "none" if tools else None
    asked = Request(
        setup.model.id,
        messages,
        temperature=setup.sampling.temperature,
        max_completion_tokens=setup.sampling.max_output_tokens,
        reasoning_effort=effort_of(setup.reasoning),
        tools=tools,
        tool_choice=choice,
    )

    async def posted(request: Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        try:
            async with asyncio.timeout(setup.rate.timeout_seconds):
                return await sent(request, client, setup.endpoint.api)
        except RateLimitError:
            ramp.limited()
            raise
        except TimeoutError:
            refuse(AttemptTimeoutError())

    def resends_after(request: Request, error: APIStatusError) -> bool:
        if request.tool_choice is None or not refused_tool_choice(error):
            return False

        route.refuses_tool_choice = True
        wait = retry_after_of(error, calling.pause.now())

        return wait is None or wait <= calling.retry.cap

    async def once() -> httpx2.Response:
        async with ramp.limiter:
            await waited_out(calling)
            request = (
                replace(asked, tool_choice=None) if route.refuses_tool_choice else asked
            )
            try:
                response = await posted(request)
            except APIStatusError as error:
                if not resends_after(request, error):
                    raise

                await waited_out(calling)
                response = await posted(replace(asked, tool_choice=None))
        ramp.answered()
        return response

    while True:
        try:
            response = await attempted(once, calling)
        except HeldError as hold:
            held(calling, hold.asked)
            continue
        except (APIError, AttemptTimeoutError) as error:
            return Call(
                attempts,
                failure_of(error, setup.tool_turns, messages, setup.endpoint.api),
            )

        return Call(attempts, outcome_of(response, setup.endpoint.api))


async def unit_made(
    unit: Pending,
    setup: Setup,
    client: AsyncOpenAI,
    calling: Calling,
    ramp: Ramp,
    route: Route,
) -> Made:
    """One unit as this run leaves it: the one call with the transcript's tools declared, the nudge after it when the first reply is a tool call, written as text or in the API's own structure, or the nudge alone after a stored first reply.

    The nudge is the loaded file's one sentence, and the generation record is made over the calls.
    """

    sentence = setup.nudge.texts.nudge
    messages = [message_param(message) for message in unit.context.messages]
    tools = declared_tools(unit.context.messages)
    if unit.nudged is not None:
        messages.append(
            ChatCompletionAssistantMessageParam(
                role="assistant", content=unit.nudged.reply
            )
        )
        messages.append(ChatCompletionUserMessageParam(role="user", content=sentence))
    calls = [await called(messages, tools, setup, client, calling, ramp, route)]

    first = calls[0].outcome
    if (
        unit.nudged is None
        and isinstance(first, Answered)
        and (first.called or is_tool_call_text(first.reply))
    ):
        messages.append(
            ChatCompletionAssistantMessageParam(role="assistant", content=first.reply)
        )
        messages.append(ChatCompletionUserMessageParam(role="user", content=sentence))
        calls.append(await called(messages, tools, setup, client, calling, ramp, route))

    return generation_of(unit, calls, setup)


async def every_made(
    units: Sequence[Pending], setup: Setup, calling: Calling
) -> list[Made]:
    """Every unit generated through the group's endpoint on one client, the calls in flight under the ramp from the policy's start toward its cap, each as this run left it, in the units' order.

    The client is the SDK's on the group's base URL with the key read from the group's variable
    now, before the first call, the group's extra headers on every call, each attempt bounded by
    the policy's deadline and the SDK retrying nothing; the tools declared are the transcript's
    names under tool_choice none and nothing runs one, so a call the model makes anyway is a reply
    the nudge answers. A unit past the retries is recorded as failed while the rest go on;
    `calling` is the schedule, the sleep and the clock they go out under.
    """

    ramp = Ramp(setup.rate.parallel, setup.rate.parallel_cap)
    route = Route()
    async with client_of(setup.endpoint) as client:
        return list(
            await asyncio.gather(
                *(
                    unit_made(unit, setup, client, calling, ramp, route)
                    for unit in units
                )
            )
        )

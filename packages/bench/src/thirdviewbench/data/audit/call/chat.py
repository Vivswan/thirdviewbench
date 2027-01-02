"""The posting seam: one call on an endpoint group through the openai SDK, on chat completions or the Responses API by the group's --api, which the classify, draft and replay calls build on, and the embed call through the retry loop under it.

A request is one body in the chat route's names, posted to /chat/completions as given on a chat
group and as the Responses API's input through the SDK's responses.create on a responses group.
A message that says nothing, no words and no tool call made or answered, is left out as the
request is made, before either route: a provider may refuse it (gemini's 400 on an empty
content), and no model reads anything off it. The reply is read the same on both, the text from
the first choice's content on chat and from the SDK's own output_text on responses, the model
and the usage beside it, and each caller parses that text its own way. The retry settings, a
Retry-After past the cap a hold for the caller to wait out, the house's refusal kinds and the
windows the requests are answered in, the records in request order, are one on both routes.
"""

import asyncio
import re
import textwrap
import threading
from collections import Counter, deque
from collections.abc import (
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from functools import partial
from http import HTTPStatus
from typing import Literal, NewType, assert_never, get_args

import httpx2
from markdown_it import MarkdownIt
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    Omit,
    omit,
)
from openai.types.chat import (
    ChatCompletionContentPartParam,
    ChatCompletionContentPartTextParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageParam,
)
from openai.types.chat.chat_completion_assistant_message_param import (
    ContentArrayOfContentPart,
)
from openai.types.responses import (
    EasyInputMessageParam,
    FunctionToolParam,
    Response,
    ResponseFunctionToolCall,
    ResponseFunctionToolCallParam,
    ResponseInputContentParam,
    ResponseInputImageParam,
    ResponseInputItemParam,
    ResponseInputParam,
    ResponseInputTextParam,
)
from openai.types.responses.response_input_param import FunctionCallOutput
from openai.types.responses.response_output_message import Content
from openai.types.shared_params import Reasoning
from pydantic import ValidationError
from tenacity import AsyncRetrying, RetryCallState
from tenacity.retry import retry_base

from thirdviewbench.client import WINDOW_HALT, HaltedError
from thirdviewbench.contracts.classify import Failure, FailureKind, FailureWords, Hold
from thirdviewbench.contracts.continuations import (
    NONE_REPORTED,
    OUTSIDE_COUNT,
    CountAbsence,
    UsageCount,
)
from thirdviewbench.contracts.draft import Effort
from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.data.audit.call.retry import Clock, RunnerRefusalError
from thirdviewbench.readers.json_text import (
    MALFORMED,
    NESTED,
    JSONDecodeError,
    JSONTextError,
    json_value,
)
from thirdviewbench.readers.needles import Needles, met
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.retry import FullJitter, Retry, retry_after_seconds
from thirdviewbench.stopping import retrieved
from thirdviewbench.workers import LONE_SURROGATE, Api, Endpoint

# The chat route, posted by its path under the base URL as given; the responses route is the SDK's own.
ROUTE = "/chat/completions"

# The kinds a retried call is counted under, in the order the flags' help names them: the two statuses by their figure, every 5xx as one, and the transport's two by their own names.
RetriedKind = Literal["429", "408", "5xx", "connection", "timeout"]
RETRIED_KINDS: tuple[RetriedKind, ...] = get_args(RetriedKind)

# The statuses retried beside every 5xx, too many requests and the request timeout, each with the kind its retried calls are counted under: the set that admits a retry is this mapping's keys, so a status cannot join it without its kind.
RETRIED_STATUS_KINDS: dict[int, RetriedKind] = {
    HTTPStatus.TOO_MANY_REQUESTS: "429",
    HTTPStatus.REQUEST_TIMEOUT: "408",
}
RETRIED_STATUSES = frozenset(RETRIED_STATUS_KINDS)

# The CommonMark parser the fence repair reads the reply with: the renderer's own family, so the block unwrapped is the block the human saw.
COMMONMARK = MarkdownIt("commonmark")

# What a reply's reading can raise past its own refusals, each the failed record in the outside-shape words:
# the loader's refusal and any other ValueError, a nesting past the reader's recursion limit,
# a TypeError or an ArithmeticError in a schema check or a normalization, and pydantic's ValidationError.
READING_FAULTS = (
    ValueError,
    RecursionError,
    TypeError,
    ArithmeticError,
    ValidationError,
)

# The fixed words a failure carries, the contract's own, by what the call met.
STATUS_WORDS: FailureWords = "the route answered with an HTTP status"
CONNECTION_WORDS: FailureWords = "the connection failed"
TIMEOUT_WORDS: FailureWords = "the call timed out"
EMPTY_BODY: FailureWords = "the route answered with an empty body"
BODY_NOT_JSON: FailureWords = "the route answered with a body that is not JSON"
OUTSIDE_SHAPE: FailureWords = "the route answered outside its shape"
NO_CHOICES: FailureWords = "the reply has no choices"
NO_TEXT: FailureWords = "the reply has no text"
REPLY_NOT_JSON: FailureWords = "the reply is not JSON"
OUTSIDE_SCHEMA: FailureWords = "the reply is outside its schema"
ILL_FORMED: FailureWords = "the reply carries an ill-formed string, a lone surrogate"
FAILS_SCHEMA: FailureWords = "the answers fail the schema"

# The most characters a failure keeps of the route's own error line, room for a provider's sentence about the request and never a body; a longer line is cut at a word, or through a token with no word break, with CUT after it.
SAID_WIDTH = 200
CUT = "..."

# A control sequence in a line the route wrote, made one space whole, never the ESC byte alone, which leaves the sequence's letters glued to the word after it. ECMA-48's grammar, 7-bit and 8-bit:
# a CSI sequence, ESC [ or its C1 byte with the parameter and intermediate bytes and the final byte; a control string,
# DCS, SOS, OSC, PM or APC by ESC or its C1 byte, to its ST (ESC \ or the C1 byte) or BEL; any other ESC with
# intermediate bytes and a final byte.
# The grammar is written by hand under the library rule, with this case from a probe of 2027-01-02 over the pins' forms: the 7-bit CSI,
# a word-adjacent CSI, the 8-bit CSI, OSC to BEL, OSC to ST, OSC under the 8-bit ST, DCS, SOS, PM and APC to ST, the 8-bit DCS, an
# unterminated CSI at the end and before a space. What each candidate left behind, per version:
#   re 2.2.1 (the stdlib) and regex 2027.1.1: the same output on every form, so re stands;
#   strip-ansi 0.1.1: the 7-bit CSI removed and every other form left whole (the 8-bit CSI, every control string, the 8-bit DCS, the
#     unterminated CSI), the words glued (`userXdenied`);
#   rich 15.0.0, Text.from_ansi().plain: the 7-bit CSI, OSC to ST and a two-byte escape removed; every control string's payload kept as
#     text (`8;;http://x`, `1$q`, `sos`, `pm`, `apc`), the 8-bit forms left whole, the word after an unterminated CSI swallowed, the
#     words glued; its strip_control_codes removes C0 bytes alone;
#   ansiparser 1.3.2 (the registry's name; `ansiparse` is not in it), new_screen().put().parse().to_formatted_string(): the 7-bit CSI
#     removed and every other form left whole, the word after an unterminated CSI swallowed, the words glued.
# No candidate covers the control strings, the 8-bit forms or the separator the check below needs, so none is taken.
ESCAPE_SEQUENCE = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    r"|(?:\x1b[PX\]^_]|[\x90\x98\x9d\x9e\x9f])[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)"
    r"|\x1b[ -/]*[0-~]"
)

# A stop word as a route writes one, finish_reason on chat and the status or the incomplete reason on responses: one short token, so a line carries a word of the route's own set and never a text.
STOP_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}")

# The two texts of the route's own a line may carry: what the route said of the request, scrubbed()'s, and its stop word, stop_word()'s.
# Each is made by that one function alone, which the tune census holds it to, and held by withheld() to the needles and
# the configured credentials before it leaves.
ErrorLine = NewType("ErrorLine", str)
StopReason = NewType("StopReason", str)


@dataclass(frozen=True)
class Posting:
    """How one run posts to the route.

    Attributes:
        model: the model asked for, as its endpoint knows it.
        endpoint: the endpoint group's flags, its API among them, the key and the headers read from the environment at the first call.
        retry: the retry settings: how many calls after the first, and the wait's schedule.
        clock: where the waits are slept and the reset instants read.
        stop: set once the run wants nothing more, which ends a wait early.
        needles: the needle file's entries a text kept of the route's is held against, None for no file.
    """

    model: str
    endpoint: Endpoint
    retry: Retry
    clock: Clock
    stop: threading.Event
    needles: Needles | None = None


def has_words(content: object) -> bool:
    """Whether a message's content says anything: a string with a character that is no whitespace, or a parts list, content as given; None and whitespace alone say nothing."""

    if isinstance(content, str):
        return content.strip() != ""

    return content is not None


def carried(message: ChatCompletionMessageParam) -> bool:
    """Whether a request carries `message`: it has words, answers a tool call, or makes one; a message that does none says nothing to any model, and a provider may refuse it."""

    if message["role"] == "tool":
        return True

    if message["role"] == "assistant" and message.get("tool_calls"):
        return True

    return has_words(message.get("content"))


@dataclass(frozen=True)
class Request:
    """One call's ask in the chat route's names, which the responses route translates.

    Attributes:
        model: the model asked for, as its endpoint knows it.
        messages: the messages as the SDK's chat completions params, the ones carried() keeps alone, in their order.
        temperature: the sampling temperature, None for the route's default.
        max_completion_tokens: the cap on the reply's tokens, None for the route's default.
        reasoning_effort: the reasoning effort asked for, None for none.
        tools: the tools declared, as the chat route's function definitions, none by default.
        tool_choice: none, to forbid a call to the declared tools, or None to send no tool_choice.
    """

    model: str
    messages: Sequence[ChatCompletionMessageParam]
    temperature: float | None = None
    max_completion_tokens: int | None = None
    reasoning_effort: Effort | None = None
    tools: Sequence[ChatCompletionFunctionToolParam] = ()
    tool_choice: Literal["none"] | None = None

    def __post_init__(self) -> None:
        """Keep the messages carried() keeps, so a message that says nothing reaches neither route."""

        object.__setattr__(self, "messages", tuple(filter(carried, self.messages)))


@dataclass(frozen=True)
class ReplyCall:
    """A tool call the reply carried in the API's own structure: its name, and its arguments as the JSON text the route gave."""

    name: str
    arguments: str


@dataclass(frozen=True)
class Reply:
    """What the route answered for one request, read the same off either API's envelope.

    Attributes:
        model: the model the route said answered.
        text: the reply's text, empty when the message carries none.
        refusal: the refusal the model wrote, None for none: the chat envelope's refusal field, or the Responses message items' refusal parts joined.
        input_tokens: the input tokens the route counted, None when it reported none.
        output_tokens: the output tokens the route counted, None when it reported none.
        calls: the tool calls the reply carried in the API's own structure, in order, none for a plain reply.
        stop: the route's stop word, the first choice's finish_reason on chat and the incomplete reason else the status on responses, None when it named none or no one token.
    """

    model: str
    text: str
    refusal: str | None
    input_tokens: int | None
    output_tokens: int | None
    calls: tuple[ReplyCall, ...] = ()
    stop: StopReason | None = None


# How one request is handled, given its 1-based position among the requests of the run.
type Handle[Asked, Record] = Callable[[Asked, int], Awaitable[Record]]


@dataclass(frozen=True)
class Replied:
    """The call that succeeded: the route's reply, the calls made, and the retried ones by kind."""

    reply: httpx2.Response
    attempts: int
    retried_by_kind: dict[RetriedKind, int]


@dataclass(frozen=True)
class Failed:
    """The last failure once the attempts were spent, or a status the policy does not retry, the calls made and the retried ones by kind, and what the route said.

    The failed call is not among the retried; the said line is said_of()'s reading of the last
    answer's error message, None when it said nothing.
    """

    failure: Failure
    attempts: int
    retried_by_kind: dict[RetriedKind, int]
    said: ErrorLine | None = None


@dataclass(frozen=True)
class Held:
    """The hold the route asked for past the cap, the calls made, the held one included, and the retried ones by kind, the held one not among them."""

    hold: Hold
    attempts: int
    retried_by_kind: dict[RetriedKind, int]


type Outcome = Replied | Failed | Held


class UnusableReplyError(Exception):
    """A reply the route answered that the call cannot use, by the kind the contract names and the kind's fixed words, which quote nothing of the reply."""

    def __init__(self, kind: FailureKind, words: FailureWords) -> None:
        super().__init__(words)
        self.kind: FailureKind = kind
        self.words: FailureWords = words


class RunStoppedError(Exception):
    """The run stopped before a call or during a wait, or the window halted on a refusal before a request left the client: the request is abandoned, no record is written for it, None stands in its turn, and a stopped run's caller asks it again."""


def json_number(value: float) -> int | float:
    """The value as the record's JSON number: a whole value with no fraction."""

    if value.is_integer():
        return int(value)

    return value


def well_formed(value: object) -> bool:
    """Whether every string in `value`, a key included, is well formed: the JSON reader keeps a lone surrogate the reply's escape spelt, which no UTF-8 sink takes."""

    if isinstance(value, str):
        return LONE_SURROGATE.search(value) is None

    if isinstance(value, dict):
        return all(
            well_formed(key) and well_formed(item) for key, item in value.items()
        )

    if isinstance(value, list):
        return all(well_formed(item) for item in value)

    return True


def failure(
    kind: FailureKind,
    words: str,
    status: int | None = None,
    retry_after: float | None = None,
) -> Failure:
    """The failure a record carries: `kind` with its fixed words, the status figure for the status kind alone, and the route's Retry-After in seconds on a spent status failure whose last answer named one within the cap, for the caller's own retry."""

    return Failure(kind=kind, status=status, retry_after=retry_after, message=words)


def retried_failure(error: BaseException) -> Failure | None:
    """Which failure `error` is when the policy retries it; None for anything else, a 4xx that would fail every attempt alike or a send the client refused under the window's halt."""

    if isinstance(error, APITimeoutError):
        return failure("timeout", TIMEOUT_WORDS)

    if isinstance(error, APIConnectionError):
        return failure("connection", CONNECTION_WORDS)

    if not isinstance(error, APIStatusError):
        return None

    status = error.status_code
    if status < HTTPStatus.INTERNAL_SERVER_ERROR and status not in RETRIED_STATUSES:
        return None

    return failure("status", STATUS_WORDS, status)


def retried_kind(spent: Failure) -> RetriedKind:
    """The kind a retried call is counted under: a status by the mapping that admitted its retry, any other status as 5xx, a connection error or a timeout by its own kind."""

    if spent.status is not None:
        return RETRIED_STATUS_KINDS.get(spent.status, "5xx")

    if spent.kind == "connection":
        return "connection"

    assert spent.kind == "timeout", "the policy retries no other kind"
    return "timeout"


def summed_retries(
    parts: Iterable[Mapping[RetriedKind, int]],
) -> dict[RetriedKind, int]:
    """The retried calls by kind over `parts` summed: the kinds in the flags' order, a kind with no count left out, so the mapping reads the same from one call to a whole source."""

    total = Counter[RetriedKind]()
    for part in parts:
        total.update(part)

    return {kind: total[kind] for kind in RETRIED_KINDS if total[kind]}


def canonical(text: str) -> str:
    """`text` as the one line of printable words every reading of it agrees on; empty when nothing is said.

    Each control sequence becomes one space whole, every other character str.isprintable denies
    one space, then whitespace runs collapse to one space and the ends are stripped: the text
    gains separators and never loses one, so every word boundary the raw line had is kept.
    """

    separated = ESCAPE_SEQUENCE.sub(" ", text)
    spaced = "".join(char if char.isprintable() else " " for char in separated)

    return " ".join(spaced.split())


def cut(text: str) -> str:
    """`text` as it is within SAID_WIDTH, else cut by deletion alone with CUT after the kept head: at a word under the width, or through the first word when that word alone is over it.

    So a key-shaped token keeps its head, and the line never leaves as the mark alone.
    """

    if len(text) <= SAID_WIDTH:
        return text

    short = textwrap.shorten(text, SAID_WIDTH, placeholder=CUT)
    if short != CUT:
        return short

    return text[: SAID_WIDTH - len(CUT)] + CUT


def withheld(
    needles: Needles | None,
    credentials: frozenset[str],
    clean: str,
    forms: Sequence[str],
    carrying: str,
) -> str:
    """The text a maker publishes: `clean` itself when no form of it carries a configured credential or a needle, else `<carrying> <what it carries>` in met()'s words, never the value.

    The forms are the text as the route gave it, canonical and cut, each read through met(), so
    what the cut or the cleaning removed still counts; the credentials are read before the
    needles, under a needle file or none. The replacement passes the same check, and when even
    it carries one, a credential spelled like these words, the text is empty: every text this
    returns passed met(), by construction, and the empty text carries nothing.
    """

    for form in forms:
        hit = met(form, needles, credentials)
        if hit is not None:
            replacement = f"{carrying} {hit.words}"
            return replacement if met(replacement, needles, credentials) is None else ""

    return clean


def scrubbed(
    raw: str, *, needles: Needles | None, credentials: frozenset[str]
) -> ErrorLine:
    """The raw first line of what the route said as the ErrorLine that leaves: its canonical text cut to the width, or `a line carrying <what withheld() met>` over the raw line, the canonical text and the cut.

    The canonical text is where a needle is looked for: control sequences made spaces whole,
    controls spaces, whitespace collapsed, so no rendering can unmake a needle's context (a
    colour code's letters left before an address, a word glued onto an address once the code
    between them is gone) or make a needle later (a run of spaces inside a name collapsed to
    one). The raw line is checked too, the matcher's own reading of a colour code before a
    needle a second net at no cost. The cut deletes from the canonical text alone, and the check
    runs once more on what leaves, since a deletion can open a boundary a glued letter closed.
    This function alone makes an ErrorLine, at one site, its last statement, from the check's
    result alone, so no path returns one unchecked and no transformation runs after the check.
    """

    text = canonical(raw)
    line = cut(text)
    published = withheld(
        needles, credentials, line, (raw, text, line), "a line carrying"
    )

    return ErrorLine(published)


def said_of(
    error: BaseException, *, needles: Needles | None, credentials: frozenset[str]
) -> ErrorLine | None:
    """What the route said about the request in `error`'s answer, as a held line may carry it; None when `error` is no answer of the route or its answer carried no message.

    The first line that says something of the error object's message, or of a plain-text body,
    handed raw to scrubbed(), which makes the ErrorLine or the house form of what withheld()
    met, a credential or a needle. The provider's words are about the request and never its
    content: a size limit, a content rejection or a malformed part, which the status alone
    cannot tell apart.
    """

    if not isinstance(error, APIStatusError):
        return None

    body = error.body
    message = body.get("message") if isinstance(body, dict) else body
    if not isinstance(message, str):
        return None

    said = next((line for line in message.splitlines() if canonical(line)), None)
    if said is None:
        return None

    return scrubbed(said, needles=needles, credentials=credentials)


class HeldError(Exception):
    """A Retry-After past the cap, raised out of the retry loop by the predicate as the failed call is read: the call is held, not retried, for the caller to wait the pause out and ask again, under zero retries too, where no wait would follow."""


def retry_after_of(error: BaseException, now: float) -> float | None:
    """The seconds the route asked a failed call to wait, from `now`, None when its answer carried no Retry-After that reads as a wait or it was no answer."""

    if not isinstance(error, APIStatusError):
        return None

    return retry_after_seconds(error.response.headers, now)


@dataclass(frozen=True)
class Asked:
    """One failed call's reading: the clock as the route answered, and the wait the route asked for, None for none."""

    now: float
    asked: float | None


class Decided(retry_base):
    """Tenacity's retry predicate under the settings, the one reading of the clock per failed call: a Retry-After past the cap is a hold whatever the status, a 403 with one included, else the policy's own kinds are retried.

    The hold is raised here, before tenacity asks the stop, so a run of one attempt holds too.
    The reading is kept by attempt number for the wait, which tenacity asks after the predicate,
    so the two never read the clock apart; the last reading stays for the spent record, which
    carries the route's ask within the cap.

    Attributes:
        retry: the retry settings.
        clock: where the reading is taken.
        stop: tenacity's stop under the settings, asked whether another attempt follows a failed one.
        readings: each failed attempt's reading, by its number, until the wait takes it.
        last: the latest failed attempt's reading, None before the first.
        held: the hold decided, with the calls made, None until one is.
        retried: the calls made again so far, counted by kind.
    """

    def __init__(self, retry: Retry, clock: Clock) -> None:
        self.retry = retry
        self.clock = clock
        self.stop = retry.stop()
        self.readings: dict[int, Asked] = {}
        self.last: Asked | None = None
        self.held: Held | None = None
        self.retried: Counter[RetriedKind] = Counter()

    def __call__(self, retry_state: RetryCallState) -> bool:
        """Whether the attempt is made again: a retried kind waits the schedule, and counts by kind when the stop lets another attempt follow it.

        Raises:
            HeldError: the ask is past the cap, the hold resetting at the reading plus the ask, decided as the failed call is read so a run of one attempt holds too.
        """

        outcome = retry_state.outcome
        if outcome is None or not outcome.failed:
            return False

        error = outcome.exception()
        assert error is not None
        now = self.clock.now()
        reading = Asked(now, retry_after_of(error, now))
        self.readings[retry_state.attempt_number] = reading
        self.last = reading
        if self.holds(reading):
            hold = Hold(reset_at=json_number(reading.now + reading.asked))
            self.held = Held(hold, retry_state.attempt_number, self.retried_by_kind())
            raise HeldError

        spent = retried_failure(error)
        if spent is None:
            return False

        if not self.stop(retry_state):
            self.retried[retried_kind(spent)] += 1

        return True

    def retried_by_kind(self) -> dict[RetriedKind, int]:
        """The calls made again so far, by kind in the flags' order."""

        return summed_retries([self.retried])

    def holds(self, reading: Asked) -> bool:
        """Whether the reading's ask is past the cap."""

        return reading.asked is not None and reading.asked > self.retry.cap

    def asked_last(self) -> float | None:
        """The route's ask on the last failed call, within the cap by construction, None when it named none."""

        return None if self.last is None else self.last.asked

    def wait(self, retry_state: RetryCallState, schedule: FullJitter) -> float:
        """Tenacity's wait after the predicate's reading: the route's Retry-After within the cap in the schedule's place, else the schedule's jittered window."""

        reading = self.readings.pop(retry_state.attempt_number)
        if reading.asked is None:
            return schedule(retry_state)

        return reading.asked


def sleep_of(clock: Clock, stop: threading.Event) -> Callable[[float], Awaitable[None]]:
    """Tenacity's sleep on `clock`, off the event loop so the calls in flight beside it go on; a run stopped during the sleep ends the call."""

    async def slept(seconds: float) -> None:
        await asyncio.to_thread(clock.sleep, seconds, stop)
        if stop.is_set():
            raise RunStoppedError

    return slept


async def with_retries(
    call: Callable[[], Awaitable[httpx2.Response]],
    *,
    posting: Posting,
    credentials: frozenset[str],
) -> Outcome:
    """`call` through tenacity's loop under the posting's retry settings: made again after each failure the policy retries until it succeeds or the attempts are spent, one more than the retries.

    The outcome is the reply, the spent failure, the hold, or a status the policy does not retry
    as the failure, each with every call made and the retried calls by kind; a failure carries
    what the route said in its last answer too, said_of()'s reading under the posting's needles
    and credentials.

    Each wait is the route's Retry-After within the cap in the schedule's place, else the
    schedule's jittered window, slept through the posting's clock off the event loop. A send
    the client refused under the window's halt is no failure of the route: it is not retried,
    and the call ends as a stopped run's does, whether it was the first attempt or a retry whose
    wait ended.

    A Retry-After past the cap is a hold, whatever the status, on the final attempt too and
    under zero retries: the predicate decides it as the failed call is read, before tenacity asks
    the stop. A spent status failure carries the route's Retry-After within the cap, so a caller
    that retries by sends of its own waits the route's ask. The SDK's own retries are off, so no
    second policy stacks under this one.

    Raises:
        APIError: the SDK's own error of a kind the policy neither retries nor reads as a status.
        RunStoppedError: the run stopped before the first call or during a wait, or the window halted on a refusal before an attempt left the client.
    """

    if posting.stop.is_set():
        raise RunStoppedError

    decided = Decided(posting.retry, posting.clock)
    schedule = posting.retry.schedule()
    retrying = AsyncRetrying(
        stop=posting.retry.stop(),
        retry=decided,
        wait=lambda retry_state: decided.wait(retry_state, schedule),
        sleep=sleep_of(posting.clock, posting.stop),
        reraise=True,
    )
    try:
        async for attempt in retrying:
            with attempt:
                return Replied(
                    await call(),
                    attempt.retry_state.attempt_number,
                    decided.retried_by_kind(),
                )
    except HeldError:
        assert decided.held is not None
        return decided.held
    except HaltedError:
        refuse(RunStoppedError())
    except APIError as error:
        attempts = retrying.statistics["attempt_number"]
        said = said_of(error, needles=posting.needles, credentials=credentials)
        spent = retried_failure(error)
        if spent is not None:
            asked_last = decided.asked_last()
            retry_after = None if asked_last is None else json_number(asked_last)
            spent_failure = failure(
                spent.kind, spent.message, spent.status, retry_after
            )
            return Failed(spent_failure, attempts, decided.retried_by_kind(), said)

        if isinstance(error, APIStatusError):
            status_failure = failure("status", STATUS_WORDS, error.status_code)
            return Failed(status_failure, attempts, decided.retried_by_kind(), said)

        raise

    raise AssertionError("the loop returns or raises")


def or_omitted[T](value: T | None) -> T | Omit:
    """A request field as the SDK takes it: the value, or the SDK's omit for None, which leaves the field out of the body so the API's default stands."""

    return omit if value is None else value


def chat_body(request: Request) -> dict[str, object]:
    """The body posted to the chat route for `request`: the model, the messages as given, then temperature, the cap as max_completion_tokens and reasoning_effort when named, the tools and tool_choice when given, nothing else.

    No response_format, which some endpoints reject or ignore.

    The cap goes as max_completion_tokens: the SDK deprecates max_tokens in its favour and calls
    it incompatible with the o-series models.
    """

    body: dict[str, object] = {
        "model": request.model,
        "messages": list(request.messages),
    }
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.max_completion_tokens is not None:
        body["max_completion_tokens"] = request.max_completion_tokens
    if request.reasoning_effort is not None:
        body["reasoning_effort"] = request.reasoning_effort
    if request.tools:
        body["tools"] = list(request.tools)
    if request.tool_choice is not None:
        body["tool_choice"] = request.tool_choice

    return body


def responses_tools(
    tools: Sequence[ChatCompletionFunctionToolParam],
) -> list[FunctionToolParam]:
    """The chat route's function definitions as the Responses API's function tools: the name, the description and the parameters at the tool's top level, strict off, since a definition here describes a transcript's tool and constrains nothing."""

    return [
        FunctionToolParam(
            type="function",
            name=tool["function"]["name"],
            description=tool["function"].get("description"),
            parameters=tool["function"].get("parameters"),
            strict=False,
        )
        for tool in tools
    ]


def text_of(content: str | Iterable[ChatCompletionContentPartTextParam]) -> str:
    """A system or tool message's content as one text: the string as given, or its text parts joined."""

    if isinstance(content, str):
        return content

    return "".join(part["text"] for part in content)


def assistant_text(
    content: str | Iterable[ContentArrayOfContentPart] | None,
) -> str | None:
    """An assistant message's content as one text: the string as given, its text parts joined, or None for none."""

    if content is None or isinstance(content, str):
        return content

    return "".join(part["text"] for part in content if part["type"] == "text")


def input_part(part: ChatCompletionContentPartParam) -> ResponseInputContentParam:
    """A user message's content part as the Responses API's input part: a text part as input_text, an image_url part as input_image with its URL and its detail, auto unless the part names one."""

    if part["type"] == "text":
        return ResponseInputTextParam(type="input_text", text=part["text"])

    if part["type"] == "image_url":
        image = part["image_url"]
        return ResponseInputImageParam(
            type="input_image",
            image_url=image["url"],
            detail=image.get("detail", "auto"),
        )

    raise AssertionError("the callers send text and image_url parts alone")


def input_items(message: ChatCompletionMessageParam) -> list[ResponseInputItemParam]:
    """A chat message as the Responses API's input items: a message item under its role for system, user and assistant, a user's parts translated, a function_call item per assistant tool call after its text, a function_call_output for a tool message."""

    if message["role"] == "tool":
        output = FunctionCallOutput(
            type="function_call_output",
            call_id=message["tool_call_id"],
            output=text_of(message["content"]),
        )
        return [output]

    if message["role"] == "assistant":
        items: list[ResponseInputItemParam] = []
        text = assistant_text(message.get("content"))
        if text is not None:
            items.append(EasyInputMessageParam(role="assistant", content=text))

        for call in message.get("tool_calls", ()):
            if call["type"] != "function":
                raise AssertionError("the callers send function tool calls alone")

            items.append(
                ResponseFunctionToolCallParam(
                    type="function_call",
                    call_id=call["id"],
                    name=call["function"]["name"],
                    arguments=call["function"]["arguments"],
                )
            )

        return items

    if message["role"] == "user":
        content = message["content"]
        if isinstance(content, str):
            return [EasyInputMessageParam(role="user", content=content)]

        parts = [input_part(part) for part in content]
        return [EasyInputMessageParam(role="user", content=parts)]

    if message["role"] == "system":
        return [
            EasyInputMessageParam(role="system", content=text_of(message["content"]))
        ]

    raise AssertionError(
        "the callers send system, user, assistant and tool messages alone"
    )


def responses_input(
    messages: Sequence[ChatCompletionMessageParam],
) -> ResponseInputParam:
    """The messages as the Responses API's input: every message's items, in order."""

    return [item for message in messages for item in input_items(message)]


def reasoning_of(effort: Effort | None) -> Reasoning | None:
    """The Responses API's reasoning field for `effort`, None for none, which sends no reasoning."""

    if effort is None:
        return None

    return Reasoning(effort=effort)


async def sent(request: Request, client: AsyncOpenAI, api: Api) -> httpx2.Response:
    """One call for `request` on the group's API, the raw answer back for the reading.

    On chat the body is posted to ROUTE as chat_body() spells it. On responses the same messages
    go as the Responses API's input through the SDK's responses.create, with the temperature,
    the cap as max_output_tokens, the effort under reasoning, and the tools and tool_choice as
    the API's function tools when given; no text format on either route, since no caller sends a
    response format. A status, a connection error or a timeout is the
    SDK's error on both, which the retries read.
    """

    match api:
        case "chat":
            return await client.post(
                ROUTE, body=chat_body(request), cast_to=httpx2.Response
            )
        case "responses":
            raw = await client.responses.with_raw_response.create(
                model=request.model,
                input=responses_input(request.messages),
                temperature=or_omitted(request.temperature),
                max_output_tokens=or_omitted(request.max_completion_tokens),
                reasoning=or_omitted(reasoning_of(request.reasoning_effort)),
                tools=or_omitted(responses_tools(request.tools) or None),
                tool_choice=or_omitted(request.tool_choice),
            )
            return raw.http_response
        case _:
            assert_never(api)


async def posted(
    request: Request,
    client: AsyncOpenAI,
    posting: Posting,
    *,
    credentials: frozenset[str],
) -> Outcome:
    """The route's reply for `request`, posted on the group's API, or what stands in its place, as with_retries() has them; `credentials` the set opened() read with the client, which a held line is held to.

    Raises:
        RunStoppedError: the run stopped before the first call or during a wait, or the window halted on a refusal before an attempt left the client.
    """

    send = partial(sent, request, client, posting.endpoint.api)

    return await with_retries(send, posting=posting, credentials=credentials)


def unfenced(text: str) -> str:
    """The reply's JSON text: the value of a whole-reply code block, untagged or tagged json, else the reply as it came."""

    blocks = [
        token
        for token in COMMONMARK.parse(text)
        if token.level == 0 and token.nesting != -1
    ]
    if len(blocks) != 1 or blocks[0].type not in ("fence", "code_block"):
        return text

    block = blocks[0]
    lang, _, meta = block.info.strip().partition(" ")
    if (lang and lang != "json") or meta.strip():
        return text

    return block.content


def content_bounds(kind: str) -> tuple[FailureKind, FailureWords]:
    """The failure a reply's content refused by the loader is: malformed JSON is no JSON, a nesting past the bound is outside the route's shape, and a number past the bounds is outside the schema."""

    if kind == MALFORMED:
        return "not_json", REPLY_NOT_JSON

    if kind == NESTED:
        return "outside_schema", OUTSIDE_SHAPE

    return "outside_schema", OUTSIDE_SCHEMA


def body_bounds(kind: str) -> tuple[FailureKind, FailureWords]:
    """The failure a body refused by the loader is: malformed JSON is no JSON, anything else past the bounds is the route answering outside its shape."""

    if kind == MALFORMED:
        return "not_json", BODY_NOT_JSON

    return "outside_schema", OUTSIDE_SHAPE


def loaded(response: httpx2.Response) -> object:
    """The reply the route's answer holds, read through the house loader: an empty body, a body that is not UTF-8 or not JSON, and one past the loader's bounds are each said before any reading of the reply.

    Raises:
        UnusableReplyError: the body is empty, not JSON or past the bounds, by its kind.
    """

    if response.content.strip() == b"":
        raise UnusableReplyError("empty_content", EMPTY_BODY)

    try:
        return json_value(response.content.decode("utf-8"))
    except JSONTextError as error:
        refuse(UnusableReplyError(*body_bounds(error.kind)))
    except JSONDecodeError, UnicodeDecodeError:
        refuse(UnusableReplyError("not_json", BODY_NOT_JSON))


def envelope(reply: object) -> dict[str, object]:
    """The reply as the route shapes it, its envelope checked: an object whose choices are a list, each with a message object.

    Raises:
        UnusableReplyError: the reply is outside the route's shape, in fixed words, never what it holds.
    """

    if not isinstance(reply, dict) or not isinstance(reply.get("choices"), list):
        raise UnusableReplyError("outside_schema", OUTSIDE_SHAPE)

    for choice in reply["choices"]:
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise UnusableReplyError("outside_schema", OUTSIDE_SHAPE)

    return reply


def tokens_of(reply: dict[str, object], field: str) -> int | None:
    """The reply's usage count under `field`, None when it reports none: a JSON integer, or a JSON number with no fraction, which is the same count on the wire.

    Read flat, before anything walks the reply: a count nested past the recursion limit is refused
    here, never walked by the record's checks.

    Raises:
        UnusableReplyError: the count is a bool, a string, a fraction, an array or an object, which fails the answers' schema.
    """

    usage = reply.get("usage")
    if not isinstance(usage, dict):
        return None

    count = usage.get(field)
    if count is None:
        return None

    whole = isinstance(count, int) or (isinstance(count, float) and count.is_integer())
    if isinstance(count, bool) or not whole:
        raise UnusableReplyError("outside_schema", FAILS_SCHEMA)

    return int(count)


def text_or_none(value: object) -> bool:
    """Whether `value` is text or absent, the two shapes a message's content or refusal takes on the wire."""

    return value is None or isinstance(value, str)


def is_function_call(call: object) -> bool:
    """Whether `call` is a function tool call as the chat route spells one: an object whose function holds a text name and text arguments."""

    if not isinstance(call, dict):
        return False

    function = call.get("function")
    if not isinstance(function, dict):
        return False

    return isinstance(function.get("name"), str) and isinstance(
        function.get("arguments"), str
    )


def stop_word(
    value: object, *, needles: Needles | None, credentials: frozenset[str]
) -> StopReason | None:
    """The route's stop word when `value` is one short token of STOP_WORD's shape, None for anything else, absent or not. This function alone makes a StopReason, at one site, its last statement, from the check's result alone.

    A token withheld() meets a credential or a needle in leaves as `withheld for <what it met>`.
    """

    if not isinstance(value, str) or STOP_WORD.fullmatch(value) is None:
        return None

    published = withheld(needles, credentials, value, (value,), "withheld for")

    return StopReason(published)


def responses_stop(
    reply: dict[str, object], *, needles: Needles | None, credentials: frozenset[str]
) -> StopReason | None:
    """The Responses API's stop word: the incomplete reason when the reply names one, else its status, each as stop_word() reads it under the needles and the credentials."""

    details = reply.get("incomplete_details")
    if isinstance(details, dict):
        reason = stop_word(
            details.get("reason"), needles=needles, credentials=credentials
        )
        if reason is not None:
            return reason

    return stop_word(reply.get("status"), needles=needles, credentials=credentials)


def chat_reply(
    reply: object, *, needles: Needles | None, credentials: frozenset[str]
) -> Reply:
    """The reply read off the chat completion's envelope: a first choice whose content and refusal are text or absent, its function tool calls or none, its finish_reason as the stop word under the needles and the credentials, a model name, and the usage.

    An empty refusal is none, so the content beside it stands.

    Raises:
        UnusableReplyError: the reply is outside the route's shape, or has no choices, in fixed words.
    """

    response = envelope(reply)
    input_tokens = tokens_of(response, "prompt_tokens")
    output_tokens = tokens_of(response, "completion_tokens")
    choices = response["choices"]
    assert isinstance(choices, list)
    if not choices:
        raise UnusableReplyError("empty_content", NO_CHOICES)

    message = choices[0]["message"]
    content = message.get("content")
    refusal = message.get("refusal")
    model = response.get("model")
    stop = stop_word(
        choices[0].get("finish_reason"), needles=needles, credentials=credentials
    )
    calls = message.get("tool_calls")
    if calls is None:
        calls = []
    shaped = (
        text_or_none(content)
        and text_or_none(refusal)
        and isinstance(model, str)
        and model != ""
        and isinstance(calls, list)
        and all(is_function_call(call) for call in calls)
    )
    if not shaped:
        raise UnusableReplyError("outside_schema", OUTSIDE_SHAPE)

    return Reply(
        model=model,
        text=content or "",
        refusal=refusal or None,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        calls=tuple(
            ReplyCall(call["function"]["name"], call["function"]["arguments"])
            for call in calls
        ),
        stop=stop,
    )


def checked_parts(response: Response) -> list[Content]:
    """The message items' content parts in order, the house's one shape check over the SDK's constructed output before output_text and the refusal are read off it.

    The SDK constructs an output item or a content part with no type as its first variant with
    type None, and output_text passes such a part over as it passes over a part of another kind;
    a missing type is the route answering outside its shape, refused in the one walk that
    collects the parts.

    Raises:
        UnusableReplyError: an output item or a content part has no type.
    """

    parts: list[Content] = []
    for item in response.output:
        if item.type is None:
            raise UnusableReplyError("outside_schema", OUTSIDE_SHAPE)

        if item.type != "message":
            continue

        for part in item.content:
            if part.type is None:
                raise UnusableReplyError("outside_schema", OUTSIDE_SHAPE)

            parts.append(part)

    return parts


def refusal_of(parts: Sequence[Content]) -> str | None:
    """The refusal the model wrote: the refusal parts among the message parts joined, None for none."""

    refusals = [part.refusal for part in parts if part.type == "refusal"]

    return "".join(refusals) or None


def function_calls(response: Response) -> tuple[ReplyCall, ...]:
    """The function_call items of the output in order, each by its name and its arguments, the two read as text here since the SDK constructed them unvalidated.

    Raises:
        UnusableReplyError: an item whose name or arguments is no text.
    """

    calls: list[ReplyCall] = []
    for item in response.output:
        if not isinstance(item, ResponseFunctionToolCall):
            continue

        name = getattr(item, "name", None)
        arguments = getattr(item, "arguments", None)
        if not isinstance(name, str) or not isinstance(arguments, str):
            raise UnusableReplyError("outside_schema", OUTSIDE_SHAPE)

        calls.append(ReplyCall(name, arguments))

    return tuple(calls)


def responses_reply(
    reply: object, *, needles: Needles | None, credentials: frozenset[str]
) -> Reply:
    """The reply read off the Responses API's envelope through the SDK's own type: its output_text, the refusal parts beside it, its function_call items, its status or incomplete reason as the stop word, a model name, and the usage under the API's names.

    The SDK builds its Response without validating it, as its client does, so an output it cannot
    walk, or one with an item or a part that has no type, or a function_call whose name or
    arguments is no text, is the route answering outside its shape, in fixed words.

    Raises:
        UnusableReplyError: the reply is no object, names no model, or holds an output the SDK cannot walk, one with no type or a function_call with no text name or arguments, in fixed words.
    """

    if not isinstance(reply, dict):
        raise UnusableReplyError("outside_schema", OUTSIDE_SHAPE)

    input_tokens = tokens_of(reply, "input_tokens")
    output_tokens = tokens_of(reply, "output_tokens")
    model = reply.get("model")
    if not isinstance(model, str) or model == "":
        raise UnusableReplyError("outside_schema", OUTSIDE_SHAPE)

    try:
        response = Response.construct(**reply)
        parts = checked_parts(response)
        text = response.output_text
        refusal = refusal_of(parts)
        calls = function_calls(response)
    except TypeError, AttributeError:
        refuse(UnusableReplyError("outside_schema", OUTSIDE_SHAPE))

    return Reply(
        model=model,
        text=text,
        refusal=refusal,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        calls=calls,
        stop=responses_stop(reply, needles=needles, credentials=credentials),
    )


def reply_of(
    response: httpx2.Response,
    api: Api,
    *,
    needles: Needles | None,
    credentials: frozenset[str],
) -> Reply:
    """The route's reply: the body read through the house loader on either API, then its envelope by the API, its stop word held to the needles and the configured credentials, the one reading whose text every caller parses its own way.

    Raises:
        UnusableReplyError: the body is empty, not JSON or past the bounds, or the reply is outside its API's shape, by its kind.
    """

    return reply_read(loaded(response), api, needles=needles, credentials=credentials)


def reply_read(
    reply: object,
    api: Api,
    *,
    needles: Needles | None,
    credentials: frozenset[str],
) -> Reply:
    """The route's reply off its loaded body: its envelope by the API, its stop word held to the needles and the configured credentials, as reply_of reads it once the body is loaded.

    Raises:
        UnusableReplyError: the reply is outside its API's shape, by its kind.
    """

    match api:
        case "chat":
            return chat_reply(reply, needles=needles, credentials=credentials)
        case "responses":
            return responses_reply(reply, needles=needles, credentials=credentials)
        case _:
            assert_never(api)


def counted(reply: object, api: Api) -> int | CountAbsence:
    """The prompt count the loaded reply's usage block reports, held to the report's Count contract through the house's validation and read before any judgment of the reply's shape, so every reply the route returned is measured.

    The count under the contract, a whole number from zero to its upper bound; else why there is
    none, by kind: none reported, for a body that is no object, no usage block or one without
    the field, or a count outside the schema, a usage block that is no object or a count the
    contract refuses (a bool, a string, a fraction, a negative, a count past the bound, an array
    or an object), which unreports the post and aborts nothing.
    """

    if not isinstance(reply, dict):
        return NONE_REPORTED

    usage = reply.get("usage")
    if usage is not None and not isinstance(usage, dict):
        return OUTSIDE_COUNT

    try:
        count = tokens_of(reply, "prompt_tokens" if api == "chat" else "input_tokens")
    except UnusableReplyError:
        return OUTSIDE_COUNT

    if count is None:
        return NONE_REPORTED

    try:
        return validated({"count": count}, UsageCount).count
    except RefusalError:
        return OUTSIDE_COUNT


def failed_words(outcome: Failed) -> str:
    """How a failed request is said: the calls made and the failure by kind, then what the route said when its answer carried a message, never the request."""

    words = f"the route failed the request after {outcome.attempts} call(s): {outcome.failure.by_kind}"
    if outcome.said is None:
        return words

    return f"{words}: {outcome.said}"


def no_text_words(reply: Reply) -> str:
    """NO_TEXT with what the reply held in the text's place, fixed words with figures: its stop word, withheld where it met a credential or a needle, or none, and the block kinds, the tool calls counted and a refusal named, never their text."""

    stop = "no stop word" if reply.stop is None else f"stop {reply.stop}"
    kinds = []
    if reply.calls:
        kinds.append(f"tool calls {len(reply.calls)}")
    if reply.refusal is not None:
        kinds.append("refusal")
    blocks = ", ".join(kinds) if kinds else "none"

    return f"{NO_TEXT} ({stop}; blocks: {blocks})"


async def settled[Record](task: asyncio.Task[Record]) -> Record:
    """The result once `task` settles, the other calls in flight running meanwhile."""

    return await task


async def halting[Request, Record](
    handle: Handle[Request, Record],
    request: Request,
    line: int,
    halt: threading.Event,
) -> Record:
    """`handle`'s record for the request at `line`, run under the window's halt.

    The halt stands in this call's context, where the client's request hook reads it before
    each send; a refusal the handler raises, before or after it awaits, sets the halt in the
    same step of the loop, before the call settles, so no call in the window sends once a
    refusal stands.
    """

    WINDOW_HALT.set(halt)
    try:
        return await handle(request, line)
    except RunnerRefusalError:
        halt.set()
        raise


def windowed[Request, Record](
    runner: asyncio.Runner,
    requests: Iterable[Request],
    handle: Handle[Request, Record],
    window: int,
) -> Iterator[Record | None]:
    """`handle` over each request, up to `window` at once on `runner`'s loop, the records yielded in request order.

    A record already answered goes out before the next request is pulled, so a lazy source sees
    each answer as it comes, and the next request is pulled only while fewer than `window` are
    unanswered. A source that has nothing now is asked again after each answer while any is
    outstanding, since an answer may put a request back, and the run ends once it has nothing and
    nothing is outstanding. A handler that saw the run stop answers nothing: None stands in its
    request's turn, and the records behind it come in theirs, so an answer the run paid for is
    never lost to the stop; the source alone decides what is pulled after it. A handler that
    refused its request answers nothing either: None stands in its turn, and the window halts
    the moment any call in flight has refused, the head's or one behind it, before or after
    its await: no further request is pulled, and the client sends nothing more for the calls in
    flight, whose context carries the halt its request hook reads before each send, so a
    request that already left completes and its answer is kept, while one still to leave, a
    first attempt or a retry whose wait ended, posts nothing and None stands in its turn too.
    Every call in flight comes in its own turn, and the first refusal by position is raised
    once the window has drained, so no answer paid for is lost to it and nothing is posted
    after a refusal. Whatever is in flight when the run ends, by its end, by a stop or by a
    handler's other error, the head included, is retrieved before the loop closes.

    Raises:
        ValueError: `window` is below one.
        RunnerRefusalError: a handler refused its request, raised once the window has drained.
    """

    if window < 1:
        raise ValueError(f"a window is one request or more, not {window}")

    loop = runner.get_loop()
    source = iter(requests)
    in_flight: deque[asyncio.Task[Record]] = deque()
    halt = threading.Event()
    refusal: RunnerRefusalError | None = None
    line = 0
    try:
        while True:
            while (
                not halt.is_set()
                and len(in_flight) < window
                and not (in_flight and in_flight[0].done())
            ):
                request = next(source, None)
                if request is None:
                    break

                line += 1
                in_flight.append(loop.create_task(halting(handle, request, line, halt)))

            if not in_flight:
                break

            head = in_flight[0]
            record: Record | None
            try:
                record = runner.run(settled(head))
            except RunStoppedError:
                record = None
            except RunnerRefusalError as refused:
                refusal = refusal or refused
                record = None

            # Popped once its run returned, so a stop raised out of the run leaves the head to the retrieval.
            in_flight.popleft()
            yield record
    finally:
        # The loop's pending tasks too: the run's own task awaiting the head is one of them.
        retrieved(loop, {*in_flight, *asyncio.all_tasks(loop)})

    if refusal is not None:
        raise refusal


def in_windows[Request, Record](
    requests: Iterable[Request], handle: Handle[Request, Record], window: int
) -> Iterator[Record | None]:
    """`handle` over each request on a loop of its own, up to `window` at once, the records in request order, as windowed() has it; the loop and whatever is left in flight close with the run."""

    with asyncio.Runner() as runner:
        yield from windowed(runner, requests, handle, window)


def with_client[Request, Record](
    client: AsyncOpenAI,
    requests: Iterable[Request],
    handle: Handle[Request, Record],
    window: int,
) -> Iterator[Record | None]:
    """`handle` over each request on a loop of its own, up to `window` at once, the records in request order as windowed() has them, and `client` closed with the run, whatever ends it."""

    with asyncio.Runner() as runner:
        try:
            yield from windowed(runner, requests, handle, window)
        finally:
            runner.run(client.close())

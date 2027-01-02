"""What the tests of the chat route's calls share: a route that answers from canned replies through the SDK client's own transport without a network, recording what the client sent.

Beside it a clock that waits for nothing, and the retry settings with the jitter's pick given.
"""

import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import httpx2

from thirdviewbench.data.audit.call.retry import Clock
from thirdviewbench.retry import Retry

# 09:00:00 on Saturday 3 January 2026, the instant the clock stands at and the dates are read against.
NOW = 1767430800.0


# The jitter's picks: the top of the window, as a random of 1 would give, its bottom, and its middle.
TOP: Callable[[float, float], float] = lambda _low, high: high


BOTTOM: Callable[[float, float], float] = lambda low, _high: low


HALF: Callable[[float, float], float] = lambda low, high: (low + high) / 2


# The route's own defaults, the jitter at the top so every wait is its window.
RETRY = Retry(uniform=TOP)


@dataclass(frozen=True)
class Canned:
    """What the route answers on one call: a file of hand-written replies, with the real route's status and any other header."""

    file: str
    status: int = 200
    headers: Mapping[str, str] = field(default_factory=dict)


# One answer of the route: a canned file, a response a test built, or an exception the transport raises as a connection would.
type Answer = Canned | httpx2.Response | Exception


def response_of(canned: Canned, responses: Path) -> httpx2.Response:
    """The HTTP answer `canned` stands for, its body the file under `responses`."""

    return httpx2.Response(
        canned.status,
        content=(responses / canned.file).read_bytes(),
        headers={"content-type": "application/json", **canned.headers},
    )


@dataclass
class Route:
    """A route answering its calls in order from `answers`, a canned one read under `responses`, a call past the last answered 404, every request as the client sent it kept."""

    answers: list[Answer]
    responses: Path
    sent: list[httpx2.Request] = field(default_factory=list)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        """One call: the next answer, raised when it is an exception."""

        self.sent.append(request)
        if not self.answers:
            return httpx2.Response(404, text="no answer left")

        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer

        if isinstance(answer, Canned):
            return response_of(answer, self.responses)

        return answer

    def client(self) -> httpx2.AsyncClient:
        """The transport's client, for the SDK client to post through."""

        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle))


class StillClock:
    """A clock that waits for nothing: every sleep recorded, the time fixed at NOW, and `on_sleep` run on each sleep, for a test that stops the run inside one."""

    def __init__(
        self, on_sleep: Callable[[threading.Event], None] | None = None
    ) -> None:
        self.sleeps: list[float] = []
        self.on_sleep = on_sleep

    def now(self) -> float:
        """The time, which nothing moves."""

        return NOW

    def sleep(self, seconds: float, stop: threading.Event) -> None:
        """Keep the wait and wait for nothing."""

        self.sleeps.append(seconds)
        if self.on_sleep is not None:
            self.on_sleep(stop)

    def clock(self) -> Clock:
        """This clock as the call takes it."""

        return Clock(now=self.now, sleep=self.sleep)


@dataclass(frozen=True)
class Exchange[Record]:
    """What came of a run through the route: the requests the client sent, the records yielded, and each sleep in seconds."""

    sent: list[httpx2.Request]
    records: list[Record]
    sleeps: list[float]


def body_of(request: httpx2.Request) -> dict[str, object]:
    """The body the client sent, parsed back."""

    parsed: dict[str, object] = json.loads(request.content)

    return parsed


def responses_document(
    text: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    refusal: str | None = None,
) -> dict[str, object]:
    """A Responses API reply as the route answers one: a reasoning item, then a message whose two output_text parts spell `text`, none for an empty text, and a refusal part after them when `refusal` is given.

    Two parts, so a reading that joins them as the SDK's output_text does reads the whole, and
    one taking the first part alone does not.
    """

    cut = len(text) // 2
    content: list[dict[str, object]] = []
    if text:
        content.append({"type": "output_text", "text": text[:cut], "annotations": []})
        content.append({"type": "output_text", "text": text[cut:], "annotations": []})
    if refusal is not None:
        content.append({"type": "refusal", "refusal": refusal})

    return {
        "id": "resp_example",
        "object": "response",
        "created_at": 1767225600,
        "status": "completed",
        "model": model,
        "output": [
            {"type": "reasoning", "id": "rs_example", "summary": []},
            {
                "type": "message",
                "id": "msg_example",
                "role": "assistant",
                "status": "completed",
                "content": content,
            },
        ],
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": input_tokens + output_tokens,
        },
    }

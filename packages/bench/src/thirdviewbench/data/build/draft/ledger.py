"""The paid-call ledger: every call a run makes is one worker stdin line, authorized here before it is written and resolved here once its record is read, so --max-calls and the report's cost are one count.

A send is authorized under one lock, refused once the sends reach the cap, and never taken back;
its record resolves it exactly once with what the route said; a worker run that ends with sends
unresolved resolves them as lost, since the endpoint may have answered any of them. The calls per
model are the sends per model, and the lost ones stand beside them, so a crash's uncertainty shows.
"""

import threading
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from typing import Literal

from thirdviewbench.contracts.draft import Draft
from thirdviewbench.contracts.embed import Embedding
from thirdviewbench.data.build.draft.records import (
    RETRIED_STATUSES,
    SERVER_ERRORS,
    Cost,
    ModelCost,
)

# What a record said of its send: answered, failed in a way worth asking again, failed for good, or held by the route; and lost, for a send whose record never came.
type SendKind = Literal["ok", "retryable", "terminal", "held", "lost"]

# The stages that post to the endpoint, by name: the draft call for the drafters, the draft call for the scorers, and the embed call; the name on every send and in the cap's refusal.
type Worker = Literal["draft", "score", "embed"]

# A record of the draft call or the embed call.
type Posted = Draft | Embedding


class CapError(ValueError):
    """The next send would pass --max-calls: the stage sends nothing more, drains every reply outstanding, and ends on this, every send made counted."""


@dataclass(frozen=True)
class Send:
    """One call authorized: its id, the model as NAME:model, the session, the stage, the worker run within the stage and the attempt of its item, so a retry or a resend is a send of its own."""

    id: int
    model: str
    session: str
    stage: Worker
    run: int
    attempt: int


@dataclass(frozen=True)
class Resolution:
    """What a send came to: its kind, and the tokens its record reported, None where it reported none."""

    kind: SendKind
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass
class Ledger:
    """The run's calls under --max-calls, append-only under one lock: the sends authorized, each resolved at most once.

    Attributes:
        cap: --max-calls, None for no cap.
        sends: every send authorized, in order, never removed.
        resolutions: per send id, what the send came to, once its record was read or its run ended.
        lock: the one lock every operation takes.
    """

    cap: int | None
    sends: list[Send] = field(default_factory=list)
    resolutions: dict[int, Resolution] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def authorize(
        self, model: str, session: str, stage: Worker, run: int, attempt: int
    ) -> int | None:
        """The id of one more send, None when the sends have reached the cap: the one way a line reaches a worker's stdin."""

        with self.lock:
            if self.cap is not None and len(self.sends) >= self.cap:
                return None

            send = Send(len(self.sends) + 1, model, session, stage, run, attempt)
            self.sends.append(send)

            return send.id

    def resolve(self, send_id: int, resolution: Resolution) -> None:
        """Resolve the send exactly once with what its record said, or lost.

        Raises:
            ValueError: the id names no send, or the send was resolved already.
        """

        with self.lock:
            if not 1 <= send_id <= len(self.sends):
                raise ValueError(f"no send {send_id} to resolve")

            if send_id in self.resolutions:
                raise ValueError(f"send {send_id} was resolved already")

            self.resolutions[send_id] = resolution

    def resolve_lost(self, send_ids: Iterable[int]) -> None:
        """Resolve every send given as lost: its worker run ended with no record for it, and the endpoint may have answered any attempt of it."""

        for send_id in list(send_ids):
            self.resolve(send_id, Resolution("lost"))

    @property
    def open(self) -> set[int]:
        """The sends authorized and not yet resolved."""

        with self.lock:
            return {send.id for send in self.sends if send.id not in self.resolutions}

    def counts(self) -> tuple[int, int]:
        """The sends so far and the ones still open, read together under the lock."""

        with self.lock:
            sent = len(self.sends)
            return sent, sent - len(self.resolutions)

    def refusal(self, place: str) -> CapError:
        """The cap's refusal for a send asked at `place`, with the sends made and the ones open."""

        sent, open_now = self.counts()

        return CapError(
            f"the next send would pass --max-calls {self.cap}: {sent} sent, "
            f"{open_now} open, at {place}"
        )

    def cost(self) -> Cost:
        """The cost as the report carries it, per model in the order first sent: the calls are the sends, the lost ones beside them, and each token count summed over the sends whose record reported it."""

        with self.lock:
            models: dict[str, dict[str, int]] = {}
            for send in self.sends:
                totals = models.setdefault(
                    send.model,
                    dict.fromkeys(
                        (
                            "calls",
                            "lost",
                            "input_tokens",
                            "input_reported",
                            "output_tokens",
                            "output_reported",
                        ),
                        0,
                    ),
                )
                totals["calls"] += 1
                resolution = self.resolutions.get(send.id)
                if resolution is None:
                    continue

                if resolution.kind == "lost":
                    totals["lost"] += 1
                if resolution.input_tokens is not None:
                    totals["input_tokens"] += resolution.input_tokens
                    totals["input_reported"] += 1
                if resolution.output_tokens is not None:
                    totals["output_tokens"] += resolution.output_tokens
                    totals["output_reported"] += 1

        return Cost(
            models={model: ModelCost(**totals) for model, totals in models.items()}
        )


def retryable(record: Posted) -> bool:
    """Whether the record's failure is one the policy asks again: a 408, a 429 or a 5xx, a connection error or a timeout."""

    failure = record.failure
    if failure is None:
        return False

    if failure.kind in ("connection", "timeout"):
        return True

    status = failure.status

    return (
        failure.kind == "status"
        and status is not None
        and (status in RETRIED_STATUSES or status >= SERVER_ERRORS)
    )


def resolution_of(record: Posted) -> Resolution:
    """What the record says of its send: held when the route held it, retryable or terminal by its failure, ok when it answered; the tokens as reported, an embedding's output never."""

    output = None if isinstance(record, Embedding) else record.output_tokens
    kind: SendKind = "ok"
    if record.hold is not None:
        kind = "held"
    elif retryable(record):
        kind = "retryable"
    elif record.failure is not None:
        kind = "terminal"

    return Resolution(kind, record.input_tokens, output)


def asked_wait(records: Iterable[Posted]) -> float | None:
    """The longest Retry-After the records' failures carry, in seconds, the route's own ask for the retry that follows; None when none carries one."""

    asked = [
        record.failure.retry_after
        for record in records
        if record.failure is not None and record.failure.retry_after is not None
    ]

    return max(asked, default=None)


def lost_among(ledger: Ledger, send_ids: Collection[int]) -> int:
    """How many of the sends given the ledger holds as lost."""

    return sum(
        1
        for send_id in send_ids
        if ledger.resolutions.get(send_id, Resolution("ok")).kind == "lost"
    )

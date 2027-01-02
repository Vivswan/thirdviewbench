"""The paid-call ledger under a seeded discrete-event simulation driven through the stage's own accounting, against an endpoint that logs every call.

The events: sessions in flight with windows, retryable failures, holds at the cap, calls that
never reach the endpoint, worker deaths mid-window, line refusals and duplicate resolutions.

The world keeps its own books: every line the accounting let out, every call that reached its
endpoint, every send in flight when a worker died, every answer by kind, every duplicate it tried.
The property compares the ledger and the report against the world's books, never the ledger
against itself: what would drift silently is a send refunded or counted twice, a lost send
resolved as something else or left open, a call past the cap, or a duplicate accepted.
"""

import random
import threading
from collections import Counter, deque
from dataclasses import dataclass, field

import pytest
from pydantic import BaseModel

from thirdviewbench.contracts.draft import Draft
from thirdviewbench.data.audit.call.retry import Place
from thirdviewbench.data.build.draft.ledger import Ledger, Resolution, SendKind
from thirdviewbench.data.build.draft.stages import Accounting
from thirdviewbench.workers import GroupedModel

# The seeds the property runs under, each one world: enough to meet every event kind many times, cheap enough for every CI run.
SEEDS = range(500)

# The retries the simulated stage allows per item, the policy's own count.
RETRIES = 2

# The worker's --model, which a line naming no model is charged to, and the model a line of its own names.
FLAG = GroupedModel("example", "m")
OWN = "own-model"
OWN_CHARGED = str(GroupedModel("example", OWN))

# The simulated session's id, a figure of the right shape.
SESSION = "0123456789ab"


class Line(BaseModel):
    """One request of the simulated batch: the model it names, None for the worker's --model."""

    model: str | None = None


@dataclass
class Books:
    """The world's own books, kept beside the ledger and never read from it.

    Attributes:
        sent: per charged model, the lines the accounting let out.
        reached: the calls that reached the endpoint, one entry per call.
        lost: the sends in flight when a worker died, whether or not their call reached the endpoint.
        answered: per kind, the answers the worker wrote back.
        refused_lines: the lines the cap refused, which never went out.
        duplicates: the duplicate resolutions attempted, each expected refused.
    """

    sent: Counter[str] = field(default_factory=Counter)
    reached: list[int] = field(default_factory=list)
    lost: int = 0
    answered: Counter[SendKind] = field(default_factory=Counter)
    refused_lines: int = 0
    duplicates: int = 0


@dataclass
class Worker:
    """One worker process: the sends it holds in flight, in order, each with whether its call reached the endpoint; a crash loses every one of them."""

    window: int
    in_flight: deque[tuple[Place, int, bool]] = field(default_factory=deque)


@dataclass
class Item:
    """One request of a session: how many attempts it made, and whether it ended answered, failed for good, or unanswered when the cap or the retries ran out."""

    attempts: int = 0
    done: bool = False
    failed: bool = False


@dataclass
class World:
    """One seeded run of the simulation: its chance table, its books, and the ledger under test."""

    rng: random.Random
    cap: int | None
    window: int
    p_retryable: float
    p_terminal: float
    p_hold: float
    p_crash: float
    p_refuse: float
    p_unposted: float
    p_duplicate: float
    books: Books = field(default_factory=Books)

    def __post_init__(self) -> None:
        self.ledger = Ledger(self.cap)


def world_of(seed: int) -> World:
    """The world of one seed: a cap or none, a window, and the chances of each event."""

    rng = random.Random(seed)
    cap = None if rng.random() < 0.2 else rng.randint(3, 40)

    return World(
        rng=rng,
        cap=cap,
        window=rng.randint(1, 4),
        p_retryable=rng.uniform(0, 0.4),
        p_terminal=rng.uniform(0, 0.1),
        p_hold=rng.uniform(0, 0.3),
        p_crash=rng.uniform(0, 0.25),
        p_refuse=rng.uniform(0, 0.1),
        p_unposted=rng.uniform(0, 0.5),
        p_duplicate=rng.uniform(0, 0.3),
    )


def kind_of(world: World, spent: bool) -> SendKind:
    """What the endpoint answers for one call: held only once the cap is spent, else by the world's chances."""

    chance = world.rng.random()
    if spent and chance < world.p_hold:
        return "held"
    if chance < world.p_retryable:
        return "retryable"
    if chance < world.p_retryable + world.p_terminal:
        return "terminal"

    return "ok"


@dataclass
class Session:
    """One session's stage in the simulation: its items, the accounting of the stage under test, the worker in service, and whether the cap refused a send."""

    world: World
    number: int
    items: list[Item]
    requests: list[Line] = field(init=False)
    accounting: Accounting[Draft] = field(init=False)
    worker: Worker = field(init=False)
    pending: deque[int] = field(init=False)
    refused: bool = False

    def __post_init__(self) -> None:
        rng = self.world.rng
        self.requests = [
            Line(model=OWN if rng.random() < 0.5 else None) for _ in self.items
        ]
        self.accounting = Accounting(
            self.world.ledger, self.requests, FLAG, SESSION, "score", {}
        )
        self.worker = Worker(self.world.window)
        self.pending = deque(range(len(self.items)))

    def charged(self, index: int) -> str:
        """The model the line at `index` is charged to, as the world knows it."""

        return str(FLAG) if self.requests[index].model is None else OWN_CHARGED

    def can_send(self) -> bool:
        """Whether a line may go: an item waits, the window has room, and the cap has not refused."""

        return (
            bool(self.pending)
            and len(self.worker.in_flight) < self.worker.window
            and not self.refused
        )

    def send(self) -> None:
        """One line to the worker through the accounting: authorized or the session stops sending; the worker may refuse the line, and a sent call may never reach the endpoint."""

        books = self.world.books
        index = self.pending.popleft()
        item = self.items[index]
        self.accounting.attempt[index] = item.attempts + 1
        place: Place = (index, item.attempts + 1)
        if not self.accounting.send(place):
            self.refused = True
            self.pending.appendleft(index)
            books.refused_lines += 1
            return

        books.sent[self.charged(index)] += 1
        item.attempts += 1
        if self.world.rng.random() < self.world.p_refuse:
            self.accounting.settle(place, Resolution("terminal"))
            books.answered["terminal"] += 1
            item.failed = True
            return

        posted = self.world.rng.random() >= self.world.p_unposted
        if posted:
            books.reached.append(len(books.reached) + 1)
        self.worker.in_flight.append((place, index, posted))

    def crash(self) -> None:
        """The worker dies with its sends in flight: the world books every one lost, the accounting hears the run's end, and a replacement worker takes the items again."""

        self.world.books.lost += len(self.worker.in_flight)
        self.accounting.run_ended()
        for _, index, _ in self.worker.in_flight:
            self.again(index)
        self.worker = Worker(self.world.window)

    def again(self, index: int) -> None:
        """The item asked once more while the policy allows, else failed."""

        if self.items[index].attempts <= RETRIES:
            self.pending.append(index)
        else:
            self.items[index].failed = True

    def settle(self) -> None:
        """The worker's oldest send comes back: a call that never reached the endpoint fails retryable, else the endpoint answers, held only once the cap is spent; in some worlds the same send is then resolved again, which the ledger refuses."""

        world = self.world
        books = world.books
        place, index, posted = self.worker.in_flight.popleft()
        spent = world.cap is not None and sum(books.sent.values()) >= world.cap
        kind: SendKind = kind_of(world, spent) if posted else "retryable"
        send_id = self.accounting.open[place]
        self.accounting.settle(
            place, Resolution(kind, input_tokens=1 if kind == "ok" else None)
        )
        books.answered[kind] += 1
        if world.rng.random() < world.p_duplicate:
            books.duplicates += 1
            with pytest.raises(ValueError, match=r"resolved already"):
                world.ledger.resolve(send_id, Resolution("ok"))

        item = self.items[index]
        if kind == "ok":
            item.done = True
        elif kind == "terminal":
            item.failed = True
        else:
            self.again(index)

    def stage(self) -> None:
        """The stage to its end: sends while allowed, crashes or settlements while sends are in flight, the last worker run ended, over once nothing waits or the cap refused with nothing open."""

        while self.pending or self.worker.in_flight:
            if self.can_send() and (
                not self.worker.in_flight or self.world.rng.random() < 0.6
            ):
                self.send()
            elif not self.worker.in_flight:
                break
            elif self.world.rng.random() < self.world.p_crash:
                self.crash()
            else:
                self.settle()

        self.accounting.run_ended()


def kinds_of(ledger: Ledger) -> Counter[str]:
    """The ledger's resolutions by kind, for the books to be held against."""

    return Counter(resolution.kind for resolution in ledger.resolutions.values())


@pytest.mark.parametrize("seed", SEEDS)
def test_on_every_seed_the_ledger_and_the_report_match_the_worlds_books(
    seed: int,
) -> None:
    """On every seed the world's books hold against the ledger and the report.

    The calls that reached the endpoint are at most the lines sent, the lines sent at most the
    cap; the report's calls per model are the lines sent, its lost the sends in flight at a death;
    every send resolved once by what the world answered; every duplicate refused; nothing open at
    any stage's end.
    """

    world = world_of(seed)
    books = world.books
    for number in range(world.rng.randint(1, 3)):
        items = [Item() for _ in range(world.rng.randint(1, 6))]
        Session(world, number, items).stage()
        assert world.ledger.open == set(), f"sends left open after session {number}"

    ledger = world.ledger
    cost = ledger.cost()
    sent = sum(books.sent.values())
    assert len(books.reached) <= sent
    assert world.cap is None or sent <= world.cap
    assert {
        model: model_cost.calls for model, model_cost in cost.models.items()
    } == dict(books.sent)
    assert (
        sum(model_cost.lost or 0 for model_cost in cost.models.values()) == books.lost
    )
    assert (
        sum(model_cost.input_tokens for model_cost in cost.models.values())
        == (books.answered["ok"])
    )
    assert len(ledger.resolutions) == sent
    assert kinds_of(ledger) == Counter({**books.answered, "lost": books.lost})


def test_a_send_resolves_exactly_once_and_never_before_it_was_authorized() -> None:
    """The ledger refuses a second resolution and one for an id it never gave, so no path can count a call twice or settle a phantom."""

    ledger = Ledger(cap=2)
    first = ledger.authorize("example:m", "s", "score", 1, 1)
    assert first == 1
    ledger.resolve(1, Resolution("ok", 3, 2))

    with pytest.raises(ValueError, match=r"resolved already"):
        ledger.resolve(1, Resolution("ok"))
    with pytest.raises(ValueError, match=r"no send 7"):
        ledger.resolve(7, Resolution("lost"))
    assert ledger.authorize("example:m", "s", "score", 1, 1) == 2
    assert ledger.authorize("example:m", "s", "score", 1, 1) is None
    assert str(ledger.refusal("session s in the score stage")) == (
        "the next send would pass --max-calls 2: 2 sent, 1 open, at session s in the score stage"
    )


def accounting_over(ledger: Ledger, lines: int) -> Accounting[Draft]:
    """The stage's accounting over `lines` requests naming no model, for the named cases."""

    return Accounting(
        ledger, [Line() for _ in range(lines)], FLAG, SESSION, "score", {}
    )


def test_a_retried_send_and_its_answer_are_two_sends_both_counted() -> None:
    """The retry case: a 429 answered, then the same item sent again and answered, are two sends with two ids; the cost counts both, where a count of answered records saw one."""

    ledger = Ledger(cap=None)
    accounting = accounting_over(ledger, 1)
    assert accounting.send((0, 1))
    accounting.settle((0, 1), Resolution("retryable"))
    accounting.attempt[0] = 2
    assert accounting.send((0, 2))
    accounting.settle((0, 2), Resolution("ok", 1, 1))
    accounting.run_ended()

    sends = [(send.id, send.attempt) for send in ledger.sends]
    assert (sends, ledger.cost().models["example:m"].calls, ledger.open) == (
        [(1, 1), (2, 2)],
        2,
        set(),
    )


def test_a_dead_workers_open_sends_resolve_lost_and_stay_counted() -> None:
    """The death case: a worker with three sends in flight dies after the endpoint answered one; the run's end resolves the two open as lost, all three stay counted, nothing open."""

    ledger = Ledger(cap=None)
    accounting = accounting_over(ledger, 3)
    for index in range(3):
        assert accounting.send((index, 1))
    accounting.settle((0, 1), Resolution("ok", 1, 1))
    accounting.run_ended()

    cost = ledger.cost().models["example:m"]
    assert (len(ledger.sends), cost.calls, cost.lost, ledger.open, accounting.run) == (
        3,
        3,
        2,
        set(),
        2,
    )


def test_a_rerun_after_a_death_makes_new_sends_against_the_same_cap() -> None:
    """The rerun case: three sends lost with a dead worker, the replacement sends the three items again as the second run; six sends, three lost, and a cap of six refuses the seventh, where a refund of the lost ones let three more through."""

    ledger = Ledger(cap=6)
    accounting = accounting_over(ledger, 3)
    for index in range(3):
        assert accounting.send((index, 1))
    accounting.run_ended()
    for index in range(3):
        accounting.attempt[index] = 2
        assert accounting.send((index, 2))
        accounting.settle((index, 2), Resolution("ok", 1, 1))

    assert not accounting.send((0, 3))
    accounting.run_ended()
    cost = ledger.cost().models["example:m"]
    runs = sorted({send.run for send in ledger.sends})
    assert (len(ledger.sends), cost.calls, cost.lost, ledger.open, runs) == (
        6,
        6,
        3,
        set(),
        [1, 2],
    )
    assert str(accounting.refused) == (
        "the next send would pass --max-calls 6: 6 sent, 0 open, "
        "at session 0123456789ab in the score stage"
    )


def test_a_hold_at_the_cap_leaves_the_held_send_counted_and_the_resend_refused() -> (
    None
):
    """The hold-at-cap case: the last authorized send comes back held, so its resend needs a fourth send the cap of three refuses; the held one stands counted, nothing open."""

    ledger = Ledger(cap=3)
    accounting = accounting_over(ledger, 3)
    for index in range(3):
        assert accounting.send((index, 1))
    accounting.settle((0, 1), Resolution("ok", 1, 1))
    accounting.settle((1, 1), Resolution("ok", 1, 1))
    accounting.settle((2, 1), Resolution("held"))
    accounting.attempt[2] = 2

    assert not accounting.send((2, 2))
    accounting.run_ended()
    assert (ledger.cost().models["example:m"].calls, ledger.open) == (3, set())


def test_sessions_in_flight_together_against_one_cap_make_exactly_the_cap_and_no_more() -> (
    None
):
    """The two-sessions case, widened: eight sessions on their own threads, each asking for twelve sends against a cap of twenty-five, get exactly twenty-five between them, every one resolved."""

    ledger = Ledger(cap=25)
    reached: list[int] = []
    lock = threading.Lock()

    def session() -> None:
        accounting = Accounting(
            ledger, [Line() for _ in range(12)], FLAG, SESSION, "score", {}
        )
        for index in range(12):
            if not accounting.send((index, 1)):
                break
            with lock:
                reached.append(len(reached) + 1)
            accounting.settle((index, 1), Resolution("ok", 1, 1))
        accounting.run_ended()

    threads = [threading.Thread(target=session) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert (len(ledger.sends), len(reached), ledger.open) == (25, 25, set())
    assert ledger.cost().models["example:m"].calls == 25

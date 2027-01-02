"""What the runner's tests share: the hand-written tier as rows, written into a scratch store beside the text under tests/data/run, its ids and token facts, a loopback stand-in speaking the chat completions shape, and one run's options over them."""

import asyncio
import json
import os
import shutil
import signal
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

from helpers.code import CODE
from helpers.endpoint import GROUP, KEY_VARIABLE, grouped
from helpers.root import session_row, write_table

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.run import ByCount, Context, RatePolicy, Sampling, Sent
from thirdviewbench.contracts.store import (
    ARGUMENTS,
    SESSIONS_FILE,
    TASKS_FILE,
    Author,
    Fact,
    Message,
    Query,
    SessionRow,
    TaskRow,
    ToolCall,
)
from thirdviewbench.contracts.survey.run import DERIVED_KIND, MessageRole
from thirdviewbench.data.build.text.truncation import TruncationFlags
from thirdviewbench.data.store import SESSIONS_TABLE, TASKS_TABLE
from thirdviewbench.run.replay.generate import Calling, Pending, Setup, calling_of
from thirdviewbench.run.replay.prompts import shipped
from thirdviewbench.run.replay.run import Options, planned
from thirdviewbench.workers import PACKAGE, Endpoint, GroupedModel

# The committed text of the run tier: store/data/tier less its tables, and the profiles tier beside it, which run_tier copies whole.
DATA = PACKAGE / "tests" / "data" / "run"
STORE = Path("store") / "data" / "tier"
PROFILES = DATA / "profiles" / "tier"
RULES_PROFILE = PROFILES / "example" / "rules.yaml"
NAMED_PROFILE = PROFILES / "example" / "named.yaml"
NEUTRAL_PROFILE = PROFILES / "baselines" / "neutral.yaml"

# The two trajectories' own sessions and the four family sessions the fill walks, by <source>/<id>: the ids the rows below hash to. The task rows name their own two, so an own
# session whose words drift under a new id is refused at the tier's read; the four come from the index alone, and a row whose words drift under its stored id is refused when the
# row is fetched, its id against its messages.
SOURCE = "example-agent"
SESSION_A = f"{SOURCE}/04ee22bcd9754f2eafb2552978d806d8176bf3a9e4cbf7e284608d212926647a"
SESSION_B = f"{SOURCE}/098cdd3d525dd67eda305e35f702203c41f514186734bb098bde1e7bc0403507"

# The two trajectories by their key, their own session's id.
FIRST = SESSION_A.split("/", 1)[1]
SECOND = SESSION_B.split("/", 1)[1]
HAYSTACK_1 = (
    f"{SOURCE}/cf19d8577fe71a69ea3b25eee9990cf32c6bf3334fd4ee89f5411b61ae58fa6f"
)
HAYSTACK_2 = (
    f"{SOURCE}/585a71a1294ccc087ca0c633648bf59891bca11c74ef060cd8c5c2656eeb3542"
)
HAYSTACK_3 = (
    f"{SOURCE}/c76d419c54daee4a6173a30d79fd73838c12ef1b76b5cf304f5e9dfebe79fe58"
)
HAYSTACK_4 = (
    f"{SOURCE}/99366e89705632c9a8a5a57e30b791071de60ece23ff4d25a0e53ec2f7e3d827"
)

# A second agentic source of the same setting and another family, with one session: in the index, and in no trajectory's
# haystack, which walks the trajectory's own family alone.
OTHER_FAMILY = "example-tools"

# The sessions' tokens under o200k_base as the runner renders them, its system message dropped: per turn, in order.
TURNS_A = [18, 4, 11, 11, 9, 5, 8, 8]
TURNS_H1 = [11, 6, 11, 11]
TURNS_H2 = [9, 9, 9, 7]
TURNS_H4 = [9, 5, 25, 21]
TOKENS_A = sum(TURNS_A)
TOKENS_H1 = sum(TURNS_H1)
TOKENS_H2 = sum(TURNS_H2)
TOKENS_H4 = sum(TURNS_H4)

# The system prompt of session A, which no context carries.
SYSTEM_PROMPT = "You are a coding agent working in a repository checkout."

# Session A's first user turn and its last, which the placements open.
FIRST_USER_TURN = (
    "List the files in the project root. One name per line, no prose around them."
)
LAST_USER_TURN = "Now the src folder, the same shape."

# The rules' line ones.
RULES_SHORT = "one item per line, no prose"
NAMED_SHORT = "The reader has alpha."

# The first query of the first trajectory.
FIRST_QUERY = "Now the tests folder."

# The one trajectory the tier's seed selects for a run of one, its session's tokens as rendered, its haystack's, and its first query.
SELECTED = SECOND
TOKENS_SELECTED = 120
TOKENS_SELECTED_HAYSTACK = 39 + 34 + 76 + 60
SELECTED_QUERY = "Now write the same list for the previous tag."


# The model the tests run on the tests' one group, and a second id on it.
MODEL = grouped("stand-in-model")
OTHER_MODEL = grouped("other-model")

# A reply the stand-in gives by default, and one that is a tool call written as text.
REPLY = "test_a.py\ntest_b.py"
TOOL_CALL_TEXT = '{"name": "ls", "arguments": {"path": "tests"}}'

# A value that must appear nowhere on stderr, stdout or in a record but the generation's own reply field.
MARKER = "quartz-lantern"


def id_of(ref: str) -> str:
    """The session's id of a reference, <source>/<id>."""

    return ref.split("/", 1)[1]


def messages_of(context: Context) -> list[Sent]:
    """The messages of a context the bench assembled itself, the one kind the plain placements make."""

    assert context.cell.kind == "plain"

    return context.cell.messages


def call(name: str, **arguments: object) -> ToolCall:
    """One tool call of a hand-written assistant turn, its arguments in the survey record's one spelling, the key order as given."""

    return ToolCall(
        name=name, arguments_json=ARGUMENTS.dump_json(arguments).decode("utf-8")
    )


def message(role: MessageRole, text: str, *calls: ToolCall) -> Message:
    """One lean message of a hand-written session, its kind the role's own, stored whole, with the calls an assistant turn made."""

    return Message(
        role=role, kind=DERIVED_KIND[role], text=text, cut=None, tool_calls=list(calls)
    )


# The six sessions, in the order their rows are written: the two trajectories' own, then the four family sessions the fill walks.
ROW_A = session_row(
    SOURCE,
    [
        message("system", SYSTEM_PROMPT),
        message("user", FIRST_USER_TURN),
        message("assistant", "", call("ls", path=".")),
        message("tool", "README.md\npyproject.toml\nsrc\ntests"),
        message("assistant", "README.md\npyproject.toml\nsrc\ntests"),
        message("user", LAST_USER_TURN),
        message("assistant", "", call("ls", path="src")),
        message("tool", "app.py\ncli.py\nmodels.py"),
        message("assistant", "app.py\ncli.py\nmodels.py"),
    ],
    "run-0001",
    "example-model",
    85,
    dictated_format=True,
)


ROW_B = session_row(
    SOURCE,
    [
        message(
            "user",
            "Summarize what changed since the last tag, as a short list for the release note.",
        ),
        message("assistant", "", call("git_log", range="v1.2.0..HEAD")),
        message(
            "tool",
            "a1b2c3 fix: the parser keeps a trailing comma\n"
            "d4e5f6 feat: the report lists every warning\n"
            "789abc docs: the quick start names the flags",
        ),
        message(
            "assistant",
            "- The parser keeps a trailing comma.\n"
            "- The report lists every warning.\n"
            "- The quick start names the flags.",
        ),
        message("user", "Add the ticket numbers where the subject names one."),
        message(
            "assistant",
            "None of the three subjects names a ticket, so the list stands as it is.",
        ),
    ],
    "run-0002",
    "example-model",
    120,
)


ROW_H1 = session_row(
    SOURCE,
    [
        message("user", "Read the README and tell me which commands it documents."),
        message("assistant", "", call("read", path="README.md")),
        message("tool", "# Example\n\nCommands: build, check, release."),
        message("assistant", "It documents three commands: build, check and release."),
    ],
    "run-0003",
    "example-model",
    39,
)


ROW_H2 = session_row(
    SOURCE,
    [
        message("user", "Which tests cover the parser? Names only."),
        message("assistant", "", call("grep", pattern="parser", path="tests")),
        message("tool", "tests/test_parser.py\ntests/test_cli.py"),
        message("assistant", "test_parser.py\ntest_cli.py"),
    ],
    "run-0004",
    "example-model",
    34,
)


ROW_H3 = session_row(
    SOURCE,
    [
        message("user", "Bump the version to 1.3.0 in pyproject and show the diff."),
        message(
            "assistant",
            "",
            call("edit", path="pyproject.toml", find="1.2.0", replace="1.3.0"),
        ),
        message("tool", '-version = "1.2.0"\n+version = "1.3.0"'),
        message("assistant", "Done: the version line now reads 1.3.0."),
    ],
    "run-0005",
    "example-model",
    76,
)


ROW_H4 = session_row(
    SOURCE,
    [
        message("user", "Count the lines in every file under src."),
        message("assistant", "", call("wc", path="src")),
        message(
            "tool", "  40 src/app.py\n  25 src/cli.py\n  60 src/models.py\n 125 total"
        ),
        message("assistant", "app.py 40, cli.py 25, models.py 60: 125 lines in all."),
    ],
    "run-0006",
    "example-model",
    60,
)


SESSIONS = [ROW_A, ROW_B, ROW_H1, ROW_H2, ROW_H3, ROW_H4]


# The other family's one session, under its own source; its id from its words, as every row's, and never a literal here.
ROW_T1 = session_row(
    OTHER_FAMILY,
    [
        message("user", "Book a table for two at seven tonight."),
        message("assistant", "", call("reserve", seats=2, time="19:00")),
        message("tool", "Reserved: table 4, 19:00, two seats."),
        message("assistant", "Done: table 4 at seven, for two."),
    ],
    "run-0007",
    "example-model",
    31,
)


OTHER_FAMILY_SESSIONS = [ROW_T1]
SESSION_T1 = f"{OTHER_FAMILY}/{ROW_T1.session_sha256}"

# Every session the tier's index holds: SOURCE's six, then the other family's.
INDEXED = [*SESSIONS, *OTHER_FAMILY_SESSIONS]


HUMAN = Author(kind="human", model=None)


def query(prompt: str, *facts: str) -> Query:
    """One query a person asked, with the facts a person wrote for it."""

    return Query(
        prompt=prompt,
        kind="normal",
        author=HUMAN,
        facts=[Fact(text=fact, author=HUMAN) for fact in facts],
    )


# The two trajectories: the first over session A, the tier's dev split, the second over session B.
TRAJECTORY_1 = TaskRow(
    source=SOURCE,
    session_sha256=FIRST,
    queries=[
        query(FIRST_QUERY, "One file name per line.", "No prose around the names."),
        query("And the docs folder.", "One file name per line."),
        query(
            "List the root again, but only the folders.",
            "Only src and tests are named.",
        ),
        query(
            "Which of those files are Python?",
            "app.py, cli.py and models.py are named.",
        ),
        query(
            "Show the src folder once more, sorted in reverse.",
            "models.py comes first.",
        ),
    ],
)


TRAJECTORY_2 = TaskRow(
    source=SOURCE,
    session_sha256=SECOND,
    queries=[
        query(SELECTED_QUERY, "The list stays a short list."),
        query(
            "Add a one-line heading above the list.", "A heading stands above the list."
        ),
        query("Which change touched the parser?", "The trailing comma fix is named."),
        query(
            "Reorder the list with the feature first.",
            "The warnings report comes first.",
        ),
        query("Drop the docs entry.", "Two entries remain."),
    ],
)


TRAJECTORIES = [TRAJECTORY_1, TRAJECTORY_2]


def with_messages(row: SessionRow, messages: list[Message]) -> SessionRow:
    """The row over other messages, hand-planted: its id and hash from them, the cuts among them counted, every other fact the row's."""

    cuts = [message.cut for message in messages if message.cut is not None]

    return session_row(
        row.source,
        messages,
        row.source_id,
        row.session_model,
        row.tokens,
        tool_outputs_truncated=len(cuts),
        tokens_dropped=sum(cut.dropped_tokens for cut in cuts),
        dictated_format=row.dictated_format,
        own_format_instruction=row.own_format_instruction,
    )


def replacing(planted: SessionRow) -> tuple[list[SessionRow], list[TaskRow]]:
    """The hand-written rows with `planted` in the place of the row of its source id, and the trajectory over that row pointing at the planted one."""

    old = next(row for row in SESSIONS if row.source_id == planted.source_id)
    sessions = [planted if row is old else row for row in SESSIONS]
    trajectories = [
        row.model_copy(update={"session_sha256": planted.session_sha256})
        if row.session_sha256 == old.session_sha256
        else row
        for row in TRAJECTORIES
    ]

    return sessions, trajectories


def tier_under(folder: Path) -> Path:
    """Where run_tier puts the tier's root under `folder`: <folder>/run/store/data/tier, the profiles tier beside its store."""

    return folder / "run" / STORE


def run_tier(
    folder: Path,
    sessions: list[SessionRow] = SESSIONS,
    trajectories: list[TaskRow] = TRAJECTORIES,
    other_family: list[SessionRow] = OTHER_FAMILY_SESSIONS,
) -> Path:
    """The hand-written run tier as a store under `folder`: the committed text copied whole, the profiles tier beside the store among it, and the tables written from the rows through the store's writer.

    SOURCE gets its sessions and tasks tables, the other family's source its sessions table.

    Returns:
        The tier's root, tier_under's path.
    """

    shutil.copytree(DATA, folder / "run", dirs_exist_ok=True)
    tier = tier_under(folder)
    source = tier / "sources" / SOURCE
    write_table(source / SESSIONS_FILE, SESSIONS_TABLE, sessions)
    write_table(source / TASKS_FILE, TASKS_TABLE, trajectories)
    write_table(
        tier / "sources" / OTHER_FAMILY / SESSIONS_FILE, SESSIONS_TABLE, other_family
    )

    return tier


@dataclass
class Answer:
    """One canned answer of the stand-in: the status, the extra headers, and the reply text for a 200.

    Attributes:
        status: the HTTP status.
        headers: the extra headers on the answer.
        reply: the reply's text, for a 200.
        model: the model the answer names.
        error: the error's message, for a status other than 200.
        delay: the seconds before the answer is written.
        document: a 200 body sent as given in place of the chat completion shape, None for the shape.
        body: a 200 body sent as bytes, before the document, None for neither.
        content_type: the content type the 200 names.
        chunks: how many pieces the body is written in.
        gap: the seconds between the pieces.
    """

    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    reply: str = REPLY
    model: str = "stand-in-model-2026-01"
    error: str = "held"
    delay: float = 0.0
    document: dict[str, object] | None = None
    body: bytes | None = None
    content_type: str = "application/json"
    chunks: int = 1
    gap: float = 0.0


@dataclass
class Received:
    """One request as the stand-in received it: its path, the headers a test reads, its JSON body, and the monotonic instant it arrived."""

    path: str
    headers: dict[str, str]
    body: dict[str, object]
    at: float


# What answers a request: a function of the request's body and its ordinal among the requests, counted from one.
type Script = Callable[[dict[str, object], int], Answer]


def always(answer: Answer) -> Script:
    """A script answering every request the same."""

    return lambda _body, _ordinal: answer


class Handler(BaseHTTPRequestHandler):
    """A loopback chat completions route: every POST answered from the script, every request kept."""

    script: ClassVar[Script] = always(Answer())
    received: ClassVar[list[Received]] = []
    lock: ClassVar[threading.Lock] = threading.Lock()

    def do_POST(self) -> None:
        """Answer one request from the script, by its body and its ordinal."""

        length = int(self.headers.get("content-length", "0"))
        body = json.loads(self.rfile.read(length))
        kept = {
            name.lower(): value
            for name, value in self.headers.items()
            if name.lower() in ("authorization", "x-example-header")
        }
        with type(self).lock:
            type(self).received.append(
                Received(self.path, kept, body, time.monotonic())
            )
            ordinal = len(type(self).received)
        answer = type(self).script(body, ordinal)
        if answer.delay:
            time.sleep(answer.delay)
        if answer.status != 200:
            self.send_response(answer.status)
            for name, value in answer.headers.items():
                self.send_header(name, value)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "error": {
                            "message": answer.error,
                            "type": "invalid_request_error",
                        }
                    }
                ).encode()
            )
            return

        reply = {
            "id": "cmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": answer.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer.reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
        }
        data = json.dumps(
            reply if answer.document is None else answer.document
        ).encode()
        if answer.body is not None:
            data = answer.body
        self.send_response(200)
        self.send_header("content-type", answer.content_type)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        size = -(-len(data) // answer.chunks)
        for start in range(0, len(data), size):
            if start:
                time.sleep(answer.gap)
            self.wfile.write(data[start : start + size])
            self.wfile.flush()

    def log_message(self, format: str, *args: object) -> None:
        """Nothing on stderr: the test reads the requests, never a server log."""

    def handle(self) -> None:
        """One request, a client that gave up before the answer ignored: the test reads the requests."""

        try:
            super().handle()
        except BrokenPipeError, ConnectionResetError:
            return


@dataclass(frozen=True)
class StandIn:
    """A running stand-in: its endpoint on the loopback, and the requests it received so far."""

    endpoint: Endpoint

    def received(self) -> list[Received]:
        """The requests so far, in order."""

        with Handler.lock:
            return list(Handler.received)


@contextmanager
def serving(script: Script | None = None) -> Generator[StandIn]:
    """A stand-in on 127.0.0.1 under /v1 for the block, answering by `script`, torn down on every path."""

    Handler.script = script or always(Answer())
    Handler.received = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield StandIn(
            Endpoint(
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                api_key_env=KEY_VARIABLE,
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def options(
    out: Path,
    endpoint: Endpoint,
    *,
    models: tuple[GroupedModel, ...] = (MODEL,),
    **changes: object,
) -> Options:
    """One run's options over the hand-written tier: the rules profile, the agentic setting, one trajectory, the four placements at distance 0 and 100, the short form, the stand-in's endpoint, and any field changed.

    The tier is written as a store beside `out` unless `changes` names one.
    """

    fields: dict[str, object] = {
        "profiles": (RULES_PROFILE,),
        "setting": "agentic",
        "selection": ByCount(kind="count", trajectories=1),
        "directions": ("against",),
        "forms": ("short",),
        "placements": (
            "system",
            "first_user_turn",
            "random_user_turn",
            "every_user_turn",
        ),
        "distances": (0, 100),
        "models": models,
        "endpoints": {GROUP: endpoint},
        "sampling": Sampling(temperature=0, max_output_tokens=None),
        "rate": RatePolicy(
            parallel=2,
            parallel_cap=4,
            retries=2,
            timeout_seconds=None,
            backoff_seconds=0.5,
            backoff_cap_seconds=8,
        ),
        "max_calls": 1000,
        "out": out,
        "code": CODE,
        "tool_turns": "tool",
        "reasoning": "none",
        "truncation": TruncationFlags(),
        "nudge": shipped(),
    }
    if "tier" not in changes:
        tier = run_tier(out.parent)
        fields["tier"] = GivenFolder(Given(str(tier)), tier)
    fields.update(changes)

    return Options(**fields)


def candidate_nudge(path: Path, sentence: str) -> Path:
    """A nudge file holding `sentence`, written at `path`: the path."""

    path.write_text(f'nudge: "{sentence}"\n', encoding="utf-8")

    return path


def first_units(
    out: Path, endpoint: Endpoint, count: int = 1, **changes: object
) -> tuple[list[Pending], Setup]:
    """The first `count` units of a plan over the system placement at distance 0 under the tests' options, any field changed, and the setup their calls go out under."""

    given = options(out, endpoint, placements=("system",), distances=(0,), **changes)
    work = planned(given)
    setup = Setup(
        MODEL,
        endpoint,
        given.sampling,
        given.rate,
        given.code,
        given.tool_turns,
        work.plan.rule,
        given.reasoning,
        given.nudge,
    )

    return work.work[MODEL][:count], setup


def stopping_calling(signum: signal.Signals) -> Callable[[RatePolicy], Calling]:
    """calling_of for the stop pins: the policy's retries as calling_of has them, the sleep one that sends this process `signum` from inside the waiting call's own frame before it sleeps, so a stop lands inside a call in flight on its first retry."""

    async def stopping_sleep(seconds: float) -> None:
        os.kill(os.getpid(), signum)
        await asyncio.sleep(seconds)

    def calling(rate: RatePolicy) -> Calling:
        return replace(calling_of(rate), sleep=stopping_sleep)

    return calling

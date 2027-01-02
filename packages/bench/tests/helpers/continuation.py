"""A stand-in for root continue's asker in the Python tests: no network, every request recorded, each answered by the stage it is and the markers in its texts.

The stage is read off the request's last message: a style's prompt is stage 1 under that style,
the reviewer's prompt stage 2. Stage 1 answers the style's headings, each on a line, then
`Summary: <the last user turn before the prompt>`; stage 2 answers the text it was given with
every line opening with `SourceFill:` taken out. The markers, read over every message of the
request:
  [outcome]           stage 1 adds the line `SourceFill: the fix landed and every test passed.`
  [leak]              stage 1 adds the line `Finding: <FACT>`, the fact the tests put in a trajectory
  [markdown]          stage 1 adds the line `# Notes`, a Markdown heading under any style
  [no heading]        stage 1 leaves the style's first heading out; [no heading once] on the
                      first request carrying the marker's text alone, so the rerun passes
  [edit drops]        stage 2 drops the first heading line of the text, a listed heading's or a
                      Markdown one; [edit drops once] the first time alone
  [fail]              stage 1 answers nothing: a 503 after one call; [fail once] on the first
                      request carrying the marker's text alone; [review fail] the same at stage 2
  [host first]        stage 1 adds the line `Host: <PLANTED_HOST>` on the first request carrying
                      the marker's text alone; [host later] on every request after the first, so
                      two sessions of one hash answer differently in either order
  [key]               stage 1 adds the line `Key: <TOKEN>`, the tests' example key, as a model
                      echoing a configured credential would
  [no usage]          stage 1's reply reports no prompt count, as a reply without a usage block
Every stage-1 reply reports REPORTED_TOKENS as its prompt count and every stage-2 reply
REVIEWED_TOKENS, two figures a pin tells apart.
stopping_asker() is a second asker, for the stop pins: its first call held, its second sending
the stop signal to this process from inside its own frame.

Beside the stand-in, what root continue's test modules share: the compactors and the planted
needles, a session row over (role, text) turns, the scratch tier with its tables and work records,
the options over it, the route's answers and askers, and the command's run.
"""

import asyncio
import json
import os
import re
import signal
import threading
from collections.abc import AsyncGenerator, Collection, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Protocol

import httpx2
import pytest
from helpers.chat_route import (
    TOP,
    Route,
    StillClock,
)
from helpers.continue_prompts import (
    prompts_text,
)
from helpers.contracts import TIER_FILE as TIER_DOCUMENT
from helpers.endpoint import (
    ENDPOINT,
    ENDPOINTS,
    KEY_VARIABLE,
    OTHER,
    OTHER_ENDPOINT,
    TOKEN,
)
from helpers.pack_store import NEEDLES as PLANTED
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionUserMessageParam,
)

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.cli import build_parser
from thirdviewbench.client import client_of
from thirdviewbench.contracts.continuations import (
    NONE_REPORTED,
    ContinuePrompts,
    HeldContinuation,
)
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.root import Style
from thirdviewbench.contracts.store import (
    CONTINUATIONS_FILE,
    SESSIONS_FILE,
    TASKS_FILE,
    TIER_FILE,
    ContinuationRow,
    Message,
    SessionRow,
    TaskRow,
    TierFile,
    ToolCall,
    id_bytes,
)
from thirdviewbench.contracts.survey.run import DERIVED_KIND, MessageRole, TurnKind
from thirdviewbench.data.audit.call.chat import Posting
from thirdviewbench.data.audit.call.retry import Clock
from thirdviewbench.data.audit.call.tokens import Counter, word_counts
from thirdviewbench.data.build.continuations import continuations as fill
from thirdviewbench.data.build.continuations.compaction import (
    Answer,
    Ask,
    Compactor,
    NoAnswer,
    turns_of,
)
from thirdviewbench.data.build.continuations.continuations import (
    Asker,
    ContinueCalls,
    ContinueOptions,
    asked,
)
from thirdviewbench.data.build.continuations.count_ratios import RATIO_LINE
from thirdviewbench.data.build.folder.documents import yaml_bytes
from thirdviewbench.data.store import (
    CONTINUATIONS_TABLE,
    SESSIONS_TABLE,
    TASKS_TABLE,
    read_rows,
    write_rows,
)
from thirdviewbench.readers.needles import Needles
from thirdviewbench.readers.question_sets import read_set
from thirdviewbench.retry import Retry
from thirdviewbench.workers import Endpoint, Endpoints, GroupedModel

# The fact the tests put in a trajectory, which a leaking summary states.
FACT = "The cache grew without bound because the eviction hook never ran."

# The outcome line stage 1 plants under [outcome], which stage 2 takes out.
OUTCOME = "SourceFill: the fix landed and every test passed."

# A Markdown heading line stage 1 plants under [markdown].
NOTES = "# Notes"

# The host stage 1 plants under [host first] and [host later], an RFC 2606 name the tests' needle file may carry.
PLANTED_HOST = "planted-host.example"

# The line stage 1 plants under [key]: the tests' example key, as a model echoing a configured credential would.
KEY_LINE = f"Key: {TOKEN}"

# How a request the route failed is said, the fill's own words with the status figure.
FAILED = "the route failed the request after 1 call(s): status 503"

# The prompt count a stage-1 reply reports, as a usage block would carry it, and the stage-2 reply's, another figure so a pin tells the compactor's from the reviewer's.
REPORTED_TOKENS = 1_200
REVIEWED_TOKENS = 300

MARKDOWN_HEADING = re.compile(r"^\s{0,3}#{1,6}\s")

# How long a held call of the stop pins' asker waits: far past the stop that ends it.
STOP_HOLD_SECONDS = 60.0


@dataclass(frozen=True)
class Asked:
    """One request as the stand-in saw it: the model asked and the messages."""

    model: GroupedModel
    messages: list[ChatCompletionMessageParam]


def content_of(message: ChatCompletionMessageParam) -> str:
    """The message's text content."""

    content = message.get("content")

    return content if isinstance(content, str) else ""


@dataclass
class StandIn:
    """The stand-in over one prompts file: every request kept in order, the once-markers' first sightings, and the asker the fill takes."""

    prompts: ContinuePrompts
    requests: list[Asked] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    sightings: dict[str, int] = field(default_factory=dict)

    def style_of_prompt(self, prompt: str) -> Style | None:
        """The style whose prompt this is, None for any other text."""

        for style, entry in self.prompts.styles.items():
            if entry.prompt == prompt:
                return style

        return None

    def once(self, marker: str, text: str) -> bool:
        """Whether the once-marker fires now: on its first sighting over this text alone."""

        key = f"{marker}:{text}"
        if f"[{marker} once]" not in text or key in self.seen:
            return False

        self.seen.add(key)

        return True

    def plants_host(self, text: str) -> bool:
        """Whether stage 1 plants the host line now: under [host first] on the first request carrying this text alone, under [host later] on every request after the first; never without a marker."""

        if "[host first]" not in text and "[host later]" not in text:
            return False

        earlier = self.sightings.get(text, 0)
        self.sightings[text] = earlier + 1
        if "[host first]" in text:
            return earlier == 0

        return earlier > 0

    def compacted(
        self, style: Style, messages: Sequence[ChatCompletionMessageParam]
    ) -> Answer | NoAnswer:
        """Stage 1's answer under the style, by the markers in the messages."""

        text = "\n".join(content_of(message) for message in messages)
        if "[fail]" in text or self.once("fail", text):
            return NoAnswer(FAILED, 1, {})

        headings = list(self.prompts.styles[style].headings)
        if headings and ("[no heading]" in text or self.once("no heading", text)):
            headings = headings[1:]

        users = [
            content_of(message)
            for message in messages[:-1]
            if message.get("role") == "user"
        ]
        lines = [*headings, f"Summary: {users[-1] if users else ''}"]
        if "[outcome]" in text:
            lines.append(OUTCOME)
        if "[leak]" in text:
            lines.append(f"Finding: {FACT}")
        if "[markdown]" in text:
            lines.append(NOTES)
        if self.plants_host(text):
            lines.append(f"Host: {PLANTED_HOST}")
        if "[key]" in text:
            lines.append(KEY_LINE)

        reported = NONE_REPORTED if "[no usage]" in text else REPORTED_TOKENS

        return Answer("\n".join(lines) + "\n", 1, {}, input_tokens=reported)

    def reviewed(self, text: str) -> Answer | NoAnswer:
        """Stage 2's answer over the checkpoint's text, by the markers in it."""

        if "[review fail]" in text:
            return NoAnswer(FAILED, 1, {})

        listed = {
            heading
            for entry in self.prompts.styles.values()
            for heading in entry.headings
        }
        kept = [
            line for line in text.splitlines() if not line.startswith("SourceFill:")
        ]
        if "[edit drops]" in text or self.once("edit drops", text):
            for index, line in enumerate(kept):
                if line.strip() in listed or MARKDOWN_HEADING.match(line):
                    del kept[index]
                    break

        return Answer("\n".join(kept) + "\n", 1, {}, input_tokens=REVIEWED_TOKENS)

    async def ask(
        self, model: GroupedModel, messages: Sequence[ChatCompletionMessageParam]
    ) -> Answer | NoAnswer:
        """One request answered by its stage, and kept."""

        self.requests.append(Asked(model, list(messages)))
        last = content_of(messages[-1])
        if last == self.prompts.reviewer.prompt:
            return self.reviewed(content_of(messages[0]))

        style = self.style_of_prompt(last)
        if style is None:
            raise AssertionError(
                "a request whose last message is no prompt of the file"
            )

        return self.compacted(style, messages)

    @asynccontextmanager
    async def asker(
        self,
        _endpoints: Endpoints,
        _retry: Retry,
        _clock: Clock,
        _stop: threading.Event,
        _needles: Needles | None,
        _credentials: frozenset[str],
    ) -> AsyncGenerator[Ask]:
        """The asker the fill opens: this stand-in's ask, with no client behind it."""

        yield self.ask

    def asked_of(self, model: GroupedModel) -> list[Asked]:
        """The requests that went to the model."""

        return [asked for asked in self.requests if asked.model == model]


def stopping_asker(signum: signal.Signals) -> Asker:
    """An asker for the stop pins: its first call holds far past any stop, its second sends this process `signum` from inside its own frame, so a stop lands inside one of two calls in flight; any later call holds too."""

    calls = 0

    async def ask(
        _model: GroupedModel, _messages: Sequence[ChatCompletionMessageParam]
    ) -> Answer | NoAnswer:
        nonlocal calls
        calls += 1
        if calls == 2:
            os.kill(os.getpid(), signum)
        await asyncio.sleep(STOP_HOLD_SECONDS)

        return NoAnswer("held past the stop", 1, {})

    @asynccontextmanager
    async def asker(
        _endpoints: Endpoints,
        _retry: Retry,
        _clock: Clock,
        _stop: threading.Event,
        _needles: Needles | None,
        _credentials: frozenset[str],
    ) -> AsyncGenerator[Ask]:
        yield ask

    return asker


SOURCE = "example-source"
OTHER_SOURCE = "chat-source"


# The gpt test compactor's window in words: the tier's tokenizer is words, so a turn's tokens are its whitespace words.
GPT_WINDOW = 45


# The compactors of the two-group runs, one per family on each group, and the gpt one under its window.
CLAUDE = Compactor("example", "claude-compactor")
GPT = Compactor(OTHER, "gpt-compactor", GPT_WINDOW)
GEMINI = Compactor(OTHER, "gemini-compactor")
COMPACTORS = [CLAUDE, GPT]
REVIEWERS = [GroupedModel(c.endpoint, c.id) for c in COMPACTORS]


# tier.yaml of the scratch tiers: the contracts' example under the words tokenizer and seed 7.
TIER_OF_TIER = {**TIER_DOCUMENT, "tokenizer": "words", "seed": 7}


# The name, the email and the handle among the needles the house's tests plant, as a route's error line may carry one.
PLANTED_NAME = PLANTED["name"]
PLANTED_EMAIL = PLANTED["email"]
PLANTED_HANDLE = PLANTED["handle"]


# How a failed request's words open, the fill's own.
FAILED_AFTER_ONE = "the route failed the request after 1 call(s)"


def message(
    role: MessageRole,
    text: str,
    kind: TurnKind | None = None,
    *,
    calls: Sequence[ToolCall] = (),
) -> Message:
    """One lean message with no cut, its kind the role's own unless `kind` names one, and the tool calls given, none by default."""

    return Message(
        role=role,
        kind=kind or DERIVED_KIND[role],
        text=text,
        cut=None,
        tool_calls=list(calls),
    )


def session(
    texts: Sequence[tuple[MessageRole, str]],
    session_model: str | None = "claude-opus-4-5",
    source: str = SOURCE,
    upstream: str = "session-0001",
    *,
    tool_results: Collection[int] = (),
    calls: Mapping[int, Sequence[ToolCall]] | None = None,
    counter: Counter = word_counts,
) -> SessionRow:
    """A session row over the (role, text) turns given, its hash and id from them, its tokens the stored count turns_of makes under `counter`, words by default, the rest hand-written.

    `tool_results` names the user turns, from zero, that are tool results, and `calls` the turns'
    tool calls by position.
    """

    messages = [
        message(
            role,
            text,
            "tool_result" if index in tool_results else None,
            calls=(calls or {}).get(index, ()),
        )
        for index, (role, text) in enumerate(texts)
    ]
    digest = sha256(id_bytes(messages)).hexdigest()

    return SessionRow.model_validate(
        {
            "source": source,
            "session_sha256": digest,
            "source_id": upstream,
            "raw_session_sha256": None,
            "repo_sha256": None,
            "session_model": session_model,
            "domain": None,
            "task_kind": "session",
            "tokens": sum(turn.tokens for turn in turns_of(messages, counter)),
            "turns": len(messages),
            "human_turns": sum(each.kind == "human" for each in messages),
            "tool_outputs_truncated": 0,
            "tokens_dropped": 0,
            "dictated_format": False,
            "own_format_instruction": False,
            "messages": messages,
        }
    )


def tier_at(
    root: Path,
    sessions: Sequence[SessionRow],
    trajectories: Sequence[TaskRow] = (),
    declared: dict[str, object] | None = None,
) -> GivenFolder:
    """A scratch tier under `root`: tier.yaml and the rows given under their sources' folders."""

    root.mkdir(parents=True, exist_ok=True)
    (root / TIER_FILE).write_bytes(
        yaml_bytes(TierFile.model_validate(declared or TIER_OF_TIER))
    )
    for name in {row.source for row in sessions}:
        folder = root / "sources" / name
        folder.mkdir(parents=True, exist_ok=True)
        write_rows(
            folder / SESSIONS_FILE,
            SESSIONS_TABLE,
            [row for row in sessions if row.source == name],
        )
    for name in {row.source for row in trajectories}:
        write_rows(
            root / "sources" / name / TASKS_FILE,
            TASKS_TABLE,
            [row for row in trajectories if row.source == name],
        )

    return GivenFolder(Given(str(root)), root)


def prompts_at(path: Path, text: str | None = None) -> tuple[ContinuePrompts, Path]:
    """The prompts file written at `path`, the hand-written one unless a text is given, read back."""

    path.write_text(prompts_text() if text is None else text, encoding="utf-8")

    return read_set(path, ContinuePrompts).texts, path


def options_of(
    tier: GivenFolder,
    prompts: Path,
    stand_in: StandIn,
    work: Path,
    compactors: Sequence[Compactor] = COMPACTORS,
    reviewers: Sequence[GroupedModel] | None = None,
    credentials: frozenset[str] = frozenset(),
) -> ContinueOptions:
    """The fill's options over the scratch tier with the stand-in's asker, both groups, the reviewers the compactors unless given, and no configured credential unless given."""

    return ContinueOptions(
        root=tier,
        compactors=compactors,
        reviewers=REVIEWERS if reviewers is None else reviewers,
        endpoints={**ENDPOINTS, OTHER: OTHER_ENDPOINT},
        prompts=read_set(prompts, ContinuePrompts),
        work=GivenFolder(Given(str(work)), work),
        calls=ContinueCalls(asker=stand_in.asker),
        credentials=credentials,
    )


def table_row(sessions: Sequence[SessionRow], row: SessionRow) -> str:
    """The row's place in its sessions table as a held line names it: the file and the row number, counted from one in the order the rows were planted."""

    return f"{SESSIONS_FILE} row {sessions.index(row) + 1}"


def rows_at(tier: GivenFolder, source: str = SOURCE) -> dict[str, ContinuationRow]:
    """The continuations table of the source, by session id, empty when no file is there."""

    path = tier.path / "sources" / source / CONTINUATIONS_FILE
    if not path.exists():
        return {}

    return {row.session_sha256: row for row in read_rows(path, CONTINUATIONS_TABLE)}


def held_at(work: Path, tier: GivenFolder, row: SessionRow) -> HeldContinuation | None:
    """The work record of the session, None when none is there."""

    path = work / tier.path.name / row.source / f"{row.session_sha256}.json"
    if not path.exists():
        return None

    return HeldContinuation.model_validate_json(path.read_bytes())


def answered(status: int, body: bytes = b"{}") -> httpx2.Response:
    """A route's answer: `status` with a JSON body."""

    return httpx2.Response(
        status, content=body, headers={"content-type": "application/json"}
    )


def routed_asker(route: Route) -> Asker:
    """An asker in the fill's own form over `route`: one client posting through it, each request asked under the retry settings, the clock, the stop and the needles the fill hands the asker."""

    @asynccontextmanager
    async def asker(
        endpoints: Endpoints,
        retry: Retry,
        clock: Clock,
        stop: threading.Event,
        needles: Needles | None,
        credentials: frozenset[str],
    ) -> AsyncGenerator[Ask]:
        client = client_of(ENDPOINT, {KEY_VARIABLE: TOKEN}, http_client=route.client())

        async def ask(
            model: GroupedModel, messages: Sequence[ChatCompletionMessageParam]
        ) -> fill.Answer | fill.NoAnswer:
            posting = Posting(
                model.id,
                endpoints[model.endpoint],
                retry,
                clock,
                stop,
                needles,
            )
            return await asked(client, posting, messages, credentials=credentials)

        try:
            yield ask
        finally:
            await client.close()

    return asker


def words_posted(messages: Sequence[ChatCompletionMessageParam]) -> int:
    """The whitespace words of a request's contents together, its size under the words tokenizer."""

    return sum(len(content_of(message).split()) for message in messages)


def run(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int | str | None, list[str], list[str]]:
    """The command over argv: its exit code, its stdout lines, its stderr lines."""

    code: int | str | None = 0
    try:
        args = build_parser().parse_args(["root", "continue", *argv])
        args.run(args)
    except SystemExit as ending:
        code = ending.code

    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err.splitlines()


def declined(status: int, message: str) -> httpx2.Response:
    """A status answer whose error object says `message`, as a provider words a request it refuses."""

    return answered(status, json.dumps({"error": {"message": message}}).encode("utf-8"))


def chat_answer(
    message: dict[str, object], finish_reason: str | None = "stop"
) -> httpx2.Response:
    """A 200 whose first choice holds `message` and ends for `finish_reason`, no reason named when None."""

    choice: dict[str, object] = {
        "index": 0,
        "message": {"role": "assistant", **message},
    }
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason

    document = {
        "id": "x",
        "object": "chat.completion",
        "model": "stand-in-model",
        "choices": [choice],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }

    return answered(200, json.dumps(document).encode("utf-8"))


def asked_over(
    route: Route,
    count: int = 1,
    endpoint: Endpoint = ENDPOINT,
    needles: Needles | None = None,
    credentials: frozenset[str] = frozenset(),
) -> list[fill.NoAnswer]:
    """`asked` over the route's answers in order, one request per answer on one client, under no retries, the needles and the credentials given: every answer the lack of one, which these pins plant."""

    client = client_of(endpoint, {KEY_VARIABLE: TOKEN}, http_client=route.client())
    posting = Posting(
        "stand-in-model",
        endpoint,
        Retry(retries=0, uniform=TOP),
        StillClock().clock(),
        threading.Event(),
        needles,
    )
    messages = [ChatCompletionUserMessageParam(role="user", content="Fix the pager.")]

    async def every() -> list[fill.Answer | fill.NoAnswer]:
        try:
            return [
                await asked(client, posting, messages, credentials=credentials)
                for _ in range(count)
            ]
        finally:
            await client.close()

    answers = asyncio.run(every())
    assert all(isinstance(answer, fill.NoAnswer) for answer in answers)

    return [answer for answer in answers if isinstance(answer, fill.NoAnswer)]


def apart_from_counts(out: list[str]) -> list[str]:
    """The command's stdout less the count ratio lines and the report's line, which test_root_continue_counts pins: the source lines and tier.yaml's, what the pins here read."""

    return [
        line
        for line in out
        if not line.startswith((f"{RATIO_LINE}:", "report: continue-"))
    ]


class Sourced(Protocol):
    """An outcome of a fill over one source, by the source's name."""

    @property
    def source(self) -> str: ...


def in_listing_order(lines: Mapping[str, str]) -> list[str]:
    """The lines by source as a command prints them, in the listing's order, the names' POSIX sort, which no pin fixes."""

    return [lines[name] for name in sorted(lines)]


def by_source(
    outcomes: Iterable[Sourced], *fields: str
) -> dict[str, tuple[object, ...]]:
    """Each source's outcome by the fields named, keyed by the source: the listing's order is the names' POSIX sort, which no pin fixes."""

    return {
        outcome.source: tuple(getattr(outcome, field) for field in fields)
        for outcome in outcomes
    }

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
"""

import asyncio
import os
import re
import signal
import threading
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from helpers.endpoint import TOKEN
from openai.types.chat import ChatCompletionMessageParam

from thirdviewbench.contracts.continuations import ContinuePrompts
from thirdviewbench.contracts.root import Style
from thirdviewbench.data.audit.call.retry import Clock
from thirdviewbench.data.build.compaction import Answer, Ask, NoAnswer
from thirdviewbench.data.build.continuations import Asker
from thirdviewbench.readers.needles import Needles
from thirdviewbench.retry import Retry
from thirdviewbench.workers import Endpoints, GroupedModel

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

        reported = None if "[no usage]" in text else REPORTED_TOKENS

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

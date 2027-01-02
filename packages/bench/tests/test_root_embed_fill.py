"""thirdviewbench root embed over scratch tiers under tmp_path with a stand-in embed call: the fill over each source's sessions table, the rows it writes to the source's embeddings table, and each refusal beside its passing control."""

import os
import signal
import sys
import threading
import time
import traceback
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.continuation import by_source, in_listing_order
from helpers.contracts import TIER_FILE as TIER_FILE_DOCUMENT
from helpers.embed import stand_in as embed_stand_in
from helpers.endpoint import BOTH, ENDPOINT_ARGV, ENDPOINTS, OTHER, grouped
from helpers.root_build import RECORDS, row_for

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.embed import Embedding, EmbedRequest
from thirdviewbench.contracts.refusal import Given, RefusalError
from thirdviewbench.contracts.store import (
    EMBEDDINGS_FILE,
    SESSIONS_FILE,
    TIER_FILE,
    EmbeddingRow,
    SessionRow,
    TierFile,
)
from thirdviewbench.data.audit.call.chat import Posting
from thirdviewbench.data.audit.call.retry import Retry
from thirdviewbench.data.build.embed import embed as fill
from thirdviewbench.data.build.embed.embed import (
    Calls,
    Filled,
    Options,
    Outgoing,
    Text,
    cut,
    embed,
    encoding,
    row_of,
    within_limit,
)
from thirdviewbench.data.build.folder.documents import yaml_bytes
from thirdviewbench.data.build.folder.listing import Listed
from thirdviewbench.data.store import (
    EMBEDDINGS_TABLE,
    SESSIONS_TABLE,
    read_rows,
    write_rows,
)
from thirdviewbench.readers.unread import is_there
from thirdviewbench.stopping import StoppedError
from thirdviewbench.workers import GroupedModel

CALLS = Calls(embed=embed_stand_in)
# The embedding model's id, as the call is asked for it and as every row carries it, bare.
MODEL_ID = "example-embedder"
# The model as the flag names it, on the tests' group; a row names the id alone.
MODEL = f"example:{MODEL_ID}"
OTHER_MODEL = "other-embedder"

# The two input values as the rows spell them, so a swap of the fill's own constants shows here.
RAW = "human_and_assistant_turns"
STRIPPED = "human_and_assistant_turns_without_shared_lines"

# The one harness marker the boilerplate strip's table names, planted after a turn's own word below.
HARNESS_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

# A wrapped source's lines, by where each sits against the shared-lines rule over ten sessions: the wrapper in all ten, padded in one; the 20-character line in all ten; the 19-character line in nine; the lines two and one of ten hold.
WRAPPER = "You are working in a sandboxed checkout of the repository."
AT_THE_LENGTH = "Answer with a patch."
UNDER_THE_LENGTH = "Never rewrite main."
AT_THE_SHARE = "The sandbox has no network access."
UNDER_THE_SHARE = "Leave the changelog as it is."
WRAPPED_SOURCE = "wrapped-source"

# Per wrapped session, by source id: its one turn as stored, the text the fill hands the route and what its row says went.
# The task line, the 19-character line, the line one of ten holds and a blank between kept lines stay in order; the turn of shared lines alone goes raw.
WRAPPED: dict[str, tuple[str, str, str]] = {
    "wrapped-0001": (
        f"{WRAPPER}\n{AT_THE_LENGTH}\nTask: fix the off-by-one in the pager.\n{UNDER_THE_LENGTH}",
        f"Task: fix the off-by-one in the pager.\n{UNDER_THE_LENGTH}",
        STRIPPED,
    ),
    "wrapped-0002": (
        f"{WRAPPER}\n{AT_THE_LENGTH}\n{AT_THE_SHARE}\nTask: make the CSV reader accept a trailing comma.\n{UNDER_THE_LENGTH}",
        f"Task: make the CSV reader accept a trailing comma.\n{UNDER_THE_LENGTH}",
        STRIPPED,
    ),
    "wrapped-0003": (
        f"{WRAPPER}\n{AT_THE_LENGTH}\nTask: stop the cache from growing without bound.\n{UNDER_THE_SHARE}\n{UNDER_THE_LENGTH}",
        f"Task: stop the cache from growing without bound.\n{UNDER_THE_SHARE}\n{UNDER_THE_LENGTH}",
        STRIPPED,
    ),
    "wrapped-0004": (
        f"{WRAPPER}\n{AT_THE_LENGTH}\nTask: let the config loader read a missing file as empty.\n{UNDER_THE_LENGTH}",
        f"Task: let the config loader read a missing file as empty.\n{UNDER_THE_LENGTH}",
        STRIPPED,
    ),
    "wrapped-0005": (
        f"{WRAPPER}\n{AT_THE_LENGTH}\nTask: order the search results by score, then by name.\n\n{UNDER_THE_LENGTH}",
        f"Task: order the search results by score, then by name.\n\n{UNDER_THE_LENGTH}",
        STRIPPED,
    ),
    "wrapped-0006": (
        f"{WRAPPER}\n{AT_THE_LENGTH}\n{AT_THE_SHARE}\nTask: retry the upload once on a timeout.\n{UNDER_THE_LENGTH}",
        f"Task: retry the upload once on a timeout.\n{UNDER_THE_LENGTH}",
        STRIPPED,
    ),
    "wrapped-0007": (
        f"{WRAPPER}\n{AT_THE_LENGTH}\nTask: make the date parser take a two-digit year.\n{UNDER_THE_LENGTH}",
        f"Task: make the date parser take a two-digit year.\n{UNDER_THE_LENGTH}",
        STRIPPED,
    ),
    "wrapped-0008": (
        f"{WRAPPER}\n{AT_THE_LENGTH}\nTask: close the socket when the handshake fails.\n{UNDER_THE_LENGTH}",
        f"Task: close the socket when the handshake fails.\n{UNDER_THE_LENGTH}",
        STRIPPED,
    ),
    "wrapped-0009": (
        f"{WRAPPER}\n{AT_THE_LENGTH}\nTask: keep the log line under one hundred characters.\n{UNDER_THE_LENGTH}",
        f"Task: keep the log line under one hundred characters.\n{UNDER_THE_LENGTH}",
        STRIPPED,
    ),
    "wrapped-0010": (
        f"   {WRAPPER}\n{AT_THE_LENGTH}",
        f"{WRAPPER}\n{AT_THE_LENGTH}",
        RAW,
    ),
}

# Six chat questions, one per session, so each sits in a sixth of the sessions, under the share.
CHAT_QUESTIONS = (
    "How do I rename a git branch?",
    "Why does my loop never end?",
    "What does a 502 mean here?",
    "How do I undo the last commit?",
    "Which port does the dev server use?",
    "Can a tuple hold a list?",
)


def message(
    role: str, kind: str, text: str, tool_calls: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """One survey message as a build record carries it, recorded, with the tool calls given."""

    return {
        "role": role,
        "kind": kind,
        "provenance": "recorded",
        "text": text,
        "tool_calls": tool_calls or [],
    }


def user(text: str) -> dict[str, Any]:
    """A human's message."""

    return message("user", "human", text)


def assistant(
    text: str, tool_calls: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """An assistant's message, with the tool calls given."""

    return message("assistant", "assistant", text, tool_calls)


class Tier:
    """A scratch public tier under tmp_path: its root, and the session rows planted per source, each plant rewriting the source's sessions table whole through the store's writer, as the build writes it.

    A session row is the build's own over a hand-written record, the committed chat record
    with the messages and the source name given, so a planted table is one the build could
    have written.
    """

    def __init__(
        self, root: Path, sources: tuple[str, ...] = ("chat-a", "agent-b")
    ) -> None:
        self.root = root
        self.rows: dict[str, list[SessionRow]] = {}
        for name in sources:
            self.source(name)

    def source(self, name: str) -> Path:
        """The source's folder, made with no table yet when it is new."""

        folder = self.root / "sources" / name
        if name not in self.rows:
            folder.mkdir(parents=True, exist_ok=True)
            self.rows[name] = []

        return folder

    def session(self, source: str, messages: list[dict[str, Any]]) -> str:
        """One more session of the messages under the source, its table rewritten. Returns the session id."""

        folder = self.source(source)
        number = sum(len(rows) for rows in self.rows.values()) + 1
        record = {
            **RECORDS[3],
            "source": {**RECORDS[3]["source"], "name": source},
            "source_id": f"{source}-{number:04d}",
            "messages": messages,
        }
        row = row_for(record)
        self.rows[source].append(row)
        write_rows(folder / SESSIONS_FILE, SESSIONS_TABLE, self.rows[source])

        return row.session_sha256

    def sessions(self, source: str, texts: Iterable[str]) -> list[str]:
        """One session per text under the source, each of one user message. Returns the ids."""

        return [self.session(source, [user(text)]) for text in texts]

    def table(self, source: str) -> Path:
        """The source's embeddings table path."""

        return self.source(source) / EMBEDDINGS_FILE

    def embeddings(self, source: str) -> list[EmbeddingRow]:
        """The source's embeddings rows as the store reads them, none when no table is there."""

        path = self.table(source)
        if not is_there(path):
            return []

        return read_rows(path, EMBEDDINGS_TABLE)

    def row_of(self, source: str, session: str) -> str:
        """The session's place in its source's sessions table as a fill line names it: the file and the row number, counted from one in the order the sessions were planted."""

        rows = [row.session_sha256 for row in self.rows[source]]

        return f"{SESSIONS_FILE} row {rows.index(session) + 1}"

    def by_session(self, source: str, model: str = MODEL_ID) -> dict[str, EmbeddingRow]:
        """The source's rows under the model by session id."""

        return {
            row.session_sha256: row
            for row in self.embeddings(source)
            if row.embed_model == model
        }

    def given(self) -> GivenFolder:
        """The tier as the command takes it from the parser."""

        return GivenFolder(Given(str(self.root)), self.root)

    def options(self, **changes: object) -> Options:
        """One fill's options over the tier under the tests' model and group with the stand-in call, the changes given over them."""

        fields: dict[str, Any] = {
            "root": self.given(),
            "endpoints": ENDPOINTS,
            "model": grouped(MODEL_ID),
            "calls": CALLS,
        }
        fields.update(changes)

        return Options(**fields)


def tier_at(tmp_path: Path, sources: tuple[str, ...] = ("chat-a", "agent-b")) -> Tier:
    """A public tier of the sources with nothing in them yet, under a data folder with no tier beside it."""

    return Tier(tmp_path / "data" / "public", sources)


def wrapped_tier(tmp_path: Path) -> tuple[Tier, dict[str, str]]:
    """A tier of the one wrapped source with its ten sessions planted in upstream order, and each session's id by its source id."""

    tier = tier_at(tmp_path, (WRAPPED_SOURCE,))
    by_upstream = {
        upstream: tier.session(WRAPPED_SOURCE, [user(turn)])
        for upstream, (turn, _, _) in WRAPPED.items()
    }

    return tier, by_upstream


def run(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int | str | None, list[str], list[str]]:
    """The command over argv: its exit code, its stdout lines, its stderr lines."""

    code: int | str | None = 0
    try:
        args = build_parser().parse_args(["root", *argv])
        args.run(args)
    except SystemExit as ending:
        code = ending.code

    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err.splitlines()


def requests_recorded(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The text of every request the fill hands the call from here on, by session id, read off the request itself as the call receives it, never off the fill's own record of the session: CALLS records them around the stand-in until the test ends."""

    sent: dict[str, str] = {}

    def recording(
        posting: Posting, requests: Iterable[EmbedRequest], window: int
    ) -> Iterator[Embedding | None]:
        assert isinstance(requests, Outgoing)
        sent.update(
            {
                text.session: sent_text
                for batch in requests.batches
                for text, sent_text in zip(
                    batch.sessions, batch.request.texts, strict=True
                )
            }
        )
        return embed_stand_in(posting, requests, window)

    monkeypatch.setattr(sys.modules[__name__], "CALLS", Calls(embed=recording))

    return sent


def with_stand_ins(monkeypatch: pytest.MonkeyPatch, **changes: object) -> None:
    """The command's fill run with the stand-in call and the changes given, so a command line exercises the fill without a route."""

    def embedding(options: Options) -> list[Filled]:
        return embed(replace(options, calls=CALLS, **changes))

    monkeypatch.setattr("thirdviewbench.data.build.cli.embed", embedding)


def counts(outcomes: list[Filled]) -> dict[str, tuple[object, ...]]:
    """Each fill's rows, added, replaced and calls, keyed by its source: the listing's order is the names' POSIX sort, which no pin fixes."""

    return by_source(outcomes, "rows", "added", "replaced", "calls")


def test_the_fills_stop_handler_sets_the_stop_before_the_conventions_raise() -> None:
    """A retry's wait is slept on a thread the loop's close would wait for: the handler the fill puts on the stop signals sets the stop first, so that thread wakes at once, then raises the convention's StoppedError with the signal's number, not drained."""

    stop = threading.Event()

    with pytest.raises(StoppedError) as stopped:
        fill.stopping(stop)(signal.SIGINT, None)

    assert (stop.is_set(), stopped.value.signum, stopped.value.drained) == (
        True,
        signal.SIGINT,
        False,
    )


def test_a_stop_signal_during_a_fill_sets_the_options_stop_and_leaves_the_table_unwritten(
    tmp_path: Path,
) -> None:
    """A SIGINT while the call runs ends the fill by the convention with the options' stop set, nothing written, and the handler found before it back in place.

    The call stands in for the route: it sends the process the signal and waits, where the
    handler raises in its place.
    """

    tier = tier_at(tmp_path)
    tier.session("chat-a", [user("Held until the signal.")])
    found = signal.getsignal(signal.SIGINT)

    def interrupting(
        posting: Posting, requests: Iterable[EmbedRequest], window: int
    ) -> Iterator[Embedding | None]:
        del posting, requests, window
        os.kill(os.getpid(), signal.SIGINT)
        for _ in range(500):
            time.sleep(0.01)
        raise AssertionError("the signal's handler did not raise")

    options = tier.options(calls=Calls(embed=interrupting))

    with pytest.raises(StoppedError) as stopped:
        embed(options)

    assert (options.stop.is_set(), stopped.value.signum) == (True, signal.SIGINT)
    assert signal.getsignal(signal.SIGINT) is found
    assert not tier.table("chat-a").exists()


def test_a_harness_line_in_one_sessions_turn_reaches_no_embedding_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The turns go to the route through the boilerplate strip: a harness marker line that one session of four carries, which the source's shared-lines filter leaves alone, is in no text the call receives, while the turn's own word is."""

    tier = tier_at(tmp_path)
    marked = tier.session("chat-a", [user(f"Alpha\n{HARNESS_MARKER}")])
    tier.sessions("chat-a", ["Beta.", "Gamma.", "Delta."])
    sent = requests_recorded(monkeypatch)

    embed(tier.options())

    assert len(sent) == 4
    assert sent[marked] == "Alpha"
    assert not any(HARNESS_MARKER in text for text in sent.values())


def test_the_text_embedded_is_the_human_and_assistant_turns_in_order_and_no_tool_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session of human, tool_result, assistant, human turns goes to the route as the three non-tool turns in order, each trimmed, joined by one blank line, the row tied to that text by its digest; the tool's output reaches no request.

    On a benchmark whose runs share one prompt, the assistant's words are what tells two runs
    apart, so the text is both sides' and never the first turn alone.
    """

    tier = tier_at(tmp_path)
    walked = tier.session(
        "agent-b",
        [
            user("  List the files here.  "),
            message("user", "tool_result", "a.txt\nb.txt\n"),
            assistant("Two files: a.txt and b.txt."),
            user("Delete the second."),
        ],
    )
    sent = requests_recorded(monkeypatch)

    (filled,) = [f for f in embed(tier.options()) if f.source == "agent-b"]

    text = "List the files here.\n\nTwo files: a.txt and b.txt.\n\nDelete the second."
    row = tier.by_session("agent-b")[walked]
    assert (filled.added, filled.problems, sent[walked]) == (1, [], text)
    assert "a.txt\nb.txt" not in sent[walked]
    assert (row.input, row.cut, row.input_sha256) == (
        RAW,
        False,
        Text(walked, text, RAW, False).sha256,
    )


def test_the_fill_embeds_the_human_and_assistant_turns_of_each_session_and_keeps_the_present_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fill over each source's sessions table writes one row per session from its human and assistant turns in order, a system message and a tool result skipped, tied to the text by its digest.

    A second fill writes nothing new, and a fill after new sessions arrive embeds those alone
    with the earlier rows kept as they were.

    A session with no human or assistant text, a request the route fails, one it holds and a vector of another
    length than the model's rows hold are each one named problem, the source's other rows
    written all the same, and the calls count the route calls the records report, a failed
    request's retries among them. Each session goes in a request of its own here, so every
    problem kind shows by its session.
    """

    tier = tier_at(tmp_path)
    asked = tier.session(
        "chat-a", [user("How do I rename a git branch?"), assistant("git branch -m")]
    )
    renamed = tier.session(
        "agent-b",
        [
            message("system", "system", "You are an agent."),
            user("Rename the branch."),
            assistant("", [{"name": "git", "arguments": {"branch": "-m"}}]),
        ],
    )
    options = tier.options(batch=1, retry=Retry(retries=2))

    first = embed(options)

    assert by_source(first, "rows", "added", "cut", "calls", "problems") == {
        "agent-b": (1, 1, 0, 1, []),
        "chat-a": (1, 1, 0, 1, []),
    }
    chat_rows = tier.embeddings("chat-a")
    agent_rows = tier.embeddings("agent-b")
    assert [
        (
            row.source,
            row.session_sha256,
            row.embed_model,
            row.input,
            row.cut,
            row.tokens,
        )
        for row in chat_rows
    ] == [("chat-a", asked, MODEL_ID, RAW, False, None)]
    assert [
        (row.session_sha256, row.tokens, len(row.vector)) for row in agent_rows
    ] == [(renamed, None, 4)]
    assert (
        chat_rows[0].input_sha256
        == Text(
            asked, "How do I rename a git branch?\n\ngit branch -m", RAW, False
        ).sha256
    )
    before = {
        path: path.read_bytes()
        for path in tier.root.glob(f"sources/*/{EMBEDDINGS_FILE}")
    }

    second = embed(options)

    assert by_source(second, "added", "replaced", "calls", "problems") == dict.fromkeys(
        ("agent-b", "chat-a"), (0, 0, 0, [])
    )
    assert {path: path.read_bytes() for path in before} == before

    added = tier.session("chat-a", [user("Another question? [same]")])
    silent = tier.session(
        "chat-a",
        [user("  "), message("user", "tool_result", "No one asked."), assistant("")],
    )
    failing = tier.session("chat-a", [user("This one [fail]")])
    held = tier.session("chat-a", [user("This one [hold]")])
    wide = tier.session("chat-a", [user("This one [wide]")])
    with_stand_ins(monkeypatch, retry=Retry(retries=2), batch=1)

    code, out, err = run(
        ["embed", str(tier.root), "--model", MODEL, *ENDPOINT_ARGV], capsys
    )

    assert (code, out) == (
        1,
        in_listing_order(
            {
                "agent-b": "agent-b: 1 row(s), 0 added, 0 replaced, 0 cut, 0 call(s)",
                "chat-a": "chat-a: 2 row(s), 1 added, 0 replaced, 0 cut, 6 call(s)",
            }
        ),
    )
    reasons = {
        tier.row_of(
            "chat-a", silent
        ): "no human or assistant message with text to embed",
        failing: "the route failed the request after 3 call(s): HTTP 503",
        held: "the route held the request until ",
        wide: "a vector of length 5 beside the model's 4",
    }
    prefixes = [f"chat-a/{where}: {reason}" for where, reason in reasons.items()]
    assert [any(line.startswith(prefix) for line in err) for prefix in prefixes] == [
        True
    ] * 4
    assert (len(err), err[-1]) == (5, f"4 problem(s) under {tier.root}")
    after = tier.embeddings("chat-a")
    assert [row for row in after if row.session_sha256 == asked] == chat_rows
    assert [
        (row.session_sha256, row.vector) for row in after if row.session_sha256 == added
    ] == [(added, [1.0, 0.0, 0.0, 0.0])]
    assert tier.embeddings("agent-b") == agent_rows


def test_a_session_whose_text_moved_is_embedded_again_and_its_row_replaced_in_place(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row is tied to the text it embeds by its digest: when the source's shared lines move with the sessions beside it, a session whose text moved is embedded again and its row replaced, one whose text stands is skipped, and a rerun buys nothing.

    Two sessions of three open with a wrapper, shared at two thirds, so their rows go stripped;
    eight plain sessions arrive, the wrapper falls to two of eleven, under the fifth, and the two
    texts move to raw: two replaced, eight added, one call, the command's line saying so.
    """

    tier = tier_at(tmp_path, ("agent-b",))
    wrapper = "You are in the sandbox checkout."
    pager = tier.session("agent-b", [user(f"{wrapper}\nFix the pager.")])
    lexer = tier.session("agent-b", [user(f"{wrapper}\nFix the lexer.")])
    timer = tier.session("agent-b", [user("Fix the timer.")])
    options = tier.options()

    (wrapped,) = embed(options)

    assert (wrapped.rows, wrapped.added, wrapped.replaced, wrapped.calls) == (
        3,
        3,
        0,
        1,
    )
    rows = tier.by_session("agent-b")
    assert {sid: rows[sid].input for sid in (pager, lexer, timer)} == {
        pager: STRIPPED,
        lexer: STRIPPED,
        timer: RAW,
    }
    standing = rows[timer]

    tier.sessions("agent-b", [f"Fix the part number {number}." for number in range(8)])
    with_stand_ins(monkeypatch)
    code, out, err = run(
        ["embed", str(tier.root), "--model", MODEL, *ENDPOINT_ARGV], capsys
    )

    assert (code, out, err) == (
        0,
        ["agent-b: 11 row(s), 8 added, 2 replaced, 0 cut, 1 call(s)"],
        [],
    )
    rows = tier.by_session("agent-b")
    assert {sid: rows[sid].input for sid in (pager, lexer, timer)} == {
        pager: RAW,
        lexer: RAW,
        timer: RAW,
    }
    assert (
        rows[pager].input_sha256
        == Text(pager, f"{wrapper}\nFix the pager.", RAW, False).sha256
    )
    assert rows[timer] == standing
    assert len(rows) == 11

    (rerun,) = embed(options)

    assert (rerun.rows, rerun.added, rerun.replaced, rerun.calls) == (11, 0, 0, 0)


def test_a_replacement_the_route_failed_leaves_no_stale_row_and_the_check_sees_the_session_without_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial refresh: the shared lines move, two texts go for replacement and the route fails their request while the new sessions' requests succeed.

    The two stale rows are dropped rather than kept as current, the failed sessions are the
    fill's problems, and root check reads the source as two sessions without a row, its pairs
    unchecked, instead of pairing over vectors of texts the rows no longer embed.
    """

    tier = tier_at(tmp_path, ("agent-b",))
    wrapper = "You are in the sandbox checkout."
    pager = tier.session("agent-b", [user(f"{wrapper}\nFix the pager.")])
    lexer = tier.session("agent-b", [user(f"{wrapper}\nFix the lexer.")])
    timer = tier.session("agent-b", [user("Fix the timer.")])

    (wrapped,) = embed(tier.options())

    assert (wrapped.rows, wrapped.added, wrapped.replaced) == (3, 3, 0)
    standing = tier.by_session("agent-b")[timer]

    tier.sessions("agent-b", [f"Fix the part number {number}." for number in range(8)])

    def failing_the_wrapped(
        posting: Posting, requests: Iterable[EmbedRequest], window: int
    ) -> Iterator[Embedding | None]:
        assert isinstance(requests, Outgoing)
        for batch in requests.batches:
            if any(text.startswith(wrapper) for text in batch.request.texts):
                batch.request.texts[0] = f"{batch.request.texts[0]} [fail]"
        return embed_stand_in(posting, requests, window)

    monkeypatch.setattr(
        sys.modules[__name__], "CALLS", Calls(embed=failing_the_wrapped)
    )
    with_stand_ins(monkeypatch, batch=2, retry=Retry(retries=0))
    code, out, err = run(
        ["embed", str(tier.root), "--model", MODEL, *ENDPOINT_ARGV], capsys
    )

    assert (code, out) == (
        1,
        ["agent-b: 9 row(s), 8 added, 0 replaced, 0 cut, 5 call(s)"],
    )
    assert sorted(line.split(":")[0] for line in err[:-1]) == sorted(
        [f"agent-b/{pager}", f"agent-b/{lexer}"]
    )
    assert all(
        line.endswith("the route failed the request after 1 call(s): HTTP 503")
        for line in err[:-1]
    )
    assert err[-1] == f"2 problem(s) under {tier.root}"
    rows = tier.by_session("agent-b")
    assert pager not in rows and lexer not in rows
    assert rows[timer] == standing
    assert len(rows) == 9

    code, out, err = run(["check", str(tier.root)], capsys)

    assert code == 1
    assert any(
        line
        == "embeddings: sources/agent-b: 2 session(s) without a row under model 1 of 1: sessions.parquet row(s) 1, 2"
        for line in err
    )


def test_a_row_whose_text_stands_while_its_input_kind_moved_is_rewritten_with_its_vector_kept(
    tmp_path: Path,
) -> None:
    """What would drift silently: an incremental table and a fresh fill differing in what a row says went, the text and the vector equal.

    Two sessions close on one line, one of them with ten thousand words before it, so under a
    known model's cut the line lies past the text sent; a third session without the line arrives,
    the line becomes shared, and the long session's text sent stands while its input kind moves
    to the stripped one: its row is rewritten with the vector kept and no request, the short
    session's text moved and is embedded again, and the table's bytes equal a fresh fill's over
    the three.
    """

    closing = "Reply with a patch and nothing else."
    turns = [
        f"{'word ' * 10000}\n{closing}",
        f"Fix the pager.\n{closing}",
        "Fix the lexer.",
    ]
    known = "text-embedding-3-small"
    grown = tier_at(tmp_path / "grown", ("agent-b",))
    long_one, short_one = grown.sessions("agent-b", turns[:2])
    options = grown.options(model=grouped("text-embedding-3-small"))

    (first,) = embed(options)

    before = grown.by_session("agent-b", known)
    assert (first.added, first.cut, first.calls) == (2, 1, 1)
    assert [(before[sid].input, before[sid].cut) for sid in (long_one, short_one)] == [
        (RAW, True),
        (RAW, False),
    ]

    grown.session("agent-b", [user(turns[2])])
    (second,) = embed(options)

    after = grown.by_session("agent-b", known)
    assert (second.rows, second.added, second.replaced, second.cut, second.calls) == (
        3,
        1,
        2,
        1,
        1,
    )
    assert after[long_one] == before[long_one].model_copy(update={"input": STRIPPED})
    assert after[short_one].input == STRIPPED
    assert after[short_one].input_sha256 != before[short_one].input_sha256

    fresh = tier_at(tmp_path / "fresh", ("agent-b",))
    fresh.sessions("agent-b", turns)
    embed(fresh.options(model=grouped("text-embedding-3-small")))

    assert fresh.table("agent-b").read_bytes() == grown.table("agent-b").read_bytes()


def test_a_vector_of_another_length_stops_the_source_before_the_rest_is_paid_for(
    tmp_path: Path,
) -> None:
    """A vector of another length than the model's rows hold means every later one would be refused too, so the source's requests stop at the first, the rest named unsent.

    Under a window and a batch of one that is one call for three such sessions.
    """

    tier = tier_at(tmp_path)
    tier.session("chat-a", [user("Four wide.")])
    options = tier.options(window=1, batch=1)
    embed(options)
    for number in range(3):
        tier.session("chat-a", [user(f"Five wide {number} [wide]")])

    (filled,) = [outcome for outcome in embed(options) if outcome.source == "chat-a"]

    assert (filled.rows, filled.added, filled.calls) == (1, 0, 1)
    assert [problem.split(": ", 1)[1] for problem in filled.problems] == [
        "a vector of length 5 beside the model's 4",
        "2 text(s) not sent after a vector of another length",
    ]


def test_long_turns_are_cut_to_a_known_models_limit_and_sent_whole_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turns that together pass a known model's limit are a 400 the request's record fails on, so the text is cut before it goes; a model the table does not know sends the turns whole.

    The cut is to the first 8191 tokens of the model's encoding, TOKEN_LIMIT under cl100k_base, counted over the joined turns; the unlisted model's limit is the
    route's to refuse, never a silent cut. Both read off the text handed to the call, the row
    marking the cut and the source's count saying it.
    """

    tier = tier_at(tmp_path)
    long_chat = tier.session(
        "chat-a", [user("word " * 5000), assistant("word " * 5000)]
    )
    long_agent = tier.session(
        "agent-b", [user("word " * 5000), assistant("word " * 5000)]
    )
    short = tier.session("agent-b", [user("Short.")])
    sent = requests_recorded(monkeypatch)

    uncut = embed(tier.options())
    sent_uncut = dict(sent)
    sent.clear()
    by_tokens = embed(tier.options(model=grouped("text-embedding-3-small")))

    assert by_source(uncut, "added", "cut") == {"agent-b": (2, 0), "chat-a": (1, 0)}
    assert by_source(by_tokens, "added", "cut") == {"agent-b": (2, 1), "chat-a": (1, 1)}
    rows = {
        (row.session_sha256, row.embed_model): row
        for source in ("agent-b", "chat-a")
        for row in tier.embeddings(source)
    }
    assert (rows[long_chat, MODEL_ID].cut, sent_uncut[long_chat].count("word")) == (
        False,
        10000,
    )
    assert (
        rows[long_agent, "text-embedding-3-small"].cut,
        len(encoding("cl100k_base").encode_ordinary(sent[long_agent])),
    ) == (True, 8191)
    assert (
        rows[short, MODEL_ID].cut,
        rows[short, "text-embedding-3-small"].cut,
    ) == (False, False)


@pytest.mark.parametrize(
    ("words", "suffix"),
    [
        (8188, "\u65e5\u672c\u8a9e\u306e\u6587\u7ae0\u3067\u3059"),
        (8187, "\u0939\u093f\u0928\u094d\u0926\u0940"),
    ],
    ids=[
        "a token ending inside a Japanese character",
        "a token ending inside a Devanagari character",
    ],
)
def test_the_cut_ends_on_a_whole_character_and_re_encodes_within_the_limit(
    words: int, suffix: str
) -> None:
    """The first 8191 tokens of a text can end inside a multi-byte character, so the cut backs off to a prefix that ends on a whole one, still within the limit.

    The text sent is a prefix of the turn, whole characters only, that re-encodes to at most the
    limit and close to it: a Japanese sentence and a Devanagari word after the words, each with
    token 8191 ending inside a character and the prefix one token shorter whole, re-encoding to
    8190. A whole prefix re-encoding past the limit, the re-encoding guard's own case, is the
    LongerAtTheEnd pin below: no prefix of the real encoding has shown it.
    """

    text = "word " * words + suffix
    coder = encoding("cl100k_base")

    kept, was_cut = cut(text, "text-embedding-3-small")

    assert was_cut
    assert text.startswith(kept)
    assert "\ufffd" not in kept
    assert 8189 <= len(coder.encode_ordinary(kept)) <= 8191


class LongerAtTheEnd:
    """A coder of one token per byte, except that a text ending in 'a' re-encodes with one token more: a prefix cut after an 'a' comes back longer than it went, the case the re-encoding check is for."""

    def decode_bytes(self, tokens: list[int]) -> bytes:
        return bytes(tokens)

    def encode_ordinary(self, text: str) -> list[int]:
        tokens = list(text.encode())
        if text.endswith("a"):
            tokens.append(ord("a"))

        return tokens


def test_the_cut_backs_off_when_a_clean_prefix_re_encodes_past_the_limit() -> None:
    """A prefix of whole characters can still re-encode to more tokens than it held, so the cut re-encodes and backs off until the count is within the limit.

    The real encoding's prefixes have not shown the case, a byte prefix at a token boundary
    re-encoding to the same tokens, so a coder built to need the check is the pin.
    """

    coder = LongerAtTheEnd()
    tokens = coder.encode_ordinary("b" * 8190 + "a" + "b" * 10)

    kept = within_limit(coder, tokens)

    assert kept == "b" * 8190
    assert len(coder.encode_ordinary(kept)) == 8190


def test_a_second_model_adds_its_own_rows_beside_the_first_and_a_table_the_reader_refuses_is_left_alone(
    tmp_path: Path,
) -> None:
    """A fill under another model embeds every session again under that model, two rows per session in one table; a table the reader refuses is one problem naming the source, the place and the kind, and its file is not touched."""

    tier = tier_at(tmp_path)
    tier.session("chat-a", [user("One.")])
    tier.sessions("agent-b", ["Two.", "Three."])
    options = tier.options()
    embed(options)

    other = embed(replace(options, model=grouped("other-embedder")))

    assert by_source(other, "rows", "added", "calls", "problems") == {
        "agent-b": (4, 2, 1, []),
        "chat-a": (2, 1, 1, []),
    }
    odd = tier.table("chat-a")
    pq.write_table(pa.table({"session_sha256": ["0" * 64]}), odd)
    bytes_before = odd.read_bytes()

    third = embed(options)

    assert counts(third) == {"agent-b": (4, 0, 0, 0), "chat-a": (0, 0, 0, 0)}
    assert by_source(third, "problems")["chat-a"] == (
        ["chat-a: row 1: source: Field required"],
    )
    assert odd.read_bytes() == bytes_before


def test_a_fill_under_another_group_reuses_the_rows_of_the_same_id_and_the_row_names_no_group(
    tmp_path: Path,
) -> None:
    """A row is keyed by the model id alone, so a fill of the same id under another endpoint group reuses the rows the first group filled and buys the new session alone; no row carries a group name.

    What would drift silently: a row keyed by NAME:model would make renaming --endpoint's group
    buy every session anew and put a local flag's name into the published table.
    """

    tier = tier_at(tmp_path)
    first = tier.session("agent-b", [user("One.")])
    under_example = tier.options(endpoints=BOTH)
    under_other = replace(under_example, model=grouped(MODEL_ID, OTHER))
    embed(under_example)
    second = tier.session("agent-b", [user("Two.")])

    other = embed(under_other)
    example = embed(under_example)

    assert counts(other) == {"agent-b": (2, 1, 0, 1), "chat-a": (0, 0, 0, 0)}
    assert counts(example) == {"agent-b": (2, 0, 0, 0), "chat-a": (0, 0, 0, 0)}
    assert sorted(
        (row.session_sha256, row.embed_model) for row in tier.embeddings("agent-b")
    ) == sorted([(first, MODEL_ID), (second, MODEL_ID)])
    assert ":" not in "".join(row.embed_model for row in tier.embeddings("agent-b"))


@pytest.mark.parametrize(
    ("declared", "refused"),
    [("other-embedder", True), (MODEL_ID, False), (None, False)],
    ids=["another-id", "the-models-id", "none-declared"],
)
def test_a_tier_file_naming_another_embedder_than_the_models_id_refuses_the_fill_by_place(
    tmp_path: Path, declared: str | None, refused: bool
) -> None:
    """tier.yaml names the embedder by id alone and --model supplies its endpoint group, so a tier whose tier.yaml names another id than --model's is refused at tier.yaml before any call, and one naming --model's id, or none, fills.

    What would drift silently: with the group gone from tier.yaml, a fill under a model the tier
    never declared would land rows the near-duplicate check never reads.
    """

    tier = tier_at(tmp_path, ("agent-b",))
    tier.session("agent-b", [user("One.")])
    embedder = (
        None if declared is None else {"embedder": declared, "near_duplicate": 0.9}
    )
    (tier.root / TIER_FILE).write_bytes(
        yaml_bytes(TierFile.model_validate({**TIER_FILE_DOCUMENT, **(embedder or {})}))
    )

    if not refused:
        assert counts(embed(tier.options())) == {"agent-b": (1, 1, 0, 1)}
        return

    with pytest.raises(ValueError) as refusal:
        embed(tier.options())

    assert str(refusal.value) == (
        "tier.yaml: embedder names another id than --model, which names its endpoint group"
    )
    assert tier.embeddings("agent-b") == []


def test_the_fill_drops_the_lines_a_fifth_of_a_sources_sessions_share_and_the_row_names_the_text_embedded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Surveyed agentic sources open their sessions with a harness wrapper, which made unrelated sessions near duplicates, so the fill drops a source's shared lines from the text it embeds and from nothing stored.

    Over the wrapped source of ten sessions: a trimmed line of 20 characters or more that two
    sessions or more and 20 percent of the sessions hold goes, compared after trimming, the line
    two of ten hold and the line of exactly 20 included; the line of 19 characters, the line one
    of ten holds, the task line and a blank line between kept lines stay in their order; the one
    turn of shared lines alone goes raw; each row's input names which text went, the call is
    handed that text, and the row's tokens are None; and the sessions table is byte for byte as
    it was.
    """

    tier, by_upstream = wrapped_tier(tmp_path)
    table = tier.source(WRAPPED_SOURCE) / SESSIONS_FILE
    stored = table.read_bytes()
    sent = requests_recorded(monkeypatch)

    (wrapped,) = embed(tier.options())

    assert (wrapped.rows, wrapped.added, wrapped.cut, wrapped.problems) == (
        10,
        10,
        0,
        [],
    )
    assert {upstream: sent[sid] for upstream, sid in by_upstream.items()} == {
        upstream: text for upstream, (_, text, _) in WRAPPED.items()
    }
    rows = tier.by_session(WRAPPED_SOURCE)
    assert {upstream: rows[sid].input for upstream, sid in by_upstream.items()} == {
        upstream: which for upstream, (_, _, which) in WRAPPED.items()
    }
    assert {row.tokens for row in rows.values()} == {None}
    assert table.read_bytes() == stored


def test_two_fills_agree_on_the_shared_lines_and_the_table_holds_one_order_whatever_made_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shared lines come from the source's sessions alone, so two fills agree byte for byte; the table's rows are ordered by model and session, so a fill that added a row late writes the bytes of one that had every session at once.

    A fill of a second tier of the same sessions writes the same bytes, a rerun writes nothing, a
    fill with one row missing reads the shared lines over every session and is handed that
    session's stripped text, writing the first fill's bytes again, and a second model is handed
    the same texts, its rows beside the first's under both input values.
    """

    first, by_upstream = wrapped_tier(tmp_path / "first")
    second, _ = wrapped_tier(tmp_path / "second")
    missing = by_upstream["wrapped-0001"]
    sent = requests_recorded(monkeypatch)
    options = first.options()
    embed(options)
    under_model = dict(sent)
    sent.clear()

    embed(second.options())

    written = first.table(WRAPPED_SOURCE).read_bytes()
    assert second.table(WRAPPED_SOURCE).read_bytes() == written
    assert sent == under_model
    sent.clear()

    (rerun,) = embed(options)

    assert (rerun.added, rerun.replaced, rerun.calls, sent) == (0, 0, 0, {})
    assert first.table(WRAPPED_SOURCE).read_bytes() == written
    present = [
        row for row in first.embeddings(WRAPPED_SOURCE) if row.session_sha256 != missing
    ]
    write_rows(first.table(WRAPPED_SOURCE), EMBEDDINGS_TABLE, present)

    (partial,) = embed(options)

    assert (partial.added, partial.replaced, sent) == (
        1,
        0,
        {missing: WRAPPED["wrapped-0001"][1]},
    )
    assert first.table(WRAPPED_SOURCE).read_bytes() == written
    sent.clear()

    embed(replace(options, model=grouped("other-embedder")))

    assert sent == under_model
    rows = first.embeddings(WRAPPED_SOURCE)
    assert Counter((row.embed_model, row.input) for row in rows) == {
        (MODEL_ID, STRIPPED): 9,
        (MODEL_ID, RAW): 1,
        (OTHER_MODEL, STRIPPED): 9,
        (OTHER_MODEL, RAW): 1,
    }
    assert [(row.embed_model, row.session_sha256) for row in rows] == sorted(
        (row.embed_model, row.session_sha256) for row in rows
    )


def test_a_source_under_three_sessions_with_a_turn_or_sharing_no_line_strips_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The strip is selective: a source sharing no line of 20 characters, or under three sessions with a turn to embed, goes raw, and a session of a tool result alone counts in no share.

    Six chats sharing only a line under 20 characters go raw; three sessions opening alike meet
    the floor and go stripped, the assistant's reply kept after the task; two sessions opening
    alike beside a session of a tool result alone stay under the floor and go raw, since the
    turnless session lifts no source over it.
    """

    tier = tier_at(tmp_path, ("chat-a", "agent-b", "tool-c"))
    chats = {
        tier.session("chat-a", [user(f"{question}\nThanks in advance.")]): (
            f"{question}\nThanks in advance."
        )
        for question in CHAT_QUESTIONS
    }
    agents = {
        tier.session(
            "agent-b",
            [
                user(f"You are in the sandbox checkout.\nFix the {part}."),
                assistant(f"The {part} is fixed."),
            ],
        ): f"Fix the {part}.\n\nThe {part} is fixed."
        for part in ("pager", "lexer", "timer")
    }
    tools = {
        tier.session(
            "tool-c", [user(f"The tool runs with no network access.\nList the {what}.")]
        ): (f"The tool runs with no network access.\nList the {what}.")
        for what in ("ports", "users")
    }
    silent = tier.session(
        "tool-c", [message("user", "tool_result", "Nothing was asked.")]
    )
    sent = requests_recorded(monkeypatch)

    outcomes = embed(tier.options())

    assert sent == {**chats, **agents, **tools}
    assert by_source(outcomes, "added", "problems") == {
        "agent-b": (3, []),
        "chat-a": (6, []),
        "tool-c": (
            2,
            [
                f"tool-c/{tier.row_of('tool-c', silent)}: no human or assistant message with text to embed"
            ],
        ),
    }
    inputs = {
        row.session_sha256: row.input
        for source in ("chat-a", "agent-b", "tool-c")
        for row in tier.embeddings(source)
    }
    assert inputs == {
        **dict.fromkeys(chats, RAW),
        **dict.fromkeys(agents, STRIPPED),
        **dict.fromkeys(tools, RAW),
    }


def test_a_line_one_session_alone_holds_is_never_shared_however_few_the_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shared means held by two sessions or more: in a source of three, one session's own line is a third of them, over the percent, and without this floor it would go.

    Three sessions whose long first lines are each their own, over one short closing line, go raw
    whole, nothing dropped; without the floor each would be cut to the short closing line.
    """

    tier = tier_at(tmp_path)
    turns = {
        tier.session(
            "agent-b", [user(f"{task}\nReply briefly.")]
        ): f"{task}\nReply briefly."
        for task in (
            "Rename the branch to feat/pager.",
            "Delete the stale lockfile.",
            "Bump the minor version.",
        )
    }
    sent = requests_recorded(monkeypatch)

    outcomes = embed(tier.options())

    assert sent == turns
    assert by_source(outcomes, "added", "problems") == {
        "agent-b": (3, []),
        "chat-a": (0, []),
    }
    assert {row.session_sha256: row.input for row in tier.embeddings("agent-b")} == (
        dict.fromkeys(turns, RAW)
    )


def test_a_line_two_sessions_hold_stays_once_they_are_under_a_fifth_of_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two sessions clear the two-session condition on their own, so the fifth is what decides a line two of eleven hold: an eleventh wrapped session beside the ten puts it under the share, and it stays in both texts.

    The eleventh session's own text, and the other eight, go as over the ten.
    """

    tier, by_upstream = wrapped_tier(tmp_path)
    task = "Task: add a timeout to the health check."
    eleventh = tier.session(
        WRAPPED_SOURCE,
        [user(f"{WRAPPER}\n{AT_THE_LENGTH}\n{task}\n{UNDER_THE_LENGTH}")],
    )
    sent = requests_recorded(monkeypatch)

    embed(tier.options())

    expected = {
        by_upstream[upstream]: text for upstream, (_, text, _) in WRAPPED.items()
    }
    for upstream in ("wrapped-0002", "wrapped-0006"):
        expected[by_upstream[upstream]] = (
            f"{AT_THE_SHARE}\n{expected[by_upstream[upstream]]}"
        )
    expected[eleventh] = f"{task}\n{UNDER_THE_LENGTH}"
    assert sent == expected


def test_a_line_repeated_inside_one_turn_counts_once_so_one_session_cannot_make_it_shared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A line counts once per session, so a session repeating one long line twice does not meet the two-session condition by itself: both repeats stay beside the wrapper all three share, which goes."""

    tier = tier_at(tmp_path)
    wrapper = "You are in the sandbox checkout."
    repeated = "Mind the retry budget on every call."
    turns = {
        tier.session(
            "agent-b", [user(f"{wrapper}\n{repeated}\n{repeated}\nFix the pager.")]
        ): f"{repeated}\n{repeated}\nFix the pager.",
        tier.session("agent-b", [user(f"{wrapper}\nFix the lexer.")]): "Fix the lexer.",
        tier.session("agent-b", [user(f"{wrapper}\nFix the timer.")]): "Fix the timer.",
    }
    sent = requests_recorded(monkeypatch)

    embed(tier.options())

    assert sent == turns


def test_the_rows_tokens_are_none_whether_or_not_the_reply_reports_a_usage(
    tmp_path: Path,
) -> None:
    """The route counts a request's texts together, so no row has a count of its own: None with a reported usage and None without, never a zero, through the write and the read.

    Each session goes in a request of its own here, so one request reports a usage and the other
    none.
    """

    tier = tier_at(tmp_path)
    counted = tier.session("chat-a", [user("Seven words make this text up here.")])
    uncounted = tier.session("chat-a", [user("Nothing counted here [no usage]")])

    embed(tier.options(batch=1))

    rows = tier.by_session("chat-a")
    assert (rows[counted].tokens, rows[uncounted].tokens) == (None, None)
    assert [len(rows[sid].vector) for sid in (counted, uncounted)] == [4, 4]


def test_a_record_carrying_another_count_of_vectors_than_texts_loses_that_request_alone(
    tmp_path: Path,
) -> None:
    """A record of another count of vectors than its request's texts is that request's problem, one line per session in it; the fill goes on with the source's other requests and the sources after it.

    The sessions go in table order, two a request, so the marked session's request mate is the
    one planted after it.
    """

    tier = tier_at(tmp_path)
    marked = tier.session(
        "chat-a", [user("One vector too many comes back [extra vector].")]
    )
    mate = tier.session("chat-a", [user("Plain chat text 0.")])
    kept = tier.session("chat-a", [user("Plain chat text 1.")])
    beside = tier.session("agent-b", [user("The source after it.")])

    filled = embed(tier.options(batch=2))

    problems = [
        f"chat-a/{sid}: the record carries 3 vector(s) for 2 text(s)"
        for sid in (marked, mate)
    ]
    assert by_source(filled, "rows", "added", "calls", "problems") == {
        "agent-b": (1, 1, 1, []),
        "chat-a": (1, 1, 2, problems),
    }
    assert [row.session_sha256 for row in tier.embeddings("chat-a")] == [kept]
    assert [row.session_sha256 for row in tier.embeddings("agent-b")] == [beside]


def test_a_turn_of_a_code_point_the_regex_engines_part_on_is_embedded_as_the_contract_reads_it(
    tmp_path: Path,
) -> None:
    """A turn of U+FEFF alone passes the contract's NonEmpty, so the call takes it and its row is written beside the valid session's; a turn of U+0085 alone is whitespace to the turn reader and no text to embed.

    JavaScript's own whitespace class read U+FEFF as blank, so the bun worker refused the request and
    the fill stopped on it.
    """

    tier = tier_at(tmp_path)
    plain = tier.session("chat-a", [user("A plain text.")])
    mark = tier.session("chat-a", [user("\ufeff")])
    next_line = tier.session("chat-a", [user("\x85")])

    (filled,) = [
        outcome for outcome in embed(tier.options()) if outcome.source == "chat-a"
    ]

    assert (filled.rows, filled.added, filled.calls, filled.problems) == (
        2,
        2,
        1,
        [
            f"chat-a/{tier.row_of('chat-a', next_line)}: no human or assistant message with text to embed"
        ],
    )
    assert sorted(row.session_sha256 for row in tier.embeddings("chat-a")) == sorted(
        [plain, mark]
    )


def test_the_fill_sends_the_sessions_in_batches_and_lays_each_vector_on_its_own_session(
    tmp_path: Path,
) -> None:
    """One request per batch of sessions, the owner's call budget, so five sessions under a batch of two are three calls and not five.

    Each row's vector is its own text's by its place in the answer, whichever request the
    session's table position puts it in; a batched row's tokens stay None, since the reply
    counts the texts together; and a failed request is one problem per session in it, the other
    source's rows written all the same.
    """

    tier = tier_at(tmp_path)
    same = tier.session("chat-a", [user("The first text, marked [same].")])
    near = tier.session("chat-a", [user("The second text, marked [near].")])
    tier.sessions("chat-a", [f"Plain text number {number}." for number in range(3)])
    lost = tier.sessions(
        "agent-b", ["The failing one [fail].", "Beside the failing one."]
    )

    filled = embed(tier.options(batch=2, retry=Retry(retries=2)))

    assert by_source(filled, "rows", "added", "calls") == {
        "agent-b": (0, 0, 3),
        "chat-a": (5, 5, 3),
    }
    assert by_source(filled, "problems")["agent-b"] == (
        [
            f"agent-b/{sid}: the route failed the request after 3 call(s): HTTP 503"
            for sid in lost
        ],
    )
    rows = tier.by_session("chat-a")
    assert [round(x, 6) for x in rows[same].vector] == [1.0, 0.0, 0.0, 0.0]
    assert [round(x, 6) for x in rows[near].vector] == [0.8, 0.6, 0.0, 0.0]
    assert len({tuple(row.vector) for row in rows.values()}) == 5
    assert {row.tokens for row in rows.values()} == {None}
    assert not tier.table("agent-b").exists()


def test_a_record_naming_another_model_than_asked_is_refused_by_position_and_its_words_reach_no_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record naming another requested_model than the --model flag's once reached the row's contract, whose refusal printed pydantic's message with the echoed value in it.

    The echo is held to the flag before any row is made, and the line is the request's position
    and fixed words: the record's words reach no line, and no table is written. The echo is an id
    of the record's shape, which holds a model to no whitespace: one with spaces never makes a
    record at all.
    """

    tier = tier_at(tmp_path)
    tier.session("chat-a", [user("Session one.")])
    monkeypatch.setenv("STAND_IN_REQUESTED_MODEL", "planted-other-embedder")
    with_stand_ins(monkeypatch)

    code, out, err = run(
        ["embed", str(tier.root), "--model", MODEL, *ENDPOINT_ARGV], capsys
    )

    assert (code, out) == (1, [])
    assert err == [
        "root embed: request 1 of 1: the record names another model than asked"
    ]
    assert not tier.table("chat-a").exists()


def test_a_row_the_contract_refuses_chains_no_input_into_the_traceback() -> None:
    """row_of holds the row one vector of a record makes to the row's contract: the session the row refuses stands in no line of the formatted traceback, which once carried pydantic's report as the cause, its input_value among it."""

    planted = "/example/planted-name"
    record = Embedding.model_validate(
        {
            "id": planted,
            "requested_model": "model-a",
            "vectors": [[0.1, 0.2]],
            "input_tokens": 3,
            "attempts": 1,
            "failure": None,
            "hold": None,
        }
    )
    session = "planted-session-id"
    text = Text(session=session, text="hello", input=RAW, cut=False)

    with pytest.raises(RefusalError) as refused:
        row_of(
            record.vectors[0], text, GroupedModel("group", "model-a"), Listed("chat-a")
        )

    said = "".join(traceback.format_exception(refused.value))
    assert str(refused.value).startswith("session_sha256: ")
    assert session not in said
    assert planted not in said
    assert "input_value" not in said

"""What this tree's survey tests share beyond the package's helpers.

The example sources beside the registry's, one per grading word, the tree's pinned data they are
staged through, the test-only JSON Lines reader, the stand-in hub's shell, the leaderboard
rows a case varies, and one survey's summaries over given rows.
"""

import json
import os
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import huggingface_hub.constants
import huggingface_hub.utils._detect_agent
import pytest
from helpers.code import CODE

from thirdviewbench.contracts.survey.declared import FileEntry, GlobEntry
from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import json_files, parquet
from thirdviewbench.data.survey.sources.formats.nebius_trajectory import (
    COLUMNS as ISSUE_COLUMNS,
)
from thirdviewbench.data.survey.sources.formats.nebius_trajectory import (
    trajectory_run,
)
from thirdviewbench.data.survey.sources.records import (
    Reader,
    Row,
    RowGroup,
    Source,
    agentic_source,
    chat_source,
    mapping_turns,
    number,
    required,
    required_text,
    run_named,
    typed,
)
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.testing import (
    Pinned,
    options_of,
    rows_file,
    rows_of,
    summaries_in,
    units_in,
)
from thirdviewbench.workers import PACKAGE

# One OTLP span in its JSON shape, as a trace row of an OpenTelemetry source lists them.
type Span = dict[str, object]

# The hand-written rows and expected outputs, one folder per source.
DATA = PACKAGE / "tests" / "data" / "survey"

# How long the parent and its workers get to start and say their pids, and the parent to end.
START_SECONDS = 30.0

# The stand-in hub's repository, under the prefix the reader takes to the hub.
HUB_REPOSITORY = "hf://datasets/example-org/example-set"

# The commit every stand-in location pins, as every registry location pins one, so no stand-in run resolves a ref.
HUB_COMMIT = "0123456789abcdef0123456789abcdef01234567"

# A location the stand-in hub serves, at the pinned commit.
HUB_LOCATION = f"{HUB_REPOSITORY}@{HUB_COMMIT}/rows.parquet"

# The hub library reads its hosts, tokens, paths and switches from variables under these prefixes at import, so bare_hub_shell strips every one, whatever its name, a new one tomorrow included.
SHELL_PREFIXES = ("HF_", "HUGGINGFACE_", "HUGGING_FACE_")

# The suffix of the proxy variables httpx and urllib honour by default, matched without regard to case, stripped by bare_hub_shell so a request to a loopback stand-in reaches it and never a proxy of the shell.
SHELL_SUFFIX = "_proxy"

# The switches outside those prefixes that silence the hub library's telemetry or put it offline, stripped by bare_hub_shell so the reader is held to its own requests in every shell.
SHELL_SWITCHES = ("DISABLE_TELEMETRY", "DO_NOT_TRACK", "TRANSFORMERS_OFFLINE")

# The proxy exemption bare_hub_shell sets in both spellings, so a loopback stand-in is reached directly whatever a shell adds later.
NO_PROXY = "127.0.0.1,localhost"

# The leaderboard trajectory's events that make a run agentic: without them the run is complete and reported, with no tool call.
TOOL_EVENTS = frozenset({"tool_call", "tool_result", "file_change"})


def bare_hub_shell(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, telemetry: bool = True
) -> None:
    """The shell a bare machine gives the hub library, for this process by its constants and for the workers it spawns by the environment, whatever this shell sets.

    No token, no proxy, no host but the stand-in's endpoint, every path under a cold private HF_HOME.
    Every variable under SHELL_PREFIXES, every one ending in SHELL_SUFFIX in any case and the
    SHELL_SWITCHES go, so a name added tomorrow goes with them, and NO_PROXY covers the loopback in
    both spellings.
    Online, no registry in memory, and telemetry on unless told off, so the library's header
    builder would ask the hub for its agent registry as it does in CI's shell. The token file, the
    stored tokens and the registry sit under the private home, so no control can read or print a
    credential of this machine. A stand-in sets HF_ENDPOINT after this, never before.
    """

    home = tmp_path / "hf-home"
    home.mkdir(exist_ok=True)
    for name in list(os.environ):
        if (
            name.startswith(SHELL_PREFIXES)
            or name.lower().endswith(SHELL_SUFFIX)
            or name in SHELL_SWITCHES
        ):
            monkeypatch.delenv(name)
    monkeypatch.setenv("NO_PROXY", NO_PROXY)
    monkeypatch.setenv("no_proxy", NO_PROXY)
    monkeypatch.setenv("HF_HOME", str(home))
    monkeypatch.setattr(
        huggingface_hub.constants, "HF_HUB_DISABLE_TELEMETRY", not telemetry
    )
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_TOKEN_PATH", str(home / "token"))
    monkeypatch.setattr(
        huggingface_hub.constants, "HF_STORED_TOKENS_PATH", str(home / "stored_tokens")
    )
    monkeypatch.setattr(
        huggingface_hub.constants,
        "AGENT_HARNESSES_PATH",
        str(home / ".agent_harnesses.json"),
    )
    monkeypatch.setattr(huggingface_hub.utils._detect_agent, "_registry", None)


def issue_row(base: Row, words: int, tools: bool = True, **columns: object) -> Row:
    """A leaderboard row over the base's trajectory with its final message `words` words long, its tool events kept or dropped, and the columns given replaced: two rows of one task that differ in what a case names."""

    trajectory = json.loads(str(base["trajectory"]))
    events = []
    for event in trajectory["events"]:
        if not tools and event["type"] in TOOL_EVENTS:
            continue

        if event["type"] == "final_message":
            events.append({**event, "content": " ".join(["done"] * words)})
            continue

        events.append(event)

    return {
        **base,
        **columns,
        "trajectory": json.dumps({**trajectory, "events": events}),
    }


def with_tool_output(row: Row, words: int) -> Row:
    """The leaderboard row with its last tool result's content `words` words long, the one before the final message: a run whose tool output alone grows, inside the final stretch."""

    trajectory = json.loads(str(row["trajectory"]))
    events = list(trajectory["events"])
    last = [
        index for index, event in enumerate(events) if event["type"] == "tool_result"
    ][-1]
    events[last] = {**events[last], "content": " ".join(["output"] * words)}

    return {**row, "trajectory": json.dumps({**trajectory, "events": events})}


def jsonl_groups(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """A JSON Lines file as one group: its line count and its byte size. The test-only reader's first half, which reads the disk itself."""

    del boundary, columns
    path = Path(location)
    lines = path.read_text(encoding="utf-8").splitlines()

    return [RowGroup(location, 0, len(lines), path.stat().st_size)]


def jsonl_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The file's rows, the asked columns alone, the first `limit` of them. The test-only reader's second half, which reads the disk itself."""

    del boundary
    lines = Path(group.location).read_text(encoding="utf-8").splitlines()
    for line in lines[:limit]:
        row = json.loads(line)
        yield {column: row[column] for column in columns}


# The test-only reader, bound after the two functions it carries.
JSONL_READER = Reader(groups=jsonl_groups, rows=jsonl_rows)

# The example chat source's name, and the columns its rows carry.
CHATS_NAME = "example-chats"
CHAT_COLUMNS = ("id", "task", "topic", "turns")

# The example scored source's name: the issues' format under a fractional grading, its rows carrying a score column and no verdict.
SCORED_NAME = "example-scored"


def issue_run(row: Row) -> Run:
    """A row of the example issues as a Run, through the Nebius trajectory format: a module-level function, so a worker can unpickle it."""

    return trajectory_run(row, ISSUES)


def scored_run(row: Row) -> Run:
    """A row of the example scored source as a Run: the issues' trajectory format, the record's score the figure the source grades by, and no verdict.

    A null score stays None, a run the source left no figure for, read with the fact the survey
    counts; a figure outside 0 to 1 is the contract's refusal. A module-level function, so a
    worker can unpickle it.

    Raises:
        ValueError: as issue_run raises, or the score is no number or outside the contract, by the field and never the value.
    """

    run = trajectory_run(row, SCORED)
    if row.get("score") is None:
        return run

    score = number(row["score"], "score", SCORED_NAME)

    return run_named(SCORED_NAME, None, **{**run.model_dump(), "score": score})


def chat_run(row: Row) -> Run:
    """A row of the example chats as a Run: its id is the run's id, its task the task, its topic the kind, its turns role-and-content mappings through the shared check.

    Raises:
        ValueError: a required column is missing or null, or a value is not the shape the column states, the row named by the worker's position alone.
    """

    source_id = required_text(row, "id", CHATS_NAME)
    turns = typed(required(row, "turns", CHATS_NAME), list, "turns", CHATS_NAME)
    messages = mapping_turns(turns, "chat", CHATS_NAME)

    return Run(
        source=CHATS_NAME,
        source_id=source_id,
        pillar="chat",
        session_model=None,
        repository=None,
        task=required_text(row, "task", CHATS_NAME),
        task_kind=required_text(row, "topic", CHATS_NAME),
        language="en",
        verifiable=False,
        resolved=None,
        ended=True,
        end_kind="final_report",
        messages=messages,
    )


# The example coding source: hand-written issue runs in the Nebius trajectory format, the parquet reader, what the survey's rules are read through. Its files are the staged copies under a test's folder.
ISSUES = Source(
    name="example-issues",
    record=agentic_source(
        "coding", "swe", "https://example.com/issues", "CC-BY-4.0", "public"
    ),
    entries=(FileEntry(path="example-issues.parquet"),),
    columns=ISSUE_COLUMNS,
    reader=parquet.READER,
    version="1",
    run_of=issue_run,
    # The resolved column is the set's own verdict, 0 or 1.
    grading="pass_fail",
)

# The example scored source: the issues' rows under a fractional grading, a score column in place of a verdict: the pick by the higher score, the stage passing every run, the scoreless run read with its fact and a score past the bound refused.
SCORED = Source(
    name=SCORED_NAME,
    record=agentic_source(
        "coding", "swe", "https://example.com/scored", "CC-BY-4.0", "public"
    ),
    entries=(FileEntry(path="example-scored.parquet"),),
    columns=(*ISSUE_COLUMNS, "score"),
    reader=parquet.READER,
    version="1",
    run_of=scored_run,
    grading="fractional",
)

# The example chat source: hand-written chats of role and content turns, the parquet reader.
CHATS = Source(
    name=CHATS_NAME,
    record=chat_source("https://example.com/chats", "CC-BY-4.0", "public"),
    entries=(FileEntry(path="example-chats.parquet"),),
    columns=CHAT_COLUMNS,
    reader=parquet.READER,
    version="1",
    run_of=chat_run,
    # A chat records no outcome.
    grading="none",
)

# The same chats as one JSON document per row behind a glob, and as one JSON array: the two JSON readers over the chats' rows.
CHAT_DOCUMENTS = replace(
    CHATS,
    name="example-chat-documents",
    entries=(GlobEntry(path="example-chat-documents-*.json"),),
    reader=json_files.DOCUMENTS,
)
CHAT_ARRAY = replace(
    CHATS,
    name="example-chat-array",
    entries=(FileEntry(path="example-chat-array.json"),),
    reader=json_files.ARRAYS,
)

# The example sources by name, read and pinned like a registry source, never in the registry.
EXAMPLES: dict[str, Source] = {
    source.name: source
    for source in (ISSUES, SCORED, CHATS, CHAT_DOCUMENTS, CHAT_ARRAY)
}

# The folder a source's hand-written rows sit in, where it is not the source's own: the two JSON variants read the chats' rows.
DATA_OF = {CHAT_DOCUMENTS.name: CHATS_NAME, CHAT_ARRAY.name: CHATS_NAME}

# Every source the pins cover: the examples, then the registry's.
SURVEYED = (*sorted(EXAMPLES), *sorted(SOURCES))

# This tree's pinned data, what the package's staging and run helpers read: the registry's sources and the examples
# by name, the planted code, the issues as the source a bare boundary is declared through, and the two JSON variants
# reading the chats' folder.
PINNED = Pinned(
    data=DATA,
    sources={**SOURCES, **EXAMPLES},
    code=CODE,
    boundary_source=ISSUES,
    folders=DATA_OF,
)


def runs_written(source: str) -> int:
    """The runs the source's hand-written data holds, counted from the inputs alone.

    Rows of a rows file or an array, task or run folders holding both their files, session logs,
    archived logs, the traces of a span file; a record the adapter excludes by name is no run.
    """

    tree = DATA / source / "tree"
    if (DATA / DATA_OF.get(source, source) / "rows.json").exists():
        return len(rows_of(PINNED, source))

    counts = {
        "deepswe-leaderboard": lambda: units_in(
            tree, "*/*", ("result.json", "agent/trajectory.json", "verifier/reward.txt")
        ),
        "wmo-dabstep": lambda: len(
            {
                span["traceId"]
                for span in json.loads(
                    (tree / "traces.otel.jsonl.json").read_text(encoding="utf-8")
                )
            }
        ),
        "posttrainbench": lambda: sum(
            1
            for path in (tree / "viewer_data").glob("*.json")
            if not Path(path.stem).suffix and "reprompt" not in path.stem
        ),
    }

    return counts[source]()


def spans_of(row: Row) -> list[Span]:
    """The row's spans as the reader grouped them, each in OTLP's JSON shape."""

    spans = row["spans"]
    assert isinstance(spans, list)
    assert all(isinstance(item, dict) for item in spans)

    return spans


def surveyed(source: str, folder: Path, rows: list[Row]) -> list[RunSummary]:
    """The summaries of a survey over the rows, as the source's file under the folder, in stream order."""

    options = options_of(PINNED, source, folder)
    options = replace(
        options,
        source=replace(
            options.source,
            entries=(FileEntry(path=str(rows_file(PINNED, source, folder, rows))),),
        ),
    )

    survey(options)

    return summaries_in(options.out / "summaries.jsonl")

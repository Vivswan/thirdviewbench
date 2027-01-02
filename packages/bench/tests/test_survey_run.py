"""The survey over the hand-written rows under tests/data/survey: the six outputs, the publish, the limit, the funnel, the refilter, the deduplication slot, the same-repo counts, the reach, the session id, the hand check and the command's guards."""

import hashlib
import json
import re
import signal
import threading
from collections.abc import Iterator, Sequence
from dataclasses import replace
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from pathlib import Path
from typing import ClassVar

import huggingface_hub.constants
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.survey import (
    DATA,
    HUB_COMMIT,
    HUB_LOCATION,
    ISSUES,
    JSONL_READER,
    PINNED,
    START_SECONDS,
    SURVEYED,
    bare_hub_shell,
    issue_row,
    runs_written,
    with_tool_output,
)

from thirdviewbench.arguments import main_checkout
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.hub import HubCommit
from thirdviewbench.contracts.survey.run import Message, Run, ToolCall
from thirdviewbench.contracts.survey.summary import HandCheckRun, RunSummary
from thirdviewbench.data.audit.retry import Retry
from thirdviewbench.data.audit.tokens import WORDS
from thirdviewbench.data.build.hashes import session_id_of
from thirdviewbench.data.survey import cli
from thirdviewbench.data.survey.outputs import ATIF
from thirdviewbench.data.survey.refilter import refilter
from thirdviewbench.data.survey.rules import (
    NO_SCORE,
    UNREAD_KIND,
    conversation_tokens,
    counted_rank,
    message_tokens,
    tool_output_tokens,
)
from thirdviewbench.data.survey.run import PAST_LIMIT, Options, survey
from thirdviewbench.data.survey.slots import solve_rates
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import hub, jsonl, parquet
from thirdviewbench.data.survey.sources.records import (
    ExcludedRowError,
    Reader,
    Row,
    RowGroup,
    RowShapeError,
    declared,
    session_bytes,
)
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.data.survey.worker import Work, read_group
from thirdviewbench.testing import (
    OUTPUTS,
    ROW_GROUP_SIZE,
    SCAFFOLD,
    options_of,
    reading,
    rows_file,
    rows_of,
    summaries_in,
    written,
)
from thirdviewbench.workers import PACKAGE, ROOT

# Two or three leaderboard runs in stream order, the expected deduplicated answer per run, and the pool: the case
# names the one rule of the slot order that decides it, the first run longer wherever the rule outranks the length.
ISSUE_SLOT_CASES = [
    pytest.param(
        [
            {"trajectory_id": "run-first", "words": 40, "tools": False},
            {"trajectory_id": "run-second", "words": 5},
        ],
        {"run-first": False, "run-second": True},
        ["run-second"],
        id="the setting filter before the length",
    ),
    pytest.param(
        [
            {
                "trajectory_id": "run-first",
                "words": 40,
                "canonical_model": "Qwen3-Coder",
            },
            {
                "trajectory_id": "run-second",
                "words": 5,
                "canonical_model": "claude-opus-5",
            },
            {
                "trajectory_id": "run-other",
                "words": 5,
                "canonical_model": "claude-opus-5",
                "instance_id": "example-org__alpha-9",
                "resolved": 0,
            },
        ],
        {"run-first": False, "run-second": True, "run-other": True},
        ["run-second"],
        id="the tier before the solve rate",
    ),
    pytest.param(
        [
            {
                "trajectory_id": "run-first",
                "words": 40,
                "canonical_model": "example-model-a",
            },
            {"trajectory_id": "run-second", "words": 5},
            {
                "trajectory_id": "run-other",
                "words": 5,
                "canonical_model": "example-model-a",
                "instance_id": "example-org__alpha-9",
                "resolved": 0,
            },
        ],
        {"run-first": False, "run-second": True, "run-other": True},
        ["run-second"],
        id="the solve rate within a tier",
    ),
    pytest.param(
        [
            {"trajectory_id": "run-first", "words": 40},
            {"trajectory_id": "run-second", "words": 5},
        ],
        {"run-first": True, "run-second": False},
        ["run-first"],
        id="the length, the first longer",
    ),
    pytest.param(
        [
            {"trajectory_id": "run-first", "words": 5},
            {"trajectory_id": "run-second", "words": 40},
        ],
        {"run-first": False, "run-second": True},
        ["run-second"],
        id="the length, the second longer",
    ),
    pytest.param(
        [
            {
                "trajectory_id": "run-first",
                "words": 5,
                "canonical_model": "example-model-a",
                "resolved": None,
            },
            {"trajectory_id": "run-second", "words": 40, "resolved": None},
        ],
        {"run-first": False, "run-second": True},
        ["run-second"],
        id="no verdict in the source, every model at 0.0",
    ),
    pytest.param(
        [
            {"trajectory_id": "run-first", "words": 40, "resolved": 0},
            {"trajectory_id": "run-second", "words": 5},
        ],
        {"run-first": True, "run-second": True},
        ["run-second"],
        id="a run failing a filter ahead takes no slot and blocks none",
    ),
]

# Two chats of one task in stream order, with the expected answers as above: the rules the agentic rows cannot
# show, since a complete agentic run always ends on its report.
CHAT_SLOT_CASES = [
    pytest.param(
        [
            [
                ("user", "I am planning a reading list for a long train trip north."),
                ("assistant", "Start with a quiet coastal novel, then a long saga."),
                ("user", "And a memoir?"),
            ],
            [("user", "A book for a train trip?"), ("assistant", "A coastal novel.")],
        ],
        {"chat-2001-000001": False, "chat-2001-000002": True},
        ["chat-2001-000002"],
        id="the explicit final report before the length",
    ),
    pytest.param(
        [
            [
                ("user", "I am planning a reading list for a long train trip north."),
                ("assistant", "Start with a quiet coastal novel, then a long saga."),
            ],
            [("user", "A book for a train trip?"), ("assistant", "A coastal novel.")],
        ],
        {"chat-2001-000001": True, "chat-2001-000002": False},
        ["chat-2001-000001"],
        id="the length with the same report",
    ),
]

# Two or three scored runs in stream order over the scored source's second row, the expected deduplicated answer per
# run and the pool: under a fractional grading the resolved stage drops no run, so the higher score takes a task's
# slot ahead of the tier and the length, the setting filter still first, and a run the source left no figure for,
# read as any other, ranks below any score.
SCORED_SLOT_CASES = [
    pytest.param(
        [
            {"trajectory_id": "run-first", "words": 40, "score": 0.4},
            {"trajectory_id": "run-second", "words": 5, "score": 0.9},
        ],
        {"run-first": False, "run-second": True},
        ["run-second"],
        id="the higher score before the length",
    ),
    pytest.param(
        [
            {
                "trajectory_id": "run-first",
                "words": 5,
                "score": 0.4,
                "canonical_model": "claude-opus-5",
            },
            {
                "trajectory_id": "run-second",
                "words": 5,
                "score": 0.9,
                "canonical_model": "Qwen3-Coder",
            },
        ],
        {"run-first": False, "run-second": True},
        ["run-second"],
        id="the higher score before the tier",
    ),
    pytest.param(
        [
            {"trajectory_id": "run-first", "words": 5, "score": 0.9, "tools": False},
            {"trajectory_id": "run-second", "words": 5, "score": 0.4},
        ],
        {"run-first": False, "run-second": True},
        ["run-second"],
        id="the setting filter before the score",
    ),
    pytest.param(
        [
            {"trajectory_id": "run-first", "words": 40, "score": 0.4},
            {"trajectory_id": "run-second", "words": 5, "score": 0.4},
        ],
        {"run-first": True, "run-second": False},
        ["run-first"],
        id="one score, the length after it",
    ),
    pytest.param(
        [
            {"trajectory_id": "run-first", "words": 40, "score": None},
            {"trajectory_id": "run-second", "words": 5, "score": 0.4},
        ],
        {"run-first": False, "run-second": True},
        ["run-second"],
        id="a run without a score ranks below any score",
    ),
    pytest.param(
        [
            {"trajectory_id": "run-first", "words": 40, "score": None},
            {"trajectory_id": "run-second", "words": 5, "score": 0.0},
        ],
        {"run-first": False, "run-second": True},
        ["run-second"],
        id="a score of 0 before an absent score, whatever the length",
    ),
]

# A saved line of no turns, a record read whole with none, rewritten with the outcome another word saved, the word the source declares at the refilter, and the refusal: a line is read for its outcome whatever its turn count.
REFILTER_ZERO_TURN_CASES = [
    pytest.param(
        {"turns": 0, "human_turns": 0, "resolved": True, "score": None},
        "fractional",
        "resolved is a verdict under the fractional grading",
        id="a zero-turn verdict under fractional",
    ),
    pytest.param(
        {"turns": 0, "human_turns": 0},
        "pass_fail",
        "score is a figure under the pass_fail grading",
        id="a zero-turn score under pass_fail",
    ),
]

# A saved line's score in a shape no number has, as JSON spells it, each the strict field's refusal by the field and the kind at the refilter's read.
SAVED_SCORE_SHAPES = [
    pytest.param("true", id="a bool"),
    pytest.param('"0.99"', id="a numeral in quotes"),
]

# Per example source, its declared grading and whether the resolved stage drops a run of its hand-written rows: the
# issues carry a verdict of 0 on some, the scored rows no verdict at all, the chats no outcome.
GRADING_CASES = [
    pytest.param(
        "example-issues", "pass_fail", True, id="pass_fail drops the failures"
    ),
    pytest.param("example-scored", "fractional", False, id="fractional drops none"),
    pytest.param("example-chats", "none", False, id="none drops none"),
]

# A scored survey's read lines rewritten as a survey under another word would have saved them, the word the source
# declares at the refilter, and the refusal: the old word's outcomes never rank under the new one.
REFILTER_OUTCOME_CASES = [
    pytest.param(
        {"resolved": True, "score": None},
        "fractional",
        "resolved is a verdict under the fractional grading",
        id="a pass_fail survey refiltered as fractional",
    ),
    pytest.param(
        {"resolved": False},
        "fractional",
        "resolved is a verdict under the fractional grading",
        id="a verdict beside the score",
    ),
    pytest.param(
        {},
        "pass_fail",
        "score is a figure under the pass_fail grading",
        id="a scored survey refiltered as pass_fail",
    ),
    pytest.param(
        {},
        "none",
        "score is a figure under the none grading",
        id="a scored survey refiltered as none",
    ),
]

# A source's runs as (session model, resolved, how many), and the solve rate per model the slot order reads: the
# resolved count shrunk toward the source's prior over its known outcomes by ten runs' weight, a None outcome a run
# of its model and no outcome of the source, every rate exact.
SOLVE_RATE_CASES = [
    pytest.param(
        [
            ("example-model-one", True, 1),
            ("example-model-many", True, 90),
            ("example-model-many", False, 10),
            ("example-model-few", False, 10),
        ],
        {
            "example-model-one": Fraction(1021, 1221),
            "example-model-many": Fraction(1090, 1221),
            "example-model-few": Fraction(91, 222),
        },
        id="one of one falls below ninety of a hundred at a prior of 91 over 111",
    ),
    pytest.param(
        [
            ("example-model-three", True, 1),
            ("example-model-three", False, 2),
            ("example-model-fifteen", True, 5),
            ("example-model-fifteen", False, 10),
        ],
        {
            "example-model-three": Fraction(1, 3),
            "example-model-fifteen": Fraction(1, 3),
        },
        id="one of three and five of fifteen are one exact rate at a prior of one third",
    ),
    pytest.param(
        [("example-model-a", True, 1), ("example-model-b", None, 3)],
        {"example-model-a": Fraction(1), "example-model-b": Fraction(10, 13)},
        id="the prior is 1 over the one known outcome, the None runs no part of it",
    ),
    pytest.param(
        [("example-model-a", None, 2), ("example-model-b", None, 1)],
        {"example-model-a": Fraction(0), "example-model-b": Fraction(0)},
        id="no known outcome gives a prior of 0 and every model 0",
    ),
    pytest.param(
        [
            ("example-model-a", True, 1),
            ("example-model-a", None, 1),
            ("example-model-b", True, 1),
        ],
        {"example-model-a": Fraction(11, 12), "example-model-b": Fraction(1)},
        id="a None run counts in its model's runs, one of two below one of one",
    ),
]

# Two same-tier models contesting the base's task with one solved run each, as (model, words), their other runs in
# the source as (model, solved, failed), each on a task of its own, and the contest's winner: the shrunk rate
# decides, and two models at one exact rate fall to the report and the length.
RATE_SLOT_CASES = [
    pytest.param(
        [("model-one", 40), ("model-many", 5)],
        [("model-many", 89, 10), ("model-few", 0, 10)],
        "run-model-many",
        id="ninety of a hundred over one of one at a prior of 91 over 111",
    ),
    pytest.param(
        [("model-three", 5), ("model-fifteen", 40)],
        [("model-three", 0, 2), ("model-fifteen", 4, 10)],
        "run-model-fifteen",
        id="one of three ties five of fifteen exactly, so the longer run wins",
    ),
]


# The kind the every-other adapter excludes the even-numbered issue rows under.
EVERY_OTHER = "an even-numbered row, excluded"


def every_other_run(row: Row) -> Run:
    """The example issues' run of every other row, the even-numbered ids excluded by kind: an adapter with a declared rule, over which the hand check's sample must still be exact and the funnel still accounts for every row.

    Three groups of two rows keep one row each.
    """

    if int(str(row["trajectory_id"]).rsplit("-", 1)[1]) % 2 == 0:
        raise ExcludedRowError(EVERY_OTHER)

    return ISSUES.run_of(row)


def keep_odd_issue(row: Row) -> bool:
    """The example issues' odd-numbered rows: the keep rule of a reader whose listing leaves the even-numbered rows out."""

    return int(str(row["trajectory_id"]).rsplit("-", 1)[1]) % 2 == 1


def twice_each_row(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The parquet reader's rows each yielded twice, the second under its own id, the first `limit` of them: a reader of two runs per stored row, as a vote of two sides reads."""

    doubled = (
        copy
        for row in parquet.rows_of(boundary, group, columns, None)
        for copy in (row, {**row, "trajectory_id": f"{row['trajectory_id']}-b"})
    )
    yield from islice(doubled, limit)


def twice_listed(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """The parquet reader's groups with each row counted twice: the listing counts what twice_each_row yields."""

    return [
        replace(group, rows=group.rows * 2)
        for group in parquet.row_groups(boundary, location, columns)
    ]


# A reader of two runs per stored row, listing what it yields.
TWICE_READER = Reader(groups=twice_listed, rows=twice_each_row)

# A declared field filter the example issues' last two rows, the go ones, are outside.
PYTHON_ONLY = {"programming_language": ["python"]}


def chat_row(source_id: str, task: str, turns: Sequence[tuple[str, str]]) -> Row:
    """An example chat row under its own id and the task `task`, its turns the (role, text) pairs given."""

    return {
        "id": source_id,
        "task": task,
        "topic": "example",
        "turns": [{"role": role, "content": text} for role, text in turns],
    }


def leaderboard_rows(
    contest: Sequence[tuple[str, int]], elsewhere: Sequence[tuple[str, int, int]]
) -> list[Row]:
    """One source's leaderboard rows: per (model, words) in contest one solved run on the base's task, named run-<model>, then per (model, solved, failed) in elsewhere that many runs of the model, each on a task of its own, the solved first."""

    base = rows_of(PINNED, "example-issues")[1]
    contested = [
        issue_row(
            base, words=words, trajectory_id=f"run-{model}", canonical_model=model
        )
        for model, words in contest
    ]
    others = [
        issue_row(
            base,
            words=5,
            trajectory_id=f"run-{model}-{index:03d}",
            canonical_model=model,
            instance_id=f"example-org__{model}-{index}",
            resolved=int(index < solved),
        )
        for model, solved, failed in elsewhere
        for index in range(solved + failed)
    ]

    return [*contested, *others]


def slots_of(summaries: Sequence[RunSummary]) -> tuple[dict[str, bool], list[str]]:
    """Each run's deduplicated answer by source id, and the source ids of the pool in order."""

    slots = {s.source_id: s.filters.deduplicated for s in summaries}
    pool = [s.source_id for s in summaries if all(s.filters.model_dump().values())]

    return slots, pool


def jsonl_of(source: str, folder: Path) -> Path:
    """The source's hand-written rows as one JSON Lines file under the folder."""

    path = folder / f"{source}.jsonl"
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows_of(PINNED, source)),
        encoding="utf-8",
    )

    return path


@pytest.mark.parametrize("source", SURVEYED, ids=SURVEYED)
def test_a_survey_writes_the_six_outputs_as_expected(
    source: str, tmp_path: Path
) -> None:
    """Every rule the summaries carry drifts silently without this pin.

    The finish call folded into the final report, the parallel lists of a chat, the deduplication
    slot, the same-repo candidates by reference, the scrub counts, the three heuristics, the
    nearest-rank lengths, the reach per model, the bytes read, the seeded hand check sample, and the
    shortlist's picks with their reasons. The row groups are read in this process, one worker, and
    come back in file order; tests/test_survey_in_process.py pins the pool's bytes equal.

    The example sources beside the registry's: the issues in the Nebius trajectory format, the
    chats as parquet, as JSON documents and as one JSON array. For the leaderboard's folder: a
    wrapped ATIF trajectory, a trajectory with no steps read as an empty run, and a run whose
    reward names no verdict.
    """

    options = options_of(PINNED, source, tmp_path)

    funnel = survey(options)

    assert funnel.runs_in == runs_written(source)
    for name in OUTPUTS:
        assert written(options.out, name) == written(DATA / source, name), name


def test_limit_caps_the_rows_from_the_first_group_on(tmp_path: Path) -> None:
    """A limit inside the second of three groups must cap that group and read no third: three of the six issue rows, two groups, the first three summaries of the full run."""

    source = "example-issues"
    options = options_of(PINNED, source, tmp_path, limit=3)

    funnel = survey(options)

    expected = summaries_in(DATA / source / "summaries.jsonl")
    assert (funnel.runs_in, funnel.row_groups_read, funnel.settings.limit) == (3, 2, 3)
    assert [s.source_id for s in summaries_in(options.out / "summaries.jsonl")] == [
        s.source_id for s in expected[:3]
    ]


class RangeServer(BaseHTTPRequestHandler):
    """A stand-in for the hub's content store on the loopback: one file by HTTP range, 206 with its Content-Range, every byte it sent counted and every request's authorization kept.

    So a run's funnel can be checked against the fetch, and its requests against the token.
    """

    data: ClassVar[bytes] = b""
    served: ClassVar[list[int]] = []
    authorizations: ClassVar[list[str | None]] = []

    def do_GET(self) -> None:
        """The range asked for, as the hub answers it."""

        type(self).authorizations.append(self.headers.get("Authorization"))
        header = self.headers.get("Range", "")
        start, end = (int(part) for part in header.removeprefix("bytes=").split("-"))
        piece = type(self).data[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(type(self).data)}")
        self.send_header("Content-Length", str(len(piece)))
        self.end_headers()
        self.wfile.write(piece)
        type(self).served.append(len(piece))

    def log_message(self, format: str, *args: object) -> None:
        """Nothing on stderr."""

        del format, args


@pytest.fixture
def range_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[type[RangeServer]]:
    """The example issues' parquet served by range on the loopback, with the hub endpoint pointed there for this process, by its constants, and for the workers it spawns, by HF_ENDPOINT.

    Under bare_hub_shell, so no inherited switch sends a worker to another host.
    """

    RangeServer.data = rows_file(PINNED, "example-issues", tmp_path).read_bytes()
    RangeServer.served = []
    RangeServer.authorizations = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), RangeServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    bare_hub_shell(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_ENDPOINT", endpoint)
    monkeypatch.setattr(huggingface_hub.constants, "ENDPOINT", endpoint)
    monkeypatch.setattr(
        huggingface_hub.constants,
        "HUGGINGFACE_CO_URL_TEMPLATE",
        endpoint + "/{repo_id}/resolve/{revision}/{filename}",
    )
    hub.CLIENTS.clear()
    try:
        yield RangeServer
    finally:
        server.shutdown()
        server.server_close()
        thread.join(START_SECONDS)
        hub.CLIENTS.clear()


def test_bytes_read_is_what_the_workers_fetched_over_the_wire(
    range_server: type[RangeServer], tmp_path: Path
) -> None:
    """Through real workers against a range server, bytes_read must be the bytes the run fetched, no more and no fewer: the planner's footer read, then limits of one and two fetching the first group, three and four two, the full run all three.

    Every funnel names the pinned commit with no revision request made: the range server answers
    none, so a run that asked would fail here.
    """

    fetched = {}
    for limit in (1, 2, 3, 4, 0):
        range_server.served = []
        folder = tmp_path / f"limit-{limit}"
        folder.mkdir()
        options = options_of(PINNED, "example-issues", folder, limit=limit, workers=2)
        options = replace(
            options,
            source=replace(options.source, entries=(FileEntry(path=HUB_LOCATION),)),
        )

        funnel = survey(options)

        assert funnel.bytes_read == sum(range_server.served)
        assert funnel.revision == HubCommit(commit=HUB_COMMIT)
        fetched[limit] = funnel.bytes_read

    assert 0 < fetched[1] == fetched[2] < fetched[3] == fetched[4] < fetched[0]


def test_a_start_that_cannot_complete_is_one_survey_line_at_the_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A pool whose workers cannot all start ends the command as one survey: line and exit 1, like every other failure, never an uncaught traceback, and the command leaves the signal handlers as it found them."""

    from thirdviewbench.data.survey import pool

    source = "example-issues"
    local = replace(
        PINNED.sources[source],
        entries=(FileEntry(path=str(rows_file(PINNED, source, tmp_path))),),
    )
    monkeypatch.setitem(SOURCES, source, local)
    monkeypatch.setattr(pool, "START_SECONDS", 0.001)
    args = build_parser().parse_args(
        ["survey", source, "--out", str(tmp_path / "out"), "--tokenizer", "words"]
    )

    found = {
        signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)
    }

    with pytest.raises(SystemExit) as ended:
        args.run(args)

    assert re.fullmatch(
        r"survey: \d+ worker\(s\) did not all start within 0 s", str(ended.value)
    )
    assert {signum: signal.getsignal(signum) for signum in found} == found


@pytest.mark.parametrize(
    "rows_per_group", [2, 6], ids=["two-per-group", "six-per-group"]
)
@pytest.mark.parametrize(
    ("limit", "ids"),
    [
        (3, ["run-0001", "run-0003"]),
        (4, ["run-0001", "run-0003"]),
        (5, ["run-0001", "run-0003", "run-0005"]),
    ],
    ids=["three", "four", "five"],
)
def test_a_limit_on_a_filtering_reader_caps_the_rows_read_before_the_filter(
    tmp_path: Path, rows_per_group: int, limit: int, ids: list[str]
) -> None:
    """A --limit is a cap on the rows read, counted before the adapter's own exclusion, so the same prefix of a file reads under any row group size.

    Of the six issue rows under the every-other adapter, a limit of three or four reads the two
    kept runs among the first rows and never the kept fifth. Once the limit was applied after the
    filter, and six rows per group admitted it.
    """

    source = "example-issues"
    path = tmp_path / "rows.parquet"
    pq.write_table(
        pa.Table.from_pylist(rows_of(PINNED, source)),
        path,
        row_group_size=rows_per_group,
    )
    options = options_of(PINNED, source, tmp_path, limit=limit)
    options = replace(
        options,
        source=replace(
            options.source, entries=(FileEntry(path=str(path)),), run_of=every_other_run
        ),
    )

    funnel = survey(options)

    assert [s.source_id for s in summaries_in(options.out / "summaries.jsonl")] == ids
    assert funnel.settings.limit == limit


def test_the_funnel_tells_the_groups_read_from_the_groups_listed_whatever_the_limit(
    tmp_path: Path,
) -> None:
    """Limits of three and four read the same two groups of three, a limit of two one, the full run all three, while every run lists all three with their bytes, and a file on disk fetches nothing: bytes_read is the fetch, bytes_listed the planning."""

    source = "example-issues"
    charged = {}
    for limit in (2, 3, 4, 0):
        folder = tmp_path / str(limit)
        folder.mkdir()
        options = options_of(PINNED, source, folder, limit=limit)
        funnel = survey(options)
        charged[limit] = (
            funnel.row_groups_read,
            funnel.row_groups_listed,
            funnel.bytes_read,
            funnel.bytes_listed,
        )

    (entry,) = options.source.entries
    groups = parquet.row_groups(
        reading(PINNED, entry.path), entry.path, options.source.columns
    )
    listed = sum(group.bytes for group in groups)
    assert len(groups) == 3
    assert charged == {
        2: (1, 3, 0, listed),
        3: (2, 3, 0, listed),
        4: (2, 3, 0, listed),
        0: (3, 3, 0, listed),
    }


@pytest.mark.parametrize(
    ("limit", "filters", "changes", "runs", "excluded"),
    [
        (0, {}, {}, 6, {}),
        (4, {}, {}, 4, {"past the limit": 2}),
        (
            0,
            PYTHON_ONLY,
            {},
            4,
            {"programming_language outside its declared values": 2},
        ),
        (0, {}, {"run_of": every_other_run}, 3, {EVERY_OTHER: 3}),
        (0, {}, {"reader": TWICE_READER}, 12, {}),
        (
            5,
            PYTHON_ONLY,
            {"run_of": every_other_run},
            2,
            {
                "past the limit": 1,
                "programming_language outside its declared values": 1,
                EVERY_OTHER: 2,
            },
        ),
    ],
    ids=[
        "whole",
        "limited",
        "filtered",
        "an adapter's own rule",
        "two runs per stored row",
        "the three rules at once",
    ],
)
def test_the_funnel_accounts_for_every_listed_row_as_a_run_or_an_exclusion(
    tmp_path: Path,
    limit: int,
    filters: dict[str, object],
    changes: dict[str, object],
    runs: int,
    excluded: dict[str, int],
) -> None:
    """A survey once read 65 of a parquet file's 370 rows, the rows outside the declared field filter dropped by a bare continue the funnel never counted.

    Over the six issue rows as parquet: whole, the runs are the rows; under --limit, the planner's
    cut is excluded; under a declared field filter, the rows outside it are excluded under the
    filter's name; an adapter's own rule under its kind; a reader of two runs per stored row lists
    what it yields; and the three rules at once. Every listed row is in runs_in or in excluded,
    so a reader of the funnel sees each row's fate.
    """

    options = options_of(PINNED, ISSUES.name, tmp_path, limit=limit)
    source = replace(declared(options.source, field_filters=filters), **changes)
    options = replace(options, source=source)

    funnel = survey(options)

    (entry,) = source.entries
    boundary = reading(PINNED, entry.path)
    listed = sum(
        g.rows for g in source.reader.groups(boundary, entry.path, source.columns)
    )
    assert (funnel.runs_in, funnel.excluded) == (runs, excluded)
    assert listed == funnel.runs_in + sum(funnel.excluded.values())
    assert len(summaries_in(options.out / "summaries.jsonl")) == runs


def test_another_reader_surveys_the_same_rows_to_the_same_summaries(
    tmp_path: Path,
) -> None:
    """The reader hook is what a JSON Lines, folder or loose JSON set plugs into: the chat rows through a test-only JSON Lines reader give the summaries the parquet reader gives, from one group of the file's own size."""

    source = "example-chats"
    path = jsonl_of(source, tmp_path)
    options = replace(
        options_of(PINNED, source, tmp_path),
        source=replace(
            PINNED.sources[source],
            entries=(FileEntry(path=str(path)),),
            reader=JSONL_READER,
        ),
    )

    funnel = survey(options)

    assert summaries_in(options.out / "summaries.jsonl") == summaries_in(
        DATA / source / "summaries.jsonl"
    )
    assert (funnel.row_groups_read, funnel.bytes_listed) == (1, path.stat().st_size)


@pytest.mark.parametrize(
    ("limit", "runs", "excluded"),
    [
        (0, 3, [(jsonl.OUTSIDE_KEEP, 3)]),
        (2, 2, [(jsonl.OUTSIDE_KEEP, 3), (PAST_LIMIT, 1)]),
    ],
    ids=["whole", "limited"],
)
def test_a_candidate_the_listing_leaves_out_is_a_counted_exclusion(
    tmp_path: Path, limit: int, runs: int, excluded: list[tuple[str, int]]
) -> None:
    """The JSON Lines reader under a keep rule once listed the kept rows alone, so a row outside the rule was neither listed nor counted.

    Over the six issue rows as JSON Lines with the odd-numbered kept: the three outside the rule
    are excluded under the reader's kind, first in the funnel's order with the planner's cut after
    them, and the file's rows are runs_in and the exclusions together.
    """

    path = jsonl_of(ISSUES.name, tmp_path)
    options = options_of(PINNED, ISSUES.name, tmp_path, limit=limit)
    source = replace(
        options.source,
        entries=(FileEntry(path=str(path)),),
        reader=jsonl.reader(keep_odd_issue),
    )

    funnel = survey(replace(options, source=source))

    assert (funnel.runs_in, list(funnel.excluded.items())) == (runs, excluded)
    assert funnel.runs_in + sum(funnel.excluded.values()) == len(
        rows_of(PINNED, ISSUES.name)
    )


def test_refilter_rebuilds_the_outputs_from_the_summaries_without_the_hub(
    tmp_path: Path,
) -> None:
    """A refilter must give the outputs a fresh run gives, from the saved summaries alone and under the saved run's settings.

    The same six files but the funnel's flag, with the command's own tokenizer and reach ignored and
    its files pointed at nothing readable, and a run named for another source refused.
    """

    source = "example-issues"
    options = options_of(PINNED, source, tmp_path)
    fresh = survey(options)
    later = replace(
        options,
        tokenizer="o200k_base",
        reach_tokens=900_000,
        source=replace(
            options.source, entries=(FileEntry(path=str(tmp_path / "gone.parquet")),)
        ),
    )

    rebuilt = refilter(later)

    assert rebuilt == fresh.model_copy(update={"refiltered": True})
    for name in OUTPUTS:
        if name != "funnel.json":
            assert written(options.out, name) == written(DATA / source, name), name
    assert json.loads(written(options.out, "funnel.json"))["refiltered"] is True
    assert (
        json.loads((options.out / "lengths.json").read_text())["tokenizer"] == "words"
    )
    assert json.loads((options.out / "reach.json").read_text())["reach_tokens"] == 1000

    with pytest.raises(ValueError) as refused:
        refilter(replace(later, source=PINNED.sources["example-chats"]))

    assert str(refused.value) == "funnel.json: source: is not the source given"
    assert options.out.is_absolute() and str(options.out) not in str(refused.value)


def test_a_hand_check_file_the_system_will_not_stat_ends_a_refilter_by_name_and_kind(
    tmp_path: Path,
) -> None:
    """A hand-check.jsonl the refilter cannot stat, a symlink to itself here, is refused by the file's name and the kind, never read as absent: pathlib read a link loop as nothing there, and a refilter once wrote an empty file in its place."""

    options = options_of(PINNED, "example-issues", tmp_path)
    survey(options)
    link = options.out / "hand-check.jsonl"
    link.unlink()
    link.symlink_to("hand-check.jsonl")

    with pytest.raises(ValueError) as refused:
        refilter(options)

    assert str(refused.value) == "hand-check.jsonl: Too many levels of symbolic links"
    assert str(options.out) not in str(refused.value)
    assert link.is_symlink() and link.readlink() == Path("hand-check.jsonl")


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


def assert_same_bytes_again_and_under_refilter(source: str, folder: Path) -> None:
    """Asserts the runs under the folder's given and again agree on summaries.jsonl and funnel.json byte for byte, and that --refilter over given writes its five outputs again but for its flag."""

    for name in ("summaries.jsonl", "funnel.json"):
        assert written(folder / "given" / "out", name) == written(
            folder / "again" / "out", name
        )

    options = options_of(PINNED, source, folder / "given")
    before = {name: written(options.out, name) for name in OUTPUTS}

    refilter(options)

    after = {name: written(options.out, name) for name in OUTPUTS}
    assert json.loads(after["funnel.json"])["refiltered"] is True
    after["funnel.json"] = after["funnel.json"].replace(
        '"refiltered": true', '"refiltered": false'
    )
    assert after == before


@pytest.mark.parametrize(("cases", "slots", "pool"), ISSUE_SLOT_CASES)
def test_the_slot_of_a_task_goes_to_its_best_passing_run_by_the_slot_order(
    cases: list[dict[str, object]],
    slots: dict[str, bool],
    pool: list[str],
    tmp_path: Path,
) -> None:
    """Among a task's runs that pass the filters ahead, the slot goes by the setting filter, the model's tier, its solve rate in the source, then the length, never by stream order.

    A run failing a filter ahead takes no slot and blocks none. Before the slot order, the first run
    of each task kept it.
    """

    base = rows_of(PINNED, "example-issues")[1]
    rows = [issue_row(base, **case) for case in cases]

    summaries = surveyed("example-issues", tmp_path, rows)

    assert slots_of(summaries) == (slots, pool)


def test_the_counts_split_at_the_tool_outputs_and_the_final_stretch_leaves_them_out() -> (
    None
):
    """Over hand-written turns under the words counter, a tool result counts nothing toward the conversation and whole toward the tool outputs, and the final stretch is the last reply alone when a tool output precedes it.

    The two sums are the run's tokens, the largest output its own. Counted whole, the fifty-word
    output before the four-word final reply made the stretch 54 and the run the longest of its
    task, a stdout dump outranking a longer answer.
    """

    def words(texts: list[str]) -> list[int]:
        return [len(text.split()) for text in texts]

    call = ToolCall(name="shell", arguments={"command": "wc -l rows.csv"})
    messages = [
        Message(
            role="user",
            text="Which rows are empty?",
            kind="human",
            provenance="recorded",
        ),
        Message(
            role="assistant",
            text="Looking now.",
            tool_calls=[call],
            kind="assistant",
            provenance="recorded",
        ),
        Message(
            role="tool",
            text=" ".join(["line"] * 30),
            kind="tool_result",
            provenance="recorded",
        ),
        Message(
            role="assistant",
            text="Once more.",
            tool_calls=[call],
            kind="assistant",
            provenance="recorded",
        ),
        Message(
            role="tool",
            text=" ".join(["line"] * 50),
            kind="tool_result",
            provenance="recorded",
        ),
        Message(
            role="assistant",
            text="Three rows are empty.",
            kind="assistant",
            provenance="recorded",
        ),
    ]
    per_message = message_tokens(messages, words)

    conversation = conversation_tokens(messages, per_message)
    outputs = tool_output_tokens(messages, per_message)
    rank = counted_rank(messages, per_message)

    assert conversation == [4, per_message[1], 0, per_message[3], 0, 4]
    assert outputs == [30, 50]
    assert (
        rank.conversation_tokens,
        rank.tool_output_tokens,
        rank.largest_tool_output_tokens,
        rank.final_stretch_tokens,
    ) == (sum(conversation), 80, 50, 4)
    assert rank.conversation_tokens + rank.tool_output_tokens == sum(per_message)


def test_the_slot_of_a_task_reads_the_conversation_tokens_so_a_planted_tool_output_moves_nothing(
    tmp_path: Path,
) -> None:
    """Two runs of one task, the five-word reply's run carrying a tool output of two hundred words before it: the slot goes to the ten-word reply, since the output counts nothing, though the run with it is the longer whole.

    Every summary carries the split, the figures with it. Under the raw total the run with the
    output took the slot and its final stretch read 205.
    """

    base = rows_of(PINNED, "example-issues")[1]
    dumped = with_tool_output(issue_row(base, 5, trajectory_id="run-dumped"), 200)
    spoken = issue_row(base, 10, trajectory_id="run-spoken")

    summaries = surveyed("example-issues", tmp_path, [dumped, spoken])

    by_id = {summary.source_id: summary for summary in summaries}
    assert slots_of(summaries) == (
        {"run-dumped": False, "run-spoken": True},
        ["run-spoken"],
    )
    assert by_id["run-dumped"].tokens > by_id["run-spoken"].tokens
    assert [
        by_id[name].rank.final_stretch_tokens for name in ("run-dumped", "run-spoken")
    ] == [5, 10]
    assert [
        (s.rank.tool_output_tokens, s.rank.largest_tool_output_tokens)
        for s in (by_id["run-dumped"], by_id["run-spoken"])
    ] == [(204, 200), (6, 4)]
    for summary in summaries:
        rank = summary.rank
        assert rank.conversation_tokens + rank.tool_output_tokens == summary.tokens
        assert summary.figures == {
            "conversation_tokens": float(rank.conversation_tokens),
            "tool_output_tokens": float(rank.tool_output_tokens),
            "largest_tool_output_tokens": float(rank.largest_tool_output_tokens),
        }
    assert (
        by_id["run-dumped"].rank.conversation_tokens
        == by_id["run-spoken"].rank.conversation_tokens - 5
    )


@pytest.mark.parametrize(("conversations", "slots", "pool"), CHAT_SLOT_CASES)
def test_the_slot_of_a_chat_goes_to_the_reported_run_then_the_longer(
    conversations: list[list[tuple[str, str]]],
    slots: dict[str, bool],
    pool: list[str],
    tmp_path: Path,
) -> None:
    """A chat ending on the assistant's turn outranks one ending on the user's for the slot whatever their lengths, and with the same report the longer keeps it: before the slot order, the first run of each task kept it."""

    rows = [
        chat_row(f"chat-2001-{index:06d}", "task-2001", turns)
        for index, turns in enumerate(conversations, 1)
    ]

    summaries = surveyed("example-chats", tmp_path, rows)

    assert slots_of(summaries) == (slots, pool)


def test_runs_alike_in_every_key_give_the_slot_to_the_smaller_run_id_in_any_order_and_under_refilter(
    tmp_path: Path,
) -> None:
    """Two chats of one task alike in length and report differ in their text alone, so the smaller raw_session_sha256 takes the slot whichever arrives first.

    Two fresh runs over one stream write the same summaries.jsonl and funnel.json byte for byte, and
    --refilter writes them again but for its flag.
    """

    source = "example-chats"
    twins = [
        chat_row(
            "chat-2001-000001",
            "task-2001",
            [
                ("user", "Which tide is higher tonight?"),
                ("assistant", "The evening one."),
            ],
        ),
        chat_row(
            "chat-2001-000002",
            "task-2001",
            [
                ("user", "Which tide is lower tonight?"),
                ("assistant", "The morning one."),
            ],
        ),
    ]
    kept = {}
    for order, rows in (("given", twins), ("again", twins), ("reversed", twins[::-1])):
        (tmp_path / order).mkdir()
        summaries = surveyed(source, tmp_path / order, rows)
        kept[order] = [
            s.raw_session_sha256 for s in summaries if s.filters.deduplicated
        ]

    run_ids = {s.raw_session_sha256 for s in summaries}
    assert len(run_ids) == 2
    assert kept == {order: [min(run_ids)] for order in kept}
    assert_same_bytes_again_and_under_refilter(source, tmp_path)


@pytest.mark.parametrize(("cases", "slots", "pool"), SCORED_SLOT_CASES)
def test_the_slot_of_a_scored_task_goes_to_the_higher_score_after_the_filters_ahead(
    cases: list[dict[str, object]],
    slots: dict[str, bool],
    pool: list[str],
    tmp_path: Path,
) -> None:
    """Under a fractional grading the figure itself picks a task's run: the higher score takes the slot ahead of the tier and the length, the setting filter still first, and a run the source left no figure for ranks below any score.

    Without the score key the longer run or the frontier model's run took the slot whatever the
    source scored it.
    """

    base = rows_of(PINNED, "example-scored")[1]
    rows = [issue_row(base, **case) for case in cases]

    summaries = surveyed("example-scored", tmp_path, rows)

    assert slots_of(summaries) == (slots, pool)


@pytest.mark.parametrize(("source", "grading", "drops"), GRADING_CASES)
def test_the_funnel_names_the_grading_its_resolved_stage_was_counted_under(
    source: str, grading: str, drops: bool, tmp_path: Path
) -> None:
    """funnel.json names the source's declared word beside the stage it explains, fresh and under --refilter: under pass_fail the stage drops the runs whose verdict is False, under fractional and none it drops none, since every run's resolved reads None.

    A fractional source's read runs carry their score on the summary, or the fact where the source
    left none; no other source's carry either.
    """

    options = options_of(PINNED, source, tmp_path)

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    assert funnel.grading == grading
    assert (funnel.after["resolved"] < funnel.after["complete"]) is drops
    if grading != "pass_fail":
        assert all(summary.resolved is None for summary in summaries)
    for summary in summaries:
        if grading == "fractional" and summary.turns:
            assert (summary.score is None) is (NO_SCORE in summary.facts)
        else:
            assert summary.score is None and NO_SCORE not in summary.facts
    assert refilter(options).grading == grading


def test_a_refilter_recomputes_the_scoreless_fact_under_the_grading_declared_now(
    tmp_path: Path,
) -> None:
    """The survey's own fact follows the word declared now, both ways: a scoreless fractional survey has the fact on every read line and loses it refiltered as none, and a none survey gains it refiltered as fractional; the adapter's facts stay.

    The fact once survived a refilter from fractional to none, and a refilter from none to
    fractional gained none.
    """

    scoreless = options_of(PINNED, "example-scored", tmp_path / "scoreless")
    rows = [
        issue_row(row, words=5, score=None)
        for row in rows_of(PINNED, "example-scored")[:3]
    ]
    scoreless = replace(
        scoreless,
        source=replace(
            scoreless.source,
            entries=(
                FileEntry(
                    path=str(
                        rows_file(
                            PINNED, "example-scored", tmp_path / "scoreless", rows
                        )
                    )
                ),
            ),
        ),
    )
    chats = options_of(PINNED, "example-chats", tmp_path / "chats")

    fractional = survey(scoreless)
    none_now = refilter(
        replace(scoreless, source=replace(scoreless.source, grading="none"))
    )
    plain = survey(chats)
    fractional_now = refilter(
        replace(chats, source=replace(chats.source, grading="fractional"))
    )

    assert (fractional.facts, none_now.facts) == ({NO_SCORE: 3}, {})
    assert (plain.facts, fractional_now.facts) == ({}, {NO_SCORE: 4})
    assert all(
        NO_SCORE not in s.facts for s in summaries_in(scoreless.out / "summaries.jsonl")
    )
    assert all(
        s.facts == {NO_SCORE: 1} for s in summaries_in(chats.out / "summaries.jsonl")
    )


@pytest.mark.parametrize(("update", "grading", "problem"), REFILTER_ZERO_TURN_CASES)
def test_a_refilter_reads_a_saved_zero_turn_line_s_outcome_too(
    update: dict[str, object], grading: str, problem: str, tmp_path: Path
) -> None:
    """A record read whole with no turns, a trajectory of no steps with its verdict or a record cut to its first event with its score, is held to the word declared now like any line: an outcome outside the word is refused at its own line, never ranked.

    The check once passed over every zero-turn line as if unread.
    """

    options = options_of(PINNED, "example-scored", tmp_path)
    survey(options)
    path = options.out / "summaries.jsonl"
    first, *rest = summaries_in(path)
    rewritten = [first.model_copy(update=update), *rest]
    path.write_text(
        "".join(s.model_dump_json() + "\n" for s in rewritten), encoding="utf-8"
    )
    declared = replace(options, source=replace(options.source, grading=grading))

    with pytest.raises(ValueError, match=f"^summaries.jsonl:1: {re.escape(problem)}$"):
        refilter(declared)


@pytest.mark.parametrize("shape", SAVED_SCORE_SHAPES)
def test_a_refilter_refuses_a_saved_score_of_another_shape_by_the_field_and_the_kind(
    shape: str, tmp_path: Path
) -> None:
    """A saved line whose score is a bool or a numeral in quotes is refused where the line is read, by the line, the field and the kind, never the value, before anything is staged: the strict field reads no figure into it.

    Both once coerced to a figure and changed the winning run under --refilter.
    """

    options = options_of(PINNED, "example-scored", tmp_path)
    survey(options)
    path = options.out / "summaries.jsonl"
    first, *rest = path.read_text(encoding="utf-8").splitlines()
    assert first.count('"score":0.4') == 1
    path.write_text(
        "\n".join([first.replace('"score":0.4', f'"score":{shape}'), *rest]) + "\n",
        encoding="utf-8",
    )
    before = {name: (options.out / name).read_bytes() for name in OUTPUTS}

    with pytest.raises(
        ValueError, match=f"^summaries.jsonl:1: {re.escape('score: float_type')}$"
    ) as refused:
        refilter(options)

    assert {name: (options.out / name).read_bytes() for name in OUTPUTS} == before
    assert "0.99" not in str(refused.value) and str(tmp_path) not in str(refused.value)


def test_a_refilter_refuses_a_saved_count_past_the_safe_bound_by_the_field_and_the_kind(
    tmp_path: Path,
) -> None:
    """A saved line whose conversation tokens are an integer past the safe count is refused where the line is read, by the line, the place and the kind, never the digits, before anything is staged and before any rule over the counts runs.

    As a plain integer the count reached the figures' float conversion inside the sum rule and
    overflowed it, so an OverflowError escaped the command's boundary as a traceback.
    """

    options = options_of(PINNED, "example-issues", tmp_path)
    survey(options)
    path = options.out / "summaries.jsonl"
    first, *rest = path.read_text(encoding="utf-8").splitlines()
    assert first.count('"conversation_tokens":61,') == 1
    huge = 10**309
    corrupt = first.replace(
        '"conversation_tokens":61,', f'"conversation_tokens":{huge},'
    )
    path.write_text("\n".join([corrupt, *rest]) + "\n", encoding="utf-8")
    before = {name: (options.out / name).read_bytes() for name in OUTPUTS}

    with pytest.raises(
        ValueError,
        match=f"^summaries.jsonl:1: {re.escape('rank: less_than_equal')}$",
    ) as refused:
        refilter(options)

    assert {name: (options.out / name).read_bytes() for name in OUTPUTS} == before
    assert str(huge) not in str(refused.value)


@pytest.mark.parametrize(("update", "grading", "problem"), REFILTER_OUTCOME_CASES)
def test_a_refilter_refuses_a_saved_outcome_outside_the_grading_declared_now(
    update: dict[str, object], grading: str, problem: str, tmp_path: Path
) -> None:
    """A survey saved under one grading and refiltered under another ranks nothing silently: the first read line whose outcome is outside the word declared now is refused by the line, the field and the word, never the value, before anything is staged.

    A refilter once published the new word's funnel over the old word's outcomes: a survey's
    verdicts reached the solve rates under fractional, and its scores changed a pass_fail pick.
    """

    options = options_of(PINNED, "example-scored", tmp_path)
    survey(options)
    path = options.out / "summaries.jsonl"
    rewritten = [
        s.model_copy(update=update) if s.turns else s for s in summaries_in(path)
    ]
    path.write_text(
        "".join(s.model_dump_json() + "\n" for s in rewritten), encoding="utf-8"
    )
    before = {name: (options.out / name).read_bytes() for name in OUTPUTS}
    declared = replace(options, source=replace(options.source, grading=grading))

    with pytest.raises(
        ValueError, match=f"^summaries.jsonl:1: {re.escape(problem)}$"
    ) as refused:
        refilter(declared)

    assert {name: (options.out / name).read_bytes() for name in OUTPUTS} == before
    assert str(tmp_path) not in str(refused.value)
    assert "0.4" not in str(refused.value)
    assert not [
        child for child in options.out.iterdir() if child.name not in (*OUTPUTS, ATIF)
    ]


@pytest.mark.parametrize(("runs", "rates"), SOLVE_RATE_CASES)
def test_the_solve_rate_is_the_resolved_count_shrunk_toward_the_sources_prior_by_ten_runs(
    runs: list[tuple[str, bool | None, int]],
    rates: dict[str, Fraction],
    tmp_path: Path,
) -> None:
    """A model's solve rate is (resolved + 10 * prior) / (runs + 10) exactly, the prior the source's resolved runs over its runs with a known outcome and 0 with none.

    The raw count over the model's runs put one of one at 1.0 over ninety of a hundred, and a
    rounded rate broke 1/3 against 5/15 by the division's last bit.
    """

    base = summaries_in(DATA / "example-issues" / "summaries.jsonl")[0]
    records = [
        base.model_copy(update={"session_model": model, "resolved": resolved})
        for model, resolved, count in runs
        for _ in range(count)
    ]
    arrived = tmp_path / "arrived.jsonl"
    arrived.write_text(
        "".join(record.model_dump_json() + "\n" for record in records), encoding="utf-8"
    )

    assert solve_rates(arrived) == rates


@pytest.mark.parametrize(("contest", "elsewhere", "winner"), RATE_SLOT_CASES)
def test_the_slot_within_a_tier_goes_by_the_exact_shrunk_rate_then_the_length_in_any_order_and_under_refilter(
    contest: list[tuple[str, int]],
    elsewhere: list[tuple[str, int, int]],
    winner: str,
    tmp_path: Path,
) -> None:
    """Within a tier the shrunk rate decides a task's slot, and two models at one exact rate fall to the report and the length, whichever run arrives first and under --refilter.

    The raw rate gave one of one the slot over ninety of a hundred, and a rounded rate broke 1/3
    against 5/15 by the division's last bit.

    Ninety of a hundred wins only under a prior below eight ninths, since the two models alone put
    it at 91 of 101, so ten failed runs of a third model hold it under. Two fresh runs over one
    stream write the same summaries.jsonl and funnel.json byte for byte, and --refilter writes them
    again but for its flag.
    """

    source = "example-issues"
    rows = leaderboard_rows(contest, elsewhere)
    losers = {f"run-{model}" for model, _ in contest} - {winner}
    slots = {row["trajectory_id"]: row["trajectory_id"] not in losers for row in rows}
    pool = sorted(
        row["trajectory_id"]
        for row in rows
        if row["resolved"] == 1 and row["trajectory_id"] not in losers
    )

    for order, ordered in (("given", rows), ("again", rows), ("reversed", rows[::-1])):
        (tmp_path / order).mkdir()
        summaries = surveyed(source, tmp_path / order, ordered)
        kept, in_pool = slots_of(summaries)
        assert (kept, sorted(in_pool)) == (slots, pool)

    assert_same_bytes_again_and_under_refilter(source, tmp_path)


def test_a_run_with_a_scrub_leftover_never_blocks_the_clean_run_of_its_task(
    tmp_path: Path,
) -> None:
    """A saved summary whose scrub left something unplaced loses its task's slot to the clean run of the task under --refilter, ahead of the length.

    Of the two issue runs sharing the first task, the one holding the slot keeps it until a
    leftover is recorded on it, then the other does.
    """

    source = "example-issues"
    options = options_of(PINNED, source, tmp_path)
    survey(options)
    path = options.out / "summaries.jsonl"
    summaries = summaries_in(path)
    pair = [s for s in summaries if s.task_sha256 == summaries[0].task_sha256]
    (holder,) = [s for s in pair if s.filters.deduplicated]
    (other,) = [s for s in pair if not s.filters.deduplicated]
    marked = holder.model_copy(
        update={"scrub": holder.scrub.model_copy(update={"leftovers": 1})}
    )
    path.write_text(
        "".join(
            (marked if s is holder else s).model_dump_json() + "\n" for s in summaries
        ),
        encoding="utf-8",
    )

    refilter(options)

    slots = {
        s.source_id: (s.filters.deduplicated, s.filters.scrub_clean)
        for s in summaries_in(path)
    }
    assert slots[holder.source_id] == (False, False)
    assert slots[other.source_id] == (True, True)


@pytest.mark.parametrize("failing_move", range(1, 2 * len(OUTPUTS) + 1))
def test_a_publish_that_fails_at_any_move_never_leaves_a_completion_record_beside_a_part(
    failing_move: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whichever of the twelve moves fails, a funnel.json in place stands beside the whole set it was written with, and every file moved aside is the previous one unchanged: the invariant a reader of the folder needs."""

    source = "example-chats"
    options = options_of(PINNED, source, tmp_path)
    survey(options)
    before = {name: (options.out / name).read_bytes() for name in OUTPUTS}
    moves = 0
    real_replace = Path.replace

    def failing_replace(self: Path, target: Path) -> Path:
        nonlocal moves
        moves += 1
        if moves == failing_move:
            raise OSError("disk went away")

        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", failing_replace)

    with pytest.raises(OSError, match="disk went away"):
        refilter(options)

    present = {
        name: (options.out / name).read_bytes()
        for name in OUTPUTS
        if (options.out / name).exists()
    }
    if "funnel.json" in present:
        assert present == before
    previous = next(options.out.glob(".previous-*"))
    moved = {
        name: (previous / name).read_bytes()
        for name in OUTPUTS
        if (previous / name).exists()
    }
    assert moved == {name: before[name] for name in moved}
    assert len(present) + len(moved) >= len(OUTPUTS) - 1 or set(present) == set(OUTPUTS)
    assert not list(options.out.glob(".staging-*"))


def test_a_run_touches_nothing_under_out_but_its_own_staging(tmp_path: Path) -> None:
    """A folder under --out that another writer owns, a previous set a stopped run left or a staging folder of a run still writing, must survive a run here: a run removes what it made and nothing by a name's prefix.

    What it made is the six records and the ATIF store's folder, the one listing of --out a pin
    holds.
    """

    options = options_of(PINNED, "example-chats", tmp_path)
    options.out.mkdir(parents=True)
    others = (
        options.out / ".previous-notes",
        options.out / ".staging-xyz",
        options.out / "keep",
    )
    for other in others:
        other.mkdir()
        (other / "file").write_text("theirs", encoding="utf-8")

    survey(options)

    assert all(
        (other / "file").read_text(encoding="utf-8") == "theirs" for other in others
    )
    assert {path.name for path in options.out.iterdir()} == {
        *OUTPUTS,
        ATIF,
        *(o.name for o in others),
    }


def test_a_run_that_fails_leaves_no_staging_of_its_own(tmp_path: Path) -> None:
    """A survey ended by the adapter's crash at a row and a refilter refused at a stale hand check must each leave no .staging folder behind: the staging goes with the block that made it, whatever ends the block.

    A row's refusal no longer ends the block, it folds into an empty run, so the block here ends
    on a crash of the adapter, which still propagates.
    """

    source = "example-issues"
    options = options_of(PINNED, source, tmp_path)
    (tmp_path / "broken").mkdir()
    broken = options_of(PINNED, source, tmp_path / "broken")
    broken = replace(broken, source=replace(broken.source, run_of=crashing_run_of))

    with pytest.raises(KeyError):
        survey(broken)
    assert not list(broken.out.glob(".staging-*"))

    survey(options)
    written = (options.out / "hand-check.jsonl").read_text(encoding="utf-8")
    sampled_id = json.loads(written.splitlines()[0])["raw_session_sha256"]
    # The stale record behind a blank line, so the refusal names the file's own line, 2, never the record's count, 1.
    stale = "\n" + written.replace(sampled_id, "0123456789ab" * 5 + "0123")
    (options.out / "hand-check.jsonl").write_text(stale, encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=r"hand-check\.jsonl:2: names a run summaries\.jsonl does not hold",
    ):
        refilter(options)
    assert not list(options.out.glob(".staging-*"))
    assert all((options.out / name).exists() for name in OUTPUTS)


@pytest.mark.parametrize("order", ["same-task-first", "other-task-first"])
def test_same_repo_counts_are_the_same_in_any_row_order(
    order: str, tmp_path: Path
) -> None:
    """One accepted run on task A beside two whole unresolved runs sharing a session, one on A and one on B: the shared session is the accepted run's candidate whichever comes first, since every task a session had is kept, in summary and reach."""

    source = "example-issues"
    rows = rows_of(PINNED, source)
    accepted = {**rows[0], "resolved": 1}
    shared = {
        **rows[1],
        "repo": accepted["repo"],
        "canonical_model": accepted["canonical_model"],
        "resolved": 0,
    }
    same_task = {
        **shared,
        "trajectory_id": "run-same",
        "instance_id": accepted["instance_id"],
    }
    other_task = {**shared, "trajectory_id": "run-other", "instance_id": "task-b"}
    ordered = (
        [same_task, other_task]
        if order == "same-task-first"
        else [other_task, same_task]
    )
    options = options_of(PINNED, source, tmp_path)
    options = replace(
        options,
        source=replace(
            options.source,
            entries=(
                FileEntry(
                    path=str(rows_file(PINNED, source, tmp_path, [accepted, *ordered]))
                ),
            ),
        ),
    )

    survey(options)

    summaries = {
        summary.source_id: summary
        for summary in summaries_in(options.out / "summaries.jsonl")
    }
    reach = json.loads((options.out / "reach.json").read_text(encoding="utf-8"))
    assert (
        summaries["run-same"].raw_session_sha256
        == summaries["run-other"].raw_session_sha256
    )
    assert summaries[accepted["trajectory_id"]].same_repo_sessions == 1
    assert (
        summaries[accepted["trajectory_id"]].same_repo_bytes
        == summaries["run-same"].bytes
    )
    assert [model["candidate_sessions"] for model in reach["models"]] == [1]


def test_the_reach_counts_a_session_two_repositories_can_take_once(
    tmp_path: Path,
) -> None:
    """One accepted run in each of two repositories, and the same unresolved session recorded in each under another task: each run counts it as its one candidate, and the reach counts it once with its bytes once, by session id across the repositories."""

    source = "example-issues"
    rows = rows_of(PINNED, source)
    first = {**rows[0], "resolved": 1, "repo": "example-org/alpha"}
    second = {
        **rows[0],
        "resolved": 1,
        "repo": "example-org/beta",
        "trajectory_id": "run-second",
        "instance_id": "task-second",
    }
    shared = {**rows[2], "resolved": 0, "instance_id": "task-shared"}
    in_alpha = {**shared, "repo": "example-org/alpha", "trajectory_id": "run-in-alpha"}
    in_beta = {**shared, "repo": "example-org/beta", "trajectory_id": "run-in-beta"}
    options = options_of(PINNED, source, tmp_path)
    options = replace(
        options,
        source=replace(
            options.source,
            entries=(
                FileEntry(
                    path=str(
                        rows_file(
                            PINNED, source, tmp_path, [first, second, in_alpha, in_beta]
                        )
                    )
                ),
            ),
        ),
    )

    survey(options)

    summaries = {s.source_id: s for s in summaries_in(options.out / "summaries.jsonl")}
    reach = json.loads((options.out / "reach.json").read_text(encoding="utf-8"))
    assert (
        summaries["run-in-alpha"].raw_session_sha256
        == summaries["run-in-beta"].raw_session_sha256
    )
    assert summaries[first["trajectory_id"]].same_repo_sessions == 1
    assert summaries["run-second"].same_repo_sessions == 1
    assert [model["candidate_sessions"] for model in reach["models"]] == [1]
    assert [model["candidate_bytes"] for model in reach["models"]] == [
        summaries["run-in-alpha"].bytes
    ]


def test_the_reach_counts_no_session_a_pool_run_cannot_use(tmp_path: Path) -> None:
    """Two whole runs with the same scrubbed text on different tasks are one stored session that is each run's own: the summaries say zero same-repo sessions, and the reach must say zero too, never a session no pool run can take."""

    source = "example-issues"
    rows = rows_of(PINNED, source)
    twin = {**rows[0], "trajectory_id": "run-twin", "instance_id": "twin-task"}
    options = options_of(PINNED, source, tmp_path)
    options = replace(
        options,
        source=replace(
            options.source,
            entries=(
                FileEntry(
                    path=str(rows_file(PINNED, source, tmp_path, [rows[0], twin]))
                ),
            ),
        ),
    )

    survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    reach = json.loads((options.out / "reach.json").read_text(encoding="utf-8"))
    assert len({summary.raw_session_sha256 for summary in summaries}) == 1
    assert [summary.same_repo_sessions for summary in summaries] == [0, 0]
    assert [model["candidate_sessions"] for model in reach["models"]] == [0]
    assert [model["candidate_bytes"] for model in reach["models"]] == [0]


def test_a_limited_run_records_the_bytes_of_every_listed_group(tmp_path: Path) -> None:
    """Under --limit the funnel must carry the bytes of every group the planner listed beside the workers' fetch: the listing charged the reader for every group, and a file on disk is fetched from no hub at all."""

    source = "example-issues"
    rows = rows_of(PINNED, source)[:4]
    options = options_of(PINNED, source, tmp_path, limit=1)
    options = replace(
        options,
        source=replace(
            options.source,
            entries=(FileEntry(path=str(rows_file(PINNED, source, tmp_path, rows))),),
        ),
    )
    (entry,) = options.source.entries
    groups = parquet.READER.groups(
        reading(PINNED, entry.path), entry.path, options.source.columns
    )

    funnel = survey(options)

    assert len(groups) == 2
    assert funnel.runs_in == 1
    assert (funnel.row_groups_read, funnel.row_groups_listed) == (1, 2)
    assert funnel.bytes_listed == groups[0].bytes + groups[1].bytes > 0
    assert funnel.bytes_read == 0


def test_the_parent_holds_one_group_per_worker_and_no_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source of any size must pass through the parent group by group.

    With one worker, read in this process, at most one group is in hand and the hand check's
    kept candidates beside it, so over three groups of two issue rows the summaries alive in the
    parent never exceed four at a time, below the six written, and fall to none at the end.
    """

    import thirdviewbench.data.survey.outputs as outputs_module
    import thirdviewbench.data.survey.rules as rules_module
    import thirdviewbench.data.survey.settle as settle_module
    import thirdviewbench.data.survey.slots as slots_module
    import thirdviewbench.data.survey.worker as worker_module
    from thirdviewbench.contracts.survey import summary as contracts

    live = 0
    peak = 0
    counted: set[int] = set()

    class Counted(RunSummary):
        """A summary that counts itself in as it is built or unpickled and out as it goes; a copy made past validation, which pydantic builds with no post-init, is never counted in and so never out."""

        def model_post_init(self, context: object) -> None:
            nonlocal live, peak
            del context
            counted.add(id(self))
            live += 1
            peak = max(peak, live)

        def __setstate__(self, state: dict[str, object]) -> None:
            nonlocal live, peak
            super().__setstate__(state)
            counted.add(id(self))
            live += 1
            peak = max(peak, live)

        def __del__(self) -> None:
            nonlocal live
            if id(self) in counted:
                counted.discard(id(self))
                live -= 1

    # The parent builds and reads the summaries itself under one worker, through the name each survey module
    # imports; a pool's workers hand theirs over pickled, built again in the parent through the contract's name.
    monkeypatch.setattr(contracts, "RunSummary", Counted)
    for module in (
        worker_module,
        rules_module,
        slots_module,
        settle_module,
        outputs_module,
    ):
        monkeypatch.setattr(module, "RunSummary", Counted)
    options = options_of(PINNED, "example-issues", tmp_path, workers=1)

    funnel = survey(options)

    assert funnel.runs_in == len(rows_of(PINNED, "example-issues"))
    assert 0 < peak <= (options.workers + 1) * ROW_GROUP_SIZE < funnel.runs_in
    assert live == 0


def test_the_session_id_is_the_stored_bytes_hashed() -> None:
    """The session's file name under sessions/ is this hash: a change to the line format or the hash width renames every stored session."""

    messages = [
        Message(role="user", kind="human", provenance="recorded", text="hi"),
        Message(
            role="assistant",
            kind="assistant",
            provenance="recorded",
            text="hello",
            tool_calls=[ToolCall(name="look", arguments={})],
        ),
    ]

    data = session_bytes(messages)

    assert data == (
        b'{"role":"user","text":"hi","tool_calls":[]}\n'
        b'{"role":"assistant","text":"hello","tool_calls":[{"name":"look","arguments":{}}]}\n'
    )
    assert (
        session_id_of(data)
        == "829947f6d8450961ca61457d0ba5057f316e60ca66f9eb93fdf51c1666e94a3f"
    )


def test_the_command_lists_the_sources_refuses_another_and_guards_the_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The registry and the command's help drift apart silently, and an --out git would track must be refused while an ignored one passes.

    Every public source is named in the help, a name outside every registry exits 2 at the command,
    and so does an --out under src/.

    The default --out has its own test below, through run_survey itself.
    """

    parser = build_parser()

    with pytest.raises(SystemExit) as left:
        parser.parse_args(["survey", "--help"])
    help_text = capsys.readouterr().out

    assert left.value.code == 0
    # The help wraps on hyphens, so a name is read with the wrapping taken out.
    unwrapped = "".join(help_text.split())
    for name in SOURCES:
        assert name in unwrapped

    with pytest.raises(SystemExit) as refused:
        cli.run_survey(
            parser.parse_args(
                [
                    "survey",
                    "no-such-source",
                    "--out",
                    str(ROOT / "work" / "survey-test"),
                ]
            )
        )

    assert refused.value.code == 2

    with pytest.raises(SystemExit) as tracked:
        parser.parse_args(
            ["survey", "deepswe-leaderboard", "--out", str(PACKAGE / "src")]
        )

    assert tracked.value.code == 2
    assert "would track" in capsys.readouterr().err

    args = parser.parse_args(
        ["survey", "deepswe-leaderboard", "--out", str(ROOT / "work" / "survey-test")]
    )

    assert args.out == ROOT / "work" / "survey-test"


class StandInFunnel:
    """The funnel run_survey prints, as much of it as it reads."""

    def model_dump_json(self, **_: object) -> str:
        return "{}"


def test_the_default_out_goes_through_run_survey_and_its_guard(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without --out, run_survey itself resolves work/survey/<source> under the main checkout, which git ignores, through the guard every --out goes through.

    So a change to the constant, to the ignore rule or to run_survey shows here: the control points
    the constant at src/ and run_survey exits 2.
    """

    taken: list[Path] = []

    def stand_in_survey(options: Options) -> StandInFunnel:
        taken.append(options.out)
        return StandInFunnel()

    monkeypatch.setattr(cli, "survey", stand_in_survey)
    parser = build_parser()
    args = parser.parse_args(["survey", "deepswe-leaderboard"])

    args.run(args)

    assert taken == [main_checkout() / "work" / "survey" / "deepswe-leaderboard"]
    assert capsys.readouterr().out.strip() == "{}"

    monkeypatch.setattr(cli, "SURVEY_OUT_UNDER_MAIN", Path("src"))
    with pytest.raises(SystemExit) as refused:
        args.run(parser.parse_args(["survey", "deepswe-leaderboard"]))

    assert refused.value.code == 2
    assert "would track" in capsys.readouterr().err
    assert taken == [main_checkout() / "work" / "survey" / "deepswe-leaderboard"]


@pytest.mark.parametrize("workers", [1, 2], ids=["one-worker", "two-workers"])
def test_the_hand_check_is_sampled_from_the_kept_runs_alone(
    workers: int, tmp_path: Path
) -> None:
    """An adapter keeping one row of each group of two gets a hand check of exactly the kept runs when --hand-check is their count, in key order, under one worker or two: a pick by offset over the planned rows would be short by the kept share."""

    source = "example-issues"
    options = options_of(PINNED, source, tmp_path, workers=workers, hand_check=3)
    options = replace(options, source=replace(options.source, run_of=every_other_run))

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    lines = (options.out / "hand-check.jsonl").read_text(encoding="utf-8").splitlines()
    sampled = [HandCheckRun.model_validate_json(line) for line in lines]
    keys = {
        summary.raw_session_sha256: hashlib.sha256(
            f"0\n{summary.raw_session_sha256}\n{summary.source_id}".encode()
        ).digest()
        for summary in summaries
    }
    assert funnel.runs_in == len(summaries) == 3
    assert [record.raw_session_sha256 for record in sampled] == sorted(
        keys, key=keys.__getitem__
    )


def survey_argv(source: str, out: Path, *flags: str) -> list[str]:
    """The command line of a survey of the source into `out` with the words tokenizer and two workers, then the flags."""

    return [
        "survey",
        source,
        "--out",
        str(out),
        "--tokenizer",
        "words",
        "--workers",
        "2",
        *flags,
    ]


def test_the_token_the_flag_names_reaches_every_hub_request_and_no_output_and_hf_token_alone_reaches_none(
    range_server: type[RangeServer],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Through the command and real workers, the value of the variable --hf-token-env names is the bearer on the planner's and every worker's request and in no output, and HF_TOKEN alone reaches no request.

    With the flag naming a set variable, every request the range server saw carries the value as
    the bearer, and the value is in no file under --out and on no line the command printed. With
    HF_TOKEN set and no flag, every request is anonymous: the reader once took HF_TOKEN implicitly.
    """

    source = "example-issues"
    monkeypatch.setitem(
        SOURCES,
        source,
        replace(PINNED.sources[source], entries=(FileEntry(path=HUB_LOCATION),)),
    )
    # A cache root the shell names would turn the range reads into fills the stand-in cannot serve.
    monkeypatch.delenv(cli.CACHE_VARIABLE, raising=False)
    monkeypatch.setenv("HF_TOKEN", "example-environment-token")
    monkeypatch.setenv("EXAMPLE_HUB_TOKEN", "example-planted-token")
    parser = build_parser()
    out = tmp_path / "out"
    args = parser.parse_args(
        survey_argv(source, out, "--hf-token-env", "EXAMPLE_HUB_TOKEN")
    )

    args.run(args)

    printed = capsys.readouterr()
    written_text = "".join(
        path.read_text(encoding="utf-8") for path in out.rglob("*") if path.is_file()
    )
    assert range_server.authorizations
    assert set(range_server.authorizations) == {"Bearer example-planted-token"}
    assert "example-planted-token" not in printed.out + printed.err
    assert written_text and "example-planted-token" not in written_text

    range_server.authorizations = []
    args = parser.parse_args(survey_argv(source, tmp_path / "anonymous"))

    args.run(args)

    assert range_server.authorizations
    assert set(range_server.authorizations) == {None}


@pytest.mark.parametrize(
    ("name", "value", "names_the_variable"),
    [
        ("EXAMPLE_UNSET_HUB_TOKEN", None, True),
        ("EXAMPLE_EMPTY_HUB_TOKEN", "", True),
        ("BAD NAME", "example-planted-token", False),
        ("BAD-NAME", "example-planted-token", False),
        ("1BAD", "example-planted-token", False),
    ],
    ids=["unset", "empty", "a-space", "a-dash", "a-leading-digit"],
)
def test_hf_token_env_is_refused_unset_empty_or_misshapen_before_any_survey(
    name: str,
    value: str | None,
    names_the_variable: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A named variable that is unset or empty exits 2 naming the flag and the variable, a name outside a variable's shape exits 2 naming the flag alone, and no survey starts either way.

    A misshapen name may be a token pasted where a name belongs, so it is never echoed. No survey
    started means no hub request went out, and a token the variable holds shows on no line.
    """

    taken: list[Options] = []

    def stand_in_survey(options: Options) -> StandInFunnel:
        taken.append(options)
        return StandInFunnel()

    monkeypatch.setattr(cli, "survey", stand_in_survey)
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    parser = build_parser()

    with pytest.raises(SystemExit) as refused:
        args = parser.parse_args(
            survey_argv("deepswe-leaderboard", tmp_path / "out", "--hf-token-env", name)
        )
        args.run(args)

    err = capsys.readouterr().err
    assert refused.value.code == 2
    assert "--hf-token-env" in err
    assert (name in err) == names_the_variable
    assert "example-planted-token" not in err
    assert taken == []


def test_under_refilter_the_token_variable_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--refilter makes no hub request, so --hf-token-env is accepted there as --cache is and its variable goes unread: set or unset, the refilter's options carry no token and nothing is refused."""

    taken: list[str | None] = []

    def stand_in_refilter(options: Options) -> StandInFunnel:
        taken.append(options.hub_token)
        return StandInFunnel()

    monkeypatch.setattr(cli, "refilter", stand_in_refilter)
    monkeypatch.delenv("EXAMPLE_UNSET_HUB_TOKEN", raising=False)
    monkeypatch.setenv("EXAMPLE_HUB_TOKEN", "example-planted-token")
    parser = build_parser()
    for name in ("EXAMPLE_UNSET_HUB_TOKEN", "EXAMPLE_HUB_TOKEN"):
        args = parser.parse_args(
            survey_argv(
                "deepswe-leaderboard",
                tmp_path / "out",
                "--refilter",
                "--hf-token-env",
                name,
            )
        )

        args.run(args)

    assert taken == [None, None]
    assert "example-planted-token" not in capsys.readouterr().out


# The kind a refused row's problem carries: a place and a kind, never a value.
REFUSED_KIND = "a row has no kind"

# The issues row the two adapters below refuse or crash on, the sole run of its task.
REFUSED_ROW = "run-0004"


def refusing_run_of(row: Row) -> Run:
    """The example issues' run for every row but one, which the adapter refuses as the house refuses a row outside its shape."""

    if row["trajectory_id"] == REFUSED_ROW:
        raise RowShapeError(f"{ISSUES.name}: {REFUSED_KIND}")

    return ISSUES.run_of(row)


def crashing_run_of(row: Row) -> Run:
    """The example issues' run for every row but one, on which the adapter crashes: a KeyError, no refusal of the house's."""

    if row["trajectory_id"] == REFUSED_ROW:
        raise KeyError("kind")

    return ISSUES.run_of(row)


def test_a_row_the_adapter_refuses_stands_as_an_empty_run_in_a_worker_and_the_survey_goes_on(
    tmp_path: Path,
) -> None:
    """A real survey once stopped whole on one row's refusal out of a worker, the per-row boundary re-raising it by position; a refused row is the row's.

    It stands as an empty run named by the refusal's kind at the row's position, its one problem
    (a run of no turns was never read, so no model is said to be unrecorded), counted once in
    funnel.json, never complete, the other rows surveyed as before and no id of the row on the
    record. A crash of the adapter, no refusal of the house's, still propagates out of the worker
    and stops the survey: the positive control.
    """

    source = ISSUES.name
    (tmp_path / "clean").mkdir()
    clean = survey(options_of(PINNED, source, tmp_path / "clean"))
    options = options_of(PINNED, source, tmp_path)
    options = replace(options, source=replace(options.source, run_of=refusing_run_of))

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    (unread,) = [s for s in summaries if REFUSED_KIND in s.problems]
    assert (funnel.runs_in, len(summaries)) == (clean.runs_in, clean.runs_in)
    assert funnel.problems[REFUSED_KIND] == 1
    assert funnel.after["complete"] == clean.after["complete"] - 1
    assert (unread.turns, unread.task_kind, unread.filters.complete) == (
        0,
        UNREAD_KIND,
        False,
    )
    assert unread.problems == (REFUSED_KIND,)
    assert re.fullmatch(r"group \d+ row \d+", unread.source_id)
    assert REFUSED_ROW not in (options.out / "summaries.jsonl").read_text("utf-8")

    (tmp_path / "crash").mkdir()
    # Two workers: the crash crosses a process boundary, the one case that keeps that path under test.
    crashing = options_of(PINNED, source, tmp_path / "crash", workers=2)
    crashing = replace(
        crashing, source=replace(crashing.source, run_of=crashing_run_of)
    )
    with pytest.raises(KeyError):
        survey(crashing)


# The kind two issues rows are refused by at the position the survey is at, as a reader's own refusal says it.
POSITIONED_KIND = "a row has no words"
POSITIONED_ROWS = {"run-0002", "run-0005"}


def positioned_refusing_run_of(row: Row) -> Run:
    """The example issues' run for every row but two, each refused by the kind alone, as an adapter's own refusal says it: the survey adds the position."""

    if row["trajectory_id"] in POSITIONED_ROWS:
        raise RowShapeError(POSITIONED_KIND)

    return ISSUES.run_of(row)


def test_two_rows_refused_at_their_positions_by_one_kind_count_twice_under_one_funnel_key(
    tmp_path: Path,
) -> None:
    """A problem count that fragments by row is no count: a refusal said at the survey's position, `group i row j: <kind>`, once keyed funnel.json's problems per row.

    Two rows refused by one kind count 2 under the kind alone; each stands as an unread run named
    by its own position, the kind alone its problem, so the position reaches no problem's text.
    """

    options = options_of(PINNED, ISSUES.name, tmp_path)
    options = replace(
        options, source=replace(options.source, run_of=positioned_refusing_run_of)
    )

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    unread = [s for s in summaries if s.task_kind == UNREAD_KIND]
    assert funnel.problems == {POSITIONED_KIND: 2}
    assert [s.problems for s in unread] == [(POSITIONED_KIND,)] * 2
    assert len({s.source_id for s in unread}) == 2
    assert all(re.fullmatch(r"group \d+ row \d+", s.source_id) for s in unread)


# The key under which the positioned reader below hands each row the position the boundary was at when it produced the row.
POSITION = "position"


def positioned_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The issues' rows, each carrying the refusal a reader's own would say for it at the position the boundary is at: the position and the kind, through the boundary's worded."""

    for row in ISSUES.reader.rows(boundary, group, columns, limit):
        yield {**row, POSITION: boundary.worded(POSITIONED_KIND)}


def refusing_as_the_reader_run_of(row: Row) -> Run:
    """The example issues' run for every row but two, each refused with the position in front of the kind, the way a reader's refusal through the boundary's worded reaches the handler."""

    if row["trajectory_id"] in POSITIONED_ROWS:
        raise RowShapeError(row[POSITION])

    return ISSUES.run_of(row)


def test_two_rows_refused_with_the_position_in_front_count_under_the_kind_alone(
    tmp_path: Path,
) -> None:
    """A refusal said the way a reader's own is, `group i row j: <kind>` through the boundary's worded, keys the funnel by the kind alone.

    The handler removes the position it set, so two rows refused so count 2 under one key and
    each unread run's problem is the kind, the position on its id alone.
    """

    options = options_of(PINNED, ISSUES.name, tmp_path)
    reader = Reader(groups=ISSUES.reader.groups, rows=positioned_rows)
    options = replace(
        options,
        source=replace(
            options.source, reader=reader, run_of=refusing_as_the_reader_run_of
        ),
    )

    funnel = survey(options)

    summaries = summaries_in(options.out / "summaries.jsonl")
    unread = [s for s in summaries if s.task_kind == UNREAD_KIND]
    assert funnel.problems == {POSITIONED_KIND: 2}
    assert [s.problems for s in unread] == [(POSITIONED_KIND,)] * 2
    assert all(re.fullmatch(r"group \d+ row \d+", s.source_id) for s in unread)
    assert all(not p.startswith("group") for s in summaries for p in s.problems)


def test_a_row_the_adapter_refuses_folds_in_the_parent_s_read_as_in_a_worker_s(
    tmp_path: Path,
) -> None:
    """read_group is the one boundary whichever process runs it: called in this process over the staged groups with the refusing adapter, it returns the unread summary beside the others instead of raising."""

    options = options_of(PINNED, ISSUES.name, tmp_path)
    source = replace(options.source, run_of=refusing_run_of)
    (entry,) = source.entries
    boundary = Boundary.of(source)
    groups = source.reader.groups(boundary, entry.path, source.columns)
    works = [
        Work(
            source,
            boundary.ticket_of(1, group),
            None,
            WORDS,
            SCAFFOLD,
            (),
            Retry(),
            0,
            0,
        )
        for group in groups
    ]

    summaries = [summary for work in works for summary in read_group(work).summaries]

    unread = [s for s in summaries if REFUSED_KIND in s.problems]
    assert len(summaries) == runs_written(ISSUES.name)
    assert [(s.turns, s.task_kind, s.problems) for s in unread] == [
        (0, UNREAD_KIND, (REFUSED_KIND,))
    ]

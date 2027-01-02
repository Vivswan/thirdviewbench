"""What the drafting pipeline's tests share: the hand-written logs and expected files, the stand-ins, one run's options, the scripted replies, and the texts the stand-ins build."""

import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.audit import RETRY, StillClock
from helpers.code import CODE
from helpers.draft import forbidden as forbidden_draft
from helpers.draft import stand_in as draft_stand_in
from helpers.embed import forbidden as forbidden_embed
from helpers.embed import stand_in as embed_stand_in
from helpers.endpoint import ENDPOINT_ARGV, ENDPOINTS, grouped

from thirdviewbench.arguments import GivenFile, GivenFolder, Resolved
from thirdviewbench.contracts.build import BuildRecord
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.root import ModelRef
from thirdviewbench.contracts.store import (
    SESSIONS_FILE,
    SessionRow,
    id_bytes,
    lean_message,
)
from thirdviewbench.contracts.survey.run import Message
from thirdviewbench.data.audit.retry import Clock
from thirdviewbench.data.audit.tokens import counter_of
from thirdviewbench.data.audit.walk import Reading
from thirdviewbench.data.build.draft.census import Door, census_of
from thirdviewbench.data.build.draft.logs import set_logs
from thirdviewbench.data.build.draft.options import ENCODE_THREADS, FolderName, Options
from thirdviewbench.data.build.draft.records import Dropped, Identity, identity
from thirdviewbench.data.build.draft.stages import Scripts
from thirdviewbench.data.build.draft.writer import Done, dropped_path
from thirdviewbench.data.store import schema_of
from thirdviewbench.data.survey.scrub import read_replacements
from thirdviewbench.workers import PACKAGE

DATA = PACKAGE / "tests" / "data" / "root-draft"
# The two invented session logs, one per folder under sessions/ (a folder named logs the fleet's ignore rules would hide from git): the folder --log-folder walks for both, and the two files named outright.
LOGS = DATA / "sessions"
LOG_A = LOGS / "a" / "one.jsonl"
LOG_B = LOGS / "b" / "two.jsonl"
EXPECTED_RECORDS = (DATA / "records.jsonl").read_text(encoding="utf-8")
EXPECTED_REPORT = (DATA / "report.json").read_text(encoding="utf-8")

# The queues artifact over the two hand-written logs, one personal bucket of quota 2, in root queues' shape.
QUEUES = DATA / "queues.json"

# The hand-written staged public tier, its example source and that source's first staged session with the source id its row carries.
STAGED = PACKAGE / "tests" / "data" / "root" / "store" / "data" / "public"
STAGED_SOURCE = "example-source"
# A staged source a test writes, and the source id of its one session.
WIDE_SOURCE = "wide-source"
WIDE_UPSTREAM = "wide-0001"

# The draft and embed calls as stand-ins, the sessions worker real.
SCRIPTS = Scripts(draft=draft_stand_in, embed=embed_stand_in)

# The two calls as stand-ins that fail the run on their first request: what a dry run must never start.
FORBIDDEN_SCRIPTS = Scripts(draft=forbidden_draft, embed=forbidden_embed)

# Three drafters, as the owner runs three, all on the one group at the default effort, medium, the two scorers whose scores are averaged, and the embedder beside them.
DRAFTERS = [grouped(f"drafter-{letter}") for letter in "abc"]
AUTHORS = [ModelRef(id=drafter.id, reasoning="medium") for drafter in DRAFTERS]
SCORERS = [grouped("scorer-a"), grouped("scorer-b")]
SCORER_A, SCORER_B = SCORERS
EMBEDDER = grouped("embedder-model")

# The logs door's two flags, the format and the source, which a logs line carries and a picks line leaves out.
LOGS_FLAGS = ["--log-format", "claude-code", "--source", "reader"]

# The models, the endpoint group and the logs door's flags as a root draft command line names them, beside the thresholds.
MODELS_ARGV = [
    "--drafters",
    *(str(drafter) for drafter in DRAFTERS),
    "--scorers",
    *(str(scorer) for scorer in SCORERS),
    "--embedder",
    str(EMBEDDER),
    *ENDPOINT_ARGV,
    *LOGS_FLAGS,
]

# The same line for a picks input, which reads no session log: the logs door's flags left out.
PICKS_MODELS_ARGV = MODELS_ARGV[: -len(LOGS_FLAGS)]

# How the hand-written logs are read unless a test says otherwise: as Claude Code's, under no patterns file.
READING = Reading("claude-code")

# The two sessions' source ids, the logs' own, and a third for a log a test writes.
UPSTREAM_A = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
UPSTREAM_B = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
UPSTREAM_C = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"

# The two sessions' ids: the content hashes of their scrubbed bytes, as the expected records name them.
SESSION_A = "7bab2aa31c21547fa21606a4f28e62853c76374bb396ff4fa20001e32b995ed5"
SESSION_B = "6096799d30d201978b0a5b2c694baab8ed61dd58aea2d81e23b07a623af62f29"

# A reply's blocks the sessions worker takes as no reply, thinking alone, and as a reply with no text, one tool call.
THINKING: list[dict[str, object]] = [
    {"type": "thinking", "thinking": "Reading the question."}
]
TOOL_ONLY = [
    {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "ls"}}
]

# The markers a scorer's built reply answers yes to, by the pipeline's question names, which every built candidate carries.
QUERY_MARKERS = "[grounded] [specific] [no_leakage]"
FACT_MARKERS = "[true_in_log] [necessary] [specific]"

# What the run says on stderr over both logs: the set's count, the estimate before the first call, a line per session, the cost after, the run line.
EXPECTED_STDERR = """set: 2 log(s)
estimate: 2 session(s), 64 session tokens under words, the base path with no redraft round
estimate: example:drafter-a: 12 calls, 2976 input tokens, 840 output tokens
estimate: example:drafter-b: 12 calls, 2976 input tokens, 840 output tokens
estimate: example:drafter-c: 12 calls, 2976 input tokens, 840 output tokens
estimate: example:scorer-a: 12 calls, 4656 input tokens, 1560 output tokens
estimate: example:scorer-b: 12 calls, 4656 input tokens, 1560 output tokens
estimate: example:embedder-model: 12 calls, 2520 input tokens, 0 output tokens
estimate: all models: 72 calls, 20760 input tokens, 5640 output tokens
session 7bab2aa31c21547fa21606a4f28e62853c76374bb396ff4fa20001e32b995ed5: kept, 5 queries, 30 facts
session 6096799d30d201978b0a5b2c694baab8ed61dd58aea2d81e23b07a623af62f29: kept, 5 queries, 30 facts
cost: example:drafter-a: 12 calls, 19228 input tokens over 12 of 12 calls, 6744 output tokens over 12 of 12 calls
cost: example:drafter-b: 12 calls, 19228 input tokens over 12 of 12 calls, 6744 output tokens over 12 of 12 calls
cost: example:drafter-c: 12 calls, 19228 input tokens over 12 of 12 calls, 6744 output tokens over 12 of 12 calls
cost: example:scorer-a: 12 calls, 34762 input tokens over 12 of 12 calls, 4266 output tokens over 12 of 12 calls
cost: example:scorer-b: 12 calls, 34762 input tokens over 12 of 12 calls, 4266 output tokens over 12 of 12 calls
cost: example:embedder-model: 12 calls, 780 input tokens over 12 of 12 calls, 0 output tokens over 0 of 12 calls
cost: all models: 72 calls, 127988 input tokens over 72 of 72 calls, 28764 output tokens over 60 of 72 calls
run: 2 kept, 0 dropped, 0 failed, 0 refused, 0 log(s) refused, 0 hold(s), 0.0 min
"""


def queues_of(
    folder: Path,
    buckets: Sequence[tuple[str, str, int, Sequence[str | tuple[str, str]]]],
    source: str = "reader",
) -> Path:
    """A queues artifact written under `folder` as queues.json in root queues' shape: per bucket its tier and pillar, its quota and its sessions in queue order, ranked from one.

    An item is under `source`, reader 1's unless named, or under its own source when given as a
    (source, session) pair. Each source's share is its head's count; the ordering, the cap, the
    embedder, the shortlist's hash and one check report's hash per tier with items are fixed.

    Returns:
        The artifact's path.
    """

    queues = []
    for tier, pillar, quota, sessions in buckets:
        named = [
            item if isinstance(item, tuple) else (source, item) for item in sessions
        ]
        heads = Counter(name for name, _ in named[:quota])
        queues.append(
            {
                "tier": tier,
                "pillar": pillar,
                "quota": quota,
                "dropped": 0,
                "shares": {
                    name: {"weight": 1.0, "chosen": heads[name]}
                    for name in dict.fromkeys(name for name, _ in named)
                },
                "items": [
                    {"source": name, "session_sha256": session, "rank": rank}
                    for rank, (name, session) in enumerate(named, 1)
                ],
            }
        )
    document = {
        "version": 1,
        "algorithm": "farthest_first",
        "cap": 1.0,
        "embedder": str(EMBEDDER),
        "shortlist": "0" * 64,
        "check_reports": dict.fromkeys(
            dict.fromkeys(q["tier"] for q in queues if q["items"]), "0" * 64
        ),
        "left_out": [],
        "queues": queues,
    }
    path = folder / "queues.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    return path


def session_hashes(
    out: Path, paths: tuple[Path, ...], **changes: object
) -> dict[str, str]:
    """Per source id under the paths, the session id the census stands it by, through the real sessions worker under the options a test runs with, so a test writes its artifact in the staged tier's keys."""

    given = options(out, paths=paths, **changes)
    scrub = () if given.scrub_list is None else read_replacements(given.scrub_list)
    logs = given.logs()
    census = census_of(
        given,
        scrub,
        counter_of(given.tokenizer, ENCODE_THREADS),
        Door(None, frozenset(), logs=set_logs(logs.logs, logs.reading)),
        Done(frozenset(), frozenset(), 0, 0),
    )

    return {key[1]: version.session for key, version in census.versions.items()}


def options(
    out: Path,
    *,
    paths: tuple[Path, ...] = (LOG_A, LOG_B),
    clock: Clock | None = None,
    scripts: Scripts = SCRIPTS,
    **changes: object,
) -> Options:
    """One run's options over the hand-written logs, the planted code among them, and any field changed.

    Two candidates per drafter, the thresholds at 0.5 and 0.9, example models
    on the tests' endpoint, one session and one request at a time, and a still clock; the source
    named reader where session logs are read through a worker format, none under the picks
    input, the staging format and a queues input that names no log by any form.

    The records file `out` is as given and resolved alike.
    """

    reading = changes.get("reading", READING)
    given = bool(paths) or any(changes.get(form) for form in ("log_folder", "log_list"))
    logs = (
        changes.get("picks") is None
        and isinstance(reading, Reading)
        and reading.adapter.worker
        and (changes.get("queues") is None or given)
    )
    # Any: the dict holds one value per field of Options for the ** call and `changes` may override any of them, so no one value type fits and a typed dict would restate the dataclass.
    fields: dict[str, Any] = {
        "paths": paths,
        "out": GivenFile(str(out), Resolved(out)),
        "source": "reader" if logs else None,
        "score": 0.5,
        "similarity": 0.9,
        "drafters": DRAFTERS,
        "candidates": 2,
        "scorers": SCORERS,
        "embedder": EMBEDDER,
        "endpoints": ENDPOINTS,
        "reading": READING,
        "code": CODE,
        "workers": 1,
        "window": 1,
        "retry": RETRY,
        "tokenizer": "words",
        "clock": clock or StillClock().clock(),
        "scripts": scripts,
        **changes,
    }

    # The source's name is parsed under the folder rule here, as the parser parses it on the line: a bare str is what Options refuses.
    source = fields["source"]
    if isinstance(source, str) and not isinstance(source, FolderName):
        fields["source"] = FolderName(source, "--source")

    return Options(**fields)


def needle_id(kind: str, value: str) -> str:
    """An entry's id as the needle file's format derives it, computed here on its own: the first 12 hex digits of the sha256 over the kind, a line feed and the value."""

    return hashlib.sha256(f"{kind}\n{value}".encode()).hexdigest()[:12]


def identified(text: str) -> Identity:
    """The text through identity() under no needle file, as a run without one writes an identity: what a test's expected record names a session by."""

    return identity(text, None)


def hashed(text: str) -> str:
    """The sha256 hex a sidecar line and the report name a dropped session's source and source id by, computed here on its own: over the text's UTF-8 bytes."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def needle_file(
    tmp_path: Path, *entries: tuple[str, str], raw: Sequence[str] = ()
) -> Path:
    """A typed needle file beside the test's output: one JSON line per (kind, value) with its derived id, a blank line among them, and any raw lines after them as written."""

    lines = [
        json.dumps({"id": needle_id(kind, value), "kind": kind, "value": value})
        for kind, value in entries
    ]
    path = tmp_path / "needles.jsonl"
    path.write_text("\n".join([*lines, "", *raw]) + "\n", encoding="utf-8")

    return path


def folder_given(path: Path) -> GivenFolder:
    """A folder as --log-folder hands it on: as typed, beside its path."""

    return GivenFolder(Given(str(path)), path)


def scripted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replies: dict[str, object]
) -> Path:
    """Script the draft stand-in's replies by request id, and give the stand-ins a counts folder under tmp_path, which the recorded drafts and a hold's count go to.

    Returns:
        The counts folder.
    """

    counts = tmp_path / "counts"
    counts.mkdir(exist_ok=True)
    drafts = tmp_path / "drafts.json"
    drafts.write_text(json.dumps(replies), encoding="utf-8")
    monkeypatch.setenv("STAND_IN_DRAFTS", str(drafts))
    monkeypatch.setenv("STAND_IN_COUNTS", str(counts))

    return counts


def asked(counts: Path) -> dict[str, list[str]]:
    """The requests the draft stand-in recorded, by id, each its messages' texts, the last request of an id standing."""

    requests = {}
    for line in (counts / "drafts.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        requests[record["id"]] = record["messages"]

    return requests


def dropped_of(out: Path) -> list[Dropped]:
    """The dropped-sessions sidecar's lines beside the records file, each as the sidecar's record; none for no sidecar."""

    beside = dropped_path(out)
    if not beside.exists():
        return []

    return [
        Dropped.model_validate_json(line)
        for line in beside.read_text(encoding="utf-8").splitlines()
    ]


def records_of(out: Path) -> list[BuildRecord]:
    """The records file's lines, each as the writer's record, split on the newline alone: a next-line character inside a record is the session's text, which splitlines would cut."""

    return [
        BuildRecord.model_validate_json(text)
        for text in out.read_text(encoding="utf-8").split("\n")
        if text
    ]


def prompts_of(out: Path) -> list[list[str]]:
    """Per line of the records file, the kept queries' prompts in order."""

    return [
        [query.prompt for query in record.trajectory.queries]
        for record in records_of(out)
        if record.trajectory is not None
    ]


def query_request(session: str, drafter: str, round_number: int = 0) -> str:
    """The id of a drafter's queries request for the session, as the pipeline spells it."""

    return f"{session}:queries:{round_number}:drafter-{drafter}"


def handle(text: str) -> str:
    """A query's handle in a facts request id, as the pipeline spells it."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def facts_request(
    session: str, drafter: str, query_text: str, round_number: int = 0, place: int = 0
) -> str:
    """The id of a drafter's facts request for one query of the session, as the pipeline spells it: the query's place among that round's queries, then its handle."""

    return (
        f"{session}:facts:{round_number}:drafter-{drafter}:{place}:{handle(query_text)}"
    )


def score_request(
    session: str,
    scorer: str,
    query_text: str | None = None,
    round_number: int = 0,
    place: int = 0,
) -> str:
    """The id of a scorer's batch request for the session, as the pipeline spells it: over the candidate queries, or over the candidate facts of one query by its place and handle."""

    if query_text is None:
        return f"{session}:score-queries:{round_number}:{scorer}"

    return f"{session}:score-facts:{round_number}:{scorer}:{place}:{handle(query_text)}"


def query(session: str, drafter: str, number: int, round_number: int = 0) -> str:
    """The text the draft stand-in builds for a drafter's normal query of the session."""

    request = query_request(session, drafter, round_number)

    return f"drafter-{drafter} query {number} for {request} {QUERY_MARKERS} [vec {request}:q{number}]"


def full_detail(session: str, drafter: str, round_number: int = 0) -> str:
    """The text the draft stand-in builds for a drafter's full-detail query of the session."""

    request = query_request(session, drafter, round_number)

    return f"drafter-{drafter} full detail for {request} {QUERY_MARKERS} [vec {request}:full]"


def weak_facts(
    session: str,
    query_text: str,
    count: int = 2,
    drafters: str = "abc",
    rounds: int = 2,
    place: int = 0,
) -> dict[str, object]:
    """Scripted replies that give the session's query `count` facts under the floor from every drafter, in every round, the count the schema asks for so the reply is weak and not outside its shape."""

    facts = [f"weak fact {number}" for number in range(1, count + 1)]

    return {
        facts_request(session, drafter, query_text, round_number, place): {
            "json": {"facts": facts}
        }
        for round_number in range(rounds)
        for drafter in drafters
    }


def log_of(
    session_id: str,
    turns: int,
    model: str | None = "example-model",
    content: Sequence[dict[str, object]] | None = None,
) -> str:
    """An invented Claude Code log of one session: `turns` reader turns, each answered by a reply under `model`, None for a reply naming no model, its blocks `content`, one text answering the turn by default."""

    records = []
    for index in range(turns):
        number = 2 * index + 1
        records.append(
            {
                "type": "user",
                "sessionId": session_id,
                "uuid": f"{number:08x}-0000-4000-8000-000000000000",
                "timestamp": f"2026-02-05T10:{index:02d}:00.000Z",
                "isSidechain": False,
                "message": {
                    "role": "user",
                    "content": f"Question {index + 1} of the session.",
                },
            }
        )
        message: dict[str, object] = {
            "id": f"msg_{index + 1}",
            "role": "assistant",
            "content": list(content)
            if content is not None
            else [{"type": "text", "text": f"Answer {index + 1} of the session."}],
        }
        if model is not None:
            message["model"] = model
        records.append(
            {
                "type": "assistant",
                "sessionId": session_id,
                "uuid": f"{number + 1:08x}-0000-4000-8000-000000000000",
                "timestamp": f"2026-02-05T10:{index:02d}:05.000Z",
                "isSidechain": False,
                "message": message,
            }
        )

    return "".join(json.dumps(record) + "\n" for record in records)


def last_reply_unnamed(log: str) -> str:
    """The log with the model taken off its last assistant record, as a session whose last reply names no model while an earlier one does."""

    records = [json.loads(line) for line in log.splitlines()]
    last = next(record for record in reversed(records) if record["type"] == "assistant")
    del last["message"]["model"]

    return "".join(json.dumps(record) + "\n" for record in records)


def without_replies(log: str) -> str:
    """The log with every assistant record left out, as a session the API never answered."""

    return "".join(
        line + "\n"
        for line in log.splitlines()
        if json.loads(line)["type"] != "assistant"
    )


def trailing(log: str, content: Sequence[dict[str, object]], model: str) -> str:
    """The log with one more assistant record after its last, under `model` and holding `content`: a record the API wrote after the last reply."""

    records = [json.loads(line) for line in log.splitlines()]
    records.append(
        {
            "type": "assistant",
            "sessionId": records[-1]["sessionId"],
            "uuid": "000000ff-0000-4000-8000-000000000000",
            "timestamp": "2026-02-05T10:59:00.000Z",
            "isSidechain": False,
            "message": {
                "id": "msg_trailing",
                "role": "assistant",
                "model": model,
                "content": list(content),
            },
        }
    )

    return "".join(json.dumps(record) + "\n" for record in records)


def grown(log: Path, source_id: str) -> None:
    """One more reader turn and reply appended to the log at `log`, its uuids its own, as a session a later run finds grown."""

    more = (
        log_of(source_id, 1)
        .replace("00000001-", "000000f1-")
        .replace("00000002-", "000000f2-")
    )
    log.write_text(log.read_text(encoding="utf-8") + more, encoding="utf-8")


def message(role: str, text: str, kind: str, provenance: str = "recorded") -> Message:
    """One stored turn with no calls."""

    return Message.model_validate(
        {
            "role": role,
            "text": text,
            "tool_calls": [],
            "kind": kind,
            "provenance": provenance,
        }
    )


def staged_tier_of(
    tmp_path: Path,
    messages: Sequence[Message],
    line: dict[str, object],
    source_yaml: str | None = None,
    license_bytes: bytes | None = None,
    name: str = WIDE_SOURCE,
) -> tuple[Path, str]:
    """A staged public tier under tmp_path with one stored session of `messages` under the source `name`: one row of the facts in `line` with the id and the hash the messages give.

    The row is written past the contract, as a planted row, so a row root check would refuse is
    a test's to make.

    source.yaml is copied from the staged example source unless `source_yaml` is given, and
    LICENSE.md is hand-written unless `license_bytes` is. A second call with another name adds a
    second source to the tier.

    Returns:
        The tier's root and the session's id, as a queue names it.
    """

    document, session = row_document(name, messages, line)
    source = tmp_path / "public" / "sources" / name
    source.mkdir(parents=True)
    if source_yaml is None:
        shutil.copy(
            STAGED / "sources" / STAGED_SOURCE / "source.yaml", source / "source.yaml"
        )
    else:
        (source / "source.yaml").write_text(source_yaml, encoding="utf-8")

    if license_bytes is None:
        license_bytes = b"# License\n\nHand-written for the tests.\n"

    (source / "LICENSE.md").write_bytes(license_bytes)
    write_documents(source, [document])

    return tmp_path / "public", session


def row_document(
    name: str, messages: Sequence[Message], line: Mapping[str, object]
) -> tuple[dict[str, object], str]:
    """One session row's document under the source `name`, the facts of `line` with the id the messages give and the messages in the lean form, past the contract; and the session's id.

    Returns:
        The document and the session's id, as a queue names it.
    """

    lean = [lean_message(message) for message in messages]
    digest = hashlib.sha256(id_bytes(lean)).hexdigest()
    document = {
        "source": name,
        "session_sha256": digest,
        **line,
        "messages": [message.model_dump() for message in lean],
    }

    return document, digest


def write_documents(source: Path, documents: Sequence[dict[str, object]]) -> None:
    """The source folder's sessions table as the documents, written past the contract through pyarrow under the record's schema: what a planted table looks like on disk."""

    pq.write_table(
        pa.Table.from_pylist(list(documents), schema=schema_of(SessionRow)),
        source / SESSIONS_FILE,
    )


# The facts of a test's staged session over three turns, less the source, the id and the hash the messages give.
STAGED_LINE: dict[str, object] = {
    "source_id": WIDE_UPSTREAM,
    "raw_session_sha256": None,
    "repo_sha256": None,
    "session_model": "example-model",
    "task_kind": "session",
    "language": "en",
    "tokens": 8,
    "tool_outputs_truncated": 0,
    "tokens_dropped": 0,
    "turns": 3,
    "human_turns": 1,
    "dictated_format": False,
    "own_format_instruction": False,
}

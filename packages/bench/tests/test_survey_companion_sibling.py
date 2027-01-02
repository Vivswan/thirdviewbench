"""The sibling companion: a run whose record carries no first user message opens with the one its siblings carry, the records of its key at the source's own revision, found in one pass over every row.

What would drift silently: a waiting run would open with a text its siblings do not all carry,
or with one borrowed from another key; a key no sibling carries would pass as served; a key
whose siblings disagree would refuse the whole source instead of standing as its waiting run's
problem; a run lacking a key field would key under nothing; a key's value or a sibling's text
would reach a refusal, a problem or a traceback; a row would be read a second time for its text;
the provenance would lose the key fields or name a path; the sibling form would admit a
repository, or the repository form key fields.
"""

import errno
import json
import traceback
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.atif import read_back
from helpers.claude_code import entry, reply, result, text
from helpers.code import CODE
from helpers.contracts import place_among
from helpers.survey_companion import COMMIT as REVISION
from helpers.survey_companion import (
    REVISIONS,
    TABLE_CSV,
    csv_text,
    fielded,
    written_folder,
)

from thirdviewbench.contracts.atif import (
    CompanionRead,
    FieldRead,
    IndexLine,
    SiblingOpened,
)
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.survey.companion import (
    Companion,
    OpenerFromRepository,
    OpenerFromSiblings,
    SiblingOpener,
    same_repository,
)
from thirdviewbench.contracts.survey.declared import Declared, FileEntry
from thirdviewbench.contracts.survey.run import Message, Run, ToolCall
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.data.survey.outputs.atif_store import (
    FOLDER,
    INDEX,
    SUFFIX,
    write_document,
)
from thirdviewbench.data.survey.outputs.outputs import LATE_INDEX
from thirdviewbench.data.survey.run import Options, survey, works_of
from thirdviewbench.data.survey.sources import companion as companions
from thirdviewbench.data.survey.sources import companion_sibling as sibling
from thirdviewbench.data.survey.sources.companion import (
    CompanionError,
    opened_from_siblings,
    sibling_declared,
    with_companion,
)
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.formats import atif
from thirdviewbench.data.survey.sources.loader import attached
from thirdviewbench.data.survey.sources.records import (
    FIELD_ABSENT,
    Reader,
    Row,
    RowGroup,
    RowShapeError,
    Siblings,
    Source,
    Waiting,
    agentic_source,
    declared,
    domained,
    graded,
)
from thirdviewbench.data.survey.worker.worker import Work, at_rows, scrubbed_run
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.testing.runs import disk_companion, options_of, pinnable
from thirdviewbench.testing.staging import Pinned

NAME = "example-sibling"

# The sibling declaration: two key fields, and the record field holding the request body.
KEY_FIELDS = ("harness", "lease")
OPENER_FIELD = "request"
OPENER: dict[str, object] = {
    "host": "sibling",
    "key_fields": list(KEY_FIELDS),
    "opener_field": OPENER_FIELD,
    "body_form": "request_body",
}
DECLARATION: dict[str, object] = {"opener": OPENER}

# The same part over session rows: the record holds a Claude Code session log's rows under the opener field.
SESSION_OPENER: dict[str, object] = {**OPENER, "body_form": "session_rows"}
SESSION_DECLARATION: dict[str, object] = {"opener": SESSION_OPENER}

# The one fixed prompt of a key, planted, and a second and a third text: no refusal or traceback below carries any.
TEXT_A = "a sentence the first record planted"
TEXT_B = "a sentence the second record planted"
TEXT_C = "a sentence the other key planted"

# A key value planted: no refusal, output or traceback below carries it.
PLANTED_LEASE = "/example/planted-lease"

# The key of the planted lease under each harness, as the index renders it: canonical JSON of each value.
KEY_CODEX = (json.dumps("codex"), json.dumps(PLANTED_LEASE))
KEY_GEMINI = (json.dumps("gemini"), json.dumps(PLANTED_LEASE))

# The repository companion the readers must leave unchanged: a commit, as every pinned summary writes it.
COMMIT = "0" * 40

# The declared part around a companion, as the funnel records it.
DECLARED_PART: dict[str, object] = {
    "subsets": [],
    "field_filters": {},
    "skip_files": [],
    "model": None,
}


def chat_body(text: str) -> dict[str, object]:
    """A chat completions request body whose first user message is the text, after a system message."""

    return {
        "messages": [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": text},
            {"role": "assistant", "content": "On it."},
        ]
    }


def responses_body(text: str) -> dict[str, object]:
    """A Responses request body whose first user message is the text, its content in parts."""

    return {
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": text}]},
        ]
    }


def session_rows(first_user: str) -> list[dict[str, object]]:
    """A Claude Code session log's rows, the worker's own shapes, whose first user row carries the text: the prompt row and one reply."""

    return [entry("user", first_user), reply([text("Listing.")], "msg-1", "end_turn")]


def tool_first_rows() -> list[dict[str, object]]:
    """A session log whose first user row is a tool result, so it carries no first user message before one."""

    return [
        entry("user", [result("a.py")]),
        reply([text("Done.")], "msg-1", "end_turn"),
    ]


def tool_then_human_rows(reply_text: str) -> list[dict[str, object]]:
    """A resumed session's log: a tool result first, then a human row carrying the text, a reply and never the opener."""

    return [*tool_first_rows(), entry("user", reply_text)]


def api_row(source_id: str, task: str, harness: str, lease: str, body: object) -> Row:
    """A record of an API-body run, or of a session-logged one: its body carries the first user message."""

    return {
        "id": source_id,
        "task": task,
        "harness": harness,
        "lease": lease,
        OPENER_FIELD: body,
    }


def events_row(source_id: str, task: str, harness: str, lease: str) -> Row:
    """A record of an event-stream run: no request body, so no first user message of its own."""

    return {"id": source_id, "task": task, "harness": harness, "lease": lease}


# The rows in file order, one group each: a waiting run before its siblings, two siblings of its key carrying one text in the two request forms, a sibling of another key sharing the lease, a waiting run of a key no sibling carries.
ROWS: tuple[Row, ...] = (
    events_row("events-1", "t1", "codex", PLANTED_LEASE),
    api_row("api-1", "t1", "codex", PLANTED_LEASE, chat_body(TEXT_A)),
    api_row("api-2", "t2", "codex", PLANTED_LEASE, responses_body(TEXT_A)),
    api_row("api-3", "t3", "gemini", PLANTED_LEASE, chat_body(TEXT_C)),
    events_row("events-2", "t4", "gemini", "lease-b"),
)

# The rows of a key whose one sibling carries one text, then of a key whose two siblings carry two: the first key's waiting run opens, the second's stands with the problem.
DIFFERING: tuple[Row, ...] = (
    events_row("events-1", "t1", "codex", PLANTED_LEASE),
    api_row("api-1", "t1", "codex", PLANTED_LEASE, chat_body(TEXT_A)),
    events_row("events-2", "t2", "gemini", PLANTED_LEASE),
    api_row("api-2", "t2", "gemini", PLANTED_LEASE, chat_body(TEXT_B)),
    api_row("api-3", "t3", "gemini", PLANTED_LEASE, chat_body(TEXT_C)),
)

# The word every planted text and the planted lease carry: no line the survey prints and no problem string below carries it.
PLANTED_WORD = "planted"


def recorded_opening(body: object) -> str | None:
    """The first user message of a hand-written body as the adapter reads it into a recorded human turn; None for a body carrying none.

    The second chat message, the first user item's first part of a Responses input, or the first
    user row's words of a session log.
    """

    if isinstance(body, list):
        for row in body:
            if not isinstance(row, dict):
                continue

            message = row.get("message")
            words = message.get("content") if isinstance(message, dict) else None
            if row.get("type") == "user" and isinstance(words, str):
                return words

        return None

    assert isinstance(body, dict)
    messages = body.get("messages")
    if isinstance(messages, list) and len(messages) > 1:
        return str(messages[1]["content"])

    items = body.get("input")
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and item.get("role") == "user":
                return str(item["content"][0]["text"])

    return None


def run_of(row: Row) -> Run:
    """A research run of the row: an API-body run opens with the recorded human turn its body carries; an event-stream run has a call, its result and a final report, and no human turn of its own."""

    body = row.get(OPENER_FIELD)
    text = recorded_opening(body) if isinstance(body, (dict, list)) else None
    opening: list[Message] = []
    if text is not None:
        opening = [
            Message(
                role="user",
                text=text,
                tool_calls=[],
                kind="human",
                provenance="recorded",
            )
        ]

    return Run(
        source=NAME,
        source_id=str(row["id"]),
        pillar="research",
        session_model="example/model-a",
        repository=None,
        task=str(row["task"]),
        task_kind="DNA",
        language="unknown",
        verifiable=True,
        resolved=True,
        ended=True,
        end_kind="final_report",
        messages=[
            *opening,
            Message(
                role="assistant",
                text="",
                tool_calls=[ToolCall(name="ls", arguments={"path": "."})],
                kind="assistant",
                provenance="recorded",
            ),
            Message(
                role="tool",
                text="a.txt",
                tool_calls=[],
                kind="tool_result",
                provenance="recorded",
            ),
            Message(
                role="assistant",
                text="Final report: one file, a.txt.",
                tool_calls=[],
                kind="assistant",
                provenance="recorded",
            ),
        ],
    )


def line_groups(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """One group per run, from the one JSON Lines file, read by the test itself."""

    del boundary, columns
    lines = Path(location).read_text(encoding="utf-8").splitlines()

    return [RowGroup(location, index, 1, 0) for index in range(len(lines))]


def line_rows(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The group's one row, read by the test itself, each read tallied by the group's index in a file beside the rows, so a second read of a row shows."""

    del boundary, columns
    if limit == 0:
        return

    with Path(f"{group.location}.reads").open("a", encoding="utf-8") as tally:
        tally.write(f"{group.index}\n")
    lines = Path(group.location).read_text(encoding="utf-8").splitlines()
    yield json.loads(lines[group.index])


READER = Reader(groups=line_groups, rows=line_rows)


def rows_file(root: Path, rows: Sequence[Row] = ROWS) -> Path:
    """The rows as one JSON Lines file under the root."""

    path = root / "runs.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    return path


def source_with(
    entries: tuple[FileEntry, ...], companion: object, place: str = "companion"
) -> Source:
    """The hand-written source over the entries, with the companion declared when given and the opener's place."""

    source = Source(
        name=NAME,
        record=agentic_source(
            "research",
            "research",
            "https://example.com/sibling",
            "Apache-2.0",
            "private",
        ),
        entries=entries,
        columns=("id", "task", "harness", "lease", OPENER_FIELD),
        reader=READER,
        version="1",
        run_of=run_of,
        grading="pass_fail",
        domain="ml",
        opener_place=place,
    )

    return declared(source, companion=companion)


def source_over(
    root: Path, rows: Sequence[Row] = ROWS, companion: object = DECLARATION
) -> Source:
    """The source over its rows file written under the root, the sibling-hosted opener part declared, the request form unless another declaration is given."""

    return source_with((FileEntry(path=str(rows_file(root, rows))),), companion)


def late_document_by_hand(
    source: Source, folder: Path, source_id: str, companion: CompanionRead | None
) -> bytes:
    """The ATIF document a direct open writes for a run that waited, what a late-written document is compared with byte for byte.

    The first step replayed over every row to gather the siblings, the run opened from them,
    scrubbed as a worker scrubs it, and written under the folder; the replay reads the rows file
    again, so it runs after the once-each reads pin.
    """

    options = Options(source=source, out=folder / "out", code=CODE, workers=2)
    works, _ = works_of(options, ())
    replay = attached(works[0].source)
    assert replay.fielded is None
    boundary = Boundary.of(replay)
    held: list[tuple[Waiting, Work]] = []
    for work in works:
        group = boundary.admitted(work.ticket, "primary")
        columns = boundary.columns_with_filters(replay.columns)
        rows = iter(replay.reader.rows(boundary, group, columns, work.limit))
        for where, row in at_rows(boundary, rows, group.index):
            read = graded(replay.run_of(row), replay.grading, replay.name)
            raw = domained(read, replay, where)
            opened = with_companion(raw, row, replay, boundary, where)
            if isinstance(opened, Waiting):
                held.append((opened, work))
    [(waiting, work)] = [item for item in held if item[0].run.source_id == source_id]
    run, _, _ = opened_from_siblings(
        waiting, sibling_declared(replay), boundary.siblings
    )
    scrubbed, _ = scrubbed_run(run, work.scaffold, work.listed, waiting.where)
    folder.mkdir(exist_ok=True)
    digest = write_document(folder, scrubbed, CODE, companion)

    return (folder / f"{digest}{SUFFIX}").read_bytes()


def slot_companions_of(store: Path) -> dict[str, CompanionRead | None]:
    """What each run's document records the companion gave it, by the run's source id, read from the store's index and the documents it names."""

    read: dict[str, CompanionRead | None] = {}
    for line in (store / INDEX).read_text(encoding="utf-8").splitlines():
        entry = IndexLine.model_validate_json(line)
        document = (store / f"{entry.hash}{SUFFIX}").read_bytes()
        slot = atif.trajectory_slot(read_back(document), NAME, "document")
        assert slot is not None
        read[entry.source_id] = slot.companion

    return read


def hash_of(store: Path, source_id: str) -> str:
    """The document hash the store's index names for the run."""

    for line in (store / INDEX).read_text(encoding="utf-8").splitlines():
        entry = IndexLine.model_validate_json(line)
        if entry.source_id == source_id:
            return entry.hash

    raise AssertionError(source_id)


def reads_of(root: Path) -> list[int]:
    """The group indexes the reader was asked for, in order of the reads."""

    tally = (root / "runs.jsonl.reads").read_text(encoding="utf-8").split()

    return [int(index) for index in tally]


def lines_of(folder: Path) -> dict[str, dict[str, object]]:
    """The written summaries by source id."""

    text = (folder / "out" / "summaries.jsonl").read_text(encoding="utf-8")
    lines = [json.loads(line) for line in text.splitlines()]

    return {str(line["source_id"]): line for line in lines}


def test_a_survey_opens_each_waiting_run_from_its_key_s_siblings_and_counts_the_key_no_sibling_carries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The waiting run of a key whose two siblings carry one text, in the two request forms, opens with it and is complete; the waiting run of a key no sibling carries stands without an opener under the counted fact.

    The ATIF index keeps the rows' order and positions, the late run's line at the place its row
    kept, and the late index file is gone once the two are interleaved. The late run's document is
    byte for byte the one a direct open writes, and records the sibling read, the key fields and
    the sibling record's document by its hash, beside the summary's SiblingOpener.

    The opened run's provenance is the key fields' names and the first sibling's id; the siblings
    keep their recorded turns; the unserved run is served from neither key sharing one value with
    it.

    Two workers read the groups, the waiting run's before its siblings', and each row is read
    once; the summaries stand in the source's row order, and the tied deduplication slot of the
    two rows of one task goes to the smaller source id in any stream order, the expected flags
    computed from the rows' ids; the progress line counts the runs opened and the runs left with
    none; the funnel records the sibling declaration; no output
    carries the key's value. The summary's companion slot holds the repository form's commit as
    every pinned summary writes it, or the sibling record, and refuses one without key fields.
    """

    source = source_over(tmp_path)

    funnel = survey(
        Options(
            source=source,
            out=tmp_path / "out",
            code=CODE,
            tokenizer="words",
            workers=2,
        )
    )

    lines = lines_of(tmp_path)
    progress = capsys.readouterr().err
    assert list(lines) == ["events-1", "api-1", "api-2", "api-3", "events-2"]
    # The rows of one task tie in every rank key: the slot goes to the smallest source id among them.
    tied = sorted(str(row["id"]) for row in ROWS if row["task"] == "t1")
    keeper = min(tied)
    assert len(tied) == 2
    assert {name: line["filters"]["deduplicated"] for name, line in lines.items()} == {
        name: name not in tied or name == keeper for name in lines
    }
    assert "row group 0: 1 runs opened from their siblings, 0 with none" in progress
    assert "row group 4: 0 runs opened from their siblings, 1 with none" in progress
    assert funnel.declared.companion == Companion(**DECLARATION)
    assert (funnel.runs_in, funnel.facts) == (5, {sibling.NO_SIBLING: 1})
    store = tmp_path / "out" / FOLDER
    index = [
        IndexLine.model_validate_json(line)
        for line in (store / INDEX).read_text(encoding="utf-8").splitlines()
    ]
    assert [line.position for line in index] == [1, 2, 3, 4, 5]
    assert [line.raw_session_sha256 for line in index] == [
        line["raw_session_sha256"] for line in lines.values()
    ]
    assert not (store / LATE_INDEX).exists()
    late_line = next(
        line
        for line in index
        if line.raw_session_sha256 == lines["events-1"]["raw_session_sha256"]
    )
    document = (store / f"{late_line.hash}{SUFFIX}").read_bytes()
    slot = atif.trajectory_slot(read_back(document), NAME, "document")
    sibling_read = CompanionRead(
        opener=SiblingOpened(
            kind="sibling", key_fields=KEY_FIELDS, sibling=hash_of(store, "api-1")
        ),
        field=None,
    )
    assert slot is not None and slot.companion == sibling_read
    assert slot_companions_of(store)["api-1"] is None
    assert lines["events-1"]["companion"] == {
        "kind": "sibling",
        "key_fields": ["harness", "lease"],
        "source_id": "api-1",
    }
    assert RunSummary.model_validate(lines["events-1"]).companion == SiblingOpener(
        kind="sibling", key_fields=KEY_FIELDS, source_id="api-1"
    )
    assert {name: line["filters"]["complete"] for name, line in lines.items()} == {
        "events-1": True,
        "api-1": True,
        "api-2": True,
        "api-3": True,
        "events-2": False,
    }
    assert {name: line["human_turns"] for name, line in lines.items()} == {
        "events-1": 1,
        "api-1": 1,
        "api-2": 1,
        "api-3": 1,
        "events-2": 0,
    }
    assert {name: line.get("facts") for name, line in lines.items()} == {
        "events-1": None,
        "api-1": None,
        "api-2": None,
        "api-3": None,
        "events-2": {sibling.NO_SIBLING: 1},
    }
    assert [name for name, line in lines.items() if "companion" in line] == ["events-1"]
    assert sorted(reads_of(tmp_path)) == [0, 1, 2, 3, 4]
    assert (
        late_document_by_hand(source, tmp_path / "by-hand", "events-1", sibling_read)
        == document
    )
    for output in sorted(
        path for path in (tmp_path / "out").rglob("*") if path.is_file()
    ):
        assert PLANTED_LEASE not in output.read_text(encoding="utf-8"), output.name
    bare = lines["api-1"]
    with_commit = RunSummary.model_validate({**bare, "companion": COMMIT})
    with_sibling = RunSummary.model_validate(lines["events-1"])
    assert with_commit.companion == COMMIT
    assert with_commit.model_dump(mode="json")["companion"] == COMMIT
    assert (
        RunSummary.model_validate_json(with_sibling.model_dump_json()) == with_sibling
    )
    with pytest.raises(RefusalError):
        validated(
            {**bare, "companion": {"kind": "sibling", "key_fields": []}}, RunSummary
        )


def test_a_key_whose_siblings_carry_two_texts_is_its_waiting_run_s_problem_by_count_and_the_rest_of_the_source_is_surveyed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two siblings of one key with different first messages leave no text to choose: the waiting run stands without an opener under the problem naming their count, and the survey goes on.

    The other key's waiting run opens from its one text. The problem is in the summary's own
    problems field and in the funnel's count of it; the run has no opener, no provenance and no
    fact. No text, no key value and no word of them is in any line the survey printed or in any
    problem string; the rows file carries them all, the positive control.
    """

    source = source_over(tmp_path, DIFFERING)
    rows = (tmp_path / "runs.jsonl").read_text(encoding="utf-8")
    # The count the problem names is the distinct texts the disagreeing key's siblings carry.
    differing = {
        recorded_opening(row[OPENER_FIELD])
        for row in DIFFERING
        if row["harness"] == "gemini" and OPENER_FIELD in row
    }
    problem = f"{sibling.OPENERS_DIFFER}: {len(differing)} distinct texts"

    funnel = survey(Options(source=source, out=tmp_path / "out", code=CODE, workers=2))

    lines = lines_of(tmp_path)
    summaries = {name: RunSummary.model_validate(line) for name, line in lines.items()}
    # The funnel's count of a problem is the runs whose summaries carry it, each name once per run.
    problems = [name for summary in summaries.values() for name in summary.problems]
    printed = capsys.readouterr()
    assert list(lines) == ["events-1", "api-1", "events-2", "api-2", "api-3"]
    assert funnel.runs_in == len(DIFFERING)
    assert funnel.problems == {name: problems.count(name) for name in problems}
    assert funnel.facts == {}
    assert {name: summary.problems for name, summary in summaries.items()} == {
        "events-1": (),
        "api-1": (),
        "events-2": (problem,),
        "api-2": (),
        "api-3": (),
    }
    assert summaries["events-1"].companion == SiblingOpener(
        kind="sibling", key_fields=KEY_FIELDS, source_id="api-1"
    )
    assert summaries["events-2"].companion is None
    assert "companion" not in lines["events-2"] and "facts" not in lines["events-2"]
    assert {name: summary.human_turns for name, summary in summaries.items()} == {
        "events-1": 1,
        "api-1": 1,
        "events-2": 0,
        "api-2": 1,
        "api-3": 1,
    }
    assert {name: summary.filters.complete for name, summary in summaries.items()} == {
        "events-1": True,
        "api-1": True,
        "events-2": False,
        "api-2": True,
        "api-3": True,
    }
    said = printed.out + printed.err + json.dumps([*problems, *funnel.problems])
    assert PLANTED_WORD not in said
    assert TEXT_B in rows and TEXT_C in rows and PLANTED_LEASE in rows
    assert (
        PLANTED_WORD in TEXT_B
        and PLANTED_WORD in TEXT_C
        and PLANTED_WORD in PLANTED_LEASE
    )


def test_the_first_step_gathers_the_record_s_text_into_the_boundary_and_hands_back_waiting_a_run_without_a_recorded_opener(
    tmp_path: Path,
) -> None:
    """A record whose body carries a first user message, in either request form, goes into the boundary's index under its key, the run keeping its recorded opener; a record carrying none hands its run back waiting.

    The key is the fields' values as canonical JSON.
    """

    source = source_over(tmp_path)
    boundary = Boundary.of(source)
    events, chat, responses, other, _ = ROWS
    waiting_run = run_of(events)

    kept_chat = with_companion(run_of(chat), chat, source, boundary, "group 1 row 0")
    kept_responses = with_companion(
        run_of(responses), responses, source, boundary, "group 2 row 0"
    )
    kept_other = with_companion(run_of(other), other, source, boundary, "group 3 row 0")
    waiting = with_companion(waiting_run, events, source, boundary, "group 0 row 0")

    assert kept_chat == (run_of(chat), None)
    assert kept_responses == (run_of(responses), None)
    assert kept_other == (run_of(other), None)
    assert waiting == Waiting(waiting_run, KEY_CODEX, "group 0 row 0")
    assert boundary.siblings.by_key == {
        KEY_CODEX: {TEXT_A: "api-1"},
        KEY_GEMINI: {TEXT_C: "api-3"},
    }


def test_the_second_step_opens_the_waiting_run_with_its_key_s_one_text_after_the_system_turns_and_borrows_from_no_other_key() -> (
    None
):
    """Under the whole index the waiting run opens with the rebuilt human turn after its leading system turn; a key no sibling carries leaves the run as it stands with the fact counted; a blank text is refused by position and kind.

    The provenance is the key fields' names and the id of the first sibling in the pass's order,
    and the other key's text is never borrowed.
    """

    part = OpenerFromSiblings(**OPENER)
    system = Message(
        role="system",
        text="Be brief.",
        tool_calls=[],
        kind="system",
        provenance="recorded",
    )
    run = run_of(ROWS[0]).model_copy(
        update={"messages": [system, *run_of(ROWS[0]).messages]}
    )
    first = Siblings()
    first.add(KEY_CODEX, "api-2", TEXT_A)
    second = Siblings()
    second.add(KEY_CODEX, "api-1", TEXT_A)
    second.add(KEY_GEMINI, "api-3", TEXT_C)
    first.merge(second)
    blank = Siblings()
    blank.add(KEY_CODEX, "api-9", "  \n")

    opened, rebuilt_from, _ = opened_from_siblings(
        Waiting(run, KEY_CODEX, "group 0 row 0"), part, first
    )
    unserved, nothing, _ = opened_from_siblings(
        Waiting(run, (json.dumps("gemini"), json.dumps("lease-b")), "group 4 row 0"),
        part,
        first,
    )

    assert first.by_key == {
        KEY_CODEX: {TEXT_A: "api-2"},
        KEY_GEMINI: {TEXT_C: "api-3"},
    }
    assert [message.role for message in opened.messages[:2]] == ["system", "user"]
    assert (opened.messages[1].text, opened.messages[1].kind) == (TEXT_A, "human")
    assert opened.messages[1].provenance == companions.REBUILT
    assert rebuilt_from == SiblingOpener(
        kind="sibling", key_fields=KEY_FIELDS, source_id="api-2"
    )
    assert (unserved.messages, unserved.facts, nothing) == (
        run.messages,
        {sibling.NO_SIBLING: 1},
        None,
    )
    with pytest.raises(CompanionError) as refused:
        opened_from_siblings(Waiting(run, KEY_CODEX, "group 0 row 0"), part, blank)

    assert str(refused.value) == f"{NAME}: group 0 row 0: {companions.EMPTY_PROMPT}"


def test_a_record_lacking_a_key_field_is_refused_by_the_field_s_position_never_by_a_value(
    tmp_path: Path,
) -> None:
    """A record without the second key field refuses its run by the row's position and the field's position among the declared, and no value of the record is in the refusal or its traceback."""

    source = source_over(tmp_path)
    boundary = Boundary.of(source)
    row: Row = {"id": "events-9", "task": "t9", "harness": PLANTED_LEASE}

    with pytest.raises(CompanionError) as refused:
        with_companion(run_of(row), row, source, boundary, "group 0 row 0")

    said = "".join(traceback.format_exception(refused.value))
    assert str(refused.value) == (
        f"{NAME}: group 0 row 0: key field 2: {sibling.NO_KEY_FIELD}"
    )
    assert PLANTED_LEASE not in said and "events-9" not in said


def test_a_record_s_body_without_a_user_turn_or_a_field_that_is_null_carries_no_text(
    tmp_path: Path,
) -> None:
    """A body whose list holds no user turn, a null field and an absent field carry no text, so the run waits; a body with neither list is refused by the row and the opener field's position as outside the three dialects, the house's reader's rule.

    A tool message is no user turn; an input list beside an empty messages list names the
    Responses dialect; a message without its content field is refused by the row and the opener
    field's position, in the house's reader's words. A body given as JSON text reads as the
    mapping, but a record whose run opens with no recorded human turn waits and adds no text to
    the index: only a taken record's text is a sibling's, since a record that waits writes no
    document a late run could name. The body is read before the run waits, so a malformed one is
    refused whether or not its run opens with a recorded turn.
    """

    source = source_over(tmp_path)
    boundary = Boundary.of(source)
    neither = {
        **events_row("e-neither", "t", "codex", PLANTED_LEASE),
        OPENER_FIELD: {"model": "example"},
    }
    with pytest.raises(RowShapeError) as outside:
        with_companion(run_of(neither), neither, source, boundary, "group 7 row 0")

    assert str(outside.value) == (
        f"{NAME}: group 7 row 0: {sibling.OPENER_FIELD} is a body outside the three dialects"
    )
    bodies: list[object] = [
        {"messages": [{"role": "system", "content": "x"}]},
        {"messages": [{"role": "tool", "content": "x", "tool_call_id": "call-1"}]},
        None,
    ]

    for index, body in enumerate(bodies):
        row = {
            **events_row(f"e-{index}", "t", "codex", PLANTED_LEASE),
            OPENER_FIELD: body,
        }
        opened = with_companion(
            run_of(row), row, source, boundary, f"group {index} row 0"
        )
        assert isinstance(opened, Waiting), index
    row = {
        **events_row("e-text", "t", "codex", PLANTED_LEASE),
        OPENER_FIELD: json.dumps(chat_body(TEXT_A)),
    }
    both = {
        **events_row("e-both", "t", "codex", PLANTED_LEASE),
        OPENER_FIELD: {"messages": [], **responses_body(TEXT_B)},
    }
    with_companion(run_of(row), row, source, boundary, "group 9 row 0")
    with_companion(run_of(both), both, source, boundary, "group 10 row 0")

    assert boundary.siblings.by_key == {KEY_CODEX: {TEXT_B: "e-both"}}
    assert boundary.siblings.pending == {"e-both": (KEY_CODEX, TEXT_B)}
    contentless = {
        **events_row("e-bare", "t", "codex", PLANTED_LEASE),
        OPENER_FIELD: {"messages": [{"role": "user"}]},
    }
    with pytest.raises(RowShapeError) as refused:
        with_companion(
            run_of(contentless), contentless, source, boundary, "group 2 row 3"
        )

    assert (
        str(refused.value)
        == f"{NAME}: group 2 row 3: {sibling.OPENER_FIELD} message 0 is outside the chat completions message's shape"
    )


@pytest.mark.parametrize("place", ["log", "record"])
def test_a_sibling_companion_under_a_logged_or_record_opener_is_refused_as_against_the_place(
    place: str, tmp_path: Path
) -> None:
    """The sibling form is an opener: declared under log or record it is the declaration fault the place names, by the row's position."""

    source = source_with(
        (FileEntry(path=str(rows_file(tmp_path))),), DECLARATION, place
    )
    row = ROWS[1]

    with pytest.raises(CompanionError) as refused:
        with_companion(run_of(row), row, source, Boundary.of(source), "group 1 row 0")

    assert (
        str(refused.value)
        == f"{NAME}: group 1 row 0: {companions.PLACE_AGAINST_COMPANION}"
    )


@pytest.mark.parametrize(
    ("declaration", "line"),
    [
        (
            {"opener": {**OPENER, "repository": "example-org/example-set"}},
            f"companion.opener.sibling: {place_among(OPENER, 'repository')}: Extra inputs are not permitted",
        ),
        (
            {"opener": {**OPENER, "revisions": [{"since": None, "commit": COMMIT}]}},
            f"companion.opener.sibling: {place_among(OPENER, 'revisions')}: Extra inputs are not permitted",
        ),
        (
            {"opener": {**OPENER, "prep": {"kind": "file"}}},
            f"companion.opener.sibling: {place_among(OPENER, 'prep')}: Extra inputs are not permitted",
        ),
        (
            {"opener": {**OPENER, "key_fields": []}},
            "companion.opener.sibling.key_fields: Tuple should have at least 1 item after validation, not 0",
        ),
        (
            {
                "opener": {
                    "host": "disk",
                    "repository": "/example/companion",
                    "revisions": [{"since": None, "commit": COMMIT}],
                    "prep": {
                        "kind": "file",
                        "path": "runs/{task}/instruction.md",
                        "strip_leading_comment": False,
                        "replaced": None,
                        "id_form": None,
                    },
                    "key_fields": list(KEY_FIELDS),
                }
            },
            "companion.opener.disk: key 5 of 5: Extra inputs are not permitted",
        ),
        (
            {"opener": {**OPENER, "host": PLANTED_LEASE}},
            "companion.opener: union_tag_invalid under host",
        ),
        (
            {"opener": {k: v for k, v in OPENER.items() if k != "body_form"}},
            "companion.opener.sibling.body_form: Field required",
        ),
        (
            {"opener": {**OPENER, "body_form": PLANTED_LEASE}},
            "companion.opener.sibling.body_form: Input should be 'request_body' or 'session_rows'",
        ),
    ],
    ids=[
        "a sibling form with a repository",
        "a sibling form with revisions",
        "a sibling form with an opener prep",
        "a sibling form with no key field",
        "a repository form with key fields",
        "a host of neither form",
        "a sibling part without the body's form",
        "a body form of neither word",
    ],
)
def test_the_sibling_form_carries_no_repository_and_the_repository_form_no_key_fields(
    declaration: dict[str, object], line: str
) -> None:
    """Each form refuses the other's fields at construction, by the field's place and the rule's sentence; a host word of neither form is refused by the discriminator's name, never by the planted value."""

    with pytest.raises(RefusalError) as refused:
        validated({**DECLARED_PART, "companion": declaration}, Declared)

    assert refused.value.problems()[0].startswith(line)
    assert PLANTED_LEASE not in str(refused.value)


def test_the_two_forms_round_trip_in_a_declared_part_and_the_repository_form_writes_the_bytes_it_wrote() -> (
    None
):
    """A declared part with the sibling form reads back as itself and writes the declaration as given; one with the repository form writes the bytes it wrote before the sibling form, so every pinned funnel stands."""

    with_sibling = Declared.model_validate({**DECLARED_PART, "companion": DECLARATION})
    repository = {
        "opener": {
            "host": "disk",
            "repository": "/example/companion",
            "revisions": [{"since": None, "commit": COMMIT}],
            "prep": {
                "kind": "file",
                "path": "runs/{task}/instruction.md",
                "strip_leading_comment": False,
                "replaced": None,
                "id_form": None,
            },
        }
    }
    with_repository = Declared.model_validate(
        {**DECLARED_PART, "companion": repository}
    )
    before = (
        '{"subsets":[],"field_filters":{},"skip_files":[],"model":null,'
        '"companion":{"opener":{"host":"disk","repository":"/example/companion",'
        '"revisions":[{"since":null,"commit":"' + COMMIT + '"}],'
        '"prep":{"kind":"file","path":"runs/{task}/instruction.md",'
        '"strip_leading_comment":false,"replaced":null,"id_form":null}}}}'
    )

    assert with_sibling.companion == Companion(**DECLARATION)
    assert with_sibling.model_dump(mode="json")["companion"] == DECLARATION
    assert Declared.model_validate_json(with_sibling.model_dump_json()) == with_sibling
    assert isinstance(with_repository.companion, Companion)
    assert with_repository.model_dump_json() == before
    assert Declared.model_validate_json(before) == with_repository


def test_a_survey_s_rows_are_read_once_each_and_a_waiting_run_s_group_is_accounted_for_twice_at_most(
    tmp_path: Path,
) -> None:
    """Under one worker the groups go in the plan's order and the waiting runs open after the last row, so each row is read once whatever the worker count, and the summaries are as many as the rows."""

    source = source_over(tmp_path)

    funnel = survey(Options(source=source, out=tmp_path / "out", code=CODE, workers=1))

    assert funnel.runs_in == 5
    assert sorted(reads_of(tmp_path)) == [0, 1, 2, 3, 4]
    assert replace(source, companion=None).companion is None


def responses_input_body(*items: dict[str, object]) -> dict[str, object]:
    """A Responses request body whose input list holds the items before the one user message carrying TEXT_A."""

    user = {"role": "user", "content": [{"type": "input_text", "text": TEXT_A}]}

    return {"input": [*items, user]}


def test_a_responses_request_s_reasoning_item_item_reference_and_call_output_pass_before_the_user_turn(
    tmp_path: Path,
) -> None:
    """A Responses request input list is read by the request reader: a reasoning item, an item reference and a function call output holding text parts before the user message are no user turn and no refusal.

    So the waiting run, first in file order under two workers, opens with the one text the three
    siblings carry.
    """

    rows = (
        events_row("events-1", "t1", "codex", PLANTED_LEASE),
        api_row(
            "api-1",
            "t1",
            "codex",
            PLANTED_LEASE,
            responses_input_body(
                {"type": "reasoning", "id": "rs-example", "summary": []}
            ),
        ),
        api_row(
            "api-2",
            "t2",
            "codex",
            PLANTED_LEASE,
            responses_input_body({"type": "item_reference", "id": "msg-example"}),
        ),
        api_row(
            "api-3",
            "t3",
            "codex",
            PLANTED_LEASE,
            responses_input_body(
                {
                    "type": "function_call_output",
                    "call_id": "call-example",
                    "output": [{"type": "input_text", "text": "done"}],
                }
            ),
        ),
    )
    source = source_over(tmp_path, rows)

    funnel = survey(Options(source=source, out=tmp_path / "out", code=CODE, workers=2))

    lines = lines_of(tmp_path)
    assert funnel.runs_in == 4
    assert lines["events-1"]["companion"] == {
        "kind": "sibling",
        "key_fields": ["harness", "lease"],
        "source_id": "api-1",
    }
    assert {name: line["human_turns"] for name, line in lines.items()} == {
        "events-1": 1,
        "api-1": 1,
        "api-2": 1,
        "api-3": 1,
    }
    assert sibling.NO_SIBLING not in funnel.facts


def test_a_session_rows_part_rebuilds_the_opener_from_the_siblings_first_user_row(
    tmp_path: Path,
) -> None:
    """Under the session-rows form the waiting run opens with the first user row two siblings' session logs carry alike, read through the house's reader of that log, the waiting row first under two workers.

    A log whose first user row is a tool result is no sibling, so its key's runs stand without an
    opener under the fact; so is a resumed session's log, a tool result first and a human reply
    after it, whose reply opens no run and reaches no line of the waiting one.
    """

    rows = (
        events_row("events-1", "t1", "codex", PLANTED_LEASE),
        api_row("api-1", "t1", "codex", PLANTED_LEASE, session_rows(TEXT_A)),
        api_row("api-2", "t2", "codex", PLANTED_LEASE, session_rows(TEXT_A)),
        events_row("events-2", "t3", "gemini", "lease-b"),
        api_row("api-3", "t4", "gemini", "lease-b", tool_first_rows()),
        events_row("events-3", "t5", "claude", "lease-c"),
        api_row("api-4", "t6", "claude", "lease-c", tool_then_human_rows(TEXT_B)),
    )
    source = source_over(tmp_path, rows, SESSION_DECLARATION)
    part = OpenerFromSiblings(**SESSION_OPENER)

    funnel = survey(Options(source=source, out=tmp_path / "out", code=CODE, workers=2))
    resumed = sibling.opener_text(rows[6], part, NAME, "group 6 row 0")
    opened = sibling.opener_text(rows[1], part, NAME, "group 1 row 0")

    lines = lines_of(tmp_path)
    assert funnel.declared.companion == Companion(**SESSION_DECLARATION)
    assert (funnel.runs_in, funnel.facts) == (7, {sibling.NO_SIBLING: 3})
    assert (resumed, opened) == (None, TEXT_A)
    assert lines["events-1"]["companion"] == {
        "kind": "sibling",
        "key_fields": ["harness", "lease"],
        "source_id": "api-1",
    }
    assert {name: line["human_turns"] for name, line in lines.items()} == {
        "events-1": 1,
        "api-1": 1,
        "api-2": 1,
        "events-2": 0,
        "api-3": 0,
        "events-3": 0,
        "api-4": 1,
    }
    assert {name: line.get("facts") for name, line in lines.items()} == {
        "events-1": None,
        "api-1": None,
        "api-2": None,
        "events-2": {sibling.NO_SIBLING: 1},
        "api-3": {sibling.NO_SIBLING: 1},
        "events-3": {sibling.NO_SIBLING: 1},
        "api-4": None,
    }
    assert "companion" not in lines["events-3"]
    assert TEXT_B not in json.dumps(lines["events-3"])


def test_session_logs_whose_first_user_rows_differ_leave_the_waiting_run_standing_with_the_problem_by_count(
    tmp_path: Path,
) -> None:
    """Two siblings' logs with different first user rows leave no text to choose: the waiting run stands as it was under the problem naming their count.

    No opener, no provenance and no document; neither row's text nor the key's value is in the
    problem.
    """

    source = source_over(tmp_path, ROWS, SESSION_DECLARATION)
    boundary = Boundary.of(source)
    part = OpenerFromSiblings(**SESSION_OPENER)
    first = api_row("api-1", "t1", "codex", PLANTED_LEASE, session_rows(TEXT_A))
    second = api_row("api-2", "t2", "codex", PLANTED_LEASE, session_rows(TEXT_B))
    waiting_row = events_row("events-1", "t1", "codex", PLANTED_LEASE)

    with_companion(run_of(first), first, source, boundary, "group 1 row 0")
    with_companion(run_of(second), second, source, boundary, "group 2 row 0")
    waiting = with_companion(
        run_of(waiting_row), waiting_row, source, boundary, "group 0 row 0"
    )
    assert isinstance(waiting, Waiting)
    run, rebuilt_from, document = opened_from_siblings(waiting, part, boundary.siblings)

    distinct = boundary.siblings.by_key[KEY_CODEX]
    problem = f"{sibling.OPENERS_DIFFER}: {len(distinct)} distinct texts"
    assert set(distinct) == {TEXT_A, TEXT_B}
    assert (run.problems, run.messages, run.facts) == (
        (problem,),
        waiting.run.messages,
        {},
    )
    assert (rebuilt_from, document) == (None, None)
    assert (
        TEXT_A not in problem and TEXT_B not in problem and PLANTED_LEASE not in problem
    )


@pytest.mark.parametrize(
    ("declaration", "body", "kind"),
    [
        (DECLARATION, session_rows(TEXT_A), "list, not dict"),
        (SESSION_DECLARATION, chat_body(TEXT_A), "dict, not list"),
        (SESSION_DECLARATION, "/example/planted/session.jsonl", "str, not list"),
    ],
    ids=[
        "a session log under the request form",
        "a request body under the session form",
        "a path under the session form",
    ],
)
def test_a_body_of_the_other_form_is_refused_by_position_and_kind_never_read_as_the_declared_one(
    declaration: dict[str, object], body: object, kind: str, tmp_path: Path
) -> None:
    """No sniffing between the forms: a request-form part refuses a session log, a session-rows part refuses a request body and a path alike, each by the row's position, the field's role and the kinds, never a word of the body."""

    source = source_over(tmp_path, ROWS, declaration)
    boundary = Boundary.of(source)
    row = api_row("api-9", "t9", "codex", PLANTED_LEASE, body)

    with pytest.raises(RowShapeError) as refused:
        with_companion(run_of(row), row, source, boundary, "group 0 row 0")

    said = "".join(traceback.format_exception(refused.value))
    assert (
        str(refused.value) == f"{NAME}: group 0 row 0: {sibling.OPENER_FIELD} is {kind}"
    )
    assert TEXT_A not in said and PLANTED_LEASE not in said and "planted" not in said


def test_the_other_forms_refusal_carries_no_context_while_the_worker_handles_an_exception(
    tmp_path: Path,
) -> None:
    """Raised while the worker handles an exception, a planted system error here, the other form's refusal has no cause and no context: a reader of the chain prints the one line.

    Nothing of the handled exception, the record or the key reaches it.
    """

    source = source_over(tmp_path, ROWS, SESSION_DECLARATION)
    boundary = Boundary.of(source)
    row = api_row("api-9", "t9", "codex", PLANTED_LEASE, chat_body(TEXT_A))

    try:
        raise OSError(errno.EIO, "planted")
    except OSError:
        with pytest.raises(RowShapeError) as refused:
            with_companion(run_of(row), row, source, boundary, "group 0 row 0")

    said = "".join(traceback.format_exception(refused.value))
    assert refused.value.__cause__ is None and refused.value.__context__ is None
    assert (
        str(refused.value)
        == f"{NAME}: group 0 row 0: {sibling.OPENER_FIELD} is dict, not list"
    )
    assert said.count("Traceback (most recent call last)") == 1
    assert TEXT_A not in said and PLANTED_LEASE not in said and "planted" not in said


def test_a_sibling_opener_part_and_a_repository_field_part_serve_one_run_each_its_own_way(
    tmp_path: Path,
) -> None:
    """One declaration, two hosts: the waiting run opens with its siblings' text and its field comes from the repository's table at the run's revision under the task's key.

    The provenance is the sibling form; a run whose task the table lacks counts the field's fact
    beside the opener's; the funnel records both parts as declared.
    """

    table = csv_text(rows=(("t1", "mathematics"),), header=("case", "domain"))
    folder = written_folder(tmp_path, {TABLE_CSV: table})
    declaration: dict[str, object] = {
        "opener": OPENER,
        "field": {
            "host": "disk",
            "repository": str(folder),
            "revisions": REVISIONS,
            "table": TABLE_CSV,
            "format": "csv",
            "key": "case",
            "key_from": "task",
            "value": "domain",
        },
    }
    source = replace(
        source_with((FileEntry(path=str(rows_file(tmp_path))),), declaration),
        fielded=fielded,
    )

    funnel = survey(Options(source=source, out=tmp_path / "out", code=CODE, workers=2))

    lines = lines_of(tmp_path)
    assert funnel.declared.companion == Companion(**declaration)
    assert funnel.declared.companion.field is not None
    assert funnel.declared.companion.field.revisions[0].commit == REVISION
    assert lines["events-1"]["companion"] == {
        "kind": "sibling",
        "key_fields": ["harness", "lease"],
        "source_id": "api-1",
    }
    assert {name: line["language"] for name, line in lines.items()} == {
        "events-1": "mathematics",
        "api-1": "mathematics",
        "api-2": "unknown",
        "api-3": "unknown",
        "events-2": "unknown",
    }
    assert lines["events-2"].get("facts") == {FIELD_ABSENT: 1, sibling.NO_SIBLING: 1}
    assert funnel.facts == {FIELD_ABSENT: 3, sibling.NO_SIBLING: 1}
    store = tmp_path / "out" / FOLDER
    domain = FieldRead(column="domain", text="mathematics")
    read = slot_companions_of(store)
    assert read["events-1"] == CompanionRead(
        opener=SiblingOpened(
            kind="sibling", key_fields=KEY_FIELDS, sibling=hash_of(store, "api-1")
        ),
        field=domain,
    )
    assert read["api-1"] == CompanionRead(opener=None, field=domain)
    assert read["events-2"] is None


def test_a_record_with_a_text_but_no_recorded_opener_waits_and_is_no_sibling_of_its_own(
    tmp_path: Path,
) -> None:
    """A record whose body carries a first user message while its run opens with no recorded human turn waits like any other and lends its text to no one, itself included.

    Alone under its key it counts `no sibling opener`, its document is written late with no
    companion read, and the pass raises nothing.

    The text is in the record; the index holds no entry for the key, and the summary names no
    sibling.
    """

    rows = (
        api_row(
            "events-1", "t1", "codex", PLANTED_LEASE, json.dumps(chat_body(TEXT_A))
        ),
    )
    source = source_over(tmp_path, rows)

    funnel = survey(Options(source=source, out=tmp_path / "out", code=CODE, workers=2))

    lines = lines_of(tmp_path)
    assert (funnel.runs_in, funnel.facts) == (1, {sibling.NO_SIBLING: 1})
    assert lines["events-1"]["human_turns"] == 0
    assert "companion" not in lines["events-1"]
    assert slot_companions_of(tmp_path / "out" / FOLDER) == {"events-1": None}


def test_the_index_keeps_a_document_for_the_record_it_kept_first_alone() -> None:
    """The index holds a document hash under the key and text it kept a record for, and for no other.

    A record carrying a text another carried first keeps none, nor does one that never carried
    a text; across workers the fold keeps the first worker's record and drops the other worker's
    document for the same key and text; one source id naming two records under two keys keeps
    each record's document under its own key and text.
    """

    first = Siblings()
    first.add(KEY_CODEX, "a-1", TEXT_A)
    first.add(KEY_CODEX, "a-2", TEXT_A)
    first.documented("a-1", "1" * 64)
    first.documented("a-2", "2" * 64)
    first.documented("a-waiting", "3" * 64)
    second = Siblings()
    second.add(KEY_CODEX, "b-1", TEXT_A)
    second.add(KEY_GEMINI, "b-2", TEXT_C)
    second.documented("b-1", "4" * 64)
    second.documented("b-2", "5" * 64)

    first.merge(second)
    shared = Siblings()
    shared.add(KEY_CODEX, "x-1", TEXT_A)
    shared.documented("x-1", "6" * 64)
    shared.add(KEY_GEMINI, "x-1", TEXT_C)
    shared.documented("x-1", "7" * 64)

    assert first.by_key == {KEY_CODEX: {TEXT_A: "a-1"}, KEY_GEMINI: {TEXT_C: "b-2"}}
    assert first.documents == {
        (KEY_CODEX, TEXT_A): "1" * 64,
        (KEY_GEMINI, TEXT_C): "5" * 64,
    }
    assert first.pending == {}
    assert first.document_of(KEY_CODEX, TEXT_A) == "1" * 64
    assert first.document_of(KEY_GEMINI, TEXT_A) is None
    assert (
        shared.document_of(KEY_CODEX, TEXT_A),
        shared.document_of(KEY_GEMINI, TEXT_C),
    ) == (
        "6" * 64,
        "7" * 64,
    )


def test_the_field_s_text_passes_the_scrub_before_any_document_or_summary_records_it(
    tmp_path: Path,
) -> None:
    """A table value named in the source's replacements reaches no output raw: the run opened at once and the run opened late both record the placeholder in the summary's slot and in the document's field read, and the value sits in the table alone.

    The scrub pass that the run's own fields go through takes the field's text too, so nothing
    after the scrub sees the table's raw text.
    """

    table = csv_text(rows=(("t1", "mathematics"),), header=("case", "domain"))
    folder = written_folder(tmp_path, {TABLE_CSV: table})
    declaration: dict[str, object] = {
        "opener": OPENER,
        "field": {
            "host": "disk",
            "repository": str(folder),
            "revisions": REVISIONS,
            "table": TABLE_CSV,
            "format": "csv",
            "key": "case",
            "key_from": "task",
            "value": "domain",
        },
    }
    source = replace(
        source_with((FileEntry(path=str(rows_file(tmp_path))),), declaration),
        fielded=fielded,
        replacements=(("mathematics", "FIELD-PLACEHOLDER"),),
    )

    survey(Options(source=source, out=tmp_path / "out", code=CODE, workers=2))

    lines = lines_of(tmp_path)
    store = tmp_path / "out" / FOLDER
    read = slot_companions_of(store)
    placeholder = FieldRead(column="domain", text="FIELD-PLACEHOLDER")
    assert (lines["events-1"]["language"], lines["api-1"]["language"]) == (
        "FIELD-PLACEHOLDER",
        "FIELD-PLACEHOLDER",
    )
    assert read["api-1"] == CompanionRead(opener=None, field=placeholder)
    assert read["events-1"] is not None and read["events-1"].field == placeholder
    outputs = sorted(path for path in (tmp_path / "out").rglob("*") if path.is_file())
    assert all(
        "mathematics" not in path.read_text(encoding="utf-8") for path in outputs
    )
    assert "mathematics" in (folder / REVISION / TABLE_CSV).read_text(encoding="utf-8")


def test_the_test_staging_keeps_a_sibling_hosted_part_and_moves_a_repository_part_alone(
    tmp_path: Path,
) -> None:
    """The run helpers' staging keeps a sibling-hosted opener part as declared, with or without a hand-written repository beside the source, and moves a repository-hosted field part onto the staged folder where one is written.

    Without a folder that part is left out, and a declaration left with no part is None.

    So a source declaring its companion among its own records runs through options_of, which
    takes this helper's answer, with the declaration it shipped, where the old staging dropped
    it for want of a folder.
    """

    sibling_only = source_over(tmp_path, companion=DECLARATION)
    field_part = {
        "host": "disk",
        "repository": "/example/companion",
        "revisions": REVISIONS,
        "table": TABLE_CSV,
        "format": "csv",
        "key": "case",
        "key_from": "task",
        "value": "domain",
    }
    for name in ("both", "alone", "bare", "with"):
        (tmp_path / name).mkdir()
    both = source_over(
        tmp_path / "both", companion={"opener": OPENER, "field": field_part}
    )
    repository_only = source_over(
        tmp_path / "alone",
        companion={
            "opener": {
                "host": "disk",
                "repository": "/example/companion",
                "revisions": REVISIONS,
                "prep": {
                    "kind": "file",
                    "path": "runs/{task}/instruction.md",
                    "strip_leading_comment": False,
                    "replaced": None,
                    "id_form": None,
                },
            }
        },
    )

    def pinned_over(data: Path, source: Source) -> Pinned:
        return Pinned(data, {NAME: source}, CODE, source)

    bare = tmp_path / "bare"
    kept = disk_companion(pinned_over(bare, sibling_only), NAME, tmp_path / "stage-1")
    trimmed = disk_companion(pinned_over(bare, both), NAME, tmp_path / "stage-2")
    emptied = disk_companion(
        pinned_over(bare, repository_only), NAME, tmp_path / "stage-3"
    )
    with_folder = tmp_path / "with"
    repository = with_folder / NAME / "companion"
    (repository / REVISION).mkdir(parents=True)
    (repository / REVISION / TABLE_CSV).parent.mkdir(parents=True, exist_ok=True)
    (repository / REVISION / TABLE_CSV).write_text(
        csv_text(rows=(("t1", "mathematics"),), header=("case", "domain")),
        encoding="utf-8",
    )
    (repository / "revisions.json").write_text(json.dumps(REVISIONS), encoding="utf-8")
    moved = disk_companion(pinned_over(with_folder, both), NAME, tmp_path / "stage-4")

    assert kept == Companion(**DECLARATION)
    assert trimmed == Companion(**DECLARATION)
    assert emptied is None
    assert moved is not None and moved.opener == Companion(**DECLARATION).opener
    assert moved.field is not None
    assert moved.field.repository == str(tmp_path / "stage-4" / f"{NAME}-companion")


def test_the_test_staging_gives_two_repositories_their_own_folders_and_a_sibling_only_source_its_declaration(
    tmp_path: Path,
) -> None:
    """Two parts on two repositories are staged from companion/opener and companion/field onto their own subfolders of {source}-companion, each with its own revisions; a sibling-only declaration goes through options_of as declared.

    The field's table fits the opener prep's form, which one repository refuses as a table in
    the prep's forms and two repositories allow, so the staged declaration stays valid; the
    funnel's blanking keeps each subfolder's name. The sibling-only source through options_of
    is what a pinned source with that declaration runs under: the join hands a row back
    waiting, never a refusal against the opener's place.
    """

    prep = {
        "kind": "file",
        "path": "runs/{task}/instruction.md",
        "strip_leading_comment": False,
        "replaced": None,
        "id_form": None,
    }
    alpha, beta = "1" * 40, "2" * 40
    for name in ("two", "data", "sibling", "bare"):
        (tmp_path / name).mkdir()
    two = source_over(
        tmp_path / "two",
        companion={
            "opener": {
                "host": "github",
                "repository": "example-org/alpha",
                "revisions": [{"since": None, "commit": alpha}],
                "prep": prep,
            },
            "field": {
                "host": "github",
                "repository": "example-org/beta",
                "revisions": [{"since": None, "commit": beta}],
                "table": "runs/t1/instruction.md",
                "format": "csv",
                "key": "case",
                "key_from": "task",
                "value": "domain",
            },
        },
    )
    data = tmp_path / "data"
    opener_folder = data / NAME / "companion" / "opener"
    field_folder = data / NAME / "companion" / "field"
    (opener_folder / alpha / "runs" / "t1").mkdir(parents=True)
    (opener_folder / alpha / "runs" / "t1" / "instruction.md").write_text(
        "Do t1.\n", encoding="utf-8"
    )
    (opener_folder / "revisions.json").write_text(
        json.dumps([{"since": None, "commit": alpha}]), encoding="utf-8"
    )
    (field_folder / beta / "runs" / "t1").mkdir(parents=True)
    (field_folder / beta / "runs" / "t1" / "instruction.md").write_text(
        csv_text(rows=(("t1", "mathematics"),), header=("case", "domain")),
        encoding="utf-8",
    )
    (field_folder / "revisions.json").write_text(
        json.dumps([{"since": None, "commit": beta}]), encoding="utf-8"
    )

    staged = disk_companion(
        Pinned(data, {NAME: two}, CODE, two), NAME, tmp_path / "stage"
    )

    assert staged is not None
    assert isinstance(staged.opener, OpenerFromRepository)
    assert staged.field is not None
    assert staged.opener.repository == str(
        tmp_path / "stage" / f"{NAME}-companion" / "opener"
    )
    assert staged.field.repository == str(
        tmp_path / "stage" / f"{NAME}-companion" / "field"
    )
    assert [row.commit for row in staged.opener.revisions] == [alpha]
    assert [row.commit for row in staged.field.revisions] == [beta]
    assert not same_repository(staged.opener, staged.field)
    assert (
        Path(staged.field.repository) / beta / "runs" / "t1" / "instruction.md"
    ).is_file()
    assert pinnable(json.dumps({"repository": staged.field.repository})) == (
        '{"repository": "companion/field"}'
    )
    assert pinnable(json.dumps({"repository": str(tmp_path / "x-companion")})) == (
        '{"repository": "companion"}'
    )

    sibling_only = source_over(tmp_path / "sibling", companion=DECLARATION)
    options = options_of(
        Pinned(tmp_path / "bare", {NAME: sibling_only}, CODE, sibling_only),
        NAME,
        tmp_path / "stage-sibling",
        location=tmp_path / "sibling",
    )
    row = events_row("events-1", "t1", "codex", PLANTED_LEASE)
    opened = with_companion(
        run_of(row), row, options.source, Boundary.of(options.source), "group 0 row 0"
    )

    assert options.source.companion == Companion(**DECLARATION)
    assert isinstance(opened, Waiting)
